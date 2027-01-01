//! Proton transfer in a periodic cell with CPMD forces and gpridge curvature.
//!
//! The true surface is rgpot's CPMD potential behind gpridge's engine C ABI
//! (`libcpmd_engine.so`, which loads `libcpmdc.so` named in the CPMDParams
//! blob). The mobile atoms of the saddle .con are the degrees of freedom; the
//! fixed atoms stay where the file puts them. All arithmetic inside the solver
//! is in atomic units (Bohr, Hartree, electron masses, hbar = 1).
//!
//! The environment is fixed, so no Eckart mode is removed: the Hill ratio
//! drops the phase mode only, and the transition-state factor is the product
//! of 2 sinh(beta omega / 2) over the stable saddle modes. kappa is the ratio
//! of the instanton rate to quantum harmonic transition-state theory.
//!
//! Every rank under mpirun runs this program identically, the way eonclient
//! does; the engine call is the collective.
//!
//! ```
//! si-gpridge-cpmd --engine libcpmd_engine.so --params asin_tls.params.bin \
//!     --capi libgpr_optim.so --saddle saddle.con --temperature 5 --hill gp \
//!     --out run5k [--hessian saddle_hessian_eva2.f64] [--refine 1e-3] \
//!     [--reactant reactant.con --reactant-hessian well_hessian_eva2.f64] \
//!     [--hill-nodes element_tau_over_beta.f64 [--hill-nodes-only]] \
//!     [--path-at tau_over_beta.f64 [--path-only]]
//! ```
//!
//! `si-gpridge-cpmd --gamma2`, `--gamma2-proton`, and `--gamma2-cbe` request a
//! Gamma2 certificate. Those modes no longer print a per-temperature Gamma2
//! JSON record and do not add the diagnostic to a rate. A multi-temperature
//! run exits 2 at the first Wick diagnostic.
#[path = "common/cpmd.rs"]
mod cpmd;
#[path = "common/refine.rs"]
mod refine;

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cpmd::{
    load_f64, reaction_coordinate, read_con, read_con_frames, save_f64, write_con, Con, CpmdEngine,
    Oracle, SlurmBatch, AMU_TO_AU, AU_TIME_S, BOHR_PER_ANGSTROM, HARTREE_PER_EV,
};
use spectral_instanton::{
    action_tolerance, cbe_masses, cell_motion, cold_ln_kappa_with_options, cosine_path,
    cosine_velocity, coupled_masses,
    dft::{
        active_curvature_refine, certify_production_saddle, learn_curvature_along_orbit,
        learned_log_2sinh_error, ln_kappa_from_ts_product, probe_displacement_bohr,
        reactant_log_2sinh, reactant_rigid_count, spectrum_log_2sinh, verified_hill_ratio,
        CrystalFrame, CrystalLayout, DftPes, HillVerifyOrbit, VerifiedHill,
        TA_H_DIFFUSION_FACTOR_CM2,
    },
    dealias_m, fluctuation_nq, hill_grid, imaginary_mode, kinetic_integrals, potential_integral,
    production_prefactor_with_limit, solve_orbit_with, surrogate_orbit, thermal_phase,
    vibrational_spectrum,
    workflow::status_of_a_numerical_bar,
    AmplitudeRoot, CallCounter, CbePes, ColdGridMap, ColdOptions, ColdSystem, CoupledWell,
    GpCurvaturePes, HillPolicy, Instanton, OrbitFrame, OrbitOptions, OrbitSeed, Pes, PesDeriv,
    Phase, PrefactorLimit, ProductionPrefactor, SiError, VibrationalSpectrum, KB_DEFAULT,
};

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn flag_takes_value(name: &str) -> bool {
    matches!(
        name,
        "--amplitude-bracket"
            | "--anchor-shells"
            | "--cache-from"
            | "--capi"
            | "--cbe"
            | "--dft-cmd"
            | "--dft-sock"
            | "--engine"
            | "--fd-step"
            | "--gp-jitter"
            | "--gp-max-iter"
            | "--gp-sigma2"
            | "--gradient-noise"
            | "--grid-map"
            | "--hessian"
            | "--hill"
            | "--hill-modes"
            | "--hill-nodes"
            | "--hill-tol"
            | "--minima"
            | "--nq-max"
            | "--oracle"
            | "--out"
            | "--params"
            | "--path-at"
            | "--path-frames"
            | "--pes"
            | "--product"
            | "--proton-reactant"
            | "--reactant"
            | "--reactant-hessian"
            | "--refine"
            | "--saddle"
            | "--samples"
            | "--seed-coeff"
            | "--seed-k"
            | "--seed-temperature"
            | "--slurm-header"
            | "--slurm-max-array"
            | "--slurm-points-per-task"
            | "--slurm-template"
            | "--slurm-throttle"
            | "--surface"
            | "--surrogate-passes"
            | "--surrogate-stall-ratio"
            | "--temperature"
            | "--temperatures"
            | "--tol"
    )
}

fn flag_is_switch(name: &str) -> bool {
    matches!(
        name,
        "--bisection"
            | "--dft"
            | "--direct"
            | "--gamma2"
            | "--gamma2-cbe"
            | "--gamma2-proton"
            | "--hill-nodes-only"
            | "--ladder"
            | "--learn-cache"
            | "--no-final-hessian"
            | "--path-only"
            | "--rate"
            | "--rigid-generators"
            | "--saddle-only"
            | "--seed-final"
    )
}

/// Every `--flag` must be one this binary reads, once, with a value when it
/// takes one. An unknown flag, a repeated flag, or a missing value is an
/// error. A token that is not a flag is an error too.
fn reject_unknown_flags(args: &[String]) -> Result<(), SiError> {
    let mut seen: Vec<&str> = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let token = args[index].as_str();
        if !token.starts_with("--") || token == "--" {
            return Err(SiError::runtime(format!("unexpected argument {token}")));
        }
        let takes_value = flag_takes_value(token);
        if !takes_value && !flag_is_switch(token) {
            return Err(SiError::runtime(format!("unknown flag {token}")));
        }
        if seen.contains(&token) {
            return Err(SiError::runtime(format!("duplicate flag {token}")));
        }
        seen.push(token);
        if takes_value {
            match args.get(index + 1).map(String::as_str) {
                Some(value) if !value.starts_with("--") => index += 2,
                _ if token == "--nq-max" => {
                    return Err(SiError::runtime(NQ_MAX_NEEDS_VALUE.to_string()));
                }
                _ => return Err(SiError::runtime(format!("{token} needs a value"))),
            }
        } else {
            index += 1;
        }
    }
    Ok(())
}

fn parse_gradient_noise(text: Option<&str>, default: f64) -> Result<f64, SiError> {
    let value = match text {
        Some(raw) => raw
            .parse::<f64>()
            .map_err(|_| SiError::value("invalid --gradient-noise"))?,
        None => default,
    };
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(SiError::value("invalid --gradient-noise"))
    }
}

/// `(n_remove, nq)` for the CPMD Hill prefactor and the action integral.
///
/// Absent `--hill-modes` removes the phase mode only (`1`). Absent `--nq-max`
/// keeps [`fluctuation_nq`], which is 128 nodes for 9 cosines. A present
/// `--nq-max` caps that grid. Zero is refused: the action integral divides
/// by the node count.
fn cpmd_hill_controls(
    k_count: usize,
    hill_modes: Option<&str>,
    nq_max: Option<&str>,
) -> Result<(usize, usize), SiError> {
    let n_remove = match hill_modes {
        None => 1usize,
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| SiError::value("invalid --hill-modes"))?,
    };
    let full = fluctuation_nq(k_count);
    let nq = match nq_max {
        None => full,
        Some(raw) => {
            let cap: usize = raw
                .parse()
                .map_err(|_| SiError::value("invalid --nq-max"))?;
            if cap == 0 {
                return Err(SiError::value("--nq-max must be positive"));
            }
            full.min(cap)
        }
    };
    Ok((n_remove, nq))
}

fn con_or_exit<T>(result: Result<T, cpmd::ConError>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => {
            eprintln!("CON error: {error}");
            std::process::exit(2);
        }
    }
}

/// Frame of the mobile block. A fixed environment anchors that block, so it
/// has no rigid symmetry. The cell is periodic only when every atom moves.
fn cell_frame(frame: &cpmd::Con) -> Result<spectral_instanton::ExternalMotion, SiError> {
    let mobile = frame
        .mobile_atoms()
        .map_err(|err| SiError::value(err.to_string()))?;
    spectral_instanton::cell_motion(frame.symbols.len(), mobile.len())
}

fn save_f64_or_exit(path: &Path, values: &[f64]) {
    if let Err(error) = save_f64(path, values) {
        eprintln!("write {}: {error}", path.display());
        std::process::exit(2);
    }
}

fn load_cache_coordinates(path: &Path) -> Option<Vec<f64>> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() % std::mem::size_of::<f64>() != 0 {
        return None;
    }
    let mut values = Vec::with_capacity(bytes.len() / std::mem::size_of::<f64>());
    for word in bytes.chunks_exact(std::mem::size_of::<f64>()) {
        let mut array = [0u8; std::mem::size_of::<f64>()];
        array.copy_from_slice(word);
        values.push(f64::from_le_bytes(array));
    }
    Some(values)
}

fn exact_cache_value(
    cache: &HashMap<Vec<u64>, (f64, Vec<f64>)>,
    key: &[u64],
) -> Option<(f64, Vec<f64>)> {
    cache.get(key).cloned()
}

/// The mobile atoms of a frame as the degrees of freedom, in atomic units,
/// over an oracle that evaluates full frames in eV and Angstrom.
struct MobilePes {
    oracle: Oracle,
    frame: Con,
    mobile: Vec<usize>,
    fd_step_a: f64,
    log: Option<fs::File>,
    calls: u64,
    /// Energies and gradients already paid for, keyed by the exact requested
    /// Bohr-coordinate bits. A hit therefore never answers a different point.
    cache: HashMap<Vec<u64>, (f64, Vec<f64>)>,
    /// Version-1 observation keys, rounded to 1e-7 Bohr.
    ///
    /// Production r13 predates exact request sidecars. These keys only dedupe
    /// imported surrogate observations; they never answer a force request.
    legacy_observations: HashMap<Vec<i64>, ()>,
    /// Imported observations used to seed the surrogate.
    guess_points: Vec<(Vec<f64>, f64, Vec<f64>)>,
}

impl MobilePes {
    fn n_dof(&self) -> usize {
        3 * self.mobile.len()
    }

    /// Mobile coordinates in Bohr for a full frame in Angstrom.
    fn mobile_bohr(&self, frame: &Con) -> Vec<f64> {
        let mut x = Vec::with_capacity(self.n_dof());
        for &a in &self.mobile {
            for k in 0..3 {
                x.push(frame.positions_a[3 * a + k] * BOHR_PER_ANGSTROM);
            }
        }
        x
    }

    /// Full frame in Angstrom for mobile coordinates in Bohr.
    fn frame_for(&self, x_bohr: &[f64]) -> Con {
        let mut f = self.frame.clone();
        for (m, &a) in self.mobile.iter().enumerate() {
            for k in 0..3 {
                f.positions_a[3 * a + k] = x_bohr[3 * m + k] / BOHR_PER_ANGSTROM;
            }
        }
        f
    }

    /// Every answered point of earlier runs' oracle batches joins the cache:
    /// `oracle/batch-*/geom-N.con` with a non-empty `result-N.txt`.
    fn import_oracle_results(&mut self, run_dir: &Path) -> usize {
        let d = self.n_dof();
        let mut n_added = 0usize;
        let oracle = run_dir.join("oracle");
        let Ok(batches) = fs::read_dir(&oracle) else {
            eprintln!(
                "cache import: no oracle directory under {}",
                run_dir.display()
            );
            return 0;
        };
        for b in batches.flatten() {
            let bdir = b.path();
            let Ok(entries) = fs::read_dir(&bdir) else {
                continue;
            };
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                let Some(idx) = name
                    .strip_prefix("geom-")
                    .and_then(|r| r.strip_suffix(".con"))
                else {
                    continue;
                };
                let result = bdir.join(format!("result-{idx}.txt"));
                let Some((e_ev, forces)) =
                    cpmd::read_point_result(&result, self.frame.symbols.len())
                else {
                    continue;
                };
                let Ok(frame) = read_con(&e.path()) else {
                    continue;
                };
                let mut g = Vec::with_capacity(d);
                for &a in &self.mobile {
                    for k in 0..3 {
                        g.push(-forces[3 * a + k] * HARTREE_PER_EV / BOHR_PER_ANGSTROM);
                    }
                }
                let energy = e_ev * HARTREE_PER_EV;
                let request_path = bdir.join(format!("request-{idx}.f64"));
                let exact = if request_path.is_file() {
                    let Some(requested) = load_cache_coordinates(&request_path) else {
                        continue;
                    };
                    if requested.len() != d || requested.iter().any(|value| !value.is_finite()) {
                        continue;
                    }
                    Some(requested)
                } else {
                    None
                };
                if let Some(x) = exact {
                    let key = Self::cache_key(&x);
                    if self.cache.contains_key(&key) {
                        continue;
                    }
                    self.cache.insert(key, (energy, g));
                } else {
                    let x = self.mobile_bohr(&frame);
                    let key = Self::legacy_cache_key(&x);
                    if self.legacy_observations.contains_key(&key) {
                        continue;
                    }
                    self.legacy_observations.insert(key, ());
                    self.guess_points.push((x, energy, g));
                }
                n_added += 1;
            }
        }
        eprintln!(
            "cache import: {n_added} answered points from {}",
            run_dir.display()
        );
        n_added
    }

    /// Every cached point as flat coordinates, energies and gradients.
    fn cached_points(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (mut xs, mut es, mut gs) = (Vec::new(), Vec::new(), Vec::new());
        for (key, (e, g)) in &self.cache {
            xs.extend(key.iter().map(|bits| f64::from_bits(*bits)));
            es.push(*e);
            gs.extend_from_slice(g);
        }
        for (x, e, g) in &self.guess_points {
            xs.extend_from_slice(x);
            es.push(*e);
            gs.extend_from_slice(g);
        }
        (xs, es, gs)
    }

    fn cache_key(x: &[f64]) -> Vec<u64> {
        x.iter()
            .map(|value| {
                if *value == 0.0 {
                    0.0_f64.to_bits()
                } else {
                    value.to_bits()
                }
            })
            .collect()
    }

    fn legacy_cache_key(x: &[f64]) -> Vec<i64> {
        x.iter()
            .map(|value| (value * 1.0e7).round() as i64)
            .collect()
    }

    /// Energies (Hartree) and mobile gradients (Hartree/Bohr) of `n` geometries.
    /// Geometries seen before, and repeats inside the batch (the fold-symmetric
    /// half of a cosine path), come from the cache; the rest go to the oracle in one batch.
    fn energy_gradient_batch(&mut self, xs: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
        let d = self.n_dof();
        let keys: Vec<Vec<u64>> = (0..n)
            .map(|i| Self::cache_key(&xs[i * d..(i + 1) * d]))
            .collect();
        let mut miss: Vec<usize> = Vec::new();
        let mut seen: HashMap<&Vec<u64>, ()> = HashMap::new();
        for (i, k) in keys.iter().enumerate() {
            if !self.cache.contains_key(k) && !seen.contains_key(k) {
                seen.insert(k, ());
                miss.push(i);
            }
        }
        if !miss.is_empty() {
            let mut sub = Vec::with_capacity(miss.len() * d);
            for &i in &miss {
                sub.extend_from_slice(&xs[i * d..(i + 1) * d]);
            }
            let (e, g) = self.energy_gradient_uncached(&sub, miss.len());
            for (j, &i) in miss.iter().enumerate() {
                self.cache
                    .insert(keys[i].clone(), (e[j], g[j * d..(j + 1) * d].to_vec()));
            }
        }
        if miss.len() < n {
            eprintln!(
                "oracle batch: {} of {} geometries from the cache",
                n - miss.len(),
                n
            );
        }
        let mut energy = Vec::with_capacity(n);
        let mut grad = Vec::with_capacity(n * d);
        for (i, k) in keys.iter().enumerate() {
            let cached = exact_cache_value(&self.cache, k);
            match cached {
                Some((e, g)) => {
                    energy.push(e);
                    grad.extend_from_slice(&g);
                }
                None => {
                    // A stale or partial replay index is a cache miss, never
                    // an indexing panic. Evaluate the exact requested point.
                    let start = i * d;
                    let (fresh_e, fresh_g) =
                        self.energy_gradient_uncached(&xs[start..start + d], 1);
                    energy.push(fresh_e[0]);
                    grad.extend_from_slice(&fresh_g);
                    self.cache.insert(k.clone(), (fresh_e[0], fresh_g));
                }
            }
        }
        (energy, grad)
    }

    /// One oracle batch of `n` geometries, no cache.
    fn energy_gradient_uncached(&mut self, xs: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
        let d = self.n_dof();
        let frames: Vec<Con> = (0..n)
            .map(|i| self.frame_for(&xs[i * d..(i + 1) * d]))
            .collect();
        let t0 = Instant::now();
        let got = match self.oracle.evaluate(&frames) {
            Ok(values) => values,
            Err(error) => {
                eprintln!("oracle error: {error}");
                std::process::exit(2);
            }
        };
        if let Oracle::Slurm(batch) = &self.oracle {
            let dir = batch.root.join(format!("batch-{:05}", batch.batches));
            for i in 0..n {
                save_f64_or_exit(
                    &dir.join(format!("request-{i}.f64")),
                    &xs[i * d..(i + 1) * d],
                );
            }
        }
        let mut energy = Vec::with_capacity(n);
        let mut grad = Vec::with_capacity(n * d);
        for (e_ev, forces) in &got {
            energy.push(e_ev * HARTREE_PER_EV);
            for &a in &self.mobile {
                for k in 0..3 {
                    grad.push(-forces[3 * a + k] * HARTREE_PER_EV / BOHR_PER_ANGSTROM);
                }
            }
        }
        self.calls += n as u64;
        if let Some(f) = &mut self.log {
            for i in 0..n {
                let g = &grad[i * d..(i + 1) * d];
                let fmax = g.iter().fold(0.0f64, |m, v| m.max(v.abs())) / HARTREE_PER_EV
                    * BOHR_PER_ANGSTROM;
                let _ = writeln!(f, "{{\"call\":{},\"batch\":{n},\"energy_ha\":{:.12},\"energy_ev\":{:.9},\"gmax_mobile_ev_a\":{:.6e},\"batch_wall_s\":{:.1}}}", self.calls - (n - i) as u64 + 1, energy[i], got[i].0, fmax, t0.elapsed().as_secs_f64());
            }
        }
        (energy, grad)
    }

    fn energy_gradient(&mut self, x_bohr: &[f64]) -> (f64, Vec<f64>) {
        let (e, g) = self.energy_gradient_batch(x_bohr, 1);
        (e[0], g)
    }

    /// Central-difference Hessians (Hartree/Bohr^2) of `n` geometries, all 2 d n displaced frames in one batch.
    ///
    /// `fd_step_a` must already be a positive finite angstrom length whose bohr
    /// image is positive and finite. A step that is not is returned as non-finite
    /// entries, never as a zero quotient from division by an infinite `h`.
    fn fd_hessians(&mut self, xs: &[f64], n: usize) -> Vec<f64> {
        let d = self.n_dof();
        let h = self.fd_step_a * BOHR_PER_ANGSTROM;
        if !h.is_finite() || !(h > 0.0) {
            let len = n
                .checked_mul(d)
                .and_then(|scaled| scaled.checked_mul(d))
                .unwrap_or(0);
            return vec![f64::NAN; len];
        }
        let mut disp = Vec::with_capacity(n * 2 * d * d);
        for i in 0..n {
            let x = &xs[i * d..(i + 1) * d];
            for a in 0..d {
                for sign in [1.0, -1.0] {
                    let mut xp = x.to_vec();
                    xp[a] += sign * h;
                    disp.extend_from_slice(&xp);
                }
            }
        }
        let (_, g) = self.energy_gradient_batch(&disp, n * 2 * d);
        let mut out = vec![0.0; n * d * d];
        for i in 0..n {
            let hess = &mut out[i * d * d..(i + 1) * d * d];
            for a in 0..d {
                let gp = &g[((i * d + a) * 2) * d..((i * d + a) * 2 + 1) * d];
                let gm = &g[((i * d + a) * 2 + 1) * d..((i * d + a) * 2 + 2) * d];
                for b in 0..d {
                    hess[a * d + b] = (gp[b] - gm[b]) / (2.0 * h);
                }
            }
            for a in 0..d {
                for b in a + 1..d {
                    let s = 0.5 * (hess[a * d + b] + hess[b * d + a]);
                    hess[a * d + b] = s;
                    hess[b * d + a] = s;
                }
            }
        }
        out
    }

    fn fd_hessian(&mut self, x: &[f64]) -> Vec<f64> {
        self.fd_hessians(x, 1)
    }
}

impl Pes for MobilePes {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, self.n_dof());
        let (energy, gradient) = self.energy_gradient_batch(xs, n_geom);
        let hessian = if deriv >= 2 {
            Some(self.fd_hessians(xs, n_geom))
        } else {
            None
        };
        PesDeriv {
            energy,
            gradient: if deriv >= 1 { Some(gradient) } else { None },
            hessian,
        }
    }
}

#[cfg(test)]
mod cache_tests {
    use super::{
        load_cache_coordinates, write_con, Con, MobilePes, Oracle, Pes, BOHR_PER_ANGSTROM,
        HARTREE_PER_EV,
    };
    use std::collections::HashMap;

    #[test]
    fn version_two_cache_keys_use_canonical_coordinate_bits() {
        let one_ulp_away = f64::from_bits(1.0_f64.to_bits() + 1);
        assert_ne!(
            MobilePes::cache_key(&[1.0, 0.0]),
            MobilePes::cache_key(&[one_ulp_away, 0.0])
        );
        assert_eq!(MobilePes::cache_key(&[0.0]), MobilePes::cache_key(&[-0.0]));
        assert_eq!(
            MobilePes::cache_key(&[1.0, 0.0]),
            MobilePes::cache_key(&[1.0, 0.0])
        );
    }

    #[test]
    fn version_one_cache_keys_reproduce_rounded_r13_records() {
        assert_eq!(
            MobilePes::legacy_cache_key(&[1.234_567_841, -0.0]),
            MobilePes::legacy_cache_key(&[1.234_567_849, 0.0])
        );
        assert_ne!(
            MobilePes::legacy_cache_key(&[1.234_567_84]),
            MobilePes::legacy_cache_key(&[1.234_567_86])
        );
    }

    #[test]
    fn imported_version_one_collision_evaluates_each_exact_request() {
        let imported = [1.234_567_841, 0.0, 0.0];
        let requested = [1.234_567_849, 0.0, 0.0];
        assert_eq!(
            MobilePes::legacy_cache_key(&imported),
            MobilePes::legacy_cache_key(&requested)
        );

        let root = std::env::temp_dir().join(format!(
            "spectral-instanton-cache-collision-{}",
            std::process::id()
        ));
        if root.exists() {
            std::fs::remove_dir_all(&root).expect("remove stale cache test directory");
        }
        let batch = root.join("oracle").join("batch-00001");
        std::fs::create_dir_all(&batch).expect("create cache test batch");
        let frame = Con {
            box_a: [10.0; 3],
            angles_deg: [90.0; 3],
            symbols: vec!["H".to_string()],
            positions_a: vec![imported[0] / BOHR_PER_ANGSTROM, 0.0, 0.0],
            fixed: vec![[false; 3]],
            masses_amu: vec![1.007_825],
        };
        write_con(&batch.join("geom-0.con"), &frame, "legacy cache record")
            .expect("write imported frame");
        std::fs::write(batch.join("result-0.txt"), "7.0\n11.0 0.0 0.0\n")
            .expect("write imported result");

        let mut pes = MobilePes {
            oracle: Oracle::Test { calls: 0 },
            frame,
            mobile: vec![0],
            fd_step_a: 1.0e-3,
            log: None,
            calls: 0,
            cache: HashMap::new(),
            legacy_observations: HashMap::new(),
            guess_points: Vec::new(),
        };
        assert_eq!(pes.import_oracle_results(&root), 1);
        assert!(pes.cache.is_empty());
        assert_eq!(pes.guess_points.len(), 1);

        for (calls, point) in [(1, imported), (2, requested)] {
            let evaluated = Pes::evaluate(&mut pes, &point, 1, 3, 1);
            assert_eq!(pes.oracle.calls(), calls);
            assert_eq!(
                evaluated.energy,
                vec![point[0] / BOHR_PER_ANGSTROM * HARTREE_PER_EV]
            );
            assert_eq!(evaluated.gradient, Some(vec![0.0; 3]));
        }
        std::fs::remove_dir_all(&root).expect("remove cache test directory");
    }

    #[test]
    fn partial_exact_coordinate_sidecars_are_cache_misses() {
        let path = std::env::temp_dir().join(format!(
            "spectral-instanton-partial-sidecar-{}.f64",
            std::process::id()
        ));
        std::fs::write(&path, [0u8; 7]).expect("write partial coordinate sidecar");
        assert!(load_cache_coordinates(&path).is_none());
        std::fs::remove_file(&path).expect("remove partial coordinate sidecar");
        assert!(load_cache_coordinates(&path).is_none());
    }
}

/// Mass-weighted frequencies (a.u.) of a Cartesian Hessian; the first is the unstable one at a saddle.
fn mass_weighted_eigenvalues(h: &[f64], masses: &[f64]) -> Result<Vec<f64>, SiError> {
    let d = masses.len();
    let mut hw = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            hw[a * d + b] = h[a * d + b] / (masses[a] * masses[b]).sqrt();
        }
    }
    Ok(spectral_instanton::eigh(&hw, d)?.0)
}

fn hbar_omega_ev(lambda_au: f64) -> f64 {
    lambda_au.abs().sqrt() / HARTREE_PER_EV
}

/// The gpridge model pointer stays on the ladder's one thread.
struct SerialSurface<P>(P);

// The ladder never sends this value. The marker lets the single-threaded
// gate closure satisfy `Send` while the model pointer stays on this thread.
unsafe impl<P> Send for SerialSurface<P> {}

impl<P: Pes> Pes for SerialSurface<P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.0.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<spectral_instanton::DirectionalProduct, SiError> {
        self.0.directional(x, v)
    }

    fn set_phase(&mut self, phase: Phase) {
        self.0.set_phase(phase)
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.0.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.0.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<spectral_instanton::RigidSymmetry, spectral_instanton::SiError> {
        self.0.rigid_symmetry(x, masses)
    }
}

/// One ladder-step Hill prefactor on the shared surface, under the host's
/// `--nq-max` ceiling.
fn ladder_prefactor<P: Pes>(
    surface: &std::sync::Mutex<P>,
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    n_remove: usize,
    limit: PrefactorLimit,
) -> Result<ProductionPrefactor, SiError> {
    let mut surface = surface
        .lock()
        .map_err(|_| SiError::runtime("gpridge lock poisoned"))?;
    production_prefactor_with_limit(coeff, k_count, beta, masses, &mut *surface, n_remove, limit)
}

/// Rigid motion of the host frame, the `--nq-max` node ceiling, and the rungs.
struct LadderSettings {
    motion: spectral_instanton::ExternalMotion,
    limit: PrefactorLimit,
    samples: usize,
    /// Kelvin, in the order of the climb.
    temperatures: Vec<f64>,
}

/// `--samples` and `--temperatures`.
fn ladder_rungs() -> Result<(usize, Vec<f64>), SiError> {
    let samples: usize = match arg("--samples") {
        Some(text) => text
            .parse()
            .map_err(|_| SiError::runtime("--samples is not a whole number"))?,
        None => return Err(SiError::runtime("--samples is required")),
    };
    if samples < 6 {
        return Err(SiError::runtime(
            "the CPMD ladder runs at least 6 serial samples",
        ));
    }
    let temperatures: Vec<f64> = match arg("--temperatures") {
        Some(text) => {
            let mut values = Vec::new();
            for piece in text.split(',') {
                let value: f64 = piece.trim().parse().map_err(|_| {
                    SiError::runtime("--temperatures holds comma-separated kelvin values")
                })?;
                if value <= 0.0 {
                    return Err(SiError::runtime("a ladder temperature is not positive"));
                }
                values.push(value);
            }
            if values.is_empty() {
                return Err(SiError::runtime("--temperatures is empty"));
            }
            values
        }
        None => return Err(SiError::runtime("--temperatures is required")),
    };
    Ok((samples, temperatures))
}

/// Names the temperature of a rung that was refused. The error itself is
/// returned unchanged, because the caller decides on the exit by its type.
fn at_rung<T>(temperature: f64, rung: Result<T, SiError>) -> Result<T, SiError> {
    rung.inspect_err(|err| eprintln!("stopped at {temperature} K: {err}"))
}

/// A refused index is an answer about the orbit and not a fault of the program.
fn exit_on_index<T>(result: Result<T, SiError>) -> Result<T, SiError> {
    if matches!(result, Err(SiError::Index { .. })) {
        std::process::exit(2);
    }
    result
}

fn write_ladder(out: &Path, rows: &[String]) -> Result<(), SiError> {
    fs::write(
        out.join("ladder.json"),
        format!("[\n{}\n]\n", rows.join(",\n")),
    )
    .map_err(|err| SiError::runtime(format!("write ladder: {err}")))
}

/// CPMD temperature ladder. Curvature is `Pes::directional` on the surrogate.
///
/// `GpCurvaturePes` takes that derivative from `gpridge_directional`. This
/// function calls the trait, so that module is the one line in the impl.
fn surrogate_ladder<P: Pes + 'static>(
    mut pes: P,
    x_ts: &[f64],
    masses: &[f64],
    energy: f64,
    mode: &[f64],
    out: &Path,
    settings: LadderSettings,
    options: &OrbitOptions,
) -> Result<(), SiError> {
    use spectral_instanton::{
        action_tolerance, bracket_amplitude, initial_coefficients, OrbitMethod, RgpotGate,
        TemperatureClimb, COSINE_LIMIT, KB_DEFAULT,
    };
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};
    let LadderSettings {
        motion,
        limit,
        samples,
        temperatures,
    } = settings;
    if mode.len() != x_ts.len() || mode.is_empty() {
        return Err(SiError::runtime(
            "the saddle mode does not match the saddle",
        ));
    }
    let jet = pes.directional(x_ts, mode)?;
    if jet.value.len() != mode.len() {
        return Err(SiError::runtime(
            "the directional product length does not match the mode",
        ));
    }
    let mut rayleigh = 0.0;
    for (component, product) in mode.iter().zip(&jet.value) {
        rayleigh += component * product;
    }
    let shared = Arc::new(Mutex::new(SerialSurface(pes)));
    let started = std::time::Instant::now();
    let mut rows: Vec<String> = Vec::new();
    // The file of an earlier run in this directory is not of this ladder.
    write_ladder(out, &rows)?;
    // The phase mode is bordered explicitly.
    let n_remove = 1usize;
    for sample in 0..samples {
        let eval = Arc::clone(&shared);
        let mut gate = RgpotGate::new(move |x: &[f64]| {
            let mut surface = eval
                .lock()
                .map_err(|_| SiError::runtime("gpridge lock poisoned"))?;
            let got = surface.evaluate(x, 1, x.len(), 1);
            let gradient = match got.gradient {
                Some(gradient) => gradient,
                None => return Err(SiError::runtime("the surrogate gradient is missing")),
            };
            let value = match got.energy.first() {
                Some(value) => *value,
                None => return Err(SiError::runtime("the surrogate energy is missing")),
            };
            Ok((value, gradient))
        });
        let roundoff = gate.roundoff_slot();
        let prod = Arc::clone(&shared);
        gate.set_product(move |x, v| {
            let mut surface = prod
                .lock()
                .map_err(|_| SiError::runtime("gpridge lock poisoned"))?;
            let got = surface.directional(x, v)?;
            roundoff.store(got.roundoff().to_bits(), Ordering::Relaxed);
            Ok(got.value)
        });
        let mut counter = CallCounter::default();
        let beta0 = 1.0 / (KB_DEFAULT * temperatures[0]);
        let amplitude = bracket_amplitude(
            x_ts,
            mode,
            masses,
            beta0,
            rayleigh,
            &mut gate,
            &mut counter,
            action_tolerance(),
            options,
        )?;
        let coeff = initial_coefficients(x_ts, mode, amplitude, 2);
        let mut climb = TemperatureClimb::new(gate, masses, motion, energy, coeff, 2, mode);
        climb.set_rigid_generators(options.rigid_generators);
        climb.set_method(OrbitMethod::Newton);
        climb.set_saddle(x_ts);
        climb.polish_here(beta0)?;
        climb.double_and_polish(beta0)?;
        let at_four = climb.checkpoint();
        climb.at_beta(beta0)?;
        let rate = Arc::clone(&shared);
        let settle = |climb: &mut TemperatureClimb<_>,
                      beta: f64,
                      label: f64|
         -> Result<spectral_instanton::ProductionPrefactor, SiError> {
            let mut previous: Option<f64> = None;
            loop {
                let k_now = climb.cosines();
                let coeff_now = climb.coefficients().to_vec();
                // The full Hill prefactor is the value in ln kappa. A failed
                // convergence certificate raises.
                let (action, phase) = climb.action_phase(beta)?;
                let primed =
                    ladder_prefactor(&rate, &coeff_now, k_now, beta, masses, n_remove, limit)?;
                let value = -action + phase + primed.log_det;
                let allowance = primed.bar + action_tolerance();
                let settled = match previous {
                    Some(before) => (value - before).abs() <= allowance,
                    None => false,
                };
                eprintln!(
                    "host {label} K k {k_now} ln {value:.8e} bar {allowance:.3e} settled {settled}"
                );
                if settled {
                    return Ok(primed);
                }
                previous = Some(value);
                let next = k_now
                    .checked_mul(2)
                    .ok_or_else(|| SiError::runtime("cosine count overflow"))?;
                if next > COSINE_LIMIT {
                    return Err(SiError::runtime("ln κ did not settle"));
                }
                climb.double_and_polish(beta)?;
            }
        };
        let mut scored = |climb: &mut TemperatureClimb<_>,
                          beta: f64,
                          label: f64|
         -> Result<(), SiError> {
            let produced = settle(climb, beta, label)?;
            let hvp = climb.product_calls()?;
            rows.push(format!(
                "{{\"sample\":{sample},\"temperature_K\":{label},\"ln_det\":{:.8e},\"bar\":{:.8e},\"products\":{},\"nodes\":{},\"wall_s\":{:.6},\"forces\":{},\"hvp\":{hvp}}}",
                produced.log_det,
                produced.bar,
                produced.products,
                produced.nodes,
                started.elapsed().as_secs_f64(),
                climb.calls()
            ));
            // After every rung, so that a later refusal keeps the earlier ones.
            write_ladder(out, &rows)?;
            eprintln!(
                "{label} K ln det {:.8e} bar {:.3e} products {} nodes {}",
                produced.log_det, produced.bar, produced.products, produced.nodes
            );
            Ok(())
        };
        at_rung(temperatures[0], scored(&mut climb, beta0, temperatures[0]))?;
        for (rung, &temperature) in temperatures.iter().enumerate().skip(1) {
            if rung == 1 {
                climb.restore(&at_four);
            }
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let done = climb
                .continue_beta(beta)
                .and_then(|_| climb.at_beta(beta))
                .and_then(|_| scored(&mut climb, beta, temperature));
            at_rung(temperature, done)?;
        }
    }
    eprintln!(
        "host wall_s {:.3} samples {samples}",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Same Newton–Krylov temperature climb as `si-same-host`, on the CBE surface.
///
/// `limit` is the `--nq-max` ceiling. The prefactor uses the same capped
/// shooting grid as `--ladder`: doubling past the ceiling is
/// `SiError::GridCeiling`, not an uncapped determinant.
fn shared_cbe_climb(
    cbe_path: &Path,
    saddle_path: &Path,
    limit: PrefactorLimit,
) -> Result<(), SiError> {
    use spectral_instanton::{
        action_tolerance, bracket_amplitude, cbe_masses, initial_coefficients, lowest_mode,
        saddle_index, CallCounter, CbePes, OrbitMethod, RgpotGate, TemperatureClimb, HILL_REMOVE,
        KB_DEFAULT,
    };
    use std::sync::{Arc, Mutex};
    let started = std::time::Instant::now();
    let pes = CbePes::open(cbe_path)?;
    let bytes =
        fs::read(saddle_path).map_err(|err| SiError::runtime(format!("read saddle: {err}")))?;
    if bytes.len() % 8 != 0 {
        return Err(SiError::runtime(
            "the saddle file is not a whole number of f64 values",
        ));
    }
    let mut x_ts = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks(8) {
        let mut word = [0u8; 8];
        word.copy_from_slice(chunk);
        x_ts.push(f64::from_le_bytes(word));
    }
    let masses = cbe_masses();
    let shared = Arc::new(Mutex::new(pes));
    let eval = Arc::clone(&shared);
    let mut gate = RgpotGate::new(move |x: &[f64]| {
        let mut pes = eval
            .lock()
            .map_err(|_| SiError::runtime("cbe lock poisoned"))?;
        let got = pes.evaluate(x, 1, x.len(), 1);
        let gradient = match got.gradient {
            Some(gradient) => gradient,
            None => return Err(SiError::runtime("cbe gradient is missing")),
        };
        let energy = match got.energy.first() {
            Some(value) => *value,
            None => return Err(SiError::runtime("cbe energy is missing")),
        };
        Ok((energy, gradient))
    });
    let roundoff = gate.roundoff_slot();
    let prod = Arc::clone(&shared);
    gate.set_product(move |x, v| {
        let pes = prod
            .lock()
            .map_err(|_| SiError::runtime("cbe lock poisoned"))?;
        let got = pes.directional(x, v)?;
        roundoff.store(
            got.roundoff().to_bits(),
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(got.value)
    });
    let (gate, mode, _) = lowest_mode(gate, &x_ts)?;
    let (mut gate, index) = saddle_index(gate, &x_ts)?;
    if index.unresolved > 0 {
        eprintln!(
            "warning: the saddle has {} negative modes and {} modes whose sign the noise of the forces leaves open",
            index.negative, index.unresolved
        );
    } else if !index.is_first_order() {
        eprintln!(
            "warning: the saddle has {} negative modes, not 1",
            index.negative
        );
    }
    let rayleigh = match index.values.first() {
        Some(value) => *value,
        None => return Err(SiError::runtime("the saddle Lanczos spectrum is empty")),
    };
    let (energy, _) = gate.one(&x_ts)?;
    let beta_150 = 1.0 / (KB_DEFAULT * 150.0);
    let mut counter = CallCounter::default();
    let amplitude = bracket_amplitude(
        &x_ts,
        &mode,
        &masses,
        beta_150,
        rayleigh,
        &mut gate,
        &mut counter,
        action_tolerance(),
        &OrbitOptions::default(),
    )?;
    let coeff = initial_coefficients(&x_ts, &mode, amplitude, 2);
    let mut climb = TemperatureClimb::new(
        gate,
        &masses,
        spectral_instanton::ExternalMotion::Molecule { linear: false },
        energy,
        coeff,
        2,
        &mode,
    );
    climb.set_method(OrbitMethod::Newton);
    climb.set_saddle(&x_ts);
    climb.polish_here(beta_150)?;
    climb.double_and_polish(beta_150)?;
    let at_four = climb.checkpoint();
    climb.at_beta(beta_150)?;
    let rate = Arc::clone(&shared);
    let report = |climb: &mut TemperatureClimb<_>, beta: f64, label: &str| -> Result<(), SiError> {
        let mut previous: Option<f64> = None;
        loop {
            let k_now = climb.cosines();
            let coeff_now = climb.coefficients().to_vec();
            let (action, phase) = climb.action_phase(beta)?;
            let primed = {
                let mut pes = rate
                    .lock()
                    .map_err(|_| SiError::runtime("cbe lock poisoned"))?;
                spectral_instanton::kink_prefactor_with_limit(
                    &coeff_now,
                    k_now,
                    beta,
                    &masses,
                    &mut *pes,
                    HILL_REMOVE,
                    limit,
                )?
            };
            let value = -action + phase + primed.log_det;
            let allowance = primed.bar + action_tolerance();
            let settled = match previous {
                Some(before) => (value - before).abs() <= allowance,
                None => false,
            };
            eprintln!(
                "host {label} k {k_now} ln {value:.8e} bar {allowance:.3e} settled {settled}"
            );
            if settled {
                eprintln!(
                    "{label} ln det {:.8e} bar {:.3e} products {} nodes {}",
                    primed.log_det, primed.bar, primed.products, primed.nodes
                );
                return Ok(());
            }
            previous = Some(value);
            let next = k_now
                .checked_mul(2)
                .ok_or_else(|| SiError::runtime("cosine count overflow"))?;
            if next > spectral_instanton::COSINE_LIMIT {
                return Err(SiError::runtime("ln κ did not settle"));
            }
            climb.double_and_polish(beta)?;
        }
    };
    at_rung(150.0, report(&mut climb, beta_150, "150 K"))?;
    climb.restore(&at_four);
    for temperature in [100.0, 75.0] {
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let done = climb
            .continue_beta(beta)
            .and_then(|_| climb.at_beta(beta))
            .and_then(|_| report(&mut climb, beta, &format!("{temperature} K")));
        at_rung(temperature, done)?;
    }
    let hvp = climb.product_calls()?;
    eprintln!(
        "host wall_s {:.3} forces {} hvp {}",
        started.elapsed().as_secs_f64(),
        climb.calls(),
        hvp
    );
    Ok(())
}

fn read_f64(path: &Path) -> Result<Vec<f64>, SiError> {
    let bytes = fs::read(path)
        .map_err(|err| SiError::runtime(format!("read {}: {err}", path.display())))?;
    if bytes.is_empty() || bytes.len() % 8 != 0 {
        return Err(SiError::runtime(
            "the coordinate file is not a whole number of f64 values",
        ));
    }
    let mut values = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks(8) {
        let mut word = [0u8; 8];
        word.copy_from_slice(chunk);
        values.push(f64::from_le_bytes(word));
    }
    Ok(values)
}

fn required_arg(name: &str) -> Result<String, SiError> {
    match arg(name) {
        Some(value) => Ok(value),
        None => Err(SiError::runtime(format!("{name} is required"))),
    }
}

/// Energies of every minimum. The geometries are inputs, so a missing gradient is an error.
fn minimum_energies<P: Pes>(
    pes: &mut P,
    minima: &[f64],
    n_dof: usize,
) -> Result<Vec<f64>, SiError> {
    if minima.is_empty() || n_dof == 0 || minima.len() % n_dof != 0 {
        return Err(SiError::value("minima length"));
    }
    let n_geom = minima.len() / n_dof;
    let got = pes.evaluate(minima, n_geom, n_dof, 1);
    let gradient = match got.gradient {
        Some(gradient) => gradient,
        None => return Err(SiError::runtime("the minimum gradient is missing")),
    };
    if gradient.len() != minima.len() || got.energy.len() != n_geom {
        return Err(SiError::runtime(
            "the minimum gradient length does not match",
        ));
    }
    for value in gradient.iter().chain(got.energy.iter()) {
        if !value.is_finite() {
            return Err(SiError::runtime(
                "a minimum energy or gradient was not finite",
            ));
        }
    }
    Ok(got.energy)
}

/// Counts Hessian entries on the historical rate path. Certificate bounds
/// stay on the trait default: the orbit type stays inside the library.
struct HessianAuditPes<'p, P> {
    inner: &'p mut P,
    hessian_entries: u64,
}

impl<P: Pes> Pes for HessianAuditPes<'_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let out = self.inner.evaluate(xs, n_geom, n_dof, deriv);
        if deriv >= 2 || out.hessian.is_some() {
            let count = out
                .hessian
                .as_ref()
                .map_or(n_geom * n_dof * n_dof, Vec::len) as u64;
            self.hessian_entries += count;
        }
        out
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.inner.product(x, v)
    }

    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<spectral_instanton::DirectionalProduct, SiError> {
        self.inner.directional(x, v)
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, spectral_instanton::TaylorRefusal> {
        self.inner.taylor_jet(x, v, order)
    }

    fn set_phase(&mut self, phase: Phase) {
        self.inner.set_phase(phase);
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.inner.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.inner.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<spectral_instanton::RigidSymmetry, spectral_instanton::SiError> {
        self.inner.rigid_symmetry(x, masses)
    }
}

/// One rate row on `pes`: the minima, the saddle, then [`cold_ln_kappa`].
///
/// Every surface takes the same path; the surface only names the masses and
/// whether its coordinates are a free molecule.
fn rate_row<P: Pes>(
    surface: &str,
    pes: &mut P,
    masses: &[f64],
    molecule: bool,
    saddle: &[f64],
    minima: &[f64],
    temperature: f64,
    started: Instant,
) -> Result<(), SiError> {
    let d = masses.len();
    if saddle.len() != d {
        return Err(SiError::value(format!("{surface} saddle length")));
    }
    let mut audited = HessianAuditPes {
        inner: pes,
        hessian_entries: u64::default(),
    };
    let energies = minimum_energies(&mut audited, minima, d)?;
    let n_min = energies.len() as u64;
    let spot = audited.evaluate(saddle, 1, d, 1);
    let gradient = spot
        .gradient
        .ok_or_else(|| SiError::runtime("the saddle gradient is missing"))?;
    let e_ts = match spot.energy.first() {
        Some(value) if value.is_finite() => *value,
        _ => return Err(SiError::runtime("the saddle energy is missing")),
    };
    if gradient.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime("the saddle gradient was not finite"));
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let system = ColdSystem {
        masses,
        x_ts: saddle,
        e_ts,
        molecule,
        periodic: false,
    };
    let grid_map = match arg("--grid-map").as_deref() {
        None | Some("kinetic-moments") => ColdGridMap::KineticMoments,
        Some("cosine-decay") => ColdGridMap::CosineDecay,
        Some("nearest-pole") => ColdGridMap::NearestPole,
        Some(other) => {
            return Err(SiError::value(format!(
                "unknown grid map {other}; expected kinetic-moments, cosine-decay, or nearest-pole"
            )))
        }
    };
    let row = cold_ln_kappa_with_options(
        &mut audited,
        &system,
        beta,
        ColdOptions {
            grid_map,
            ..ColdOptions::default()
        },
    )?;
    let hessian_entries = audited.hessian_entries;
    let forces = row
        .forces
        .checked_add(n_min)
        .and_then(|total| total.checked_add(1))
        .ok_or_else(|| SiError::runtime("force count overflowed"))?;
    let mut minimum_energies = String::new();
    for (i, energy) in energies.iter().enumerate() {
        if i > 0 {
            minimum_energies.push(',');
        }
        minimum_energies.push_str(&format!("{energy:.16e}"));
    }
    let wall_s = started.elapsed().as_secs_f64();
    println!(
        "{{ \"surface\": \"{surface}\", \"temperature\": {temperature}, \"ln_kappa\": {:.16e}, \"bar\": {:.16e}, \"det_bar\": {:.16e}, \"orbit_bar\": {:.16e}, \"roundoff_bar\": {:.16e}, \"symmetry_bar\": {:.16e}, \"forces\": {forces}, \"hvps\": {}, \"action\": {:.16e}, \"log_det\": {:.16e}, \"phase\": {:.16e}, \"log_rot\": {:.16e}, \"log_2sinh\": {:.16e}, \"cosines\": {}, \"rungs\": {}, \"rejected\": {}, \"newton_steps\": {}, \"saddle_hvps\": {}, \"orbit_hvps\": {}, \"det_hvps\": {}, \"det_levels\": {}, \"det_panels\": {}, \"cosine_tail_fraction\": {:.16e}, \"theta_star\": {:.16e}, \"sigma\": {:.16e}, \"minimum_forces\": {n_min}, \"saddle_force\": 1, \"minimum_energies\": [{minimum_energies}], \"wall_s\": {wall_s:.6}, \"hessian_entries\": {hessian_entries} }}",
        row.log_kappa,
        row.bar,
        row.det_bar,
        row.orbit_bar,
        row.roundoff_bar,
        row.symmetry_bar,
        row.hvps,
        row.action,
        row.log_det,
        row.phase,
        row.log_rot,
        row.log_2sinh,
        row.k_count,
        row.rungs,
        row.rejected,
        row.newton_steps,
        row.saddle_hvps,
        row.orbit_hvps,
        row.det_hvps,
        row.det_levels,
        row.det_panels,
        row.cosine_tail_fraction,
        row.theta_star,
        row.sigma,
    );
    Ok(())
}

/// Full ln kappa from the PES, the saddle, and the minima.
///
/// Curvature enters only through `Pes::directional`. This path does not
/// allocate a Hessian.
fn rate_report() -> Result<(), SiError> {
    let surface = required_arg("--surface")?;
    let temperature: f64 = required_arg("--temperature")?
        .parse()
        .map_err(|_| SiError::runtime("temperature is not a number"))?;
    if !(temperature > 0.0) {
        return Err(SiError::runtime("temperature must be positive"));
    }
    let saddle = read_f64(Path::new(&required_arg("--saddle")?))?;
    let minima = read_f64(Path::new(&required_arg("--minima")?))?;
    let started = std::time::Instant::now();
    match surface.as_str() {
        "cbe" => {
            let pes_path = required_arg("--pes")?;
            let mut pes = CbePes::open(Path::new(&pes_path))?;
            rate_row(
                "cbe",
                &mut pes,
                &cbe_masses(),
                true,
                &saddle,
                &minima,
                temperature,
                started,
            )
        }
        "proton" => {
            let mut pes = CoupledWell::new(1.0);
            rate_row(
                "proton",
                &mut pes,
                &coupled_masses(),
                false,
                &saddle,
                &minima,
                temperature,
                started,
            )
        }
        other => Err(SiError::runtime(format!("unknown surface {other}"))),
    }
}

fn gamma2_ladder(run_proton: bool, run_cbe: bool, run_proton_10k: bool) -> Result<(), SiError> {
    use spectral_instanton::{
        cold_ln_kappa, coupled_masses, orbit_wick_chirped_estimate,
        orbit_wick_chirped_reduced_estimate, CbePes, ColdSystem, Gamma2Refusal, Gamma2System, Pes,
        KB_DEFAULT,
    };
    let selected_temperature = match arg("--temperature") {
        Some(value) => Some(
            value
                .parse::<f64>()
                .map_err(|_| SiError::runtime("temperature is not a number"))?,
        ),
        None => None,
    };
    let proton_reactant = if run_proton || run_proton_10k {
        let path = required_arg("--proton-reactant")?;
        let coordinates = read_f64(Path::new(&path))?;
        if coordinates.len() != 2 {
            return Err(SiError::value(
                "the proton reactant file must contain two little-endian f64 values",
            ));
        }
        Some(coordinates)
    } else {
        None
    };
    let proton = |temperature: f64| -> Result<(), SiError> {
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let masses = coupled_masses();
        let x_ts = [0.0, 0.0];
        let mut pes = CoupledWell::new(1.0);
        let saddle = pes.evaluate(&x_ts, 1, x_ts.len(), 0);
        let e_ts = *saddle
            .energy
            .first()
            .ok_or_else(|| SiError::runtime("the proton saddle energy is missing"))?;
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: false,
            periodic: false,
        };
        let row = cold_ln_kappa(&mut pes, &system, beta).map_err(|err| {
            SiError::gamma2(Gamma2Refusal::RatePathNonConverged {
                detail: err.to_string(),
            })
        })?;
        let reactant_seed = match proton_reactant.as_deref() {
            Some(seed) => seed,
            None => {
                return Err(SiError::value(
                    "--proton-reactant is required for proton Gamma2",
                ))
            }
        };
        match orbit_wick_chirped_reduced_estimate(
            &row,
            beta,
            Gamma2System {
                masses: &masses,
                reactant_seed,
            },
            &mut pes,
        ) {
            Ok(_) | Err(SiError::Gamma2(Gamma2Refusal::AsymptoticRate { .. })) => {
                Err(SiError::gamma2(Gamma2Refusal::AsymptoticRate {
                    stage: std::borrow::Cow::Borrowed("gamma2_cli"),
                }))
            }
            Err(other) => Err(other),
        }
    };
    if run_proton {
        for temperature in [400.0_f64, 300.0, 200.0, 150.0, 100.0, 50.0]
            .into_iter()
            .filter(|temperature| {
                selected_temperature.is_none_or(|selected| selected == *temperature)
            })
        {
            proton(temperature)?;
        }
    }
    if run_cbe {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let library = spectral_instanton::locate_cbe_library()?;
        let saddle_path = root.join("testdata/cbe_saddle_x.f64");
        let bytes = std::fs::read(&saddle_path)
            .map_err(|err| SiError::runtime(format!("read saddle: {err}")))?;
        if bytes.len() % 8 != 0 {
            return Err(SiError::value(
                "the saddle file is not a whole number of f64 values",
            ));
        }
        let mut x_ts = Vec::with_capacity(bytes.len() / 8);
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word.copy_from_slice(chunk);
            x_ts.push(f64::from_le_bytes(word));
        }
        let mut pes = CbePes::open(&library)?;
        let spot = pes.evaluate(&x_ts, 1, x_ts.len(), 0);
        let e_ts = match spot.energy.first() {
            Some(energy) => *energy,
            None => return Err(SiError::runtime("the CBE saddle energy is missing")),
        };
        let masses = spectral_instanton::cbe_masses();
        let reactant_path = arg("--reactant")
            .ok_or_else(|| SiError::value("--reactant is required for CBE Gamma2"))?;
        let reactant_bytes = std::fs::read(&reactant_path)
            .map_err(|err| SiError::runtime(format!("read CBE reactant: {err}")))?;
        if reactant_bytes.len() != masses.len() * 8 {
            return Err(SiError::value(
                "the CBE reactant file must contain one little-endian f64 per coordinate",
            ));
        }
        let reactant: Vec<f64> = reactant_bytes
            .chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("exact f64 chunk")))
            .collect();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        for temperature in [150.0_f64, 100.0, 50.0] {
            if selected_temperature.is_some_and(|selected| selected != temperature) {
                continue;
            }
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let row = cold_ln_kappa(&mut pes, &system, beta).map_err(|err| {
                SiError::gamma2(Gamma2Refusal::RatePathNonConverged {
                    detail: err.to_string(),
                })
            })?;
            eprintln!(
                "cbe {temperature} K ln_kappa {:.8e} ln_det {:.8e} cosines {}",
                row.log_kappa, row.log_det, row.k_count
            );
            match orbit_wick_chirped_estimate(
                &row,
                beta,
                Gamma2System {
                    masses: &masses,
                    reactant_seed: &reactant,
                },
                &mut pes,
            ) {
                Ok(_) | Err(SiError::Gamma2(Gamma2Refusal::AsymptoticRate { .. })) => {
                    return Err(SiError::gamma2(Gamma2Refusal::AsymptoticRate {
                        stage: std::borrow::Cow::Borrowed("gamma2_cli"),
                    }));
                }
                Err(other) => return Err(other),
            }
        }
    }
    if run_proton_10k && selected_temperature.is_none_or(|selected| selected == 10.0) {
        proton(10.0)?;
    }
    Ok(())
}

/// What `main` prints when `--nq-max` is present and the next token is not a value.
const NQ_MAX_NEEDS_VALUE: &str = "--nq-max requires a whole-number node ceiling";

/// The `--nq-max` node ceiling of the adaptive shooting grid, if one was given.
///
/// A ceiling of zero admits no grid, so it is refused here instead of after the
/// Hessian work that would reach the first refinement.
fn parse_nq_max(args: &[String]) -> Result<Option<usize>, String> {
    let Some(index) = args.iter().position(|item| item == "--nq-max") else {
        return Ok(None);
    };
    let Some(text) = args.get(index + 1) else {
        return Err(NQ_MAX_NEEDS_VALUE.to_string());
    };
    let ceiling: usize = text
        .parse()
        .map_err(|_| "--nq-max is not a whole number".to_string())?;
    if ceiling == 0 {
        return Err("--nq-max must be at least 1: a zero node ceiling admits no grid".to_string());
    }
    Ok(Some(ceiling))
}

fn gamma2_or_exit(result: Result<(), SiError>) {
    if let Err(err) = result {
        eprintln!("{err}");
        std::process::exit(2);
    }
}

fn con_fixed_atoms(con: &Con) -> Result<Vec<bool>, SiError> {
    let mut out = Vec::with_capacity(con.fixed.len());
    for (atom, &mask) in con.fixed.iter().enumerate() {
        match mask {
            [false, false, false] => out.push(false),
            [true, true, true] => out.push(true),
            _ => {
                return Err(SiError::value(format!(
                    "atom {atom} has unsupported partial fixed mask {mask:?}"
                )))
            }
        }
    }
    Ok(out)
}

fn parse_and_canonicalize_temperatures(spec: &str) -> Result<Vec<f64>, SiError> {
    let mut temperatures: Vec<f64> = Vec::new();
    for tok in spec.split(',').filter(|s| !s.trim().is_empty()) {
        let t: f64 = tok
            .trim()
            .parse()
            .map_err(|_| SiError::value(format!("invalid temperature {tok}")))?;
        if !t.is_finite() || t <= 0.0 {
            return Err(SiError::value(format!(
                "temperature must be positive, got {t}"
            )));
        }
        temperatures.push(t);
    }
    if temperatures.is_empty() {
        return Err(SiError::value("no temperatures specified"));
    }
    // Canonicalize descending (warm -> cold) so continuation and policy checks
    // are independent of input order.
    temperatures.sort_by(|a, b| b.total_cmp(a));
    for pair in temperatures.windows(2) {
        if pair[0] == pair[1] {
            return Err(SiError::value(format!(
                "duplicate temperature {:.6} K in temperature ladder",
                pair[0]
            )));
        }
    }
    Ok(temperatures)
}

/// Reactant `ln(2 sinh)` from the model about to enter this temperature's ln κ.
///
/// A spectrum taken before later training is a different model. `log_2sinh`
/// of the reactant does not cancel in the rate, so it is read again here.
fn live_reactant_log_2sinh<P: Pes>(
    pes: &mut P,
    x_r: &[f64],
    masses: &[f64],
    beta: f64,
    motion: spectral_instanton::ExternalMotion,
) -> Result<(f64, VibrationalSpectrum), SiError> {
    pes.set_phase(Phase::Surrogate);
    let spec = vibrational_spectrum(pes, x_r, masses, true)?;
    let rigid = reactant_rigid_count(motion, masses.len())?;
    let sum = reactant_log_2sinh(&spec.eigenvalues, beta, rigid)?;
    Ok((sum, spec))
}

fn orbit_artifact_stem(sample: usize, temp_k: f64) -> String {
    format!("orbit_s{sample}_T{temp_k:.6}_{:016x}", temp_k.to_bits())
}

fn diffusion_cm2_s_from_ln_k_s(ln_k_s: f64) -> Result<f64, SiError> {
    if !ln_k_s.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    let diff_cm2_s = TA_H_DIFFUSION_FACTOR_CM2 * ln_k_s.exp();
    if !diff_cm2_s.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(diff_cm2_s)
}

fn con_atomic_numbers(con: &Con) -> Result<Vec<i32>, SiError> {
    let mut out = Vec::with_capacity(con.symbols.len());
    for (idx, sym) in con.symbols.iter().enumerate() {
        let z = cpmd::atomic_number(sym);
        if z <= 0 {
            return Err(SiError::value(format!(
                "unknown chemical symbol {sym:?} at atom {idx}"
            )));
        }
        out.push(z);
    }
    Ok(out)
}

/// A rate below the crossover temperature, as `ln k` with its bar.
struct LadderRate {
    kelvin: f64,
    ln_k: f64,
    bar: f64,
}

/// What `warning` says about a `rate` that is above a rate of the same ladder at a higher
/// temperature by more than both bars. Of several it names the one that is exceeded most.
fn rise_on_cooling(warmer: &[LadderRate], rate: &LadderRate) -> Option<String> {
    let beyond = |other: &LadderRate| rate.ln_k - other.ln_k - other.bar - rate.bar;
    let other = warmer
        .iter()
        .filter(|other| beyond(other) > 0.0)
        .max_by(|a, b| beyond(a).total_cmp(&beyond(b)))?;
    Some(format!(
        "ln k is {:.2} above the one at {} K, more than both bars: the learned surface is wrong, or it is the instanton formula itself, whose rate can rise on cooling far below the crossover temperature when both wells are equally deep",
        rate.ln_k - other.ln_k,
        other.kelvin
    ))
}

fn run_dft_ta_h() -> Result<bool, SiError> {
    let capi = PathBuf::from(arg("--capi").ok_or_else(|| SiError::value("--capi required"))?);
    let reactant_path =
        PathBuf::from(arg("--reactant").ok_or_else(|| SiError::value("--reactant required"))?);
    let saddle_path =
        PathBuf::from(arg("--saddle").ok_or_else(|| SiError::value("--saddle required"))?);
    let product_path =
        PathBuf::from(arg("--product").ok_or_else(|| SiError::value("--product required"))?);
    let out = PathBuf::from(arg("--out").unwrap_or_else(|| "ta-h-out".to_string()));
    fs::create_dir_all(&out).map_err(|err| SiError::runtime(format!("create out dir: {err}")))?;

    let dft_cmd = arg("--dft-cmd");
    let dft_sock = arg("--dft-sock");
    if dft_cmd.is_none() && dft_sock.is_none() {
        return Err(SiError::value("--dft-cmd or --dft-sock is required"));
    }

    let temps_str =
        arg("--temperatures").unwrap_or_else(|| "300,250,200,160,140,120,100".to_string());
    let temperatures = parse_and_canonicalize_temperatures(&temps_str)?;

    let samples: usize = arg("--samples")
        .map(|s| s.parse().map_err(|_| SiError::value("invalid --samples")))
        .transpose()?
        .unwrap_or(6);
    if samples == 0 {
        return Err(SiError::value("--samples must be >= 1"));
    }
    let anchor_shells: Option<usize> = arg("--anchor-shells")
        .map(|s| {
            s.parse()
                .map_err(|_| SiError::value("invalid --anchor-shells"))
        })
        .transpose()?;
    if matches!(anchor_shells, Some(0)) {
        return Err(SiError::value("--anchor-shells must be >= 1"));
    }
    let gradient_noise = parse_gradient_noise(arg("--gradient-noise").as_deref(), 1.94469e-4)?;
    let gp_max_iter: i32 = arg("--gp-max-iter")
        .map(|s| {
            s.parse()
                .map_err(|_| SiError::value("invalid --gp-max-iter"))
        })
        .transpose()?
        .unwrap_or(400);
    let surrogate_passes: usize = arg("--surrogate-passes")
        .map(|s| {
            s.parse()
                .map_err(|_| SiError::value("invalid --surrogate-passes"))
        })
        .transpose()?
        .unwrap_or(8);

    let td1 = con_or_exit(read_con(&reactant_path));
    let ts = con_or_exit(read_con(&saddle_path));
    let td2 = con_or_exit(read_con(&product_path));
    let td1_fixed = con_fixed_atoms(&td1)?;
    let ts_fixed = con_fixed_atoms(&ts)?;
    let td2_fixed = con_fixed_atoms(&td2)?;
    let td1_z = con_atomic_numbers(&td1)?;
    let ts_z = con_atomic_numbers(&ts)?;
    let td2_z = con_atomic_numbers(&td2)?;

    let td1_frame = CrystalFrame {
        box_a: td1.box_a,
        angles_deg: td1.angles_deg,
        symbols: &td1.symbols,
        fixed: &td1_fixed,
        masses_amu: &td1.masses_amu,
        atomic_nrs: &td1_z,
        positions_a: &td1.positions_a,
    };
    let ts_frame = CrystalFrame {
        box_a: ts.box_a,
        angles_deg: ts.angles_deg,
        symbols: &ts.symbols,
        fixed: &ts_fixed,
        masses_amu: &ts.masses_amu,
        atomic_nrs: &ts_z,
        positions_a: &ts.positions_a,
    };
    let td2_frame = CrystalFrame {
        box_a: td2.box_a,
        angles_deg: td2.angles_deg,
        symbols: &td2.symbols,
        fixed: &td2_fixed,
        masses_amu: &td2.masses_amu,
        atomic_nrs: &td2_z,
        positions_a: &td2.positions_a,
    };
    let layout = CrystalLayout::from_frames(ts_frame, &[td1_frame, td2_frame], anchor_shells)?;
    let d = layout.n_mobile_dof();
    let masses = layout.masses_au.clone();
    // Fixed anchors remove the cell's rigid symmetry. A fully mobile cell stays periodic.
    let motion = cell_motion(layout.n_atoms, layout.mobile_atoms.len())?;
    let m_min = masses.iter().copied().fold(f64::INFINITY, f64::min);

    let x_ts = layout.mobile_bohr(&ts.positions_a, &ts.positions_a)?;
    let x_r = layout.mobile_bohr(&td1.positions_a, &ts.positions_a)?;
    let x_p = layout.mobile_bohr(&td2.positions_a, &ts.positions_a)?;

    let t_min = *temperatures
        .last()
        .ok_or_else(|| SiError::value("no temperatures specified"))?;
    let beta_coldest = 1.0 / (KB_DEFAULT * t_min);

    let mut rows: Vec<String> = Vec::new();
    let mut rates = 0usize;

    for sample in 0..samples {
        let started = Instant::now();
        let mut one_sample = || -> Result<(), SiError> {
            let log_path = out.join(format!("dft-calls-s{sample}.jsonl"));
            let truth = match (&dft_cmd, &dft_sock) {
                (Some(cmd), _) => {
                    let sock = out.join(format!("dft-worker-s{sample}.sock"));
                    DftPes::spawn_command(cmd, &sock, layout.clone(), Some(&log_path))?
                }
                (None, Some(sock)) => {
                    DftPes::connect_socket(Path::new(sock), layout.clone(), Some(&log_path))?
                }
                (None, None) => {
                    return Err(SiError::runtime("--dft-cmd or --dft-sock is required"))
                }
            };

            let mut mid1 = vec![0.0; d];
            let mut mid2 = vec![0.0; d];
            for ((m1, m2), ((&xr, &xts), &xp)) in mid1
                .iter_mut()
                .zip(&mut mid2)
                .zip(x_r.iter().zip(&x_ts).zip(&x_p))
            {
                *m1 = 0.5 * (xr + xts);
                *m2 = 0.5 * (xts + xp);
            }
            let mut init_xs = Vec::with_capacity(5 * d);
            init_xs.extend_from_slice(&x_r);
            init_xs.extend_from_slice(&mid1);
            init_xs.extend_from_slice(&x_ts);
            init_xs.extend_from_slice(&mid2);
            init_xs.extend_from_slice(&x_p);

            let mut truth_mut = truth;
            let init_eval = truth_mut.try_evaluate(&init_xs, 5, d, 1)?;
            let e_r = init_eval.energy[0];
            let e_ts = init_eval.energy[2];
            let barrier_ha = e_ts - e_r;
            if !barrier_ha.is_finite() || barrier_ha <= 0.0 {
                return Err(SiError::runtime(
                    "saddle energy is not above reactant energy",
                ));
            }
            let hop_dist_bohr: f64 = x_ts
                .iter()
                .zip(&x_r)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            if !hop_dist_bohr.is_finite() || hop_dist_bohr <= 0.0 {
                return Err(SiError::runtime("saddle and reactant geometries coincide"));
            }

            let gp_sigma2 = gradient_noise * gradient_noise;
            let gp_jitter = gp_sigma2 * f64::EPSILON.sqrt();
            let mut pes = GpCurvaturePes::without_saddle_hessian(
                truth_mut,
                &capi,
                &x_ts,
                e_ts,
                &layout.gp_spec(),
                HillPolicy::Gp,
                |cfg| {
                    cfg.max_iter = gp_max_iter;
                    cfg.sigma2 = gp_sigma2;
                    cfg.jitter_sigma2 = gp_jitter;
                },
            )?;
            pes.set_full_gradient_hook(|oracle, x| oracle.full_gradient_for(x));
            let (major, minor) = pes.abi_version()?;
            let gpridge_abi = format!("{major}.{minor}");

            let mut init_full_g = Vec::with_capacity(5 * layout.n_total_dof());
            for i in 0..5 {
                let fg = pes
                    .oracle()
                    .full_gradient_for(&init_xs[i * d..(i + 1) * d])?;
                init_full_g.extend_from_slice(&fg);
            }
            pes.learn_full_points(&init_xs, 5, &init_eval.energy, &init_full_g)?;
            pes.stats.true_energy_calls += 5;
            pes.stats.true_gradient_calls += 5;

            let delta_probe = probe_displacement_bohr(gradient_noise, hop_dist_bohr, barrier_ha)?;

            // An unsettled refinement is `Err`. No temperature row is written after that.
            let refine_ts = active_curvature_refine(
                &mut pes,
                &x_ts,
                &masses,
                delta_probe,
                gradient_noise,
                beta_coldest,
                Some(1),
            )?;
            let refine_r = active_curvature_refine(
                &mut pes,
                &x_r,
                &masses,
                delta_probe,
                gradient_noise,
                beta_coldest,
                Some(0),
            )?;
            eprintln!(
            "sample {sample}: initial 5 bridge + {} TS probes (settled={}, passes={}, ratio={:.3}) + {} reactant probes (settled={}, passes={}, ratio={:.3}) -> {} DFT calls",
            refine_ts.probes_added,
            refine_ts.settled,
            refine_ts.passes_run,
            refine_ts.worst_ratio,
            refine_r.probes_added,
            refine_r.settled,
            refine_r.passes_run,
            refine_r.worst_ratio,
            pes.oracle().calls()
        );

            pes.set_phase(Phase::Surrogate);
            let spec_ts = vibrational_spectrum(&mut pes, &x_ts, &masses, true)?;
            let spec_r = vibrational_spectrum(&mut pes, &x_r, &masses, true)?;
            let mut hvp_total: u64 = spec_ts
                .products
                .checked_add(spec_r.products)
                .ok_or_else(|| SiError::runtime("HVP count overflowed"))?;

            let (_, unstable_opt) = spectrum_log_2sinh(&spec_ts.eigenvalues, beta_coldest, 1)?;
            let lambda_0 = unstable_opt
                .ok_or_else(|| SiError::runtime("missing unstable saddle eigenvalue"))?;
            let rigid = reactant_rigid_count(motion, masses.len())?;
            let _ = reactant_log_2sinh(&spec_r.eigenvalues, beta_coldest, rigid)?;

            let mut mode = vec![0.0; d];
            let mut norm_mode = 0.0_f64;
            for ((slot, &ev), &m) in mode
                .iter_mut()
                .zip(&spec_ts.eigenvectors_mw[0])
                .zip(&masses)
            {
                *slot = ev / m.sqrt();
                norm_mode += *slot * *slot;
            }
            norm_mode = norm_mode.sqrt();
            if !norm_mode.is_finite() || norm_mode <= 0.0 {
                return Err(SiError::runtime("unstable mode norm vanished"));
            }
            for v in &mut mode {
                *v /= norm_mode;
            }
            let jet = pes.directional(&x_ts, &mode)?;
            hvp_total = hvp_total
                .checked_add(1)
                .ok_or_else(|| SiError::runtime("HVP count overflowed"))?;
            let rayleigh: f64 = mode.iter().zip(&jet.value).map(|(c, p)| c * p).sum();
            if !rayleigh.is_finite() || rayleigh >= 0.0 {
                return Err(SiError::runtime(format!(
                    "unstable saddle Rayleigh quotient is not negative: {rayleigh:.6e}"
                )));
            }
            let beta_c = (2.0 * std::f64::consts::PI) / (-lambda_0).sqrt();
            let t_cross = 1.0 / (KB_DEFAULT * beta_c);
            eprintln!(
                "sample {sample}: barrier={:.6} eV, Tc={t_cross:.2} K, DFT calls={}",
                barrier_ha / HARTREE_PER_EV,
                pes.oracle().calls()
            );

            let mut prev_inst: Option<(Vec<f64>, usize, f64)> = None;
            let mut prev_hill_nodes = 8usize;
            let mut warmer: Vec<LadderRate> = Vec::new();

            // How well the saddle is known before an orbit adds forces to the surface.
            let mut saddle_errors = Vec::with_capacity(temperatures.len());
            for &temp in &temperatures {
                let beta = 1.0 / (KB_DEFAULT * temp);
                saddle_errors.push(learned_log_2sinh_error(
                    &mut pes,
                    &x_ts,
                    &masses,
                    &spec_ts,
                    beta,
                    1,
                    gradient_noise,
                    delta_probe,
                ));
            }

            for (&temp, saddle_error) in temperatures.iter().zip(saddle_errors) {
                let t_start = Instant::now();
                let dft_before = pes.oracle().calls();
                let beta = 1.0 / (KB_DEFAULT * temp);
                let one_row = || -> Result<String, SiError> {
                    let saddle_error = saddle_error?;

                    if beta <= beta_c {
                        let (log_2sinh_ts, _) = spectrum_log_2sinh(&spec_ts.eigenvalues, beta, 1)?;
                        let (log_2sinh_r, spec_r) =
                            live_reactant_log_2sinh(&mut pes, &x_r, &masses, beta, motion)?;
                        hvp_total = hvp_total
                            .checked_add(spec_r.products)
                            .ok_or_else(|| SiError::runtime("HVP count overflowed"))?;
                        let ln_k_qtst = -(2.0 * std::f64::consts::PI * beta).ln() + log_2sinh_r
                            - log_2sinh_ts
                            - beta * barrier_ha;
                        let ln_k_s = ln_k_qtst - AU_TIME_S.ln();
                        let ln_k_bar = saddle_error
                            + learned_log_2sinh_error(
                                &mut pes,
                                &x_r,
                                &masses,
                                &spec_r,
                                beta,
                                rigid,
                                gradient_noise,
                                delta_probe,
                            )?;
                        let (status, warning) = status_of_a_numerical_bar(0.0, ln_k_bar);
                        let diff_cm2_s = diffusion_cm2_s_from_ln_k_s(ln_k_s)?;
                        let dft_total = pes.oracle().calls();
                        let dft_delta = dft_total - dft_before;
                        return Ok(format!(
                    "  {{\"sample\":{sample},\"n_samples\":{samples},\"repetition_mode\":\"serial\",\"gpridge_abi\":\"{gpridge_abi}\",\"temperature_K\":{temp},\"regime\":\"qtst\",\"t_cross_K\":{t_cross:.4},\"barrier_ev\":{:.6},\"ln_k_qtst_s\":{ln_k_s:.9},\"ln_kappa\":0.0,\"ln_k_s\":{ln_k_s:.9},\"ln_k_bar\":{ln_k_bar:.3e},\"status\":\"{status}\",\"warning\":\"{warning}\",\"D_cm2_s\":{diff_cm2_s:.9e},\"dft_calls_total\":{dft_total},\"dft_calls_stage\":{dft_delta},\"hvps_total\":{hvp_total},\"wall_s\":{:.6},\"total_wall_s\":{:.6},\"hessian_entries\":0}}",
                    barrier_ha / HARTREE_PER_EV,
                    t_start.elapsed().as_secs_f64(),
                    started.elapsed().as_secs_f64(),
                ));
                    }

                    let noise_floor = beta * gradient_noise / m_min.sqrt();
                    let tol = action_tolerance() + noise_floor;
                    let mut counter = CallCounter::default();

                    pes.set_phase(Phase::Surrogate);
                    let surr_seed = match &prev_inst {
                        None => OrbitSeed::Saddle {
                            x_ts: &x_ts,
                            rayleigh,
                            mode: &mode,
                        },
                        Some((coeff, k_prev, beta_prev)) => OrbitSeed::OrbitAt {
                            coeff,
                            k: *k_prev,
                            beta_from: *beta_prev,
                        },
                    };
                    let initial_inst = solve_orbit_with(
                        &surr_seed,
                        &OrbitFrame {
                            masses: &masses,
                            motion,
                        },
                        e_ts,
                        beta,
                        &mut pes,
                        &mut counter,
                        action_tolerance(),
                        &OrbitOptions::default(),
                    )?;
                    let seed_orbit = OrbitSeed::Orbit {
                        coeff: &initial_inst.coeff,
                        k: initial_inst.k_count,
                    };
                    let (inst, gmax) = surrogate_orbit(
                        &seed_orbit,
                        &masses,
                        motion,
                        e_ts,
                        beta,
                        &mut pes,
                        &mut counter,
                        tol,
                        surrogate_passes,
                        &OrbitOptions::default(),
                        |pass, orbit, res| {
                            eprintln!(
                                "Ta+H {temp} K pass {pass}: k={} true_res={res:.3e} tol={tol:.3e}",
                                orbit.k_count
                            );
                        },
                    )?;
                    let final_inst = if gmax <= tol {
                        inst
                    } else {
                        pes.set_freeze_learning(true);
                        pes.set_phase(Phase::Orbit);
                        let direct_res = solve_orbit_with(
                            &OrbitSeed::Orbit {
                                coeff: &inst.coeff,
                                k: inst.k_count,
                            },
                            &OrbitFrame {
                                masses: &masses,
                                motion,
                            },
                            e_ts,
                            beta,
                            &mut pes,
                            &mut counter,
                            tol,
                            &OrbitOptions::default(),
                        );
                        pes.set_freeze_learning(false);
                        direct_res?
                    };

                    let k = final_inst.k_count;

                    // Heuristic active variance probing at turning points [0, beta/2] and beta/4.
                    let probe_times = [0.0, 0.25 * beta, 0.5 * beta];
                    let probe_geoms = cosine_path(&final_inst.coeff, k, d, beta, &probe_times);
                    let mut refinement_err_u = vec![refine_ts.err_u_sum];
                    for (idx, tau) in probe_times.iter().enumerate() {
                        let node_x = &probe_geoms[idx * d..(idx + 1) * d];
                        let refine_node = active_curvature_refine(
                            &mut pes,
                            node_x,
                            &masses,
                            delta_probe,
                            gradient_noise,
                            beta,
                            None,
                        )?;
                        refinement_err_u.push(refine_node.err_u_sum);
                        eprintln!(
                    "Ta+H {temp} K tau={tau:.1} active probes: {} (settled={}, passes={}, ratio={:.3})",
                    refine_node.probes_added,
                    refine_node.settled,
                    refine_node.passes_run,
                    refine_node.worst_ratio
                );
                    }

                    let min_nq =
                        hill_grid(&final_inst.coeff, k, d, &masses, beta, action_tolerance())?
                            .max(prev_hill_nodes);
                    let hill_verify_tol = action_tolerance() + noise_floor;
                    let hill_orbit = HillVerifyOrbit {
                        coeff: &final_inst.coeff,
                        correction: &final_inst.correction,
                        k_count: k,
                        beta,
                        masses: &masses,
                        min_nq,
                        tol: hill_verify_tol,
                        motion,
                    };
                    let orbit_curvature = learn_curvature_along_orbit(
                        &mut pes,
                        &hill_orbit,
                        gradient_noise,
                        delta_probe,
                        &mut counter,
                    )?;
                    refinement_err_u.push(orbit_curvature.error);
                    eprintln!(
                        "Ta+H {temp} K curvature along the orbit: error {:.3e} = deviation {:.3e} + noise {:.3e} + beside the slope {:.3e}, {} forces",
                        orbit_curvature.error,
                        orbit_curvature.deviation,
                        orbit_curvature.noise,
                        orbit_curvature.beside,
                        orbit_curvature.forces
                    );

                    // Orbit training changed the surface. The product taken before
                    // solve_orbit cancels in ln k and is not the product in ln κ.
                    pes.set_freeze_learning(true);
                    pes.set_phase(Phase::Surrogate);
                    let spec_ts_live = vibrational_spectrum(&mut pes, &x_ts, &masses, true)?;
                    hvp_total = hvp_total
                        .checked_add(spec_ts_live.products)
                        .ok_or_else(|| SiError::runtime("HVP count overflowed"))?;
                    let (log_2sinh_ts, _) = spectrum_log_2sinh(&spec_ts_live.eigenvalues, beta, 1)?;
                    let (log_2sinh_r, spec_r) =
                        live_reactant_log_2sinh(&mut pes, &x_r, &masses, beta, motion)?;
                    // The rate has the well of this surface, so the bar has its error.
                    refinement_err_u.push(learned_log_2sinh_error(
                        &mut pes,
                        &x_r,
                        &masses,
                        &spec_r,
                        beta,
                        rigid,
                        gradient_noise,
                        delta_probe,
                    )?);
                    hvp_total = hvp_total
                        .checked_add(spec_r.products)
                        .ok_or_else(|| SiError::runtime("HVP count overflowed"))?;
                    let ln_k_qtst = -(2.0 * std::f64::consts::PI * beta).ln() + log_2sinh_r
                        - log_2sinh_ts
                        - beta * barrier_ha;

                    let (kinetic, b_int) =
                        kinetic_integrals(&final_inst.coeff, k, d, beta, &masses);
                    pes.set_phase(Phase::Hill);
                    let VerifiedHill {
                        ratio,
                        products: hill_hvps,
                        nodes: hill_nodes,
                        grid_gap: hill_grid_gap,
                        orbit_response,
                        ..
                    } = verified_hill_ratio(&mut pes, &hill_orbit, &mut counter)?;
                    // `spec_ts` is the spectrum taken before orbit training. The
                    // published bar includes that product's shift against the surface
                    // Hill just used, which has to lie inside its error, and what the
                    // residual of the orbit that was kept does to the action, the
                    // determinant and the phase.
                    let orbit_charge = final_inst
                        .action_change
                        .map(|change| change.abs() + orbit_response.charge());
                    let (certification, published) = certify_production_saddle(
                        hill_grid_gap,
                        hill_verify_tol,
                        &refinement_err_u,
                        hill_verify_tol,
                        beta,
                        &spec_ts.eigenvalues,
                        &spec_ts_live.eigenvalues,
                        saddle_error,
                        orbit_charge,
                    )?;
                    pes.set_freeze_learning(false);
                    let accepted = certification.accepted();
                    let certification_status = certification.status();
                    prev_hill_nodes = hill_nodes;
                    hvp_total = hvp_total
                        .checked_add(counter.hessian)
                        .and_then(|v| v.checked_add(hill_hvps))
                        .ok_or_else(|| SiError::runtime("HVP count overflowed"))?;

                    pes.set_phase(Phase::Orbit);
                    let m = dealias_m(k);
                    let action = potential_integral(
                        &final_inst.coeff,
                        k,
                        beta,
                        &mut pes,
                        &mut counter,
                        e_ts,
                        m,
                    )? + kinetic;
                    let phase = thermal_phase(b_int)?;
                    let ln_kappa =
                        ln_kappa_from_ts_product(ratio.raw, phase, log_2sinh_ts, action)?;
                    let ln_k_au = ln_k_qtst + ln_kappa;
                    let ln_k_s = ln_k_au - AU_TIME_S.ln();
                    if !action.is_finite()
                        || !phase.is_finite()
                        || !ln_kappa.is_finite()
                        || !ln_k_s.is_finite()
                    {
                        return Err(SiError::NonFiniteCurvature);
                    }
                    let diff_cm2_s = diffusion_cm2_s_from_ln_k_s(ln_k_s)?;

                    // Persist orbit artifacts after bordered-Hill verification. `accepted`
                    // is the 1e-4 certification bar. A gap inside the noise allowance only
                    // is not certified.
                    let orbit_stem = orbit_artifact_stem(sample, temp);
                    save_f64_or_exit(
                        &out.join(format!("{orbit_stem}_coeff_bohr.f64")),
                        &final_inst.coeff,
                    );
                    let mut coeff_csv = String::from("mode,dof,coeff_bohr\n");
                    for mode_idx in 0..k {
                        for dof_idx in 0..d {
                            coeff_csv.push_str(&format!(
                                "{mode_idx},{dof_idx},{:.17e}\n",
                                final_inst.coeff[mode_idx * d + dof_idx]
                            ));
                        }
                    }
                    fs::write(out.join(format!("{orbit_stem}_coeff_bohr.csv")), coeff_csv)
                        .map_err(|err| SiError::runtime(format!("write orbit csv: {err}")))?;
                    fs::write(out.join(format!("{orbit_stem}_k.txt")), format!("{k}\n"))
                        .map_err(|err| SiError::runtime(format!("write orbit k: {err}")))?;
                    let orbit_meta = format!(
                "{{\"sample\":{sample},\"temperature_K\":{temp},\"orbit_stem\":\"{orbit_stem}\",\"k_count\":{k},\"n_dof\":{d},\"hill_nodes\":{hill_nodes},\"hill_modes\":{},\"n_negative_kept\":{},\"hill_grid_gap\":{hill_grid_gap:.6e},\"published_bar\":{published:.6e},\"rate_policy\":\"rise_on_cooling_is_a_warning\",\"accepted\":{accepted},\"certification\":\"{certification_status}\"}}\n",
                ratio.modes, ratio.n_negative_kept
            );
                    fs::write(out.join(format!("{orbit_stem}_meta.json")), orbit_meta)
                        .map_err(|err| SiError::runtime(format!("write orbit meta: {err}")))?;

                    let (status, mut warning) = status_of_a_numerical_bar(ln_kappa, published);
                    let rate = LadderRate {
                        kelvin: temp,
                        ln_k: ln_k_s,
                        bar: published,
                    };
                    if let Some(rise) = rise_on_cooling(&warmer, &rate) {
                        warning = format!("{warning}; {rise}");
                    }
                    let dft_total = pes.oracle().calls();
                    let dft_delta = dft_total - dft_before;
                    let row = format!(
                "  {{\"sample\":{sample},\"n_samples\":{samples},\"repetition_mode\":\"serial\",\"gpridge_abi\":\"{gpridge_abi}\",\"temperature_K\":{temp},\"orbit_stem\":\"{orbit_stem}\",\"regime\":\"instanton\",\"rate_policy\":\"rise_on_cooling_is_a_warning\",\"t_cross_K\":{t_cross:.4},\"barrier_ev\":{:.6},\"cosines\":{k},\"hill_nodes\":{hill_nodes},\"hill_modes\":{},\"n_negative_kept\":{},\"ln_k_qtst_s\":{:.9},\"ln_kappa\":{ln_kappa:.9},\"action\":{action:.9},\"ln_det\":{:.9},\"hill_bar\":{published:.3e},\"orbit_curvature_bar\":{:.3e},\"hill_third_order\":{:.3e},\"phase\":{phase:.9},\"ln_k_s\":{ln_k_s:.9},\"ln_k_bar\":{published:.3e},\"status\":\"{status}\",\"warning\":\"{warning}\",\"D_cm2_s\":{diff_cm2_s:.9e},\"dft_calls_total\":{dft_total},\"dft_calls_stage\":{dft_delta},\"hvps_total\":{hvp_total},\"wall_s\":{:.6},\"total_wall_s\":{:.6},\"hessian_entries\":0,\"accepted\":{accepted},\"certification\":\"{certification_status}\"}}",
                barrier_ha / HARTREE_PER_EV,
                ratio.modes,
                ratio.n_negative_kept,
                ln_k_qtst - AU_TIME_S.ln(),
                ratio.raw,
                orbit_curvature.error,
                ratio.third_order.abs(),
                t_start.elapsed().as_secs_f64(),
                started.elapsed().as_secs_f64(),
            );
                    warmer.push(rate);
                    prev_inst = Some((final_inst.coeff, k, beta));
                    Ok(row)
                };
                match one_row() {
                    Ok(row) => {
                        rates += 1;
                        rows.push(row);
                    }
                    Err(error) => {
                        pes.set_freeze_learning(false);
                        eprintln!("sample {sample}: {temp} K refused: {error}");
                        let dft_total = pes.oracle().calls();
                        let dft_delta = dft_total - dft_before;
                        let regime = if beta <= beta_c { "qtst" } else { "instanton" };
                        let refusal = serde_json::Value::from(error.to_string());
                        rows.push(format!(
                        "  {{\"sample\":{sample},\"n_samples\":{samples},\"repetition_mode\":\"serial\",\"gpridge_abi\":\"{gpridge_abi}\",\"temperature_K\":{temp},\"regime\":\"{regime}\",\"t_cross_K\":{t_cross:.4},\"barrier_ev\":{:.6},\"ln_k_s\":null,\"ln_k_bar\":null,\"status\":\"refused\",\"refusal\":{refusal},\"dft_calls_total\":{dft_total},\"dft_calls_stage\":{dft_delta},\"hvps_total\":{hvp_total},\"wall_s\":{:.6},\"total_wall_s\":{:.6}}}",
                        barrier_ha / HARTREE_PER_EV,
                        t_start.elapsed().as_secs_f64(),
                        started.elapsed().as_secs_f64(),
                    ));
                    }
                }
            }
            Ok(())
        };
        // An error here comes from before the first temperature of the sample.
        match one_sample() {
            Err(error) if sample > 0 => {
                eprintln!("sample {sample} refused: {error}");
                let refusal = serde_json::Value::from(error.to_string());
                for temp in &temperatures {
                    rows.push(format!(
                        "  {{\"sample\":{sample},\"n_samples\":{samples},\"repetition_mode\":\"serial\",\"temperature_K\":{temp},\"ln_k_s\":null,\"ln_k_bar\":null,\"status\":\"refused\",\"refusal\":{refusal}}}",
                    ));
                }
            }
            result => result?,
        }
    }
    let rows_json = format!("[\n{}\n]\n", rows.join(",\n"));
    fs::write(out.join("ta_h_results.json"), &rows_json)
        .map_err(|err| SiError::runtime(format!("write ta_h_results.json: {err}")))?;
    println!("{rows_json}");
    Ok(rates > 0)
}

/// `--hill-modes` and `--hill-tol` change only the CPMD path. `--nq-max` is
/// the shooting-grid ceiling on that path and on `--ladder`; `--dft` refuses it.
fn refuse_unused_cpmd_flags(command: &str, args: &[String]) -> Result<(), SiError> {
    let flags: &[&str] = if command == "--ladder" {
        &["--hill-modes", "--hill-tol"]
    } else {
        &["--nq-max", "--hill-modes", "--hill-tol"]
    };
    for flag in flags {
        if args.iter().any(|item| item == flag) {
            return Err(SiError::value(format!(
                "{flag} does not apply to {command}"
            )));
        }
    }
    Ok(())
}

/// A CPMD displacement must be a positive finite angstrom length of at most
/// one angstrom, and `step * BOHR_PER_ANGSTROM` must be a positive finite bohr length.
///
/// One angstrom is the largest central-difference probe this command accepts.
/// The default probe is 0.005 angstrom. A step such as `1e308` is finite in
/// angstrom and overflows the bohr product. Dividing by that infinite step
/// stores a zero quotient, so the step is refused before a displaced geometry
/// is built.
fn require_positive_fd_step(step: f64) -> Result<(), SiError> {
    if !step.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the CPMD displacement in angstrom"),
        });
    }
    if step <= 0.0 {
        return Err(SiError::value(
            "the CPMD displacement in angstrom is not positive",
        ));
    }
    let h = step * BOHR_PER_ANGSTROM;
    if !h.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the CPMD displacement in bohr"),
        });
    }
    if h <= 0.0 {
        return Err(SiError::value(
            "the CPMD displacement in bohr is not positive",
        ));
    }
    if step > 1.0 {
        return Err(SiError::value(
            "the CPMD displacement in angstrom is above 1",
        ));
    }
    Ok(())
}

fn parse_fd_step(text: Option<String>) -> Result<f64, SiError> {
    let Some(text) = text else {
        return Ok(0.005);
    };
    let step = text
        .parse::<f64>()
        .map_err(|_| SiError::value("the CPMD displacement in angstrom is not a number"))?;
    require_positive_fd_step(step)?;
    Ok(step)
}

fn positive_finite_masses(masses: &[f64]) -> Result<(), SiError> {
    for mass in masses {
        if !mass.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a mobile mass"),
            });
        }
        if *mass <= 0.0 {
            return Err(SiError::value("a mobile mass is not positive"));
        }
    }
    Ok(())
}

/// Fractions of one period, each once, scaled by `beta`.
///
/// An empty list is refused. A fraction outside `[0, 1]` is refused rather
/// than wrapped. A repeated fraction is refused and is not dropped. The
/// scaled times are refused when they are not finite, lie outside `[0, β]`,
/// or collide.
fn finite_times(fractions: &[f64], beta: f64, quantity: &'static str) -> Result<Vec<f64>, SiError> {
    if fractions.is_empty() {
        return Err(SiError::value("a time fraction is missing"));
    }
    if fractions.iter().any(|value| !value.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed(quantity),
        });
    }
    if !beta.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the imaginary-time period"),
        });
    }
    if beta <= 0.0 {
        return Err(SiError::value("the imaginary-time period is not positive"));
    }
    for fraction in fractions {
        if *fraction < 0.0 || *fraction > 1.0 {
            return Err(SiError::value("a time fraction lies outside one period"));
        }
    }
    for (index, fraction) in fractions.iter().enumerate() {
        if fractions[..index].contains(fraction) {
            return Err(SiError::value("a time fraction is repeated"));
        }
    }
    let tau: Vec<f64> = fractions.iter().map(|fraction| fraction * beta).collect();
    if tau.iter().any(|value| !value.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed(quantity),
        });
    }
    for time in &tau {
        if *time < 0.0 || *time > beta {
            return Err(SiError::value("an imaginary time lies outside one period"));
        }
    }
    for (index, time) in tau.iter().enumerate() {
        if tau[..index].contains(time) {
            return Err(SiError::value("an imaginary time is repeated"));
        }
    }
    Ok(tau)
}

/// Path, mass-weighted velocity, and masses at fractions of `beta`. No surface call.
fn write_path_samples(
    coeff: &[f64],
    k: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    fractions_path: &Path,
    out: &Path,
) -> Result<(), SiError> {
    positive_finite_masses(masses)?;
    let fractions = load_f64(fractions_path);
    let tau = finite_times(&fractions, beta, "a path time fraction")?;
    let position = cosine_path(coeff, k, d, beta, &tau);
    if position.iter().any(|value| !value.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("an orbit path coordinate"),
        });
    }
    let mut velocity = cosine_velocity(coeff, k, d, beta, &tau)?;
    for node in 0..tau.len() {
        for coordinate in 0..d {
            velocity[node * d + coordinate] *= masses[coordinate].sqrt();
        }
    }
    if velocity.iter().any(|value| !value.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("a mass-weighted path velocity"),
        });
    }
    save_f64_or_exit(&out.join("path_tau.f64"), &tau);
    save_f64_or_exit(&out.join("path_x_bohr.f64"), &position);
    save_f64_or_exit(&out.join("path_velocity_mass_weighted.f64"), &velocity);
    save_f64_or_exit(&out.join("path_masses_au.f64"), masses);
    eprintln!("path: {} times written", tau.len());
    Ok(())
}

/// Native oracle Hessians at fractions of `beta`, mass-weighted, using `fd_step_a`.
fn write_hill_nodes(
    pes: &mut MobilePes,
    coeff: &[f64],
    k: usize,
    d: usize,
    beta: f64,
    masses: &[f64],
    fd_step_a: f64,
    fractions_path: &Path,
    out: &Path,
    counter: &mut CallCounter,
) -> Result<(), SiError> {
    if d == 0 {
        return Err(SiError::value("a held-node Hessian needs a coordinate"));
    }
    let Some(block) = d.checked_mul(d) else {
        return Err(SiError::value(
            "the held-node Hessian shape is not representable",
        ));
    };
    positive_finite_masses(masses)?;
    require_positive_fd_step(fd_step_a)?;
    pes.fd_step_a = fd_step_a;
    let fractions = load_f64(fractions_path);
    let tau = finite_times(&fractions, beta, "a held-node time fraction")?;
    let geometry = cosine_path(coeff, k, d, beta, &tau);
    if geometry.iter().any(|value| !value.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("a held-node geometry"),
        });
    }
    let n = tau.len();
    if n.checked_mul(block).is_none() {
        return Err(SiError::value(
            "the held-node Hessian shape is not representable",
        ));
    }
    eprintln!("element nodes: {n} native Hessians with step {fd_step_a} angstrom");
    let mut weighted = pes.fd_hessians(&geometry, n);
    if weighted.len() != n * block {
        return Err(SiError::value(
            "the held-node Hessian length does not match the node count",
        ));
    }
    if weighted.iter().any(|value| !value.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("a held-node difference quotient"),
        });
    }
    let mut roots = Vec::with_capacity(d);
    for mass in masses {
        let root = mass.sqrt();
        if !root.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a held-node mass weight"),
            });
        }
        if root <= 0.0 {
            return Err(SiError::value("a held-node mass weight is not positive"));
        }
        roots.push(root);
    }
    for hessian in weighted.chunks_exact_mut(block) {
        for (row, values) in hessian.chunks_exact_mut(d).enumerate() {
            for (column, value) in values.iter_mut().enumerate() {
                *value /= roots[row] * roots[column];
            }
        }
    }
    if weighted.iter().any(|value| !value.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("a held-node Hessian"),
        });
    }
    let Some(evaluations) = n.checked_mul(2).and_then(|pairs| pairs.checked_mul(d)) else {
        return Err(SiError::value(
            "the held-node gradient count is not representable",
        ));
    };
    counter.add(evaluations, 1);
    save_f64_or_exit(&out.join("hill_nodes_tau.f64"), &tau);
    save_f64_or_exit(&out.join("hill_nodes_w.f64"), &weighted);
    Ok(())
}

fn main() -> Result<(), SiError> {
    // Only an explicit --nq-max sets the shooting-grid ceiling; omitting the flag
    // leaves production_prefactor uncapped. The value is read before any output
    // directory, saddle, or engine exists, and a zero ceiling is refused at that
    // read. A positive ceiling the grid cannot meet is not refused there. Where
    // this binary creates an output directory, it does so before that refusal.
    // A flag this binary does not read is still refused.
    let args: Vec<String> = std::env::args().skip(1).collect();
    let hill_nodes_ceiling: Option<usize> = match parse_nq_max(&args) {
        Ok(ceiling) => ceiling,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };
    reject_unknown_flags(&args)?;
    if args.iter().any(|item| item == "--dft") {
        refuse_unused_cpmd_flags("--dft", &args)?;
    }
    if args.iter().any(|item| item == "--ladder") {
        refuse_unused_cpmd_flags("--ladder", &args)?;
    }
    if std::env::args().any(|item| item == "--rate") {
        if let Err(err) = rate_report() {
            panic!("rate: {err}");
        }
        return Ok(());
    }
    if std::env::args().any(|item| item == "--dft") {
        match run_dft_ta_h() {
            Ok(true) => {}
            // The report is written, but no temperature has a rate.
            Ok(false) => {
                eprintln!("dft ta-h: every temperature was refused");
                std::process::exit(3);
            }
            Err(err) => {
                eprintln!("dft ta-h: {err}");
                std::process::exit(2);
            }
        }
        return Ok(());
    }
    if std::env::args().any(|flag| flag == "--gamma2") {
        gamma2_or_exit(gamma2_ladder(true, true, true));
        return Ok(());
    }
    if std::env::args().any(|flag| flag == "--gamma2-proton") {
        gamma2_or_exit(gamma2_ladder(true, false, true));
        return Ok(());
    }
    if std::env::args().any(|flag| flag == "--gamma2-cbe") {
        gamma2_or_exit(gamma2_ladder(false, true, false));
        return Ok(());
    }
    if let Some(cbe) = arg("--cbe") {
        let saddle = arg("--saddle").expect("--saddle is required");
        match exit_on_index(shared_cbe_climb(
            Path::new(&cbe),
            Path::new(&saddle),
            PrefactorLimit {
                nodes_ceiling: hill_nodes_ceiling,
                ..PrefactorLimit::default()
            },
        )) {
            Ok(()) => return Ok(()),
            Err(err @ SiError::GridCeiling { .. }) => {
                eprintln!("{err}");
                std::process::exit(2);
            }
            Err(err) => panic!("shared CBE climb: {err}"),
        }
    }
    let engine = PathBuf::from(arg("--engine").unwrap_or_default());
    let params = PathBuf::from(arg("--params").unwrap_or_default());
    let capi = PathBuf::from(arg("--capi").expect("--capi libgpr_optim.so"));
    let saddle_path = PathBuf::from(arg("--saddle").expect("--saddle saddle.con"));
    let out = PathBuf::from(arg("--out").unwrap_or_else(|| "si-out".to_string()));
    fs::create_dir_all(&out).expect("out dir");
    let temperature: f64 = arg("--temperature")
        .map(|s| s.parse().unwrap())
        .unwrap_or(5.0);
    let policy = match arg("--hill").as_deref().unwrap_or("gp") {
        "true" => HillPolicy::True,
        "gp" => HillPolicy::Gp,
        other => panic!("--hill {other}"),
    };
    let fd_step_a = parse_fd_step(arg("--fd-step"))?;
    let refine_tol: Option<f64> = arg("--refine").map(|s| s.parse().unwrap());
    let max_iter: i32 = arg("--gp-max-iter")
        .map(|s| s.parse().unwrap())
        .unwrap_or(400);
    // Gradient noise of the electronic structure, Hartree/Bohr. The Newton
    // residual cannot be resolved below rho = beta delta / sqrt(min m), the
    // change a gradient error of delta can make in the mass-weighted
    // residual (the quadrature weights sum to beta), so the stop is the
    // larger of that floor and the analytic tolerance.
    let gradient_noise = parse_gradient_noise(arg("--gradient-noise").as_deref(), 2.0e-5)?;
    let hill_modes = arg("--hill-modes");
    // Optional tolerance of the log-determinant of the Hill prefactor below.
    // Absent, its grid refines down to the rounding.
    let hill_tol: Option<f64> = match arg("--hill-tol") {
        Some(raw) => Some(
            raw.parse::<f64>()
                .map_err(|_| SiError::value("invalid --hill-tol"))?,
        ),
        None => None,
    };
    let nq_max = arg("--nq-max");
    // Every slope of the amplitude bracket is one CPMD batch: take the secant root.
    let mut orbit_options = OrbitOptions {
        amplitude_root: if std::env::args().any(|a| a == "--bisection") {
            AmplitudeRoot::Bisection
        } else {
            AmplitudeRoot::Secant
        },
        ..OrbitOptions::default()
    };
    // A bracket measured by an earlier host on this saddle: lo,slope_lo,hi,slope_hi.
    if let Some(b) = arg("--amplitude-bracket") {
        let v: Vec<f64> = b
            .split(',')
            .map(|t| {
                t.trim()
                    .parse()
                    .expect("--amplitude-bracket lo,slope_lo,hi,slope_hi")
            })
            .collect();
        assert_eq!(
            v.len(),
            4,
            "--amplitude-bracket takes lo,slope_lo,hi,slope_hi"
        );
        orbit_options.amplitude_bracket = Some((v[0], v[1], v[2], v[3]));
    }

    let frame = con_or_exit(read_con(&saddle_path));
    let log = fs::File::create(out.join("cpmd-calls.jsonl")).ok();
    let oracle = match arg("--oracle").as_deref().unwrap_or("inprocess") {
        "inprocess" => Oracle::InProcess(CpmdEngine::open(&engine, &params)),
        "slurm" => {
            let header = fs::read_to_string(arg("--slurm-header").expect("--slurm-header FILE"))
                .expect("slurm header");
            let template =
                fs::read_to_string(arg("--slurm-template").expect("--slurm-template FILE"))
                    .expect("slurm template");
            let throttle: usize = arg("--slurm-throttle")
                .map(|s| s.parse().unwrap())
                .unwrap_or(16);
            Oracle::Slurm(SlurmBatch {
                header,
                template,
                root: out.join("oracle"),
                throttle,
                max_array: arg("--slurm-max-array")
                    .map(|s| s.parse().unwrap())
                    .unwrap_or(80),
                points_per_task: arg("--slurm-points-per-task")
                    .map(|s| s.parse().unwrap())
                    .unwrap_or(1),
                batches: 0,
                tasks: 0,
                log: fs::File::create(out.join("oracle-batches.jsonl")).ok(),
            })
        }
        other => panic!("--oracle {other}: inprocess or slurm"),
    };
    let mobile = con_or_exit(frame.mobile_atoms());
    let mut truth = MobilePes {
        oracle,
        frame: frame.clone(),
        mobile,
        fd_step_a,
        log,
        calls: 0,
        cache: HashMap::new(),
        legacy_observations: HashMap::new(),
        guess_points: Vec::new(),
    };
    if let Some(list) = arg("--cache-from") {
        for dir in list.split(',').filter(|s| !s.is_empty()) {
            truth.import_oracle_results(Path::new(dir));
        }
    }
    let d = truth.n_dof();
    let masses: Vec<f64> = truth
        .mobile
        .iter()
        .flat_map(|&a| std::iter::repeat_n(frame.masses_amu[a] * AMU_TO_AU, 3))
        .collect();
    eprintln!(
        "{} atoms, {} mobile, {} degrees of freedom, T = {temperature} K",
        frame.symbols.len(),
        truth.mobile.len(),
        d
    );

    let mut x_ts = truth.mobile_bohr(&frame);
    let mut h_ts = match arg("--hessian") {
        Some(p) => {
            let h = load_f64(Path::new(&p));
            assert_eq!(h.len(), d * d, "--hessian must hold d*d eV/A^2 values");
            h.iter()
                .map(|v| v * HARTREE_PER_EV / (BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM))
                .collect::<Vec<f64>>()
        }
        None => {
            if std::env::args().any(|flag| flag == "--ladder") {
                panic!("cpmd ladder: --hessian is required");
            }
            eprintln!("finite-difference saddle Hessian: {} gradient calls", 2 * d);
            let h = truth.fd_hessian(&x_ts);
            save_f64_or_exit(
                &out.join("saddle_hessian_eva2.f64"),
                &h.iter()
                    .map(|v| v / HARTREE_PER_EV * BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM)
                    .collect::<Vec<f64>>(),
            );
            h
        }
    };
    let (mut e_ts, mut g_ts) = truth.energy_gradient(&x_ts);
    if let Some(tol) = refine_tol {
        let x0_ts = x_ts.clone();
        let h0_ts = h_ts.clone();
        let tol_au = tol * HARTREE_PER_EV / BOHR_PER_ANGSTROM;
        let cap_au = 0.05 * BOHR_PER_ANGSTROM;
        let refined = match refine::refine_saddle(
            |x| truth.energy_gradient(x),
            |step, e, gmax| {
                eprintln!(
                    "refine step {step}: E={e:.10} Ha  max|g|={:.3e} eV/A",
                    gmax / HARTREE_PER_EV * BOHR_PER_ANGSTROM
                );
            },
            &x_ts,
            &h_ts,
            tol_au,
            cap_au,
            40,
        ) {
            Ok(refined) => refined,
            Err(error) => {
                eprintln!("saddle refinement: {error}");
                std::process::exit(2);
            }
        };
        x_ts = refined.x;
        e_ts = refined.energy;
        g_ts = refined.gradient;
        h_ts = refined.hessian;
        let moved = x_ts.iter().zip(x0_ts.iter()).any(|(a, b)| a != b);
        if arg("--no-final-hessian").is_none() && moved {
            eprintln!(
                "true Hessian at the refined saddle: {} gradient calls",
                2 * d
            );
            h_ts = truth.fd_hessian(&x_ts);
        } else if !moved {
            eprintln!("refine took no step: the stored saddle Hessian stands");
            h_ts = h0_ts;
        }
        save_f64_or_exit(
            &out.join("saddle_hessian_eva2.f64"),
            &h_ts
                .iter()
                .map(|v| v / HARTREE_PER_EV * BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM)
                .collect::<Vec<f64>>(),
        );
        con_or_exit(write_con(
            &out.join("saddle_refined.con"),
            &truth.frame_for(&x_ts),
            &format!("refined saddle E={e_ts:.10} Ha"),
        ));
    }
    if std::env::args().any(|a| a == "--saddle-only") {
        // The saddle stage of a workflow: refined saddle and Hessian are on disk.
        save_f64_or_exit(
            &out.join("saddle_hessian_eva2.f64"),
            &h_ts
                .iter()
                .map(|v| v / HARTREE_PER_EV * BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM)
                .collect::<Vec<f64>>(),
        );
        con_or_exit(write_con(
            &out.join("saddle_refined.con"),
            &truth.frame_for(&x_ts),
            &format!("refined saddle E={e_ts:.10} Ha"),
        ));
        let lam = mass_weighted_eigenvalues(&h_ts, &masses)?;
        let n_neg = lam.iter().filter(|v| **v < 0.0).count();
        eprintln!(
            "saddle only: E={e_ts:.10} Ha, {n_neg} negative modes, {} CPMD gradient calls",
            truth.calls
        );
        fs::write(out.join("summary.json"), format!("{{\"saddle_energy_ha\": {e_ts:.12}, \"negative_modes\": {n_neg}, \"cpmd_gradient_calls\": {}}}\n", truth.calls)).ok();
        return Ok(());
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let m_min = masses.iter().cloned().fold(f64::INFINITY, f64::min);
    let noise_floor = beta * gradient_noise / m_min.sqrt();
    let tol = match arg("--tol") {
        Some(t) => t.parse::<f64>().unwrap(),
        None => action_tolerance() + noise_floor,
    };
    eprintln!("Newton stop {tol:.3e} (analytic {:.1e}, noise floor {noise_floor:.3e} from delta {gradient_noise:.1e} Ha/Bohr)", action_tolerance());
    let gmax_ev_a =
        g_ts.iter().fold(0.0f64, |m, v| m.max(v.abs())) / HARTREE_PER_EV * BOHR_PER_ANGSTROM;
    let lam = mass_weighted_eigenvalues(&h_ts, &masses)?;
    let n_neg = lam.iter().filter(|v| **v < 0.0).count();
    let omega_b_ev = hbar_omega_ev(lam[0]);
    let t_cross = omega_b_ev * HARTREE_PER_EV / (2.0 * std::f64::consts::PI * KB_DEFAULT);
    let mut summary = serde_lite(&[
        ("temperature_K", format!("{temperature}")),
        ("n_dof", format!("{d}")),
        ("saddle_energy_ha", format!("{e_ts:.12}")),
        ("saddle_gmax_ev_a", format!("{gmax_ev_a:.3e}")),
        ("negative_modes", format!("{n_neg}")),
        ("hbar_omega_b_ev", format!("{omega_b_ev:.6}")),
        ("crossover_temperature_K", format!("{t_cross:.3}")),
        ("cpmd_calls_before_orbit", format!("{}", truth.calls)),
        ("newton_tolerance", format!("{tol:.6e}")),
        ("gradient_noise_ha_bohr", format!("{gradient_noise:.3e}")),
    ]);
    eprintln!("{summary}");
    if n_neg != 1 {
        fs::write(out.join("summary.json"), &summary).ok();
        panic!("the saddle Hessian has {n_neg} negative modes; refine the saddle first");
    }
    let (mode, _) = imaginary_mode(&h_ts, &masses).expect("unstable mode");

    // The process's noise variance is the squared gradient noise of the
    // oracle, and the diagonal jitter is numerical only; the library defaults
    // (1e-8 and 1e-5) smooth a surface whose signal is a few 1e-2 Ha/Bohr.
    let gp_sigma2: f64 = arg("--gp-sigma2")
        .map(|s| s.parse().unwrap())
        .unwrap_or(gradient_noise * gradient_noise);
    let gp_jitter: f64 = arg("--gp-jitter")
        .map(|s| s.parse().unwrap())
        .unwrap_or(1.0e-10);
    eprintln!("surrogate: noise variance {gp_sigma2:.2e}, jitter {gp_jitter:.1e}");
    let mut pes = GpCurvaturePes::new(truth, &capi, &x_ts, e_ts, &h_ts, policy, |cfg| {
        cfg.max_iter = max_iter;
        cfg.sigma2 = gp_sigma2;
        cfg.jitter_sigma2 = gp_jitter;
    })
    .expect("gpridge curvature");
    // The ladder returns from this process. The frame below is what it
    // projects, and the flag turns that projection on.
    orbit_options.rigid_generators = std::env::args().any(|a| a == "--rigid-generators");
    let motion = cell_frame(&frame).unwrap_or_else(|err| panic!("cpmd frame: {err}"));
    if std::env::args().any(|flag| flag == "--ladder") {
        let (samples, temperatures) =
            ladder_rungs().unwrap_or_else(|err| panic!("cpmd ladder: {err}"));
        let settings = LadderSettings {
            motion,
            limit: PrefactorLimit {
                nodes_ceiling: hill_nodes_ceiling,
                ..PrefactorLimit::default()
            },
            samples,
            temperatures,
        };
        if let Err(err) = exit_on_index(surrogate_ladder(
            pes,
            &x_ts,
            &masses,
            e_ts,
            &mode,
            &out,
            settings,
            &orbit_options,
        )) {
            panic!("cpmd ladder: {err}");
        }
        return Ok(());
    }
    let mut counter = CallCounter::default();
    let t0 = Instant::now();
    // The cached points of earlier runs train the surrogate before any solve.
    if std::env::args().any(|a| a == "--learn-cache") {
        let (xs, es, gs) = pes.oracle().cached_points();
        let n = es.len();
        eprintln!("learning {n} cached points into the surrogate");
        pes.learn_points(&xs, n, &es, &gs);
    }
    // Path frames (a band, or the wells and the saddle) seed the surrogate
    // with true gradients along the transfer before any orbit is solved.
    if let Some(pf) = arg("--path-frames") {
        let frames = con_or_exit(read_con_frames(Path::new(&pf)));
        let mut xs = Vec::with_capacity(frames.len() * d);
        for f in &frames {
            xs.extend_from_slice(&pes.oracle().mobile_bohr(f));
        }
        pes.set_phase(Phase::Orbit);
        eprintln!(
            "path seed: {} frames of {pf} evaluated on the true surface",
            frames.len()
        );
        let _ = pes.evaluate(&xs, frames.len(), d, 1);
        counter.add(frames.len(), 1);
    }
    let seed: Option<(Vec<f64>, usize)> = match (arg("--seed-coeff"), arg("--seed-k")) {
        (Some(f), Some(k)) => {
            let c = load_f64(Path::new(&f));
            let k: usize = k.parse().unwrap();
            eprintln!("seed orbit from {f}: {k} cosines");
            Some((c, k))
        }
        _ => None,
    };
    let seed_beta: Option<f64> =
        arg("--seed-temperature").map(|t| 1.0 / (KB_DEFAULT * t.parse::<f64>().unwrap()));
    let orbit_seed = match (&seed, seed_beta) {
        // A seed at this temperature is a plain orbit seed, not a continuation.
        (Some((c, k)), Some(beta_from)) if (beta_from / beta - 1.0).abs() < 1e-9 => {
            OrbitSeed::Orbit { coeff: c, k: *k }
        }
        (Some((c, k)), Some(beta_from)) => OrbitSeed::OrbitAt {
            coeff: c,
            k: *k,
            beta_from,
        },
        (Some((c, k)), None) => OrbitSeed::Orbit { coeff: c, k: *k },
        (None, _) => {
            let mut rayleigh = 0.0;
            let d = mode.len();
            for a in 0..d {
                let mut row = 0.0;
                for b in 0..d {
                    row += h_ts[a * d + b] * mode[b];
                }
                rayleigh += mode[a] * row;
            }
            OrbitSeed::Saddle {
                x_ts: &x_ts,
                rayleigh,
                mode: &mode,
            }
        }
    };
    let passes: usize = arg("--surrogate-passes")
        .map(|s| s.parse().unwrap())
        .unwrap_or(8);
    let direct = std::env::args().any(|a| a == "--direct");
    if let Some(r) = arg("--surrogate-stall-ratio") {
        orbit_options.stall_ratio = r.parse().expect("--surrogate-stall-ratio X");
    }
    let seed_final = std::env::args().any(|a| a == "--seed-final");
    let found: Result<Instanton, SiError> = if seed_final {
        // A converged orbit of an earlier host: no solve, straight to the Hill stage.
        match &seed {
            Some((c, k)) => {
                eprintln!(
                    "seed taken as the converged orbit: {k} cosines, index 1 from the earlier host"
                );
                Instanton::from_converged(c.clone(), *k, d, 1)
            }
            None => Err(SiError::value(
                "--seed-final needs --seed-coeff and --seed-k",
            )),
        }
    } else if direct {
        // Every residual on the true surface, the Jacobian from the surrogate.
        pes.set_phase(Phase::Orbit);
        solve_orbit_with(
            &orbit_seed,
            &OrbitFrame {
                masses: &masses,
                motion,
            },
            e_ts,
            beta,
            &mut pes,
            &mut counter,
            tol,
            &orbit_options,
        )
    } else {
        // Surrogate loop: the orbit is solved on the fitted surface, where a
        // step costs nothing, and the true surface is asked once per pass at
        // the orbit nodes; those gradients join the fit for the next pass.
        let out_dir = out.clone();
        surrogate_orbit(
            &orbit_seed,
            &masses,
            motion,
            e_ts,
            beta,
            &mut pes,
            &mut counter,
            tol,
            passes,
            &orbit_options,
            |pass, inst, _gmax| {
                save_f64_or_exit(
                    &out_dir.join(format!("orbit_pass{pass}_coeff_bohr.f64")),
                    &inst.coeff,
                );
            },
        )
        .and_then(|(inst, gmax)| {
            if gmax <= tol {
                eprintln!("orbit accepted with true residual {gmax:.3e}");
                return Ok(inst);
            }
            // The surrogate stopped short: Newton on the true residual from
            // its orbit, with the surrogate's posterior Hessian as Jacobian.
            eprintln!(
                "direct route from the surrogate orbit: {} cosines, true residual {gmax:.3e}",
                inst.k_count
            );
            pes.set_phase(Phase::Orbit);
            solve_orbit_with(
                &OrbitSeed::Orbit {
                    coeff: &inst.coeff,
                    k: inst.k_count,
                },
                &OrbitFrame {
                    masses: &masses,
                    motion,
                },
                e_ts,
                beta,
                &mut pes,
                &mut counter,
                tol,
                &orbit_options,
            )
        })
    };
    let inst = match found {
        Ok(i) => i,
        Err(e) => {
            summary.push_str(&format!("\n{{\"orbit_failed\":\"{e}\"}}\n"));
            fs::write(out.join("summary.json"), &summary).ok();
            panic!("find_instanton: {e}");
        }
    };
    save_f64_or_exit(&out.join("orbit_coeff_bohr.f64"), &inst.coeff);
    fs::write(out.join("orbit_k.txt"), format!("{}\n", inst.k_count)).ok();
    let k = inst.k_count;
    let (kinetic, b_int) = kinetic_integrals(&inst.coeff, k, d, beta, &masses);
    eprintln!(
        "orbit: {k} cosines, index {}, b = {b_int:.6}, wall {:.0} s",
        inst.index,
        t0.elapsed().as_secs_f64()
    );

    // The orbit and its mass-weighted velocity, the time-shift zero mode, at
    // caller-chosen fractions of beta. No surface call is made.
    if let Some(path) = arg("--path-at") {
        write_path_samples(&inst.coeff, k, d, beta, &masses, Path::new(&path), &out)?;
        if std::env::args().any(|flag| flag == "--path-only") {
            return Ok(());
        }
    }

    // Hessians at caller-chosen fractions of beta, from the CPMD oracle at the
    // configured displacement. The uniform score below still runs unless
    // `--hill-nodes-only` stops here.
    if let Some(path) = arg("--hill-nodes") {
        write_hill_nodes(
            pes.oracle(),
            &inst.coeff,
            k,
            d,
            beta,
            &masses,
            fd_step_a,
            Path::new(&path),
            &out,
            &mut counter,
        )?;
        if std::env::args().any(|flag| flag == "--hill-nodes-only") {
            return Ok(());
        }
    }

    // Fixed-environment score: phase mode only, 2 sinh over the stable saddle modes.
    // ln kappa takes the adaptively certified full Hill prefactor.
    pes.set_phase(Phase::Hill);
    let (n_remove, nq) = cpmd_hill_controls(k, hill_modes.as_deref(), nq_max.as_deref())?;
    let produced = match production_prefactor_with_limit(
        &inst.coeff,
        k,
        beta,
        &masses,
        &mut pes,
        n_remove,
        PrefactorLimit {
            nodes_ceiling: hill_nodes_ceiling,
            tolerance: hill_tol,
        },
    ) {
        Ok(produced) => produced,
        Err(err) => panic!("kink prefactor: {err}"),
    };
    let tau_action: Vec<f64> = (0..nq).map(|i| i as f64 * beta / nq as f64).collect();
    let path_action = cosine_path(&inst.coeff, k, d, beta, &tau_action);
    let energies = pes.evaluate(&path_action, nq, d, 0);
    counter.add(nq, 0);
    let sum: f64 = energies.energy.iter().map(|e| e - e_ts).sum();
    let action = sum * (beta / nq as f64) + kinetic;
    let phase = match spectral_instanton::thermal_phase(b_int) {
        Ok(phase) => phase,
        Err(err) => panic!("phase: {err}"),
    };
    let log_2sinh: f64 = lam[1..]
        .iter()
        .map(|l| spectral_instanton::log_two_sinh(0.5 * beta * l.sqrt()))
        .sum::<Result<f64, SiError>>()?;
    let log_kappa = produced.log_det + phase + log_2sinh - action;
    let raw = produced.log_det;
    let modes = produced.nodes;
    // Orbit along x = d(N-H) - d(O-H) with the imaginary-time weights.
    let tau = tau_action;
    let path = path_action;
    let mut profile = String::from("tau_over_beta,x_angstrom,energy_minus_saddle_ha\n");
    for i in 0..nq {
        let f = pes.oracle().frame_for(&path[i * d..(i + 1) * d]);
        let xr = con_or_exit(reaction_coordinate(&f));
        profile.push_str(&format!(
            "{:.6},{:.5},{:.9}\n",
            tau[i] / beta,
            xr,
            energies.energy[i] - e_ts
        ));
    }
    fs::write(out.join("orbit_profile.csv"), profile).ok();
    // Rate: kappa times quantum harmonic transition-state theory, from the
    // reactant well's finite-difference Hessian when --reactant is given.
    let mut rate_rows: Vec<(&str, String)> = Vec::new();
    if let Some(rp) = arg("--reactant") {
        let reactant = con_or_exit(read_con(Path::new(&rp)));
        let truth = pes.oracle();
        let x_r = truth.mobile_bohr(&reactant);
        let (e_r, g_r) = truth.energy_gradient(&x_r);
        let h_r = match arg("--reactant-hessian") {
            Some(hp) => load_f64(Path::new(&hp))
                .iter()
                .map(|v| v * HARTREE_PER_EV / (BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM))
                .collect::<Vec<f64>>(),
            None => {
                eprintln!(
                    "finite-difference reactant Hessian: {} gradient calls",
                    2 * d
                );
                let h = truth.fd_hessian(&x_r);
                save_f64_or_exit(
                    &out.join("reactant_hessian_eva2.f64"),
                    &h.iter()
                        .map(|v| v / HARTREE_PER_EV * BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM)
                        .collect::<Vec<f64>>(),
                );
                h
            }
        };
        let lam_r = mass_weighted_eigenvalues(&h_r, &masses)?;
        let n_neg_r = lam_r.iter().filter(|v| **v < 0.0).count();
        let gmax_r =
            g_r.iter().fold(0.0f64, |m, v| m.max(v.abs())) / HARTREE_PER_EV * BOHR_PER_ANGSTROM;
        let log_2sinh_r: f64 = lam_r
            .iter()
            .filter(|v| **v > 0.0)
            .map(|l| spectral_instanton::log_two_sinh(0.5 * beta * l.sqrt()))
            .sum::<Result<f64, SiError>>()?;
        let barrier = e_ts - e_r;
        // k_QTST = (1/2 pi beta) * prod_R 2sinh / prod_TS' 2sinh * exp(-beta dV), hbar = 1.
        let ln_k_qtst =
            -(2.0 * std::f64::consts::PI * beta).ln() + log_2sinh_r - log_2sinh - beta * barrier;
        let ln_k = ln_k_qtst + log_kappa;
        rate_rows.push(("reactant_energy_ha", format!("{e_r:.12}")));
        rate_rows.push(("reactant_gmax_ev_a", format!("{gmax_r:.3e}")));
        rate_rows.push(("reactant_negative_modes", format!("{n_neg_r}")));
        rate_rows.push(("barrier_ev", format!("{:.6}", barrier / HARTREE_PER_EV)));
        rate_rows.push(("log_2sinh_reactant", format!("{log_2sinh_r:.9}")));
        rate_rows.push(("ln_k_qtst_au", format!("{ln_k_qtst:.9}")));
        rate_rows.push(("ln_k_au", format!("{ln_k:.9}")));
        rate_rows.push((
            "k_qtst_per_s",
            format!("{:.6e}", ln_k_qtst.exp() / AU_TIME_S),
        ));
        rate_rows.push(("k_per_s", format!("{:.6e}", ln_k.exp() / AU_TIME_S)));
        rate_rows.push((
            "log10_k_per_s",
            format!("{:.4}", (ln_k - AU_TIME_S.ln()) / std::f64::consts::LN_10),
        ));
    }
    let stats = pes.stats;
    let k_qtst_note =
        "k = kappa * k_QTST with quantum harmonic partition functions of the mobile block";
    summary.push_str(&serde_lite(&[
        ("cosines", format!("{k}")),
        ("index", format!("{}", inst.index)),
        ("from_saddle", format!("{}", inst.from_saddle)),
        ("b_int", format!("{b_int:.9}")),
        ("action_over_hbar", format!("{action:.9}")),
        ("hill_raw", format!("{raw:.9}")),
        ("ln_det", format!("{:.8e}", produced.log_det)),
        ("bar", format!("{:.8e}", produced.bar)),
        ("products", format!("{}", produced.products)),
        ("nodes", format!("{}", produced.nodes)),
        ("hill_modes", format!("{modes}")),
        ("nq", format!("{nq}")),
        ("phase", format!("{phase:.9}")),
        ("log_2sinh_ts", format!("{log_2sinh:.9}")),
        ("ln_kappa", format!("{log_kappa:.9}")),
        ("kappa", format!("{:.9e}", log_kappa.exp())),
        ("solver_energy_calls", format!("{}", counter.energy)),
        ("solver_gradient_calls", format!("{}", counter.gradient)),
        ("solver_hessian_calls", format!("{}", counter.hessian)),
        (
            "cpmd_gradient_calls",
            format!("{}", stats.true_gradient_calls),
        ),
        ("gp_hessians", format!("{}", stats.gp_hessians)),
        ("gp_fits", format!("{}", stats.fits)),
        ("gp_observations", format!("{}", stats.observations)),
        ("wall_s", format!("{:.1}", t0.elapsed().as_secs_f64())),
        ("au_time_s", format!("{AU_TIME_S:e}")),
        ("note", format!("\"{k_qtst_note}\"")),
    ]));
    if !rate_rows.is_empty() {
        summary.push('\n');
        summary.push_str(&serde_lite(&rate_rows));
    }
    fs::write(out.join("summary.json"), &summary).ok();
    println!("{summary}");
    Ok(())
}

#[cfg(test)]
mod ladder_ceiling_tests {
    use super::*;
    use spectral_instanton::{solved_coupled_orbit, DirectionalProduct, PesDeriv};
    use std::sync::Mutex;

    /// `v (1 - x²)² + (rest - bend x²) y² / 2`. The saddle has one unstable
    /// mode, and an orbit that spends its time at a large `x` has two.
    struct Widening {
        v: f64,
        rest: f64,
        bend: f64,
    }

    impl Widening {
        fn hessian(&self, q: &[f64]) -> [f64; 4] {
            let (x, y) = (q[0], q[1]);
            let mixed = -2.0 * self.bend * x * y;
            [
                self.v * (12.0 * x * x - 4.0) - self.bend * y * y,
                mixed,
                mixed,
                self.rest - self.bend * x * x,
            ]
        }
    }

    impl Pes for Widening {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, _: u8) -> PesDeriv {
            let (mut energy, mut gradient, mut hessian) = (vec![], vec![], vec![]);
            for q in xs.chunks_exact(d).take(n) {
                let (x, y) = (q[0], q[1]);
                let gap = 1.0 - x * x;
                let across = self.rest - self.bend * x * x;
                energy.push(self.v * gap * gap + 0.5 * across * y * y);
                gradient.extend([-4.0 * self.v * x * gap - self.bend * x * y * y, across * y]);
                hessian.extend(self.hessian(q));
            }
            PesDeriv {
                energy,
                gradient: Some(gradient),
                hessian: Some(hessian),
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let h = self.hessian(x);
            let value = vec![h[0] * v[0] + h[1] * v[1], h[2] * v[0] + h[3] * v[1]];
            let scale = h.iter().fold(0.0f64, |most, item| most.max(item.abs()));
            Ok(DirectionalProduct::quadratic(value, 8, scale))
        }
    }

    #[test]
    fn a_rung_with_a_second_unstable_mode_is_refused_and_the_rungs_before_it_stay() {
        let mass = 1836.0;
        let crossover = 1.0 / (KB_DEFAULT * 200.0);
        let barrier = 2.0 * std::f64::consts::PI / crossover;
        let v = mass * barrier * barrier / 4.0;
        let rest = 0.02 * mass * barrier * barrier;
        let surface = Widening {
            v,
            rest,
            bend: 3.0 * rest,
        };
        let out = std::env::temp_dir().join(format!("ladder-rungs-{}", std::process::id()));
        fs::create_dir_all(&out).expect("output directory");
        fs::write(out.join("ladder.json"), "an earlier run").expect("stale file");
        let refused = surrogate_ladder(
            surface,
            &[0.0; 2],
            &[mass; 2],
            v,
            &[1.0, 0.0],
            &out,
            LadderSettings {
                motion: spectral_instanton::ExternalMotion::None,
                limit: PrefactorLimit::default(),
                samples: 1,
                temperatures: vec![180.0, 80.0],
            },
            &OrbitOptions::default(),
        );
        let text = fs::read_to_string(out.join("ladder.json")).expect("ladder.json");
        fs::remove_dir_all(&out).expect("remove the directory");
        assert!(
            matches!(
                refused,
                Err(SiError::Index {
                    expected: 1,
                    found: 2,
                    ..
                })
            ),
            "{refused:?}\n{text}"
        );
        assert!(text.contains("\"temperature_K\":180"), "{text}");
        assert!(!text.contains("\"temperature_K\":80"), "{text}");
        assert!(
            text.starts_with("[\n{") && text.ends_with("}\n]\n"),
            "{text}"
        );
    }

    #[test]
    fn ladder_prefactor_honours_the_nq_max_ceiling() {
        let beta = 1.0 / (KB_DEFAULT * 150.0);
        let orbit = solved_coupled_orbit(beta).expect("coupled orbit");
        let surface = Mutex::new(CoupledWell::new(1.0));
        let step = |ceiling: Option<usize>| {
            ladder_prefactor(
                &surface,
                &orbit.coeff,
                orbit.k_count,
                beta,
                &orbit.masses,
                1,
                PrefactorLimit {
                    nodes_ceiling: ceiling,
                    ..PrefactorLimit::default()
                },
            )
        };
        let uncapped = step(None).expect("uncapped ladder prefactor");
        let at_ceiling = step(Some(uncapped.nodes)).expect("ladder prefactor at its own ceiling");
        assert_eq!(at_ceiling.log_det.to_bits(), uncapped.log_det.to_bits());
        let low = uncapped.nodes / 2;
        match step(Some(low)) {
            Err(SiError::GridCeiling { requested, ceiling }) => {
                assert_eq!(ceiling, low);
                assert!(requested > low);
            }
            other => panic!("expected GridCeiling, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod nq_max_parse_tests {
    use super::{parse_nq_max, NQ_MAX_NEEDS_VALUE};

    fn words(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
    }

    #[test]
    fn absent_flag_leaves_the_grid_uncapped() {
        assert_eq!(
            parse_nq_max(&words(&["bin", "--temperature", "5"])),
            Ok(None)
        );
    }

    #[test]
    fn positive_ceiling_is_carried_through() {
        assert_eq!(parse_nq_max(&words(&["bin", "--nq-max", "1"])), Ok(Some(1)));
        assert_eq!(
            parse_nq_max(&words(&["bin", "--nq-max", "4096"])),
            Ok(Some(4096))
        );
    }

    #[test]
    fn zero_ceiling_is_refused() {
        assert_eq!(
            parse_nq_max(&words(&["bin", "--nq-max", "0"])),
            Err("--nq-max must be at least 1: a zero node ceiling admits no grid".to_string())
        );
    }

    #[test]
    fn missing_value_is_refused() {
        assert_eq!(
            parse_nq_max(&words(&["bin", "--nq-max"])),
            Err(NQ_MAX_NEEDS_VALUE.to_string())
        );
    }

    #[test]
    fn negative_and_fractional_values_are_refused() {
        for text in ["-3", "2.5"] {
            assert_eq!(
                parse_nq_max(&words(&["bin", "--nq-max", text])),
                Err("--nq-max is not a whole number".to_string()),
                "{text}"
            );
        }
    }
}

#[cfg(test)]
mod shared_cbe_tests {
    use super::*;

    /// A process holds one handle on the surface at a time.
    static CBE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn cbe_shared_continuation_survives_the_prefactor() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        shared_cbe_climb(
            &spectral_instanton::locate_cbe_library().expect("libcbe"),
            &root.join("testdata/cbe_saddle_x.f64"),
            PrefactorLimit::default(),
        )
        .expect("shared CBE continuation");
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn cbe_nq_max_one_is_the_typed_ceiling_refusal() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let cbe = spectral_instanton::locate_cbe_library().expect("libcbe");
        let saddle = root.join("testdata/cbe_saddle_x.f64");
        let err = shared_cbe_climb(
            &cbe,
            &saddle,
            PrefactorLimit {
                nodes_ceiling: Some(1),
                ..PrefactorLimit::default()
            },
        )
        .expect_err("a one-node ceiling admits no doubled grid");
        match err {
            SiError::GridCeiling { requested, ceiling } => {
                assert_eq!(ceiling, 1);
                assert!(
                    requested > ceiling,
                    "requested {requested} ceiling {ceiling}"
                );
            }
            other => panic!("expected GridCeiling, got {other:?}"),
        }
    }

    #[test]
    fn hessian_audit_pes_counts_deriv_two_and_ignores_directional() -> Result<(), SiError> {
        let mut inner = CoupledWell::new(1.0);
        let mut audited = HessianAuditPes {
            inner: &mut inner,
            hessian_entries: u64::default(),
        };
        let x = [0.1, -0.2, 0.3, 0.4];
        let n_geom = 2;
        let n_dof = x.len() / n_geom;
        let _ = audited.evaluate(&x, n_geom, n_dof, 0);
        let _ = audited.evaluate(&x, n_geom, n_dof, 1);
        let _ = audited.directional(&x[..n_dof], &[1.0, 0.0])?;
        assert_eq!(audited.hessian_entries, u64::default());
        let _ = audited.evaluate(&x, n_geom, n_dof, 2);
        assert_eq!(audited.hessian_entries, (n_geom * n_dof * n_dof) as u64);
        Ok(())
    }
}

#[cfg(test)]
mod cell_frame_tests {
    use super::cell_frame;
    use super::cpmd::Con;

    fn cell(fixed: Vec<[bool; 3]>) -> Con {
        let atoms = fixed.len();
        Con {
            box_a: [10.0, 10.0, 10.0],
            angles_deg: [90.0, 90.0, 90.0],
            symbols: vec!["H".to_string(); atoms],
            positions_a: vec![0.0; atoms * 3],
            fixed,
            masses_amu: vec![1.0; atoms],
        }
    }

    #[test]
    fn the_ladder_frame_follows_the_cell() {
        let anchored = cell(vec![[true; 3], [true; 3], [false; 3], [false; 3]]);
        assert_eq!(
            cell_frame(&anchored).expect("anchored"),
            spectral_instanton::ExternalMotion::None
        );
        let mobile = cell(vec![[false; 3]; 4]);
        assert_eq!(
            cell_frame(&mobile).expect("mobile"),
            spectral_instanton::ExternalMotion::Periodic
        );
    }
}

#[cfg(test)]
mod dft_policy_tests {
    use super::*;
    use spectral_instanton::DirectionalProduct;

    #[test]
    fn canonicalizes_and_validates_temperature_ladder() {
        let sorted = parse_and_canonicalize_temperatures("100, 160, 120, 300, 140")
            .expect("valid unordered ladder");
        assert_eq!(sorted, vec![300.0, 160.0, 140.0, 120.0, 100.0]);

        assert!(matches!(
            parse_and_canonicalize_temperatures(""),
            Err(SiError::Value(ref msg)) if msg == "no temperatures specified"
        ));
        assert!(matches!(
            parse_and_canonicalize_temperatures("100,100"),
            Err(SiError::Value(ref msg))
                if msg == "duplicate temperature 100.000000 K in temperature ladder"
        ));
        assert!(matches!(
            parse_and_canonicalize_temperatures("100,NaN"),
            Err(SiError::Value(ref msg)) if msg == "temperature must be positive, got NaN"
        ));
        assert!(matches!(
            parse_and_canonicalize_temperatures("100,-50"),
            Err(SiError::Value(ref msg)) if msg == "temperature must be positive, got -50"
        ));
        assert!(matches!(
            parse_and_canonicalize_temperatures("100,0"),
            Err(SiError::Value(ref msg)) if msg == "temperature must be positive, got 0"
        ));
    }

    #[test]
    fn gradient_noise_must_be_finite_and_non_negative() {
        assert_eq!(parse_gradient_noise(None, 1.5).expect("default"), 1.5);
        assert_eq!(parse_gradient_noise(Some("0"), 1.5).expect("zero"), 0.0);
        assert_eq!(
            parse_gradient_noise(Some("1.94469e-4"), 1.5).expect("positive"),
            1.94469e-4
        );
        assert!(matches!(
            parse_gradient_noise(Some("nan"), 1.5),
            Err(SiError::Value(ref msg)) if msg == "invalid --gradient-noise"
        ));
        assert!(matches!(
            parse_gradient_noise(Some("inf"), 1.5),
            Err(SiError::Value(ref msg)) if msg == "invalid --gradient-noise"
        ));
        assert!(matches!(
            parse_gradient_noise(Some("-inf"), 1.5),
            Err(SiError::Value(ref msg)) if msg == "invalid --gradient-noise"
        ));
        assert!(matches!(
            parse_gradient_noise(Some("-1e-8"), 1.5),
            Err(SiError::Value(ref msg)) if msg == "invalid --gradient-noise"
        ));
        assert!(matches!(
            parse_gradient_noise(Some("nope"), 1.5),
            Err(SiError::Value(ref msg)) if msg == "invalid --gradient-noise"
        ));
    }

    #[test]
    fn a_rise_on_cooling_is_named_beyond_both_bars() {
        let rate = |kelvin, ln_k, bar| LadderRate { kelvin, ln_k, bar };
        let warmer = [rate(155.0, 16.0, 0.1), rate(140.0, 16.2, 0.1)];
        assert!(rise_on_cooling(&[], &rate(155.0, 16.0, 0.1)).is_none());
        assert!(rise_on_cooling(&warmer, &rate(120.0, 15.0, 0.1)).is_none());
        assert!(rise_on_cooling(&warmer, &rate(120.0, 16.19, 0.1)).is_none());
        // Within the bars of its neighbour, but not of the row before that.
        let text = rise_on_cooling(&warmer, &rate(120.0, 16.35, 0.1)).expect("a rise");
        assert!(
            text.starts_with("ln k is 0.35 above the one at 155 K"),
            "{text}"
        );
        assert!(text.contains("learned surface") && text.contains("formula itself"));
    }

    struct OneMode {
        lambda: f64,
    }

    impl Pes for OneMode {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct::quadratic(
                v.iter().map(|c| self.lambda * c).collect(),
                1,
                self.lambda.abs(),
            ))
        }
    }

    #[test]
    fn reactant_log_2sinh_follows_the_model_used_for_ln_kappa() {
        let beta = 3157.75;
        let mut pes = OneMode { lambda: 1.0e-4 };
        let motion = spectral_instanton::ExternalMotion::None;
        let (cold, _) =
            live_reactant_log_2sinh(&mut pes, &[0.0], &[1.0], beta, motion).expect("cold");
        pes.lambda = 1.21e-4;
        let (moved, _) =
            live_reactant_log_2sinh(&mut pes, &[0.0], &[1.0], beta, motion).expect("moved");
        let (from_cold, _) = spectrum_log_2sinh(&[1.0e-4], beta, 0).expect("frozen");
        let (from_moved, _) = spectrum_log_2sinh(&[1.21e-4], beta, 0).expect("live");
        assert_eq!(cold, from_cold);
        assert_eq!(moved, from_moved);
        let shift = moved - cold;
        assert!((shift - 1.578875).abs() < 1.0e-9, "{shift}");
        assert!(shift > spectral_instanton::LN_KAPPA_CERTIFICATION_BAR);
    }

    #[test]
    fn orbit_artifact_stem_distinguishes_sub_microkelvin_temperatures() {
        let temps = parse_and_canonicalize_temperatures("100.0000001,100.0000002")
            .expect("distinct f64 temperatures near 100 K must be accepted");
        assert_eq!(temps, vec![100.0000002, 100.0000001]);
        let stem_a = orbit_artifact_stem(0, temps[0]);
        let stem_b = orbit_artifact_stem(0, temps[1]);
        assert_ne!(
            stem_a, stem_b,
            "sub-microkelvin temperatures must produce distinct artifact stems"
        );
        assert!(stem_a.starts_with("orbit_s0_T100.000000_"));
        assert!(stem_b.starts_with("orbit_s0_T100.000000_"));
    }

    #[test]
    fn diffusion_cm2_s_rejects_overflow_and_non_finite_rates() {
        let finite = diffusion_cm2_s_from_ln_k_s(20.0).expect("normal rate is finite");
        assert!(finite.is_finite() && finite > 0.0);

        // exp(710) overflows IEEE-754 f64 to +inf even though ln_k_s itself is finite.
        assert!(matches!(
            diffusion_cm2_s_from_ln_k_s(710.0),
            Err(SiError::NonFiniteCurvature)
        ));
        assert!(matches!(
            diffusion_cm2_s_from_ln_k_s(750.0),
            Err(SiError::NonFiniteCurvature)
        ));
        assert!(matches!(
            diffusion_cm2_s_from_ln_k_s(f64::NAN),
            Err(SiError::NonFiniteCurvature)
        ));
        assert!(matches!(
            diffusion_cm2_s_from_ln_k_s(f64::INFINITY),
            Err(SiError::NonFiniteCurvature)
        ));
    }
}

fn serde_lite(rows: &[(&str, String)]) -> String {
    let mut s = String::from("{");
    for (i, (k, v)) in rows.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("\"{k}\": {v}"));
    }
    s.push('}');
    s
}

#[cfg(test)]
mod rate_row_tests {
    use super::rate_row;
    use spectral_instanton::{CoupledWell, SiError};
    use std::time::Instant;

    #[test]
    fn a_short_saddle_is_refused_before_the_grid_map() {
        let mut pes = CoupledWell::new(1.0);
        let err = rate_row(
            "coupled",
            &mut pes,
            &[1.0, 1.0],
            false,
            &[0.0],
            &[],
            300.0,
            Instant::now(),
        )
        .unwrap_err();
        match err {
            SiError::Value(message) => assert!(message.contains("saddle length")),
            other => panic!("{other:?}"),
        }
    }
}

#[cfg(test)]
mod flag_tests {
    use super::{
        cpmd_hill_controls, fluctuation_nq, parse_fd_step, refuse_unused_cpmd_flags,
        reject_unknown_flags, NQ_MAX_NEEDS_VALUE,
    };
    use spectral_instanton::SiError;

    fn parsed(args: &[&str]) -> Result<(), SiError> {
        reject_unknown_flags(
            &args
                .iter()
                .map(|arg| (*arg).to_string())
                .collect::<Vec<_>>(),
        )
    }

    fn runtime(args: &[&str]) -> String {
        match parsed(args) {
            Err(SiError::Runtime(message)) => message,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_unknown_flag_is_a_runtime_error() {
        assert_eq!(runtime(&["--kink-nufft"]), "unknown flag --kink-nufft");
        assert_eq!(runtime(&["--kink-compare"]), "unknown flag --kink-compare");
        parsed(&["--nq-max", "8"]).expect("nq-max is a known flag");
        assert_eq!(fluctuation_nq(9), 128);
        assert_eq!(cpmd_hill_controls(9, None, Some("8")).expect("cap"), (1, 8));
        parsed(&["--hill-modes", "16"]).expect("hill-modes is a known flag");
        assert_eq!(
            cpmd_hill_controls(9, Some("16"), None).expect("border"),
            (16, 128)
        );
        parsed(&["--hill-tol", "1e-3"]).expect("hill-tol is read");
        parsed(&["--dft"]).expect("dft is read");
        parsed(&["--product", "hvp"]).expect("product is read");
        parsed(&["--dft-cmd", "worker"]).expect("dft-cmd is read");
        parsed(&["--dft-sock", "sock"]).expect("dft-sock is read");
        parsed(&["--anchor-shells", "2"]).expect("anchor-shells is read");
    }

    #[test]
    fn nq_max_is_a_value_the_driver_reads() {
        parsed(&["--nq-max", "64"]).expect("node ceiling");
        assert_eq!(runtime(&["--nq-max"]), NQ_MAX_NEEDS_VALUE);
        assert_eq!(
            runtime(&["--nq-max", "64", "--nq-max", "32"]),
            "duplicate flag --nq-max"
        );
    }

    #[test]
    fn held_node_flags_are_read() {
        parsed(&[
            "--hill-nodes",
            "tau.f64",
            "--hill-nodes-only",
            "--path-at",
            "path.f64",
            "--path-only",
            "--fd-step",
            "0.005",
        ])
        .expect("held-node flags");
    }

    #[test]
    fn write_hill_nodes_uses_the_parsed_fd_step() {
        use super::cpmd::{load_f64, save_f64};
        use super::{write_hill_nodes, Con, MobilePes, Oracle};
        use spectral_instanton::CallCounter;
        use std::collections::HashMap;

        let step = parse_fd_step(Some("0.002".to_string())).expect("parsed step");
        let default_step = parse_fd_step(None).expect("default step");
        assert_ne!(step, default_step);
        let mut pes = MobilePes {
            oracle: Oracle::Cubic { calls: 0 },
            frame: Con {
                box_a: [10.0; 3],
                angles_deg: [90.0; 3],
                symbols: vec!["H".to_string()],
                positions_a: vec![0.0; 3],
                fixed: vec![[false; 3]],
                masses_amu: vec![1.007_825],
            },
            mobile: vec![0],
            fd_step_a: default_step,
            log: None,
            calls: 0,
            cache: HashMap::new(),
            legacy_observations: HashMap::new(),
            guess_points: Vec::new(),
        };
        let root = std::env::temp_dir().join(format!("write-hill-nodes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("temp dir");
        let fractions = root.join("fractions.f64");
        let out = root.join("out");
        std::fs::create_dir_all(&out).expect("out dir");
        save_f64(&fractions, &[0.0]).expect("fractions");
        let mut counter = CallCounter::default();
        write_hill_nodes(
            &mut pes,
            &[],
            0,
            3,
            40.0,
            &[1.0, 1.0, 1.0],
            step,
            &fractions,
            &out,
            &mut counter,
        )
        .expect("held nodes");
        assert_eq!(pes.fd_step_a, step);
        let weighted = load_f64(&out.join("hill_nodes_w.f64"));
        let used = pes.fd_hessians(&[0.0; 3], 1);
        pes.fd_step_a = default_step;
        let unused = pes.fd_hessians(&[0.0; 3], 1);
        assert_eq!(weighted.len(), 9);
        assert_eq!(weighted[0], used[0]);
        assert_ne!(weighted[0], unused[0]);
        for entry in weighted.iter().skip(1) {
            assert_eq!(*entry, 0.0);
        }
        std::fs::remove_dir_all(&root).expect("cleanup");
    }

    #[test]
    fn a_non_finite_cpmd_displacement_is_refused() {
        match parse_fd_step(Some("nan".to_string())) {
            Err(SiError::NonFinite { quantity }) => {
                assert_eq!(quantity, "the CPMD displacement in angstrom");
            }
            other => panic!("{other:?}"),
        }
        match parse_fd_step(Some("inf".to_string())) {
            Err(SiError::NonFinite { quantity }) => {
                assert_eq!(quantity, "the CPMD displacement in angstrom");
            }
            other => panic!("{other:?}"),
        }
        match parse_fd_step(Some("0".to_string())) {
            Err(SiError::Value(message)) => {
                assert_eq!(message, "the CPMD displacement in angstrom is not positive");
            }
            other => panic!("{other:?}"),
        }
        match parse_fd_step(Some("step".to_string())) {
            Err(SiError::Value(message)) => {
                assert_eq!(message, "the CPMD displacement in angstrom is not a number");
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(parse_fd_step(None).expect("default step"), 0.005);
        assert_eq!(
            parse_fd_step(Some("0.005".to_string())).expect("step"),
            0.005
        );
        match parse_fd_step(Some("1e308".to_string())) {
            Err(SiError::NonFinite { quantity }) => {
                assert_eq!(quantity, "the CPMD displacement in bohr");
            }
            other => panic!("{other:?}"),
        }
        match parse_fd_step(Some("2".to_string())) {
            Err(SiError::Value(message)) => {
                assert_eq!(message, "the CPMD displacement in angstrom is above 1");
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(
            parse_fd_step(Some("1".to_string())).expect("one angstrom"),
            1.0
        );
    }

    #[test]
    fn a_time_fraction_outside_one_period_is_refused() {
        use super::finite_times;
        match finite_times(&[], 40.0, "a held-node time fraction") {
            Err(SiError::Value(message)) => assert_eq!(message, "a time fraction is missing"),
            other => panic!("{other:?}"),
        }
        let first_excluded = 1.0_f64.next_up();
        assert!(first_excluded > 1.0);
        match finite_times(&[first_excluded], 40.0, "a path time fraction") {
            Err(SiError::Value(message)) => {
                assert_eq!(message, "a time fraction lies outside one period");
            }
            other => panic!("{other:?}"),
        }
        match finite_times(&[-0.1], 40.0, "a path time fraction") {
            Err(SiError::Value(message)) => {
                assert_eq!(message, "a time fraction lies outside one period");
            }
            other => panic!("{other:?}"),
        }
        match finite_times(&[0.25, 0.25], 40.0, "a held-node time fraction") {
            Err(SiError::Value(message)) => assert_eq!(message, "a time fraction is repeated"),
            other => panic!("{other:?}"),
        }
        assert_eq!(
            finite_times(&[0.0, 1.0], 40.0, "a path time fraction").expect("endpoints"),
            vec![0.0, 40.0]
        );
    }

    #[test]
    fn a_different_fd_step_changes_the_mobile_hessian() {
        use super::{Con, MobilePes, Oracle, BOHR_PER_ANGSTROM, HARTREE_PER_EV};
        use std::collections::HashMap;

        fn cubic(step: f64) -> MobilePes {
            MobilePes {
                oracle: Oracle::Cubic { calls: 0 },
                frame: Con {
                    box_a: [10.0; 3],
                    angles_deg: [90.0; 3],
                    symbols: vec!["H".to_string()],
                    positions_a: vec![0.0; 3],
                    fixed: vec![[false; 3]],
                    masses_amu: vec![1.007_825],
                },
                mobile: vec![0],
                fd_step_a: step,
                log: None,
                calls: 0,
                cache: HashMap::new(),
                legacy_observations: HashMap::new(),
                guess_points: Vec::new(),
            }
        }

        // Origin quotient of force `-p³`: `step² * HARTREE_PER_EV / BOHR_PER_ANGSTROM²`.
        fn cubic_quotient(step: f64) -> f64 {
            let h = step * BOHR_PER_ANGSTROM;
            let position = h / BOHR_PER_ANGSTROM;
            let force = -position * position * position;
            let gradient = -force * HARTREE_PER_EV / BOHR_PER_ANGSTROM;
            (gradient - -gradient) / (2.0 * h)
        }

        let narrow_step = parse_fd_step(Some("0.002".to_string())).expect("narrow step");
        let wide_step = parse_fd_step(Some("0.004".to_string())).expect("wide step");
        assert_ne!(narrow_step, wide_step);
        let mut narrow = cubic(narrow_step);
        let mut wide = cubic(wide_step);
        assert_eq!(narrow.fd_step_a, narrow_step);
        assert_eq!(wide.fd_step_a, wide_step);
        let narrow_hessian = narrow.fd_hessians(&[0.0, 0.0, 0.0], 1);
        let wide_hessian = wide.fd_hessians(&[0.0, 0.0, 0.0], 1);
        assert_eq!(narrow_hessian[0], cubic_quotient(narrow_step));
        assert_eq!(wide_hessian[0], cubic_quotient(wide_step));
        assert_ne!(narrow_hessian[0], wide_hessian[0]);
        for entry in narrow_hessian.iter().skip(1) {
            assert_eq!(*entry, 0.0);
        }
        for entry in wide_hessian.iter().skip(1) {
            assert_eq!(*entry, 0.0);
        }
        // A step that overflows the bohr length used to divide by infinity and
        // store a zero quotient. The difference is non-finite instead.
        let mut overflow = cubic(1.0);
        overflow.fd_step_a = 1e308;
        let bad = overflow.fd_hessians(&[0.0, 0.0, 0.0], 1);
        assert!(!bad.is_empty());
        assert!(bad.iter().all(|value| value.is_nan()));
    }

    #[test]
    fn a_duplicate_flag_or_a_missing_value_is_a_runtime_error() {
        assert_eq!(
            runtime(&["--ladder", "--ladder"]),
            "duplicate flag --ladder"
        );
        assert_eq!(runtime(&["--samples"]), "--samples needs a value");
        assert_eq!(
            runtime(&["--samples", "--kink-nufft"]),
            "--samples needs a value"
        );
        assert_eq!(runtime(&["positional"]), "unexpected argument positional");
    }

    #[test]
    fn the_ladder_command_names_only_flags_the_driver_reads() {
        parsed(&[
            "--ladder",
            "--samples",
            "6",
            "--engine",
            "libcpmd_engine.so",
            "--params",
            "asin_tls.params.bin",
            "--capi",
            "libgpr_optim.so",
            "--saddle",
            "saddle.con",
            "--hessian",
            "saddle_hessian_eva2.f64",
            "--temperatures",
            "150,100",
            "--nq-max",
            "64",
            "--out",
            "build/cpmd-ladder",
        ])
        .expect("ladder flags");
    }

    #[test]
    fn nq_max_and_hill_modes_change_the_quadrature_and_the_border() {
        assert_eq!(
            cpmd_hill_controls(9, None, None).expect("absent flags"),
            (1, 128)
        );
        assert_eq!(
            cpmd_hill_controls(9, Some("0"), Some("256")).expect("above the grid"),
            (0, 128)
        );
        assert!(matches!(
            cpmd_hill_controls(9, Some("nope"), None),
            Err(SiError::Value(ref msg)) if msg == "invalid --hill-modes"
        ));
        assert!(matches!(
            cpmd_hill_controls(9, None, Some("nope")),
            Err(SiError::Value(ref msg)) if msg == "invalid --nq-max"
        ));
        assert!(matches!(
            cpmd_hill_controls(9, None, Some("0")),
            Err(SiError::Value(ref msg)) if msg == "--nq-max must be positive"
        ));
    }

    #[test]
    fn dft_and_ladder_refuse_the_cpmd_only_flags() {
        let owned = |flags: &[&str]| {
            flags
                .iter()
                .map(|flag| (*flag).to_string())
                .collect::<Vec<_>>()
        };
        let refused = |command: &str, flags: &[&str]| {
            for flag in flags {
                let err = refuse_unused_cpmd_flags(command, &owned(&[command, flag, "1"]))
                    .expect_err("unused");
                assert!(
                    matches!(
                        err,
                        SiError::Value(ref msg) if msg == &format!("{flag} does not apply to {command}")
                    ),
                    "{command} {flag}"
                );
            }
        };
        refused("--dft", &["--nq-max", "--hill-modes", "--hill-tol"]);
        refused("--ladder", &["--hill-modes", "--hill-tol"]);
        refuse_unused_cpmd_flags("--ladder", &owned(&["--ladder", "--nq-max", "64"]))
            .expect("the ladder reads --nq-max");
        for command in ["--dft", "--ladder"] {
            refuse_unused_cpmd_flags(command, &owned(&[command])).expect("absent flags");
        }
    }
}
