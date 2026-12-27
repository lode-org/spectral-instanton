//! Chebyshev-Lobatto bead-Hessian node ladder on the coupled proton well.
//!
//! Each Hill phase starts at the two turning points `ends[0]` and `ends[1]`
//! (`ColdRate` queries `phi = 0` and `phi = pi` first), projects every bead
//! onto their chord `s in [0, 1]`, and interpolates the bead Hessians by
//! barycentric polynomial interpolation through the `m` beads nearest the
//! Chebyshev-Lobatto nodes `0.5 * (1 - cos(pi * j / (m - 1)))`.

use std::collections::HashMap;
use std::f64::consts::PI;

use spectral_instanton::{
    action_tolerance, cold_ln_kappa, coupled_masses, ColdRate, ColdSystem, CoupledWell,
    DirectionalProduct, Pes, PesDeriv, Phase, SiError, HESS_STEP, KB_DEFAULT,
};

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|value| value.to_bits()).collect()
}

struct OrbitNodes {
    nodes: usize,
    ends: Vec<Vec<f64>>,
    previous_ends: Vec<Vec<f64>>,
    previous_nodes: Vec<Vec<u64>>,
    pool: Vec<Vec<f64>>,
    store: HashMap<Vec<u64>, Vec<f64>>,
    chosen: Option<Vec<(f64, Vec<u64>)>>,
    weights: Vec<f64>,
    exact_only: bool,
    chord_collision: bool,
    interpolated: u64,
    used: usize,
}

impl OrbitNodes {
    fn new(nodes: usize) -> Self {
        Self {
            nodes,
            ends: Vec::new(),
            previous_ends: Vec::new(),
            previous_nodes: Vec::new(),
            pool: Vec::new(),
            store: HashMap::new(),
            chosen: None,
            weights: Vec::new(),
            exact_only: false,
            chord_collision: false,
            interpolated: 0,
            used: 0,
        }
    }

    fn s(&self, x: &[f64]) -> f64 {
        let (a, b) = (&self.ends[0], &self.ends[1]);
        let chord: f64 = a.iter().zip(b).map(|(a, b)| (b - a).powi(2)).sum();
        if chord == 0.0 {
            return 0.0;
        }
        x.iter()
            .zip(a)
            .zip(b)
            .map(|((x, a), b)| (x - a) * (b - a))
            .sum::<f64>()
            / chord
    }

    fn start_phase(&mut self) {
        if self.ends.len() == 2 {
            self.previous_ends = std::mem::take(&mut self.ends);
        }
        self.previous_nodes = match self.chosen.take() {
            Some(chosen) => chosen.into_iter().map(|(_, key)| key).collect(),
            None => Vec::new(),
        };
        self.ends.clear();
        self.chord_collision = false;
        self.interpolated = 0;
        self.used = 0;
    }
}

struct BeadHessians<P> {
    inner: P,
    phase: Option<Phase>,
    hessians: HashMap<Vec<u64>, Vec<f64>>,
    saddle: Option<Vec<f64>>,
    orbit: Option<OrbitNodes>,
    beads_built: u64,
}

impl<P: Pes> BeadHessians<P> {
    fn new(inner: P) -> Self {
        Self {
            inner,
            phase: None,
            hessians: HashMap::new(),
            saddle: None,
            orbit: None,
            beads_built: 0,
        }
    }

    fn columns(&mut self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        let d = x.len();
        let mut h = vec![0.0; d * d];
        let mut unit = vec![0.0; d];
        for column in 0..d {
            unit[column] = 1.0;
            let probe = self.inner.directional(x, &unit)?;
            unit[column] = 0.0;
            if probe.value.len() != d {
                return Err(SiError::value("a bead Hessian column has the wrong length"));
            }
            if probe.value.iter().any(|value| value.is_nan()) {
                return Err(SiError::runtime("a bead Hessian column is NaN"));
            }
            for row in 0..d {
                h[row * d + column] = probe.value[row];
            }
        }
        for row in 0..d {
            for column in (row + 1)..d {
                let mean = 0.5 * (h[row * d + column] + h[column * d + row]);
                h[row * d + column] = mean;
                h[column * d + row] = mean;
            }
        }
        Ok(h)
    }

    fn built(&mut self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        let h = self.columns(x)?;
        self.beads_built += 1;
        Ok(h)
    }

    fn node(&mut self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        let key = bits(x);
        if let Some(h) = self.orbit.as_ref().and_then(|orbit| orbit.store.get(&key)) {
            return Ok(h.clone());
        }
        let h = self.built(x)?;
        let orbit = self
            .orbit
            .as_mut()
            .ok_or_else(|| SiError::runtime("missing orbit node state"))?;
        orbit.store.insert(key, h.clone());
        Ok(h)
    }

    fn choose(&mut self) -> Result<(), SiError> {
        let xs = {
            let orbit = self
                .orbit
                .as_mut()
                .ok_or_else(|| SiError::runtime("missing orbit node state"))?;
            let mut candidates: Vec<(f64, Vec<u64>)> =
                orbit.pool.iter().map(|x| (orbit.s(x), bits(x))).collect();
            let m_target = if orbit.nodes > 2 { orbit.nodes } else { 2 };
            let m = if m_target < candidates.len() {
                m_target
            } else {
                candidates.len()
            };
            let mut chosen = Vec::with_capacity(m);
            for key in &orbit.previous_nodes {
                if chosen.len() >= m {
                    break;
                }
                if let Some(pos) = candidates
                    .iter()
                    .position(|(_, candidate)| candidate == key)
                {
                    chosen.push(candidates.remove(pos));
                }
            }
            let target_order: Vec<usize> = if chosen.is_empty() {
                (0..m_target).collect()
            } else {
                (1..m_target)
                    .step_by(2)
                    .chain((0..m_target).step_by(2))
                    .collect()
            };
            for j in target_order {
                if chosen.len() >= m || candidates.is_empty() {
                    break;
                }
                let target = 0.5 * (1.0 - (PI * j as f64 / (m_target - 1) as f64).cos());
                let mut nearest = 0usize;
                let mut best_dist = (candidates[0].0 - target).abs();
                for idx in 1..candidates.len() {
                    let dist = (candidates[idx].0 - target).abs();
                    if dist.total_cmp(&best_dist).is_lt() {
                        best_dist = dist;
                        nearest = idx;
                    }
                }
                chosen.push(candidates.remove(nearest));
            }
            chosen.sort_by(|a, b| a.0.total_cmp(&b.0));
            orbit.used = chosen.len();
            if chosen.windows(2).any(|pair| {
                pair[0].0 == pair[1].0 || !pair[0].0.is_finite() || !pair[1].0.is_finite()
            }) {
                orbit.chord_collision = true;
                return Err(SiError::runtime(
                    "two orbit nodes share a chord coordinate; the orbit is not monotone along its chord",
                ));
            }
            let raw_weights: Vec<f64> = (0..chosen.len())
                .map(|j| {
                    1.0 / (0..chosen.len())
                        .filter(|&k| k != j)
                        .map(|k| 4.0 * (chosen[j].0 - chosen[k].0))
                        .product::<f64>()
                })
                .collect();
            orbit.weights = if raw_weights.iter().all(|w| w.is_finite() && *w != 0.0) {
                raw_weights
            } else {
                let logs: Vec<(f64, f64)> = (0..chosen.len())
                    .map(|j| {
                        let mut sign = 1.0_f64;
                        let mut log_abs = 0.0_f64;
                        for k in 0..chosen.len() {
                            if k != j {
                                let diff = chosen[j].0 - chosen[k].0;
                                if diff < 0.0 {
                                    sign = -sign;
                                }
                                log_abs += diff.abs().ln();
                            }
                        }
                        (sign, log_abs)
                    })
                    .collect();
                let mut min_log = f64::INFINITY;
                for &(_, l) in &logs {
                    if l < min_log {
                        min_log = l;
                    }
                }
                logs.into_iter()
                    .map(|(sign, log_abs)| sign * (min_log - log_abs).exp())
                    .collect()
            };
            let xs: Vec<Vec<f64>> = chosen
                .iter()
                .map(|(_, key)| key.iter().map(|word| f64::from_bits(*word)).collect())
                .collect();
            orbit.chosen = Some(chosen);
            xs
        };
        for x in xs {
            self.node(&x)?;
        }
        Ok(())
    }

    fn on_orbit(&mut self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        let key = bits(x);
        {
            let orbit = self
                .orbit
                .as_mut()
                .ok_or_else(|| SiError::runtime("missing orbit node state"))?;
            if orbit.ends.len() < 2 {
                orbit.ends.push(x.to_vec());
                if orbit.ends.len() == 2 && orbit.ends != orbit.previous_ends {
                    let ends = orbit.ends.clone();
                    let keys: Vec<Vec<u64>> = ends.iter().map(|end| bits(end)).collect();
                    orbit.store.retain(|k, _| keys.contains(k));
                    orbit.previous_nodes.clear();
                    orbit.pool = ends;
                } else if orbit.ends.len() == 1 && !orbit.pool.iter().any(|p| bits(p) == key) {
                    orbit.pool.push(x.to_vec());
                }
                return self.node(x);
            }
            if !orbit.pool.iter().any(|p| bits(p) == key) {
                orbit.pool.push(x.to_vec());
            }
            if orbit.exact_only {
                orbit.used = orbit.pool.len();
                return self.node(x);
            }
        }
        let needs_choose = match self.orbit.as_ref() {
            Some(orbit) => orbit.chosen.is_none(),
            None => false,
        };
        if needs_choose {
            self.choose()?;
        }
        let is_chosen = match self.orbit.as_ref() {
            Some(orbit) => match orbit.chosen.as_ref() {
                Some(chosen) => chosen.iter().any(|(_, node)| *node == key),
                None => false,
            },
            None => false,
        };
        if is_chosen {
            return self.node(x);
        }
        let mut h = {
            let orbit = self
                .orbit
                .as_ref()
                .ok_or_else(|| SiError::runtime("missing orbit node state"))?;
            let chosen = orbit
                .chosen
                .as_ref()
                .ok_or_else(|| SiError::runtime("missing chosen orbit nodes"))?;
            let s = orbit.s(x);
            let d = x.len();
            let mut h = vec![0.0; d * d];
            let mut total = 0.0;
            for ((node_s, node_key), weight) in chosen.iter().zip(&orbit.weights) {
                let node_h = match orbit.store.get(node_key) {
                    Some(stored) => stored,
                    None => self
                        .hessians
                        .get(node_key)
                        .ok_or_else(|| SiError::runtime("missing stored node Hessian"))?,
                };
                if s == *node_s {
                    let h_out = node_h.clone();
                    if let Some(orbit_mut) = self.orbit.as_mut() {
                        orbit_mut.interpolated += 1;
                    }
                    return Ok(h_out);
                }
                let factor = weight / (s - node_s);
                total += factor;
                for (out, value) in h.iter_mut().zip(node_h) {
                    *out += factor * value;
                }
            }
            for value in &mut h {
                *value /= total;
            }
            h
        };
        if let Some(orbit) = self.orbit.as_mut() {
            orbit.interpolated += 1;
        }
        let _ = &mut h;
        Ok(h)
    }

    fn hessian(&mut self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        let key = bits(x);
        if !self.hessians.contains_key(&key) {
            let h = if self.orbit.is_some() {
                self.on_orbit(x)?
            } else {
                self.built(x)?
            };
            self.hessians.insert(key.clone(), h);
        }
        self.hessians
            .get(&key)
            .cloned()
            .ok_or_else(|| SiError::runtime("missing cached bead Hessian"))
    }
}

impl<P: Pes> Pes for BeadHessians<P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.inner.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let d = x.len();
        if v.len() != d {
            return Err(SiError::value("HVP direction does not match the geometry"));
        }
        let h = match self.phase {
            Some(Phase::Hill) => self.hessian(x)?,
            Some(Phase::Saddle) => {
                if self.saddle.is_none() {
                    let assembled = self.columns(x)?;
                    self.saddle = Some(assembled);
                }
                match self.saddle.as_ref() {
                    Some(saddle) => saddle.clone(),
                    None => return Err(SiError::runtime("missing assembled saddle Hessian")),
                }
            }
            _ => return self.inner.directional(x, v),
        };
        let value: Vec<f64> = (0..d)
            .map(|row| (0..d).map(|column| h[row * d + column] * v[column]).sum())
            .collect();
        let mut scale = 0.0_f64;
        for item in h.iter().chain(&value) {
            let abs = item.abs();
            if abs > scale {
                scale = abs;
            }
        }
        Ok(DirectionalProduct {
            value,
            cubic: Vec::new(),
            quartic: Vec::new(),
            ops: (2 * d * d) as u64,
            scale,
        })
    }

    fn set_phase(&mut self, phase: Phase) {
        if phase != Phase::Hill {
            self.hessians.clear();
        } else if let Some(orbit) = self.orbit.as_mut() {
            orbit.start_phase();
        }
        self.phase = Some(phase);
        self.inner.set_phase(phase);
    }

    /// The Hill phase interpolates. The search asks the well itself.
    fn curvature_depends_on_phase(&self) -> bool {
        true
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

struct CentralDifference<P> {
    inner: P,
}

impl<P: Pes> CentralDifference<P> {
    fn new(inner: P) -> Self {
        Self { inner }
    }
}

impl<P: Pes> Pes for CentralDifference<P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.inner.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let n = x.len();
        if v.len() != n {
            return Err(SiError::value("HVP direction does not match the geometry"));
        }
        if v.iter().all(|item| *item == 0.0) {
            return Ok(DirectionalProduct {
                value: vec![0.0; n],
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 0,
                scale: 0.0,
            });
        }
        let mut points: Vec<f64> = x.iter().zip(v).map(|(a, b)| a + HESS_STEP * b).collect();
        points.extend(x.iter().zip(v).map(|(a, b)| a - HESS_STEP * b));
        let gradient = self
            .evaluate(&points, 2, n, 1)
            .gradient
            .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
        let value: Vec<f64> = (0..n)
            .map(|i| (gradient[i] - gradient[n + i]) / (2.0 * HESS_STEP))
            .collect();
        let mut scale = 1.0_f64;
        for item in &value {
            let abs = item.abs();
            if abs > scale {
                scale = abs;
            }
        }
        Ok(DirectionalProduct {
            value,
            cubic: Vec::new(),
            quartic: Vec::new(),
            ops: (4 * n) as u64,
            scale,
        })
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

struct NodeRung {
    nodes: usize,
    used: usize,
    interpolated: u64,
    exact_beads: u64,
    rate: Result<ColdRate, SiError>,
}

fn node_ladder<P: Pes>(
    beads: &mut BeadHessians<P>,
    tol: f64,
    mut run: impl FnMut(&mut BeadHessians<P>) -> Result<ColdRate, SiError>,
) -> Result<(Vec<NodeRung>, usize), SiError> {
    beads.orbit = Some(OrbitNodes::new(2));
    let mut rungs: Vec<NodeRung> = Vec::new();
    let mut nodes = 2usize;
    loop {
        if let Some(orbit) = beads.orbit.as_mut() {
            orbit.nodes = nodes;
        }
        let rate = run(beads);
        let (used, interpolated, exact_only, chord_collision, pool) = match beads.orbit.as_ref() {
            Some(orbit) => (
                orbit.used,
                orbit.interpolated,
                orbit.exact_only,
                orbit.chord_collision,
                orbit.pool.len(),
            ),
            None => return Err(SiError::runtime("missing orbit node state")),
        };
        let previous = rungs
            .last()
            .and_then(|rung| rung.rate.as_ref().ok().map(|r| r.log_kappa));
        let converged = match (&rate, previous) {
            (Ok(current), Some(prev))
                if !exact_only && interpolated > 0 && (current.log_kappa - prev).abs() <= tol =>
            {
                Some(nodes)
            }
            _ => None,
        };
        if rate.is_err() && exact_only {
            return Err(SiError::runtime(
                "exact-only fallback failed on the node ladder",
            ));
        }
        let fallback = rate.is_err() && (chord_collision || used >= pool);
        rungs.push(NodeRung {
            nodes,
            used,
            interpolated,
            exact_beads: beads.beads_built,
            rate,
        });
        if let Some(converged_nodes) = converged {
            return Ok((rungs, converged_nodes));
        }
        if fallback {
            if let Some(orbit) = beads.orbit.as_mut() {
                orbit.exact_only = true;
            }
            nodes = if pool > nodes { pool } else { nodes };
        } else {
            nodes = 2 * nodes - 1;
        }
        if nodes > 513 {
            return Err(SiError::runtime(
                "node ladder exceeded 513 Chebyshev-Lobatto nodes without converging",
            ));
        }
    }
}

fn proton_crossover_temperature() -> Result<f64, SiError> {
    let masses = coupled_masses();
    let mut well = CoupledWell::new(1.0);
    let hessian = well
        .evaluate(&[0.0, 0.0], 1, 2, 2)
        .hessian
        .ok_or_else(|| SiError::runtime("missing CoupledWell saddle Hessian"))?;
    let a = hessian[0] / masses[0];
    let b = hessian[1] / (masses[0] * masses[1]).sqrt();
    let d = hessian[3] / masses[1];
    let trace = a + d;
    let disc = ((a - d) * (a - d) + 4.0 * b * b).sqrt();
    let lambda_min = 0.5 * (trace - disc);
    if !(lambda_min < 0.0) {
        return Err(SiError::runtime("saddle has no unstable mode"));
    }
    let omega_b = (-lambda_min).sqrt();
    Ok(omega_b / (2.0 * PI * KB_DEFAULT))
}

fn verify_station(temperature: f64, target_nodes: usize) -> Result<(), SiError> {
    let masses = coupled_masses();
    let x_ts = vec![0.0, 0.0];
    let e_ts = CoupledWell::new(1.0).evaluate(&x_ts, 1, 2, 0).energy[0];
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    };

    let mut exact_all = BeadHessians::new(CoupledWell::new(1.0));
    let exact_ref = cold_ln_kappa(&mut exact_all, &system, beta)?;

    let mut exact_ladder = BeadHessians::new(CoupledWell::new(1.0));
    let (exact_rungs, exact_converged) =
        node_ladder(&mut exact_ladder, action_tolerance(), |pes| {
            cold_ln_kappa(pes, &system, beta)
        })?;
    if exact_converged != target_nodes {
        return Err(SiError::runtime(format!(
            "exact node ladder at {temperature} K converged at {exact_converged}, wanted {target_nodes}"
        )));
    }
    let exact_last = exact_rungs
        .last()
        .ok_or_else(|| SiError::runtime("empty exact node ladder"))?;
    if exact_last.nodes != target_nodes
        || exact_last.used != target_nodes
        || exact_last.exact_beads != target_nodes as u64
        || exact_last.interpolated == 0
    {
        return Err(SiError::runtime(
            "exact node ladder final rung counts did not match the converged node count",
        ));
    }
    let exact_rate = match &exact_last.rate {
        Ok(rate) => rate,
        Err(_) => return Err(SiError::runtime("exact node ladder final rung failed")),
    };
    let exact_delta = (exact_rate.log_kappa - exact_ref.log_kappa).abs();
    if !(exact_delta.is_finite() && exact_delta <= 1.0e-9) {
        return Err(SiError::runtime(format!(
            "exact node ladder delta_ln_kappa {exact_delta:.3e} exceeded 1e-9"
        )));
    }

    let mut fd_all = BeadHessians::new(CentralDifference::new(CoupledWell::new(1.0)));
    let fd_ref = cold_ln_kappa(&mut fd_all, &system, beta)?;

    let mut fd_ladder = BeadHessians::new(CentralDifference::new(CoupledWell::new(1.0)));
    let (fd_rungs, fd_converged) = node_ladder(&mut fd_ladder, action_tolerance(), |pes| {
        cold_ln_kappa(pes, &system, beta)
    })?;
    if fd_converged != target_nodes {
        return Err(SiError::runtime(format!(
            "central-difference node ladder at {temperature} K converged at {fd_converged}, wanted {target_nodes}"
        )));
    }
    let fd_last = fd_rungs
        .last()
        .ok_or_else(|| SiError::runtime("empty central-difference node ladder"))?;
    if fd_last.nodes != target_nodes
        || fd_last.used != target_nodes
        || fd_last.exact_beads != target_nodes as u64
        || fd_last.interpolated == 0
    {
        return Err(SiError::runtime(
            "central-difference node ladder final rung counts did not match the converged node count",
        ));
    }
    let fd_rate = match &fd_last.rate {
        Ok(rate) => rate,
        Err(_) => {
            return Err(SiError::runtime(
                "central-difference node ladder final rung failed",
            ))
        }
    };
    let fd_delta = (fd_rate.log_kappa - fd_ref.log_kappa).abs();
    if !(fd_delta.is_finite() && fd_delta <= 1.0e-9) {
        return Err(SiError::runtime(format!(
            "central-difference node ladder delta_ln_kappa {fd_delta:.3e} exceeded 1e-9"
        )));
    }
    Ok(())
}

#[test]
fn proton_well_node_ladder_reaches_seventeen_nodes_at_095_tc() -> Result<(), SiError> {
    let tc = proton_crossover_temperature()?;
    for (temperature, target_nodes) in [
        (0.95 * tc, 17usize),
        (150.0 / 246.587_512_514_871_95 * tc, 33usize),
        (150.0, 65usize),
    ] {
        verify_station(temperature, target_nodes)?;
    }
    Ok(())
}
