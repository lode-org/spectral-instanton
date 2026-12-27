//! Primitive ring polymer for the same golden-rule rate.
//!
//! The ring is not folded and its determinant is the one of all beads, so it
//! shares neither the path basis nor the boundary operators with the two-panel
//! solver. It is the second-order comparison, and it checks the two-panel
//! determinant and its rigid motions.

use ndarray::{s, Array2};
use rgsafemath_core::{exp_certified, ln_certified, ndarray_ext::gemm_dot2_nd, repro_sum};

use super::dense::{from_row_major, log_abs_inertia, mass_weighted, row_major, symmetrize_in_place};
use super::mesh::{
    orthonormal_columns, path_rigid_generators, seed_turning_points, surface, surface_gradients,
    surface_hessians, total_time_curvature, SurfaceCalls,
};
use super::newton::{find_stationary_path, ActionGradient, DiscreteAction, NewtonOptions};
use super::path_hessian::PathHessian;
use super::partition::{log_unnormalized_rate, reactant_factor, rigid_force};
use super::{LobattoGoldenOptions, LobattoGoldenSeed};
use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::pes::Pes;

/// Result of [`rpi_golden_rule_rate`].
#[derive(Debug, Clone)]
pub struct RpiGoldenRate {
    pub rate: f64,
    pub log_rate: f64,
    /// As [`LobattoGoldenRate::rate_times_zr`](super::LobattoGoldenRate::rate_times_zr).
    pub rate_times_zr: f64,
    pub log_rate_times_zr: f64,
    pub action: f64,
    pub tau: f64,
    pub tau_curvature: f64,
    pub hop: Vec<f64>,
    pub log_partition: f64,
    /// As [`LogRateError::reactant`](super::LogRateError::reactant).
    pub reactant_offset: Option<f64>,
    /// Beads on the reactant and the product surface.
    pub beads: [usize; 2],
    /// Largest component of the scaled gradient at the end.
    pub residual: f64,
    pub iterations: usize,
    pub calls: SurfaceCalls,
}

/// Beads of a ring. Bead `0` and bead `beads[0]` are the two hops.
#[derive(Clone, Copy)]
struct RingLayout {
    dim: usize,
    beads: [usize; 2],
}

impl RingLayout {
    fn total(&self) -> usize {
        self.beads[0] + self.beads[1]
    }

    fn n_coord(&self) -> usize {
        self.total() * self.dim
    }

    /// Offsets of the beads on one surface from hop to hop.
    fn chain(&self, alpha: usize) -> Vec<usize> {
        let first = if alpha == 0 { 0 } else { self.beads[0] };
        (first..=first + self.beads[alpha])
            .map(|bead| bead % self.total() * self.dim)
            .collect()
    }

    /// Signed time step of one surface, and its derivative by `tau`.
    fn step(&self, tau: f64, period: f64, alpha: usize) -> (f64, f64) {
        let count = self.beads[alpha] as f64;
        if alpha == 0 {
            (tau / count, 1.0 / count)
        } else {
            ((period - tau) / count, -1.0 / count)
        }
    }

    /// Straight chains from the hop to the turning points of the seed and back.
    fn seed(
        &self,
        seed: &LobattoGoldenSeed,
        period: f64,
        min_split: f64,
    ) -> Result<Vec<f64>, SiError> {
        let turning = seed_turning_points(seed, self.dim, period, min_split)?;
        let mut z = vec![0.0; self.n_coord() + 1];
        for (alpha, end) in turning.into_iter().enumerate() {
            let count = self.beads[alpha];
            for (k, &bead) in self.chain(alpha)[..count].iter().enumerate() {
                let fraction = 1.0 - (2.0 * k as f64 / count as f64 - 1.0).abs();
                for a in 0..self.dim {
                    z[bead + a] = seed.hop[a] + fraction * (end[a] - seed.hop[a]);
                }
            }
        }
        z[self.n_coord()] = seed.tau;
        Ok(z)
    }
}

/// Weight of bead `k` of a chain of `count` steps in the trapezoidal rule.
fn trapezoid(k: usize, count: usize) -> f64 {
    if k == 0 || k == count {
        0.5
    } else {
        1.0
    }
}

struct ChainSamples {
    points: Vec<f64>,
    energy: Vec<f64>,
    gradient: Vec<f64>,
}

struct RingAction<'a, R, P> {
    pair: &'a mut DiabaticPair<R, P>,
    ring: RingLayout,
    free_cartesian: bool,
    calls: SurfaceCalls,
}

impl<R: Pes, P: Pes> RingAction<'_, R, P> {
    fn sample_chain(&mut self, z: &[f64], alpha: usize) -> Result<ChainSamples, SiError> {
        let d = self.ring.dim;
        let points: Vec<f64> = self
            .ring
            .chain(alpha)
            .into_iter()
            .flat_map(|bead| z[bead..bead + d].iter().copied())
            .collect();
        let (energy, gradient) =
            surface_gradients(surface(self.pair, alpha), &points, d, &mut self.calls)?;
        Ok(ChainSamples {
            points,
            energy,
            gradient,
        })
    }

    /// Cartesian rigid motions of all beads.
    fn rigid_generators(&self, z: &[f64]) -> Result<Array2<f64>, SiError> {
        let beads: Vec<(usize, bool)> = (0..self.ring.total())
            .map(|bead| (bead * self.ring.dim, true))
            .collect();
        path_rigid_generators(z, &self.pair.masses, &beads, self.ring.n_coord())
    }

    /// Second derivatives of the action by the beads and `tau`.
    fn second_derivatives(
        &mut self,
        z: &[f64],
        samples: &<Self as DiscreteAction>::Samples,
    ) -> Result<Array2<f64>, SiError> {
        let (d, n) = (self.ring.dim, self.ring.n_coord());
        let mut hessian = Array2::<f64>::zeros((n + 1, n + 1));
        for (alpha, chain) in samples.iter().enumerate() {
            let (_, _, curvatures) =
                surface_hessians(surface(self.pair, alpha), &chain.points, d, &mut self.calls)?;
            let (step, rate) = self.ring.step(z[n], self.pair.period, alpha);
            let beads = self.ring.chain(alpha);
            for ends in beads.windows(2) {
                for (a, mass) in self.pair.masses.iter().enumerate() {
                    let (from, to) = (ends[0] + a, ends[1] + a);
                    let change = z[to] - z[from];
                    let stiffness = mass / step;
                    let coupling = -stiffness * change * rate / step;
                    hessian[[from, from]] += stiffness;
                    hessian[[to, to]] += stiffness;
                    hessian[[from, to]] -= stiffness;
                    hessian[[to, from]] -= stiffness;
                    hessian[[from, n]] -= coupling;
                    hessian[[to, n]] += coupling;
                    hessian[[n, n]] += stiffness * (change * rate / step).powi(2);
                }
            }
            for (k, &bead) in beads.iter().enumerate() {
                let weight = trapezoid(k, self.ring.beads[alpha]);
                for a in 0..d {
                    hessian[[bead + a, n]] += weight * rate * chain.gradient[k * d + a];
                    for b in 0..d {
                        hessian[[bead + a, bead + b]] += weight * step * curvatures[k][a * d + b];
                    }
                }
            }
        }
        let coupling = hessian.slice(s![..n, n]).to_owned();
        hessian.slice_mut(s![n, ..n]).assign(&coupling);
        symmetrize_in_place(&mut hessian);
        Ok(hessian)
    }

    /// Logarithm of the fluctuation factor
    /// `sqrt(det(Z^T Z) / (|eps_0|^(n_0 d) |eps_1|^(n_1 d) |det' H|))` with the
    /// mass-weighted Hessian `H` and rigid motions `Z` of all beads.
    fn log_fluctuation(&self, z: &[f64], hessian: &Array2<f64>) -> Result<f64, SiError> {
        let (d, n) = (self.ring.dim, self.ring.n_coord());
        let masses = self.pair.masses.repeat(self.ring.total());
        let weighted = mass_weighted(&row_major(&hessian.slice(s![..n, ..n]).to_owned()), &masses)?;
        let (log_gram, block) = if self.free_cartesian {
            let mut rigid = self.rigid_generators(z)?;
            for (mut row, mass) in rigid.rows_mut().into_iter().zip(&masses) {
                row *= mass.sqrt();
            }
            let modes = rigid.ncols();
            let (log_gram, _) = log_abs_inertia(&gemm_dot2_nd(rigid.t(), rigid.view()))?;
            let internal = linalg::orthonormal_complement(&row_major(&rigid), n, modes)?;
            let internal = from_row_major(n, n - modes, internal)?;
            let image = gemm_dot2_nd(internal.t(), weighted.view());
            (log_gram, gemm_dot2_nd(image.view(), internal.view()))
        } else {
            (0.0, weighted)
        };
        let (log_det, negative) = log_abs_inertia(&block)?;
        let mut terms = vec![log_gram, -log_det];
        let mut expected = 0;
        for alpha in 0..2 {
            let (step, _) = self.ring.step(z[n], self.pair.period, alpha);
            let size = self.ring.beads[alpha] * d;
            terms.push(-(size as f64) * ln_certified(step.abs()));
            // The kinetic term of a chain in negative time is negative.
            if step < 0.0 {
                expected += size;
            }
        }
        if negative != expected {
            let [reactant, product] = self.ring.beads;
            return Err(SiError::runtime(format!(
                "the ring polymer with {reactant} and {product} beads has {negative} negative fluctuations and a stable one has {expected}"
            )));
        }
        Ok(0.5 * repro_sum(&terms))
    }
}

impl<R: Pes, P: Pes> DiscreteAction for RingAction<'_, R, P> {
    type Samples = [ChainSamples; 2];

    fn period(&self) -> f64 {
        self.pair.period
    }

    fn hbar(&self) -> f64 {
        self.pair.hbar
    }

    fn sample(&mut self, z: &[f64]) -> Result<Self::Samples, SiError> {
        Ok([self.sample_chain(z, 0)?, self.sample_chain(z, 1)?])
    }

    fn gradient(&self, z: &[f64], samples: &Self::Samples) -> ActionGradient {
        let (d, n) = (self.ring.dim, self.ring.n_coord());
        let mut gradient = vec![0.0; n + 1];
        let (mut action, mut tau_terms) = (Vec::new(), Vec::new());
        let mut tau_magnitude = 0.0;
        for (alpha, chain) in samples.iter().enumerate() {
            let (step, rate) = self.ring.step(z[n], self.pair.period, alpha);
            let beads = self.ring.chain(alpha);
            let (mut kinetic, mut potential) = (0.0, 0.0);
            for ends in beads.windows(2) {
                for (a, mass) in self.pair.masses.iter().enumerate() {
                    let change = z[ends[1] + a] - z[ends[0] + a];
                    let momentum = mass * change / step;
                    gradient[ends[0] + a] -= momentum;
                    gradient[ends[1] + a] += momentum;
                    kinetic += 0.5 * momentum * change;
                }
            }
            for (k, &bead) in beads.iter().enumerate() {
                let weight = step * trapezoid(k, self.ring.beads[alpha]);
                potential += weight * chain.energy[k];
                for (a, force) in chain.gradient[k * d..(k + 1) * d].iter().enumerate() {
                    gradient[bead + a] += weight * force;
                }
            }
            action.extend([kinetic, potential]);
            tau_terms.push(rate * (potential - kinetic) / step);
            tau_magnitude += (rate / step).abs() * (potential.abs() + kinetic.abs());
        }
        gradient[n] = repro_sum(&tau_terms);
        ActionGradient {
            action: repro_sum(&action),
            gradient,
            tau_magnitude,
        }
    }

    fn hessian(&mut self, z: &[f64], samples: &Self::Samples) -> Result<PathHessian, SiError> {
        Ok(self.second_derivatives(z, samples)?.into())
    }

    fn rigid_basis(&self, z: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        self.free_cartesian
            .then(|| orthonormal_columns(&self.rigid_generators(z)?))
            .transpose()
    }
}

/// Golden-rule rate of a primitive ring polymer with `beads` on the reactant
/// and the product surface, Richardson, Bauer and Thoss, J. Chem. Phys. 143,
/// 134115 (2015), Eqs. (39) to (51).
///
/// The error of the action and of the rate falls with the square of the number
/// of beads. The elements and the determinant mesh of `options` do not apply.
pub fn rpi_golden_rule_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    beads: [usize; 2],
    options: &LobattoGoldenOptions,
) -> Result<RpiGoldenRate, SiError> {
    options.validate()?;
    if beads[0] < 2 || beads[1] < 2 {
        return Err(SiError::value(
            "a ring polymer needs at least two beads on each surface",
        ));
    }
    let free_cartesian = options.free_cartesian;
    let ring = RingLayout {
        dim: pair.masses.len(),
        beads,
    };
    let mut z = ring.seed(seed, pair.period, options.min_split)?;
    let mut action = RingAction {
        pair: &mut *pair,
        ring,
        free_cartesian,
        calls: SurfaceCalls::default(),
    };
    let newton = NewtonOptions {
        tolerance: options.newton_tolerance,
        max_iterations: options.max_iterations,
        min_split: options.min_split,
        whole_steps: false,
        trace: None,
    };
    let path = find_stationary_path(&mut action, &mut z, None, &newton)?;
    if !path.converged() {
        return Err(path.refusal());
    }
    if free_cartesian {
        let chains = path.samples.each_ref();
        let surfaces = chains.map(|chain| (&chain.points[..], &chain.gradient[..]));
        rigid_force(surfaces, &action.pair.masses)?;
    }
    let hessian = action.second_derivatives(&z, &path.samples)?;
    let log_fluctuation = action.log_fluctuation(&z, &hessian)?;
    let rigid = action.rigid_basis(&z)?;
    let tau_curvature = total_time_curvature(&hessian.into(), rigid.as_ref())?;
    let mut calls = action.calls;

    let reactant = reactant_factor(pair, seed, options, &mut calls)?;
    if !reactant.has_rigid_modes(rigid.map_or(0, |basis| basis.ncols())) {
        return Err(SiError::value(
            "the hop and the reactant minimum have different rigid motions",
        ));
    }
    let hop = z[..ring.dim].to_vec();
    let log_rate_times_zr =
        log_unnormalized_rate(pair, &hop, path.action, tau_curvature, log_fluctuation)?;
    let log_rate = log_rate_times_zr - reactant.log_partition;
    Ok(RpiGoldenRate {
        rate: exp_certified(log_rate),
        log_rate,
        rate_times_zr: exp_certified(log_rate_times_zr),
        log_rate_times_zr,
        action: path.action,
        tau: z[ring.n_coord()],
        tau_curvature,
        hop,
        log_partition: reactant.log_partition,
        reactant_offset: reactant.offset,
        beads,
        residual: path.residual,
        iterations: path.iterations,
        calls,
    })
}
