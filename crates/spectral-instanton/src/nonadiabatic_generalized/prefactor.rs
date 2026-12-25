//! Value of a branch at a stationary path.

use super::branch::Branch;
use super::closed_ring::{free_vertices, Ring};
use super::nested::Rules;
use super::stationary::{Problem, Stationary};
use super::{Refusal, PI};

/// Smallest `W h^2` of an element, with its mean curvature `W`, that is accepted.
///
/// The free propagator of an element has a caustic at `-pi^2`.
const SMALLEST_PHASE: f64 = -6.25;

/// Fluctuation integral of a branch around a stationary path.
///
/// `c(0)` and the rate are `flux` and `rate` times `exp(ln_weight)`, in units of
/// `1/(beta hbar)^2` and `1/(beta hbar)`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Fluctuation {
    pub(super) action: f64,
    pub(super) ln_weight: f64,
    pub(super) flux: f64,
    /// `None` when the correlation function does not decay in real time.
    pub(super) rate: Option<f64>,
    /// Product of the changes of the two flux operators with the imaginary time, with the
    /// sign of `flux`, and the curvature `K - h.C.h`.
    pub(super) response: f64,
    pub(super) curvature: f64,
}

impl Problem<'_> {
    /// Value of a branch from the quadratic expansion of the action at `point`.
    ///
    /// The nodes between the vertices are unbounded and integrate in closed
    /// form. The free vertices are integrated inside their bounds, which gives
    /// the mean displacement `<u>` and the covariance `C`. A flux operator
    /// contributes `phi = phi_0 + a.u + b s` for a displacement `s` of the
    /// imaginary time, and the action contributes the coupling `s h.u`. With
    /// `K` the second derivative of the action by `sigma` at fixed vertices, the
    /// correlation function falls in real time with the curvature `K - h.C.h`,
    /// and the average over path and time is
    /// ```text
    /// <phi phi'> = m m' + a.C.a' + r r' / (K - h.C.h),
    /// m = phi_0 + a.<u>,   r = b - a.C.h.
    /// ```
    /// For unbounded vertices, `C` is the inverse Hessian and `K - h.C.h` is
    /// the second derivative of the stationary action.
    ///
    /// `point` may be the path of another branch with the same flux operators. The
    /// ratio of the two electronic amplitudes then belongs to the prefactor, and
    /// the expansion is the one of the other branch.
    pub(super) fn fluctuation(
        &self,
        branch: &Branch,
        x_alpha: f64,
        point: &Stationary,
        rules: &Rules,
    ) -> Result<Fluctuation, Refusal> {
        let reduction = &point.reduction;
        let (smallest_phase, ln_measure) = point.ring.measure(&self.mesh);
        if smallest_phase < SMALLEST_PHASE {
            self.coarse.set(true);
            return Err(Refusal::CoarseMesh);
        }
        let other;
        let ring = if *branch == point.branch {
            &point.ring
        } else {
            other = self.ring(branch, point.ring.sigma, point.ring.path.clone())?;
            &other
        };
        let bounds = branch.bounds(x_alpha);
        let free = free_vertices(&bounds);
        let k = free.len();
        let moments = ring
            .boxed(reduction, &bounds, &free, &reduction.gradient)
            .moments(rules)?;
        let covariance = |a: &[f64], b: &[f64]| -> f64 {
            (0..k)
                .map(|i| a[i] * dot(&moments.covariance[i * k..(i + 1) * k], b))
                .sum()
        };
        let pick = |v: &[f64; 4]| -> Vec<f64> { free.iter().map(|&i| v[i]).collect() };

        let coupling = pick(&reduction.time_gradient);
        let curvature = reduction.time_curvature - covariance(&coupling, &coupling);
        let mut mean = [self.system.coupling; 2];
        let mut slope = [vec![0.0; k], vec![0.0; k]];
        let mut response = [0.0; 2];
        for half in 0..2 {
            if Ring::is_nuclear(branch, half) {
                let momentum = ring.momentum(reduction, half);
                slope[half] = pick(&momentum.slope.map(|s| 0.5 * s));
                mean[half] = 0.5 * momentum.value + dot(&slope[half], &moments.mean);
                response[half] = 0.5 * momentum.rate - covariance(&slope[half], &coupling);
            }
        }
        let path_average = mean[0] * mean[1] + covariance(&slope[0], &slope[1]);
        // Both flux operators are anti-Hermitian, so their product is negative.
        let sign = -ring.sign;
        let inner = ring.path.len() - 4;
        Ok(Fluctuation {
            action: ring.action,
            ln_weight: ln_measure - ring.action
                + 0.5 * (inner as f64 * (2.0 * PI).ln() - reduction.log_det)
                + moments.ln_value,
            flux: sign * path_average,
            response: sign * response[0] * response[1],
            curvature,
            rate: (curvature < 0.0).then(|| {
                let average = path_average + response[0] * response[1] / curvature;
                sign * average * (2.0 * PI / -curvature).sqrt()
            }),
        })
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
