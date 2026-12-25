//! Saddle index and the lowest mode, from rgsaddle.
//!
//! [`index_at`] is the Lanczos index check added in `c0838c9e`. An index
//! that it cannot settle is refused, never returned as a count. The lowest
//! mode is a Lanczos estimate from [`MinModeSession`], with the Hessian
//! action supplied by the rgpot gate. Neither call diagonalises a dense
//! finite-difference Hessian.

use std::sync::Mutex;

use ndarray::{Array1, ArrayView1};
use rgsaddle::{
    index_at, IndexCheck, IndexReport, MinModeConfig, MinModeKind, MinModeSession, PointSurface,
    SaddleError,
};

use crate::error::SiError;
use crate::forcegate::RgpotGate;
use crate::galerkin::reorthogonalize;
use crate::linalg::{self, EPS};
use crate::pes::Pes;

struct GateSurface<F> {
    gate: Mutex<RgpotGate<F>>,
}

impl<F> PointSurface for GateSurface<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let xs = x
            .as_slice()
            .ok_or_else(|| SaddleError::Invalid("index point is not contiguous".into()))?;
        let mut gate = self.gate.lock().unwrap_or_else(|err| err.into_inner());
        let (energy, gradient) = gate
            .one(xs)
            .map_err(|err| SaddleError::Invalid(err.to_string()))?;
        Ok((energy, Array1::from_vec(gradient)))
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let xs = x
            .as_slice()
            .ok_or_else(|| SaddleError::Invalid("index point is not contiguous".into()))?;
        let dir = v
            .as_slice()
            .ok_or_else(|| SaddleError::Invalid("index direction is not contiguous".into()))?;
        let mut gate = self.gate.lock().unwrap_or_else(|err| err.into_inner());
        let product = gate
            .hvp(xs, dir)
            .map_err(|err| SaddleError::Invalid(err.to_string()))?;
        Ok(Some(Array1::from_vec(product)))
    }
}

fn take<F>(surface: GateSurface<F>) -> RgpotGate<F> {
    surface
        .gate
        .into_inner()
        .unwrap_or_else(|err| err.into_inner())
}

/// [`index_at`] with a count that is certain. A report with modes whose sign
/// is open is [`SiError::UnresolvedMorse`], since its count is a lower bound
/// only: a second-order point can look like a first-order saddle there. The
/// error names the listed mode that is the hardest to place.
pub(crate) fn settled_index<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    check: IndexCheck,
) -> Result<IndexReport, SiError> {
    let report = index_at(surface, x, check)
        .map_err(|err| SiError::runtime(format!("rgsaddle index: {err}")))?;
    if report.unresolved == 0 {
        return Ok(report);
    }
    let overlap = |&(value, residual): &(f64, f64)| residual - (value - check.negative).abs();
    let (value, residual) = report
        .values
        .iter()
        .copied()
        .zip(report.residuals.iter().copied())
        .max_by(|a, b| overlap(a).total_cmp(&overlap(b)))
        .unwrap_or((f64::NAN, f64::NAN));
    Err(SiError::unresolved_morse(
        report.negative,
        report.unresolved,
        residual,
        value.abs(),
    ))
}

/// Projected index at `x`, using [`IndexCheck::first_order`]. An index that
/// stays open within its limit of Hessian products is refused with
/// [`SiError::UnresolvedMorse`].
pub fn saddle_index<F>(
    gate: RgpotGate<F>,
    x: &[f64],
) -> Result<(RgpotGate<F>, IndexReport), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    let surface = GateSurface {
        gate: Mutex::new(gate),
    };
    let report = settled_index(&surface, ArrayView1::from(x), IndexCheck::first_order())?;
    Ok((take(surface), report))
}

/// Lowest curvature direction at `x`. The seed is the first coordinate axis;
/// Lanczos replaces it.
pub fn lowest_mode<F>(
    gate: RgpotGate<F>,
    x: &[f64],
) -> Result<(RgpotGate<F>, Vec<f64>, f64), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    if x.is_empty() {
        return Err(SiError::value("lowest mode needs a coordinate"));
    }
    let surface = GateSurface {
        gate: Mutex::new(gate),
    };
    let mut config = MinModeConfig::default();
    config.kind = MinModeKind::Lanczos;
    let mut seed = Array1::zeros(x.len());
    seed[0] = 1.0;
    let mut session = MinModeSession::new(config, Array1::from_vec(x.to_vec()), seed)
        .map_err(|err| SiError::runtime(format!("rgsaddle mode: {err}")))?;
    // A minimum-mode query needs the residual-converged Ritz vector.
    // rgsaddle's stock torque window is an early stop for saddle-search
    // translations and does not certify the lowest-curvature direction.
    session.set_torque_window(Some(false));
    let estimate = session
        .estimate_mode(&surface)
        .map_err(|err| SiError::runtime(format!("rgsaddle mode: {err}")))?;
    Ok((take(surface), estimate.mode.to_vec(), estimate.curvature))
}

/// Full mass-weighted vibrational spectrum at `x`, built from `Pes::directional`.
#[derive(Debug, Clone)]
pub struct VibrationalSpectrum {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors_mw: Vec<Vec<f64>>,
    pub products: u64,
}

/// Mass-weighted Hessian spectrum at `x` using only `Pes::directional`.
/// When `full_basis` is true, a unit-axis seed restarts Lanczos on the
/// orthogonal complement so a symmetric invariant subspace does not stop early.
pub fn vibrational_spectrum<P: Pes>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    full_basis: bool,
) -> Result<VibrationalSpectrum, SiError> {
    let d = x.len();
    if d == 0 || masses.len() != d || masses.iter().any(|&m| !(m.is_finite() && m > 0.0)) {
        return Err(SiError::value(
            "vibrational_spectrum requires positive finite masses matching x",
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value(
            "vibrational_spectrum coordinates must be finite",
        ));
    }
    let mut inv_sqrt_m = Vec::with_capacity(d);
    for &m in masses {
        inv_sqrt_m.push(1.0 / m.sqrt());
    }

    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(d);
    let mut h_mat = vec![0.0_f64; d * d];
    let mut products = 0u64;
    let roundoff = (d as f64) * EPS;
    let mut h_norm = 0.0_f64;

    let mut apply_mw = |pes: &mut P, q_mw: &[f64]| -> Result<Vec<f64>, SiError> {
        let mut dir_cart = Vec::with_capacity(d);
        for a in 0..d {
            dir_cart.push(inv_sqrt_m[a] * q_mw[a]);
        }
        let prod = pes.directional(x, &dir_cart)?;
        if prod.value.len() != d {
            return Err(SiError::runtime("directional product dimension mismatch"));
        }
        if prod.value.iter().any(|v| !v.is_finite()) {
            return Err(SiError::NonFiniteCurvature);
        }
        products = products
            .checked_add(1)
            .ok_or_else(|| SiError::runtime("vibrational_spectrum product count overflowed"))?;
        let mut out_mw = Vec::with_capacity(d);
        for (&inv_s, &val) in inv_sqrt_m.iter().zip(&prod.value) {
            out_mw.push(inv_s * val);
        }
        Ok(out_mw)
    };

    let next_seed = |basis: &[Vec<f64>]| -> Result<Option<Vec<f64>>, SiError> {
        for axis in 0..d {
            let mut candidate = vec![0.0; d];
            candidate[axis] = 1.0;
            reorthogonalize(&mut candidate, basis, &[])?;
            let norm: f64 = candidate.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > roundoff {
                for v in &mut candidate {
                    *v /= norm;
                }
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    };

    let mut w = next_seed(&q_basis)?
        .ok_or_else(|| SiError::runtime("failed to pick initial Krylov vector"))?;

    while q_basis.len() < d {
        let j = q_basis.len();
        q_basis.push(w);
        let mut z = apply_mw(pes, &q_basis[j])?;
        let apply_norm = z.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !apply_norm.is_finite() {
            return Err(SiError::NonFiniteCurvature);
        }
        if apply_norm > h_norm {
            h_norm = apply_norm;
        }
        for i in 0..=j {
            let hij: f64 = q_basis[i].iter().zip(&z).map(|(a, b)| a * b).sum();
            h_mat[i * d + j] = hij;
            h_mat[j * d + i] = hij;
        }
        reorthogonalize(&mut z, &q_basis, &[])?;
        let beta_j: f64 = z.iter().map(|v| v * v).sum::<f64>().sqrt();
        if q_basis.len() == d {
            break;
        }
        if !beta_j.is_finite() {
            return Err(SiError::NonFiniteCurvature);
        }
        let breakdown = (d as f64) * EPS * h_norm;
        if !breakdown.is_finite() {
            return Err(SiError::NonFiniteCurvature);
        }
        if beta_j > breakdown {
            for v in &mut z {
                *v /= beta_j;
            }
            w = z;
        } else if full_basis {
            match next_seed(&q_basis)? {
                Some(seed) => w = seed,
                None => break,
            }
        } else {
            break;
        }
    }

    let k = q_basis.len();
    let mut h_sub = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            h_sub[i * k + j] = 0.5 * (h_mat[i * d + j] + h_mat[j * d + i]);
        }
    }
    let (eigenvalues, rot) = linalg::eigh(&h_sub, k)?;
    let mut eigenvectors_mw = Vec::with_capacity(k);
    for mode in 0..k {
        let mut vec_mw = vec![0.0; d];
        for j in 0..k {
            let weight = rot[j * k + mode];
            for (slot, &q_val) in vec_mw.iter_mut().zip(&q_basis[j]) {
                *slot += weight * q_val;
            }
        }
        let norm: f64 = vec_mw.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            for v in &mut vec_mw {
                *v /= norm;
            }
        }
        eigenvectors_mw.push(vec_mw);
    }

    Ok(VibrationalSpectrum {
        eigenvalues,
        eigenvectors_mw,
        products,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowest_mode_finishes_the_lanczos_residual() -> Result<(), SiError> {
        let mut gate = RgpotGate::new(|_x: &[f64]| Ok((0.0, vec![0.0; 3])));
        gate.set_product(|_x, v| Ok(vec![0.5 * v[1], 0.5 * (v[0] + v[2]), 0.5 * v[1]]));
        let (_gate, _mode, curvature) = lowest_mode(gate, &[0.0, 0.0, 0.0])?;
        let expected = -(0.5f64).sqrt();
        if !curvature.is_finite() || (curvature - expected).abs() > 1e-12 {
            return Err(SiError::runtime(format!("{curvature} != {expected}")));
        }
        Ok(())
    }

    #[test]
    fn vibrational_spectrum_matches_coupled_well_saddle() -> Result<(), SiError> {
        use crate::{coupled_masses, CoupledWell};

        let mut well = CoupledWell::new(0.2);
        let x_ts = [0.0, 0.0];
        let masses = coupled_masses();
        let spec = vibrational_spectrum(&mut well, &x_ts, &masses, true)?;
        assert_eq!(spec.eigenvalues.len(), 2);
        assert_eq!(spec.products, 2);

        let mut mw_h = vec![0.0; 4];
        let mut prod0 = well
            .directional(&x_ts, &[1.0 / masses[0].sqrt(), 0.0])?
            .value;
        let mut prod1 = well
            .directional(&x_ts, &[0.0, 1.0 / masses[1].sqrt()])?
            .value;
        for a in 0..2 {
            prod0[a] /= masses[a].sqrt();
            prod1[a] /= masses[a].sqrt();
        }
        mw_h[0] = prod0[0];
        mw_h[1] = prod1[0];
        mw_h[2] = prod0[1];
        mw_h[3] = prod1[1];
        let (expected, _) = linalg::eigh(&mw_h, 2)?;
        for (got, want) in spec.eigenvalues.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-12, "{got} != {want}");
        }
        Ok(())
    }

    type Evaluate = Box<dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send>;

    /// `x . H x / 2` with the eigenvalues -3, -0.05 and the rest from 0.1 to
    /// 60 on the discrete sine vectors.
    fn soft_index_two(n: usize) -> RgpotGate<Evaluate> {
        let width = n as f64 + 1.0;
        let sine = move |i: usize, j: usize| {
            (2.0 / width).sqrt() * (std::f64::consts::PI * ((i + 1) * (j + 1)) as f64 / width).sin()
        };
        let vectors: Vec<Vec<f64>> = (0..n)
            .map(|j| (0..n).map(|i| sine(i, j)).collect())
            .collect();
        let values: Vec<f64> = (0..n)
            .map(|j| match (j * 37 + 11) % n {
                0 => -3.0,
                1 => -0.05,
                k => 0.1 * 600f64.powf((k - 2) as f64 / (n - 3) as f64),
            })
            .collect();
        let evaluate: Evaluate = Box::new(move |x: &[f64]| {
            let mut gradient = vec![0.0; n];
            for (vector, value) in vectors.iter().zip(&values) {
                let part = value * vector.iter().zip(x).map(|(v, x)| v * x).sum::<f64>();
                for (g, v) in gradient.iter_mut().zip(vector) {
                    *g += part * v;
                }
            }
            let energy = 0.5 * x.iter().zip(&gradient).map(|(x, g)| x * g).sum::<f64>();
            Ok((energy, gradient))
        });
        RgpotGate::new(evaluate)
    }

    #[test]
    fn a_soft_second_negative_mode_is_counted() -> Result<(), SiError> {
        let (_, report) = saddle_index(soft_index_two(480), &[0.0; 480])?;
        assert_eq!(report.negative, 2, "{:?}", report.values);
        assert!(!report.is_first_order());
        Ok(())
    }

    #[test]
    fn an_index_that_stays_open_is_refused() {
        let surface = GateSurface {
            gate: Mutex::new(soft_index_two(240)),
        };
        let check = IndexCheck::first_order().with_max_actions(20);
        match settled_index(&surface, ArrayView1::from(&[0.0; 240]), check) {
            Err(SiError::UnresolvedMorse {
                certified_negative,
                unresolved,
                tolerance,
                smallest_abs,
            }) => {
                assert!(certified_negative <= 2);
                assert!(unresolved > 0);
                assert!(tolerance > (smallest_abs - 1.0e-4).abs());
            }
            other => panic!("the open index gave {other:?}"),
        }
    }

    struct ScaledLeak {
        scale: f64,
        leak: f64,
    }

    impl Pes for ScaledLeak {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            let _ = xs;
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: Some(vec![0.0; n_geom * n_dof]),
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let hv = vec![
                self.scale * v[0] + self.leak * v[1],
                self.leak * v[0] + self.scale * v[1],
            ];
            Ok(crate::pes::DirectionalProduct::quadratic(
                hv,
                1,
                self.scale.abs() + self.leak.abs(),
            ))
        }
    }

    #[test]
    fn lanczos_breakdown_scales_with_hessian_norm() -> Result<(), SiError> {
        let scale = 2.0_f64.powi(20);
        let leak = 2.0_f64.powi(-40);
        let mut buried = ScaledLeak { scale, leak };
        let spec = vibrational_spectrum(&mut buried, &[0.0, 0.0], &[1.0, 1.0], false)?;
        assert_eq!(spec.eigenvalues.len(), 1);
        assert!((spec.eigenvalues[0] - scale).abs() <= 4.0 * f64::EPSILON * scale);

        let scale = 2.0_f64.powi(-10);
        let leak = 2.0_f64.powi(-56);
        let mut kept = ScaledLeak { scale, leak };
        let spec = vibrational_spectrum(&mut kept, &[0.0, 0.0], &[1.0, 1.0], false)?;
        assert_eq!(spec.eigenvalues.len(), 2);
        let trace = spec.eigenvalues[0] + spec.eigenvalues[1];
        assert!((trace - 2.0 * scale).abs() <= 16.0 * f64::EPSILON * scale);
        Ok(())
    }
}
