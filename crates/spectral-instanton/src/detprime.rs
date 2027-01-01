//! Primed bead determinant from Hessian-vector products.
//!
//! Lanczos builds one Krylov basis per unique bead, with a guard direction
//! for each removed mode, and does not form the dense Hessian. The lowest
//! Ritz values are cancelled at the finite shift `(2π/β)²`:
//! `log det(H+αI) − Σ log|λᵢ+α|`. α is not sent to zero.

#[cfg(test)]
use rustfft::num_complex::Complex;
#[cfg(test)]
use rustfft::FftPlanner;

use crate::error::SiError;
use crate::linalg::{self, EPS};
use crate::pes::{rows, Pes};
use crate::spectral::{cosine_path, PI};

/// Log-absolute primed determinant on the uniform grid, and the grid length.
pub fn path_primed<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    nq: usize,
    n_remove: usize,
) -> Result<f64, SiError> {
    let d = masses.len();
    if nq < 2 || d == 0 || coeff.len() != k_count * d {
        return Err(SiError::value("fluctuation grid"));
    }
    let tau: Vec<f64> = (0..nq).map(|i| i as f64 * beta / nq as f64).collect();
    let path = cosine_path(coeff, k_count, d, beta, &tau);
    let n_u = nq / 2 + 1;
    // One guard direction for each removed mode, and never a full column
    // sweep of the bead Hessian.
    let basis = n_remove.saturating_mul(2).clamp(1, d);
    let alpha = (2.0 * PI / beta).powi(2);
    let mut acc = 0.0;
    for bead in 0..n_u {
        let geometry = &path[bead * d..(bead + 1) * d];
        acc += bead_primed(geometry, masses, pes, basis, n_remove, alpha)?;
    }
    Ok(acc)
}

/// Eigenvalues of the path-averaged mass-weighted curvature.
///
/// Lanczos runs to the bead dimension, which is the whole space, so the
/// Ritz values are the spectrum. The operator is one product per bead.
pub fn mean_spectrum<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    nq: usize,
) -> Result<(Vec<f64>, u64), SiError> {
    let d = masses.len();
    if nq < 2 || d == 0 || coeff.len() != k_count * d {
        return Err(SiError::value("fluctuation grid"));
    }
    let tau: Vec<f64> = (0..nq).map(|i| i as f64 * beta / nq as f64).collect();
    let path = cosine_path(coeff, k_count, d, beta, &tau);
    // A cosine orbit obeys x(τ) = x(β − τ). Bead nq − i repeats bead i,
    // and the images at τ = 0 and at the half period are fixed points.
    let mut products = 0u64;
    let mut apply = |vector: &[f64]| -> Result<Vec<f64>, SiError> {
        let mut acc = vec![0.0; d];
        let mut beads = 0u64;
        for bead in 0..=nq / 2 {
            let geometry = &path[bead * d..(bead + 1) * d];
            let image = bead_apply(geometry, vector, masses, pes)?;
            beads += 1;
            let pair = if bead == 0 { 0 } else { nq - bead };
            let weight = if pair == bead { 1.0 } else { 2.0 };
            for a in 0..d {
                acc[a] += weight * image[a];
            }
        }
        products += beads;
        let scale = nq as f64;
        for value in &mut acc {
            *value /= scale;
        }
        Ok(acc)
    };
    let mut start = vec![0.0; d];
    let mut norm = 0.0;
    for i in 0..d {
        start[i] = rgsafemath_core::sin_certified((i + 1) as f64);
        norm += start[i] * start[i];
    }
    let norm = norm.sqrt();
    for value in &mut start {
        *value /= norm;
    }
    let spectrum = lanczos_from(&mut apply, &start, d)?;
    Ok((spectrum, products))
}

/// Free-ring normalization of a constant curvature.
///
/// The free ring is the mass-weighted kinetic operator on a circle of
/// length `beta`. Its eigenvalues are `ν_k² = (2π k / beta)²` for every
/// integer `k ≠ 0`; the constant mode is omitted. Both signs of `k` give
/// `∏_{k≠0} |ν_k² + ω²| / ν_k² = (sinh a / a)²`, or `(sin a / a)²` when
/// the curvature is negative, with `a = beta √|ω²| / 2`.
///
/// A kept curvature still has its own `k = 0` eigenvalue `ω²`. The free
/// ring has none, and that omission is one factor of `beta` after the
/// square root of the determinant. Removing `n_remove` instanton zeros
/// drops the same number of free zeros, so the factor is counted once
/// per kept curvature and not for a removed one:
/// `−½ ln|ω²| − ln(sinh a / a) − ln beta = −ln(2 sinh a)`.
/// The negative curvature gives `−ln|2 sin a|`. That is the N → ∞ limit
/// of the bead-ring product. The saddle factor on the same mode is
/// `ln(2 sinh a)`, and the two are a ratio of one quantity.
///
/// The second return is `Σ |∂raw/∂ω²|`, so a curvature error `τ` moves
/// the raw value by at most that sum times `τ`.
pub fn matsubara_raw(
    eigenvalues: &[f64],
    beta: f64,
    n_remove: usize,
) -> Result<(f64, f64), SiError> {
    if !(beta.is_finite() && beta > 0.0) {
        return Err(SiError::value("the Matsubara period is not positive"));
    }
    let mut order: Vec<usize> = (0..eigenvalues.len()).collect();
    order.sort_by(|&i, &j| eigenvalues[i].abs().total_cmp(&eigenvalues[j].abs()));
    if n_remove > order.len() {
        return Err(SiError::value(
            "removing more fluctuation modes than the spectrum holds",
        ));
    }
    let drop = n_remove;
    let mut log_ratio = 0.0;
    let mut slope = 0.0;
    let mut kept = 0.0;
    for &index in order.iter().skip(drop) {
        let omega2 = eigenvalues[index];
        let (phi, dphi) = oscillator_ratio(omega2, beta)?;
        // k ≠ 0, both signs, plus the kept k = 0 eigenvalue.
        log_ratio += phi + phi + rgsafemath_core::ln_certified(omega2.abs());
        let deriv = -dphi - 0.5 / omega2;
        slope += deriv.abs();
        kept += 1.0;
    }
    let raw = -0.5 * log_ratio - kept * rgsafemath_core::ln_certified(beta);
    finite_pair(raw, slope)
}

fn oscillator_ratio(omega2: f64, beta: f64) -> Result<(f64, f64), SiError> {
    if omega2 == 0.0 {
        return Err(SiError::value(
            "a zero curvature mode was not removed before the Matsubara product",
        ));
    }
    let positive = omega2 > 0.0;
    let width = omega2.abs().sqrt();
    let a = 0.5 * beta * width;
    let (phi, dphi_da) = if positive {
        ln_sinh_over(a)?
    } else {
        ln_sin_over(a)?
    };
    let da_domega2 = beta / (4.0 * width);
    Ok((phi, dphi_da * da_domega2))
}

/// `ln(sinh(a)/a)` and its derivative.
///
/// The power series of `sinh(a)/a - 1` is summed while its terms contract
/// and sit above the roundoff of the partial sum. Once a term stops
/// contracting, the equivalent form
/// `a - ln(2a) + ln(1 - exp(-2a))` is the evaluation whose remainder is the
/// kept `exp(-2a)` piece.
fn ln_sinh_over(a: f64) -> Result<(f64, f64), SiError> {
    if !(a > 0.0) {
        return Err(SiError::value("the Matsubara argument is not positive"));
    }
    let mut u: f64 = 0.0;
    let mut du: f64 = 0.0;
    let mut term: f64 = a * a / 6.0;
    let mut dterm: f64 = a / 3.0;
    let mut m: f64 = 1.0;
    loop {
        let u_bar = f64::EPSILON * (1.0 + u.abs());
        let du_bar = f64::EPSILON * (1.0 + du.abs());
        if term.abs() <= u_bar && dterm.abs() <= du_bar {
            return finite_pair(rgsafemath_core::ln1p_certified(u), du / (1.0 + u));
        }
        let next = term * (a * a) / ((2.0 * m + 2.0) * (2.0 * m + 3.0));
        if next.abs() >= term.abs() {
            break;
        }
        u += term;
        du += dterm;
        term = next;
        dterm = term * (2.0 * (m + 1.0)) / a;
        m += 1.0;
    }
    let hidden = rgsafemath_core::exp_certified(-2.0 * a);
    let phi = a - rgsafemath_core::ln_certified(2.0f64) - rgsafemath_core::ln_certified(a)
        + rgsafemath_core::ln1p_certified(-hidden);
    // `cosh/sinh` is the derivative while both are finite. Past the overflow
    // they are `coth(a) = (1 + e^{-2a}) / (1 - e^{-2a})`, the derivative of
    // the closed form above.
    let sinh = rgsafemath_core::sinh_certified(a);
    let cosh = rgsafemath_core::cosh_certified(a);
    let dphi = if sinh.is_finite() && cosh.is_finite() {
        cosh / sinh - 1.0 / a
    } else {
        (1.0 + hidden) / (1.0 - hidden) - 1.0 / a
    };
    finite_pair(phi, dphi)
}

fn finite_pair(phi: f64, dphi: f64) -> Result<(f64, f64), SiError> {
    if phi.is_finite() && dphi.is_finite() {
        Ok((phi, dphi))
    } else {
        Err(SiError::runtime("the Matsubara ratio was not finite"))
    }
}

/// `ln|sin(a)/a|` and its derivative. A root of `sin` is a Matsubara node.
fn ln_sin_over(a: f64) -> Result<(f64, f64), SiError> {
    if !(a > 0.0) {
        return Err(SiError::value("the Matsubara argument is not positive"));
    }
    let mut u: f64 = 0.0;
    let mut du: f64 = 0.0;
    let mut term: f64 = -(a * a) / 6.0;
    let mut dterm: f64 = -a / 3.0;
    let mut m: f64 = 1.0;
    loop {
        let u_bar = f64::EPSILON * (1.0 + u.abs());
        let du_bar = f64::EPSILON * (1.0 + du.abs());
        if term.abs() <= u_bar && dterm.abs() <= du_bar {
            let base = 1.0 + u;
            if !(base > 0.0) {
                return Err(SiError::value(
                    "a negative curvature sat on a Matsubara node",
                ));
            }
            return finite_pair(rgsafemath_core::ln_certified(base), du / base);
        }
        let next = -term * (a * a) / ((2.0 * m + 2.0) * (2.0 * m + 3.0));
        if next.abs() >= term.abs() {
            break;
        }
        u += term;
        du += dterm;
        term = next;
        dterm = term * (2.0 * (m + 1.0)) / a;
        m += 1.0;
    }
    let sine = rgsafemath_core::sin_certified(a);
    if sine == 0.0 {
        return Err(SiError::value(
            "a negative curvature sat on a Matsubara node",
        ));
    }
    let ratio = sine / a;
    if !(ratio > 0.0) && !(ratio < 0.0) {
        return Err(SiError::value(
            "a negative curvature sat on a Matsubara node",
        ));
    }
    finite_pair(
        rgsafemath_core::ln_certified(ratio.abs()),
        rgsafemath_core::cos_certified(a) / sine - 1.0 / a,
    )
}

fn bead_primed<P: Pes>(
    geometry: &[f64],
    masses: &[f64],
    pes: &mut P,
    basis: usize,
    n_remove: usize,
    alpha: f64,
) -> Result<f64, SiError> {
    let d = geometry.len();
    let mut apply =
        |vector: &[f64]| -> Result<Vec<f64>, SiError> { bead_apply(geometry, vector, masses, pes) };
    let ritz = lanczos_ritz(&mut apply, d, basis)?;
    let mut order: Vec<usize> = (0..ritz.len()).collect();
    order.sort_by(|&i, &j| ritz[i].abs().total_cmp(&ritz[j].abs()));
    if n_remove > order.len() {
        return Err(SiError::value(
            "removing more fluctuation modes than the spectrum holds",
        ));
    }
    let drop = n_remove;
    let mut removed = Vec::with_capacity(drop);
    for &index in order.iter().take(drop) {
        removed.push(ritz[index]);
    }
    cancelled_kept(&ritz, &removed, alpha)
}

fn cancelled_kept(eigenvalues: &[f64], removed: &[f64], alpha: f64) -> Result<f64, SiError> {
    let shifted = linalg::cancelled_shift_logdet(eigenvalues, removed, alpha)?;
    // `(λ+α)` on a kept mode, divided by `(λ+α)/λ`, is `λ`. The division
    // is the finite shift written out; α is not taken to zero.
    let mut back = 0.0;
    for lambda in eigenvalues {
        if removed
            .iter()
            .any(|drop| drop.to_bits() == lambda.to_bits())
        {
            continue;
        }
        if *lambda == 0.0 {
            continue;
        }
        let ratio = (lambda + alpha) / lambda;
        if ratio == 0.0 || !ratio.is_finite() {
            return Err(SiError::value("kept mode cancelled the shift"));
        }
        back += rgsafemath_core::ln_certified(ratio.abs());
    }
    Ok(shifted - back)
}

fn bead_apply<P: Pes>(
    geometry: &[f64],
    y: &[f64],
    masses: &[f64],
    pes: &mut P,
) -> Result<Vec<f64>, SiError> {
    let d = geometry.len();
    let mut cart = vec![0.0; d];
    for a in 0..d {
        cart[a] = y[a] / masses[a].sqrt();
    }
    let potential = potential_product(geometry, &cart, 1, d, pes)?;
    let mut out = vec![0.0; d];
    for a in 0..d {
        out[a] = potential[a] / masses[a].sqrt();
    }
    Ok(out)
}

fn potential_product<P: Pes>(
    path: &[f64],
    direction: &[f64],
    nq: usize,
    d: usize,
    pes: &mut P,
) -> Result<Vec<f64>, SiError> {
    let mut out = vec![0.0; nq * d];
    pes.expect_products(&mut rows(path, direction, d));
    for bead in 0..nq {
        let geometry = &path[bead * d..(bead + 1) * d];
        let step = &direction[bead * d..(bead + 1) * d];
        let image = pes.product(geometry, step)?;
        out[bead * d..(bead + 1) * d].copy_from_slice(&image);
    }
    Ok(out)
}

#[cfg(test)]
fn kinetic_apply(y: &[f64], nq: usize, d: usize, beta: f64) -> Vec<f64> {
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(nq);
    let ifft = planner.plan_fft_inverse(nq);
    let mut out = vec![0.0; nq * d];
    let mut buf = vec![Complex::new(0.0, 0.0); nq];
    let scale = nq as f64;
    for a in 0..d {
        for t in 0..nq {
            buf[t] = Complex::new(y[t * d + a], 0.0);
        }
        fft.process(&mut buf);
        for k in 0..nq {
            let folded = if k <= nq / 2 {
                k as f64
            } else {
                k as f64 - nq as f64
            };
            buf[k] *= (2.0 * PI * folded / beta).powi(2);
        }
        ifft.process(&mut buf);
        for t in 0..nq {
            out[t * d + a] = buf[t].re / scale;
        }
    }
    out
}

fn lanczos_ritz(
    apply: &mut impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
    n: usize,
    m: usize,
) -> Result<Vec<f64>, SiError> {
    let mut first = vec![0.0; n];
    if n > 0 {
        first[0] = 1.0;
    }
    lanczos_from(apply, &first, m)
}

fn lanczos_from(
    apply: &mut impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
    start: &[f64],
    m: usize,
) -> Result<Vec<f64>, SiError> {
    let n = start.len();
    let m = m.min(n).max(1);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    basis.push(start.to_vec());
    let mut alpha = vec![0.0; m];
    let mut beta = vec![0.0; m.saturating_sub(1)];
    let mut built = 0usize;
    for j in 0..m {
        let w_raw = apply(&basis[j])?;
        if w_raw.len() != n {
            return Err(SiError::value("fluctuation product length"));
        }
        let mut w = w_raw;
        alpha[j] = dot(&basis[j], &w);
        saxpy(&mut w, -alpha[j], &basis[j]);
        if j > 0 {
            saxpy(&mut w, -beta[j - 1], &basis[j - 1]);
        }
        for _ in 0..2 {
            for q in &basis[..=j] {
                let coeff = dot(q, &w);
                saxpy(&mut w, -coeff, q);
            }
        }
        built = j + 1;
        if j + 1 == m {
            break;
        }
        let norm = dot(&w, &w).sqrt();
        let floor = EPS.sqrt() * (1.0 + alpha[j].abs());
        if !(norm > floor) {
            break;
        }
        beta[j] = norm;
        for value in &mut w {
            *value /= norm;
        }
        basis.push(w);
    }
    let mut tri = vec![0.0; built * built];
    for j in 0..built {
        tri[j * built + j] = alpha[j];
        if j + 1 < built {
            tri[j * built + j + 1] = beta[j];
            tri[(j + 1) * built + j] = beta[j];
        }
    }
    linalg::eigvalsh(&tri, built)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn saxpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (slot, value) in y.iter_mut().zip(x) {
        *slot += a * value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinetic_sine_has_the_first_matsubara_curvature() {
        let nq = 16usize;
        let beta = 2.0;
        let mut y = vec![0.0; nq];
        for t in 0..nq {
            y[t] = (2.0 * PI * t as f64 / nq as f64).sin();
        }
        let hy = kinetic_apply(&y, nq, 1, beta);
        let expect = (2.0 * PI / beta).powi(2);
        let mut worst = 0.0_f64;
        for (got, value) in hy.iter().zip(&y) {
            worst = worst.max((got - expect * value).abs());
        }
        let bound = EPS.sqrt() * expect * y.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(worst <= bound, "{worst} bound {bound}");
    }

    #[test]
    fn a_zero_curvature_mode_is_refused() {
        assert!(oscillator_ratio(0.0, 2.0).is_err());
    }

    #[test]
    fn removing_more_modes_than_the_spectrum_is_refused() {
        assert!(matsubara_raw(&[1.0, -2.0], 2.0, 3).is_err());
    }

    #[test]
    fn a_cosine_average_uses_each_reflected_bead_once() {
        use crate::pes::{DirectionalProduct, Pes, PesDeriv};
        struct AlongPosition;
        impl Pes for AlongPosition {
            fn evaluate(&mut self, _xs: &[f64], n_geom: usize, n_dof: usize, _: u8) -> PesDeriv {
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: Some(vec![0.0; n_geom * n_dof]),
                    hessian: None,
                }
            }
            fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
                let value: Vec<f64> = x.iter().zip(v).map(|(left, right)| left * right).collect();
                let scale = x.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
                let mut cubic = Vec::with_capacity(x.len());
                for slope in v {
                    cubic.push(slope * slope);
                }
                Ok(DirectionalProduct {
                    value,
                    cubic,
                    quartic: vec![0.0; x.len()],
                    ops: x.len() as u64,
                    scale,
                })
            }
        }
        let beta = 2.0;
        let d = 2usize;
        let k = 3usize;
        let mut coeff = vec![0.0; k * d];
        coeff[0] = 0.4;
        coeff[1] = -0.25;
        coeff[d] = 0.15;
        coeff[d + 1] = -0.1;
        let nq = 8usize;
        let masses = [1.0, 1.0];
        let mut pes = AlongPosition;
        let (got, _) = mean_spectrum(&coeff, k, beta, &masses, &mut pes, nq).expect("spectrum");
        let tau: Vec<f64> = (0..nq).map(|i| i as f64 * beta / nq as f64).collect();
        let path = cosine_path(&coeff, k, d, beta, &tau);
        let mut average = vec![0.0; d];
        for bead in 0..nq {
            for atom in 0..d {
                average[atom] += path[bead * d + atom];
            }
        }
        for value in &mut average {
            *value /= nq as f64;
        }
        let mut oracle = average;
        oracle.sort_by(|left, right| left.total_cmp(right));
        let mut found = got;
        found.sort_by(|left, right| left.total_cmp(right));
        assert_eq!(found.len(), oracle.len(), "{found:?} {oracle:?}");
        let scale = oracle
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let ops = (nq * d + d * d) as f64;
        let bar = ops * f64::EPSILON * scale;
        for (left, right) in found.iter().zip(&oracle) {
            assert!((left - right).abs() <= bar, "{found:?} {oracle:?} {bar}");
        }
        let mut full = vec![0.0; d];
        let mut folded = vec![0.0; d];
        for bead in 0..nq {
            for atom in 0..d {
                let x = path[bead * d + atom];
                full[atom] += x * x;
            }
        }
        for bead in 0..=nq / 2 {
            let pair = if bead == 0 { 0 } else { nq - bead };
            let weight = if pair == bead { 1.0 } else { 2.0 };
            for atom in 0..d {
                let x = path[bead * d + atom];
                folded[atom] += weight * x * x;
            }
        }
        let scale_x = path.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let reflect = (nq as f64) * f64::EPSILON * scale_x * scale_x;
        for (left, right) in full.iter().zip(&folded) {
            assert!(
                (left - right).abs() <= reflect,
                "fold {folded:?} full {full:?} bar {reflect}"
            );
        }
    }

    #[test]
    fn the_matsubara_series_matches_sinh_within_its_truncation() {
        let a = 1.0;
        let (phi, _) = ln_sinh_over(a).expect("positive curvature");
        let reference = (a.sinh() / a).ln();
        let mut term = a * a / 6.0;
        let mut m = 1.0;
        let mut ops = 1.0;
        while term.abs() > f64::EPSILON * (1.0 + reference.abs()) {
            term *= (a * a) / ((2.0 * m + 2.0) * (2.0 * m + 3.0));
            m += 1.0;
            ops += 1.0;
        }
        let bound = ops * f64::EPSILON * (1.0 + reference.abs());
        assert!(
            (phi - reference).abs() <= bound,
            "{phi} {reference} {bound}"
        );
    }

    /// The bead ring of a constant curvature, and the parabolic barrier.
    ///
    /// One degree of freedom, mass already inside ω². The N-bead eigenvalues
    /// are `ω² + (2N/β)² sin²(π j / N)`. With `cosh θ = 1 + β²ω²/(2N²)` the
    /// product of those eigenvalues is exactly `[2 (N/β)^N sinh(Nθ/2)]²`, so
    /// the bead raw `−N ln(β/N) − ½ Σ ln λ_j` is `−ln(2 sinh(Nθ/2))`.
    /// Nθ/2 → βω/2, and that limit is `matsubara_raw`: the free ring
    /// `ν_k = 2πk/β` for `k ≠ 0`, the kept `k = 0` eigenvalue, and one
    /// `ln β` per kept mode. A degenerate stable curvature is counted twice,
    /// and it cancels `ln(2 sinh)` of the same multiplicity.
    #[test]
    fn the_bead_ring_limits_to_the_free_ring_ratio() {
        let beta = 4.0;
        let omega = 0.5;
        let omega2 = omega * omega;
        let limit = -crate::spectral::log_two_sinh(0.5 * beta * omega).expect("sinh");
        let (raw, _) = matsubara_raw(&[omega2], beta, 0).expect("harmonic");
        let scale = limit.abs().max(raw.abs());
        let bar = 16.0 * f64::EPSILON * scale;
        assert!(
            (raw - limit).abs() <= bar,
            "harmonic raw {raw} limit {limit} bar {bar}"
        );
        let mut previous = f64::INFINITY;
        for n in [8usize, 16, 32] {
            let mut log_prod = 0.0;
            for j in 0..n {
                let sine = (PI * j as f64 / n as f64).sin();
                let lambda = omega2 + (2.0 * n as f64 / beta).powi(2) * sine * sine;
                log_prod += lambda.ln();
            }
            let bead = -(n as f64) * (beta / n as f64).ln() - 0.5 * log_prod;
            let alpha = beta * beta * omega2 / (2.0 * (n as f64) * (n as f64));
            let theta = (1.0 + alpha + (2.0 * alpha + alpha * alpha).sqrt()).ln();
            let closed = -(2.0 * (0.5 * n as f64 * theta).sinh()).ln();
            let product_bar = (8.0 * n as f64) * f64::EPSILON * closed.abs().max(bead.abs());
            assert!(
                (bead - closed).abs() <= product_bar,
                "N={n} bead {bead} closed {closed} bar {product_bar}"
            );
            let gap = (bead - limit).abs();
            assert!(
                gap < previous,
                "N={n} gap {gap} did not approach the free-ring limit"
            );
            previous = gap;
        }
        let barrier = -omega2;
        let a = 0.5 * beta * omega;
        let sine = -(2.0 * a.sin()).abs().ln();
        let (barrier_raw, _) = matsubara_raw(&[barrier], beta, 0).expect("barrier");
        let barrier_bar = 16.0 * f64::EPSILON * sine.abs();
        assert!(
            (barrier_raw - sine).abs() <= barrier_bar,
            "barrier raw {barrier_raw} sin {sine} bar {barrier_bar}"
        );
        let (pair_raw, _) = matsubara_raw(&[barrier, omega2, omega2], beta, 1).expect("pair");
        let saddle = 2.0 * crate::spectral::log_two_sinh(0.5 * beta * omega).expect("pair sinh");
        let pair = pair_raw + saddle;
        let pair_bar = 16.0 * f64::EPSILON * (pair_raw.abs() + saddle.abs());
        assert!(
            pair.abs() <= pair_bar,
            "degenerate pair {pair} raw {pair_raw} saddle {saddle} bar {pair_bar}"
        );
    }
}
