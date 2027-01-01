//! Rate-path fluctuation product on the cyclic block Hessian.
//!
//! No full-ring dense matrix is allocated. Exact translation null vectors are
//! removed by a bead-wise basis change. A pivot that the factorization would
//! replace by ±1 is refused: that replacement changes later Schur complements.

use ndarray::{Array2, ArrayView1, ArrayView2};
use rgmin::vecops::{dot_slice, gemm, gemv, nrm2_slice, Dot2};

use crate::logdet::{eliminate_cyclic, factor_cyclic, logdet_cyclic_strict};
use crate::relative::complement;
use crate::GenericPesError;

pub struct BlockScore {
    pub log_abs_kept: f64,
    pub n_negative_kept: usize,
    pub n_removed: usize,
    pub gap_ratio: f64,
    pub time_overlap: f64,
    pub removed_abs: Vec<f64>,
    pub time_residual: f64,
    pub eigen_error_bound: f64,
    pub shift_error_bound: f64,
    pub certified_gap: f64,
    pub tau: f64,
}

pub fn score_blocks(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    projectors: &[Vec<f64>],
    time: Option<&[f64]>,
) -> Result<BlockScore, GenericPesError> {
    let p = diag.len();
    let (blocks, n_q, n_trans, basis) = reduce_translations(diag, n, spring, projectors)?;
    let phonon = spring_ring_kept_log(spring, p) * n_trans as f64;
    let time_red = time.map(|t| reduce_time(t, n, basis.as_ref()));
    let scored = score_transverse(&blocks, n_q, spring, time_red.as_deref())?;
    Ok(BlockScore {
        log_abs_kept: scored.log_abs_kept + phonon,
        n_negative_kept: scored.n_negative_kept,
        n_removed: n_trans + scored.n_removed,
        gap_ratio: scored.gap_ratio,
        time_overlap: scored.time_overlap,
        removed_abs: scored.removed_abs,
        time_residual: scored.time_residual,
        eigen_error_bound: scored.eigen_error_bound,
        shift_error_bound: scored.shift_error_bound,
        certified_gap: scored.certified_gap,
        tau: scored.tau,
    })
}

struct Transverse {
    log_abs_kept: f64,
    n_negative_kept: usize,
    n_removed: usize,
    gap_ratio: f64,
    time_overlap: f64,
    removed_abs: Vec<f64>,
    time_residual: f64,
    eigen_error_bound: f64,
    shift_error_bound: f64,
    certified_gap: f64,
    tau: f64,
}

fn score_transverse(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    time: Option<&[f64]>,
) -> Result<Transverse, GenericPesError> {
    if n == 0 {
        return Ok(empty_transverse());
    }
    let Some(t0) = time else {
        let (log_full, n_neg) = logdet_cyclic_strict(diag, n, spring)?;
        return Ok(Transverse {
            log_abs_kept: log_full,
            n_negative_kept: n_neg,
            ..empty_transverse()
        });
    };
    let (lambda, mode, residual) = inverse_iterate(diag, n, spring, t0)?;
    let overlap = overlap(t0, &mode);
    if overlap < 0.99 {
        return Err(GenericPesError::SpectralExclusion(format!(
            "time-shift overlap {overlap} is below 0.99"
        )));
    }
    let (rho_next, residual_next) = next_mode(diag, n, spring, &mode, lambda)?;
    let radius = rho_next.abs() - residual_next;
    if !(radius > lambda.abs() + residual) {
        return Err(GenericPesError::SpectralExclusion(format!(
            "next-mode residual {residual_next} at {rho_next} does not open an exclusion window around {lambda}"
        )));
    }
    // Half the residual-backed distance. Inertia, not this Rayleigh value, is the gap.
    let sigma = 0.5 * radius;
    if lambda.abs() + residual >= sigma {
        return Err(GenericPesError::SpectralExclusion(format!(
            "time residual ball {residual} around {lambda} is not inside the exclusion window {sigma}"
        )));
    }
    let inside = eigenvalues_in_window(diag, n, spring, sigma)?;
    if inside != 1 {
        return Err(GenericPesError::SpectralExclusion(format!(
            "spectral exclusion failed: inertia count {inside} in [-{sigma}, {sigma}), expected 1 after projectors"
        )));
    }
    let gap_rest = sigma - lambda.abs();
    if !(residual < gap_rest) {
        return Err(GenericPesError::SpectralExclusion(format!(
            "time residual {residual} is not below the certified gap {gap_rest}"
        )));
    }
    // |λ−ρ| ≤ r² δ / (δ² − r²) once inertia isolates one eigenvalue and r < δ.
    let eigen_error = residual * residual * gap_rest / (gap_rest * gap_rest - residual * residual);
    let n_tot = diag.len() * n;
    let n_kept = n_tot - 1;
    let shift_budget = 5e-5;
    let tau_hi = shift_budget * sigma / (n_kept as f64 + shift_budget);
    let tau_lo = (eigen_error / 1e-4).max(0.0);
    if !(tau_lo <= tau_hi && tau_hi < sigma) {
        return Err(GenericPesError::SpectralExclusion(format!(
            "time residual {residual} eigen error {eigen_error} is not well below a shift that keeps the determinant bound under 1e-4"
        )));
    }
    let tau = tau_hi;
    let shift_sum = n_kept as f64 * tau / (sigma - tau);
    let log_den = (lambda + tau).abs() - eigen_error;
    if !(log_den > 0.0) {
        return Err(GenericPesError::SpectralExclusion(format!(
            "eigen error {eigen_error} reaches the shifted time eigenvalue {lambda} + {tau}"
        )));
    }
    let log_sub = eigen_error / log_den;
    let shift_error_bound = shift_sum + log_sub;
    if shift_error_bound > 1e-4 {
        return Err(GenericPesError::SpectralExclusion(format!(
            "shift bound {shift_error_bound} exceeds 1e-4; refusing an uncertified determinant"
        )));
    }
    let soft = lambda.abs() + eigen_error;
    let gap_ratio = if soft > 0.0 {
        sigma / soft
    } else {
        f64::INFINITY
    };
    // σ is half the residual-backed distance, so 50 here is a true separation near 100.
    if gap_ratio < 50.0 {
        return Err(GenericPesError::SpectralExclusion(format!(
            "time-shift is ambiguous: overlap {overlap}, eigenvalue {lambda}, certified gap ratio {gap_ratio}"
        )));
    }
    let mut shifted = diag.to_vec();
    for block in &mut shifted {
        for i in 0..n {
            block[i * n + i] += tau;
        }
    }
    let (log_shift, n_neg) = eliminate_cyclic(&shifted, n, spring)?;
    let mut n_kept_neg = n_neg;
    if lambda + tau < 0.0 {
        n_kept_neg = n_kept_neg.saturating_sub(1);
    }
    println!(
        "time residual {residual} eigen_error {eigen_error} shift_bound {shift_error_bound} certified_gap {sigma} tau {tau}"
    );
    Ok(Transverse {
        log_abs_kept: log_shift - rgsafemath_core::ln_certified((lambda + tau).abs()),
        n_negative_kept: n_kept_neg,
        n_removed: 1,
        gap_ratio,
        time_overlap: overlap,
        removed_abs: vec![lambda],
        time_residual: residual,
        eigen_error_bound: eigen_error,
        shift_error_bound,
        certified_gap: sigma,
        tau,
    })
}

fn empty_transverse() -> Transverse {
    Transverse {
        log_abs_kept: 0.0,
        n_negative_kept: 0,
        n_removed: 0,
        gap_ratio: f64::INFINITY,
        time_overlap: 1.0,
        removed_abs: Vec::new(),
        time_residual: 0.0,
        eigen_error_bound: 0.0,
        shift_error_bound: 0.0,
        certified_gap: f64::INFINITY,
        tau: 0.0,
    }
}

/// Number of eigenvalues in `[-sigma, sigma)`.
///
/// `n(M − σ I)` counts `λ < σ`. `n(M + σ I)` counts `λ < −σ`.
/// Their difference is the closed-open window. Projectors are already gone.
fn eigenvalues_in_window(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    sigma: f64,
) -> Result<usize, GenericPesError> {
    let below_sigma = n_negative_shifted(diag, n, spring, -sigma)?;
    let below_neg = n_negative_shifted(diag, n, spring, sigma)?;
    if below_sigma < below_neg {
        return Err(GenericPesError::SpectralExclusion(format!(
            "inertia at ±{sigma} is inconsistent: {below_sigma} below +sigma and {below_neg} below -sigma"
        )));
    }
    Ok(below_sigma - below_neg)
}

fn n_negative_shifted(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    add: f64,
) -> Result<usize, GenericPesError> {
    let mut shifted = diag.to_vec();
    for block in &mut shifted {
        for i in 0..n {
            block[i * n + i] += add;
        }
    }
    let (_log, n_neg) = eliminate_cyclic(&shifted, n, spring)?;
    Ok(n_neg)
}

fn overlap(a: &[f64], b: &[f64]) -> f64 {
    dot_slice(a, b).abs() / (nrm2_slice(a).max(1e-300) * nrm2_slice(b).max(1e-300))
}

fn inverse_iterate(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    v0: &[f64],
) -> Result<(f64, Vec<f64>, f64), GenericPesError> {
    let factor = factor_cyclic(diag, n, spring, 1e-10)?;
    let mut v = normalize(v0);
    let mut lambda = rayleigh_matvec(diag, n, spring, &v)?;
    let mut residual = residual_norm(diag, n, spring, &v, lambda)?;
    for _ in 0..30 {
        if residual < 1e-12 {
            break;
        }
        let y = factor.solve(&v)?;
        if dot_slice(&y, &y) < 1e-30 {
            break;
        }
        v = normalize(&y);
        lambda = rayleigh_matvec(diag, n, spring, &v)?;
        residual = residual_norm(diag, n, spring, &v, lambda)?;
    }
    Ok((lambda, v, residual))
}

fn next_mode(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    mode: &[f64],
    lambda_mode: f64,
) -> Result<(f64, f64), GenericPesError> {
    // Move the known eigenpair to 1. The Rayleigh below is of the unshifted matrix.
    let alpha = 1.0 - lambda_mode;
    // The shift leads away from zero, so it cannot cancel the known eigenvalue.
    let factor = factor_cyclic(diag, n, spring, 1e-6_f64.copysign(lambda_mode))?;
    let mt = factor.solve(mode)?;
    let denom = 1.0 + alpha * dot_slice(mode, &mt);
    if denom.abs() < 1e-14 {
        return Err(GenericPesError::SpectralExclusion(
            "rank-one shift for the time mode was singular".into(),
        ));
    }
    let mut v = vec![0.0; mode.len()];
    for (i, slot) in v.iter_mut().enumerate() {
        let bead = i / n;
        let ang = 2.0 * std::f64::consts::PI * bead as f64 / diag.len() as f64;
        *slot = rgsafemath_core::cos_certified(2.0 * ang)
            + 0.3 * rgsafemath_core::sin_certified(3.0 * ang)
            + 0.15 * rgsafemath_core::sin_certified(ang)
            + 0.25;
    }
    v = normalize(&project_out(&v, mode));
    let mut value = rayleigh_matvec(diag, n, spring, &v)?;
    let mut residual = residual_norm(diag, n, spring, &v, value)?;
    for _ in 0..60 {
        if residual < 1e-10 {
            break;
        }
        let z = factor.solve(&v)?;
        let scale = alpha * dot_slice(mode, &z) / denom;
        let mut y = z;
        for (yi, mti) in y.iter_mut().zip(&mt) {
            *yi -= scale * mti;
        }
        y = project_out(&y, mode);
        if dot_slice(&y, &y) < 1e-30 {
            break;
        }
        v = normalize(&y);
        value = rayleigh_matvec(diag, n, spring, &v)?;
        residual = residual_norm(diag, n, spring, &v, value)?;
    }
    // A loose Rayleigh value is not a gap. |ρ| − ‖r‖ only proposes a window;
    // the inertia count below is what excludes other eigenvalues.
    if !(residual < value.abs()) {
        return Err(GenericPesError::SpectralExclusion(format!(
            "next-mode residual {residual} at {value} leaves no positive exclusion radius"
        )));
    }
    Ok((value, residual))
}

fn residual_norm(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    v: &[f64],
    lambda: f64,
) -> Result<f64, GenericPesError> {
    let mut residual = matvec_cyclic(diag, n, spring, v)?;
    for (r, v) in residual.iter_mut().zip(v) {
        *r -= lambda * v;
    }
    Ok(nrm2_slice(&residual))
}

fn project_out(v: &[f64], q: &[f64]) -> Vec<f64> {
    let d = dot_slice(v, q) / dot_slice(q, q).max(1e-300);
    v.iter().zip(q).map(|(a, b)| a - d * b).collect()
}

fn normalize(v: &[f64]) -> Vec<f64> {
    let norm = nrm2_slice(v).max(1e-300);
    v.iter().map(|x| x / norm).collect()
}

fn rayleigh_matvec(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    v: &[f64],
) -> Result<f64, GenericPesError> {
    let mv = matvec_cyclic(diag, n, spring, v)?;
    Ok(dot_slice(&mv, v) / dot_slice(v, v).max(1e-300))
}

fn block_view(block: &[f64], n: usize) -> Result<ArrayView2<'_, f64>, GenericPesError> {
    ArrayView2::from_shape((n, n), block).map_err(|_| {
        GenericPesError::InvalidInput(format!(
            "a block of the ring has {} entries instead of {n} by {n}",
            block.len()
        ))
    })
}

fn matvec_cyclic(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    v: &[f64],
) -> Result<Vec<f64>, GenericPesError> {
    let p = diag.len();
    let bead = |b: usize| &v[(b % p) * n..(b % p + 1) * n];
    let mut y = Vec::with_capacity(p * n);
    for (b, block) in diag.iter().enumerate() {
        let own = gemv(block_view(block, n)?, ArrayView1::from(bead(b)));
        let neighbors = bead(b + p - 1).iter().zip(bead(b + 1));
        y.extend(
            own.iter()
                .zip(neighbors)
                .map(|(own, (previous, next))| own - spring * previous - spring * next),
        );
    }
    Ok(y)
}

pub fn spring_ring_kept_log(spring: f64, beads: usize) -> f64 {
    let mut log = 0.0;
    for j in 1..beads {
        let s = rgsafemath_core::sin_certified(std::f64::consts::PI * j as f64 / beads as f64);
        log += rgsafemath_core::ln_certified(4.0 * spring * s * s);
    }
    log
}

fn reduce_translations(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    projectors: &[Vec<f64>],
) -> Result<(Vec<Vec<f64>>, usize, usize, Option<Array2<f64>>), GenericPesError> {
    if projectors.is_empty() {
        return Ok((diag.to_vec(), n, 0, None));
    }
    let locals = local_basis(projectors, n)?;
    for (bead, block) in diag.iter().enumerate() {
        for u in &locals {
            let ray = local_rayleigh(block, u, spring)?;
            if ray.abs() > 1e-6 {
                return Err(GenericPesError::InvalidInput(format!(
                    "bead {bead} does not annihilate a translation, rayleigh {ray}"
                )));
            }
        }
    }
    let basis = complement(&locals, n)?;
    if basis.ncols() + locals.len() != n {
        return Err(GenericPesError::InvalidInput(
            "the translation projectors are not orthogonal to each other".into(),
        ));
    }
    let blocks = diag
        .iter()
        .map(|block| congruence(block, &basis))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((blocks, basis.ncols(), locals.len(), Some(basis)))
}

fn local_rayleigh(block: &[f64], u: &[f64], spring: f64) -> Result<f64, GenericPesError> {
    let image = gemv(block_view(block, u.len())?, ArrayView1::from(u));
    // The dynamical diagonal already contains 2 * spring from the two neighbors.
    // A pure translation has that spring contribution and nothing from V.
    Ok(image.dot2(&ArrayView1::from(u)) - 2.0 * spring)
}

fn local_basis(projectors: &[Vec<f64>], n: usize) -> Result<Vec<Vec<f64>>, GenericPesError> {
    let mut locals = Vec::new();
    for q in projectors {
        if q.len() % n != 0 {
            return Err(GenericPesError::InvalidInput(
                "projector length is not a multiple of the block size".into(),
            ));
        }
        let mut u = q[..n].to_vec();
        let norm = nrm2_slice(&u);
        if norm < 1e-14 {
            return Err(GenericPesError::InvalidInput(
                "a translation projector vanishes on the first bead".into(),
            ));
        }
        for x in &mut u {
            *x /= norm;
        }
        let p = q.len() / n;
        for bead in 1..p {
            let mut w = q[bead * n..(bead + 1) * n].to_vec();
            let wn = nrm2_slice(&w);
            for x in &mut w {
                *x /= wn.max(1e-300);
            }
            let d = u
                .iter()
                .zip(&w)
                .map(|(a, b)| a - b)
                .map(|t| t * t)
                .sum::<f64>()
                .sqrt();
            if d > 1e-6 {
                return Err(GenericPesError::InvalidInput(
                    "a projector is not the same on every bead".into(),
                ));
            }
        }
        locals.push(u);
    }
    Ok(locals)
}

/// `Bᵀ H B` for the columns of `B`, its rounding made symmetric.
fn congruence(block: &[f64], basis: &Array2<f64>) -> Result<Vec<f64>, GenericPesError> {
    let half = gemm(block_view(block, basis.nrows())?, basis.view());
    let full = gemm(basis.t(), half.view());
    let nq = basis.ncols();
    Ok((0..nq * nq)
        .map(|cell| {
            let (a, b) = (cell / nq, cell % nq);
            0.5 * (full[(a, b)] + full[(b, a)])
        })
        .collect())
}

fn reduce_time(time: &[f64], n: usize, basis: Option<&Array2<f64>>) -> Vec<f64> {
    let Some(basis) = basis else {
        return time.to_vec();
    };
    time.chunks_exact(n)
        .flat_map(|bead| gemv(basis.t(), ArrayView1::from(bead)))
        .collect()
}
