//! Rate-path fluctuation product on the cyclic block Hessian.
//!
//! No full-ring dense matrix is allocated. Exact translation null vectors are
//! removed by a bead-wise basis change. A pivot that the factorization would
//! replace by ±1 is refused: that replacement changes later Schur complements.

use crate::logdet::{factor_cyclic, logdet_cyclic_strict, note_multiply_adds};
use crate::GenericPesError;
use rgsafemath_core::{cospi_certified, ln_certified, sinpi_certified};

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
    let time_red = time.map(|t| reduce_time(t, n, &basis));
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
    let (log_shift, n_neg) = logdet_cyclic_strict(&shifted, n, spring)?;
    let mut n_kept_neg = n_neg;
    if lambda + tau < 0.0 {
        n_kept_neg = n_kept_neg.saturating_sub(1);
    }
    println!(
        "time residual {residual} eigen_error {eigen_error} shift_bound {shift_error_bound} certified_gap {sigma} tau {tau}"
    );
    Ok(Transverse {
        log_abs_kept: log_shift - ln_certified((lambda + tau).abs()),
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
    let (_log, n_neg) = logdet_cyclic_strict(&shifted, n, spring)?;
    Ok(n_neg)
}

fn overlap(a: &[f64], b: &[f64]) -> f64 {
    let na = a.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    let nb = b.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>().abs() / (na * nb)
}

fn inverse_iterate(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    v0: &[f64],
) -> Result<(f64, Vec<f64>, f64), GenericPesError> {
    let factor = factor_cyclic(diag, n, spring, 1e-10)?;
    let mut v = normalize(v0);
    let mut lambda = rayleigh_matvec(diag, n, spring, &v);
    let mut residual = residual_norm(diag, n, spring, &v, lambda);
    for _ in 0..30 {
        if residual < 1e-12 {
            break;
        }
        let y = factor.solve(&v)?;
        if y.iter().map(|t| t * t).sum::<f64>() < 1e-30 {
            break;
        }
        v = normalize(&y);
        lambda = rayleigh_matvec(diag, n, spring, &v);
        residual = residual_norm(diag, n, spring, &v, lambda);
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
    let factor = factor_cyclic(diag, n, spring, 1e-6)?;
    let mt = factor.solve(mode)?;
    let denom = 1.0 + alpha * dot(mode, &mt);
    if denom.abs() < 1e-14 {
        return Err(GenericPesError::SpectralExclusion(
            "rank-one shift for the time mode was singular".into(),
        ));
    }
    let mut v = vec![0.0; mode.len()];
    for (i, slot) in v.iter_mut().enumerate() {
        let bead = i / n;
        // Half-turns from the first bead to this one.
        let turn = 2.0 * bead as f64 / diag.len() as f64;
        *slot = cospi_certified(2.0 * turn)
            + 0.3 * sinpi_certified(3.0 * turn)
            + 0.15 * sinpi_certified(turn)
            + 0.25;
    }
    v = normalize(&project_out(&v, mode));
    let mut value = rayleigh_matvec(diag, n, spring, &v);
    let mut residual = residual_norm(diag, n, spring, &v, value);
    for _ in 0..60 {
        if residual < 1e-10 {
            break;
        }
        let z = factor.solve(&v)?;
        let scale = alpha * dot(mode, &z) / denom;
        let mut y = z;
        for (yi, mti) in y.iter_mut().zip(&mt) {
            *yi -= scale * mti;
        }
        y = project_out(&y, mode);
        if y.iter().map(|t| t * t).sum::<f64>() < 1e-30 {
            break;
        }
        v = normalize(&y);
        value = rayleigh_matvec(diag, n, spring, &v);
        residual = residual_norm(diag, n, spring, &v, value);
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

fn residual_norm(diag: &[Vec<f64>], n: usize, spring: f64, v: &[f64], lambda: f64) -> f64 {
    let mv = matvec_cyclic(diag, n, spring, v);
    let mut resid = 0.0;
    for i in 0..v.len() {
        let d = mv[i] - lambda * v[i];
        resid += d * d;
    }
    resid.sqrt()
}

fn project_out(v: &[f64], q: &[f64]) -> Vec<f64> {
    let d = dot(v, q) / dot(q, q).max(1e-300);
    v.iter().zip(q).map(|(a, b)| a - d * b).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn normalize(v: &[f64]) -> Vec<f64> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    v.iter().map(|x| x / norm).collect()
}

fn rayleigh_matvec(diag: &[Vec<f64>], n: usize, spring: f64, v: &[f64]) -> f64 {
    let mv = matvec_cyclic(diag, n, spring, v);
    dot(&mv, v) / dot(v, v).max(1e-300)
}

fn matvec_cyclic(diag: &[Vec<f64>], n: usize, spring: f64, v: &[f64]) -> Vec<f64> {
    let p = diag.len();
    note_multiply_adds(p * n * n);
    let mut y = vec![0.0; p * n];
    for bead in 0..p {
        let prv = (bead + p - 1) % p;
        let nxt = (bead + 1) % p;
        for a in 0..n {
            let mut s = 0.0;
            for b in 0..n {
                s += diag[bead][a * n + b] * v[bead * n + b];
            }
            s -= spring * v[prv * n + a];
            s -= spring * v[nxt * n + a];
            y[bead * n + a] = s;
        }
    }
    y
}

/// `Σ ln λ_j` over the non-zero eigenvalues `λ_j = 4 k sin²(π j / N)` of a ring
/// of `N` beads on springs `k`. As `Π_(j=1)^(N-1) 2 sin(π j / N) = N`, the sum
/// is `(N - 1) ln k + 2 ln N`.
pub fn spring_ring_kept_log(spring: f64, beads: usize) -> f64 {
    if beads < 2 {
        return 0.0;
    }
    (beads - 1) as f64 * ln_certified(spring) + 2.0 * ln_certified(beads as f64)
}

fn reduce_translations(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    projectors: &[Vec<f64>],
) -> Result<(Vec<Vec<f64>>, usize, usize, Vec<Vec<f64>>), GenericPesError> {
    if projectors.is_empty() {
        return Ok((diag.to_vec(), n, 0, Vec::new()));
    }
    let locals = local_basis(projectors, n)?;
    for (bead, block) in diag.iter().enumerate() {
        for u in &locals {
            let ray = local_rayleigh(block, u, spring);
            if ray.abs() > 1e-6 {
                return Err(GenericPesError::InvalidInput(format!(
                    "bead {bead} does not annihilate a translation, rayleigh {ray}"
                )));
            }
        }
    }
    let basis = transverse_basis(n, &locals);
    let n_q = basis.len();
    let mut blocks = Vec::with_capacity(diag.len());
    for block in diag {
        blocks.push(congruence(block, &basis));
    }
    Ok((blocks, n_q, locals.len(), basis))
}

fn local_rayleigh(block: &[f64], u: &[f64], spring: f64) -> f64 {
    let n = u.len();
    note_multiply_adds(n * n);
    let mut mu = vec![0.0; n];
    for a in 0..n {
        let mut s = 0.0;
        for b in 0..n {
            s += block[a * n + b] * u[b];
        }
        mu[a] = s;
    }
    // The dynamical diagonal already contains 2 * spring from the two neighbors.
    // A pure translation has that spring contribution and nothing from V.
    let quad = mu.iter().zip(u).map(|(a, b)| a * b).sum::<f64>();
    quad - 2.0 * spring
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
        let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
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
            let wn = w.iter().map(|x| x * x).sum::<f64>().sqrt();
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

fn transverse_basis(n: usize, locals: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut cols = Vec::new();
    for i in 0..n {
        note_multiply_adds(2 * n * (locals.len() + cols.len()));
        let mut v = vec![0.0; n];
        v[i] = 1.0;
        for q in locals.iter().chain(cols.iter()) {
            let d = v.iter().zip(q).map(|(a, b)| a * b).sum::<f64>();
            for (a, b) in v.iter_mut().zip(q) {
                *a -= d * b;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            for x in &mut v {
                *x /= norm;
            }
            cols.push(v);
        }
    }
    cols
}

fn congruence(block: &[f64], cols: &[Vec<f64>]) -> Vec<f64> {
    let n = if cols.is_empty() { 0 } else { cols[0].len() };
    let nq = cols.len();
    note_multiply_adds(nq * n * (n + nq));
    let mut dc = vec![vec![0.0; n]; nq];
    for (j, col) in cols.iter().enumerate() {
        for a in 0..n {
            let mut s = 0.0;
            for b in 0..n {
                s += block[a * n + b] * col[b];
            }
            dc[j][a] = s;
        }
    }
    let mut out = vec![0.0; nq * nq];
    for a in 0..nq {
        for b in 0..nq {
            out[a * nq + b] = cols[a].iter().zip(&dc[b]).map(|(x, y)| x * y).sum();
        }
    }
    out
}

fn reduce_time(time: &[f64], n: usize, basis: &[Vec<f64>]) -> Vec<f64> {
    if basis.is_empty() {
        return time.to_vec();
    }
    let p = time.len() / n;
    let nq = basis.len();
    note_multiply_adds(p * nq * n);
    let mut out = vec![0.0; p * nq];
    for bead in 0..p {
        for (a, col) in basis.iter().enumerate() {
            let mut s = 0.0;
            for b in 0..n {
                s += col[b] * time[bead * n + b];
            }
            out[bead * nq + a] = s;
        }
    }
    out
}
