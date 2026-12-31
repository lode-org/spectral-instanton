//! Rate-path fluctuation product on the cyclic block Hessian.
//!
//! No full-ring dense matrix is allocated. Exact translation null vectors are
//! removed by a bead-wise basis change. A pivot that the factorization would
//! replace by ±1 is refused: that replacement changes later Schur complements.

use ndarray::{Array2, ArrayView1, ArrayView2};
use rgmin::vecops::{dot_slice, gemm, gemv, nrm2_slice, Dot2};
use rgsaddle::block_cyclic::CyclicFactor;

use crate::logdet::{eigenvalues, factor_cyclic, logdet_cyclic_strict};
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
    pub log_det_error_bound: f64,
    pub certified_gap: f64,
    /// Upper bound of `Σ 1/|λ|` over the kept eigenvalues.
    pub response: f64,
    /// `−M⁻¹ force` without the time mode, in the coordinates of the call.
    pub offset: Vec<f64>,
}

pub fn score_blocks(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    projectors: &[Vec<f64>],
    time: Option<&[f64]>,
    force: Option<&[f64]>,
) -> Result<BlockScore, GenericPesError> {
    let p = diag.len();
    let (blocks, n_q, n_trans, basis) = reduce_translations(diag, n, spring, projectors)?;
    let phonon = spring_ring_kept_log(spring, p) * n_trans as f64;
    let time_red = time.map(|t| reduce_vector(t, n, basis.as_ref()));
    let force_red = force.map(|f| reduce_vector(f, n, basis.as_ref()));
    let scored = score_transverse(
        &blocks,
        n_q,
        spring,
        time_red.as_deref(),
        force_red.as_deref(),
    )?;
    let offset = match &basis {
        None => scored.offset,
        Some(basis) => scored
            .offset
            .chunks_exact(n_q.max(1))
            .flat_map(|bead| gemv(basis.view(), ArrayView1::from(bead)))
            .collect(),
    };
    Ok(BlockScore {
        log_abs_kept: scored.log_abs_kept + phonon,
        n_negative_kept: scored.n_negative_kept,
        n_removed: n_trans + scored.n_removed,
        gap_ratio: scored.gap_ratio,
        time_overlap: scored.time_overlap,
        removed_abs: scored.removed_abs,
        time_residual: scored.time_residual,
        eigen_error_bound: scored.eigen_error_bound,
        log_det_error_bound: scored.log_det_error_bound,
        certified_gap: scored.certified_gap,
        response: scored.response,
        offset,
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
    log_det_error_bound: f64,
    certified_gap: f64,
    response: f64,
    offset: Vec<f64>,
}

fn score_transverse(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    time: Option<&[f64]>,
    force: Option<&[f64]>,
) -> Result<Transverse, GenericPesError> {
    if n == 0 {
        return Ok(empty_transverse());
    }
    let Some(t0) = time else {
        let (log_full, n_neg) = logdet_cyclic_strict(diag, n, spring)?;
        let rounding = Rounding::new(diag, n, spring)?;
        let response = rounding.response(None);
        return Ok(Transverse {
            log_abs_kept: log_full,
            n_negative_kept: n_neg,
            log_det_error_bound: rounding.of_matrix * response,
            response,
            ..empty_transverse()
        });
    };
    let pinned = Pinned::new(diag, n, spring, t0)?;
    let (lambda, mode, residual) = pinned.softest_mode(diag, n, spring, t0)?;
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
    let rounding = Rounding::new(diag, n, spring)?;
    let tilt = (residual + rounding.of_matrix) / gap_rest;
    let (log_kept, n_kept_neg, mode_error) = pinned.log_det_without(&mode, n, spring, tilt)?;
    let response = rounding.response(Some(sigma));
    let log_det_error_bound =
        rounding.of_matrix * (response + pinned.extra_response(&mode)?) + mode_error;
    if log_det_error_bound > 1e-4 {
        return Err(GenericPesError::SpectralExclusion(format!(
            "error bound {log_det_error_bound} of the determinant exceeds 1e-4"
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
    Ok(Transverse {
        log_abs_kept: log_kept,
        n_negative_kept: n_kept_neg,
        n_removed: 1,
        gap_ratio,
        time_overlap: overlap,
        removed_abs: vec![lambda],
        time_residual: residual,
        eigen_error_bound: eigen_error,
        log_det_error_bound,
        certified_gap: sigma,
        response,
        offset: match force {
            Some(force) => pinned.offset(force, &mode)?,
            None => Vec::new(),
        },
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
        log_det_error_bound: 0.0,
        certified_gap: f64::INFINITY,
        response: 0.0,
        offset: Vec::new(),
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
    dot_slice(a, b).abs() / (nrm2_slice(a).max(1e-300) * nrm2_slice(b).max(1e-300))
}

/// The ring matrix `M` with `α` added to one diagonal entry `k`.
///
/// `M` has an eigenvalue `λ` near zero, that of the time translation. Its
/// determinant is a number near `λ` and loses to rounding what the entries of
/// `M`, which grow with the square of the number of beads, are larger than
/// `λ`. The entry `α` takes `λ` away. With `(M + α e_k e_kᵀ) b = e_k` and
/// `M v = λ v`, the determinant without `λ` is
/// `det'(M) = det(M + α e_k e_kᵀ) (v·b) / v_k`, for every `λ` and `α`.
struct Pinned {
    diag: Vec<Vec<f64>>,
    entry: usize,
    alpha: f64,
    factor: CyclicFactor,
    response: Vec<f64>,
}

impl Pinned {
    /// `near` is close to `v`. Its largest entry is the one to pin.
    fn new(
        diag: &[Vec<f64>],
        n: usize,
        spring: f64,
        near: &[f64],
    ) -> Result<Self, GenericPesError> {
        let entry = (0..near.len())
            .max_by(|&i, &j| near[i].abs().total_cmp(&near[j].abs()))
            .ok_or_else(|| GenericPesError::InvalidInput("an empty time vector".into()))?;
        let mut pinned = diag.to_vec();
        pinned[entry / n][(entry % n) * (n + 1)] += spring;
        let factor = factor_cyclic(&pinned, n, spring, 0.0)?;
        let mut unit = vec![0.0; near.len()];
        unit[entry] = 1.0;
        let response = factor.solve(&unit)?;
        Ok(Self {
            diag: pinned,
            entry,
            alpha: spring,
            factor,
            response,
        })
    }

    /// Inverse iteration on `M` itself. By Sherman and Morrison `M⁻¹ v` is
    /// along `(1 − α b_k) a + α a_k b` with `a = (M + α e_k e_kᵀ)⁻¹ v`, which
    /// stays finite for `λ = 0`.
    fn softest_mode(
        &self,
        diag: &[Vec<f64>],
        n: usize,
        spring: f64,
        near: &[f64],
    ) -> Result<(f64, Vec<f64>, f64), GenericPesError> {
        let rest = 1.0 - self.alpha * self.response[self.entry];
        let mut v = normalize(near);
        let mut lambda = rayleigh_matvec(diag, n, spring, &v)?;
        let mut residual = residual_norm(diag, n, spring, &v, lambda)?;
        for _ in 0..30 {
            if residual < 1e-12 {
                break;
            }
            let a = self.factor.solve(&v)?;
            let weight = self.alpha * a[self.entry];
            let next: Vec<f64> = a
                .iter()
                .zip(&self.response)
                .map(|(a, b)| rest * a + weight * b)
                .collect();
            if dot_slice(&next, &next) < 1e-30 {
                break;
            }
            v = normalize(&next);
            lambda = rayleigh_matvec(diag, n, spring, &v)?;
            residual = residual_norm(diag, n, spring, &v, lambda)?;
        }
        Ok((lambda, v, residual))
    }

    /// The step `δ` with `M δ = −force` and no part along `mode`.
    fn offset(&self, force: &[f64], mode: &[f64]) -> Result<Vec<f64>, GenericPesError> {
        let a = self.factor.solve(&project_out(force, mode))?;
        let along = dot_slice(&a, mode) / dot_slice(&self.response, mode);
        Ok(a.iter()
            .zip(&self.response)
            .map(|(a, b)| along * b - a)
            .collect())
    }

    /// `ln |det'(M)|`, the number of negative eigenvalues besides `λ`, and what
    /// an error `tilt` of the unit vector `mode` adds to the logarithm.
    ///
    /// The pinned matrix has as many negative eigenvalues as `M` without `λ`:
    /// a positive `α` moves at most one of them through zero, and with a
    /// positive `(v·b) / v_k` both determinants have the same sign.
    fn log_det_without(
        &self,
        mode: &[f64],
        n: usize,
        spring: f64,
        tilt: f64,
    ) -> Result<(f64, usize, f64), GenericPesError> {
        let (log, n_negative) = logdet_cyclic_strict(&self.diag, n, spring)?;
        let (along, own) = (dot_slice(mode, &self.response), mode[self.entry]);
        let ratio = along / own;
        if !(ratio > 0.0) {
            return Err(GenericPesError::SpectralExclusion(format!(
                "the time eigenvalue does not leave the pinned ring matrix: factor {ratio}"
            )));
        }
        let error = tilt * (own.abs().recip() + nrm2_slice(&self.response) / along.abs());
        Ok((log + ratio.ln(), n_negative, error))
    }

    /// What the eliminations add to `Σ 1/|λ|`, because they are those of the
    /// pinned matrix `N` and not of `M`. An eigenvalue of `N` can be nearer to
    /// zero than all kept ones of `M`.
    ///
    /// With `w = N⁻¹ v`, an error `E` of the determinant and `F` of the solve
    /// change `ln det'(M)` by `tr(M⁺ E) + v·E w' + w·(E − F) v`, where `w'` is
    /// the part of `w` across `v`. The last term is zero only if both
    /// eliminations round alike.
    fn extra_response(&self, mode: &[f64]) -> Result<f64, GenericPesError> {
        let w = self.factor.solve(mode)?;
        Ok(nrm2_slice(&project_out(&w, mode)) + 2.0 * nrm2_slice(&w))
    }
}

/// What rounding does to the determinant of a ring matrix.
struct Rounding {
    /// Size of the error matrix of an elimination.
    of_matrix: f64,
    /// Lower bounds of the eigenvalues, one for each bead, `n` times each.
    lowest: Vec<f64>,
    n: usize,
}

impl Rounding {
    /// The ring matrix is that of free beads, with the eigenvalues
    /// `4 spring sin²(π j/P)`, plus the curvature of each bead. So its
    /// eigenvalues in ascending order are at least those of the free beads plus
    /// the lowest curvature (Weyl).
    ///
    /// The elimination is that of a matrix which is off by some units of
    /// rounding of its largest entries. `4 n` units are taken.
    fn new(diag: &[Vec<f64>], n: usize, spring: f64) -> Result<Self, GenericPesError> {
        let (mut low, mut high) = (f64::INFINITY, 0.0_f64);
        for block in diag {
            for value in eigenvalues(block, n)? {
                low = low.min(value - 2.0 * spring);
                high = high.max(value.abs());
            }
        }
        let beads = diag.len();
        let lowest = (0..beads)
            .map(|j| {
                let s = (std::f64::consts::PI * j as f64 / beads as f64).sin();
                4.0 * spring * s * s + low
            })
            .collect();
        Ok(Self {
            of_matrix: 4.0 * n as f64 * f64::EPSILON * (high + 2.0 * spring),
            lowest,
            n,
        })
    }

    /// Upper bound of `Σ 1/|λ|`, by which an error matrix is multiplied in the
    /// logarithm of the determinant. No kept eigenvalue is nearer to zero than
    /// `gap`. Without a gap, and with a curvature that is not positive, there
    /// is no bound and the result is infinite.
    fn response(&self, gap: Option<f64>) -> f64 {
        let floor = gap.unwrap_or(0.0);
        self.lowest
            .iter()
            .map(|value| self.n as f64 / value.max(floor))
            .sum()
    }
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
        *slot = (2.0 * ang).cos() + 0.3 * (3.0 * ang).sin() + 0.15 * ang.sin() + 0.25;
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
        let s = (std::f64::consts::PI * j as f64 / beads as f64).sin();
        log += (4.0 * spring * s * s).ln();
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

fn reduce_vector(vector: &[f64], n: usize, basis: Option<&Array2<f64>>) -> Vec<f64> {
    let Some(basis) = basis else {
        return vector.to_vec();
    };
    vector
        .chunks_exact(n)
        .flat_map(|bead| gemv(basis.t(), ArrayView1::from(bead)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::reference_spectrum;

    /// A ring matrix whose second eigenvalue is `lambda`, and its eigenvector.
    fn ring_with_eigenvalue(beads: usize, spring: f64, lambda: f64) -> (Vec<Vec<f64>>, Vec<f64>) {
        let n = 2;
        let curvature = |b: usize| {
            let c = (2.0 * std::f64::consts::PI * b as f64 / beads as f64).cos();
            [0.4 - 1.1 * c * c, 0.3 * c, 0.3 * c, 1.7]
        };
        let block = |b: usize, add: f64| -> Vec<f64> {
            let h = curvature(b);
            vec![
                h[0] + 2.0 * spring + add,
                h[1],
                h[2],
                h[3] + 2.0 * spring + add,
            ]
        };
        let diag: Vec<_> = (0..beads).map(|b| block(b, 0.0)).collect();
        let spectrum = reference_spectrum(&diag, n, spring).unwrap();
        let second = spectrum.eigenvalues[1];
        let order = beads * n;
        let near = (0..order)
            .map(|i| spectrum.vectors[i * order + 1])
            .collect();
        let moved = (0..beads).map(|b| block(b, lambda - second)).collect();
        (moved, near)
    }

    /// `det'` does not depend on what the time eigenvalue is, also at zero and
    /// where a shift of a fixed size would cancel it.
    #[test]
    fn the_time_eigenvalue_leaves_the_determinant_whatever_it_is() {
        for lambda in [0.0, 1e-10, -1e-10, 1e-6, -1e-6, 1e-4, -1e-4] {
            let (diag, near) = ring_with_eigenvalue(24, 3.0, lambda);
            let spectrum = reference_spectrum(&diag, 2, 3.0).unwrap();
            let kept: Vec<f64> = (0..48)
                .filter(|i| *i != 1)
                .map(|i| spectrum.eigenvalues[i])
                .collect();
            let exact: f64 = kept.iter().map(|e| e.abs().ln()).sum();
            let scored = score_blocks(&diag, 2, 3.0, &[], Some(&near), None).unwrap();
            assert!((scored.log_abs_kept - exact).abs() < 1e-11, "{lambda}");
            assert_eq!(scored.n_negative_kept, 1, "{lambda}");
            assert!((scored.removed_abs[0] - lambda).abs() < 1e-13, "{lambda}");
            assert!(scored.response >= kept.iter().map(|e| e.abs().recip()).sum());
        }
    }

    /// Four weakly bound beads: the pinned matrix has an eigenvalue nearer to
    /// zero than every kept one, and the two eliminations are off in opposite
    /// directions.
    #[test]
    fn the_bound_covers_errors_of_the_pinned_matrix() {
        let (n, beads, spring) = (2, 4, 1e-3);
        let diag = vec![vec![2.0 * spring, 0.0, 0.0, 2.0 * spring - 0.7]; beads];
        let mode: Vec<f64> = [0.5, 0.0].repeat(beads);
        let kept: f64 = reference_spectrum(&diag, n, spring)
            .unwrap()
            .eigenvalues
            .iter()
            .filter(|e| e.abs() > 1e-9)
            .map(|e| e.abs().recip())
            .sum();
        let size = 1e-9;
        let score = |of_determinant: f64, of_solve: f64| {
            let moved = |by: f64| {
                let mut diag = diag.clone();
                for block in &mut diag {
                    block[0] += by;
                }
                Pinned::new(&diag, n, spring, &mode).unwrap()
            };
            let mut pinned = moved(of_solve);
            pinned.diag = moved(of_determinant).diag;
            pinned.log_det_without(&mode, n, spring, 0.0).unwrap().0
        };
        let change = (score(size, -size) - score(0.0, 0.0)).abs();
        let extra = Pinned::new(&diag, n, spring, &mode)
            .unwrap()
            .extra_response(&mode)
            .unwrap();
        assert!(change > 2.0 * size * kept, "{change} {kept}");
        assert!(change < size * (kept + extra), "{change} {kept} {extra}");
    }
}
