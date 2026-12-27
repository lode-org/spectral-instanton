//! Symmetric log-absolute-determinant and inertia.

use std::cell::Cell;

use ndarray::{Array2, ArrayView1, ArrayView2};
use rgsaddle::eigensolve::{
    dense_logabsdet, exact_eigvalsh, faer_eigh, relative_zero_tolerance,
    solve_dense as rgsaddle_solve_dense,
};
use rgsaddle::SaddleError;

use crate::GenericPesError;
use rgsafemath_core::ln_certified;

thread_local! {
    static DENSE_RING_ALLOCS: Cell<u64> = const { Cell::new(0) };
    static BLOCK_WORK: Cell<BlockWork> = const {
        Cell::new(BlockWork { eigenproblems: 0, multiply_adds: 0 })
    };
}

/// Operations on the blocks of a ring.
///
/// A ring of `P` beads and `n` coordinates is eliminated block by block, in
/// `O(P)` eigenproblems of order `n` and `O(P n³)` multiply–adds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockWork {
    /// Symmetric eigenproblems, with or without eigenvectors.
    pub eigenproblems: u64,
    /// Multiply–adds of every product that has a block as a factor. Those of
    /// the eigensolver and of sums and products of vectors are not included.
    pub multiply_adds: u64,
}

/// Work done on this thread since the last [`reset_block_work`]. As for
/// [`dense_ring_allocations`], the count is exact for the caller.
pub fn block_work() -> BlockWork {
    BLOCK_WORK.with(|c| c.get())
}

pub fn reset_block_work() {
    BLOCK_WORK.with(|c| c.set(BlockWork::default()));
}

fn note_eigenproblem() {
    let mut work = block_work();
    work.eigenproblems += 1;
    BLOCK_WORK.with(|c| c.set(work));
}

pub(crate) fn note_multiply_adds(count: usize) {
    let mut work = block_work();
    work.multiply_adds += count as u64;
    BLOCK_WORK.with(|c| c.set(work));
}

/// Number of full-ring dense matrices allocated on this thread since the
/// last reset. A rate or refiner that scales must leave this unchanged.
/// The crate computes on the calling thread, so the count is exact for the
/// caller and is not disturbed by work on other threads.
pub fn dense_ring_allocations() -> u64 {
    DENSE_RING_ALLOCS.with(|c| c.get())
}

pub fn reset_dense_ring_allocations() {
    DENSE_RING_ALLOCS.with(|c| c.set(0));
}

pub(crate) fn note_dense_ring() {
    DENSE_RING_ALLOCS.with(|c| c.set(c.get() + 1));
}
// The ring Hessian is cyclic and block-tridiagonal: one block per bead,
// off-diagonal blocks equal to a scalar spring times the identity.
// `logdet_cyclic_blocks` is the O(P n^3) evaluation of that structure.

#[derive(Clone, Debug)]
pub struct Spectrum {
    pub log_abs_det: f64,
    pub n_negative: usize,
    pub n_zero: usize,
    pub eigenvalues: Vec<f64>,
    /// Columns are eigenvectors.
    pub vectors: Vec<f64>,
}

/// Symmetric eigendecomposition, inertia, and log-absolute product of non-zero
/// eigenvalues via `rgsaddle::eigensolve::faer_eigh` and
/// `rgsaddle::eigensolve::relative_zero_tolerance`.
pub fn jacobi_sym(matrix: &[f64], n: usize) -> Result<Spectrum, GenericPesError> {
    let Some(cells) = n.checked_mul(n) else {
        return Err(GenericPesError::Saddle(SaddleError::Shape(format!(
            "matrix dimension {n} overflows"
        ))));
    };
    if matrix.len() != cells {
        return Err(GenericPesError::Saddle(SaddleError::Shape(format!(
            "expected {cells} entries for {n}x{n} matrix, got {}",
            matrix.len()
        ))));
    }
    let arr = Array2::from_shape_vec((n, n), matrix.to_vec()).map_err(|_| {
        GenericPesError::Saddle(SaddleError::Shape(format!(
            "expected {cells} entries for {n}x{n} matrix, got {}",
            matrix.len()
        )))
    })?;
    note_eigenproblem();
    let (evals, vecs) = faer_eigh(&arr)?;
    let (log_abs_det, n_negative, n_zero) = tally(evals.iter().copied(), n);
    Ok(Spectrum {
        log_abs_det,
        n_negative,
        n_zero,
        eigenvalues: evals.to_vec(),
        vectors: vecs.iter().copied().collect(),
    })
}

/// `ln|det|` over the nonzero ones of `n` eigenvalues, with how many are negative
/// and how many are zero beside the largest.
pub(crate) fn tally(values: impl Iterator<Item = f64> + Clone, n: usize) -> (f64, usize, usize) {
    let scale = values
        .clone()
        .fold(0.0_f64, |most, lam| most.max(lam.abs()));
    let zero_tol = relative_zero_tolerance(scale, n);
    let mut log_abs = 0.0;
    let mut n_neg = 0usize;
    let mut n_zero = 0usize;
    for lam in values {
        if lam.abs() <= zero_tol {
            n_zero += 1;
        } else {
            log_abs += ln_certified(lam.abs());
            if lam < -zero_tol {
                n_neg += 1;
            }
        }
    }
    (log_abs, n_neg, n_zero)
}

/// Log-absolute-determinant of a dense `n × n` matrix via
/// `rgsaddle::eigensolve::dense_logabsdet`.
pub fn dense_logabs(matrix: &[f64], n: usize) -> Result<f64, GenericPesError> {
    let Some(cells) = n.checked_mul(n) else {
        return Err(GenericPesError::Saddle(SaddleError::Shape(format!(
            "matrix dimension {n} overflows"
        ))));
    };
    let view = ArrayView2::from_shape((n, n), matrix).map_err(|_| {
        GenericPesError::Saddle(SaddleError::Shape(format!(
            "expected {cells} entries for {n}x{n} matrix, got {}",
            matrix.len()
        )))
    })?;
    Ok(dense_logabsdet(view)?)
}

/// Inverse from the symmetric eigendecomposition.
///
/// A pivot with absolute value at or below `relative_zero_tolerance(scale, n)`
/// is a regularized projector when `regularize` is true: its non-zero factors
/// stay in the determinant, and the inverse uses a unit pivot in that direction
/// so the next Schur complement does not cancel two huge numbers.
/// `n_regularized` counts those directions.
fn inv_and_logdet(
    block: &[f64],
    n: usize,
) -> Result<(Vec<f64>, f64, usize, usize), GenericPesError> {
    inv_and_logdet_mode(block, n, true)
}

/// `regularize` replaces a zero-tolerance pivot by ±1 in the inverse. That
/// changes every later Schur complement, so a strict rate call must not use it.
/// The returned `n_regularized` is the number of those replacements.
fn inv_and_logdet_mode(
    block: &[f64],
    n: usize,
    regularize: bool,
) -> Result<(Vec<f64>, f64, usize, usize), GenericPesError> {
    let spec = jacobi_sym(block, n)?;
    let mut scale = 0.0_f64;
    for &lam in &spec.eigenvalues {
        if lam.abs() > scale {
            scale = lam.abs();
        }
    }
    let floor = relative_zero_tolerance(scale, n);
    let mut vec_t = vec![0.0; n * n];
    for i in 0..n {
        for col in 0..n {
            vec_t[col * n + i] = spec.vectors[i * n + col];
        }
    }
    let mut inv = vec![0.0; n * n];
    let mut n_reg = 0;
    for col in 0..n {
        let lam = spec.eigenvalues[col];
        let inv_lam = if lam.abs() <= floor {
            if !regularize {
                return Ok((Vec::new(), spec.log_abs_det, spec.n_negative, 1));
            }
            n_reg += 1;
            1.0_f64.copysign(lam)
        } else {
            1.0 / lam
        };
        note_multiply_adds(n * n);
        let vcol = &vec_t[col * n..(col + 1) * n];
        for i in 0..n {
            let s = vcol[i] * inv_lam;
            let row = &mut inv[i * n..(i + 1) * n];
            for j in 0..n {
                row[j] += s * vcol[j];
            }
        }
    }
    Ok((inv, spec.log_abs_det, spec.n_negative, n_reg))
}

/// Eigenvalues of a symmetric `n × n` matrix in ascending order.
pub(crate) fn eigenvalues(matrix: &[f64], n: usize) -> Result<Vec<f64>, GenericPesError> {
    let Some(cells) = n.checked_mul(n) else {
        return Err(GenericPesError::Saddle(SaddleError::Shape(format!(
            "matrix dimension {n} overflows"
        ))));
    };
    let view = ArrayView2::from_shape((n, n), matrix).map_err(|_| {
        GenericPesError::Saddle(SaddleError::Shape(format!(
            "expected {cells} entries for {n}x{n} matrix, got {}",
            matrix.len()
        )))
    })?;
    note_eigenproblem();
    Ok(exact_eigvalsh(view)?.to_vec())
}

fn pivot_quality(block: &[f64], n: usize) -> Result<f64, GenericPesError> {
    let evals = eigenvalues(block, n)?;
    let mut max_abs = 0.0_f64;
    let mut min_abs = f64::INFINITY;
    for &lam in &evals {
        let a = lam.abs();
        if a > max_abs {
            max_abs = a;
        }
        if a < min_abs {
            min_abs = a;
        }
    }
    if max_abs == 0.0 || !min_abs.is_finite() {
        Ok(0.0)
    } else {
        Ok(min_abs / max_abs)
    }
}

fn rotate_to_best_pivot(diag: &[Vec<f64>], n: usize) -> Result<Vec<Vec<f64>>, GenericPesError> {
    let best = best_pivot_index(diag, n)?;
    let mut out = Vec::with_capacity(diag.len());
    for k in 0..diag.len() {
        out.push(diag[(best + k) % diag.len()].clone());
    }
    Ok(out)
}

fn mat_sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn mat_scale(a: &[f64], s: f64) -> Vec<f64> {
    a.iter().map(|x| x * s).collect()
}

/// Log-absolute-determinant of a cyclic block-tridiagonal Hessian.
///
/// Diagonal blocks are `diag[i]` (n by n). Every neighbor coupling is
/// `-spring` times the identity, including the corner that closes the ring.
/// The open chain of the first `P-1` blocks is eliminated by block Thomas.
/// The last bead is the Schur complement of that chain, including both
/// corner couplings. No bead Fourier mode is dropped.
/// Inertia adds across the Schur complements (Haynsworth).
pub fn logdet_cyclic_blocks(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
) -> Result<(f64, usize), GenericPesError> {
    let p = diag.len();
    if p < 2 {
        return Err(GenericPesError::InvalidInput(
            "cyclic block logdet needs at least 2 beads".into(),
        ));
    }
    if p == 2 {
        let full = assemble_cyclic(diag, n, spring);
        let spec = jacobi_sym(&full, p * n)?;
        return Ok((spec.log_abs_det, spec.n_negative));
    }
    let diag = rotate_to_best_pivot(diag, n)?;
    let open = &diag[..p - 1];
    let (log_open, neg_open, y0, y_last) = solve_open_ends(open, n, spring)?;
    let y0_0 = block_of(&y0, 0, n);
    let y0_l = block_of(&y0, p - 2, n);
    let yl_0 = block_of(&y_last, 0, n);
    let yl_l = block_of(&y_last, p - 2, n);
    let mut mix = y0_0;
    add_block(&mut mix, &y0_l);
    add_block(&mut mix, &yl_0);
    add_block(&mut mix, &yl_l);
    let schur = mat_sub(&diag[p - 1], &mat_scale(&mix, spring * spring));
    let (_inv, log_s, neg_s, _) = inv_and_logdet(&schur, n)?;
    Ok((log_open + log_s, neg_open + neg_s))
}

/// Block log-determinant that refuses a zero-tolerance pivot.
///
/// Replacing that pivot by ±1 would change the coupled Schur complements.
/// The caller can remove an exact projector before calling, or refuse.
pub fn logdet_cyclic_strict(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
) -> Result<(f64, usize), GenericPesError> {
    let p = diag.len();
    if p < 3 {
        return Err(GenericPesError::InvalidInput(
            "strict block logdet needs at least 3 beads".into(),
        ));
    }
    let diag = rotate_to_best_pivot(diag, n)?;
    let mut log_abs = 0.0;
    let mut n_neg = 0;
    let mut inv_prev = {
        let (inv, log0, neg0, reg) = inv_and_logdet_mode(&diag[0], n, false)?;
        if reg > 0 || inv.is_empty() {
            return Err(GenericPesError::RegularizedPivot(
                "unexpected non-projector pivot on the leading block".into(),
            ));
        }
        log_abs += log0;
        n_neg += neg0;
        inv
    };
    let mut inv_f = Vec::with_capacity(p - 1);
    inv_f.push(inv_prev.clone());
    for i in 1..p - 1 {
        let coupled = mat_scale(&inv_prev, spring * spring);
        let fi = mat_sub(&diag[i], &coupled);
        let (inv, log_i, neg_i, reg) = inv_and_logdet_mode(&fi, n, false)?;
        if reg > 0 || inv.is_empty() {
            return Err(GenericPesError::RegularizedPivot(format!(
                "unexpected non-projector pivot on bead {i}; refusing a regularized Schur complement"
            )));
        }
        log_abs += log_i;
        n_neg += neg_i;
        inv_f.push(inv.clone());
        inv_prev = inv;
    }
    let y0 = solve_open_unit(&inv_f, n, spring, 0);
    let y_last = solve_open_unit(&inv_f, n, spring, p - 2);
    let y0_0 = block_of(&y0, 0, n);
    let y0_l = block_of(&y0, p - 2, n);
    let yl_0 = block_of(&y_last, 0, n);
    let yl_l = block_of(&y_last, p - 2, n);
    let mut mix = y0_0;
    add_block(&mut mix, &y0_l);
    add_block(&mut mix, &yl_0);
    add_block(&mut mix, &yl_l);
    let schur = mat_sub(&diag[p - 1], &mat_scale(&mix, spring * spring));
    let (inv_s, log_s, neg_s, reg_s) = inv_and_logdet_mode(&schur, n, false)?;
    if reg_s > 0 || inv_s.is_empty() {
        return Err(GenericPesError::RegularizedPivot(
            "unexpected non-projector pivot on the closing block; refusing a regularized Schur complement"
                .into(),
        ));
    }
    log_abs += log_s;
    n_neg += neg_s;
    Ok((log_abs, n_neg))
}

fn add_block(a: &mut [f64], b: &[f64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += *y;
    }
}

fn block_of(blocks: &[Vec<f64>], index: usize, _n: usize) -> Vec<f64> {
    blocks[index].clone()
}

type BlockChain = Vec<Vec<f64>>;

/// Block Thomas on an open chain. Also returns the solutions of M Y = e_0
/// and M Y = e_last, stored as one n×n block per bead.
fn solve_open_ends(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
) -> Result<(f64, usize, BlockChain, BlockChain), GenericPesError> {
    let p = diag.len();
    let mut f = Vec::with_capacity(p);
    let mut inv_f = Vec::with_capacity(p);
    let mut log_abs = 0.0;
    let mut n_neg = 0;
    f.push(diag[0].clone());
    let (inv0, log0, neg0, _) = inv_and_logdet(&diag[0], n)?;
    log_abs += log0;
    n_neg += neg0;
    inv_f.push(inv0);
    for i in 1..p {
        let coupled = mat_scale(&inv_f[i - 1], spring * spring);
        let fi = mat_sub(&diag[i], &coupled);
        let (inv, log_i, neg_i, _) = inv_and_logdet(&fi, n)?;
        log_abs += log_i;
        n_neg += neg_i;
        f.push(fi);
        inv_f.push(inv);
    }
    let y0 = solve_open_unit(&inv_f, n, spring, 0);
    let y_last = solve_open_unit(&inv_f, n, spring, p - 1);
    Ok((log_abs, n_neg, y0, y_last))
}

fn solve_open_unit(inv_f: &[Vec<f64>], n: usize, spring: f64, slot: usize) -> Vec<Vec<f64>> {
    let p = inv_f.len();
    let mut d = vec![vec![0.0; n * n]; p];
    let mut rhs = vec![vec![0.0; n * n]; p];
    for i in 0..n {
        rhs[slot][i * n + i] = 1.0;
    }
    d[0] = matmul(&inv_f[0], &rhs[0]);
    for i in 1..p {
        let mut right = rhs[i].clone();
        add_block(&mut right, &mat_scale(&d[i - 1], spring));
        d[i] = matmul(&inv_f[i], &right);
    }
    let mut x = vec![vec![0.0; n * n]; p];
    x[p - 1] = d[p - 1].clone();
    for i in (0..p - 1).rev() {
        let mut acc = d[i].clone();
        let extra = matmul(&inv_f[i], &mat_scale(&x[i + 1], spring));
        add_block(&mut acc, &extra);
        x[i] = acc;
    }
    x
}

fn matmul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = (a.len() as f64).sqrt() as usize;
    note_multiply_adds(n * n * n);
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            for j in 0..n {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    c
}

/// Solve the cyclic block-tridiagonal system. Diagonal blocks already contain
/// the neighbor spring. Off-diagonal blocks are `-spring` times the identity.
/// A shift `tau` is added to every diagonal so a phase or translation zero
/// does not collapse the factorization. The caller projects those directions
/// out of the solution.
pub struct CyclicFactor {
    inv_f: Vec<Vec<f64>>,
    inv_s: Vec<f64>,
    start: usize,
    n: usize,
    p: usize,
    spring: f64,
}

pub fn solve_cyclic_blocks(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    rhs: &[f64],
    tau: f64,
) -> Result<Vec<f64>, GenericPesError> {
    if diag.len() == 2 {
        return solve_cyclic_pair(diag, n, spring, rhs, tau);
    }
    factor_cyclic(diag, n, spring, tau)?.solve(rhs)
}

pub fn factor_cyclic(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    tau: f64,
) -> Result<CyclicFactor, GenericPesError> {
    let p = diag.len();
    if p < 3 || n == 0 {
        return Err(GenericPesError::InvalidInput(
            "cyclic factor needs at least 3 beads".into(),
        ));
    }
    let mut blocks = Vec::with_capacity(p);
    for block in diag {
        let mut b = block.clone();
        for i in 0..n {
            b[i * n + i] += tau;
        }
        blocks.push(b);
    }
    let start = best_pivot_index(&blocks, n)?;
    let mut rot_diag = Vec::with_capacity(p);
    for k in 0..p {
        rot_diag.push(blocks[(start + k) % p].clone());
    }
    let (inv_f, _) = factor_open(&rot_diag[..p - 1], n, spring)?;
    let schur_diag = rot_diag[p - 1].clone();
    let apply_end = |src: &[f64], slot: usize| {
        let mut rhs_e = vec![0.0; (p - 1) * n];
        for a in 0..n {
            rhs_e[slot * n + a] = src[a];
        }
        let sol = solve_open_rhs(&inv_f, n, spring, &rhs_e);
        let mut out0 = vec![0.0; n];
        let mut out_l = vec![0.0; n];
        for a in 0..n {
            out0[a] = sol[a];
            out_l[a] = sol[(p - 2) * n + a];
        }
        (out0, out_l)
    };
    let mut s_mat = vec![0.0; n * n];
    for col in 0..n {
        let mut v = vec![0.0; n];
        v[col] = 1.0;
        let (a0, al) = apply_end(&v, 0);
        let (b0, bl) = apply_end(&v, p - 2);
        for row in 0..n {
            let mixed = a0[row] + al[row] + b0[row] + bl[row];
            s_mat[row * n + col] = schur_diag[row * n + col] - spring * spring * mixed;
        }
    }
    let (inv_s, _, _, _) = inv_and_logdet(&s_mat, n)?;
    Ok(CyclicFactor {
        inv_f,
        inv_s,
        start,
        n,
        p,
        spring,
    })
}

impl CyclicFactor {
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, GenericPesError> {
        let n = self.n;
        let p = self.p;
        if rhs.len() != p * n {
            return Err(GenericPesError::InvalidInput(
                "cyclic solve was given a right-hand side of the wrong length".into(),
            ));
        }
        let mut rot_rhs = vec![0.0; p * n];
        for k in 0..p {
            let src = (self.start + k) % p;
            for a in 0..n {
                rot_rhs[k * n + a] = rhs[src * n + a];
            }
        }
        let open_rhs = &rot_rhs[..(p - 1) * n];
        let y_rhs = solve_open_rhs(&self.inv_f, n, self.spring, open_rhs);
        let mut s_rhs = vec![0.0; n];
        for a in 0..n {
            s_rhs[a] = rot_rhs[(p - 1) * n + a] + self.spring * (y_rhs[a] + y_rhs[(p - 2) * n + a]);
        }
        let x_last = matvec(&self.inv_s, &s_rhs, n);
        let mut open_corrected = open_rhs.to_vec();
        for a in 0..n {
            open_corrected[a] += self.spring * x_last[a];
            open_corrected[(p - 2) * n + a] += self.spring * x_last[a];
        }
        let x_open = solve_open_rhs(&self.inv_f, n, self.spring, &open_corrected);
        let mut rot_x = vec![0.0; p * n];
        for i in 0..(p - 1) * n {
            rot_x[i] = x_open[i];
        }
        for a in 0..n {
            rot_x[(p - 1) * n + a] = x_last[a];
        }
        Ok(unrotate(&rot_x, n, p, self.start))
    }
}

fn solve_cyclic_pair(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    rhs: &[f64],
    tau: f64,
) -> Result<Vec<f64>, GenericPesError> {
    let p = diag.len();
    if rhs.len() != p * n {
        return Err(GenericPesError::InvalidInput(
            "cyclic solve was given a right-hand side of the wrong length".into(),
        ));
    }
    let mut blocks = Vec::with_capacity(p);
    for block in diag {
        let mut b = block.clone();
        for i in 0..n {
            b[i * n + i] += tau;
        }
        blocks.push(b);
    }
    let start = best_pivot_index(&blocks, n)?;
    let mut rot_diag = Vec::with_capacity(p);
    let mut rot_rhs = vec![0.0; p * n];
    for k in 0..p {
        let src = (start + k) % p;
        rot_diag.push(blocks[src].clone());
        for a in 0..n {
            rot_rhs[k * n + a] = rhs[src * n + a];
        }
    }
    let full = assemble_cyclic(&rot_diag, n, spring);
    solve_dense(&full, &mut rot_rhs)?;
    Ok(unrotate(&rot_rhs, n, p, start))
}

fn unrotate(rot: &[f64], n: usize, p: usize, start: usize) -> Vec<f64> {
    let mut x = vec![0.0; p * n];
    for k in 0..p {
        let dest = (start + k) % p;
        for a in 0..n {
            x[dest * n + a] = rot[k * n + a];
        }
    }
    x
}

fn solve_dense(matrix: &[f64], rhs: &mut [f64]) -> Result<(), GenericPesError> {
    let n = rhs.len();
    let Some(cells) = n.checked_mul(n) else {
        return Err(GenericPesError::Saddle(SaddleError::Shape(format!(
            "system size {n} overflows"
        ))));
    };
    let a_view = ArrayView2::from_shape((n, n), matrix).map_err(|_| {
        GenericPesError::Saddle(SaddleError::Shape(format!(
            "expected {cells} entries for {n}x{n} matrix, got {}",
            matrix.len()
        )))
    })?;
    let b_view = ArrayView1::from_shape(n, rhs).map_err(|_| {
        GenericPesError::Saddle(SaddleError::Shape(format!(
            "expected {n} entries in rhs, got {}",
            rhs.len()
        )))
    })?;
    let sol = rgsaddle_solve_dense(a_view, b_view)?;
    rhs.copy_from_slice(sol.as_slice().ok_or_else(|| {
        GenericPesError::Saddle(SaddleError::Solver("non-contiguous solution".into()))
    })?);
    Ok(())
}

fn best_pivot_index(diag: &[Vec<f64>], n: usize) -> Result<usize, GenericPesError> {
    let mut best = 0;
    let mut best_q = pivot_quality(&diag[0], n)?;
    for i in 1..diag.len() {
        let q = pivot_quality(&diag[i], n)?;
        if q > best_q {
            best_q = q;
            best = i;
        }
    }
    Ok(best)
}

fn factor_open(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
) -> Result<(Vec<Vec<f64>>, usize), GenericPesError> {
    let p = diag.len();
    let mut inv_f = Vec::with_capacity(p);
    let (inv0, _, _, _) = inv_and_logdet(&diag[0], n)?;
    inv_f.push(inv0);
    for i in 1..p {
        let coupled = mat_scale(&inv_f[i - 1], spring * spring);
        let fi = mat_sub(&diag[i], &coupled);
        let (inv, _, _, reg) = inv_and_logdet(&fi, n)?;
        if reg == n {
            return Err(GenericPesError::RegularizedPivot(
                "a Schur complement was fully regularized".into(),
            ));
        }
        inv_f.push(inv);
    }
    Ok((inv_f, p))
}

fn solve_open_rhs(inv_f: &[Vec<f64>], n: usize, spring: f64, rhs: &[f64]) -> Vec<f64> {
    let p = inv_f.len();
    let mut d = vec![0.0; p * n];
    let mut first = vec![0.0; n];
    for a in 0..n {
        first[a] = rhs[a];
    }
    let d0 = matvec(&inv_f[0], &first, n);
    for a in 0..n {
        d[a] = d0[a];
    }
    for i in 1..p {
        let mut right = vec![0.0; n];
        for a in 0..n {
            right[a] = rhs[i * n + a] + spring * d[(i - 1) * n + a];
        }
        let di = matvec(&inv_f[i], &right, n);
        for a in 0..n {
            d[i * n + a] = di[a];
        }
    }
    let mut x = vec![0.0; p * n];
    for a in 0..n {
        x[(p - 1) * n + a] = d[(p - 1) * n + a];
    }
    for i in (0..p - 1).rev() {
        let mut nxt = vec![0.0; n];
        for a in 0..n {
            nxt[a] = spring * x[(i + 1) * n + a];
        }
        let extra = matvec(&inv_f[i], &nxt, n);
        for a in 0..n {
            x[i * n + a] = d[i * n + a] + extra[a];
        }
    }
    x
}

fn matvec(a: &[f64], x: &[f64], n: usize) -> Vec<f64> {
    note_multiply_adds(n * n);
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += a[i * n + j] * x[j];
        }
        y[i] = s;
    }
    y
}

pub fn assemble_cyclic(diag: &[Vec<f64>], n: usize, spring: f64) -> Vec<f64> {
    note_dense_ring();
    let p = diag.len();
    let ntot = p * n;
    let mut m = vec![0.0; ntot * ntot];
    for b in 0..p {
        for i in 0..n {
            for j in 0..n {
                m[(b * n + i) * ntot + b * n + j] = diag[b][i * n + j];
            }
        }
        let nxt = (b + 1) % p;
        for i in 0..n {
            m[(b * n + i) * ntot + nxt * n + i] -= spring;
            m[(nxt * n + i) * ntot + b * n + i] -= spring;
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_work_of_an_elimination_is_linear_in_the_beads() {
        let n = 5usize;
        let of = |beads: usize, run: &dyn Fn(&[Vec<f64>])| {
            let diag: Vec<Vec<f64>> = (0..beads)
                .map(|bead| {
                    let mut block = vec![0.1; n * n];
                    for a in 0..n {
                        block[a * n + a] = 3.0 + a as f64 + 0.1 * bead as f64;
                    }
                    block
                })
                .collect();
            reset_block_work();
            run(&diag);
            block_work()
        };
        for beads in [3usize, 4, 8, 16] {
            // One eigenproblem per bead places the first pivot and one inverts
            // the bead's own. The open chain is solved for the identity at both
            // ends, by `2P − 3` products each.
            let elimination = BlockWork {
                eigenproblems: 2 * beads as u64,
                multiply_adds: ((beads + 2 * (2 * beads - 3)) * n.pow(3)) as u64,
            };
            let determinant = of(beads, &|diag| {
                logdet_cyclic_strict(diag, n, 0.3).expect("a definite ring");
            });
            assert_eq!(determinant, elimination, "{beads} beads");
            let factor = of(beads, &|diag| {
                factor_cyclic(diag, n, 0.3, 0.0).expect("a definite ring");
            });
            assert_eq!(factor, elimination, "{beads} beads");
            // A right-hand side passes the open chain twice and the closing
            // block once.
            let solution = of(beads, &|diag| {
                let factor = factor_cyclic(diag, n, 0.3, 0.0).expect("a definite ring");
                reset_block_work();
                factor.solve(&vec![1.0; beads * n]).expect("a solution");
            });
            let products = (2 * (2 * beads - 3) + 1) * n * n;
            assert_eq!(
                solution,
                BlockWork {
                    eigenproblems: 0,
                    multiply_adds: products as u64,
                },
                "{beads} beads"
            );
        }
    }

    #[test]
    fn faer_n_ge_32_paths_match_closed_form_analytic_oracles() {
        // 1. Kac-Murdock-Szego Toeplitz matrix A_{ij} = rho^{|i-j|} for n = 36 (>= 32):
        //    Closed-form det(A) = (1 - rho^2)^{n - 1}.
        let n = 36usize;
        let rho = 0.5_f64;
        let mut kms = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                kms[i * n + j] = rho.powi(i.abs_diff(j) as i32);
            }
        }
        let expected_logdet = ((n - 1) as f64) * (1.0 - rho * rho).ln();
        let got_lu = dense_logabs(&kms, n).expect("dense_logabs n=36");
        let spec_kms = jacobi_sym(&kms, n).expect("jacobi_sym n=36");
        assert!(
            (got_lu - expected_logdet).abs() < 1e-12,
            "got_lu {got_lu} vs expected {expected_logdet}"
        );
        assert!(
            (spec_kms.log_abs_det - expected_logdet).abs() < 1e-12,
            "spec_kms {} vs expected {expected_logdet}",
            spec_kms.log_abs_det
        );
        assert_eq!(spec_kms.n_negative, 0);
        assert_eq!(spec_kms.n_zero, 0);

        // 2. Symmetric tridiagonal Toeplitz for m = 48 (>= 32) with known negative and positive
        //    eigenvalues: lambda_k = d - 2 |c| cos(k * pi / (m + 1)), k = 1..=m.
        let m = 48usize;
        let d_val = 0.4_f64;
        let c_val = -1.0_f64;
        let mut tridiag = vec![0.0; m * m];
        for i in 0..m {
            tridiag[i * m + i] = d_val;
            if i + 1 < m {
                tridiag[i * m + i + 1] = c_val;
                tridiag[(i + 1) * m + i] = c_val;
            }
        }
        let spec = jacobi_sym(&tridiag, m).expect("jacobi_sym m=48");
        let mut expected_neg = 0usize;
        let mut expected_tridiag_logdet = 0.0_f64;
        for k in 1..=m {
            let theta = (k as f64) * std::f64::consts::PI / ((m + 1) as f64);
            let exact = d_val - 2.0 * c_val.abs() * theta.cos();
            assert!(
                (spec.eigenvalues[k - 1] - exact).abs() < 1e-12,
                "mode {k}: {} vs {exact}",
                spec.eigenvalues[k - 1]
            );
            if exact < 0.0 {
                expected_neg += 1;
            }
            expected_tridiag_logdet += exact.abs().ln();
        }
        assert_eq!(spec.n_negative, expected_neg);
        assert_eq!(spec.n_zero, 0);
        assert!((spec.log_abs_det - expected_tridiag_logdet).abs() < 1e-11);

        // 3. P = 2 cyclic pair solve with n = 20 (total dense order 40 >= 32):
        let n_pair = 20usize;
        let mut block = vec![0.0; n_pair * n_pair];
        for i in 0..n_pair {
            block[i * n_pair + i] = 4.0 + 0.1 * (i as f64);
        }
        let diag_pair = vec![block.clone(), block];
        let spring = 0.5_f64;
        let x_true: Vec<f64> = (0..2 * n_pair).map(|i| ((i + 1) as f64).cos()).collect();
        let full_pair = assemble_cyclic(&diag_pair, n_pair, spring);
        let mut rhs_pair = vec![0.0; 2 * n_pair];
        for i in 0..2 * n_pair {
            for j in 0..2 * n_pair {
                rhs_pair[i] += full_pair[i * (2 * n_pair) + j] * x_true[j];
            }
        }
        let sol_pair =
            solve_cyclic_blocks(&diag_pair, n_pair, spring, &rhs_pair, 0.0).expect("pair solve");
        for i in 0..2 * n_pair {
            assert!((sol_pair[i] - x_true[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn nonfinite_and_singular_inputs_preserve_typed_saddle_errors() {
        let nan_block = vec![1.0, f64::NAN, f64::NAN, 2.0];
        assert!(matches!(
            jacobi_sym(&nan_block, 2),
            Err(GenericPesError::Saddle(SaddleError::NonFinite(_)))
        ));
        assert!(matches!(
            dense_logabs(&nan_block, 2),
            Err(GenericPesError::Saddle(SaddleError::NonFinite(_)))
        ));
        assert!(matches!(
            pivot_quality(&nan_block, 2),
            Err(GenericPesError::Saddle(SaddleError::NonFinite(_)))
        ));

        let singular_block = vec![1.0, 2.0, 2.0, 4.0];
        assert!(matches!(
            dense_logabs(&singular_block, 2),
            Err(GenericPesError::Saddle(SaddleError::Singular(_)))
        ));
        let spec = jacobi_sym(&singular_block, 2).expect("singular spectrum");
        assert_eq!(spec.n_zero, 1);

        // Scale invariance of pivot_quality and zero-mode count across 10^-20..10^20
        for &scale in &[1e-20_f64, 1.0, 1e20] {
            let scaled: Vec<f64> = singular_block.iter().map(|v| v * scale).collect();
            let s = jacobi_sym(&scaled, 2).expect("scaled singular");
            assert_eq!(s.n_zero, 1, "scale {scale} zero count {}", s.n_zero);

            let spd: Vec<f64> = [4.0, 1.0, 1.0, 3.0].iter().map(|v| v * scale).collect();
            let q = pivot_quality(&spd, 2).expect("scaled quality");
            let q_unit = pivot_quality(&[4.0, 1.0, 1.0, 3.0], 2).expect("unit quality");
            assert!((q - q_unit).abs() < 1e-14);
        }
    }
}
