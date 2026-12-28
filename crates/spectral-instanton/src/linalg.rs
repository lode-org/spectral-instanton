//! Dense LAPACK helpers. Matrices are row-major, matching NumPy C order.
//! Reference BLAS is the serial paper path. Set a threaded BLAS to one thread
//! before a timed run if the process is not linked to the reference library.

use faer::c64;

use crate::error::{SiError, SpdRefusal};
use crate::outward::{div_up, neg_ln_one_minus_up};
use rgsafemath_core::{dot2, ln_certified};

pub const EPS: f64 = f64::EPSILON;

/// Dot product of two vectors. A longer vector is cut to the length of the
/// shorter one.
///
/// The sum is compensated. [`rgsafemath_core::dot2`] splits each product
/// exactly with a fused multiply-add and collects the rounding errors of the
/// additions in a second word, so the result is the plain sum evaluated as if
/// in twice the working precision. The same bits come out on every CPU.
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    dot2(&a[..n], &b[..n])
}

/// Euclidean norm of a vector, the square root of the compensated [`dot`].
#[inline]
pub fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Take the part of `v` along each vector of the orthonormal `basis` out of it,
/// one after another.
pub fn project(v: &mut [f64], basis: &[Vec<f64>]) {
    for q in basis {
        let c = dot(q, v);
        for (slot, value) in v.iter_mut().zip(q) {
            *slot -= c * value;
        }
    }
}

pub fn to_col(a: &[f64], nrows: usize, ncols: usize) -> Vec<f64> {
    let mut c = vec![0.0; nrows * ncols];
    for j in 0..ncols {
        for i in 0..nrows {
            c[j * nrows + i] = a[i * ncols + j];
        }
    }
    c
}

/// `y += a x`. A sum over the columns of a matrix by this function reads memory
/// in order, and every entry adds its terms in the order of the columns.
#[inline]
pub fn add_scaled(y: &mut [f64], a: f64, x: &[f64]) {
    for (slot, value) in y.iter_mut().zip(x) {
        *slot += a * value;
    }
}

pub fn eye(n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = 1.0;
    }
    a
}

/// y = Q z with Q row-major (n, rank).
pub fn apply_q(q: &[f64], n: usize, rank: usize, z: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..rank {
            s += q[i * rank + j] * z[j];
        }
        y[i] = s;
    }
    y
}

/// z = Q^T y.
pub fn apply_qt(q: &[f64], n: usize, rank: usize, y: &[f64]) -> Vec<f64> {
    let mut z = vec![0.0; rank];
    for j in 0..rank {
        let mut s = 0.0;
        for i in 0..n {
            s += q[i * rank + j] * y[i];
        }
        z[j] = s;
    }
    z
}

pub fn project_out(q: &[f64], n: usize, rank: usize, r: &mut [f64]) {
    if rank == 0 {
        return;
    }
    let z = apply_qt(q, n, rank, r);
    let qz = apply_q(q, n, rank, &z);
    for i in 0..n {
        r[i] -= qz[i];
    }
}

/// Solve `A x = b` by LU with partial pivoting via `rgsaddle::eigensolve::solve_dense`.
/// `a` is row-major `n * n`.
pub fn solve(a: &[f64], n: usize, b: &[f64]) -> Result<Vec<f64>, SiError> {
    let Some(cells) = n.checked_mul(n) else {
        return Err(SiError::value("dense solve dimension overflows"));
    };
    if i32::try_from(n).is_err() {
        return Err(SiError::value("dense solve dimension exceeds LAPACK range"));
    }
    if a.len() != cells {
        return Err(SiError::value("dense solve matrix length is not n * n"));
    }
    if b.len() != n {
        return Err(SiError::value(
            "dense solve right-hand side length is not n",
        ));
    }
    if a.iter().chain(b).any(|v| !v.is_finite()) {
        return Err(SiError::value("dense solve input is not finite"));
    }
    if n == 0 {
        return Ok(vec![]);
    }
    let a_view = ndarray::ArrayView2::from_shape((n, n), a)
        .map_err(|_| SiError::value("dense solve matrix length is not n * n"))?;
    let b_view = ndarray::ArrayView1::from_shape(n, b)
        .map_err(|_| SiError::value("dense solve right-hand side length is not n"))?;
    let x = rgsaddle::eigensolve::solve_dense(a_view, b_view)
        .map_err(|err| SiError::runtime(format!("dense solve: {err}")))?;
    Ok(x.to_vec())
}

/// Solve `A X = B` for multiple right-hand-side columns via
/// `rgsaddle::eigensolve::solve_dense_matrix`.
/// `a` is row-major `n * n`, and `b` is row-major `n * nrhs`.
pub fn solve_columns(a: &[f64], n: usize, b: &[f64], nrhs: usize) -> Result<Vec<f64>, SiError> {
    let Some(cells) = n.checked_mul(n) else {
        return Err(SiError::value("dense solve dimension overflows"));
    };
    let Some(rhs_cells) = n.checked_mul(nrhs) else {
        return Err(SiError::value(
            "dense solve right-hand side dimension overflows",
        ));
    };
    if a.len() != cells {
        return Err(SiError::value("dense solve matrix length is not n * n"));
    }
    if b.len() != rhs_cells {
        return Err(SiError::value(
            "dense solve right-hand side length is not n * nrhs",
        ));
    }
    if a.iter().chain(b).any(|v| !v.is_finite()) {
        return Err(SiError::value("dense solve input is not finite"));
    }
    if n == 0 || nrhs == 0 {
        return Ok(vec![]);
    }
    let a_view = ndarray::ArrayView2::from_shape((n, n), a)
        .map_err(|_| SiError::value("dense solve matrix length is not n * n"))?;
    let b_view = ndarray::ArrayView2::from_shape((n, nrhs), b)
        .map_err(|_| SiError::value("dense solve right-hand side length is not n * nrhs"))?;
    let x = rgsaddle::eigensolve::solve_dense_matrix(a_view, b_view)
        .map_err(|err| SiError::runtime(format!("dense solve matrix: {err}")))?;
    Ok(x.iter().copied().collect())
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EigenvectorOrientation {
    Raw,
    LargestPositive,
    LargestNegative,
    FlipOdd,
}

#[cfg(test)]
impl EigenvectorOrientation {
    pub(crate) const ALL: [Self; 4] = [
        Self::Raw,
        Self::LargestPositive,
        Self::LargestNegative,
        Self::FlipOdd,
    ];
}

#[cfg(test)]
std::thread_local! {
    static TEST_EIGH_ORIENTATION: std::cell::Cell<EigenvectorOrientation> =
        const { std::cell::Cell::new(EigenvectorOrientation::Raw) };
}

#[cfg(test)]
pub(crate) fn with_eigenvector_orientation<T>(
    orientation: EigenvectorOrientation,
    f: impl FnOnce() -> T,
) -> T {
    struct Reset(EigenvectorOrientation);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_EIGH_ORIENTATION.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_EIGH_ORIENTATION.with(|cell| {
        let old = cell.get();
        cell.set(orientation);
        old
    });
    let _reset = Reset(prev);
    f()
}

/// Symmetric eigendecomposition. Eigenvalues ascend. Eigenvectors are columns
/// of the returned row-major matrix, matching `numpy.linalg.eigh`.
///
/// Routed through `rgsaddle::eigensolve::faer_eigh` for all matrix orders `n`
/// (`faer` self-adjoint EVD with residual-gated Rayleigh-Ritz
/// `cyclic_jacobi_subspace` refinement, avoiding `exact_eigh`'s unrefined
/// `n <= 128` full-matrix `jacobi_eigh` dispatch).
pub fn eigh(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    if n == 0 {
        return Ok((vec![], vec![]));
    }
    let Some(cells) = n.checked_mul(n) else {
        return Err(SiError::value("symmetric eigenvalue dimension overflows"));
    };
    if a.len() != cells {
        return Err(SiError::value("symmetric eigenvalue length"));
    }
    let mat = ndarray::Array2::from_shape_vec((n, n), a.to_vec())
        .map_err(|_| SiError::value("symmetric eigenvalue length"))?;
    eigh_of(mat)
}

/// The entries of `a` by rows, without a copy when it has them in this order.
pub(crate) fn into_row_major(a: ndarray::Array2<f64>) -> Vec<f64> {
    if a.is_standard_layout() {
        let cells = a.len();
        let (mut values, start) = a.into_raw_vec_and_offset();
        values.truncate(start.unwrap_or(0) + cells);
        values.drain(..start.unwrap_or(0));
        values
    } else {
        a.iter().copied().collect()
    }
}

/// [`eigh`] of a square matrix that the caller no longer needs.
pub(crate) fn eigh_of(mat: ndarray::Array2<f64>) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let n = mat.nrows();
    if n == 0 {
        return Ok((vec![], vec![]));
    }
    if mat.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value("symmetric eigenvalue input is not finite"));
    }
    let (w, vecs) = rgsaddle::eigensolve::faer_eigh(&mat)
        .map_err(|err| SiError::runtime(format!("faer_eigh: {err}")))?;
    drop(mat);
    #[cfg(not(test))]
    let v = into_row_major(vecs);
    #[cfg(test)]
    let v = {
        let mut v = into_row_major(vecs);
        let orientation = TEST_EIGH_ORIENTATION.with(|cell| cell.get());
        if orientation != EigenvectorOrientation::Raw {
            for col in 0..n {
                let mut best = 0.0_f64;
                let mut sign = 1.0_f64;
                for row in 0..n {
                    let entry = v[row * n + col];
                    if entry.abs() > best {
                        best = entry.abs();
                        sign = if entry < 0.0 { -1.0 } else { 1.0 };
                    }
                }
                let flip = match orientation {
                    EigenvectorOrientation::Raw => false,
                    EigenvectorOrientation::LargestPositive => sign < 0.0,
                    EigenvectorOrientation::LargestNegative => sign > 0.0,
                    EigenvectorOrientation::FlipOdd => col % 2 == 1,
                };
                if flip {
                    for row in 0..n {
                        v[row * n + col] = -v[row * n + col];
                    }
                }
            }
        }
        v
    };
    Ok((w.to_vec(), v))
}

pub fn eigvalsh(a: &[f64], n: usize) -> Result<Vec<f64>, SiError> {
    eigvalsh_values(a, n)
}

/// Eigenvalues only, ascending, via `rgsaddle::eigensolve::exact_eigvalsh`
/// (`faer` self-adjoint eigenvalue solver for all `n`).
pub fn eigvalsh_values(a: &[f64], n: usize) -> Result<Vec<f64>, SiError> {
    if n == 0 {
        return Ok(vec![]);
    }
    let Some(cells) = n.checked_mul(n) else {
        return Err(SiError::value("symmetric eigenvalue dimension overflows"));
    };
    if a.len() != cells {
        return Err(SiError::value("symmetric eigenvalue length"));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value("symmetric eigenvalue input is not finite"));
    }
    let view = ndarray::ArrayView2::from_shape((n, n), a)
        .map_err(|_| SiError::value("symmetric eigenvalue length"))?;
    let w = rgsaddle::eigensolve::exact_eigvalsh(view)
        .map_err(|err| SiError::runtime(format!("exact_eigvalsh: {err}")))?;
    Ok(w.to_vec())
}

/// Eigenvalues of a general real matrix, as real and imaginary parts.
///
/// LAPACK `dgeev`, without eigenvectors. A real eigenvalue has a zero
/// imaginary part; a complex conjugate pair occupies two consecutive entries.
pub fn eigvals(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    if n == 0 {
        return Ok((vec![], vec![]));
    }
    let mut acol = to_col(a, n, n);
    let mut wr = vec![0.0; n];
    let mut wi = vec![0.0; n];
    let mut vl = vec![0.0; 0];
    let mut vr = vec![0.0; 0];
    let mut work = [0.0];
    let mut info = 0i32;
    unsafe {
        lapack::dgeev(
            b'N', b'N', n as i32, &mut acol, n as i32, &mut wr, &mut wi, &mut vl, 1, &mut vr, 1,
            &mut work, -1, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgeev workspace info {info}")));
    }
    let lwork = work[0] as i32;
    if lwork < 1 {
        return Err(SiError::runtime("dgeev reported an empty workspace"));
    }
    acol = to_col(a, n, n);
    let mut work = vec![0.0; lwork as usize];
    info = 0;
    unsafe {
        lapack::dgeev(
            b'N', b'N', n as i32, &mut acol, n as i32, &mut wr, &mut wi, &mut vl, 1, &mut vr, 1,
            &mut work, lwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgeev info {info}")));
    }
    Ok((wr, wi))
}

fn lapack_lwork(query: f64) -> Result<i32, SiError> {
    if !query.is_finite() || query < 1.0 || query > i32::MAX as f64 {
        return Err(SiError::runtime("lapack reported an unusable workspace"));
    }
    Ok(query as i32)
}

fn svd_extent(a: &[f64], m: usize, n: usize) -> Result<usize, SiError> {
    let k = m.min(n);
    if k == 0 {
        return Ok(0);
    }
    let need = m
        .checked_mul(n)
        .ok_or_else(|| SiError::value("svd dimensions overflow"))?;
    if a.len() != need {
        return Err(SiError::value("svd matrix length"));
    }
    Ok(k)
}

/// `||A V − U S||_F / ||A||_F` against the multiply bound `(m + n)² ε`.
///
/// A zero matrix has to reproduce a zero residual. The bound is the product
/// of one factor `(m + n) ε` from forming `A V` and one from the bidiagonal
/// reduction. It refuses a factorization that does not reconstruct `A`. It
/// does not certify the small singular values: on the graded block monodromy
/// the vector job of `dgesdd` meets this bound and still moves them.
fn singular_vector_residual(
    a: &[f64],
    m: usize,
    n: usize,
    u_col: &[f64],
    s: &[f64],
    vt_col: &[f64],
) -> Result<(), SiError> {
    let k = s.len();
    // `vt_col` is column-major `(k, n)`, which has the same memory layout as
    // row-major `V` of shape `(n, k)`. Compute `A V` with a single GEMM.
    let mut av = vec![0.0; m * k];
    {
        let a_view = ndarray::ArrayView2::from_shape((m, n), a)
            .map_err(|_| SiError::value("singular-vector residual shape"))?;
        let v_view = ndarray::ArrayView2::from_shape((n, k), vt_col)
            .map_err(|_| SiError::value("singular-vector residual V shape"))?;
        let mut av_view = ndarray::ArrayViewMut2::from_shape((m, k), &mut av)
            .map_err(|_| SiError::value("singular-vector residual AV shape"))?;
        ndarray::linalg::general_mat_mul(1.0, &a_view, &v_view, 0.0, &mut av_view);
    }
    let mut rnorm2 = 0.0;
    for col in 0..k {
        let sc = s[col];
        let u_base = col * m;
        for row in 0..m {
            let diff = av[row * k + col] - u_col[u_base + row] * sc;
            rnorm2 += diff * diff;
        }
    }
    let mut anorm2 = 0.0;
    for value in a {
        anorm2 += value * value;
    }
    if !rnorm2.is_finite() || !anorm2.is_finite() {
        return Err(SiError::runtime("singular vectors are not finite"));
    }
    let rounds = (m + n) as f64;
    let factor = rounds * rounds * EPS;
    if !(factor.is_finite() && factor < 1.0) {
        return Err(SiError::runtime(
            "the singular-vector residual model is not finite",
        ));
    }
    let rnorm = rnorm2.sqrt();
    let anorm = anorm2.sqrt();
    let relative = if anorm == 0.0 {
        if rnorm == 0.0 {
            return Ok(());
        }
        return Err(SiError::runtime(
            "singular vectors do not reproduce a zero matrix",
        ));
    } else {
        rnorm / anorm
    };
    if relative.is_nan() || relative > factor {
        return Err(SiError::runtime(format!(
            "singular-vector residual {relative:.8e} exceeds {factor:.8e}"
        )));
    }
    Ok(())
}

/// Singular values, descending, with no singular vectors.
///
/// LAPACK `dgesdd` with `jobz = 'N'` (bidiagonal QR, the same values as
/// `dgesvd`). The vector jobs `'A'`, `'O'`, and `'S'` are a different
/// algorithm. On a graded block monodromy they return `info = 0` and a
/// roundoff residual while moving the small singular values, so a
/// determinant does not call them.
pub fn svd_values(a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, SiError> {
    let k = svd_extent(a, m, n)?;
    if k == 0 {
        return Ok(vec![]);
    }
    let mut acol = to_col(a, m, n);
    let mut s = vec![0.0; k];
    let mut u = [0.0];
    let mut vt = [0.0];
    let mut iwork = vec![0i32; 8 * k];
    let mut work = [0.0];
    let mut info = 0i32;
    unsafe {
        lapack::dgesdd(
            b'N', m as i32, n as i32, &mut acol, m as i32, &mut s, &mut u, 1, &mut vt, 1,
            &mut work, -1, &mut iwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgesdd info {info}")));
    }
    let lwork = lapack_lwork(work[0])?;
    let mut work = vec![0.0; lwork as usize];
    info = 0;
    unsafe {
        lapack::dgesdd(
            b'N', m as i32, n as i32, &mut acol, m as i32, &mut s, &mut u, 1, &mut vt, 1,
            &mut work, lwork, &mut iwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgesdd info {info}")));
    }
    Ok(s)
}

/// Thin SVD. `s` descends. `u` is row-major `(m, k)` with left vectors in columns.
///
/// Vectors come from `dgesdd` with `jobz = 'S'`. The residual
/// `||A V − U S||_F` refuses a reconstruction above the multiply bound.
/// Singular values used as a determinant go through [`svd_values`]: the
/// vector job is not a values algorithm on a graded block monodromy.
pub fn svd_thin(a: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let (u, s, _) = svd_full_thin(a, m, n)?;
    Ok((u, s))
}

/// Thin SVD including the right singular vectors in row-major order.
pub fn svd_full_thin(
    a: &[f64],
    m: usize,
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), SiError> {
    let k = svd_extent(a, m, n)?;
    if k == 0 {
        return Ok((vec![], vec![], vec![]));
    }
    let mut acol = to_col(a, m, n);
    let mut s = vec![0.0; k];
    let mut u = vec![0.0; m * k];
    let mut vt = vec![0.0; k * n];
    let mut iwork = vec![0i32; 8 * k];
    let mut work = [0.0];
    let mut info = 0i32;
    unsafe {
        lapack::dgesdd(
            b'S', m as i32, n as i32, &mut acol, m as i32, &mut s, &mut u, m as i32, &mut vt,
            k as i32, &mut work, -1, &mut iwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgesdd info {info}")));
    }
    let lwork = lapack_lwork(work[0])?;
    let mut work = vec![0.0; lwork as usize];
    info = 0;
    unsafe {
        lapack::dgesdd(
            b'S', m as i32, n as i32, &mut acol, m as i32, &mut s, &mut u, m as i32, &mut vt,
            k as i32, &mut work, lwork, &mut iwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgesdd info {info}")));
    }
    singular_vector_residual(a, m, n, &u, &s, &vt)?;
    let mut u_row = vec![0.0; m * k];
    for j in 0..k {
        for i in 0..m {
            u_row[i * k + j] = u[j * m + i];
        }
    }
    let vt_row = (0..k * n).map(|i| vt[(i % n) * k + i / n]).collect();
    Ok((u_row, s, vt_row))
}

/// Full SVD `A = U S Vᵀ` in row-major order.
///
/// For `A` of shape `(m, n)` with `k = min(m, n)`, returns `(U, s, Vt)` where
/// `U` is `(m, m)` orthogonal, `s` has length `k` descending, and `Vt` is
/// `(n, n)` orthogonal. Verified against the leading `k` singular-vector
/// residual bound.
pub fn svd_full(a: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), SiError> {
    let k = svd_extent(a, m, n)?;
    if k == 0 {
        return Ok((eye(m), vec![], eye(n)));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value("svd matrix input is not finite"));
    }
    let mut acol = to_col(a, m, n);
    let mut s = vec![0.0; k];
    let mut u = vec![0.0; m * m];
    let mut vt = vec![0.0; n * n];
    let mut iwork = vec![0i32; 8 * k];
    let mut work = [0.0];
    let mut info = 0i32;
    unsafe {
        lapack::dgesdd(
            b'A', m as i32, n as i32, &mut acol, m as i32, &mut s, &mut u, m as i32, &mut vt,
            n as i32, &mut work, -1, &mut iwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgesdd full info {info}")));
    }
    let lwork = lapack_lwork(work[0])?;
    let mut work = vec![0.0; lwork as usize];
    info = 0;
    unsafe {
        lapack::dgesdd(
            b'A', m as i32, n as i32, &mut acol, m as i32, &mut s, &mut u, m as i32, &mut vt,
            n as i32, &mut work, lwork, &mut iwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgesdd full info {info}")));
    }
    // Extract leading k rows of Vt (column-major (n, n) -> (k, n)) for residual verification.
    let mut vt_thin = vec![0.0; k * n];
    for col in 0..n {
        for row in 0..k {
            vt_thin[col * k + row] = vt[col * n + row];
        }
    }
    singular_vector_residual(a, m, n, &u[..m * k], &s, &vt_thin)?;
    let mut u_row = vec![0.0; m * m];
    for col in 0..m {
        for row in 0..m {
            u_row[row * m + col] = u[col * m + row];
        }
    }
    let mut vt_row = vec![0.0; n * n];
    for col in 0..n {
        for row in 0..n {
            vt_row[row * n + col] = vt[col * n + row];
        }
    }
    Ok((u_row, s, vt_row))
}

/// Complete orthonormal complement of the column span of `a` (shape `(m, n)` with `m >= n`).
///
/// Computes Householder QR of `a` and returns the trailing `m - n` orthonormal
/// columns `Q_perp` in row-major order `(m, m - n)`.
pub fn orthonormal_complement(a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, SiError> {
    if n > m {
        return Err(SiError::value(
            "orthonormal complement expects at most as many columns as rows",
        ));
    }
    if a.len() != m * n {
        return Err(SiError::value("orthonormal complement matrix length"));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value("orthonormal complement input is not finite"));
    }
    let comp = m - n;
    if comp == 0 {
        return Ok(vec![]);
    }
    if n == 0 {
        return Ok(eye(m));
    }
    let mut q_col = vec![0.0; m * m];
    for col in 0..n {
        for row in 0..m {
            q_col[col * m + row] = a[row * n + col];
        }
    }
    let mut tau = vec![0.0; n];
    let mut work = [0.0];
    let mut info = 0i32;
    unsafe {
        lapack::dgeqrf(
            m as i32,
            n as i32,
            &mut q_col[..m * n],
            m as i32,
            &mut tau,
            &mut work,
            -1,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!(
            "dgeqrf complement query info {info}"
        )));
    }
    let lwork = lapack_lwork(work[0])?;
    let mut work = vec![0.0; lwork as usize];
    info = 0;
    unsafe {
        lapack::dgeqrf(
            m as i32,
            n as i32,
            &mut q_col[..m * n],
            m as i32,
            &mut tau,
            &mut work,
            lwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgeqrf complement info {info}")));
    }
    let mut q_work = [0.0];
    info = 0;
    unsafe {
        lapack::dorgqr(
            m as i32,
            m as i32,
            n as i32,
            &mut q_col,
            m as i32,
            &tau,
            &mut q_work,
            -1,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!(
            "dorgqr complement query info {info}"
        )));
    }
    let q_lwork = lapack_lwork(q_work[0])?;
    let mut q_work = vec![0.0; q_lwork as usize];
    info = 0;
    unsafe {
        lapack::dorgqr(
            m as i32,
            m as i32,
            n as i32,
            &mut q_col,
            m as i32,
            &tau,
            &mut q_work,
            q_lwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dorgqr complement info {info}")));
    }
    let mut q_perp = vec![0.0; m * comp];
    for col in 0..comp {
        let src_col = n + col;
        for row in 0..m {
            q_perp[row * comp + col] = q_col[src_col * m + row];
        }
    }
    if q_perp.iter().any(|v| !v.is_finite()) {
        return Err(SiError::runtime("orthonormal complement is not finite"));
    }
    Ok(q_perp)
}

/// Thin QR factorization `A = Q R` in row-major order.
///
/// For `A` of shape `(m, n)` with `k = min(m, n)`, returns `(Q, R)` where
/// `Q` is `(m, k)` with orthonormal columns and `R` is `(k, n)` upper
/// trapezoidal.
pub fn qr_thin(a: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let k = svd_extent(a, m, n)?;
    if k == 0 {
        return Ok((vec![], vec![]));
    }
    let mut acol = to_col(a, m, n);
    let mut tau = vec![0.0; k];
    let mut work = [0.0];
    let mut info = 0i32;
    unsafe {
        lapack::dgeqrf(
            m as i32, n as i32, &mut acol, m as i32, &mut tau, &mut work, -1, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgeqrf query info {info}")));
    }
    let lwork = lapack_lwork(work[0])?;
    let mut work = vec![0.0; lwork as usize];
    info = 0;
    unsafe {
        lapack::dgeqrf(
            m as i32, n as i32, &mut acol, m as i32, &mut tau, &mut work, lwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgeqrf info {info}")));
    }
    let mut r_row = vec![0.0; k * n];
    for col in 0..n {
        let rows = k.min(col + 1);
        for row in 0..rows {
            r_row[row * n + col] = acol[col * m + row];
        }
    }
    let mut q_work = [0.0];
    info = 0;
    unsafe {
        lapack::dorgqr(
            m as i32,
            k as i32,
            k as i32,
            &mut acol[..m * k],
            m as i32,
            &tau,
            &mut q_work,
            -1,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dorgqr query info {info}")));
    }
    let q_lwork = lapack_lwork(q_work[0])?;
    let mut q_work = vec![0.0; q_lwork as usize];
    info = 0;
    unsafe {
        lapack::dorgqr(
            m as i32,
            k as i32,
            k as i32,
            &mut acol[..m * k],
            m as i32,
            &tau,
            &mut q_work,
            q_lwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dorgqr info {info}")));
    }
    let mut q_row = vec![0.0; m * k];
    for col in 0..k {
        for row in 0..m {
            q_row[row * k + col] = acol[col * m + row];
        }
    }
    if q_row.iter().chain(&r_row).any(|v| !v.is_finite()) {
        return Err(SiError::runtime("thin QR factor is not finite"));
    }
    Ok((q_row, r_row))
}

/// Compute `ln |det(A)|` for a general real square `n x n` row-major matrix via
/// Householder QR (`lapack::dgeqrf`), summing `ln |R_ii|` with compensated summation.
pub fn log_abs_det_qr(a: &[f64], n: usize) -> Result<f64, SiError> {
    if n == 0 {
        return Ok(0.0);
    }
    let Some(cells) = n.checked_mul(n) else {
        return Err(SiError::value("QR log-det dimension overflows"));
    };
    if a.len() != cells {
        return Err(SiError::value("QR log-det matrix length is not n * n"));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value("QR log-det matrix input is not finite"));
    }
    let mut acol = to_col(a, n, n);
    let mut tau = vec![0.0; n];
    let mut work = [0.0];
    let mut info = 0i32;
    unsafe {
        lapack::dgeqrf(
            n as i32, n as i32, &mut acol, n as i32, &mut tau, &mut work, -1, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgeqrf query info {info}")));
    }
    let lwork = lapack_lwork(work[0])?;
    let mut work = vec![0.0; lwork as usize];
    info = 0;
    unsafe {
        lapack::dgeqrf(
            n as i32, n as i32, &mut acol, n as i32, &mut tau, &mut work, lwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dgeqrf info {info}")));
    }
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        let d = acol[i * n + i].abs();
        if !d.is_finite() {
            return Err(SiError::runtime("QR log-det diagonal is not finite"));
        }
        if d > max_diag {
            max_diag = d;
        }
    }
    if max_diag == 0.0 {
        return Err(SiError::runtime(
            "QR log-det matrix is identically singular",
        ));
    }
    let tol = (n as f64) * 64.0 * EPS * max_diag;
    let mut logs = Vec::with_capacity(n);
    for i in 0..n {
        let d = acol[i * n + i].abs();
        if d <= tol {
            return Err(SiError::runtime(format!(
                "QR log-det singular or near-zero diagonal {d:.3e} (tol {tol:.3e})"
            )));
        }
        logs.push(ln_certified(d));
    }
    let log_det = rgsafemath_core::repro_sum(&logs);
    if !log_det.is_finite() {
        return Err(SiError::runtime("QR log-det sum is not finite"));
    }
    Ok(log_det)
}

/// Orthonormal columns spanning `a` (m, n), at the NumPy `matrix_rank` cutoff.
pub fn orthonormal_span(a: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, usize), SiError> {
    if m == 0 || n == 0 {
        return Ok((vec![], 0));
    }
    let (u, sv) = svd_thin(a, m, n)?;
    if sv.is_empty() || sv[0] == 0.0 {
        return Ok((vec![], 0));
    }
    let thresh = sv[0] * (m.max(n) as f64) * EPS;
    let rank = sv.iter().take_while(|s| **s > thresh).count();
    let k = m.min(n);
    let mut q = vec![0.0; m * rank];
    for i in 0..m {
        for j in 0..rank {
            q[i * rank + j] = u[i * k + j];
        }
    }
    Ok((q, rank))
}

/// `P A P` for a symmetric `a` and `P = I − BBᵀ` with the orthonormal columns
/// `basis` of `B`.
///
/// With `Z = AB − ½ B(BᵀAB)` it is `A − BZᵀ − ZBᵀ`, so `r` columns take `4rn²`
/// operations.
pub(crate) fn compress_symmetric(a: &[f64], n: usize, basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = a.to_vec();
    if basis.is_empty() || n == 0 {
        return out;
    }
    let images: Vec<Vec<f64>> = basis
        .iter()
        .map(|q| a.chunks_exact(n).map(|row| dot(row, q)).collect())
        .collect();
    let halves: Vec<Vec<f64>> = images
        .iter()
        .map(|image| {
            let mut half = image.clone();
            for q in basis {
                let share = 0.5 * dot(q, image);
                for (slot, value) in half.iter_mut().zip(q) {
                    *slot -= share * value;
                }
            }
            half
        })
        .collect();
    for (i, row) in out.chunks_exact_mut(n).enumerate() {
        for (q, z) in basis.iter().zip(&halves) {
            let (left, right) = (q[i], z[i]);
            for ((slot, z), q) in row.iter_mut().zip(z).zip(q) {
                *slot -= left * z + right * q;
            }
        }
    }
    out
}

/// Bunch-Kaufman factor of a symmetric matrix, for repeated solves.
#[derive(Clone)]
pub struct SymFactor {
    n: usize,
    factor: Vec<f64>,
    ipiv: Vec<i32>,
}

/// Factor a symmetric row-major matrix. A singular factor is an error so the
/// caller can shift or fall back to the diagonal.
pub fn factor_symmetric(a: &[f64], n: usize) -> Result<SymFactor, SiError> {
    if n == 0 {
        return Ok(SymFactor {
            n,
            factor: Vec::new(),
            ipiv: Vec::new(),
        });
    }
    let Some(cells) = n.checked_mul(n) else {
        return Err(SiError::value("symmetric factor dimension overflows"));
    };
    if a.len() != cells {
        return Err(SiError::value("symmetric factor length"));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value("symmetric factor input is not finite"));
    }
    let mut acol = to_col(a, n, n);
    let mut ipiv = vec![0i32; n];
    let mut work = [0.0];
    let mut info = 0i32;
    unsafe {
        lapack::dsytrf(
            b'L', n as i32, &mut acol, n as i32, &mut ipiv, &mut work, -1, &mut info,
        );
    }
    let lwork = work[0] as i32;
    acol = to_col(a, n, n);
    let mut work = vec![0.0; lwork.max(1) as usize];
    info = 0;
    unsafe {
        lapack::dsytrf(
            b'L', n as i32, &mut acol, n as i32, &mut ipiv, &mut work, lwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dsytrf info {info}")));
    }
    Ok(SymFactor {
        n,
        factor: acol,
        ipiv,
    })
}

/// Solve `A x = rhs` with a factor from [`factor_symmetric`].
pub fn solve_symmetric(factor: &SymFactor, rhs: &[f64]) -> Result<Vec<f64>, SiError> {
    if factor.n == 0 {
        return Ok(Vec::new());
    }
    if rhs.len() != factor.n {
        return Err(SiError::value("symmetric solve length"));
    }
    let mut solved = rhs.to_vec();
    let mut info = 0i32;
    unsafe {
        lapack::dsytrs(
            b'L',
            factor.n as i32,
            1,
            &factor.factor,
            factor.n as i32,
            &factor.ipiv,
            &mut solved,
            factor.n as i32,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dsytrs info {info}")));
    }
    Ok(solved)
}

/// Solve `A X = B` in place for all columns of `rhs` with a factor from
/// [`factor_symmetric`].
///
/// [`solve_symmetric`] passes over the whole factor for each column. LAPACK
/// `dsytrs2` solves for blocks of columns in level-3 BLAS. It rearranges the
/// factor for that and puts it back.
pub(crate) fn solve_symmetric_columns(
    factor: &mut SymFactor,
    rhs: &mut [f64],
) -> Result<(), SiError> {
    if factor.n == 0 && rhs.is_empty() {
        return Ok(());
    }
    if factor.n == 0 || rhs.len() % factor.n != 0 {
        return Err(SiError::value("symmetric solve length"));
    }
    let columns = rhs.len() / factor.n;
    let mut work = vec![0.0; factor.n];
    let mut info = 0i32;
    unsafe {
        lapack::dsytrs2(
            b'L',
            factor.n as i32,
            columns as i32,
            &mut factor.factor,
            factor.n as i32,
            &factor.ipiv,
            rhs,
            factor.n as i32,
            &mut work,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!("dsytrs2 info {info}")));
    }
    Ok(())
}

/// `A = Q T Q^T` of a symmetric matrix with the orthogonal `Q` as reflections and the
/// tridiagonal `T`. It has the solutions with every shift of `A` for less than its eigenvectors.
pub(crate) struct Tridiagonal {
    n: usize,
    reflections: Vec<f64>,
    scales: Vec<f64>,
    diagonal: Vec<f64>,
    beside: Vec<f64>,
}

impl Tridiagonal {
    pub(crate) fn new(a: ndarray::Array2<f64>) -> Result<Self, SiError> {
        let n = a.nrows();
        let order = i32::try_from(n)
            .map_err(|_| SiError::value("symmetric tridiagonal dimension overflows"))?;
        if n == 0 || a.ncols() != n {
            return Err(SiError::value("symmetric tridiagonal length"));
        }
        if a.iter().any(|v| !v.is_finite()) {
            return Err(SiError::value("symmetric tridiagonal input is not finite"));
        }
        // The matrix is symmetric, so its rows are its columns.
        let mut reflections = into_row_major(a);
        let (mut diagonal, mut beside) = (vec![0.0; n], vec![0.0; n - 1]);
        let mut scales = vec![0.0; n - 1];
        let mut info = 0i32;
        let mut reduce = |work: &mut [f64], length: i32| unsafe {
            lapack::dsytrd(
                b'L',
                order,
                &mut reflections,
                order,
                &mut diagonal,
                &mut beside,
                &mut scales,
                work,
                length,
                &mut info,
            );
        };
        let mut best = [0.0];
        reduce(&mut best, -1);
        let length = best[0].max(1.0) as i32;
        reduce(&mut vec![0.0; length as usize], length);
        if info != 0 {
            return Err(SiError::runtime(format!("dsytrd info {info}")));
        }
        Ok(Self {
            n,
            reflections,
            scales,
            diagonal,
            beside,
        })
    }

    fn turned(&self, transposed: u8, vector: &[f64]) -> Result<Vec<f64>, SiError> {
        if vector.len() != self.n {
            return Err(SiError::value("symmetric tridiagonal vector length"));
        }
        let (order, mut turned, mut info) = (self.n as i32, vector.to_vec(), 0i32);
        let mut work = [0.0];
        unsafe {
            lapack::dormtr(
                b'L',
                b'L',
                transposed,
                order,
                1,
                &self.reflections,
                order,
                &self.scales,
                &mut turned,
                order,
                &mut work,
                1,
                &mut info,
            );
        }
        if info != 0 {
            return Err(SiError::runtime(format!("dormtr info {info}")));
        }
        Ok(turned)
    }

    /// `Q^T x`.
    pub(crate) fn inward(&self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        self.turned(b'T', x)
    }

    /// `Q x`.
    pub(crate) fn outward(&self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        self.turned(b'N', x)
    }

    /// The smallest and the largest absolute eigenvalue.
    pub(crate) fn extremes(&self) -> Result<[f64; 2], SiError> {
        let (mut values, mut beside) = (self.diagonal.clone(), self.beside.clone());
        let mut info = 0i32;
        unsafe {
            lapack::dsterf(self.n as i32, &mut values, &mut beside, &mut info);
        }
        if info != 0 {
            return Err(SiError::runtime(format!("dsterf info {info}")));
        }
        let sizes = values.iter().map(|value| value.abs());
        Ok(sizes.fold([f64::INFINITY, 0.0], |[low, high], size| {
            [low.min(size), high.max(size)]
        }))
    }

    /// `T x`.
    pub(crate) fn times(&self, x: &[f64]) -> Vec<f64> {
        let mut product: Vec<f64> = self.diagonal.iter().zip(x).map(|(d, x)| d * x).collect();
        for (k, value) in self.beside.iter().enumerate() {
            product[k] += value * x[k + 1];
            product[k + 1] += value * x[k];
        }
        product
    }

    /// `(T - i shift)^-1 x`, by elimination with row interchanges.
    pub(crate) fn resolvent(&self, shift: f64, x: &[f64]) -> Vec<c64> {
        let n = self.n;
        let zero = c64::new(0.0, 0.0);
        let mut solved: Vec<c64> = x.iter().map(|&value| c64::new(value, 0.0)).collect();
        // Rows of the upper triangle: the diagonal and the two entries to its right.
        let mut upper = vec![[zero; 3]; n];
        let entry = |k: usize| {
            self.beside
                .get(k)
                .map_or(zero, |&value| c64::new(value, 0.0))
        };
        let mut row = [c64::new(self.diagonal[0], -shift), entry(0), zero];
        for k in 0..n - 1 {
            let mut below = [
                entry(k),
                c64::new(self.diagonal[k + 1], -shift),
                entry(k + 1),
            ];
            if below[0].norm_sqr() > row[0].norm_sqr() {
                std::mem::swap(&mut row, &mut below);
                solved.swap(k, k + 1);
            }
            let share = below[0] / row[0];
            upper[k] = row;
            row = [below[1] - share * row[1], below[2] - share * row[2], zero];
            let above = solved[k];
            solved[k + 1] -= share * above;
        }
        upper[n - 1] = row;
        for k in (0..n).rev() {
            let mut rest = solved[k];
            for (value, right) in upper[k][1..].iter().zip(k + 1..n) {
                rest -= *value * solved[right];
            }
            solved[k] = rest / upper[k][0];
        }
        solved
    }
}

/// Cholesky factor `A = L Lᵀ` of a symmetric positive definite matrix.
#[derive(Debug, Clone)]
pub struct SpdFactor {
    n: usize,
    factor: Vec<f64>,
}

impl SpdFactor {
    /// The factor whose row-major lower triangle is `lower`.
    pub(crate) fn from_lower(lower: &[f64], n: usize) -> Self {
        Self {
            n,
            factor: to_col(lower, n, n),
        }
    }

    /// Order of `A`.
    pub fn order(&self) -> usize {
        self.n
    }

    /// `ln det A`, twice the sum of the logarithms of the diagonal of `L`. It is
    /// zero for an empty matrix.
    pub fn log_det(&self) -> f64 {
        let logs: Vec<f64> = (0..self.n)
            .map(|i| ln_certified(self.factor[i * (self.n + 1)]))
            .collect();
        2.0 * rgsafemath_core::repro_sum(&logs)
    }

    /// `‖L‖₁ ‖L‖_∞`, a bound of `‖ |L| |Lᵀ| ‖₂`. The factor, and a solution
    /// computed with it, are exact for a matrix within `γ_{3n+1} |L| |Lᵀ|` of
    /// `A` (Higham, Accuracy and Stability of Numerical Algorithms (2002),
    /// theorem 10.4, doi:10.1137/1.9780898718027).
    pub fn growth(&self) -> f64 {
        let mut rows = vec![0.0; self.n];
        let mut widest = 0.0_f64;
        for column in 0..self.n {
            let mut sum = 0.0;
            for row in column..self.n {
                let entry = self.factor[column * self.n + row].abs();
                sum += entry;
                rows[row] += entry;
            }
            widest = widest.max(sum);
        }
        widest * rows.into_iter().fold(0.0, f64::max)
    }
}

/// Factor a finite symmetric positive-definite matrix once.
///
/// A non-finite entry is a [`SpdRefusal::NonFiniteMatrix`]. LAPACK `dpotrf`
/// returns success on a NaN pivot, so the check is made before the call.
pub fn factor_spd(a: &[f64], n: usize) -> Result<SpdFactor, SpdRefusal> {
    let Some(cells) = n.checked_mul(n) else {
        return Err(SpdRefusal::DimensionOverflow);
    };
    if a.len() != cells {
        return Err(SpdRefusal::MatrixDimension {
            expected: cells,
            found: a.len(),
        });
    }
    if i32::try_from(n).is_err() {
        return Err(SpdRefusal::LapackDimension { dimension: n });
    }
    if a.iter().any(|value| !value.is_finite()) {
        return Err(SpdRefusal::NonFiniteMatrix);
    }
    if n == 0 {
        return Ok(SpdFactor {
            n,
            factor: Vec::new(),
        });
    }
    let mut factor = to_col(a, n, n);
    let mut info = 0;
    unsafe {
        lapack::dpotrf(b'L', n as i32, &mut factor, n as i32, &mut info);
    }
    if info > 0 {
        return Err(SpdRefusal::NotPositiveDefinite {
            leading_minor: info,
        });
    }
    if info < 0 {
        return Err(SpdRefusal::InvalidFactorArgument { argument: -info });
    }
    Ok(SpdFactor { n, factor })
}

/// Solve with a factor returned by [`factor_spd`].
///
/// The owned solution is produced by [`solve_spd_into`].
pub fn solve_spd(factor: &SpdFactor, rhs: &[f64]) -> Result<Vec<f64>, SpdRefusal> {
    if rhs.len() != factor.n {
        return Err(SpdRefusal::RightHandSideDimension {
            expected: factor.n,
            found: rhs.len(),
        });
    }
    if rhs.iter().any(|value| !value.is_finite()) {
        return Err(SpdRefusal::NonFiniteRightHandSide);
    }
    let mut solution = vec![0.0; factor.n];
    solve_spd_into(factor, rhs, &mut solution)?;
    Ok(solution)
}

/// Solve `A x = rhs` into `solution`.
///
/// `rhs` and `solution` both have the factor's dimension. They are either the
/// same buffer or they do not overlap. `dpotrs` overwrites `solution`; this
/// function allocates nothing. A non-finite right-hand side is refused before
/// `solution` is written. `dpotrs` returns success on a NaN right-hand side,
/// so the check is made before the call.
pub fn solve_spd_into(
    factor: &SpdFactor,
    rhs: &[f64],
    solution: &mut [f64],
) -> Result<(), SpdRefusal> {
    if rhs.len() != factor.n {
        return Err(SpdRefusal::RightHandSideDimension {
            expected: factor.n,
            found: rhs.len(),
        });
    }
    if solution.len() != factor.n {
        return Err(SpdRefusal::RightHandSideDimension {
            expected: factor.n,
            found: solution.len(),
        });
    }
    if rhs.iter().any(|value| !value.is_finite()) {
        return Err(SpdRefusal::NonFiniteRightHandSide);
    }
    if factor.n == 0 {
        return Ok(());
    }
    if !std::ptr::eq(rhs.as_ptr(), solution.as_ptr()) {
        solution.copy_from_slice(rhs);
    }
    let mut info = 0;
    unsafe {
        lapack::dpotrs(
            b'L',
            factor.n as i32,
            1,
            &factor.factor,
            factor.n as i32,
            solution,
            factor.n as i32,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SpdRefusal::InvalidSolveArgument {
            argument: info.abs(),
        });
    }
    if solution.iter().any(|value| !value.is_finite()) {
        return Err(SpdRefusal::NonFiniteSolution);
    }
    Ok(())
}

/// `A⁻¹ B` with a factor returned by [`factor_spd`]. `b` and the result are
/// row-major `n × nrhs`.
pub fn solve_spd_columns(
    factor: &SpdFactor,
    b: &[f64],
    nrhs: usize,
) -> Result<Vec<f64>, SpdRefusal> {
    spd_columns(factor, b, nrhs, |n, columns, x| {
        let mut info = 0;
        unsafe {
            lapack::dpotrs(b'L', n, columns, &factor.factor, n, x, n, &mut info);
        }
        info
    })
}

/// `L⁻¹ B` for the factor `A = L Lᵀ` returned by [`factor_spd`], so that
/// `Bᵀ A⁻¹ B` is the Gram matrix of the result. `b` and the result are
/// row-major `n × nrhs`.
pub fn half_solve_spd_columns(
    factor: &SpdFactor,
    b: &[f64],
    nrhs: usize,
) -> Result<Vec<f64>, SpdRefusal> {
    spd_columns(factor, b, nrhs, |n, columns, x| {
        let mut info = 0;
        unsafe {
            lapack::dtrtrs(
                b'L',
                b'N',
                b'N',
                n,
                columns,
                &factor.factor,
                n,
                x,
                n,
                &mut info,
            );
        }
        info
    })
}

/// Checks and storage orders shared by the block solves. `lapack_solve` takes
/// the order, the column count and the column-major right-hand sides, and
/// returns LAPACK's `info`, which is zero on a NaN right-hand side.
fn spd_columns(
    factor: &SpdFactor,
    b: &[f64],
    nrhs: usize,
    lapack_solve: impl FnOnce(i32, i32, &mut [f64]) -> i32,
) -> Result<Vec<f64>, SpdRefusal> {
    let n = factor.n;
    let Some(cells) = n.checked_mul(nrhs) else {
        return Err(SpdRefusal::DimensionOverflow);
    };
    if b.len() != cells {
        return Err(SpdRefusal::RightHandSideDimension {
            expected: cells,
            found: b.len(),
        });
    }
    let Ok(columns) = i32::try_from(nrhs) else {
        return Err(SpdRefusal::LapackDimension { dimension: nrhs });
    };
    if b.iter().any(|value| !value.is_finite()) {
        return Err(SpdRefusal::NonFiniteRightHandSide);
    }
    if cells == 0 {
        return Ok(Vec::new());
    }
    let mut x = to_col(b, n, nrhs);
    let info = lapack_solve(n as i32, columns, &mut x);
    if info != 0 {
        return Err(SpdRefusal::InvalidSolveArgument {
            argument: info.abs(),
        });
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err(SpdRefusal::NonFiniteSolution);
    }
    // Column-major `n × nrhs` is row-major `nrhs × n`.
    Ok(to_col(&x, nrhs, n))
}

/// Cholesky-factor a symmetric row-major matrix. LAPACK `dpotrf` stops at the
/// first pivot that is not positive, so success is the positive-definiteness
/// check in floating point and a failure is an error, never a shifted factor.
///
/// A non-finite matrix is [`SiError::Spd`], not a factor containing NaN.
pub fn factor_positive_definite(a: &[f64], n: usize) -> Result<SpdFactor, SiError> {
    match factor_spd(a, n) {
        Ok(factor) => Ok(factor),
        Err(
            SpdRefusal::MatrixDimension { .. }
            | SpdRefusal::DimensionOverflow
            | SpdRefusal::LapackDimension { .. },
        ) => Err(SiError::value("positive definite factor length")),
        Err(SpdRefusal::NotPositiveDefinite { leading_minor }) => Err(SiError::runtime(format!(
            "dpotrf info {leading_minor}: the matrix is not positive definite"
        ))),
        Err(SpdRefusal::InvalidFactorArgument { argument }) => Err(SiError::runtime(format!(
            "dpotrf info {}: the matrix is not positive definite",
            -argument
        ))),
        Err(other) => Err(SiError::Spd(other)),
    }
}

/// Solve `A x = rhs` with a factor from [`factor_positive_definite`].
///
/// A non-finite right-hand side or solution is [`SiError::Spd`]. `dpotrs`
/// returns success on a NaN right-hand side.
pub fn solve_positive_definite(factor: &SpdFactor, rhs: &[f64]) -> Result<Vec<f64>, SiError> {
    match solve_spd(factor, rhs) {
        Ok(solved) => Ok(solved),
        Err(SpdRefusal::RightHandSideDimension { .. }) => {
            Err(SiError::value("positive definite solve length"))
        }
        Err(SpdRefusal::InvalidSolveArgument { argument }) => {
            Err(SiError::runtime(format!("dpotrs info {argument}")))
        }
        Err(other) => Err(SiError::Spd(other)),
    }
}

/// Signed-log absolute determinant and the count of eigenvalues below `-zero`,
/// from a Bunch-Kaufman `D` built the way `scipy.linalg.ldl(..., lower=True)` builds it.
pub fn ldl_logabs_inertia(a: &[f64], n: usize, zero: f64) -> Result<(f64, usize), SiError> {
    if !zero.is_finite() || zero < 0.0 {
        return Err(SiError::value(
            "ldl inertia zero threshold must be finite and non-negative",
        ));
    }
    if n == 0 {
        return Ok((0.0, 0));
    }
    let Some(cells) = n.checked_mul(n) else {
        return Err(SiError::value("ldl matrix dimension overflows"));
    };
    if a.len() != cells {
        return Err(SiError::value("ldl matrix length is not n * n"));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value("ldl matrix input is not finite"));
    }
    let mut acol = to_col(a, n, n);
    ldl_logabs_from_lower(&mut acol, n, zero)
}

/// [`ldl_logabs_inertia`] for a matrix that is exactly symmetric, factored in
/// the caller's buffer. Row-major and column-major storage coincide for such a
/// matrix, so no copy is made; the buffer holds the factors on return.
pub fn ldl_logabs_inertia_in_place(
    a: &mut [f64],
    n: usize,
    zero: f64,
) -> Result<(f64, usize), SiError> {
    if !zero.is_finite() || zero < 0.0 {
        return Err(SiError::value(
            "ldl inertia zero threshold must be finite and non-negative",
        ));
    }
    if n == 0 {
        return Ok((0.0, 0));
    }
    if n.checked_mul(n) != Some(a.len()) {
        return Err(SiError::value("ldl matrix length is not n * n"));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value("ldl matrix input is not finite"));
    }
    ldl_logabs_from_lower(a, n, zero)
}

/// Factor the lower triangle of a column-major matrix and read `ln|det|` and
/// the negative count from the Bunch-Kaufman `D`.
fn ldl_logabs_from_lower(acol: &mut [f64], n: usize, zero: f64) -> Result<(f64, usize), SiError> {
    let mut ipiv = vec![0i32; n];
    let mut work = [0.0];
    let mut info = 0i32;
    // A workspace query reads the order only and leaves the matrix alone.
    unsafe {
        lapack::dsytrf(
            b'L', n as i32, acol, n as i32, &mut ipiv, &mut work, -1, &mut info,
        );
    }
    let lwork = work[0] as i32;
    let mut work = vec![0.0; lwork.max(1) as usize];
    info = 0;
    unsafe {
        lapack::dsytrf(
            b'L', n as i32, acol, n as i32, &mut ipiv, &mut work, lwork, &mut info,
        );
    }
    if info < 0 {
        return Err(SiError::runtime(format!("dsytrf info {info}")));
    }
    // Diagonal and subdiagonal of D, in the LAPACK pivot order.
    let mut diag = vec![0.0; n];
    let mut sub = vec![0.0; n];
    for i in 0..n {
        diag[i] = acol[i * n + i];
    }
    // pivots: 1 for a 1x1, 2 at the first index of a 2x2, 0 on the second.
    let mut pivots = vec![0i32; n];
    let mut i = 0usize;
    while i < n {
        let cur = ipiv[i];
        if cur > 0 {
            pivots[i] = 1;
            i += 1;
        } else if i + 1 < n && cur < 0 && cur == ipiv[i + 1] {
            pivots[i] = 2;
            // off-diagonal stored at A[i+1, i] in column-major lower: index i*n + (i+1)
            let off = acol[i * n + (i + 1)];
            sub[i + 1] = off;
            i += 2;
        } else {
            return Err(SiError::runtime(
                "dsytrf ipiv could not be read as a Bunch-Kaufman pivot",
            ));
        }
    }
    let mut acc = 0.0;
    let mut n_neg = 0usize;
    i = 0;
    while i < n {
        if i + 1 < n && sub[i + 1] != 0.0 {
            let a00 = diag[i];
            let a11 = diag[i + 1];
            let a01 = sub[i + 1];
            let det = a00 * a11 - a01 * a01;
            acc += ln_certified(det.abs());
            let tr = a00 + a11;
            let disc = (tr * tr - 4.0 * det).max(0.0).sqrt();
            let e1 = 0.5 * (tr - disc);
            let e2 = 0.5 * (tr + disc);
            if e1 < -zero {
                n_neg += 1;
            }
            if e2 < -zero {
                n_neg += 1;
            }
            i += 2;
        } else {
            let val = diag[i];
            acc += ln_certified(val.abs());
            if val < -zero {
                n_neg += 1;
            }
            i += 1;
        }
    }
    if !acc.is_finite() {
        return Err(SiError::runtime("ldl log-determinant is not finite"));
    }
    Ok((acc, n_neg))
}

/// log|det'| and exact kept inertia after removing the `n_remove`
/// eigenvalues nearest zero.
///
/// A kept eigenvalue at or inside `n ε max|Aᵢⱼ|` — the symmetric
/// eigensolver's backward roundoff — has no sign. That pivot is refused
/// as [`SiError::UnresolvedMorse`]. A zero or subnormal kept factor is
/// still [`SiError::SingularDeterminant`].
pub fn primed_logabs(
    a: &[f64],
    n: usize,
    n_remove: usize,
) -> Result<(f64, usize, Vec<f64>), SiError> {
    let primed = primed_determinant(a, n, n_remove, 0.0)?;
    Ok((primed.log_abs, primed.negative, primed.removed))
}

/// `ln|det|` of a symmetric matrix without the eigenvalues nearest zero.
pub struct PrimedDeterminant {
    pub log_abs: f64,
    pub negative: usize,
    /// The eigenvalues that were left out.
    pub removed: Vec<f64>,
    /// Bound on the error of `log_abs`.
    pub rounding: f64,
}

/// [`primed_logabs`] with a bound on its error, for a matrix whose entries are
/// already off by an error matrix of spectral norm `input`.
///
/// No eigenvalue moves by more than the sum of that norm and of the backward
/// error of the solver (Weyl), and `|ln(1 + x)| <= -ln(1 - |x|)`.
pub fn primed_determinant(
    a: &[f64],
    n: usize,
    n_remove: usize,
    input: f64,
) -> Result<PrimedDeterminant, SiError> {
    let evals = eigvalsh(a, n)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| evals[i].abs().total_cmp(&evals[j].abs()));
    let k = n_remove.min(n);
    let mut dropped = Vec::with_capacity(k);
    let mut drop = vec![false; n];
    for &idx in order.iter().take(k) {
        drop[idx] = true;
        dropped.push(evals[idx]);
    }
    let mut scale = 0.0_f64;
    for value in a {
        scale = scale.max(value.abs());
    }
    let margin = rgsaddle::eigensolve::relative_zero_tolerance(scale, n) + input;
    let mut logabs = 0.0_f64;
    let mut rounding = 0.0;
    let mut n_neg = 0usize;
    let mut unresolved = 0usize;
    let mut smallest_abs = f64::INFINITY;
    for i in 0..n {
        if drop[i] {
            continue;
        }
        let value = evals[i];
        let magnitude = value.abs();
        if !magnitude.is_normal() {
            return Err(SiError::SingularDeterminant { factor: value });
        }
        if magnitude <= margin {
            unresolved += 1;
            smallest_abs = smallest_abs.min(magnitude);
            continue;
        }
        let term = ln_certified(magnitude);
        logabs += term;
        // One unit for the logarithm and half a unit for the sum.
        rounding += 0.5 * EPS * (2.0 * term.abs() + logabs.abs())
            + neg_ln_one_minus_up(div_up(margin, magnitude));
        if value < 0.0 {
            n_neg += 1;
        }
    }
    if unresolved > 0 {
        return Err(SiError::unresolved_morse(
            n_neg,
            unresolved,
            margin,
            smallest_abs,
        ));
    }
    Ok(PrimedDeterminant {
        log_abs: logabs,
        negative: n_neg,
        removed: dropped,
        rounding,
    })
}

/// log|det| from a dense LU via `rgsaddle::eigensolve::dense_logabsdet`.
pub fn lu_logabs(a: &[f64], n: usize) -> Result<f64, SiError> {
    if n == 0 {
        return Ok(0.0);
    }
    let Some(cells) = n.checked_mul(n) else {
        return Err(SiError::value("dense logabsdet dimension overflows"));
    };
    if a.len() != cells {
        return Err(SiError::value("dense logabsdet matrix length is not n * n"));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value("dense logabsdet input is not finite"));
    }
    let view = ndarray::ArrayView2::from_shape((n, n), a)
        .map_err(|_| SiError::value("dense logabsdet matrix length is not n * n"))?;
    rgsaddle::eigensolve::dense_logabsdet(view)
        .map_err(|err| SiError::runtime(format!("dense logabsdet: {err}")))
}

/// log|det⁺(H)| from
/// `|det([[H, V],[Vᵀ, 0]])| = det(VᵀV) |det⁺(H)|`.
///
/// `v` is the analytic kernel vector, any nonzero scale. The identity is
/// algebraic, so the border is factored as it stands. Bunch-Kaufman supplies
/// both the determinant and inertia without selecting or cutting a singular
/// value.
///
/// The orbit solver eliminates the same matrix in a band, and its tests compare
/// against this dense factorization.
pub fn bordered_primed_logabs(
    h: &[f64],
    n: usize,
    v: &[f64],
    rank: usize,
) -> Result<(f64, usize), SiError> {
    if rank == 0 || v.len() != n * rank || h.len() != n * n {
        return Err(SiError::value("bordered kernel length"));
    }
    let mut gram = vec![0.0; rank * rank];
    for left in 0..rank {
        for right in 0..rank {
            for row in 0..n {
                gram[left * rank + right] += v[row * rank + left] * v[row * rank + right];
            }
        }
    }
    let gram_logabs = lu_logabs(&gram, rank)?;
    if !gram_logabs.is_finite() {
        return Err(SiError::value("analytic kernel Gram determinant vanished"));
    }
    let m = n + rank;
    let mut bordered = vec![0.0; m * m];
    for i in 0..n {
        for j in 0..n {
            bordered[i * m + j] = h[i * n + j];
        }
        for mode in 0..rank {
            let value = v[i * rank + mode];
            bordered[i * m + n + mode] = value;
            bordered[(n + mode) * m + i] = value;
        }
    }
    let (bordered_logabs, bordered_negative) = ldl_logabs_inertia(&bordered, m, 0.0)?;
    let logabs = bordered_logabs - gram_logabs;
    if bordered_negative < rank {
        return Err(SiError::runtime(
            "an analytic kernel border has no negative partner",
        ));
    }
    Ok((logabs, bordered_negative - rank))
}

/// `log det(H+αI) − Σ log|λᵢ+α|` over the listed eigenvalues.
///
/// α stays finite. The difference is the log-absolute product of
/// `(λ+α)` on the complementary eigenvalues, with the listed modes
/// cancelled exactly.
pub fn cancelled_shift_logdet(
    eigenvalues: &[f64],
    removed: &[f64],
    alpha: f64,
) -> Result<f64, SiError> {
    if !alpha.is_finite() || alpha == 0.0 {
        return Err(SiError::value("shift must be a finite nonzero scale"));
    }
    let mut acc = 0.0;
    for lambda in eigenvalues {
        let shifted = lambda + alpha;
        if shifted == 0.0 {
            return Err(SiError::value("shift landed on an eigenvalue"));
        }
        acc += ln_certified(shifted.abs());
    }
    for lambda in removed {
        let shifted = lambda + alpha;
        if shifted == 0.0 {
            return Err(SiError::value("shift landed on a removed eigenvalue"));
        }
        acc -= ln_certified(shifted.abs());
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tridiagonal_form_has_the_solutions_with_every_shift() {
        // One, two and nine rows. The last matrix has the eigenvalue zero.
        for n in [1, 2, 9] {
            let factor = |i: usize, k: usize| (1.7 * i as f64 + 0.9 * (k * k) as f64).sin();
            let a = ndarray::Array2::from_shape_fn((n, n), |(i, j)| {
                let sign = |k: usize| if k % 2 == 0 { 1.0 } else { -0.5 };
                (0..n.min(8))
                    .map(|k| sign(k) * factor(i, k) * factor(j, k))
                    .sum::<f64>()
            });
            let form = Tridiagonal::new(a.clone()).unwrap();
            let x: Vec<f64> = (0..n).map(|i| (0.4 + i as f64).cos()).collect();
            let inward = form.inward(&x).unwrap();
            let close = |a: &[f64], b: &[f64]| {
                assert!(
                    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-11),
                    "{a:?} {b:?}"
                );
            };
            close(&form.outward(&inward).unwrap(), &x);
            let product = form.outward(&form.times(&inward)).unwrap();
            close(&product, &a.dot(&ndarray::arr1(&x)).to_vec());
            let values = eigvalsh(&into_row_major(a.clone()), n).unwrap();
            let sizes = values.iter().map(|value| value.abs());
            let [low, high] = form.extremes().unwrap();
            assert!((low - sizes.clone().fold(f64::MAX, f64::min)).abs() < 1e-13);
            assert!((high - sizes.fold(0.0, f64::max)).abs() < 1e-13);
            for shift in [0.3, 1e-3] {
                // `(A - i s) (u + i v) = x`.
                let solved = form.resolvent(shift, &inward);
                let part = |of: fn(&c64) -> f64| {
                    let along: Vec<f64> = solved.iter().map(of).collect();
                    ndarray::Array1::from(form.outward(&along).unwrap())
                };
                let (u, v) = (part(|value| value.re), part(|value| value.im));
                close(&(a.dot(&u) + &v * shift).to_vec(), &x);
                close(&(a.dot(&v) - &u * shift).to_vec(), &vec![0.0; n]);
            }
        }
    }

    #[test]
    fn a_determinant_bar_is_not_below_the_logarithm_it_bounds() {
        // A unit eigenvalue has no logarithm, so only the bound itself is left.
        let shift = 1.017e-6;
        let bar = primed_determinant(&[1.0], 1, 0, shift - EPS)
            .unwrap()
            .rounding;
        // The smallest binary64 at or above `-ln(1 - shift)`, from mpmath.
        let exact = 1.017_000_517_144_850_7e-6;
        assert!(bar >= exact, "{bar:e} is below {exact:e}");
        assert!(bar <= exact * (1.0 + 2e-15), "{bar:e}");
    }

    #[test]
    fn a_compression_is_the_product_with_the_projection_on_both_sides() {
        let n = 9;
        let a: Vec<f64> = (0..n * n)
            .map(|at| {
                let (i, j) = (at / n, at % n);
                1.0 / (1 + i + j) as f64 - ((i * j) % 5) as f64
            })
            .collect();
        // Two orthonormal columns: a plane rotation of two unit vectors, and a
        // unit vector with more than one entry beside them.
        let mut first = vec![0.0; n];
        (first[1], first[4]) = (0.6, 0.8);
        let mut second = vec![0.0; n];
        (second[0], second[7]) = (-0.8, 0.6);
        assert_eq!(compress_symmetric(&a, n, &[]), a);
        for basis in [vec![first.clone()], vec![first, second]] {
            let mut projection = vec![0.0; n * n];
            for i in 0..n {
                projection[i * (n + 1)] = 1.0;
                for j in 0..n {
                    for q in &basis {
                        projection[i * n + j] -= q[i] * q[j];
                    }
                }
            }
            let product = |left: &[f64], right: &[f64]| -> Vec<f64> {
                (0..n * n)
                    .map(|at| {
                        (0..n)
                            .map(|k| left[at / n * n + k] * right[k * n + at % n])
                            .sum()
                    })
                    .collect()
            };
            let expected = product(&product(&projection, &a), &projection);
            let found = compress_symmetric(&a, n, &basis);
            for (at, (found, expected)) in found.iter().zip(&expected).enumerate() {
                assert!(
                    (found - expected).abs() <= 1e-14,
                    "{at}: {found} {expected}"
                );
            }
        }
        assert!(compress_symmetric(&[], 0, &[Vec::new()]).is_empty());
    }

    #[test]
    fn positive_definite_factor_solves_and_refuses_the_indefinite() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let factor = factor_positive_definite(&a, 3).unwrap();
        let x = solve_positive_definite(&factor, &[1.0, 2.0, 3.0]).unwrap();
        for (i, b) in [1.0, 2.0, 3.0].iter().enumerate() {
            let ax: f64 = (0..3).map(|j| a[i * 3 + j] * x[j]).sum();
            assert!((ax - b).abs() < 1e-14);
        }
        assert!(matches!(
            factor_positive_definite(&[1.0, 2.0, 2.0, 1.0], 2),
            Err(SiError::Runtime(_))
        ));
        assert!(matches!(
            factor_positive_definite(&[1.0, 0.0, 0.0, 0.0], 2),
            Err(SiError::Runtime(_))
        ));
        assert!(matches!(
            factor_positive_definite(&a, 2),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            factor_positive_definite(&[], usize::MAX),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            solve_positive_definite(&factor, &[1.0]),
            Err(SiError::Value(_))
        ));
    }

    /// `dpotrf` and `dpotrs` return info 0 on NaN, so a missing check would
    /// hand back an `Ok` factor or solution.
    #[test]
    fn cholesky_refuses_a_non_finite_matrix_and_right_hand_side() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let factored = factor_positive_definite(&[bad], 1);
            assert!(
                matches!(factored, Err(SiError::Spd(SpdRefusal::NonFiniteMatrix))),
                "non-finite Cholesky was not a typed refusal"
            );
        }
        let factor = factor_positive_definite(&[4.0], 1).expect("finite factor");
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let solved = solve_positive_definite(&factor, &[bad]);
            assert!(
                matches!(
                    solved,
                    Err(SiError::Spd(SpdRefusal::NonFiniteRightHandSide))
                ),
                "non-finite solve was not a typed refusal"
            );
        }
        assert!(matches!(
            factor_spd(&[1.0], 2),
            Err(SpdRefusal::MatrixDimension {
                expected: 4,
                found: 1
            })
        ));
        assert!(matches!(
            factor_spd(&[-1.0], 1),
            Err(SpdRefusal::NotPositiveDefinite { leading_minor: 1 })
        ));
        let typed = factor_spd(&[2.0], 1).expect("1x1 factor");
        assert!(matches!(
            solve_spd(&typed, &[]),
            Err(SpdRefusal::RightHandSideDimension {
                expected: 1,
                found: 0
            })
        ));
        let mut untouched = [9.0];
        assert!(matches!(
            solve_spd_into(&typed, &[f64::NAN], &mut untouched),
            Err(SpdRefusal::NonFiniteRightHandSide)
        ));
        assert_eq!(untouched, [9.0]);
        assert!(matches!(
            solve_spd_into(&typed, &[1.0], &mut []),
            Err(SpdRefusal::RightHandSideDimension {
                expected: 1,
                found: 0
            })
        ));
    }

    #[test]
    fn solve_spd_into_matches_the_owned_solve_bit_for_bit() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let factor = factor_spd(&a, 3).expect("finite factor");
        let rhs = [1.0, -2.0, 0.5];
        let owned = solve_spd(&factor, &rhs).expect("owned solve");
        let mut into = [f64::NAN; 3];
        solve_spd_into(&factor, &rhs, &mut into).expect("in-place solve");
        assert_eq!(into.as_slice(), owned.as_slice());
    }

    #[test]
    fn a_cholesky_factor_gives_the_determinant_and_the_block_solves() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let factor = factor_spd(&a, 3).expect("finite factor");
        // 4 (6 − 0.04) − 1 (2 − 0.1) + 0.5 (0.2 − 1.5) = 21.29.
        assert!((factor.log_det() - 21.29_f64.ln()).abs() < 1e-15);
        let b = [1.0, 0.0, -2.0, 3.0, 0.5, 1.0];
        let x = solve_spd_columns(&factor, &b, 2).expect("block solve");
        for column in 0..2 {
            let rhs: Vec<f64> = (0..3).map(|row| b[row * 2 + column]).collect();
            let single = solve_spd(&factor, &rhs).expect("single solve");
            for row in 0..3 {
                assert!((x[row * 2 + column] - single[row]).abs() < 1e-15);
            }
        }
        let half = half_solve_spd_columns(&factor, &b, 2).expect("half solve");
        for i in 0..2 {
            for j in 0..2 {
                let gram: f64 = (0..3).map(|k| half[k * 2 + i] * half[k * 2 + j]).sum();
                let form: f64 = (0..3).map(|k| b[k * 2 + i] * x[k * 2 + j]).sum();
                assert!((gram - form).abs() < 1e-14, "{gram} {form}");
            }
        }
        // ‖|L||Lᵀ|‖₂ lies between ‖A‖₂ and its bound.
        let largest = eigvalsh(&a, 3).expect("eigenvalues")[2];
        assert!(factor.growth() >= largest && factor.growth() < 2.0 * largest);
        assert!(matches!(
            solve_spd_columns(&factor, &b, 3),
            Err(SpdRefusal::RightHandSideDimension {
                expected: 9,
                found: 6
            })
        ));
        assert!(matches!(
            half_solve_spd_columns(&factor, &[f64::NAN; 3], 1),
            Err(SpdRefusal::NonFiniteRightHandSide)
        ));
        assert!(matches!(
            solve_spd_columns(&factor, &[], usize::MAX),
            Err(SpdRefusal::DimensionOverflow)
        ));
        assert_eq!(solve_spd_columns(&factor, &[], 0), Ok(Vec::new()));
        let empty = factor_spd(&[], 0).expect("empty factor");
        assert_eq!((empty.log_det(), empty.growth()), (0.0, 0.0));
    }

    #[test]
    fn dense_solve_solves_and_refuses_malformed_input() {
        let a = [2.0, 1.0, 1.0, 3.0];
        let x = solve(&a, 2, &[3.0, 5.0]).unwrap();
        assert!((x[0] - 0.8).abs() < 1e-14 && (x[1] - 1.4).abs() < 1e-14);
        assert!(matches!(solve(&a, 2, &[3.0]), Err(SiError::Value(_))));
        assert!(matches!(
            solve(&a, 2, &[3.0, 5.0, 7.0]),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            solve(&a[..3], 2, &[3.0, 5.0]),
            Err(SiError::Value(_))
        ));
        assert!(matches!(solve(&a, 1, &[3.0]), Err(SiError::Value(_))));
        assert!(matches!(solve(&a, 0, &[1.0]), Err(SiError::Value(_))));
        assert!(matches!(
            solve(&[], usize::MAX, &[]),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            solve(&[f64::NAN, 0.0, 0.0, 1.0], 2, &[1.0, 1.0]),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            solve(&a, 2, &[f64::INFINITY, 1.0]),
            Err(SiError::Value(_))
        ));
        assert_eq!(solve(&[], 0, &[]).unwrap(), Vec::<f64>::new());
    }

    #[test]
    fn dense_solve_refuses_a_solution_that_overflows() {
        assert!(matches!(
            solve(&[1e-300], 1, &[1e300]),
            Err(SiError::Runtime(_))
        ));
        let a = [1.0, 1.0, 1.0, 0.0, 1e-300, 0.0, 0.0, 0.0, 1e-300];
        assert!(matches!(
            solve(&a, 3, &[0.0, 1e300, -1e300]),
            Err(SiError::Runtime(_))
        ));
    }

    #[test]
    fn ldl_matches_scipy_sample() {
        let a = [
            0.345584192064786,
            0.1423324540704366,
            -0.2030085054091399,
            -1.0425328469806014,
            -0.9029033061464253,
            1.2821066637075298,
            0.1423324540704366,
            0.5811181041963531,
            0.10083122409651148,
            0.018470128018327647,
            -0.9302955023259379,
            -0.2826538880399172,
            -0.2030085054091399,
            0.10083122409651148,
            -0.48211931267997826,
            0.3034941965764855,
            -0.06752499228675148,
            -0.33503087904604334,
            -1.0425328469806014,
            0.018470128018327647,
            0.3034941965764855,
            -0.2756029052993704,
            0.4359367014109269,
            1.5247479613990622,
            -0.9029033061464253,
            -0.9302955023259379,
            -0.06752499228675148,
            0.4359367014109269,
            0.2136429974986111,
            0.43201246361220524,
            1.2821066637075298,
            -0.2826538880399172,
            -0.33503087904604334,
            1.5247479613990622,
            0.43201246361220524,
            0.6630633723762617,
        ];
        let (logabs, nneg) = ldl_logabs_inertia(&a, 6, 1e-12).unwrap();
        assert!((logabs - 1.2126869783615308).abs() < 1e-12);
        assert_eq!(nneg, 3);
        let ev = eigvalsh(&a, 6).unwrap();
        let expect = [
            -2.4692589903153084,
            -0.8766794054298769,
            -0.48520245154238983,
            0.7590127132440389,
            1.9128913954165334,
            2.2049231867836654,
        ];
        for (g, e) in ev.iter().zip(expect) {
            assert!((g - e).abs() < 1e-10, "{g} vs {e}");
        }
    }

    #[test]
    fn svd_rank_matches_numpy() {
        let b = [1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 1.0, 1.0];
        let s = svd_values(&b, 3, 3).unwrap();
        let thresh = s[0] * 3.0 * EPS;
        let rank = s.iter().take_while(|v| **v > thresh).count();
        assert_eq!(rank, 2);
    }

    #[test]
    fn thin_svd_residual_accepts_a_diagonal() {
        let a = [4.0, 0.0, 0.0, 0.0, 3.0, 0.0];
        let (_u, s) = svd_thin(&a, 2, 3).unwrap();
        assert_eq!(s.len(), 2);
        let gap = (s[0] - 4.0).abs() + (s[1] - 3.0).abs();
        let bar = 2.0 * (2.0 + 3.0) * EPS * 4.0;
        assert!(gap <= bar, "{s:?} gap {gap} bar {bar}");
    }

    /// 48×48 block monodromy at the ammonia-borane 200 K period.
    ///
    /// Develop's `svd_thin` (`dgesdd`, `jobz = 'S'`) returns info 0 and
    /// ln|det| 409.52103087084896 on both reference LAPACK 3.12.0 and
    /// OpenBLAS 0.3.26. `dgesvd` and `dgesdd` with `jobz = 'N'` agree with
    /// each other (354.04332331677773 on netlib BLAS, 354.05157901558619
    /// on OpenBLAS). The values path has to follow that agreement.
    #[test]
    fn graded_block_monodromy_values_match_bidiagonal_qr() {
        let n = 48usize;
        let modes = 24usize;
        let mut w = [0.0; 24];
        for i in 0..17 {
            w[i] = 0.002 + 0.001 * (i as f64);
        }
        w[17] = 0.016;
        w[18] = 0.018;
        w[19] = 0.020;
        w[20] = 0.022;
        w[21] = 1e-8;
        w[22] = 1e-8;
        w[23] = 6.3567159141533335e-3;
        let beta = 1.0 / (3.1668152e-6 * 200.0);
        let mut a = vec![0.0; n * n];
        for k in 0..modes {
            let bw = beta * w[k];
            let c = bw.cosh();
            let s = bw.sinh();
            let i = 2 * k;
            a[i * n + i] = c - 1.0;
            a[i * n + (i + 1)] = s / w[k];
            a[(i + 1) * n + i] = w[k] * s;
            a[(i + 1) * n + (i + 1)] = c - 1.0;
        }
        let values = svd_values(&a, n, n).unwrap();
        let qr = bidiagonal_qr_values(&a, n, n).unwrap();
        assert_eq!(values.len(), n);
        assert_eq!(qr.len(), n);
        let mut ln_values = 0.0;
        let mut ln_qr = 0.0;
        for (left, right) in values.iter().zip(qr.iter()) {
            assert!(left.is_finite() && *left > 0.0, "{left}");
            assert!(right.is_finite() && *right > 0.0, "{right}");
            ln_values += left.ln();
            ln_qr += right.ln();
        }
        let gap = (ln_values - ln_qr).abs();
        // One relative ulp per row of the bidiagonal reduction, summed
        // over the n singular values.
        let bar = (n as f64) * (n as f64) * EPS;
        assert!(
            gap <= bar,
            "values {ln_values:.16e} qr {ln_qr:.16e} gap {gap:.3e} bar {bar:.3e}"
        );
    }

    fn bidiagonal_qr_values(a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, SiError> {
        let k = m.min(n);
        let mut acol = to_col(a, m, n);
        let mut s = vec![0.0; k];
        let mut u = [0.0];
        let mut vt = [0.0];
        let mut work = [0.0];
        let mut info = 0i32;
        unsafe {
            lapack::dgesvd(
                b'N', b'N', m as i32, n as i32, &mut acol, m as i32, &mut s, &mut u, 1, &mut vt, 1,
                &mut work, -1, &mut info,
            );
        }
        if info != 0 {
            return Err(SiError::runtime(format!("dgesvd info {info}")));
        }
        let lwork = lapack_lwork(work[0])?;
        acol = to_col(a, m, n);
        let mut work = vec![0.0; lwork as usize];
        info = 0;
        unsafe {
            lapack::dgesvd(
                b'N', b'N', m as i32, n as i32, &mut acol, m as i32, &mut s, &mut u, 1, &mut vt, 1,
                &mut work, lwork, &mut info,
            );
        }
        if info != 0 {
            return Err(SiError::runtime(format!("dgesvd info {info}")));
        }
        Ok(s)
    }

    #[test]
    fn bordered_kernel_is_the_nonzero_product() {
        let h = [4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0];
        let v = [0.0, 3.0, 0.0];
        let (got, negative) = bordered_primed_logabs(&h, 3, &v, 1).unwrap();
        let expect = 36.0_f64.ln();
        let bound = f64::EPSILON * expect.abs().max(1.0) * (h.len() as f64);
        assert!((got - expect).abs() <= bound, "{got} vs {expect}");
        assert_eq!(negative, 0);
    }

    #[test]
    fn primed_logabs_refuses_zero_and_subnormal_kept_factors() {
        for factor in [0.0, f64::MIN_POSITIVE / 2.0] {
            let matrix = [1.0, 0.0, 0.0, factor];
            assert!(matches!(
                primed_logabs(&matrix, 2, 0),
                Err(SiError::SingularDeterminant { factor: found })
                    if !found.is_normal()
            ));
        }
    }

    #[test]
    fn primed_logabs_refuses_a_kept_pivot_inside_the_roundoff_band() {
        let n = 2usize;
        // Opposite signs of one ulp on a unit matrix. A raw `< 0` test
        // reports index 1 for the negative pivot and index 0 for the
        // positive one; both sit inside `n ε max|Aᵢⱼ|`.
        let scale = 1.0_f64;
        let margin = rgsaddle::eigensolve::relative_zero_tolerance(scale, n);
        let noise = 1.0e-16_f64;
        assert!(noise.is_normal() && noise <= margin);
        for pivot in [-noise, noise] {
            let matrix = [scale, 0.0, 0.0, pivot];
            match primed_logabs(&matrix, n, 0) {
                Err(SiError::UnresolvedMorse {
                    certified_negative,
                    unresolved,
                    tolerance,
                    smallest_abs,
                }) => {
                    assert_eq!(certified_negative, 0);
                    assert_eq!(unresolved, 1);
                    assert_eq!(tolerance, margin);
                    assert!(smallest_abs.is_normal() && smallest_abs <= tolerance);
                }
                other => panic!("pivot {pivot} was signed instead of refused: {other:?}"),
            }
        }
        // The same absolute pivot on a 1e20 diagonal is still inside the
        // scaled band, so the guard is not a fixed floor.
        let huge = 1.0e20_f64;
        let huge_margin = rgsaddle::eigensolve::relative_zero_tolerance(huge, n);
        let huge_noise = 2.0e4_f64;
        assert!(huge_noise > 1.0e-12 && huge_noise <= huge_margin);
        let graded = [huge, 0.0, 0.0, -huge_noise];
        match primed_logabs(&graded, n, 0) {
            Err(SiError::UnresolvedMorse {
                tolerance,
                smallest_abs,
                unresolved,
                ..
            }) => {
                assert_eq!(unresolved, 1);
                assert_eq!(tolerance, huge_margin);
                assert!(smallest_abs.is_normal() && smallest_abs <= tolerance);
            }
            other => panic!("graded pivot was signed instead of refused: {other:?}"),
        }
        let resolved = [scale, 0.0, 0.0, -scale];
        let (_logabs, negative, dropped) =
            primed_logabs(&resolved, n, 0).expect("a pivot outside the band keeps its sign");
        assert!(dropped.is_empty());
        assert_eq!(negative, 1);
        let removed = [scale, 0.0, 0.0, -noise];
        let (_logabs, negative, dropped) =
            primed_logabs(&removed, n, 1).expect("a dropped near-zero pivot is not a kept sign");
        assert_eq!(negative, 0);
        assert_eq!(dropped.len(), 1);
    }

    #[test]
    fn cancelled_shift_drops_the_listed_modes_at_finite_alpha() {
        let eigenvalues = [4.0, 0.0, 9.0];
        let alpha = eigenvalues[0];
        let got = cancelled_shift_logdet(&eigenvalues, &[0.0], alpha).unwrap();
        let expect = (4.0 + alpha).abs().ln() + (9.0 + alpha).abs().ln();
        let bound = f64::EPSILON * expect.abs().max(1.0) * (eigenvalues.len() as f64);
        assert!((got - expect).abs() <= bound, "{got} vs {expect}");
        assert!(alpha.abs() > 0.0);
    }

    #[test]
    fn the_in_place_factorization_matches_the_copying_one() {
        let n = 40usize;
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let value = if i == j {
                    if i < 2 {
                        -1.5 - i as f64
                    } else {
                        1.0 + i as f64
                    }
                } else {
                    0.3 * next()
                };
                h[i * n + j] = value;
                h[j * n + i] = value;
            }
        }
        let (copied_log, copied_neg) = ldl_logabs_inertia(&h, n, 0.0).unwrap();
        let mut work = h.clone();
        let (log, neg) = ldl_logabs_inertia_in_place(&mut work, n, 0.0).unwrap();
        assert_eq!(neg, copied_neg);
        assert_eq!(log.to_bits(), copied_log.to_bits());
    }

    #[test]
    fn ldl_logabs_inertia_rejects_nan_and_infinite_inputs() {
        let nan_mat = [1.0, f64::NAN, f64::NAN, 2.0];
        assert!(matches!(
            ldl_logabs_inertia(&nan_mat, 2, 1e-12),
            Err(SiError::Value(_))
        ));
        let inf_mat = [f64::INFINITY, 0.0, 0.0, 2.0];
        assert!(matches!(
            ldl_logabs_inertia(&inf_mat, 2, 1e-12),
            Err(SiError::Value(_))
        ));
        let good = [2.0, 0.0, 0.0, 3.0];
        assert!(matches!(
            ldl_logabs_inertia(&good, 2, f64::NAN),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            ldl_logabs_inertia(&good, 2, -1.0),
            Err(SiError::Value(_))
        ));
    }

    #[test]
    fn n_ge_32_solvers_and_eigh_match_analytic_closed_form_oracles() {
        // 1. Kac-Murdock-Szego Toeplitz matrix A_{ij} = rho^{|i-j|} for n = 40 (>= 32):
        //    Closed-form det(A) = (1 - rho^2)^{n - 1}.
        let n = 40usize;
        let rho = 0.5_f64;
        let mut kms = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                kms[i * n + j] = rho.powi(i.abs_diff(j) as i32);
            }
        }
        let expected_logdet = ((n - 1) as f64) * (1.0 - rho * rho).ln();
        let got_lu = lu_logabs(&kms, n).expect("lu_logabs n=40");
        assert!(
            (got_lu - expected_logdet).abs() < 1e-12,
            "got {got_lu} vs expected {expected_logdet}"
        );

        let x_true: Vec<f64> = (0..n).map(|i| ((i + 1) as f64).sin()).collect();
        let mut b = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                b[i] += kms[i * n + j] * x_true[j];
            }
        }
        let x_sol = solve(&kms, n, &b).expect("solve n=40");
        for i in 0..n {
            assert!(
                (x_sol[i] - x_true[i]).abs() < 1e-12,
                "row {i}: {} vs {}",
                x_sol[i],
                x_true[i]
            );
        }

        // Multi-RHS solve_columns for n = 40, nrhs = 3:
        let nrhs = 3usize;
        let mut b_mat = vec![0.0; n * nrhs];
        for i in 0..n {
            b_mat[i * nrhs] = b[i];
            b_mat[i * nrhs + 1] = -2.0 * b[i];
            b_mat[i * nrhs + 2] = 0.5 * b[i];
        }
        let x_mat = solve_columns(&kms, n, &b_mat, nrhs).expect("solve_columns n=40");
        for i in 0..n {
            assert!((x_mat[i * nrhs] - x_true[i]).abs() < 1e-12);
            assert!((x_mat[i * nrhs + 1] + 2.0 * x_true[i]).abs() < 1e-12);
            assert!((x_mat[i * nrhs + 2] - 0.5 * x_true[i]).abs() < 1e-12);
        }

        // 2. Symmetric tridiagonal Toeplitz for m = 48 (>= 32):
        //    Closed-form eigenvalues: d - 2 |c| cos(k * pi / (m + 1)), k = 1..=m.
        let m = 48usize;
        let d_val = 2.4_f64;
        let c_val = -0.7_f64;
        let mut tridiag = vec![0.0; m * m];
        for i in 0..m {
            tridiag[i * m + i] = d_val;
            if i + 1 < m {
                tridiag[i * m + i + 1] = c_val;
                tridiag[(i + 1) * m + i] = c_val;
            }
        }
        let (evals, vecs) = eigh(&tridiag, m).expect("eigh m=48");
        let evals_only = eigvalsh_values(&tridiag, m).expect("eigvalsh_values m=48");
        for k in 1..=m {
            let theta = (k as f64) * std::f64::consts::PI / ((m + 1) as f64);
            let exact = d_val - 2.0 * c_val.abs() * theta.cos();
            assert!(
                (evals[k - 1] - exact).abs() < 1e-12,
                "mode {k}: {} vs {exact}",
                evals[k - 1]
            );
            assert!(
                (evals_only[k - 1] - exact).abs() < 1e-12,
                "mode {k}: {} vs {exact}",
                evals_only[k - 1]
            );
        }
        // Check eigenvector residual ||T V - V diag(evals)||_max < 1e-12
        for col in 0..m {
            for row in 0..m {
                let mut tv = 0.0;
                for p in 0..m {
                    tv += tridiag[row * m + p] * vecs[p * m + col];
                }
                let lv = vecs[row * m + col] * evals[col];
                assert!((tv - lv).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn log_det_of_a_cholesky_factor() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let found = factor_spd(&a, 3).unwrap().log_det();
        assert!((found - 21.29_f64.ln()).abs() < 1e-14);
        // The determinant 1e300 is a product of factors whose partial products overflow.
        let large = [1e200, 0.0, 0.0, 0.0, 1e200, 0.0, 0.0, 0.0, 1e-100];
        let found = factor_spd(&large, 3).unwrap().log_det();
        assert!((found - 300.0 * 10.0_f64.ln()).abs() < 1e-12);
        assert_eq!(factor_spd(&[], 0).unwrap().log_det(), 0.0);
    }

    #[test]
    fn qr_thin_tall_square_and_wide_reconstructs_and_is_orthonormal() {
        for (m, n) in [(11usize, 5usize), (8, 8), (5, 11)] {
            let k = m.min(n);
            let mut a = vec![0.0; m * n];
            for r in 0..m {
                for c in 0..n {
                    let x = (r * 13 + c * 7 + 3) as f64;
                    a[r * n + c] = (x * 0.37).sin() + 0.25 * (x * 0.19).cos();
                }
            }
            let (q, r) = qr_thin(&a, m, n).expect("qr_thin");
            assert_eq!(q.len(), m * k);
            assert_eq!(r.len(), k * n);
            for row in 0..k {
                for col in 0..row.min(n) {
                    assert_eq!(r[row * n + col], 0.0, "lower triangle must be zero");
                }
            }
            let mut qtq_err = 0.0_f64;
            for i in 0..k {
                for j in 0..k {
                    let dot: f64 = (0..m).map(|row| q[row * k + i] * q[row * k + j]).sum();
                    let target = if i == j { 1.0 } else { 0.0 };
                    qtq_err = qtq_err.max((dot - target).abs());
                }
            }
            assert!(qtq_err < 1e-13, "Q^T Q error {qtq_err} for ({m}, {n})");
            let mut rec_err = 0.0_f64;
            for row in 0..m {
                for col in 0..n {
                    let prod: f64 = (0..k).map(|p| q[row * k + p] * r[p * n + col]).sum();
                    rec_err = rec_err.max((prod - a[row * n + col]).abs());
                }
            }
            assert!(rec_err < 1e-13, "Q R error {rec_err} for ({m}, {n})");
        }
    }
}
