//! Symmetric log-absolute-determinant and inertia.

use std::cell::Cell;

use ndarray::{Array2, ArrayView1, ArrayView2};
use rgsaddle::block_cyclic::{self, CyclicFactor};
use rgsaddle::eigensolve::{
    dense_logabsdet, exact_eigvalsh, faer_eigh, relative_zero_tolerance,
    solve_dense as rgsaddle_solve_dense,
};
use rgsaddle::SaddleError;

use crate::GenericPesError;

thread_local! {
    static DENSE_RING_ALLOCS: Cell<u64> = const { Cell::new(0) };
    static RING_ELIMINATIONS: Cell<u64> = const { Cell::new(0) };
}

/// Block eliminations of a ring on this thread since the last
/// [`reset_ring_eliminations`]. One elimination of `P` beads and `n`
/// coordinates takes `O(P n³)` operations. As for [`dense_ring_allocations`],
/// the count is exact for the caller.
pub fn ring_eliminations() -> u64 {
    RING_ELIMINATIONS.with(|c| c.get())
}

pub fn reset_ring_eliminations() {
    RING_ELIMINATIONS.with(|c| c.set(0));
}

fn note_ring_elimination() {
    RING_ELIMINATIONS.with(|c| c.set(c.get() + 1));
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
    let (evals, vecs) = faer_eigh(&arr)?;
    let mut scale = 0.0_f64;
    for &lam in &evals {
        if lam.abs() > scale {
            scale = lam.abs();
        }
    }
    let zero_tol = relative_zero_tolerance(scale, n);
    let mut log_abs = 0.0;
    let mut n_neg = 0usize;
    let mut n_zero = 0usize;
    for &lam in &evals {
        if lam.abs() <= zero_tol {
            n_zero += 1;
        } else {
            log_abs += rgsafemath_core::ln_certified(lam.abs());
            if lam < -zero_tol {
                n_neg += 1;
            }
        }
    }
    Ok(Spectrum {
        log_abs_det: log_abs,
        n_negative: n_neg,
        n_zero,
        eigenvalues: evals.to_vec(),
        vectors: vecs.iter().copied().collect(),
    })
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
    Ok(exact_eigvalsh(view)?.to_vec())
}

/// `ln |det|` and the number of negative eigenvalues of the ring matrix.
///
/// Diagonal blocks are `diag[i]` (n by n). Every neighbor coupling is
/// `-spring` times the identity, including the corner that closes the ring.
/// No bead Fourier mode is dropped. Three or more beads are the elimination of
/// [`logdet_cyclic_strict`], two are one dense matrix.
pub fn logdet_cyclic_blocks(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
) -> Result<(f64, usize), GenericPesError> {
    match diag.len() {
        0 | 1 => Err(GenericPesError::InvalidInput(
            "cyclic block logdet needs at least 2 beads".into(),
        )),
        2 => {
            check_blocks(diag, n)?;
            let spec = jacobi_sym(&assemble_cyclic(diag, n, spring), 2 * n)?;
            let width = 2.0 * elimination_rounding(diag, n, spring);
            if spec.eigenvalues.iter().any(|value| value.abs() <= width) {
                return Err(flat_direction(width));
            }
            Ok((spec.log_abs_det, spec.n_negative))
        }
        _ => logdet_cyclic_strict(diag, n, spring),
    }
}

/// [`logdet_cyclic_blocks`] by block elimination alone, through
/// `rgsaddle::block_cyclic::logdet_cyclic_strict`.
///
/// A ring matrix with an eigenvalue within twice the rounding error of zero is
/// refused with [`GenericPesError::RegularizedPivot`]. The caller removes an
/// exact zero mode before the call.
///
/// The elimination alone does not see such an eigenvalue: its last block is
/// then rounding, and is compared with its own size. So two eliminations with
/// the matrix shifted to either side count the eigenvalues near zero first.
pub fn logdet_cyclic_strict(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
) -> Result<(f64, usize), GenericPesError> {
    check_blocks(diag, n)?;
    let width = 2.0 * elimination_rounding(diag, n, spring);
    let below = |shift: f64| -> Result<usize, GenericPesError> {
        let mut moved = diag.to_vec();
        for block in &mut moved {
            for value in block.iter_mut().step_by(n + 1) {
                *value -= shift;
            }
        }
        Ok(eliminate_cyclic(&moved, n, spring)?.1)
    };
    if below(width)? != below(-width)? {
        return Err(flat_direction(width));
    }
    eliminate_cyclic(diag, n, spring)
}

fn check_blocks(diag: &[Vec<f64>], n: usize) -> Result<(), GenericPesError> {
    if n == 0 || diag.iter().any(|block| block.len() != n * n) {
        return Err(GenericPesError::InvalidInput(format!(
            "every block of the ring needs {n} by {n} entries, and at least one"
        )));
    }
    Ok(())
}

/// By how much an elimination can displace an eigenvalue of the ring.
///
/// With beads of no negative curvature every block of the elimination,
/// `F_i = D_i − s² F_(i−1)⁻¹`, lies between `s` and `D_i`, and so does
/// `s² F⁻¹`. In units of `(n + 2) ε ‖M‖`, `n + 2` being the operations behind
/// one entry of a product of blocks, the blocks are then off by 3 (eigenvalues,
/// inverse, difference), the closing block by 2, spread over the beads of a
/// motion of the whole ring, and the input by 2 (mass weighting, change of the
/// basis). The number of beads enters through `‖M‖` alone. That the
/// eigensolver is off by at most `(n + 2) ε` of the block is taken for granted.
/// `‖M‖` is bounded by the largest row sum.
fn elimination_rounding(diag: &[Vec<f64>], n: usize, spring: f64) -> f64 {
    let row = |row: &[f64]| row.iter().map(|value| value.abs()).sum::<f64>();
    let largest = diag
        .iter()
        .flat_map(|block| block.chunks_exact(n).map(row))
        .fold(0.0, f64::max);
    7.0 * (n + 2) as f64 * f64::EPSILON * (largest + 2.0 * spring.abs())
}

fn flat_direction(width: f64) -> GenericPesError {
    GenericPesError::RegularizedPivot(format!(
        "a direction of the ring has no restoring force: an eigenvalue lies within {width:.1e} of \
         zero, which is rounding, so there is no determinant. If the whole system can move freely, \
         pass its translations to the call (`global_translations`). Give any other flat direction a \
         restoring force or leave it out of the coordinates. A rotation cannot be taken out of a \
         ring. See \"Directions without a restoring force\" in API.md of generic-pes-rate"
    ))
}

/// The elimination of [`logdet_cyclic_strict`] alone. It does not notice an
/// eigenvalue within rounding of zero, so the caller has to exclude one, or to
/// need the count of negative eigenvalues only.
pub(crate) fn eliminate_cyclic(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
) -> Result<(f64, usize), GenericPesError> {
    if diag.len() < 3 {
        return Err(GenericPesError::InvalidInput(
            "strict block logdet needs at least 3 beads".into(),
        ));
    }
    note_ring_elimination();
    let inertia = block_cyclic::logdet_cyclic_strict(diag, n, spring).map_err(elimination_error)?;
    Ok((inertia.log_abs_det, inertia.n_negative))
}

/// Factor of the ring matrix with `tau` on its diagonal, for three beads or
/// more. The shift keeps a phase or translation zero from collapsing the
/// factorization; the caller projects those directions out of the solution.
pub(crate) fn factor_cyclic(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    tau: f64,
) -> Result<CyclicFactor, GenericPesError> {
    note_ring_elimination();
    block_cyclic::factor_cyclic(diag, n, spring, tau).map_err(elimination_error)
}

fn elimination_error(error: SaddleError) -> GenericPesError {
    match error {
        SaddleError::Singular(bead) => GenericPesError::RegularizedPivot(format!(
            "unexpected non-projector pivot on bead {bead}; refusing a regularized Schur complement"
        )),
        other => other.into(),
    }
}

/// Solve the cyclic block-tridiagonal system with `tau` on its diagonal.
/// Diagonal blocks already contain the neighbor spring. Off-diagonal blocks
/// are `-spring` times the identity.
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
    Ok(factor_cyclic(diag, n, spring, tau)?.solve(rhs)?)
}

/// The two beads are coupled twice, so their blocks do not fit the elimination.
fn solve_cyclic_pair(
    diag: &[Vec<f64>],
    n: usize,
    spring: f64,
    rhs: &[f64],
    tau: f64,
) -> Result<Vec<f64>, GenericPesError> {
    let order = 2 * n;
    if rhs.len() != order {
        return Err(GenericPesError::InvalidInput(
            "cyclic solve was given a right-hand side of the wrong length".into(),
        ));
    }
    let mut full = assemble_cyclic(diag, n, spring);
    for i in 0..order {
        full[i * order + i] += tau;
    }
    let mut solution = rhs.to_vec();
    solve_dense(&full, &mut solution)?;
    Ok(solution)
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
    fn every_elimination_of_a_ring_is_counted() {
        let diag = vec![vec![3.0, 0.1, 0.1, 4.0]; 5];
        reset_ring_eliminations();
        logdet_cyclic_blocks(&diag, 2, 0.3).expect("a definite ring");
        logdet_cyclic_strict(&diag, 2, 0.3).expect("a definite ring");
        solve_cyclic_blocks(&diag, 2, 0.3, &[1.0; 10], 0.0).expect("a definite ring");
        // A determinant takes one elimination and two that look for a zero.
        assert_eq!(ring_eliminations(), 7);
        // Two beads are one dense matrix.
        logdet_cyclic_blocks(&diag[..2], 2, 0.3).expect("a definite pair");
        assert_eq!(ring_eliminations(), 7);
    }

    /// `n` coordinates, the first `bound` of them with a curvature that varies
    /// along the ring around `curvature`, the others with `softest`.
    fn ring(
        n: usize,
        beads: usize,
        spring: f64,
        bound: usize,
        curvature: f64,
        softest: f64,
    ) -> Vec<Vec<f64>> {
        (0..beads)
            .map(|bead| {
                let wave = 1.0 + 0.3 * (0.4 * bead as f64).cos();
                let mut block = vec![0.0; n * n];
                for i in 0..n {
                    let own = if i < bound { curvature * wave } else { softest };
                    block[i * (n + 1)] = 2.0 * spring + own;
                }
                block
            })
            .collect()
    }

    /// Springs that round in different ways, down to two beads.
    #[test]
    fn a_ring_with_a_flat_direction_is_refused() {
        for (n, bound) in [(1, 0), (2, 0), (2, 1), (6, 0), (6, 5)] {
            for beads in [2, 8, 32, 64] {
                for step in 0..20 {
                    let spring = 0.013 * 1.7_f64.powi(step);
                    let diag = ring(n, beads, spring, bound, 1.0, 0.0);
                    let refused = logdet_cyclic_blocks(&diag, n, spring);
                    assert!(
                        matches!(&refused, Err(GenericPesError::RegularizedPivot(why))
                            if why.contains("no restoring force")),
                        "{n} {bound} {beads} {spring}: {refused:?}"
                    );
                }
            }
        }
    }

    /// Beside a vibration of 3000 cm-1, one of 1 to 50 cm-1 at 300 K keeps its
    /// determinant, which is that of `4 s sin²(πj/P) + ω²` in closed form.
    #[test]
    fn a_soft_vibration_is_not_a_flat_direction() {
        let per_cm = 1.0_f64 / 219_474.631_363;
        let beta = 1.0 / (crate::KB_HARTREE * 300.0);
        for beads in [16_usize, 64, 256] {
            for soft in [1.0_f64, 10.0, 50.0] {
                let spring = (beads as f64 / beta).powi(2);
                let squares = [(3000.0 * per_cm).powi(2), (soft * per_cm).powi(2)];
                let diag: Vec<_> = (0..beads)
                    .map(|_| {
                        let own = |i: usize| 2.0 * spring + squares[i];
                        vec![own(0), 0.0, 0.0, own(1)]
                    })
                    .collect();
                let (log, index) = logdet_cyclic_strict(&diag, 2, spring).unwrap();
                let exact: f64 = squares
                    .iter()
                    .flat_map(|square| {
                        (0..beads).map(move |j| {
                            let s = (std::f64::consts::PI * j as f64 / beads as f64).sin();
                            (4.0 * spring * s * s + square).ln()
                        })
                    })
                    .sum();
                assert_eq!(index, 0);
                // The softest one is a millionth of the largest entry.
                let allowed = if soft < 10.0 { 1e-2 } else { 1e-4 };
                assert!(
                    (log - exact).abs() < allowed,
                    "{beads} {soft}: {log} {exact}"
                );
            }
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
        let singular_block = vec![1.0, 2.0, 2.0, 4.0];
        assert!(matches!(
            dense_logabs(&singular_block, 2),
            Err(GenericPesError::Saddle(SaddleError::Singular(_)))
        ));
        let spec = jacobi_sym(&singular_block, 2).expect("singular spectrum");
        assert_eq!(spec.n_zero, 1);

        // Scale invariance of the zero-mode count across 10^-20..10^20
        for &scale in &[1e-20_f64, 1.0, 1e20] {
            let scaled: Vec<f64> = singular_block.iter().map(|v| v * scale).collect();
            let s = jacobi_sym(&scaled, 2).expect("scaled singular");
            assert_eq!(s.n_zero, 1, "scale {scale} zero count {}", s.n_zero);
        }
    }
}
