//! Small dense helpers on `ndarray` blocks over the crate's linear algebra.

use ndarray::Array2;

use crate::error::SiError;
use crate::linalg;

pub(super) fn symmetrize(a: &Array2<f64>) -> Array2<f64> {
    (a + &a.t()) * 0.5
}

/// [`symmetrize`] without a second matrix.
pub(super) fn symmetrize_in_place(a: &mut Array2<f64>) {
    for i in 0..a.nrows() {
        a[[i, i]] = (a[[i, i]] + a[[i, i]]) * 0.5;
        for j in 0..i {
            let mean = (a[[i, j]] + a[[j, i]]) * 0.5;
            (a[[i, j]], a[[j, i]]) = (mean, mean);
        }
    }
}

pub(crate) fn row_major(a: &Array2<f64>) -> Vec<f64> {
    a.iter().copied().collect()
}

/// `sum_i c_i row_i` for rows of one length.
pub(super) fn combination<'a>(
    rows: impl Iterator<Item = &'a [f64]>,
    coefficients: &[f64],
    length: usize,
) -> Vec<f64> {
    let mut sum = vec![0.0; length];
    for (row, c) in rows.zip(coefficients) {
        for (slot, value) in sum.iter_mut().zip(row) {
            *slot += c * value;
        }
    }
    sum
}

pub(super) fn from_row_major(
    rows: usize,
    columns: usize,
    values: Vec<f64>,
) -> Result<Array2<f64>, SiError> {
    Array2::from_shape_vec((rows, columns), values)
        .map_err(|_| SiError::runtime("dense block has the wrong size"))
}

/// `ln|det a|` and the number of negative eigenvalues of a symmetric block.
/// An eigenvalue whose sign is inside the rounding of the solver is refused.
pub(super) fn log_abs_inertia(a: &Array2<f64>) -> Result<(f64, usize), SiError> {
    let (log_abs, negative, _) = linalg::primed_logabs(&row_major(&symmetrize(a)), a.nrows(), 0)?;
    Ok((log_abs, negative))
}

/// Mass-weighted block `h_ij / sqrt(m_i m_j)` of a row-major Cartesian Hessian.
pub(crate) fn mass_weighted(hessian: &[f64], masses: &[f64]) -> Result<Array2<f64>, SiError> {
    let d = masses.len();
    let mut weighted = from_row_major(d, d, hessian.to_vec())?;
    for ((row, column), value) in weighted.indexed_iter_mut() {
        *value /= (masses[row] * masses[column]).sqrt();
    }
    Ok(symmetrize(&weighted))
}
