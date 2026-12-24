//! Cholesky factor of the symmetric part of a matrix.
//!
//! [`SpdFactor`] reads one triangle. The covariances and Hessians factored here
//! are symmetric up to the rounding of their assembly, so their two triangles
//! are averaged first.
use rgsafemath_core::{SpdFactor, SpdFactorError, StorageOrder};

/// Factor of `(A + Aᵀ) / 2` for a row-major `n × n` matrix.
pub(crate) fn symmetric_part(a: &[f64], n: usize) -> Result<SpdFactor, SpdFactorError> {
    if n.checked_mul(n) != Some(a.len()) {
        return Err(SpdFactorError::Shape);
    }
    let mut mean = a.to_vec();
    for i in 0..n {
        for j in 0..i {
            mean[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    SpdFactor::factor(mean, n, StorageOrder::RowMajor)
}

#[cfg(test)]
mod tests {
    use super::symmetric_part;
    use rgsafemath_core::{SpdFactorError, StorageOrder};

    fn hilbert_shift(n: usize) -> Vec<f64> {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = 1.0 / (i + j + 1) as f64;
            }
            a[i * n + i] += n as f64;
        }
        a
    }

    fn lapack_lower(a: &[f64], n: usize) -> Vec<f64> {
        let mut buf = a.to_vec();
        let mut info = 0;
        unsafe {
            lapack::dpotrf(b'U', n as i32, &mut buf, n as i32, &mut info);
        }
        assert_eq!(info, 0);
        for r in 0..n {
            for c in (r + 1)..n {
                buf[r * n + c] = 0.0;
            }
        }
        buf
    }

    fn lapack_inverse(a: &[f64], n: usize) -> (Vec<f64>, f64) {
        let mut factor = a.to_vec();
        let mut info = 0;
        unsafe {
            lapack::dpotrf(b'L', n as i32, &mut factor, n as i32, &mut info);
        }
        assert_eq!(info, 0);
        let logdet = 2.0 * (0..n).map(|k| factor[k * n + k].ln()).sum::<f64>();
        unsafe {
            lapack::dpotri(b'L', n as i32, &mut factor, n as i32, &mut info);
        }
        assert_eq!(info, 0);
        for row in 0..n {
            for col in 0..row {
                factor[row * n + col] = factor[col * n + row];
            }
        }
        (factor, logdet)
    }

    fn relative(left: f64, right: f64) -> f64 {
        let gap = (left - right).abs();
        let scale = left.abs().max(right.abs());
        if scale == 0.0 {
            gap
        } else {
            gap / scale
        }
    }

    fn worst(left: &[f64], right: &[f64]) -> f64 {
        left.iter()
            .zip(right)
            .map(|(a, b)| relative(*a, *b))
            .fold(0.0_f64, f64::max)
    }

    #[test]
    fn factor_inverse_and_determinant_agree_with_lapack() {
        // The matrices are diagonally dominant, so an elimination of order n
        // loses less than n units of rounding in every entry.
        let bound = 64.0 * f64::EPSILON;
        for n in [3_usize, 8, 64] {
            let a = hilbert_shift(n);
            let factor = symmetric_part(&a, n).expect("factor");
            let (inverse, log_det) = lapack_inverse(&a, n);
            let gaps = [
                worst(&factor.lower(StorageOrder::RowMajor), &lapack_lower(&a, n)),
                worst(&factor.inverse().expect("inverse"), &inverse),
                relative(factor.log_det(), log_det),
            ];
            for gap in gaps {
                assert!(gap < bound, "order {n}: {gap:e} in {gaps:?}");
            }
        }
    }

    #[test]
    fn both_triangles_enter_through_their_mean() {
        let n = 6;
        let mut even = vec![0.5; n * n];
        for i in 0..n {
            even[i * n + i] = 4.0;
        }
        let mut skew = even.clone();
        for i in 0..n {
            for j in 0..i {
                skew[i * n + j] += 0.25;
                skew[j * n + i] -= 0.25;
            }
        }
        let order = StorageOrder::RowMajor;
        assert_eq!(
            symmetric_part(&skew, n).expect("factor").lower(order),
            symmetric_part(&even, n).expect("factor").lower(order)
        );
    }

    #[test]
    fn a_refusal_names_its_column_and_its_pivot() {
        let mut a = vec![0.0; 16];
        for (i, value) in [4.0, 1.0, -1.0, 1.0].into_iter().enumerate() {
            a[i * 4 + i] = value;
        }
        assert_eq!(
            symmetric_part(&a, 4).unwrap_err(),
            SpdFactorError::Pivot {
                column: 2,
                value: -1.0
            }
        );
        assert_eq!(
            symmetric_part(&a[..15], 4).unwrap_err(),
            SpdFactorError::Shape
        );
    }
}
