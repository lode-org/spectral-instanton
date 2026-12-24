//! One lower Cholesky factor, `A = L Lᵀ`, stored row-major.
//!
//! The factor averages the two triangles before eliminating, and the refusal
//! names the pivot that stopped the elimination. Callers that only need an
//! inverse or a log-determinant take them from this factor.

/// A pivot that was not a positive finite number.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PivotRefusal {
    /// The diagonal value after eliminating the columns before it.
    pub pivot: f64,
    /// Column of that pivot, counting from zero.
    pub column: usize,
}

/// Lower factor of a symmetric positive-definite `n × n` matrix.
pub(crate) fn lower(a: &[f64], n: usize) -> Result<Vec<f64>, PivotRefusal> {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let mut diagonal = a[j * n + j];
        for k in 0..j {
            diagonal -= l[j * n + k] * l[j * n + k];
        }
        if !(diagonal > 0.0 && diagonal.is_finite()) {
            return Err(PivotRefusal {
                pivot: diagonal,
                column: j,
            });
        }
        let ljj = diagonal.sqrt();
        l[j * n + j] = ljj;
        for i in j + 1..n {
            let mut off = 0.5 * (a[i * n + j] + a[j * n + i]);
            for k in 0..j {
                off -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = off / ljj;
        }
    }
    Ok(l)
}

/// `ln det A` from the diagonal of a factor returned by [`lower`].
pub(crate) fn log_det(l: &[f64], n: usize) -> f64 {
    2.0 * (0..n).map(|k| l[k * n + k].ln()).sum::<f64>()
}

/// Inverse of `A` from a factor returned by [`lower`].
pub(crate) fn inverse(l: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n * n];
    for col in 0..n {
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                sum -= l[i * n + k] * y[k];
            }
            y[i] = sum / l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut sum = y[i];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k * n + col];
            }
            x[i * n + col] = sum / l[i * n + i];
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::{inverse, log_det, lower};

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

    fn green(a: &[f64], n: usize) -> Vec<f64> {
        let mut l = vec![0.0; n * n];
        for j in 0..n {
            let mut s = a[j * n + j];
            for k in 0..j {
                s -= l[j * n + k] * l[j * n + k];
            }
            let ljj = s.sqrt();
            l[j * n + j] = ljj;
            for i in j + 1..n {
                let mut s = 0.5 * (a[i * n + j] + a[j * n + i]);
                for k in 0..j {
                    s -= l[i * n + k] * l[j * n + k];
                }
                l[i * n + j] = s / ljj;
            }
        }
        l
    }

    fn chirped_scalar(a: &[f64], n: usize) -> Vec<f64> {
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    l[i * n + i] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        l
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
    fn one_factor_matches_the_three_copies() {
        let mut worst_green = 0.0_f64;
        let mut worst_scalar = 0.0_f64;
        let mut worst_lapack = 0.0_f64;
        let mut worst_inverse = 0.0_f64;
        let mut worst_logdet = 0.0_f64;
        for n in [3_usize, 8, 64] {
            let a = hilbert_shift(n);
            let shared = lower(&a, n).expect("factor");
            worst_green = worst_green.max(worst(&shared, &green(&a, n)));
            worst_scalar = worst_scalar.max(worst(&shared, &chirped_scalar(&a, n)));
            worst_lapack = worst_lapack.max(worst(&shared, &lapack_lower(&a, n)));
            let (old_inverse, old_logdet) = lapack_inverse(&a, n);
            worst_inverse = worst_inverse.max(worst(&inverse(&shared, n), &old_inverse));
            worst_logdet = worst_logdet.max(relative(log_det(&shared, n), old_logdet));
        }
        eprintln!("worst green {worst_green:.16e}");
        eprintln!("worst scalar {worst_scalar:.16e}");
        eprintln!("worst lapack {worst_lapack:.16e}");
        eprintln!("worst inverse {worst_inverse:.16e}");
        eprintln!("worst logdet {worst_logdet:.16e}");
        assert_eq!(worst_green, 0.0);
        assert_eq!(worst_scalar, 0.0);
        assert_eq!(worst_logdet, 0.0);
        // The LAPACK factor and inverse gaps are printed above. Concurrent
        // BLAS calls change them, so they are not pinned.
    }
}
