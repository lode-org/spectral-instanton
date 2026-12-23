//! Dense linear algebra and the one-dimensional Gaussian integral.

use super::PI;

pub(super) fn cholesky_decomp(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if !(s > 0.0) || !s.is_finite() {
                    return None;
                }
                l[i][j] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    Some(l)
}

pub(super) fn cholesky_solve(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = l.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    x
}

pub(super) fn cholesky_logdet(l: &[Vec<f64>]) -> f64 {
    let mut s = 0.0;
    for i in 0..l.len() {
        s += 2.0 * l[i][i].ln();
    }
    s
}

pub(super) fn dense_lu_solve(a_in: &[Vec<f64>], b_in: &[f64]) -> Option<Vec<f64>> {
    let n = a_in.len();
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..n {
            if a[row][col].abs() > best {
                best = a[row][col].abs();
                piv = row;
            }
        }
        if best < 1e-14 || !best.is_finite() {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..n {
            let f = a[row][col] / diag;
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

pub(super) fn sym_eigenvalues(a_in: &[Vec<f64>]) -> Vec<f64> {
    let n = a_in.len();
    let mut m = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = 0.5 * (a_in[i][j] + a_in[j][i]);
        }
    }
    for _sweep in 0..80 {
        let mut max_off = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                max_off = max_off.max(m[i][j].abs());
            }
        }
        if max_off < 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let mpq = m[p][q];
                if mpq.abs() < 1e-16 {
                    continue;
                }
                let diff = m[q][q] - m[p][p];
                let t = if mpq.abs() < 1e-30 * diff.abs() {
                    mpq / diff
                } else {
                    let phi = 0.5 * diff / mpq;
                    let denom = phi.abs() + (1.0 + phi * phi).sqrt();
                    if phi < 0.0 {
                        -1.0 / denom
                    } else {
                        1.0 / denom
                    }
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let tau = s / (1.0 + c);
                m[p][p] -= t * mpq;
                m[q][q] += t * mpq;
                m[p][q] = 0.0;
                m[q][p] = 0.0;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let mrp = m[r][p];
                    let mrq = m[r][q];
                    m[r][p] = mrp - s * (mrq + tau * mrp);
                    m[p][r] = m[r][p];
                    m[r][q] = mrq + s * (mrp - tau * mrq);
                    m[q][r] = m[r][q];
                }
            }
        }
    }
    let mut ev: Vec<f64> = (0..n).map(|i| m[i][i]).collect();
    ev.sort_by(|a, b| a.total_cmp(b));
    ev
}

/// Tail-accurate Gaussian integral `int_a^b exp(-0.5 * A * (u - mu)^2) du`.
pub(super) fn gauss_int_1d(a: f64, b: f64, mu: f64, prec: f64) -> f64 {
    if !(prec > 0.0) || !(b > a) {
        return 0.0;
    }
    let s = (0.5 * prec).sqrt();
    let za = (a - mu) * s;
    let zb = (b - mu) * s;
    if za >= zb {
        return 0.0;
    }
    let diff = if za >= 0.0 {
        libm::erfc(za) - libm::erfc(zb)
    } else if zb <= 0.0 {
        libm::erfc(-zb) - libm::erfc(-za)
    } else {
        2.0 - libm::erfc(-za) - libm::erfc(zb)
    };
    (2.0 * PI / prec).sqrt() * 0.5 * diff.max(0.0)
}
