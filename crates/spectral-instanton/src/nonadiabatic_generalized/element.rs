//! Gauss--Lobatto--Legendre reference element and its fluctuation measure.

use rgsafemath_core::log_sinh_positive;

use super::dense::{cholesky_decomp, cholesky_logdet};
use super::PI;
use crate::error::SiError;
use crate::quad::{gauss_lobatto_rule, legendre_p_and_deriv};

pub(super) struct GllElement {
    pub(super) p: usize,
    pub(super) x: Vec<f64>,
    pub(super) w: Vec<f64>,
    pub(super) d_mat: Vec<Vec<f64>>,
    pub(super) k_ref: Vec<Vec<f64>>,
}

pub(super) fn build_gll_element(p: usize) -> Result<GllElement, SiError> {
    if p == 0 {
        return Err(SiError::runtime("GLL element degree must be >= 1"));
    }
    let n = p + 1;
    if p == 1 {
        return Ok(GllElement {
            p: 1,
            x: vec![-1.0, 1.0],
            w: vec![1.0, 1.0],
            d_mat: vec![vec![-0.5, 0.5], vec![-0.5, 0.5]],
            k_ref: vec![vec![0.5, -0.5], vec![-0.5, 0.5]],
        });
    }
    let rule = gauss_lobatto_rule(n)?;
    let x = rule.nodes;
    let w = rule.weights;
    let mut p_val = vec![0.0; n];
    for i in 0..n {
        p_val[i] = legendre_p_and_deriv(p, x[i]).0;
    }
    let mut d_mat = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                d_mat[i][j] = p_val[i] / (p_val[j] * (x[i] - x[j]));
            }
        }
    }
    let end_diag = 0.25 * (p as f64) * ((p + 1) as f64);
    d_mat[0][0] = -end_diag;
    d_mat[p][p] = end_diag;

    let mut k_ref = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += w[k] * d_mat[k][i] * d_mat[k][j];
            }
            k_ref[i][j] = s;
        }
    }
    Ok(GllElement {
        p,
        x,
        w,
        d_mat,
        k_ref,
    })
}

/// Element-mean bubble regularized log-measure for a single GLL element of length `h`.
///
/// For `p == 1` (RPI, zero bubbles), returns the exact primitive ring-polymer measure
/// `0.5 * ln(m / (2 pi hbar h))`.
/// For `p >= 2`, extracts the element-mean curvature `W_bar` from `H_bb - H_free,bb`
/// and replaces the finite-`p` UV bubble tail with the exact continuum Dirichlet ratio
/// `sinh(sqrt(W_bar) h) / (sqrt(W_bar) h)` (or `sin(z) / z` for `W_bar < 0`).
pub(super) fn element_reg_log_measure(
    h: f64,
    mass: f64,
    hbar: f64,
    h_bb: &[Vec<f64>],
    gll: &GllElement,
) -> Option<f64> {
    let base = 0.5 * (mass / (2.0 * PI * hbar * h)).ln();
    let nb = gll.p - 1;
    if nb == 0 {
        return Some(base);
    }
    let mut tr_diff = 0.0;
    let mut tr_m = 0.0;
    let mut h_free = vec![vec![0.0; nb]; nb];
    let fac = 2.0 * mass / h;
    for i in 0..nb {
        for j in 0..nb {
            h_free[i][j] = fac * gll.k_ref[i + 1][j + 1];
        }
        tr_diff += h_bb[i][i] - h_free[i][i];
        tr_m += 0.5 * h * gll.w[i + 1];
    }
    let w_bar = tr_diff / (mass * tr_m);
    let mut h_ref = h_free.clone();
    for i in 0..nb {
        h_ref[i][i] += mass * w_bar * 0.5 * h * gll.w[i + 1];
    }

    let fallback_free = || -> Option<f64> {
        let lf = cholesky_decomp(&h_free)?;
        Some(base - 0.5 * (nb as f64) * (2.0 * PI * hbar).ln() + 0.5 * cholesky_logdet(&lf))
    };

    let l_ref = match cholesky_decomp(&h_ref) {
        Some(l) => l,
        None => return fallback_free(),
    };
    let z2 = w_bar * h * h;
    let log_exact_bubble = if z2.abs() < 1e-8 {
        (1.0 + z2 / 6.0 + z2 * z2 / 120.0).ln()
    } else if w_bar > 0.0 {
        let z = w_bar.sqrt() * h;
        log_sinh_positive(z) - z.ln()
    } else {
        let z = (-w_bar).sqrt() * h;
        if z < PI - 1e-4 {
            (z.sin() / z).ln()
        } else {
            return fallback_free();
        }
    };
    Some(
        base - 0.5 * (nb as f64) * (2.0 * PI * hbar).ln() + 0.5 * cholesky_logdet(&l_ref)
            - 0.5 * log_exact_bubble,
    )
}
