//! Algebra of the global coherent-channel error enclosure.
//!
//! Let `L(E) = H − E I − i W` with real symmetric `H` and diagonal `W ⪰ 0`.
//! A real orthonormal retained basis `P` and its complement `Q` split `L` into
//! `S = Pᵀ L P`, `B = Qᵀ L P` and `D = Qᵀ L Q`. The omitted Schur complement is
//! `K = D − B S⁻¹ Bᵀ`. This module holds the pieces that do not depend on a
//! physical model:
//!
//! 1. [`EnvelopeLdl`]: unpivoted envelope (profile) `L D Lᵀ` of a real
//!    symmetric matrix, with the signed pivot count. Sylvester's law makes the
//!    count the inertia whenever the factor exists.
//! 2. [`verified_inertia`]: the same count transferred to the represented
//!    binary64 matrix. The residual `A + s I − L D Lᵀ` is enclosed with
//!    `maryada` directed-rounding intervals and bounded in the row-sum norm.
//!    Factors of `A − s I` and `A + s I` with residuals below `s` bracket `A`
//!    in Loewner order, so equal counts on both sides are the inertia of `A`.
//! 3. [`panel_cover`]: dyadic refinement of an energy interval into panels on
//!    which a caller-supplied two-sided inertia test passes.
//! 4. [`bilinear_enclosure`] and [`residual_rank`]: the primal-dual trace
//!    enclosure `‖T − (T₀ + C)‖_F ≤ ‖e_R‖_F ‖e_L‖_F / γ` and the low-rank tail
//!    bound `2 s₁ (Σ_{i>k} s_i²)^{1/2} / γ`.
//! 5. [`optical_wing`]: exact elimination of a block-tridiagonal absorbing
//!    wing that carries a positive optical factor `Y` with `Y* Y = 2 Im Σ`
//!    through thin QR, without subtracting nearly equal imaginary parts.
//! 6. [`galerkin_closed_schur`]: the complex-symmetric Galerkin identity
//!    `Σ − Σ_r = Rᵀ D⁻¹ R` and its norm bound `‖R‖₂² / g` for a real
//!    positive diagonal `D`.
//! 7. [`simpson_weights`] and [`thermal_enclosure`]: positive composite
//!    Simpson weights carry pointwise transmission intervals into thermal
//!    rate intervals.
//!
//! The inertia criterion of the weighted certificate is
//! `J = J₀ − Fᵀ M⁻¹ F` with `J₀ = [[Re S, Im S], [Im S, −Re S]]`,
//! `F = [Re B, Im B]` and `M = A(E) − γ I ≻ 0`, where `A(E)` is the
//! block-diagonal transverse metric of the omitted space. Inertia `(p, p, 0)`
//! of `J` proves `Herm(K) ⪰ γ I` (Haynsworth inertia additivity), hence
//! `‖K⁻¹‖₂ ≤ 1/γ`.
//!
//! References:
//! - E. V. Haynsworth, Linear Algebra Appl. 1, 73 (1968),
//!   doi:10.1016/0024-3795(68)90050-5.
//! - N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
//!   SIAM (2002), ch. 3 for the `γ_n` dot-product bound.

use std::collections::BTreeMap;

use faer::linalg::solvers::SolveCore;
use faer::{c64, Conj, Mat};
use maryada::{Interval, IntervalOps};

use crate::error::SiError;

/// Real symmetric matrix stored by rows inside its envelope: row `i` holds
/// columns `first[i] ..= i`.
#[derive(Debug, Clone)]
pub struct EnvelopeMatrix {
    first: Vec<usize>,
    start: Vec<usize>,
    vals: Vec<f64>,
}

impl EnvelopeMatrix {
    /// Zero matrix whose row `i` stores columns `first[i] ..= i`.
    ///
    /// # Errors
    ///
    /// [`SiError::value`] when some `first[i] > i`.
    pub fn zeros(first: Vec<usize>) -> Result<Self, SiError> {
        let mut start = Vec::with_capacity(first.len() + 1);
        let mut total = 0usize;
        for (i, &f) in first.iter().enumerate() {
            if f > i {
                return Err(SiError::value("envelope row starts right of its diagonal"));
            }
            start.push(total);
            total += i - f + 1;
        }
        start.push(total);
        Ok(Self {
            first,
            start,
            vals: vec![0.0; total],
        })
    }

    /// Dimension.
    pub fn dim(&self) -> usize {
        self.first.len()
    }

    /// Stored entries.
    pub fn stored(&self) -> usize {
        self.vals.len()
    }

    /// First stored column of row `i`.
    pub fn first(&self, i: usize) -> usize {
        self.first[i]
    }

    /// Lower entry `(i, j)` with `j ≤ i`; zero outside the envelope.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if j < self.first[i] {
            0.0
        } else {
            self.vals[self.start[i] + j - self.first[i]]
        }
    }

    /// Add `v` to lower entry `(i, j)`, `j ≤ i`, inside the envelope.
    ///
    /// # Panics
    ///
    /// When `(i, j)` lies outside the envelope; that is a caller bug.
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        debug_assert!(j <= i);
        assert!(j >= self.first[i], "entry ({i}, {j}) outside envelope");
        self.vals[self.start[i] + j - self.first[i]] += v;
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.vals[self.start[i]..self.start[i + 1]]
    }
}

/// Signed pivot statistics of an envelope `L D Lᵀ`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PivotCount {
    /// Negative pivots.
    pub negative: usize,
    /// Positive pivots.
    pub positive: usize,
    /// Smallest `|d_i|`.
    pub min_pivot: f64,
    /// Largest `|l_ij|`.
    pub growth: f64,
}

/// Unpivoted envelope `L D Lᵀ` factor. `L` is unit lower triangular and shares
/// the envelope of the input, which the factor does not fill outside.
#[derive(Debug, Clone)]
pub struct EnvelopeLdl {
    /// Strict lower `L` in the envelope; the diagonal slots hold `D`.
    pub factor: EnvelopeMatrix,
    /// Pivot statistics.
    pub count: PivotCount,
}

impl EnvelopeLdl {
    /// Pivot `d_i`.
    pub fn pivot(&self, i: usize) -> f64 {
        self.factor.vals[self.factor.start[i] + i - self.factor.first[i]]
    }
}

/// Factor `a + shift I` with the row form that keeps `L` final in each inner
/// product: `u_ij = a_ij − Σ_{k<j} l_ik d_k l_jk` with `l_ik` read before `l_ij`.
///
/// # Errors
///
/// Zero or non-finite pivot.
pub fn envelope_ldl(a: &EnvelopeMatrix, shift: f64) -> Result<EnvelopeLdl, SiError> {
    let n = a.dim();
    let mut f = a.clone();
    let mut d = vec![0.0; n];
    let mut count = PivotCount {
        negative: 0,
        positive: 0,
        min_pivot: f64::INFINITY,
        growth: 0.0,
    };
    // w_k = l_ik d_k for the current row, so each dot product is one pass.
    let mut w = vec![0.0; n];
    for i in 0..n {
        let fi = f.first[i];
        let si = f.start[i];
        for j in fi..i {
            let fj = f.first[j];
            let lo = fi.max(fj);
            let sj = f.start[j];
            let mut s = f.vals[si + j - fi];
            for k in lo..j {
                s -= w[k] * f.vals[sj + k - fj];
            }
            w[j] = s;
            let l = s / d[j];
            f.vals[si + j - fi] = l;
            count.growth = count.growth.max(l.abs());
        }
        let mut diag = f.vals[si + i - fi] + shift;
        for k in fi..i {
            diag -= w[k] * f.vals[si + k - fi];
        }
        if !diag.is_finite() || diag == 0.0 {
            return Err(SiError::runtime(format!(
                "envelope LDL pivot {i} is {diag}"
            )));
        }
        d[i] = diag;
        f.vals[si + i - fi] = diag;
        if diag < 0.0 {
            count.negative += 1;
        } else {
            count.positive += 1;
        }
        count.min_pivot = count.min_pivot.min(diag.abs());
    }
    Ok(EnvelopeLdl { factor: f, count })
}

fn mag(x: Interval) -> f64 {
    x.inf().abs().max(x.sup().abs())
}

fn point(x: f64) -> Interval {
    Interval::new(x, x)
}

/// Rigorous upper bound on `‖A + s I − L D Lᵀ‖₂` for a computed factor of
/// `A + s I`, evaluated with directed-rounding intervals. The row-sum norm of
/// the symmetric residual bounds its spectral norm.
pub fn ldl_residual_bound(a: &EnvelopeMatrix, shift: f64, ldl: &EnvelopeLdl) -> f64 {
    use rayon::prelude::*;
    let n = a.dim();
    let f = &ldl.factor;
    let d: Vec<Interval> = (0..n).map(|i| point(ldl.pivot(i))).collect();
    // Row i contributes |R_ij| to rows i and j (j < i); each worker keeps its
    // own row sums and the partial sums are added with outward rounding.
    let rows = (0..n)
        .into_par_iter()
        .fold(
            || vec![Interval::ZERO; n],
            |mut acc, i| {
                let fi = f.first[i];
                let ri = f.row(i);
                // l_ik d_k enclosed once per row, shared by every column j.
                let ld: Vec<Interval> = (fi..i).map(|k| point(ri[k - fi]) * d[k]).collect();
                for j in fi..=i {
                    let fj = f.first[j];
                    let rj = f.row(j);
                    let lo = fi.max(fj);
                    let mut m = Interval::ZERO;
                    for k in lo..j {
                        m += ld[k - fi] * point(rj[k - fj]);
                    }
                    m += if i == j { d[j] } else { ld[j - fi] };
                    let mut aij = point(a.get(i, j));
                    if i == j {
                        aij += point(shift);
                    }
                    let r = point(mag(aij - m));
                    acc[i] += r;
                    if i != j {
                        acc[j] += r;
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![Interval::ZERO; n],
            |mut x, y| {
                for (a, b) in x.iter_mut().zip(y) {
                    *a += b;
                }
                x
            },
        );
    rows.iter().map(|r| r.sup()).fold(0.0, f64::max)
}

/// Outcome of [`verified_inertia`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifiedInertia {
    /// Shift `s` used on both sides.
    pub shift: f64,
    /// Pivots of `A − s I`.
    pub minus: PivotCount,
    /// Pivots of `A + s I`.
    pub plus: PivotCount,
    /// Residual bound of the `A − s I` factor.
    pub residual_minus: f64,
    /// Residual bound of the `A + s I` factor.
    pub residual_plus: f64,
    /// `A` has at least `minus.positive` positive eigenvalues.
    pub positive_lower: usize,
    /// `A` has at least `plus.negative` negative eigenvalues.
    pub negative_lower: usize,
    /// Both bounds hold and sum to the dimension: the inertia is exact.
    pub exact: bool,
}

/// Inertia of the represented binary64 matrix `A` from two shifted envelope
/// factors with interval residual bounds.
///
/// The shift is twice the residual bound of an unshifted factor. With
/// `A − s I = M₋ + E₋`, `‖E₋‖₂ < s` gives `A ⪰ M₋`, so `A` has at least as many
/// positive eigenvalues as `M₋` has positive pivots; the plus side bounds the
/// negative count the same way.
///
/// # Errors
///
/// A factor with a zero or non-finite pivot.
pub fn verified_inertia(a: &EnvelopeMatrix) -> Result<VerifiedInertia, SiError> {
    let first = envelope_ldl(a, 0.0)?;
    let r0 = ldl_residual_bound(a, 0.0, &first);
    let shift = 2.0 * r0.max(f64::MIN_POSITIVE);
    let m = envelope_ldl(a, -shift)?;
    let p = envelope_ldl(a, shift)?;
    let rm = ldl_residual_bound(a, -shift, &m);
    let rp = ldl_residual_bound(a, shift, &p);
    let positive_lower = if rm < shift { m.count.positive } else { 0 };
    let negative_lower = if rp < shift { p.count.negative } else { 0 };
    Ok(VerifiedInertia {
        shift,
        minus: m.count,
        plus: p.count,
        residual_minus: rm,
        residual_plus: rp,
        positive_lower,
        negative_lower,
        exact: positive_lower + negative_lower == a.dim(),
    })
}

/// One accepted energy panel of [`panel_cover`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Panel {
    /// Lower energy.
    pub lo: f64,
    /// Upper energy.
    pub hi: f64,
    /// Smallest pivot magnitude over both shifted tests.
    pub min_pivot: f64,
    /// Largest multiplier over both shifted tests.
    pub growth: f64,
}

/// Result of [`panel_cover`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct PanelCover {
    /// Accepted panels, ordered by energy.
    pub panels: Vec<Panel>,
    /// Intervals that could not be split further in binary64 or exhausted the budget.
    pub failed: Vec<(f64, f64)>,
    /// Two-sided tests performed (two factorizations each).
    pub tests: usize,
}

/// Cover `[lo, hi]` with dyadic panels on which `test(center, half_width)`
/// returns `Some((min_pivot, growth))`. Failing panels are halved until the
/// midpoint coincides with an endpoint or `max_tests` is spent. Each dyadic
/// generation is tested in parallel; every interval is tested once, so the
/// cover and the test count do not depend on the thread count.
///
/// # Errors
///
/// Any error of `test`.
pub fn panel_cover<F>(lo: f64, hi: f64, max_tests: usize, test: F) -> Result<PanelCover, SiError>
where
    F: Fn(f64, f64) -> Result<Option<(f64, f64)>, SiError> + Sync,
{
    use rayon::prelude::*;
    let mut frontier = vec![(lo, hi)];
    let mut panels = Vec::new();
    let mut failed = Vec::new();
    let mut tests = 0usize;
    while !frontier.is_empty() {
        let results: Vec<_> = frontier
            .par_iter()
            .map(|&(a, b)| test(0.5 * (a + b), 0.5 * (b - a)).map(|r| (a, b, r)))
            .collect::<Result<_, _>>()?;
        tests += results.len();
        let mut next = Vec::new();
        for (a, b, r) in results {
            if let Some((min_pivot, growth)) = r {
                panels.push(Panel {
                    lo: a,
                    hi: b,
                    min_pivot,
                    growth,
                });
                continue;
            }
            let c = 0.5 * (a + b);
            if c <= a || c >= b || tests >= max_tests {
                failed.push((a, b));
                continue;
            }
            next.push((a, c));
            next.push((c, b));
        }
        frontier = next;
    }
    panels.sort_by(|x, y| x.lo.total_cmp(&y.lo));
    Ok(PanelCover {
        panels,
        failed,
        tests,
    })
}

/// Squared-Frobenius interval of the transmission from a corrected center.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct TraceEnclosure {
    /// Amplitude radius `ρ`.
    pub rho: f64,
    /// `‖T₀ + C‖_F²`.
    pub center: f64,
    /// Lower end, clipped at zero.
    pub lower: f64,
    /// Upper end.
    pub upper: f64,
}

/// `‖T − (T₀ + C)‖_F ≤ ρ = tail + ‖e_R‖_F ‖e_L‖_F / γ`, then the interval of
/// `‖T‖_F²` from `‖T₀ + C‖_F`.
pub fn bilinear_enclosure(
    center_fro: f64,
    e_r_fro: f64,
    e_l_fro: f64,
    gamma: f64,
    tail: f64,
) -> TraceEnclosure {
    let rho = tail + e_r_fro * e_l_fro / gamma;
    let c = center_fro * center_fro;
    let rad = 2.0 * center_fro * rho + rho * rho;
    TraceEnclosure {
        rho,
        center: c,
        lower: (c - rad).max(0.0),
        upper: c + rad,
    }
}

/// Smallest rank `k ≥ 1` of a residual with singular values `s` (descending)
/// whose tail bound `2 s₁ (Σ_{i≥k} s_i²)^{1/2} / γ` is at most `budget`, with
/// that bound. Returns the full rank and a zero bound when no smaller rank fits.
pub fn residual_rank(s: &[f64], gamma: f64, budget: f64) -> (usize, f64) {
    if s.is_empty() {
        return (0, 0.0);
    }
    let mut tail = vec![0.0; s.len() + 1];
    for i in (0..s.len()).rev() {
        tail[i] = tail[i + 1] + s[i] * s[i];
    }
    for k in 1..=s.len() {
        let b = 2.0 * s[0] * tail[k].sqrt() / gamma;
        if b <= budget {
            return (k, b);
        }
    }
    (s.len(), 0.0)
}

/// Result of [`optical_wing`].
#[derive(Debug, Clone)]
pub struct OpticalWing {
    /// Interface self-energy `Σ = Cᵀ A⁻¹ C`, complex symmetric.
    pub sigma: Mat<c64>,
    /// Upper-triangular factor with `Y* Y = 2 Im Σ` (Hermitian part).
    pub y: Mat<c64>,
}

/// Eliminate a block-tridiagonal absorbing wing, outermost block first.
///
/// Block `k` has real symmetric `h[k]`, absorber diagonal `w[k] ≥ 0` and real
/// coupling `c[k]` to block `k + 1`; the last coupling reaches the interface.
/// With `A_k = h_k − E − i W_k − Σ_{k−1}`, `Z_k = A_k⁻¹ c_k` and
/// `Σ_k = c_kᵀ Z_k`, the optical factor follows the stacked thin QR
/// `Y_k = R([√(2W_k) Z_k; Y_{k−1} Z_k])`, so `Y_k* Y_k = 2 Im_H Σ_k` exactly.
///
/// # Errors
///
/// Mismatched shapes.
pub fn optical_wing(
    h: &[Mat<f64>],
    w: &[Vec<f64>],
    c: &[Mat<f64>],
    energy: f64,
) -> Result<OpticalWing, SiError> {
    if h.len() != w.len() || h.len() != c.len() || h.is_empty() {
        return Err(SiError::value("optical_wing block counts differ"));
    }
    let mut sigma: Option<Mat<c64>> = None;
    let mut y: Option<Mat<c64>> = None;
    for k in 0..h.len() {
        let n = h[k].nrows();
        if h[k].ncols() != n || w[k].len() != n || c[k].nrows() != n {
            return Err(SiError::value("optical_wing block shape"));
        }
        let mut a = Mat::<c64>::from_fn(n, n, |i, j| c64::new(h[k][(i, j)], 0.0));
        for i in 0..n {
            a[(i, i)] -= c64::new(energy, w[k][i]);
        }
        if let Some(s) = &sigma {
            if s.nrows() != n {
                return Err(SiError::value(
                    "optical_wing coupling does not match next block",
                ));
            }
            a -= s;
        }
        let cc = Mat::<c64>::from_fn(n, c[k].ncols(), |i, j| c64::new(c[k][(i, j)], 0.0));
        let mut z = cc.clone();
        a.partial_piv_lu()
            .solve_in_place_with_conj(Conj::No, z.as_mut());
        let s_next = cc.transpose() * &z;
        let m = c[k].ncols();
        let prev = y.as_ref().map_or(0, |y| y.nrows());
        let mut x = Mat::<c64>::zeros(n + prev, m);
        for i in 0..n {
            let f = (2.0 * w[k][i]).sqrt();
            for j in 0..m {
                x[(i, j)] = z[(i, j)] * f;
            }
        }
        if let Some(yp) = &y {
            let yz = yp * &z;
            for i in 0..prev {
                for j in 0..m {
                    x[(n + i, j)] = yz[(i, j)];
                }
            }
        }
        let r = x.qr();
        y = Some(r.thin_R().to_owned());
        sigma = Some(s_next);
    }
    Ok(OpticalWing {
        sigma: sigma.expect("non-empty wing"),
        y: y.expect("non-empty wing"),
    })
}

/// Real factor `F^{1/2}` of the real optical matrix `F = Re(Y* Y)`: the left
/// singular vectors of `[Re Y; Im Y]ᵀ` scaled by their singular values, every
/// direction kept.
///
/// # Errors
///
/// SVD failure.
pub fn real_optical_factor(y: &Mat<c64>) -> Result<(Mat<f64>, Vec<f64>), SiError> {
    let (r, m) = (y.nrows(), y.ncols());
    let stacked = Mat::<f64>::from_fn(m, 2 * r, |i, j| {
        if j < r {
            y[(j, i)].re
        } else {
            y[(j - r, i)].im
        }
    });
    let svd = stacked
        .thin_svd()
        .map_err(|e| SiError::runtime(format!("optical factor SVD: {e:?}")))?;
    let s: Vec<f64> = (0..svd.S().column_vector().nrows())
        .map(|i| svd.S().column_vector()[i])
        .collect();
    let u = svd.U();
    let fr = Mat::<f64>::from_fn(m, s.len(), |i, j| u[(i, j)] * s[j]);
    Ok((fr, s))
}

/// Result of [`galerkin_closed_schur`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct ClosedSchurCheck {
    /// `‖Σ − Σ_r‖₂` from the direct difference, symmetrized.
    pub error: f64,
    /// `‖R‖₂² / min d`.
    pub bound: f64,
    /// `‖(Σ − Σ_r) − Rᵀ D⁻¹ R‖₂`.
    pub identity_defect: f64,
    /// Largest eigenvalue of `(Σ − Σ_r) − Rᵀ R / min d`, nonpositive up to roundoff.
    pub loewner_violation: f64,
    /// `‖Σ‖₂`.
    pub sigma_norm: f64,
}

/// For real positive diagonal `D = diag(d)`, real `C` and orthonormal `V`,
/// with `Z = V (Vᵀ D V)⁻¹ Vᵀ C` and `R = C − D Z`, check
/// `Σ − Σ_r = Rᵀ D⁻¹ R` and `0 ⪯ Σ − Σ_r ⪯ Rᵀ R / min d`.
///
/// # Errors
///
/// Shape mismatch, a non-positive `d`, or a failed factorization.
pub fn galerkin_closed_schur(
    d: &[f64],
    c: &Mat<f64>,
    v: &Mat<f64>,
) -> Result<ClosedSchurCheck, SiError> {
    let n = d.len();
    if c.nrows() != n || v.nrows() != n {
        return Err(SiError::value("galerkin_closed_schur shapes"));
    }
    let dmin = d.iter().copied().fold(f64::INFINITY, f64::min);
    if dmin <= 0.0 || !dmin.is_finite() {
        return Err(SiError::value(
            "galerkin_closed_schur needs a positive diagonal",
        ));
    }
    let m = c.ncols();
    let x = Mat::<f64>::from_fn(n, m, |i, j| c[(i, j)] / d[i]);
    let sigma = c.transpose() * &x;
    let dv = Mat::<f64>::from_fn(n, v.ncols(), |i, j| d[i] * v[(i, j)]);
    let vdv = v.transpose() * &dv;
    let mut y = v.transpose() * c;
    vdv.partial_piv_lu()
        .solve_in_place_with_conj(Conj::No, y.as_mut());
    let z = v * &y;
    let r = Mat::<f64>::from_fn(n, m, |i, j| c[(i, j)] - d[i] * z[(i, j)]);
    let sr = c.transpose() * &z;
    let diff = Mat::<f64>::from_fn(m, m, |i, j| {
        0.5 * ((sigma[(i, j)] - sr[(i, j)]) + (sigma[(j, i)] - sr[(j, i)]))
    });
    let rdr = {
        let rd = Mat::<f64>::from_fn(n, m, |i, j| r[(i, j)] / d[i]);
        r.transpose() * &rd
    };
    let rtr = r.transpose() * &r;
    let gap = Mat::<f64>::from_fn(m, m, |i, j| diff[(i, j)] - rtr[(i, j)] / dmin);
    let defect = Mat::<f64>::from_fn(m, m, |i, j| diff[(i, j)] - rdr[(i, j)]);
    let spectral = |a: &Mat<f64>| -> Result<f64, SiError> {
        let s = a
            .singular_values()
            .map_err(|e| SiError::runtime(format!("singular values: {e:?}")))?;
        Ok(s.first().copied().unwrap_or(0.0))
    };
    let top = gap
        .self_adjoint_eigenvalues(faer::Side::Lower)
        .map_err(|e| SiError::runtime(format!("eigenvalues: {e:?}")))?;
    Ok(ClosedSchurCheck {
        error: spectral(&diff)?,
        bound: spectral(&r)?.powi(2) / dmin,
        identity_defect: spectral(&defect)?,
        loewner_violation: top.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        sigma_norm: spectral(&sigma)?,
    })
}

/// Composite Simpson weights on `n` (odd) equispaced points over `[a, b]`,
/// each rounded once.
///
/// # Errors
///
/// An even count, fewer than three points, or an end point that is not finite.
pub fn simpson_weights(n: usize, a: f64, b: f64) -> Result<Vec<f64>, SiError> {
    if n < 3 || n % 2 == 0 {
        return Err(SiError::value(
            "composite Simpson needs an odd count of at least three",
        ));
    }
    rgsafemath_core::simpson_weights_certified(n - 1, a, b)
        .map_err(|_| SiError::value("composite Simpson needs finite end points"))
}

/// One temperature row of [`thermal_enclosure`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct ThermalRow {
    /// Temperature in kelvin.
    pub temperature: f64,
    /// Rate from the uncertified reduced transmission.
    pub original: f64,
    /// Center of the enclosure.
    pub center: f64,
    /// Absolute radius.
    pub radius: f64,
    /// Lower end, clipped at zero.
    pub lower: f64,
    /// Upper end.
    pub upper: f64,
    /// `radius / lower`.
    pub relative_radius: f64,
    /// Bound on `|original − exact| / exact` from the interval alone.
    pub bound_on_original: f64,
}

/// Collinear bimolecular H + H₂ thermal rate prefactor and Boltzmann factors.
#[derive(Debug, Clone)]
pub struct ThermalModel {
    /// Collision energies (hartree), equispaced, odd count.
    pub energies: Vec<f64>,
    /// Reactant vibrational levels (hartree).
    pub levels: Vec<f64>,
    /// Mass of the Jacobi coordinate (electron masses).
    pub mass: f64,
}

/// Boltzmann constant in hartree per kelvin, as in the archived reference.
pub const KB_HARTREE: f64 = 3.166811563e-6;
/// Bohr in cm divided by the atomic time unit in s: rate unit cm s⁻¹.
pub const RATE_UNIT: f64 = 5.29177210903e-9 / 2.4188843265864e-17;

impl ThermalModel {
    /// `β` and the prefactor `c` of the rate `k(T) = c ∫ P(E) e^{−β(E − E₀)} dE`
    /// over the energy grid, in the units of [`RATE_UNIT`].
    pub fn boltzmann(&self, temperature: f64) -> (f64, f64) {
        let beta = 1.0 / (KB_HARTREE * temperature);
        let z = ((2.0 * self.mass / 3.0) / (2.0 * std::f64::consts::PI * beta)).sqrt()
            * self
                .levels
                .iter()
                .map(|&v| rgsafemath_core::exp_certified(-beta * v))
                .sum::<f64>();
        let fac = rgsafemath_core::exp_certified(-beta * self.energies[0])
            / (2.0 * std::f64::consts::PI * z)
            * RATE_UNIT;
        (beta, fac)
    }

    /// Row-major `(temperature, energy)` matrix `M` with `k(T) = Σ_E M_TE P(E)`.
    ///
    /// # Errors
    ///
    /// Invalid Simpson count.
    pub fn weights(&self, temperatures: &[f64]) -> Result<Vec<Vec<f64>>, SiError> {
        let e = &self.energies;
        let n = e.len();
        let w = simpson_weights(n, e[0], e[n - 1])?;
        Ok(temperatures
            .iter()
            .map(|&t| {
                let (beta, fac) = self.boltzmann(t);
                (0..n)
                    .map(|i| w[i] * rgsafemath_core::exp_certified(-beta * (e[i] - e[0])) * fac)
                    .collect()
            })
            .collect())
    }
}

/// Composite Clenshaw–Curtis rule on `[lo, hi]`: `panels` equal panels of
/// degree `degree`, nodes shared between neighbours merged. The weights are
/// read from gauss-jacobi-quad's [`gauss_jacobi_quad::clenshaw_curtis_panel`]
/// by sampling unit vectors, so the rule is exactly the one that integrates
/// the samples. Returns ascending nodes and their weights.
///
/// # Errors
///
/// An empty or reversed interval, zero panels, a degree below 2, or a
/// non-positive weight (the enclosures need positive weights).
pub fn clenshaw_curtis_rule(
    lo: f64,
    hi: f64,
    panels: usize,
    degree: usize,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    if !(hi > lo) || panels == 0 || degree < 2 {
        return Err(SiError::value(
            "clenshaw_curtis_rule needs lo < hi, panels > 0, degree >= 2",
        ));
    }
    let mut rule: BTreeMap<u64, (f64, f64)> = BTreeMap::new();
    for q in 0..panels {
        let a = lo + (hi - lo) * q as f64 / panels as f64;
        let b = lo + (hi - lo) * (q + 1) as f64 / panels as f64;
        for unit in 0..=degree {
            let mut calls = 0usize;
            let mut node = 0.0;
            let panel = gauss_jacobi_quad::clenshaw_curtis_panel(a, b, degree, |e| {
                let v = if calls == unit {
                    node = e;
                    1.0
                } else {
                    0.0
                };
                calls += 1;
                Ok::<_, SiError>((v, 0.0))
            })?;
            let slot = rule.entry(node.to_bits()).or_insert((node, 0.0));
            slot.1 += panel.value;
        }
    }
    let mut out: Vec<(f64, f64)> = rule.into_values().collect();
    out.sort_by(|x, y| x.0.total_cmp(&y.0));
    if out.iter().any(|&(_, w)| !(w > 0.0)) {
        return Err(SiError::value(
            "clenshaw_curtis_rule produced a non-positive weight",
        ));
    }
    Ok(out.into_iter().unzip())
}

/// Rate interval from pointwise transmission intervals `[lower_i, upper_i]`
/// on the nodes of a positive rule: `k ∈ c Σ w_i e^{−β(E_i − E₀)} [lower_i, upper_i]`.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct RuleRate {
    /// Temperature in kelvin.
    pub temperature: f64,
    /// Rate from the point values `original`.
    pub original: f64,
    /// Lower end.
    pub lower: f64,
    /// Upper end.
    pub upper: f64,
    /// `(upper − lower) / (2 lower)`.
    pub relative_radius: f64,
    /// Bound on `|original − k| / k` for any `k` in the interval.
    pub bound_on_original: f64,
}

/// [`RuleRate`] at each temperature for nodes `energies` with positive
/// weights `weights`; `model` supplies `β`, the prefactor and `E₀`.
///
/// # Errors
///
/// Length mismatch.
pub fn rule_rates(
    model: &ThermalModel,
    temperatures: &[f64],
    energies: &[f64],
    weights: &[f64],
    original: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<Vec<RuleRate>, SiError> {
    let n = energies.len();
    if weights.len() != n || original.len() != n || lower.len() != n || upper.len() != n {
        return Err(SiError::value("rule_rates lengths"));
    }
    let e0 = model.energies[0];
    Ok(temperatures
        .iter()
        .map(|&t| {
            let (beta, fac) = model.boltzmann(t);
            let dot = |v: &[f64]| {
                fac * (0..n)
                    .map(|i| {
                        weights[i]
                            * rgsafemath_core::exp_certified(-beta * (energies[i] - e0))
                            * v[i]
                    })
                    .sum::<f64>()
            };
            let (o, lo, hi) = (dot(original), dot(lower).max(0.0), dot(upper));
            RuleRate {
                temperature: t,
                original: o,
                lower: lo,
                upper: hi,
                relative_radius: (hi - lo) / (2.0 * lo),
                bound_on_original: (o - lo).abs().max((o - hi).abs()) / lo,
            }
        })
        .collect())
}

/// Carry pointwise transmission intervals `p ± radius` through positive
/// Simpson weights into thermal rate intervals.
///
/// # Errors
///
/// Length mismatch or an invalid Simpson count.
pub fn thermal_enclosure(
    model: &ThermalModel,
    temperatures: &[f64],
    original: &[f64],
    center: &[f64],
    radius: &[f64],
) -> Result<Vec<ThermalRow>, SiError> {
    let n = model.energies.len();
    if original.len() != n || center.len() != n || radius.len() != n {
        return Err(SiError::value("thermal_enclosure lengths"));
    }
    let m = model.weights(temperatures)?;
    Ok(temperatures
        .iter()
        .zip(m.iter())
        .map(|(&t, row)| {
            let dot = |v: &[f64]| row.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
            let c = dot(center);
            let h = dot(radius);
            let o = dot(original);
            let lo = (c - h).max(0.0);
            let hi = c + h;
            ThermalRow {
                temperature: t,
                original: o,
                center: c,
                radius: h,
                lower: lo,
                upper: hi,
                relative_radius: h / lo,
                bound_on_original: (o - lo).abs().max((o - hi).abs()) / lo,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_envelope(a: &[f64], n: usize) -> EnvelopeMatrix {
        let first = (0..n)
            .map(|i| (0..=i).find(|&j| a[i * n + j] != 0.0).unwrap_or(i))
            .collect();
        let mut m = EnvelopeMatrix::zeros(first).unwrap();
        for i in 0..n {
            for j in m.first(i)..=i {
                m.add(i, j, a[i * n + j]);
            }
        }
        m
    }

    fn sym_test_matrix(n: usize, band: usize) -> Vec<f64> {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                if i - j <= band {
                    let v = ((i * 7 + j * 13) % 11) as f64 / 11.0 - 0.5;
                    a[i * n + j] = v;
                    a[j * n + i] = v;
                }
            }
            a[i * n + i] += if i % 3 == 0 { -3.0 } else { 3.0 };
        }
        a
    }

    #[test]
    fn envelope_ldl_counts_match_dense_spectrum() {
        let n = 40;
        let a = sym_test_matrix(n, 5);
        let env = dense_envelope(&a, n);
        let ldl = envelope_ldl(&env, 0.0).unwrap();
        let mat = Mat::<f64>::from_fn(n, n, |i, j| a[i * n + j]);
        let ev = mat.self_adjoint_eigenvalues(faer::Side::Lower).unwrap();
        let neg = ev.iter().filter(|&&v| v < 0.0).count();
        assert_eq!(ldl.count.negative, neg);
        assert_eq!(ldl.count.positive, n - neg);
        let v = verified_inertia(&env).unwrap();
        assert!(v.exact, "{v:?}");
        assert_eq!(v.negative_lower, neg);
        assert!(v.residual_minus < v.shift && v.residual_plus < v.shift);
    }

    #[test]
    fn residual_bound_encloses_a_perturbed_factor() {
        let n = 12;
        let a = sym_test_matrix(n, 3);
        let env = dense_envelope(&a, n);
        let mut ldl = envelope_ldl(&env, 0.0).unwrap();
        let exact = ldl_residual_bound(&env, 0.0, &ldl);
        assert!(exact < 1e-13, "{exact}");
        let s = ldl.factor.start[5];
        ldl.factor.vals[s] += 1e-3;
        let perturbed = ldl_residual_bound(&env, 0.0, &ldl);
        assert!(perturbed > 1e-4, "{perturbed}");
    }

    #[test]
    fn panel_cover_refines_until_the_test_passes() {
        let cover = panel_cover(0.0, 1.0, 1000, |_, half| {
            Ok((half <= 0.1).then_some((1.0, 0.0)))
        })
        .unwrap();
        assert!(cover.failed.is_empty());
        let covered: f64 = cover.panels.iter().map(|p| p.hi - p.lo).sum();
        assert!((covered - 1.0).abs() < 1e-15);
        assert!(cover.panels.iter().all(|p| p.hi - p.lo <= 0.2));
    }

    #[test]
    fn residual_rank_meets_the_budget() {
        let s = [1.0, 1e-2, 1e-4, 1e-6];
        let (k, b) = residual_rank(&s, 0.5, 1e-3);
        assert_eq!(k, 2);
        assert!(b <= 1e-3);
        let tail = (1e-8f64 + 1e-12).sqrt();
        assert!((b - 2.0 * tail / 0.5).abs() < 1e-15);
    }

    #[test]
    fn galerkin_identity_and_loewner_bound_hold() {
        let n = 9;
        let d: Vec<f64> = (0..n).map(|i| 0.3 + i as f64 * 0.17).collect();
        let c = Mat::<f64>::from_fn(n, 3, |i, j| ((i * 3 + j * 5) % 7) as f64 / 7.0 - 0.4);
        let raw = Mat::<f64>::from_fn(n, 2, |i, j| ((i + 2 * j) % 5) as f64 + 0.1 * j as f64);
        let v = raw.qr().compute_thin_Q();
        let chk = galerkin_closed_schur(&d, &c, &v).unwrap();
        assert!(
            chk.identity_defect < 1e-14 * chk.sigma_norm.max(1.0),
            "{chk:?}"
        );
        assert!(chk.error <= chk.bound * (1.0 + 1e-12));
        assert!(chk.loewner_violation < 1e-13);
    }

    #[test]
    fn optical_wing_factor_matches_two_im_sigma() {
        let blocks = 4;
        let n = 5;
        let h: Vec<Mat<f64>> = (0..blocks)
            .map(|b| {
                Mat::<f64>::from_fn(n, n, |i, j| {
                    if i == j {
                        0.4 + 0.1 * i as f64 + 0.05 * b as f64
                    } else if i.abs_diff(j) == 1 {
                        -0.2
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let w: Vec<Vec<f64>> = (0..blocks)
            .map(|b| {
                (0..n)
                    .map(|i| 0.02 * (blocks - b) as f64 + 0.001 * i as f64)
                    .collect()
            })
            .collect();
        let c: Vec<Mat<f64>> = (0..blocks)
            .map(|b| {
                let cols = if b + 1 == blocks { 3 } else { n };
                Mat::<f64>::from_fn(n, cols, |i, j| if i == j { -0.15 } else { 0.0 })
            })
            .collect();
        let wing = optical_wing(&h, &w, &c, 0.31).unwrap();
        let f = wing.y.adjoint() * &wing.y;
        let m = wing.sigma.nrows();
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..m {
            for j in 0..m {
                let im = 0.5 * (wing.sigma[(i, j)].im + wing.sigma[(j, i)].im);
                num += (f[(i, j)].re - 2.0 * im).powi(2) + f[(i, j)].im.powi(2);
                den += f[(i, j)].re.powi(2);
            }
        }
        assert!((num / den).sqrt() < 1e-13, "{}", (num / den).sqrt());
        let (fr, _) = real_optical_factor(&wing.y).unwrap();
        let g = &fr * fr.transpose();
        for i in 0..m {
            for j in 0..m {
                assert!((g[(i, j)] - f[(i, j)].re).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn simpson_integrates_cubics_exactly() {
        let w = simpson_weights(9, 0.0, 2.0).unwrap();
        let x = |i: usize| 2.0 * i as f64 / 8.0;
        let s: f64 = (0..9).map(|i| w[i] * x(i).powi(3)).sum();
        assert!((s - 4.0).abs() < 1e-14);
    }

    #[test]
    fn clenshaw_curtis_rule_is_positive_and_integrates_smooth_functions() {
        let (x, w) = clenshaw_curtis_rule(0.5, 2.0, 3, 16).unwrap();
        assert_eq!(x.len(), 3 * 16 + 1);
        assert!(w.iter().all(|&v| v > 0.0));
        let len: f64 = w.iter().sum();
        assert!((len - 1.5).abs() < 1e-14, "{len}");
        let got: f64 = x.iter().zip(&w).map(|(a, b)| b * (-3.0 * a).exp()).sum();
        let exact = ((-1.5f64).exp() - (-6.0f64).exp()) / 3.0;
        assert!((got / exact - 1.0).abs() < 1e-13, "{got} {exact}");
    }

    /// Exact complex rationals for the Galerkin identity check.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Q(i128, i128);
    impl Q {
        fn new(n: i128, d: i128) -> Self {
            fn gcd(a: i128, b: i128) -> i128 {
                if b == 0 {
                    a.abs()
                } else {
                    gcd(b, a % b)
                }
            }
            let g = gcd(n, d).max(1) * d.signum();
            Q(n / g, d / g)
        }
        fn add(self, o: Q) -> Q {
            Q::new(self.0 * o.1 + o.0 * self.1, self.1 * o.1)
        }
        fn neg(self) -> Q {
            Q(-self.0, self.1)
        }
        fn mul(self, o: Q) -> Q {
            Q::new(self.0 * o.0, self.1 * o.1)
        }
        fn inv(self) -> Q {
            Q::new(self.1, self.0)
        }
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Z(Q, Q);
    impl Z {
        fn r(n: i128, d: i128) -> Z {
            Z(Q::new(n, d), Q(0, 1))
        }
        fn c(re: i128, im: i128) -> Z {
            Z(Q::new(re, 1), Q::new(im, 1))
        }
        fn add(self, o: Z) -> Z {
            Z(self.0.add(o.0), self.1.add(o.1))
        }
        fn sub(self, o: Z) -> Z {
            Z(self.0.add(o.0.neg()), self.1.add(o.1.neg()))
        }
        fn mul(self, o: Z) -> Z {
            Z(
                self.0.mul(o.0).add(self.1.mul(o.1).neg()),
                self.0.mul(o.1).add(self.1.mul(o.0)),
            )
        }
        fn conj(self) -> Z {
            Z(self.0, self.1.neg())
        }
        fn inv(self) -> Z {
            let n = self.0.mul(self.0).add(self.1.mul(self.1)).inv();
            Z(self.0.mul(n), self.1.neg().mul(n))
        }
    }
    type M = Vec<Vec<Z>>;
    fn mm(a: &M, b: &M) -> M {
        (0..a.len())
            .map(|i| {
                (0..b[0].len())
                    .map(|j| (0..b.len()).fold(Z::r(0, 1), |s, k| s.add(a[i][k].mul(b[k][j]))))
                    .collect()
            })
            .collect()
    }
    fn tr(a: &M) -> M {
        (0..a[0].len())
            .map(|j| (0..a.len()).map(|i| a[i][j]).collect())
            .collect()
    }
    fn ct(a: &M) -> M {
        tr(a)
            .into_iter()
            .map(|r| r.into_iter().map(Z::conj).collect())
            .collect()
    }
    fn sub(a: &M, b: &M) -> M {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.iter().zip(y).map(|(p, q)| p.sub(*q)).collect())
            .collect()
    }
    fn scale(a: &M, s: Z) -> M {
        a.iter()
            .map(|r| r.iter().map(|x| x.mul(s)).collect())
            .collect()
    }
    fn inv2(a: &M) -> M {
        let det = a[0][0].mul(a[1][1]).sub(a[0][1].mul(a[1][0])).inv();
        let z = Z::r(0, 1);
        vec![
            vec![a[1][1].mul(det), z.sub(a[0][1]).mul(det)],
            vec![z.sub(a[1][0]).mul(det), a[0][0].mul(det)],
        ]
    }
    fn zero(a: &M) -> bool {
        a.iter().flatten().all(|x| *x == Z::r(0, 1))
    }

    #[test]
    fn galerkin_identity_holds_in_exact_complex_rationals() {
        // D complex symmetric, C real, Q one retained direction (unnormalised:
        // Z is invariant to its scale).
        let d: M = vec![vec![Z::c(3, -1), Z::r(1, 2)], vec![Z::r(1, 2), Z::c(5, -2)]];
        let c: M = vec![vec![Z::r(1, 1), Z::r(2, 1)], vec![Z::r(3, 1), Z::r(-1, 1)]];
        let q: M = vec![vec![Z::r(1, 1)], vec![Z::r(2, 1)]];
        let s = mm(&mm(&tr(&q), &d), &q)[0][0].inv();
        let zz = scale(&mm(&q, &mm(&tr(&q), &c)), s);
        let r = sub(&c, &mm(&d, &zz));
        assert!(zero(&mm(&tr(&q), &r)));
        let di = inv2(&d);
        let sigma = mm(&mm(&tr(&c), &di), &c);
        let sr = mm(&tr(&c), &zz);
        assert!(zero(&sub(&sub(&sigma, &sr), &mm(&mm(&tr(&r), &di), &r))));
        let half_i = Z::c(0, 2).inv();
        let w = scale(&sub(&ct(&d), &d), half_i);
        let flux = scale(&sub(&sr, &ct(&sr)), half_i);
        assert!(zero(&sub(&flux, &mm(&mm(&ct(&zz), &w), &zz))));
    }
}
