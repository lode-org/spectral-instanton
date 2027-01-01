//! Logarithmic Gaussian jets, closed under exact block elimination.
//!
//! A local integral `∫ exp[−ξᵀHξ/2 + εP(ξ) + ε²Q(ξ)] dξ` with `ε = √ħ`
//! carries a cubic `P` and a quartic `Q` in Taylor form,
//! `P(ξ) = Σ_k P_k[ξ^k]/k!`. Integrating out a block `η` that is
//! independent of the retained block `l` under the Gaussian, with
//! covariance `R`, gives
//!
//! ```text
//! P' = E_η P,    Q' = E_η Q + ½ Var_η P,
//! ```
//!
//! the first two connected cumulants. Both are again cubic and quartic in
//! `l`: the degree-six part of `P²` cancels in the variance. Split
//! `P = p(l) + a(l)·η + ½ηᵀB(l)η + C[η³]/6`; the Wiener-chaos orthogonality
//! of the linear, quadratic and cubic Hermite parts gives
//!
//! ```text
//! E P   = p + ½ tr(BR),
//! Var P = ãᵀRã + ½ tr(BRBR) + ⅙ ⟨C, R^{⊗3} C⟩,   ã = a + ½ C:R.
//! ```
//!
//! A general precision `H = [A C; Cᵀ D]` is first decoupled by
//! `y = η − D⁻¹Cᵀl`, which leaves `η` with covariance `D⁻¹` and the retained
//! block with precision `A − CD⁻¹Cᵀ`. By the tower property and the law of
//! total variance, eliminating blocks one after another gives the same
//! final coefficient `J = E Q + ½ Var P` as eliminating them together, so
//! spatial, Fourier-tail, separator and temporal blocks are one operation
//! applied to different index sets.
//!
//! A negative or complex contour direction in `D` is handled by the same
//! algebra as a formal Gaussian; the elimination reports the inertia of `D`
//! and the caller supplies the contour phase. Tensors are dense: this is the
//! exact reference for small cores and separators, not a compressed
//! representation.

use crate::{linalg, SiError};

/// A cubic and a quartic log polynomial over `n` variables, as symmetric
/// row-major tensors in Taylor form.
#[derive(Debug, Clone, PartialEq)]
pub struct LogJet {
    pub n: usize,
    /// `P_k` for `k = 0..=3`, each of `n^k` entries.
    pub p: [Vec<f64>; 4],
    /// `Q_k` for `k = 0..=4`, each of `n^k` entries.
    pub q: [Vec<f64>; 5],
}

/// The result of integrating out one block.
#[derive(Debug, Clone)]
pub struct Elimination {
    /// The jet over the retained variables, in their given order.
    pub jet: LogJet,
    /// The retained precision `A − C D⁻¹ Cᵀ`, row-major.
    pub schur: Vec<f64>,
    /// `log |det D|` of the eliminated block.
    pub log_abs_det: f64,
    /// Negative eigenvalues of `D`, for the caller's contour phase.
    pub negative: usize,
}

fn tensor_len(n: usize, k: usize) -> usize {
    n.pow(k as u32)
}

impl LogJet {
    /// The zero jet over `n` variables.
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            p: std::array::from_fn(|k| vec![0.; tensor_len(n, k)]),
            q: std::array::from_fn(|k| vec![0.; tensor_len(n, k)]),
        }
    }

    /// Add `coeff · Π_j ξ_{idx_j}` to `P` (odd = true) or `Q`, spreading the
    /// coefficient over the symmetric Taylor tensor of order `idx.len()`.
    pub fn add_monomial(&mut self, odd: bool, idx: &[usize], coeff: f64) -> Result<(), SiError> {
        let k = idx.len();
        if (odd && k > 3) || k > 4 || idx.iter().any(|&i| i >= self.n) || !coeff.is_finite() {
            return Err(SiError::value("invalid log-jet monomial"));
        }
        let n = self.n;
        let t = if odd { &mut self.p[k] } else { &mut self.q[k] };
        // Each of the k! orderings adds coeff; the Taylor 1/k! then returns
        // exactly coeff times the monomial.
        for perm in permutations(k) {
            let flat = perm.iter().fold(0, |acc, &a| acc * n + idx[a]);
            t[flat] += coeff;
        }
        Ok(())
    }

    fn check(&self) -> Result<(), SiError> {
        let n = self.n;
        let ok = self
            .p
            .iter()
            .enumerate()
            .all(|(k, t)| t.len() == tensor_len(n, k))
            && self
                .q
                .iter()
                .enumerate()
                .all(|(k, t)| t.len() == tensor_len(n, k))
            && self
                .p
                .iter()
                .chain(&self.q)
                .flatten()
                .all(|x| x.is_finite());
        if ok {
            Ok(())
        } else {
            Err(SiError::value(
                "log jet tensors have the wrong shape or are not finite",
            ))
        }
    }

    /// `P(x)` and `Q(x)`.
    pub fn eval(&self, x: &[f64]) -> (f64, f64) {
        let poly = |ts: &[Vec<f64>]| {
            let mut total = 0.;
            let mut fact = 1.;
            for (k, t) in ts.iter().enumerate() {
                if k > 0 {
                    fact *= k as f64;
                }
                total += contract_all(t, self.n, k, x) / fact;
            }
            total
        };
        (poly(&self.p), poly(&self.q))
    }

    /// The jet in new variables `ζ`, with `ξ = M ζ` and `M` of shape
    /// `n × new` row-major.
    pub fn transform(&self, m: &[f64], new: usize) -> Result<Self, SiError> {
        self.check()?;
        if m.len() != self.n * new || m.iter().any(|x| !x.is_finite()) {
            return Err(SiError::value("log jet transform has the wrong shape"));
        }
        Ok(Self {
            n: new,
            p: std::array::from_fn(|k| transform_tensor(&self.p[k], self.n, k, m, new)),
            q: std::array::from_fn(|k| transform_tensor(&self.q[k], self.n, k, m, new)),
        })
    }

    /// Integrate out every variable not in `keep` under the Gaussian of
    /// precision `h` (`n × n`, symmetric, row-major). The eliminated block
    /// must be nonsingular; a negative direction is allowed and counted.
    pub fn eliminate(&self, h: &[f64], keep: &[usize]) -> Result<Elimination, SiError> {
        self.check()?;
        let n = self.n;
        if h.len() != n * n || h.iter().any(|x| !x.is_finite()) {
            return Err(SiError::value("log jet precision has the wrong shape"));
        }
        let mut seen = vec![false; n];
        for &i in keep {
            if i >= n || seen[i] {
                return Err(SiError::value(
                    "retained indices repeat or are out of range",
                ));
            }
            seen[i] = true;
        }
        let elim: Vec<usize> = (0..n).filter(|&i| !seen[i]).collect();
        let (r, m) = (keep.len(), elim.len());
        let a = slice(h, n, &[keep, keep]);
        let c = slice(h, n, &[keep, &elim]);
        let d = slice(h, n, &[&elim, &elim]);
        let (cov, log_abs_det, negative) = if m == 0 {
            (vec![], 0., 0)
        } else {
            let (w, v) = linalg::eigh(&d, m)?;
            let hi = w.iter().fold(0_f64, |acc, x| acc.max(x.abs()));
            let lo = w.iter().fold(f64::INFINITY, |acc, x| acc.min(x.abs()));
            if !(lo > m as f64 * f64::EPSILON * hi) {
                return Err(SiError::runtime("eliminated precision block is singular"));
            }
            let mut cov = vec![0.; m * m];
            for (k, wk) in w.iter().enumerate() {
                for i in 0..m {
                    for j in 0..m {
                        cov[i * m + j] += v[i * m + k] * v[j * m + k] / wk;
                    }
                }
            }
            let ld = w
                .iter()
                .map(|x| rgsafemath_core::ln_certified(x.abs()))
                .sum();
            (cov, ld, w.iter().filter(|x| **x < 0.).count())
        };
        // G = D⁻¹ Cᵀ (m × r); y = η − G l.
        let mut g = vec![0.; m * r];
        for i in 0..m {
            for cc in 0..r {
                g[i * r + cc] = (0..m).map(|j| cov[i * m + j] * c[cc * m + j]).sum();
            }
        }
        let mut schur = a;
        for x in 0..r {
            for y in 0..r {
                schur[x * r + y] -= (0..m).map(|i| c[x * m + i] * g[i * r + y]).sum::<f64>();
            }
        }
        let st = transpose(&schur, r);
        for (s, t) in schur.iter_mut().zip(st) {
            *s = 0.5 * (*s + t);
        }
        // ξ_old = M ζ with ζ = (l, η).
        let mut mm = vec![0.; n * n];
        for (cc, &i) in keep.iter().enumerate() {
            mm[i * n + cc] = 1.;
        }
        for (k, &i) in elim.iter().enumerate() {
            mm[i * n + r + k] = 1.;
            for cc in 0..r {
                mm[i * n + cc] = -g[k * r + cc];
            }
        }
        let jet = self.transform(&mm, n)?.eliminate_independent(r, &cov)?;
        Ok(Elimination {
            jet,
            schur,
            log_abs_det,
            negative,
        })
    }

    /// The NLO log coefficient `J = E Q + ½ Var P` under precision `h`.
    pub fn nlo(&self, h: &[f64]) -> Result<f64, SiError> {
        Ok(self.eliminate(h, &[])?.jet.q[0][0])
    }

    /// Integrate out variables `r..n`, which are independent of `0..r` with
    /// covariance `cov` (`m × m`, `m = n − r`).
    pub fn eliminate_independent(&self, r: usize, cov: &[f64]) -> Result<Self, SiError> {
        self.check()?;
        let n = self.n;
        if r > n || cov.len() != (n - r) * (n - r) {
            return Err(SiError::value(
                "independent elimination has the wrong shape",
            ));
        }
        let m = n - r;
        let l: Vec<usize> = (0..r).collect();
        let e: Vec<usize> = (r..n).collect();
        let (l, e) = (l.as_slice(), e.as_slice());
        let rr = cov;
        let p = &self.p;
        let q = &self.q;
        let t1l = slice(&p[1], n, &[l]);
        let t1e = slice(&p[1], n, &[e]);
        let t2ll = slice(&p[2], n, &[l, l]);
        let t2el = slice(&p[2], n, &[e, l]);
        let t2ee = slice(&p[2], n, &[e, e]);
        let t3lll = slice(&p[3], n, &[l, l, l]);
        let t3ell = slice(&p[3], n, &[e, l, l]);
        let t3eel = slice(&p[3], n, &[e, e, l]);
        let t3eee = slice(&p[3], n, &[e, e, e]);
        let q1l = slice(&q[1], n, &[l]);
        let q2ll = slice(&q[2], n, &[l, l]);
        let q2ee = slice(&q[2], n, &[e, e]);
        let q3lll = slice(&q[3], n, &[l, l, l]);
        let q3lee = slice(&q[3], n, &[l, e, e]);
        let q4llll = slice(&q[4], n, &[l, l, l, l]);
        let q4llee = slice(&q[4], n, &[l, l, e, e]);
        let q4eeee = slice(&q[4], n, &[e, e, e, e]);
        let dot_r = |t: &[f64], lead: usize| -> Vec<f64> {
            // Contract the last two (eliminated) indices of t with R.
            (0..lead)
                .map(|a| (0..m * m).map(|ij| t[a * m * m + ij] * rr[ij]).sum())
                .collect()
        };

        // E P.
        let p0 = p[0][0] + 0.5 * dot_r(&t2ee, 1)[0];
        let t3lee: Vec<f64> = reorder_last_to_first(&t3eel, m * m, r);
        let trp: Vec<f64> = dot_r(&t3lee, r);
        let mut p1 = t1l;
        for (x, y) in p1.iter_mut().zip(&trp) {
            *x += 0.5 * y;
        }

        // E Q.
        let mut q0 = q[0][0] + 0.5 * dot_r(&q2ee, 1)[0];
        let q4r: Vec<f64> = dot_r(&q4eeee, m * m);
        q0 += 0.125 * (0..m * m).map(|ij| q4r[ij] * rr[ij]).sum::<f64>();
        let mut q1 = q1l;
        for (x, y) in q1.iter_mut().zip(dot_r(&q3lee, r)) {
            *x += 0.5 * y;
        }
        let mut q2 = q2ll;
        for (x, y) in q2.iter_mut().zip(dot_r(&q4llee, r * r)) {
            *x += 0.5 * y;
        }
        let mut q3 = q3lll;
        let mut q4 = q4llll;

        // ½ Var P as a polynomial in l: v0 + v1·l + lᵀV2l + V3[l³] + V4[l⁴].
        let cr = dot_r(&t3eee, m);
        let alpha0: Vec<f64> = (0..m).map(|i| t1e[i] + 0.5 * cr[i]).collect();
        let ra0: Vec<f64> = (0..m)
            .map(|i| (0..m).map(|j| rr[i * m + j] * alpha0[j]).sum())
            .collect();
        let mut v0: f64 = alpha0.iter().zip(&ra0).map(|(x, y)| x * y).sum();
        let mut v1 = vec![0.; r];
        let mut v2 = vec![0.; r * r];
        let mut v3 = vec![0.; r * r * r];
        let mut v4 = vec![0.; r * r * r * r];
        // R A1, (m × r), and R A2, (m × r × r).
        let ra1: Vec<f64> = (0..m * r)
            .map(|jc| {
                let (j, cc) = (jc / r, jc % r);
                (0..m).map(|i| rr[j * m + i] * t2el[i * r + cc]).sum()
            })
            .collect();
        let ra2: Vec<f64> = (0..m * r * r)
            .map(|jef| {
                let (j, ef) = (jef / (r * r), jef % (r * r));
                (0..m).map(|i| rr[j * m + i] * t3ell[i * r * r + ef]).sum()
            })
            .collect();
        for cc in 0..r {
            v1[cc] += 2. * (0..m).map(|i| ra0[i] * t2el[i * r + cc]).sum::<f64>();
            for dd in 0..r {
                v2[cc * r + dd] += (0..m)
                    .map(|j| t2el[j * r + cc] * ra1[j * r + dd])
                    .sum::<f64>()
                    + (0..m)
                        .map(|i| ra0[i] * t3ell[(i * r + cc) * r + dd])
                        .sum::<f64>();
                for ee in 0..r {
                    v3[(cc * r + dd) * r + ee] += (0..m)
                        .map(|j| ra1[j * r + cc] * t3ell[(j * r + dd) * r + ee])
                        .sum::<f64>();
                    for ff in 0..r {
                        v4[((cc * r + dd) * r + ee) * r + ff] += 0.25
                            * (0..m)
                                .map(|j| t3ell[(j * r + cc) * r + dd] * ra2[(j * r + ee) * r + ff])
                                .sum::<f64>();
                    }
                }
            }
        }
        // ½ tr(BRBR), B = B0 + Σ_c B1_c l_c.
        let x0 = matmul(&t2ee, rr, m);
        let xc: Vec<Vec<f64>> = (0..r)
            .map(|cc| {
                let b1: Vec<f64> = (0..m * m).map(|ij| t3eel[ij * r + cc]).collect();
                matmul(&b1, rr, m)
            })
            .collect();
        v0 += 0.5 * trace_prod(&x0, &x0, m);
        for cc in 0..r {
            v1[cc] += trace_prod(&x0, &xc[cc], m);
            for dd in 0..r {
                v2[cc * r + dd] += 0.5 * trace_prod(&xc[cc], &xc[dd], m);
            }
        }
        // ⅙ ⟨C, R^{⊗3} C⟩.
        let rc = transform_tensor(&t3eee, m, 3, rr, m);
        v0 += t3eee.iter().zip(&rc).map(|(x, y)| x * y).sum::<f64>() / 6.;

        // Add ½ Var P in Taylor form: k! · ½ · sym(V_k).
        q0 += 0.5 * v0;
        for (x, y) in q1.iter_mut().zip(&v1) {
            *x += 0.5 * y;
        }
        for (k, (dst, v)) in [
            (2, (&mut q2, &v2)),
            (3, (&mut q3, &v3)),
            (4, (&mut q4, &v4)),
        ] {
            let scale = 0.5 * (1..=k).product::<usize>() as f64;
            for (x, y) in dst.iter_mut().zip(symmetrize(v, r, k)) {
                *x += scale * y;
            }
        }
        // P stays cubic: its quadratic and cubic retained parts are unchanged.
        let out = Self {
            n: r,
            p: [vec![p0], p1, t2ll, t3lll],
            q: [vec![q0], q1, q2, q3, q4],
        };
        out.check()?;
        Ok(out)
    }
}

/// The NLO coefficient of a one-variable saddle with curvature `f2`, third
/// and fourth derivatives `f3`, `f4`, and log-amplitude derivatives `b1`,
/// `b2`: the one-variable case of [`LogJet::nlo`]. With `F` the on-shell
/// action along the period and `B` the leading canonical amplitude, this is
/// the temporal term of the fixed-energy first correction, with no finite
/// difference in the period. A negative `f2` is the inverse-Laplace
/// direction, taken as a formal Gaussian.
pub fn scalar_nlo(f2: f64, f3: f64, f4: f64, b1: f64, b2: f64) -> f64 {
    (b1 * b1 + b2) / (2. * f2) - b1 * f3 / (2. * f2 * f2) - f4 / (8. * f2 * f2)
        + 5. * f3 * f3 / (24. * f2 * f2 * f2)
}

/// `E p(ξ)²` under `N(0, h⁻¹)` for a Taylor polynomial `ts` (degrees
/// `0..ts.len()`), from its Wiener–Hermite chaos expansion.
///
/// In whitened coordinates `ξ = Mζ`, `MMᵀ = h⁻¹`, the Taylor term
/// `T_n[ζ^n]/n!` splits into Hermite tensors, and the chaos kernel of order
/// `m` is `f_m = Σ_j tr^j T_{m+2j} / (j! 2^j m!)`, `tr` contracting one
/// index pair with the identity. Chaos orthogonality then gives
/// `‖p‖² = Σ_m m! ‖f_m‖²_F`, the norm in which a compressed representation
/// reports what it discarded. `h` must be positive: a signed contour needs
/// its own latent map, which this does not supply.
pub fn chaos_norm_sq(ts: &[Vec<f64>], n: usize, h: &[f64]) -> Result<f64, SiError> {
    if h.len() != n * n
        || ts
            .iter()
            .enumerate()
            .any(|(k, t)| t.len() != tensor_len(n, k))
        || ts.iter().flatten().chain(h).any(|x| !x.is_finite())
    {
        return Err(SiError::value("chaos norm input has the wrong shape"));
    }
    if n == 0 {
        let c: f64 = ts.first().map_or(0., |t| t[0]);
        return Ok(c * c);
    }
    let (w, v) = linalg::eigh(h, n)?;
    if w.iter().any(|x| !(*x > 0.)) {
        return Err(SiError::value("the chaos norm needs a positive precision"));
    }
    let m: Vec<f64> = (0..n * n).map(|ia| v[ia] / w[ia % n].sqrt()).collect();
    let white: Vec<Vec<f64>> = ts
        .iter()
        .enumerate()
        .map(|(k, t)| transform_tensor(t, n, k, &m, n))
        .collect();
    let degree = ts.len();
    let mut total = 0.;
    for order in 0..degree {
        let mut f = vec![0.; tensor_len(n, order)];
        let mut j = 0;
        let mut fact_j = 1.;
        while order + 2 * j < degree {
            if j > 0 {
                fact_j *= j as f64;
            }
            let mut t = white[order + 2 * j].clone();
            for step in 0..j {
                t = partial_trace(&t, n, order + 2 * (j - step));
            }
            let scale = 1. / (fact_j * 2f64.powi(j as i32));
            for (fi, ti) in f.iter_mut().zip(&t) {
                *fi += scale * ti;
            }
            j += 1;
        }
        let fact_m: f64 = (1..=order).map(|x| x as f64).product();
        // f holds m! f_m, so m! ‖f_m‖² = ‖f‖² / m!.
        total += f.iter().map(|x| x * x).sum::<f64>() / fact_m;
    }
    Ok(total)
}

/// The certified change of `J = E Q + ½ Var P` when a representation
/// replaces `(P, Q)` by `(P̃, Q̃)`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompressionBound {
    /// `‖P − P̃‖` in the chaos norm.
    pub e1: f64,
    /// `‖Q − Q̃‖` in the chaos norm.
    pub e2: f64,
    /// `‖P‖` and `‖P̃‖`.
    pub norm_p: f64,
    pub norm_p_tilde: f64,
    /// `e2 + ½ e1 (‖P‖ + ‖P̃‖)`.
    pub bound: f64,
}

/// Bound `|J(P,Q) − J(P̃,Q̃)|` under `N(0, h⁻¹)`.
///
/// Centering is an orthogonal projection, so
/// `Var P − Var P̃ = E[Π(P−P̃) Π(P+P̃)]` and Cauchy–Schwarz gives
/// `|ΔJ| ≤ e2 + ½ e1 (‖P‖ + ‖P̃‖)`. Exact elimination leaves `J`
/// unchanged, so along an elimination tree with truncations the bounds of
/// the truncations add, with no factor for the depth of the tree.
pub fn compression_bound(
    exact: &LogJet,
    compressed: &LogJet,
    h: &[f64],
) -> Result<CompressionBound, SiError> {
    exact.check()?;
    compressed.check()?;
    let n = exact.n;
    if compressed.n != n {
        return Err(SiError::value("compared log jets differ in size"));
    }
    let diff = |a: &[Vec<f64>], b: &[Vec<f64>]| -> Vec<Vec<f64>> {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.iter().zip(y).map(|(u, v)| u - v).collect())
            .collect()
    };
    let e1 = chaos_norm_sq(&diff(&exact.p, &compressed.p), n, h)?.sqrt();
    let e2 = chaos_norm_sq(&diff(&exact.q, &compressed.q), n, h)?.sqrt();
    let norm_p = chaos_norm_sq(&exact.p, n, h)?.sqrt();
    let norm_p_tilde = chaos_norm_sq(&compressed.p, n, h)?.sqrt();
    Ok(CompressionBound {
        e1,
        e2,
        norm_p,
        norm_p_tilde,
        bound: e2 + 0.5 * e1 * (norm_p + norm_p_tilde),
    })
}

/// Nelson (1973) Gaussian hypercontractivity intermediate `L²` bound on the
/// retained quartic polynomial `Q'` after conditional elimination when `P` has
/// degree `≤ 3` (`‖p‖₄ ≤ 3^{3/2} ‖p‖₂`, giving the exact theorem constant `3³ = 27`):
///
/// ```text
/// ‖Q' − Q̃'‖₂ ≤ e₂ + 27 e₁ (‖P‖₂ + ‖P̃‖₂).
/// ```
pub fn nelson_intermediate_q_bound(cb: &CompressionBound) -> f64 {
    cb.e2 + 27.0 * cb.e1 * (cb.norm_p + cb.norm_p_tilde)
}

/// One compression stage inside a multi-step elimination tree.
#[derive(Debug, Clone, PartialEq)]
pub struct TelescopingStage {
    /// Human-readable label for the truncation site.
    pub stage: String,
    /// Local chaos-norm compression bound in the retained Gaussian at this stage.
    pub compression: CompressionBound,
    /// Nelson intermediate `L²` bound `e₂ + 27 e₁ (‖P‖₂ + ‖P̃‖₂)`.
    pub nelson_q_bound: f64,
}

/// Dimension-free telescoping compression ledger across an arbitrary sequence
/// of exact conditional Gaussian eliminations interspersed with polynomial
/// truncations.
///
/// Because exact elimination leaves `J(P, Q) = E Q + ½ Var P` strictly
/// invariant, the global error in the final NLO coefficient is bounded by the
/// plain sum of the per-truncation bounds with no depth-dependent amplification:
///
/// ```text
/// |Γ_exact − Γ_compressed| ≤ Σ_i [e_{2,i} + ½ e_{1,i} (M_i + M̃_i)].
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TelescopingLedger {
    pub stages: Vec<TelescopingStage>,
}

impl TelescopingLedger {
    pub fn new() -> Self {
        Self { stages: Vec::new() }
    }

    /// Record a truncation from `exact` to `compressed` in retained precision `h`.
    pub fn record(
        &mut self,
        stage: impl Into<String>,
        exact: &LogJet,
        compressed: &LogJet,
        h: &[f64],
    ) -> Result<CompressionBound, SiError> {
        let cb = compression_bound(exact, compressed, h)?;
        let nelson_q_bound = nelson_intermediate_q_bound(&cb);
        self.stages.push(TelescopingStage {
            stage: stage.into(),
            compression: cb.clone(),
            nelson_q_bound,
        });
        Ok(cb)
    }

    /// Global depth-free telescoping upper bound on `|Γ_exact − Γ_compressed|`.
    pub fn total_bound(&self) -> f64 {
        self.stages.iter().map(|s| s.compression.bound).sum()
    }
}

/// Result of the two-solve on-shell temporal reduction for a joint space–time
/// action `S(q, τ)` (`q ∈ ℝ^m`, scalar `τ`), computing `F''`, `F'''`, `F''''`,
/// log-determinant derivatives `(b₁, b₂)`, canonical `Γ_c`, and temporal `Γ_time`
/// without any finite difference in period `τ`.
#[derive(Debug, Clone, PartialEq)]
pub struct OnShellTemporalNlo {
    /// On-shell tangent `z = dq_*/dτ = −G b`.
    pub z_tangent: Vec<f64>,
    /// Second on-shell derivative `y = d²q_*/dτ² = −G w`.
    pub y_accel: Vec<f64>,
    /// On-shell Schur second derivative `F'' = c − bᵀ G b`.
    pub f2: f64,
    /// On-shell third derivative `F'''`.
    pub f3: f64,
    /// On-shell fourth derivative `F'''' = S^{(4)}[u⁴] − 3 wᵀ G w`.
    pub f4: f64,
    /// First derivative of the leading spatial log-amplitude `b₁ = (ln B)' = −½ tr(G Ḣ)`.
    pub b1: f64,
    /// Second derivative of the leading spatial log-amplitude `b₂ = (ln B)'' = −½ [tr(G Ḧ) − tr(G Ḣ G Ḣ)]`.
    pub b2: f64,
    /// Canonical spatial NLO `Γ_c` at fixed `τ`.
    pub gamma_canonical: f64,
    /// Scalar temporal NLO `Γ_time = scalar_nlo(F'', F''', F'''', b₁, b₂)`.
    pub gamma_time: f64,
    /// Total joint NLO `Γ_c + Γ_time`.
    pub gamma_total: f64,
}

/// Evaluate the two-solve on-shell temporal inversion of a joint `(q, τ)` action
/// where `q` occupies indices `0..m` and `τ` occupies index `m` in the
/// `(m + 1)`-variable joint Hessian `h_joint` and `LogJet` `jet_joint`
/// (with constant bare amplitude, `p[1] = 0`, `q[2] = 0`).
///
/// Uses only two `m × m` solves `z = −G b` and `y = −G w` to construct
/// `(F'', F''', F'''', b₁, b₂)` and `Γ_time`, matching joint `(q, τ)` Gaussian
/// elimination exactly without finite differences in `τ`.
pub fn on_shell_temporal_nlo(
    jet_joint: &LogJet,
    h_joint: &[f64],
) -> Result<OnShellTemporalNlo, SiError> {
    jet_joint.check()?;
    let n = jet_joint.n;
    if n < 2 || h_joint.len() != n * n {
        return Err(SiError::value(
            "on_shell_temporal_nlo requires n = m + 1 >= 2 and n x n Hessian",
        ));
    }
    if jet_joint.p[0].iter().any(|&v| v != 0.0)
        || jet_joint.p[2].iter().any(|&v| v != 0.0)
        || jet_joint.q[1].iter().any(|&v| v != 0.0)
        || jet_joint.q[3].iter().any(|&v| v != 0.0)
    {
        return Err(SiError::value(
            "on_shell_temporal_nlo requires physical parity (odd P, even Q)",
        ));
    }
    let m = n - 1;
    let mut h_qq = vec![0.0; m * m];
    let mut b = vec![0.0; m];
    for i in 0..m {
        for j in 0..m {
            h_qq[i * m + j] = h_joint[i * n + j];
        }
        b[i] = h_joint[i * n + m];
    }
    let c = h_joint[m * n + m];

    // Solve 1: z = −G b (so u = [z; 1] is the on-shell tangent).
    let g_b = linalg::solve(&h_qq, m, &b)?;
    let z_tangent: Vec<f64> = g_b.iter().map(|&v| -v).collect();
    let f2 = c + b
        .iter()
        .zip(&z_tangent)
        .map(|(bi, zi)| bi * zi)
        .sum::<f64>();
    if !f2.is_finite() || f2.abs() < 1e-14 {
        return Err(SiError::runtime("singular on-shell temporal curvature F''"));
    }

    let mut u = Vec::with_capacity(n);
    u.extend_from_slice(&z_tangent);
    u.push(1.0);

    // Note: LogJet stores P_3 = −S^{(3)} and Q_4 = −S^{(4)}.
    let p3 = &jet_joint.p[3];
    let q4 = &jet_joint.q[4];

    // F''' = S^{(3)}[u, u, u] = −P_3[u, u, u].
    let mut f3 = 0.0;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                f3 -= p3[(i * n + j) * n + k] * u[i] * u[j] * u[k];
            }
        }
    }

    // w_i = S^{(3)}[e_i, u, u] = S_{qττ} + 2 S_{qqτ} z + S_{qqq}[z, z].
    let mut w = vec![0.0; m];
    for i in 0..m {
        let mut s = 0.0;
        for j in 0..n {
            for k in 0..n {
                s -= p3[(i * n + j) * n + k] * u[j] * u[k];
            }
        }
        w[i] = s;
    }

    // Solve 2: y = −G w.
    let g_w = linalg::solve(&h_qq, m, &w)?;
    let y_accel: Vec<f64> = g_w.iter().map(|&v| -v).collect();
    let w_g_w: f64 = w.iter().zip(&g_w).map(|(wi, gwi)| wi * gwi).sum();

    // S^{(4)}[u, u, u, u] = −Q_4[u, u, u, u].
    let mut s4_uuuu = 0.0;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    s4_uuuu -= q4[((i * n + j) * n + k) * n + l] * u[i] * u[j] * u[k] * u[l];
                }
            }
        }
    }
    let f4 = s4_uuuu - 3.0 * w_g_w;

    // Spatial covariance G = H_qq^{-1} for Ḣ = S^{(3)}_{qq}[u] and Ḧ = S^{(4)}_{qq}[u, u] + S^{(3)}_{qq}[y].
    let g_mat = linalg::solve_columns(&h_qq, m, &linalg::eye(m), m)?;
    let mut h_dot = vec![0.0; m * m];
    let mut h_ddot = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            let mut hd = 0.0;
            for k in 0..n {
                hd -= p3[(i * n + j) * n + k] * u[k];
            }
            h_dot[i * m + j] = hd;

            let mut hdd = 0.0;
            for k in 0..n {
                for l in 0..n {
                    hdd -= q4[((i * n + j) * n + k) * n + l] * u[k] * u[l];
                }
            }
            for k in 0..m {
                hdd -= p3[(i * n + j) * n + k] * y_accel[k];
            }
            h_ddot[i * m + j] = hdd;
        }
    }

    // b1 = −½ tr(G Ḣ), b2 = −½ [tr(G Ḧ) − tr(G Ḣ G Ḣ)].
    let mut tr_g_hdot = 0.0;
    let mut tr_g_hddot = 0.0;
    for i in 0..m {
        for j in 0..m {
            tr_g_hdot += g_mat[i * m + j] * h_dot[j * m + i];
            tr_g_hddot += g_mat[i * m + j] * h_ddot[j * m + i];
        }
    }
    let mut g_hdot = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            let mut s = 0.0;
            for k in 0..m {
                s += g_mat[i * m + k] * h_dot[k * m + j];
            }
            g_hdot[i * m + j] = s;
        }
    }
    let mut tr_gh_sq = 0.0;
    for i in 0..m {
        for j in 0..m {
            tr_gh_sq += g_hdot[i * m + j] * g_hdot[j * m + i];
        }
    }
    // Include any bare linear/quadratic amplitude derivatives along u = (z, 1) and y = (y_accel, 0).
    let mut bare_b1 = 0.0;
    for i in 0..n {
        bare_b1 += jet_joint.p[1][i] * u[i];
    }
    let mut bare_b2 = 0.0;
    for i in 0..m {
        bare_b2 += jet_joint.p[1][i] * y_accel[i];
    }
    for i in 0..n {
        for j in 0..n {
            bare_b2 += jet_joint.q[2][i * n + j] * u[i] * u[j];
        }
    }
    let b1 = bare_b1 - 0.5 * tr_g_hdot;
    let b2 = bare_b2 - 0.5 * (tr_g_hddot - tr_gh_sq);

    // Canonical spatial NLO at fixed τ (restrict jet_joint to 0..m).
    let mut jet_q = LogJet::zeros(m);
    jet_q.q[0][0] = jet_joint.q[0][0];
    for i in 0..m {
        jet_q.p[1][i] = jet_joint.p[1][i];
        for j in 0..m {
            jet_q.q[2][i * m + j] = jet_joint.q[2][i * n + j];
            for k in 0..m {
                jet_q.p[3][(i * m + j) * m + k] = p3[(i * n + j) * n + k];
                for l in 0..m {
                    jet_q.q[4][((i * m + j) * m + k) * m + l] = q4[((i * n + j) * n + k) * n + l];
                }
            }
        }
    }
    let gamma_canonical = jet_q.nlo(&h_qq)?;
    let gamma_time = scalar_nlo(f2, f3, f4, b1, b2);

    Ok(OnShellTemporalNlo {
        z_tangent,
        y_accel,
        f2,
        f3,
        f4,
        b1,
        b2,
        gamma_canonical,
        gamma_time,
        gamma_total: gamma_canonical + gamma_time,
    })
}

/// Contract the first two indices of an order-`k` tensor.
fn partial_trace(t: &[f64], n: usize, k: usize) -> Vec<f64> {
    let rest = tensor_len(n, k - 2);
    (0..rest)
        .map(|r| (0..n).map(|i| t[(i * n + i) * rest + r]).sum())
        .collect()
}

fn permutations(k: usize) -> Vec<Vec<usize>> {
    if k == 0 {
        return vec![vec![]];
    }
    let mut out = Vec::new();
    for p in permutations(k - 1) {
        for pos in 0..k {
            let mut q = p.clone();
            q.insert(pos, k - 1);
            out.push(q);
        }
    }
    out
}

fn slice(t: &[f64], n: usize, sets: &[&[usize]]) -> Vec<f64> {
    let dims: Vec<usize> = sets.iter().map(|s| s.len()).collect();
    let total: usize = dims.iter().product();
    let mut out = vec![0.; total];
    let mut idx = vec![0; sets.len()];
    for (o, x) in out.iter_mut().enumerate() {
        let mut rem = o;
        for a in (0..sets.len()).rev() {
            idx[a] = rem % dims[a];
            rem /= dims[a];
        }
        let flat = (0..sets.len()).fold(0, |acc, a| acc * n + sets[a][idx[a]]);
        *x = t[flat];
    }
    out
}

fn mode_product(t: &[f64], dims: &[usize], mode: usize, m: &[f64], new: usize) -> Vec<f64> {
    let old = dims[mode];
    let left: usize = dims[..mode].iter().product();
    let right: usize = dims[mode + 1..].iter().product();
    let mut out = vec![0.; left * new * right];
    for a in 0..left {
        for j in 0..old {
            for i in 0..new {
                let w = m[j * new + i];
                if w == 0. {
                    continue;
                }
                for b in 0..right {
                    out[(a * new + i) * right + b] += w * t[(a * old + j) * right + b];
                }
            }
        }
    }
    out
}

fn transform_tensor(t: &[f64], n: usize, k: usize, m: &[f64], new: usize) -> Vec<f64> {
    let mut dims = vec![n; k];
    let mut cur = t.to_vec();
    for mode in 0..k {
        cur = mode_product(&cur, &dims, mode, m, new);
        dims[mode] = new;
    }
    cur
}

fn contract_all(t: &[f64], n: usize, k: usize, x: &[f64]) -> f64 {
    let mut cur = t.to_vec();
    for _ in 0..k {
        let rows = cur.len() / n;
        cur = (0..rows)
            .map(|a| (0..n).map(|j| cur[a * n + j] * x[j]).sum())
            .collect();
    }
    cur[0]
}

fn symmetrize(t: &[f64], n: usize, k: usize) -> Vec<f64> {
    let perms = permutations(k);
    let total = tensor_len(n, k);
    let mut out = vec![0.; total];
    let mut idx = vec![0; k];
    for (o, x) in out.iter_mut().enumerate() {
        let mut rem = o;
        for a in (0..k).rev() {
            idx[a] = rem % n;
            rem /= n;
        }
        *x = perms
            .iter()
            .map(|p| t[p.iter().fold(0, |acc, &a| acc * n + idx[a])])
            .sum::<f64>()
            / perms.len() as f64;
    }
    out
}

/// `t` of shape (A, B) row-major as (B, A).
fn reorder_last_to_first(t: &[f64], a: usize, b: usize) -> Vec<f64> {
    let mut out = vec![0.; a * b];
    for i in 0..a {
        for j in 0..b {
            out[j * a + i] = t[i * b + j];
        }
    }
    out
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    reorder_last_to_first(a, n, n)
}

fn matmul(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.; m * m];
    for i in 0..m {
        for k in 0..m {
            let x = a[i * m + k];
            for j in 0..m {
                out[i * m + j] += x * b[k * m + j];
            }
        }
    }
    out
}

fn trace_prod(x: &[f64], y: &[f64], m: usize) -> f64 {
    (0..m)
        .map(|i| (0..m).map(|j| x[i * m + j] * y[j * m + i]).sum::<f64>())
        .sum()
}

/// Add a `LogJet` over `src_n` variables into `dst` (over `dst_n` variables)
/// by placing variable `a` of `src` at `map[a]` in `dst`.
fn add_embedded_jet(dst: &mut LogJet, src: &LogJet, map: &[usize]) {
    let sn = src.n;
    let dn = dst.n;
    dst.p[0][0] += src.p[0][0];
    dst.q[0][0] += src.q[0][0];
    for a in 0..sn {
        let da = map[a];
        dst.p[1][da] += src.p[1][a];
        dst.q[1][da] += src.q[1][a];
        for b in 0..sn {
            let db = map[b];
            dst.p[2][da * dn + db] += src.p[2][a * sn + b];
            dst.q[2][da * dn + db] += src.q[2][a * sn + b];
            for c in 0..sn {
                let dc = map[c];
                let s3 = (a * sn + b) * sn + c;
                let d3 = (da * dn + db) * dn + dc;
                dst.p[3][d3] += src.p[3][s3];
                dst.q[3][d3] += src.q[3][s3];
                for e in 0..sn {
                    let de = map[e];
                    dst.q[4][d3 * dn + de] += src.q[4][s3 * sn + e];
                }
            }
        }
    }
}

/// Add an `sn × sn` matrix `src` into `dn × dn` matrix `dst` under index map `map`.
fn add_embedded_mat(dst: &mut [f64], dn: usize, src: &[f64], sn: usize, map: &[usize]) {
    for i in 0..sn {
        let di = map[i];
        for j in 0..sn {
            dst[di * dn + map[j]] += src[i * sn + j];
        }
    }
}

/// A chain or periodic ring of `m` sites, each of dimension `d`, carrying
/// nearest-neighbor precision couplings and local (plus optional cross-site)
/// cubic/quartic log jets.
#[derive(Debug, Clone)]
pub struct ChainNloProblem {
    /// Dimension `d` per site.
    pub d: usize,
    /// Local symmetric `d × d` Hessian blocks `H_{i,i}`, length `m`.
    pub site_hess: Vec<Vec<f64>>,
    /// Nearest-neighbor `d × d` off-diagonal Hessian blocks `H_{i, (i+1) % m}`.
    /// Length `m - 1` when `periodic == false`, length `m` when `periodic == true`.
    pub edge_hess: Vec<Vec<f64>>,
    /// Local `d`-variable cubic/quartic log jets, length `m`.
    pub site_jets: Vec<LogJet>,
    /// Optional `2d`-variable cross-site log jets on `(site i, site (i+1)%m)`.
    pub edge_jets: Option<Vec<LogJet>>,
    /// Whether site `m - 1` couples back to site `0`.
    pub periodic: bool,
}

/// One associative edge factor over two `d`-dimensional boundary sites
/// `(left, right)`, closed under exact Gaussian Schur elimination.
#[derive(Debug, Clone)]
pub struct ChainEdgeFactor {
    /// Dimension `d` of each endpoint.
    pub d: usize,
    /// Symmetric `(2d) × (2d)` effective precision over `(left, right)`.
    pub hess: Vec<f64>,
    /// Effective cubic/quartic `LogJet` over `(left, right)` (degree ≤ 4).
    pub jet: LogJet,
    /// Accumulated `ln |det D|` of all eliminated interior sites.
    pub log_abs_det: f64,
    /// Accumulated negative eigenvalues of eliminated interior sites.
    pub negative: usize,
}

/// Result of eliminating an entire chain or periodic ring.
#[derive(Debug, Clone)]
pub struct ChainElimination {
    /// Connected NLO cumulant `J = E Q + ½ Var P`.
    pub nlo: f64,
    /// Expected odd polynomial `E P`.
    pub mean_p: f64,
    /// Total `ln |det H|`.
    pub log_abs_det: f64,
    /// Total negative eigenvalues of `H`.
    pub negative: usize,
}

impl ChainEdgeFactor {
    /// Associatively compose `(i, k)` with `(k, j)` by integrating out the
    /// shared middle site `k` via exact Wiener-chaos Gaussian elimination.
    ///
    /// Because the connected cumulant cancels degree six, the output is again
    /// a cubic/quartic `ChainEdgeFactor` over `(i, j)`.
    pub fn compose(&self, rhs: &Self) -> Result<Self, SiError> {
        if self.d != rhs.d {
            return Err(SiError::value("edge factors must share site dimension d"));
        }
        let d = self.d;
        let n3 = 3 * d;
        // Layout of the 3d local workspace: [left i (0..d), right j (d..2d), middle k (2d..3d)].
        let mut h = vec![0.0; n3 * n3];
        let mut jet = LogJet::zeros(n3);
        let map_lhs: Vec<usize> = (0..d).chain(2 * d..3 * d).collect();
        let map_rhs: Vec<usize> = (2 * d..3 * d).chain(d..2 * d).collect();
        add_embedded_mat(&mut h, n3, &self.hess, 2 * d, &map_lhs);
        add_embedded_mat(&mut h, n3, &rhs.hess, 2 * d, &map_rhs);
        add_embedded_jet(&mut jet, &self.jet, &map_lhs);
        add_embedded_jet(&mut jet, &rhs.jet, &map_rhs);
        let keep: Vec<usize> = (0..2 * d).collect();
        let elim = jet.eliminate(&h, &keep)?;
        Ok(Self {
            d,
            hess: elim.schur,
            jet: elim.jet,
            log_abs_det: self.log_abs_det + rhs.log_abs_det + elim.log_abs_det,
            negative: self.negative + rhs.negative + elim.negative,
        })
    }
}

impl ChainNloProblem {
    fn validate(&self) -> Result<usize, SiError> {
        let m = self.site_hess.len();
        if self.d == 0 || m < 2 {
            return Err(SiError::value(
                "chain elimination requires d >= 1 and at least 2 sites",
            ));
        }
        let need_edges = if self.periodic { m } else { m - 1 };
        if self.edge_hess.len() != need_edges || self.site_jets.len() != m {
            return Err(SiError::value("chain site/edge lengths do not match"));
        }
        if let Some(ej) = &self.edge_jets {
            if ej.len() != need_edges {
                return Err(SiError::value("edge_jets length does not match edge_hess"));
            }
        }
        let dd = self.d * self.d;
        for (h, j) in self.site_hess.iter().zip(&self.site_jets) {
            if h.len() != dd || j.n != self.d {
                return Err(SiError::value("site Hessian or jet dimension mismatch"));
            }
        }
        for e in &self.edge_hess {
            if e.len() != dd {
                return Err(SiError::value("edge Hessian dimension mismatch"));
            }
        }
        if let Some(ej) = &self.edge_jets {
            for j in ej {
                if j.n != 2 * self.d {
                    return Err(SiError::value("edge jet dimension must be 2*d"));
                }
            }
        }
        Ok(m)
    }

    /// Build the `m - 1` open-chain edge factors `(i, i + 1)` with site `i`'s
    /// local factor placed on edge `i` (and site `m - 1`'s local factor placed
    /// on the final edge `m - 2`).
    fn build_open_factors(&self) -> Result<Vec<ChainEdgeFactor>, SiError> {
        let m = self.validate()?;
        let d = self.d;
        let n2 = 2 * d;
        let left_map: Vec<usize> = (0..d).collect();
        let right_map: Vec<usize> = (d..n2).collect();
        let mut factors = Vec::with_capacity(m - 1);
        for i in 0..(m - 1) {
            let mut h = vec![0.0; n2 * n2];
            let mut jet = LogJet::zeros(n2);
            // Attach site i to the left endpoint of edge i.
            add_embedded_mat(&mut h, n2, &self.site_hess[i], d, &left_map);
            add_embedded_jet(&mut jet, &self.site_jets[i], &left_map);
            // Attach site m - 1 to the right endpoint of the last edge.
            if i == m - 2 {
                add_embedded_mat(&mut h, n2, &self.site_hess[m - 1], d, &right_map);
                add_embedded_jet(&mut jet, &self.site_jets[m - 1], &right_map);
            }
            // Off-diagonal coupling H_{i, i+1} and its transpose.
            for r in 0..d {
                for c in 0..d {
                    let v = self.edge_hess[i][r * d + c];
                    h[r * n2 + (d + c)] += v;
                    h[(d + c) * n2 + r] += v;
                }
            }
            if let Some(ej) = &self.edge_jets {
                add_embedded_jet(&mut jet, &ej[i], &(0..n2).collect::<Vec<_>>());
            }
            factors.push(ChainEdgeFactor {
                d,
                hess: h,
                jet,
                log_abs_det: 0.0,
                negative: 0,
            });
        }
        Ok(factors)
    }

    fn finish_boundary(&self, mut boundary: ChainEdgeFactor) -> Result<ChainElimination, SiError> {
        let m = self.site_hess.len();
        let d = self.d;
        let n2 = 2 * d;
        // For a periodic ring, add the closing edge (m - 1, 0) between right (m-1) and left (0).
        if self.periodic {
            let wrap = &self.edge_hess[m - 1];
            for r in 0..d {
                for c in 0..d {
                    let v = wrap[r * d + c];
                    // wrap[r, c] = H_{m-1, 0}[r, c], with m-1 in d..2d and 0 in 0..d.
                    boundary.hess[(d + r) * n2 + c] += v;
                    boundary.hess[c * n2 + (d + r)] += v;
                }
            }
            if let Some(ej) = &self.edge_jets {
                // edge_jets[m-1] is ordered (site m-1, site 0) -> map to (right d..2d, left 0..d).
                let wrap_map: Vec<usize> = (d..n2).chain(0..d).collect();
                add_embedded_jet(&mut boundary.jet, &ej[m - 1], &wrap_map);
            }
        }
        let done = boundary.jet.eliminate(&boundary.hess, &[])?;
        Ok(ChainElimination {
            nlo: done.jet.q[0][0],
            mean_p: done.jet.p[0][0],
            log_abs_det: boundary.log_abs_det + done.log_abs_det,
            negative: boundary.negative + done.negative,
        })
    }

    /// Assemble the full dense `(m d) × (m d)` precision and `LogJet` (only
    /// intended for small validation problems).
    pub fn to_dense(&self) -> Result<(Vec<f64>, LogJet), SiError> {
        let m = self.validate()?;
        let d = self.d;
        let n = m * d;
        let mut h = vec![0.0; n * n];
        let mut jet = LogJet::zeros(n);
        for i in 0..m {
            let map: Vec<usize> = (i * d..(i + 1) * d).collect();
            add_embedded_mat(&mut h, n, &self.site_hess[i], d, &map);
            add_embedded_jet(&mut jet, &self.site_jets[i], &map);
        }
        let n_edges = if self.periodic { m } else { m - 1 };
        for i in 0..n_edges {
            let j = (i + 1) % m;
            for r in 0..d {
                for c in 0..d {
                    let v = self.edge_hess[i][r * d + c];
                    h[(i * d + r) * n + (j * d + c)] += v;
                    h[(j * d + c) * n + (i * d + r)] += v;
                }
            }
            if let Some(ej) = &self.edge_jets {
                let map: Vec<usize> = (i * d..(i + 1) * d).chain(j * d..(j + 1) * d).collect();
                add_embedded_jet(&mut jet, &ej[i], &map);
            }
        }
        Ok((h, jet))
    }
}

/// Eliminate a chain or periodic ring sequentially (left-to-right sweep),
/// touching only `3d`-variable local jets at each step (`O(m)` cost in sites).
pub fn eliminate_chain_sequential(prob: &ChainNloProblem) -> Result<ChainElimination, SiError> {
    let mut factors = prob.build_open_factors()?.into_iter();
    let mut acc = factors
        .next()
        .ok_or_else(|| SiError::value("chain has no edges"))?;
    for next in factors {
        acc = acc.compose(&next)?;
    }
    prob.finish_boundary(acc)
}

/// Eliminate a chain or periodic ring via a balanced binary elimination tree
/// (depth `⌈log₂ m⌉`, each level's pairs independent), verifying associative
/// invariance of Wiener-chaos Gaussian closure.
pub fn eliminate_chain_tree(prob: &ChainNloProblem) -> Result<ChainElimination, SiError> {
    let mut level = prob.build_open_factors()?;
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut iter = level.into_iter();
        while let Some(a) = iter.next() {
            if let Some(b) = iter.next() {
                next.push(a.compose(&b)?);
            } else {
                next.push(a);
            }
        }
        level = next;
    }
    let root = level
        .into_iter()
        .next()
        .ok_or_else(|| SiError::value("chain has no edges"))?;
    prob.finish_boundary(root)
}

/// Uncoupled per-site partial average ignoring off-diagonal Schur couplings
/// and cross-site mixed diagrams, useful to quantify what exact Gaussian Schur
/// elimination recovers.
pub fn naive_block_diagonal_nlo(prob: &ChainNloProblem) -> Result<f64, SiError> {
    let m = prob.validate()?;
    let mut total = 0.0;
    for i in 0..m {
        total += prob.site_jets[i].nlo(&prob.site_hess[i])?;
    }
    Ok(total)
}

/// Zero-mean Gaussian expectation `E[Q(x)]` for a symmetric degree-≤4 Taylor
/// jet `q = [q0, q1, q2, q3, q4]` under `x ~ N(0, cov)` (row-major `n × n`).
fn gaussian_expectation_q(q: &[Vec<f64>; 5], n: usize, cov: &[f64]) -> f64 {
    let mut acc = q[0][0];
    // ½ Σ_{a,b} q2[a,b] cov[a,b].
    let mut s2 = 0.0;
    for a in 0..n {
        for b in 0..n {
            s2 += q[2][a * n + b] * cov[a * n + b];
        }
    }
    acc += 0.5 * s2;
    // ⅛ Σ_{a,b,c,d} q4[a,b,c,d] cov[a,b] cov[c,d] (symmetric q4, 3/24 = 1/8).
    let mut s4 = 0.0;
    for a in 0..n {
        for b in 0..n {
            let cab = cov[a * n + b];
            let ab = (a * n + b) * n;
            for c in 0..n {
                let abc = (ab + c) * n;
                for d in 0..n {
                    s4 += q[4][abc + d] * cab * cov[c * n + d];
                }
            }
        }
    }
    acc + 0.125 * s4
}

/// Tree node saved during Pass 1 of the scalar-terminal two-pass elimination
/// (carries ONLY odd cubic `P` upward; quartic messages are NEVER propagated).
struct ScalarTerminalNode {
    /// `D⁻¹` (`d × d`) of eliminated middle site `k`.
    d_inv: Vec<f64>,
    /// Conditional regression matrix `W = −D⁻¹ Cᵀ` (`d × 2d`, row-major).
    w_reg: Vec<f64>,
    /// Local variance contribution `½ Var_k(P_in)` as a degree-≤4 polynomial in `(i, j)`.
    var_local_q: [Vec<f64>; 5],
    /// Left child `(i, k)` index in `nodes` (if internal) or leaf edge index.
    left: ScalarChild,
    /// Right child `(k, j)` index in `nodes` (if internal) or leaf edge index.
    right: ScalarChild,
}

#[derive(Clone, Copy)]
enum ScalarChild {
    Leaf(usize),
    Node(usize),
}

struct UpwardOddFactor {
    hess: Vec<f64>,
    /// Odd-only jet (`q` is identically zero; NEVER populated or propagated).
    p_only: LogJet,
    log_abs_det: f64,
    negative: usize,
    child: ScalarChild,
}

/// Two-pass selected-covariance scalar-terminal chain/ring elimination.
///
/// Pass 1 (upward binary tree): propagates **only** the `2d × 2d` Schur
/// precision and the odd cubic polynomial `P` (degree ≤ 3); local variance
/// polynomials `½ Var_k(P)` stay on their tree node and zero quartic tensors
/// are ever transmitted upward.
///
/// Pass 2 (downward Takahashi selected-covariance recursion): recovers the
/// exact marginal Gaussian covariance `Σ` on every tree node, leaf edge, and
/// site, evaluating `E[Q_local]` and `E[½ Var_k(P)]` as linear scalar
/// contractions. Matches `eliminate_chain_tree` to machine precision while
/// eliminating all upward quartic message passing.
pub fn eliminate_chain_scalar_terminal(
    prob: &ChainNloProblem,
) -> Result<ChainElimination, SiError> {
    let m = prob.validate()?;
    let d = prob.d;
    let n2 = 2 * d;
    let left_map: Vec<usize> = (0..d).collect();
    let right_map: Vec<usize> = (d..n2).collect();

    // Build leaf odd-only factors (q stays zero) while recording original leaf Q polynomials.
    let mut level: Vec<UpwardOddFactor> = Vec::with_capacity(m - 1);
    let mut leaf_q: Vec<[Vec<f64>; 5]> = Vec::with_capacity(m - 1);
    for i in 0..(m - 1) {
        let mut h = vec![0.0; n2 * n2];
        let mut p_only = LogJet::zeros(n2);
        let mut q_hold = LogJet::zeros(n2);

        add_embedded_mat(&mut h, n2, &prob.site_hess[i], d, &left_map);
        add_embedded_jet(&mut q_hold, &prob.site_jets[i], &left_map);
        if i == m - 2 {
            add_embedded_mat(&mut h, n2, &prob.site_hess[m - 1], d, &right_map);
            add_embedded_jet(&mut q_hold, &prob.site_jets[m - 1], &right_map);
        }
        for r in 0..d {
            for c in 0..d {
                let v = prob.edge_hess[i][r * d + c];
                h[r * n2 + (d + c)] += v;
                h[(d + c) * n2 + r] += v;
            }
        }
        if let Some(ej) = &prob.edge_jets {
            add_embedded_jet(&mut q_hold, &ej[i], &(0..n2).collect::<Vec<_>>());
        }
        // Move only odd P into upward factor; keep Q strictly local at the leaf.
        p_only.p = q_hold.p;
        leaf_q.push(q_hold.q);
        level.push(UpwardOddFactor {
            hess: h,
            p_only,
            log_abs_det: 0.0,
            negative: 0,
            child: ScalarChild::Leaf(i),
        });
    }

    // Pass 1: upward binary tree carrying ONLY odd P.
    let mut nodes: Vec<ScalarTerminalNode> = Vec::new();
    let n3 = 3 * d;
    let map_lhs: Vec<usize> = (0..d).chain(2 * d..3 * d).collect();
    let map_rhs: Vec<usize> = (2 * d..3 * d).chain(d..2 * d).collect();
    let keep_2d: Vec<usize> = (0..n2).collect();

    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut iter = level.into_iter();
        while let Some(lhs) = iter.next() {
            if let Some(rhs) = iter.next() {
                let mut h = vec![0.0; n3 * n3];
                let mut jet_p_only = LogJet::zeros(n3);
                add_embedded_mat(&mut h, n3, &lhs.hess, n2, &map_lhs);
                add_embedded_mat(&mut h, n3, &rhs.hess, n2, &map_rhs);
                add_embedded_jet(&mut jet_p_only, &lhs.p_only, &map_lhs);
                add_embedded_jet(&mut jet_p_only, &rhs.p_only, &map_rhs);

                // Extract D = H_{kk} (d × d) and C^T = H_{k, (i,j)} (d × 2d) for Takahashi pass.
                let mut d_mat = vec![0.0; d * d];
                let mut ct_mat = vec![0.0; d * n2];
                for r in 0..d {
                    for c in 0..d {
                        d_mat[r * d + c] = h[(2 * d + r) * n3 + (2 * d + c)];
                    }
                    for c in 0..n2 {
                        ct_mat[r * n2 + c] = h[(2 * d + r) * n3 + c];
                    }
                }
                let d_inv = linalg::solve_columns(&d_mat, d, &linalg::eye(d), d)?;
                let mut w_reg = linalg::solve_columns(&d_mat, d, &ct_mat, n2)?;
                for v in &mut w_reg {
                    *v = -*v;
                }

                // Eliminate middle site k with Q = 0 -> elim.jet.p is P', elim.jet.q is ½ Var_k(P).
                let elim = jet_p_only.eliminate(&h, &keep_2d)?;
                let mut next_p = LogJet::zeros(n2);
                next_p.p = elim.jet.p;

                let node_id = nodes.len();
                nodes.push(ScalarTerminalNode {
                    d_inv,
                    w_reg,
                    var_local_q: elim.jet.q,
                    left: lhs.child,
                    right: rhs.child,
                });
                next.push(UpwardOddFactor {
                    hess: elim.schur,
                    p_only: next_p,
                    log_abs_det: lhs.log_abs_det + rhs.log_abs_det + elim.log_abs_det,
                    negative: lhs.negative + rhs.negative + elim.negative,
                    child: ScalarChild::Node(node_id),
                });
            } else {
                next.push(lhs);
            }
        }
        level = next;
    }

    let mut root = level
        .into_iter()
        .next()
        .ok_or_else(|| SiError::value("chain has no edges"))?;

    // Close periodic ring on root boundary (0, m-1) if periodic.
    let mut wrap_q: Option<[Vec<f64>; 5]> = None;
    if prob.periodic {
        let wrap = &prob.edge_hess[m - 1];
        for r in 0..d {
            for c in 0..d {
                let v = wrap[r * d + c];
                root.hess[(d + r) * n2 + c] += v;
                root.hess[c * n2 + (d + r)] += v;
            }
        }
        if let Some(ej) = &prob.edge_jets {
            let mut q_wrap = LogJet::zeros(n2);
            let wrap_map: Vec<usize> = (d..n2).chain(0..d).collect();
            add_embedded_jet(&mut q_wrap, &ej[m - 1], &wrap_map);
            for k in 0..4 {
                for (dst, &src) in root.p_only.p[k].iter_mut().zip(&q_wrap.p[k]) {
                    *dst += src;
                }
            }
            wrap_q = Some(q_wrap.q);
        }
    }

    // Root terminal elimination: gives ½ Var(P_root), E[P], root log_abs_det, inertia, and Σ_root.
    let root_done = root.p_only.eliminate(&root.hess, &[])?;
    let cov_root = linalg::solve_columns(&root.hess, n2, &linalg::eye(n2), n2)?;

    let mut total_nlo = root_done.jet.q[0][0];
    if let Some(wq) = &wrap_q {
        total_nlo += gaussian_expectation_q(wq, n2, &cov_root);
    }

    // Pass 2: downward Takahashi selected-covariance recursion.
    let mut stack: Vec<(ScalarChild, Vec<f64>)> = vec![(root.child, cov_root)];
    while let Some((child, cov_ij)) = stack.pop() {
        match child {
            ScalarChild::Leaf(edge_idx) => {
                total_nlo += gaussian_expectation_q(&leaf_q[edge_idx], n2, &cov_ij);
            }
            ScalarChild::Node(node_idx) => {
                let node = &nodes[node_idx];
                // Accumulate E[½ Var_k(P)] using marginal covariance on (i, j).
                total_nlo += gaussian_expectation_q(&node.var_local_q, n2, &cov_ij);

                // Recover joint marginal covariance on (i, j, k):
                // Cov(k, (i,j)) = W Σ_ij (d × 2d), Cov(k, k) = D⁻¹ + W Σ_ij Wᵀ (d × d).
                let mut w_sig = vec![0.0; d * n2];
                for r in 0..d {
                    for c in 0..n2 {
                        let mut s = 0.0;
                        for t in 0..n2 {
                            s += node.w_reg[r * n2 + t] * cov_ij[t * n2 + c];
                        }
                        w_sig[r * n2 + c] = s;
                    }
                }
                let mut cov_kk = node.d_inv.clone();
                for r in 0..d {
                    for c in 0..d {
                        let mut s = 0.0;
                        for t in 0..n2 {
                            s += w_sig[r * n2 + t] * node.w_reg[c * n2 + t];
                        }
                        cov_kk[r * d + c] += s;
                    }
                }

                // Assemble child marginal covariances: left = (i, k), right = (k, j).
                let mut cov_left = vec![0.0; n2 * n2];
                let mut cov_right = vec![0.0; n2 * n2];
                for r in 0..d {
                    for c in 0..d {
                        // Left (i, k): (0..d, 0..d) = Σ_ii, (0..d, d..2d) = Σ_ik = (W Σ_ij)ᵀ_{i,k}
                        cov_left[r * n2 + c] = cov_ij[r * n2 + c];
                        cov_left[r * n2 + (d + c)] = w_sig[c * n2 + r];
                        cov_left[(d + r) * n2 + c] = w_sig[r * n2 + c];
                        cov_left[(d + r) * n2 + (d + c)] = cov_kk[r * d + c];

                        // Right (k, j): (0..d, 0..d) = Σ_kk, (0..d, d..2d) = Σ_kj, (d..2d, d..2d) = Σ_jj
                        cov_right[r * n2 + c] = cov_kk[r * d + c];
                        cov_right[r * n2 + (d + c)] = w_sig[r * n2 + (d + c)];
                        cov_right[(d + r) * n2 + c] = w_sig[c * n2 + (d + r)];
                        cov_right[(d + r) * n2 + (d + c)] = cov_ij[(d + r) * n2 + (d + c)];
                    }
                }
                stack.push((node.left, cov_left));
                stack.push((node.right, cov_right));
            }
        }
    }

    Ok(ChainElimination {
        nlo: total_nlo,
        mean_p: root_done.jet.p[0][0],
        log_abs_det: root.log_abs_det + root_done.log_abs_det,
        negative: root.negative + root_done.negative,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
        }
    }

    fn random_jet(rng: &mut Lcg, n: usize) -> LogJet {
        let mut jet = LogJet::zeros(n);
        for k in 0..=4 {
            let mut draw = || -> Vec<f64> {
                let raw: Vec<f64> = (0..tensor_len(n, k)).map(|_| rng.next()).collect();
                symmetrize(&raw, n, k)
            };
            if k <= 3 {
                jet.p[k] = draw();
            }
            jet.q[k] = draw();
        }
        jet
    }

    fn random_precision(rng: &mut Lcg, n: usize) -> Vec<f64> {
        let b: Vec<f64> = (0..n * n).map(|_| rng.next()).collect();
        let mut h = vec![0.; n * n];
        for i in 0..n {
            for j in 0..n {
                h[i * n + j] = (0..n).map(|k| b[i * n + k] * b[j * n + k]).sum::<f64>() * 0.5;
            }
            h[i * n + i] += 1.5;
        }
        h
    }

    /// Probabilists' Gauss–Hermite nodes and weights, exact to degree 2k−1.
    fn hermite(k: usize) -> (Vec<f64>, Vec<f64>) {
        let mut jm = vec![0.; k * k];
        for i in 1..k {
            let s = (i as f64).sqrt();
            jm[i * k + i - 1] = s;
            jm[(i - 1) * k + i] = s;
        }
        let (x, v) = linalg::eigh(&jm, k).unwrap();
        let w = (0..k).map(|a| v[a] * v[a]).collect();
        (x, w)
    }

    /// E Q + ½ Var P under N(0, h⁻¹) by tensor Gauss–Hermite quadrature.
    fn brute_nlo(jet: &LogJet, h: &[f64]) -> f64 {
        let n = jet.n;
        let (w, v) = linalg::eigh(h, n).unwrap();
        let (x, wt) = hermite(6);
        let (mut ep, mut ep2, mut eq) = (0., 0., 0.);
        let total = 6usize.pow(n as u32);
        for o in 0..total {
            let mut rem = o;
            let mut z = vec![0.; n];
            let mut weight = 1.;
            for zi in z.iter_mut() {
                *zi = x[rem % 6];
                weight *= wt[rem % 6];
                rem /= 6;
            }
            let xi: Vec<f64> = (0..n)
                .map(|i| (0..n).map(|a| v[i * n + a] * z[a] / w[a].sqrt()).sum())
                .collect();
            let (pv, qv) = jet.eval(&xi);
            ep += weight * pv;
            ep2 += weight * pv * pv;
            eq += weight * qv;
        }
        eq + 0.5 * (ep2 - ep * ep)
    }

    /// E p² under N(0, h⁻¹) by tensor Gauss–Hermite quadrature.
    fn brute_norm_sq(ts: &[Vec<f64>], n: usize, h: &[f64]) -> f64 {
        let mut jet = LogJet::zeros(n);
        for (k, t) in ts.iter().enumerate() {
            jet.q[k] = t.clone();
        }
        let (w, v) = linalg::eigh(h, n).unwrap();
        let (x, wt) = hermite(6);
        let mut total = 0.;
        for o in 0..6usize.pow(n as u32) {
            let mut rem = o;
            let mut z = vec![0.; n];
            let mut weight = 1.;
            for zi in z.iter_mut() {
                *zi = x[rem % 6];
                weight *= wt[rem % 6];
                rem /= 6;
            }
            let xi: Vec<f64> = (0..n)
                .map(|i| (0..n).map(|a| v[i * n + a] * z[a] / w[a].sqrt()).sum())
                .collect();
            let (_, qv) = jet.eval(&xi);
            total += weight * qv * qv;
        }
        total
    }

    #[test]
    fn the_chaos_norm_is_the_gaussian_second_moment() {
        let mut rng = Lcg(21);
        for n in [1, 2, 3] {
            let jet = random_jet(&mut rng, n);
            let h = random_precision(&mut rng, n);
            for ts in [&jet.p[..], &jet.q[..]] {
                let got = chaos_norm_sq(ts, n, &h).unwrap();
                let want = brute_norm_sq(ts, n, &h);
                assert!(
                    (got - want).abs() <= 1e-11 * want.max(1.),
                    "{n}: {got} {want}"
                );
            }
        }
        let bad = [1.0, 0.0, 0.0, -1.0];
        assert!(chaos_norm_sq(&LogJet::zeros(2).q, 2, &bad).is_err());
    }

    #[test]
    fn a_truncation_moves_the_nlo_coefficient_within_its_bound() {
        let mut rng = Lcg(33);
        let n = 3;
        let jet = random_jet(&mut rng, n);
        let h = random_precision(&mut rng, n);
        for scale in [1e-1, 1e-3, 1e-6] {
            let mut cut = jet.clone();
            // Drop the smallest-weight variable's cubic couplings and perturb
            // the quartic, as a rank truncation would.
            for (i, x) in cut.p[3].iter_mut().enumerate() {
                if i % n == n - 1 {
                    *x *= 1. - scale;
                }
            }
            let noise: Vec<f64> = (0..tensor_len(n, 4)).map(|_| scale * rng.next()).collect();
            let noise = symmetrize(&noise, n, 4);
            for (x, d) in cut.q[4].iter_mut().zip(&noise) {
                *x += d;
            }
            let moved = (jet.nlo(&h).unwrap() - cut.nlo(&h).unwrap()).abs();
            let b = compression_bound(&jet, &cut, &h).unwrap();
            assert!(
                moved <= b.bound * (1. + 1e-12),
                "{scale}: {moved} > {}",
                b.bound
            );
            assert!(b.e1 > 0. && b.e2 > 0.);
        }
        let same = compression_bound(&jet, &jet, &h).unwrap();
        assert_eq!(same.bound, 0.);
    }

    #[test]
    fn joint_elimination_matches_quadrature() {
        let mut rng = Lcg(7);
        for n in [1, 2, 4] {
            let jet = random_jet(&mut rng, n);
            let h = random_precision(&mut rng, n);
            let exact = brute_nlo(&jet, &h);
            let got = jet.nlo(&h).unwrap();
            assert!(
                (got - exact).abs() <= 1e-11 * exact.abs().max(1.),
                "{n}: {got} {exact}"
            );
        }
    }

    #[test]
    fn sequential_elimination_is_order_independent() {
        let mut rng = Lcg(31);
        let n = 4;
        let jet = random_jet(&mut rng, n);
        let h = random_precision(&mut rng, n);
        let joint = jet.nlo(&h).unwrap();
        let mut ld_joint = 0.;
        {
            let (w, _) = linalg::eigh(&h, n).unwrap();
            ld_joint += w.iter().map(|x| x.ln()).sum::<f64>();
        }
        for keep in [vec![0, 2], vec![3], vec![1, 2, 3], vec![2, 0]] {
            let first = jet.eliminate(&h, &keep).unwrap();
            let second = first.jet.eliminate(&first.schur, &[]).unwrap();
            let got = second.jet.q[0][0];
            assert!(
                (got - joint).abs() <= 1e-11 * joint.abs().max(1.),
                "{keep:?}: {got} {joint}"
            );
            // Determinants compose: log det H = log det D + log det S.
            let ld = first.log_abs_det + second.log_abs_det;
            assert!((ld - ld_joint).abs() < 1e-11);
            // The retained jet stays cubic/quartic and E P matches.
            let p_joint = jet.eliminate(&h, &[]).unwrap().jet.p[0][0];
            assert!((second.jet.p[0][0] - p_joint).abs() < 1e-11);
        }
    }

    #[test]
    fn retained_polynomial_matches_conditional_quadrature() {
        // With a block-diagonal precision, Q'(l) must equal E_η Q + ½ Var_η P
        // pointwise in l, so the closure into degree ≤ 4 is checked directly.
        let mut rng = Lcg(5);
        let (r, m) = (2, 2);
        let n = r + m;
        let jet = random_jet(&mut rng, n);
        let hm = random_precision(&mut rng, m);
        let mut h = vec![0.; n * n];
        for i in 0..r {
            h[i * n + i] = 1.;
        }
        for i in 0..m {
            for j in 0..m {
                h[(r + i) * n + r + j] = hm[i * m + j];
            }
        }
        let out = jet.eliminate(&h, &[0, 1]).unwrap().jet;
        for _ in 0..5 {
            let lv = [rng.next(), rng.next()];
            // Fix l and integrate η by quadrature.
            let (w, v) = linalg::eigh(&hm, m).unwrap();
            let (x, wt) = hermite(6);
            let (mut ep, mut ep2, mut eq) = (0., 0., 0.);
            for a in 0..6 {
                for b in 0..6 {
                    let z = [x[a], x[b]];
                    let eta: Vec<f64> = (0..m)
                        .map(|i| (0..m).map(|k| v[i * m + k] * z[k] / w[k].sqrt()).sum())
                        .collect();
                    let xi = [lv[0], lv[1], eta[0], eta[1]];
                    let (pv, qv) = jet.eval(&xi);
                    let ww = wt[a] * wt[b];
                    ep += ww * pv;
                    ep2 += ww * pv * pv;
                    eq += ww * qv;
                }
            }
            let (pl, ql) = out.eval(&lv);
            assert!((pl - ep).abs() < 1e-11 * ep.abs().max(1.));
            let want = eq + 0.5 * (ep2 - ep * ep);
            assert!(
                (ql - want).abs() < 1e-10 * want.abs().max(1.),
                "{ql} {want}"
            );
        }
    }

    #[test]
    fn symbolic_fixture_real_part() {
        // P = a x²y + b x y² + c y³ + f x, Q = h x⁴ + j x²y² − k y²z² + m z⁴ + n y²
        // under unit covariance: J = 3a²/2 + 3ac + 3b²/2 + bf + 15c²/2 + f²/2
        //                            + 3h + j − k + 3m + n.
        let (a, b, c, f, h, j, k, m, n) = (0.3, -0.7, 0.2, 1.1, 0.4, -0.5, 0.9, 0.25, -1.3);
        let mut jet = LogJet::zeros(3);
        let (x, y, z) = (0, 1, 2);
        jet.add_monomial(true, &[x, x, y], a).unwrap();
        jet.add_monomial(true, &[x, y, y], b).unwrap();
        jet.add_monomial(true, &[y, y, y], c).unwrap();
        jet.add_monomial(true, &[x], f).unwrap();
        jet.add_monomial(false, &[x, x, x, x], h).unwrap();
        jet.add_monomial(false, &[x, x, y, y], j).unwrap();
        jet.add_monomial(false, &[y, y, z, z], -k).unwrap();
        jet.add_monomial(false, &[z, z, z, z], m).unwrap();
        jet.add_monomial(false, &[y, y], n).unwrap();
        let want =
            1.5 * a * a + 3. * a * c + 1.5 * b * b + b * f + 7.5 * c * c + 0.5 * f * f + 3. * h + j
                - k
                + 3. * m
                + n;
        let eye = linalg::eye(3);
        assert!((jet.nlo(&eye).unwrap() - want).abs() < 1e-13);
        // y first, then z, then x, as in the fixture.
        let s1 = jet.eliminate(&eye, &[0, 2]).unwrap();
        let s2 = s1.jet.eliminate(&s1.schur, &[0]).unwrap();
        let s3 = s2.jet.eliminate(&s2.schur, &[]).unwrap();
        assert!((s3.jet.q[0][0] - want).abs() < 1e-13);
        // After y, z: P_yz = (b + f) x.
        assert!((s2.jet.p[1][0] - (b + f)).abs() < 1e-14);
    }

    #[test]
    fn scalar_nlo_is_the_one_variable_elimination() {
        for (f2, f3, f4, b1, b2) in [(1.7, 0.4, -0.9, 0.3, 1.1), (-0.6, 1.2, 0.5, -0.8, 0.2)] {
            let mut jet = LogJet::zeros(1);
            jet.p[1][0] = b1;
            jet.p[3][0] = -f3;
            jet.q[2][0] = b2;
            jet.q[4][0] = -f4;
            let got = jet.nlo(&[f2]).unwrap();
            let want = scalar_nlo(f2, f3, f4, b1, b2);
            assert!(
                (got - want).abs() < 1e-13 * want.abs().max(1.),
                "{got} {want}"
            );
        }
    }

    #[test]
    fn the_period_is_eliminated_last_on_its_inverse_laplace_direction() {
        // Joint (q, τ) jet of a fixed-energy integral: q positive, the
        // on-shell curvature F'' = c − bᵀH⁻¹b negative. Integrating q first
        // and then τ along its formal direction equals the joint formal
        // Gaussian, which is what a fixed-energy first correction needs.
        let mut rng = Lcg(41);
        let n = 3;
        let jet = random_jet(&mut rng, n);
        let mut h = random_precision(&mut rng, n);
        let (b0, b1) = (0.4, -0.3);
        h[2] = b0;
        h[6] = b0;
        h[5] = b1;
        h[7] = b1;
        h[8] = -1.1;
        let spatial = jet.eliminate(&h, &[2]).unwrap();
        assert_eq!(spatial.negative, 0);
        let f2 = spatial.schur[0];
        let hq = [h[0], h[1], h[3], h[4]];
        let x = linalg::solve(&hq, 2, &[b0, b1]).unwrap();
        assert!((f2 - (h[8] - b0 * x[0] - b1 * x[1])).abs() < 1e-14);
        assert!(f2 < 0.);
        let temporal = spatial.jet.eliminate(&spatial.schur, &[]).unwrap();
        assert_eq!(temporal.negative, 1);
        let joint = jet.eliminate(&h, &[]).unwrap();
        let (a, b) = (temporal.jet.q[0][0], joint.jet.q[0][0]);
        assert!((a - b).abs() <= 1e-11 * b.abs().max(1.), "{a} {b}");
        assert_eq!(joint.negative, 1);
    }

    #[test]
    fn signed_block_is_counted_and_formal() {
        let mut rng = Lcg(11);
        let jet = random_jet(&mut rng, 2);
        let h = vec![1.3, 0.2, 0.2, -0.8];
        let e = jet.eliminate(&h, &[0]).unwrap();
        assert_eq!(e.negative, 1);
        assert!(jet.eliminate(&vec![1., 0., 0., 0.], &[0]).is_err());
    }

    fn random_chain_problem(
        rng: &mut Lcg,
        m: usize,
        d: usize,
        periodic: bool,
        with_edge_jets: bool,
    ) -> ChainNloProblem {
        let mut site_hess = Vec::with_capacity(m);
        let mut site_jets = Vec::with_capacity(m);
        for _ in 0..m {
            let mut h = random_precision(rng, d);
            for i in 0..d {
                h[i * d + i] += 2.5;
            }
            site_hess.push(h);
            site_jets.push(random_jet(rng, d));
        }
        let n_edges = if periodic { m } else { m - 1 };
        let mut edge_hess = Vec::with_capacity(n_edges);
        for _ in 0..n_edges {
            let e: Vec<f64> = (0..d * d).map(|_| 0.45 * rng.next()).collect();
            edge_hess.push(e);
        }
        let edge_jets = if with_edge_jets {
            Some((0..n_edges).map(|_| random_jet(rng, 2 * d)).collect())
        } else {
            None
        };
        ChainNloProblem {
            d,
            site_hess,
            edge_hess,
            site_jets,
            edge_jets,
            periodic,
        }
    }

    #[test]
    fn chain_and_ring_tree_elimination_matches_dense_and_sequential() {
        let mut rng = Lcg(42);
        for (m, d, periodic, with_edges) in [
            (5, 1, false, false),
            (6, 1, true, true),
            (4, 2, false, true),
            (4, 2, true, false),
        ] {
            let prob = random_chain_problem(&mut rng, m, d, periodic, with_edges);
            let seq = eliminate_chain_sequential(&prob).unwrap();
            let tree = eliminate_chain_tree(&prob).unwrap();
            let (h_dense, jet_dense) = prob.to_dense().unwrap();
            let dense_done = jet_dense.eliminate(&h_dense, &[]).unwrap();

            assert!(
                (seq.nlo - dense_done.jet.q[0][0]).abs()
                    <= 1e-10 * dense_done.jet.q[0][0].abs().max(1.0),
                "seq vs dense ({m},{d},{periodic}): {} vs {}",
                seq.nlo,
                dense_done.jet.q[0][0]
            );
            assert!(
                (tree.nlo - dense_done.jet.q[0][0]).abs()
                    <= 1e-10 * dense_done.jet.q[0][0].abs().max(1.0),
                "tree vs dense ({m},{d},{periodic}): {} vs {}",
                tree.nlo,
                dense_done.jet.q[0][0]
            );
            assert!((seq.mean_p - dense_done.jet.p[0][0]).abs() <= 1e-11);
            assert!((tree.mean_p - dense_done.jet.p[0][0]).abs() <= 1e-11);
            assert!((seq.log_abs_det - dense_done.log_abs_det).abs() <= 1e-11);
            assert!((tree.log_abs_det - dense_done.log_abs_det).abs() <= 1e-11);
            assert_eq!(seq.negative, dense_done.negative);
            assert_eq!(tree.negative, dense_done.negative);

            // Verify partial averaging misses the mixed high-low diagrams.
            let naive = naive_block_diagonal_nlo(&prob).unwrap();
            assert!((naive - tree.nlo).abs() > 1e-3);
        }
    }

    #[test]
    fn large_ring_tree_elimination_matches_sequential_without_dense_tensors() {
        // m = 32 sites, d = 2 -> n = 64 variables (dense n^4 = 16.7M entries!),
        // yet chain/tree elimination touches only 3d = 6 variables per node.
        let mut rng = Lcg(99);
        let prob = random_chain_problem(&mut rng, 32, 2, true, false);
        let seq = eliminate_chain_sequential(&prob).unwrap();
        let tree = eliminate_chain_tree(&prob).unwrap();
        assert!(
            (seq.nlo - tree.nlo).abs() <= 1e-10 * tree.nlo.abs().max(1.0),
            "{} vs {}",
            seq.nlo,
            tree.nlo
        );
        assert!((seq.log_abs_det - tree.log_abs_det).abs() <= 1e-10);
        assert_eq!(seq.negative, tree.negative);

        // Two-pass selected-covariance scalar-terminal elimination (zero quartic upward messages)
        // must match tree elimination to machine precision on open & periodic rings.
        let scalar_term = eliminate_chain_scalar_terminal(&prob).unwrap();
        assert!(
            (scalar_term.nlo - tree.nlo).abs() <= 1e-10 * tree.nlo.abs().max(1.0),
            "scalar_terminal={} vs tree={}",
            scalar_term.nlo,
            tree.nlo
        );
        assert!((scalar_term.mean_p - tree.mean_p).abs() <= 1e-10);
        assert!((scalar_term.log_abs_det - tree.log_abs_det).abs() <= 1e-10);
        assert_eq!(scalar_term.negative, tree.negative);
    }

    #[test]
    fn scalar_terminal_matches_dense_with_edge_jets() {
        let mut rng = Lcg(155);
        for (m, d, periodic) in [(4, 2, false), (5, 2, true), (6, 1, true)] {
            let prob = random_chain_problem(&mut rng, m, d, periodic, true);
            let tree = eliminate_chain_tree(&prob).unwrap();
            let st = eliminate_chain_scalar_terminal(&prob).unwrap();
            assert!(
                (st.nlo - tree.nlo).abs() <= 1e-10 * tree.nlo.abs().max(1.0),
                "({m},{d},{periodic}): st={} vs tree={}",
                st.nlo,
                tree.nlo
            );
            assert!((st.mean_p - tree.mean_p).abs() <= 1e-11);
            assert!((st.log_abs_det - tree.log_abs_det).abs() <= 1e-11);
            assert_eq!(st.negative, tree.negative);
        }
    }

    #[test]
    fn telescoping_ledger_and_nelson_bound_certify_multi_stage_compressions() {
        let mut rng = Lcg(77);
        let n = 4;
        let h0 = random_precision(&mut rng, n);
        let exact0 = random_jet(&mut rng, n);
        let gamma_exact = exact0.nlo(&h0).unwrap();

        let mut ledger = TelescopingLedger::new();

        // Stage 1: compress jet in 4 variables by zeroing small mixed entries.
        let mut comp0 = exact0.clone();
        for x in comp0.p[3].iter_mut().chain(comp0.q[4].iter_mut()) {
            if x.abs() < 0.08 {
                *x = 0.0;
            }
        }
        let cb1 = ledger.record("stage1_4var", &exact0, &comp0, &h0).unwrap();

        // Eliminate variable 3 exactly on both exact and compressed streams.
        let e1_exact = exact0.eliminate(&h0, &[0, 1, 2]).unwrap();
        let e1_comp = comp0.eliminate(&h0, &[0, 1, 2]).unwrap();

        // Check Nelson hypercontractivity intermediate L² bound on retained Q' after stage 1:
        let q_diff: Vec<Vec<f64>> = e1_exact
            .jet
            .q
            .iter()
            .zip(&e1_comp.jet.q)
            .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x - y).collect())
            .collect();
        let actual_q_l2 = chaos_norm_sq(&q_diff, 3, &e1_exact.schur).unwrap().sqrt();
        let nelson_bound = nelson_intermediate_q_bound(&cb1);
        assert!(
            actual_q_l2 <= nelson_bound * (1.0 + 1e-12),
            "Nelson bound failed: {actual_q_l2} > {nelson_bound}"
        );

        // Stage 2: compress the 3-variable retained jet after exact elimination.
        let mut comp1 = e1_comp.jet.clone();
        for x in comp1.p[3].iter_mut().chain(comp1.q[4].iter_mut()) {
            if x.abs() < 0.06 {
                *x = 0.0;
            }
        }
        ledger
            .record("stage2_3var", &e1_comp.jet, &comp1, &e1_comp.schur)
            .unwrap();

        // Finish exact elimination of variables 0..3.
        let gamma_comp = comp1.nlo(&e1_comp.schur).unwrap();
        let actual_err = (gamma_exact - gamma_comp).abs();
        let bound = ledger.total_bound();
        assert!(
            actual_err <= bound * (1.0 + 1e-12),
            "telescoping bound failed: actual={actual_err} > bound={bound}"
        );
        assert!(actual_err > 1e-5);
    }

    #[test]
    fn on_shell_two_solve_temporal_nlo_matches_joint_space_time_elimination() {
        let mut rng = Lcg(131);
        // m = 3 spatial coordinates + 1 signed temporal coordinate τ (negative on-shell curvature).
        let n = 4;
        let mut h = random_precision(&mut rng, n);
        // Make the temporal diagonal negative so F'' < 0 (inverse Laplace saddle).
        h[(n - 1) * n + (n - 1)] = -2.4;
        // Physical stationary action jet: odd P = (p1, p3) and even Q = (q0, q2, q4).
        let mut jet = random_jet(&mut rng, n);
        jet.p[0].fill(0.0);
        jet.p[2].fill(0.0);
        jet.q[1].fill(0.0);
        jet.q[3].fill(0.0);

        let joint_gamma = jet.nlo(&h).unwrap();
        let two_solve = on_shell_temporal_nlo(&jet, &h).unwrap();
        assert!(two_solve.f2 < 0.0);
        assert!(
            (two_solve.gamma_total - joint_gamma).abs() <= 1e-12 * joint_gamma.abs().max(1.0),
            "two-solve {} vs joint {}",
            two_solve.gamma_total,
            joint_gamma
        );
    }
}
