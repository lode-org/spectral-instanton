//! Core-only signed cubic prefix. The bound covers exact-arithmetic TT
//! truncation, not floating-point roundoff or error in the Hill operator.
use crate::{linalg, SiError};
#[derive(Clone)]
struct Core {
    l: usize,
    n: usize,
    r: usize,
    a: Vec<f64>,
}
impl Core {
    fn new(l: usize, n: usize, r: usize) -> Self {
        Self {
            l,
            n,
            r,
            a: vec![0.; l * n * r],
        }
    }
    fn at(&self, i: usize, j: usize, k: usize) -> f64 {
        self.a[(i * self.n + j) * self.r + k]
    }
    fn set(&mut self, i: usize, j: usize, k: usize, x: f64) {
        self.a[(i * self.n + j) * self.r + k] = x;
    }
}
#[derive(Clone)]
struct Train([Core; 3]);
impl Train {
    fn cp(terms: &[(f64, Vec<f64>)], n: usize) -> Self {
        let r = terms.len().max(1);
        let mut x = [Core::new(1, n, r), Core::new(r, n, r), Core::new(r, n, 1)];
        for (k, (w, v)) in terms.iter().enumerate() {
            for (j, &z) in v.iter().enumerate() {
                x[0].set(0, j, k, w * z);
                x[1].set(k, j, k, z);
                x[2].set(k, j, 0, z);
            }
        }
        Self(x)
    }
    fn add(&self, b: &Self) -> Self {
        let a = &self.0;
        let b = &b.0;
        let mut out = [
            Core::new(1, a[0].n, a[0].r + b[0].r),
            Core::new(a[1].l + b[1].l, a[1].n, a[1].r + b[1].r),
            Core::new(a[2].l + b[2].l, a[2].n, 1),
        ];
        for k in 0..3 {
            for i in 0..a[k].l {
                for j in 0..a[k].n {
                    for h in 0..a[k].r {
                        out[k].set(i, j, h, a[k].at(i, j, h));
                    }
                }
            }
            let il = if k == 0 { 0 } else { a[k].l };
            let ir = if k == 2 { 0 } else { a[k].r };
            for i in 0..b[k].l {
                for j in 0..b[k].n {
                    for h in 0..b[k].r {
                        out[k].set(il + i, j, ir + h, b[k].at(i, j, h));
                    }
                }
            }
        }
        Self(out)
    }
    fn eval_with_scratch(&self, v: &[f64], prev: &mut Vec<f64>, next: &mut Vec<f64>) -> f64 {
        prev.clear();
        prev.push(1.0);
        for c in &self.0 {
            next.clear();
            next.resize(c.r, 0.0);
            for (i, &x) in prev.iter().enumerate() {
                if x == 0.0 {
                    continue;
                }
                let base_i = i * c.n;
                for (j, &y) in v.iter().enumerate() {
                    let xy = x * y;
                    if xy == 0.0 {
                        continue;
                    }
                    let row_start = (base_i + j) * c.r;
                    let row = &c.a[row_start..row_start + c.r];
                    for (o, &cij) in next.iter_mut().zip(row) {
                        *o += xy * cij;
                    }
                }
            }
            std::mem::swap(prev, next);
        }
        prev[0]
    }
    fn transport(&mut self, p: &[f64], d: usize) {
        if d == 0 {
            return;
        }
        use ndarray::linalg::general_mat_mul;
        use ndarray::{s, ArrayView2, ArrayViewMut2};
        let n = self.0[0].n;
        let Ok(p_view) = ArrayView2::from_shape((n, n), p) else {
            return;
        };
        let p_lead = p_view.slice(s![..d, ..d]);
        let qt = p_lead.t();
        let max_r = self.0.iter().map(|c| c.r).max().unwrap_or(0);
        let mut buf = vec![0.0; d * max_r];
        for c in &mut self.0 {
            let r = c.r;
            let stride = c.n * r;
            let lead = d * r;
            for i in 0..c.l {
                let slice = &mut c.a[i * stride..i * stride + lead];
                if let (Ok(src), Ok(mut dst)) = (
                    ArrayView2::from_shape((d, r), slice),
                    ArrayViewMut2::from_shape((d, r), &mut buf[..lead]),
                ) {
                    general_mat_mul(1.0, &qt, &src, 0.0, &mut dst);
                }
                slice.copy_from_slice(&buf[..lead]);
            }
        }
    }
    fn round(&mut self, tol: f64) -> Result<f64, SiError> {
        use ndarray::linalg::general_mat_mul;
        use ndarray::{ArrayView2, ArrayViewMut2};
        // Left orthogonalize by thin QR absorption (Oseledets TT-rounding).
        for i in 0..2 {
            let c = &self.0[i];
            let (l, n, r) = (c.l, c.n, c.r);
            let (q_mat, r_mat) = linalg::qr_thin(&c.a, l * n, r)?;
            let q = (l * n).min(r);
            let (next_n, next_r, b) = {
                let next = &self.0[i + 1];
                let next_cols = next.n * next.r;
                let mut b = vec![0.0; q * next_cols];
                let rv = ArrayView2::from_shape((q, r), &r_mat)
                    .map_err(|e| SiError::runtime(format!("tensor shape: {e}")))?;
                let nv = ArrayView2::from_shape((r, next_cols), &next.a)
                    .map_err(|e| SiError::runtime(format!("tensor shape: {e}")))?;
                let mut bv = ArrayViewMut2::from_shape((q, next_cols), &mut b)
                    .map_err(|e| SiError::runtime(format!("tensor shape: {e}")))?;
                general_mat_mul(1.0, &rv, &nv, 0.0, &mut bv);
                (next.n, next.r, b)
            };
            self.0[i] = Core {
                l,
                n,
                r: q,
                a: q_mat,
            };
            self.0[i + 1] = Core {
                l: q,
                n: next_n,
                r: next_r,
                a: b,
            };
        }
        let mut discarded = 0.;
        for i in (1..3).rev() {
            let c = &self.0[i];
            let (l, n, r) = (c.l, c.n, c.r);
            let (u, s, vt) = linalg::svd_full_thin(&c.a, l, n * r)?;
            let k_svd = s.len();
            let mut q = k_svd;
            let mut tail = 0.;
            while q > 1 && tail + s[q - 1] * s[q - 1] <= tol * tol / 2. {
                q -= 1;
                tail += s[q] * s[q];
            }
            discarded += tail;
            let mut us = vec![0.0; l * q];
            for h in 0..l {
                for j in 0..q {
                    us[h * q + j] = u[h * k_svd + j] * s[j];
                }
            }
            let (prev_l, prev_n, b) = {
                let prev = &self.0[i - 1];
                let prev_rows = prev.l * prev.n;
                let mut b = vec![0.0; prev_rows * q];
                let pv = ArrayView2::from_shape((prev_rows, l), &prev.a)
                    .map_err(|e| SiError::runtime(format!("tensor shape: {e}")))?;
                let usv = ArrayView2::from_shape((l, q), &us)
                    .map_err(|e| SiError::runtime(format!("tensor shape: {e}")))?;
                let mut bv = ArrayViewMut2::from_shape((prev_rows, q), &mut b)
                    .map_err(|e| SiError::runtime(format!("tensor shape: {e}")))?;
                general_mat_mul(1.0, &pv, &usv, 0.0, &mut bv);
                (prev.l, prev.n, b)
            };
            self.0[i] = Core {
                l: q,
                n,
                r,
                a: vt[..q * n * r].to_vec(),
            };
            self.0[i - 1] = Core {
                l: prev_l,
                n: prev_n,
                r: q,
                a: b,
            };
        }
        Ok(discarded.sqrt())
    }
    fn rank(&self) -> usize {
        self.0[1].l.max(self.0[1].r)
    }
    fn storage(&self) -> usize {
        self.0.iter().map(|c| c.a.len()).sum()
    }
}
#[derive(Debug, Clone, Copy)]
pub struct SunsetBound {
    pub value: f64,
    pub truncation_bound: f64,
    pub max_rank: usize,
    pub max_core_entries: usize,
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
/// Exact cubic rank-one features; signs enter the right vertex. Transfer
/// matrices have identity border and act on the first d coordinates.
/// rho bounds the third tensor-power norm of every transfer.
pub(crate) fn cp_sunset<F>(
    n: usize,
    r: usize,
    d: usize,
    signs: &[f64],
    transfers: &[Vec<f64>],
    rho: f64,
    budget: f64,
    mut get: F,
) -> Result<SunsetBound, SiError>
where
    F: FnMut(usize) -> Vec<(f64, Vec<f64>)>,
{
    if n == 0
        || r == 0
        || d > r
        || signs.len() != r
        || transfers.len() != n
        || !(rho >= 1. && rho.is_finite() && budget >= 0. && budget.is_finite())
        || signs.iter().any(|s| s.abs() != 1.)
        || transfers
            .iter()
            .any(|p| p.len() != r * r || p.iter().any(|x| !x.is_finite()))
    {
        return Err(SiError::value("invalid TT control"));
    }
    for p in transfers {
        for a in 0..r {
            for b in 0..r {
                if (a >= d || b >= d) && p[a * r + b] != (if a == b { 1. } else { 0. }) {
                    return Err(SiError::value("TT transfer border is not identity"));
                }
            }
        }
    }
    let terms: Vec<_> = (0..n).map(&mut get).collect();
    if terms
        .iter()
        .flatten()
        .any(|(w, v)| !w.is_finite() || v.len() != r || v.iter().any(|x| !x.is_finite()))
    {
        return Err(SiError::value("invalid TT feature"));
    }
    let norms: Vec<f64> = terms
        .iter()
        .map(|t| t.iter().map(|(w, v)| w.abs() * dot(v, v).powf(1.5)).sum())
        .collect();
    let mut weight = vec![0.; n];
    for i in (0..n - 1).rev() {
        weight[i] = norms[i + 1] + rho * weight[i + 1];
    }
    if norms.iter().chain(&weight).any(|x| !x.is_finite()) {
        return Err(SiError::value("TT suffix bound overflow"));
    }
    let mut prefix: Option<Train> = None;
    let mut answer = SunsetBound {
        value: 0.,
        truncation_bound: 0.,
        max_rank: 0,
        max_core_entries: 0,
    };
    let mut eval_prev = Vec::new();
    let mut eval_next = Vec::new();
    let mut moved_group: Vec<(f64, Vec<f64>)> = Vec::new();
    for (i, t) in terms.iter().enumerate() {
        let st: Vec<_> = t
            .iter()
            .map(|(w, v)| {
                (
                    *w,
                    v.iter().zip(signs).map(|(x, s)| x * s).collect::<Vec<_>>(),
                )
            })
            .collect();
        for a_idx in 0..t.len() {
            let (w, ref v) = t[a_idx];
            let (a_w, ref z_diag) = st[a_idx];
            answer.value += w * a_w * dot(v, z_diag).powi(3);
            for (b_w, z) in &st[a_idx + 1..] {
                answer.value += 2.0 * w * b_w * dot(v, z).powi(3);
            }
        }
        if let Some(p) = &prefix {
            for (w, v) in &st {
                answer.value += 2. * w * p.eval_with_scratch(v, &mut eval_prev, &mut eval_next);
            }
        }
        if i + 1 == n {
            break;
        }
        // Bound transient rank by grouping CP terms by physical dimension.
        // Every truncation is made AFTER the transfer, so each has the
        // same suffix weight. An empty vertex still transports its prefix.
        let groups = t.len().div_ceil(r).max(1);
        let delta = if weight[i] > 0. {
            budget / (2. * (n - 1) as f64 * weight[i] * groups as f64)
        } else {
            0.
        };
        if let Some(p) = &mut prefix {
            p.transport(&transfers[i], d);
        }
        let tr = &transfers[i];
        for group in t.chunks(r) {
            // Transport the rank-one CP vectors directly (`O(m d^2)`) rather
            // than transporting the materialized `(m, r, m)` core (`O(m^2 d^2)`).
            moved_group.clear();
            for (w, v) in group {
                let mut mv = v.clone();
                for (j, slot) in mv.iter_mut().take(d).enumerate() {
                    let mut sum = 0.0;
                    for (h, &vh) in v.iter().take(d).enumerate() {
                        sum += tr[h * r + j] * vh;
                    }
                    *slot = sum;
                }
                moved_group.push((*w, mv));
            }
            let z = Train::cp(&moved_group, r);
            let mut p = match prefix {
                Some(q) => q.add(&z),
                None => z,
            };
            let e = p.round(delta)?;
            answer.truncation_bound += 2. * weight[i] * e;
            answer.max_rank = answer.max_rank.max(p.rank());
            answer.max_core_entries = answer.max_core_entries.max(p.storage());
            prefix = Some(p);
        }
    }
    if !answer.value.is_finite() || !answer.truncation_bound.is_finite() {
        return Err(SiError::value("nonfinite TT contraction"));
    }
    Ok(answer)
}
