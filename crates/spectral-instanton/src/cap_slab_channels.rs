//! Response-enriched coherent channels and the global coherent-channel error
//! enclosure on a finite-difference collinear slab with a complex absorbing
//! potential.
//!
//! The domain is the fourth-order finite-difference grid of a mass-scaled
//! collinear reaction in skewed Jacobi coordinates `(x, y)`, mirror symmetric
//! in `x`. Slice `i` holds the transverse points with `V < V_cut`; the
//! longitudinal stencil couples slices `i ± 1` and `i ± 2`, and a quadratic
//! CAP grows past `cap_start`.
//!
//! Three operators act on it:
//!
//! - [`GroupedSlab`]: the Caroli trace `P(E) = tr(G F_L G* F_R)` by exact
//!   block-tridiagonal elimination of paired slices inward, for the full grid
//!   or for any slice-wise Galerkin basis.
//! - [`ChannelBasis`]: the response-enriched basis. Slice `i` keeps its `m`
//!   lowest transverse eigenvectors plus the leading left singular vectors of
//!   the one-hop response `X_i = (Λ_h − E*)⁻¹ [t U_{h,i}ᵀ J U_{l,j}]_j`.
//! - [`WeightedModel`] and [`Hybrid`]: the inertia certificate of
//!   `Herm(K) ⪰ γ I` with the block-diagonal transverse metric of the omitted
//!   space, its energy-panel extension, and the primal-dual transmission
//!   enclosure that encloses the full discrete model.
//!
//! The potential energy surface enters only through the closure given to
//! [`SlabDomain::new`]; concrete surfaces live in `potlibc` / `rgpot`.

use std::collections::BTreeMap;

use faer::linalg::solvers::SolveCore;
use faer::sparse::linalg::solvers::{Llt, Lu, SymbolicLlt, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use faer::{c64, Conj, Mat, Side};
use ndarray::{Array1, ArrayView1};

use crate::coherent_certificate::{
    bilinear_enclosure, envelope_ldl, optical_wing, real_optical_factor, residual_rank,
    EnvelopeMatrix, PivotCount, TraceEnclosure,
};
use crate::error::SiError;

/// Geometry of the slab.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct SlabParams {
    /// Grid spacing (bohr).
    pub dx: f64,
    /// Half length in `x` (bohr).
    pub length: f64,
    /// CAP onset in `x` (bohr).
    pub cap_start: f64,
    /// Points with `V ≥ v_cut` are dropped (hartree).
    pub v_cut: f64,
    /// CAP height at `x = length` (hartree).
    pub cap_strength: f64,
    /// Coordinate mass.
    pub mass: f64,
    /// Points need `y > wedge_slope x + wedge_offset`.
    pub wedge_slope: f64,
    /// See `wedge_slope`.
    pub wedge_offset: f64,
    /// Transverse grid is `y_k = dx (k + 1) < y_stop`.
    pub y_stop: f64,
}

/// One transverse slice.
#[derive(Debug, Clone)]
pub struct Slice {
    /// Transverse grid indices kept, ascending.
    pub idx: Vec<usize>,
    /// Real potential at those points.
    pub v: Vec<f64>,
    /// CAP height on the slice.
    pub w: f64,
}

/// Finite-difference slab. Slice `−i` is the mirror of slice `i`.
#[derive(Debug, Clone)]
pub struct SlabDomain {
    /// Parameters.
    pub params: SlabParams,
    /// `1 / (2 m dx²)`.
    pub t: f64,
    /// Slices `0..=nx`.
    pub slices: Vec<Slice>,
}

/// Index pairs `(a, b)` with `x[a] + shift == y[b]`, both ascending.
fn matches(x: &[usize], y: &[usize], shift: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let (mut a, mut b) = (0, 0);
    while a < x.len() && b < y.len() {
        let xa = x[a] + shift;
        match xa.cmp(&y[b]) {
            std::cmp::Ordering::Less => a += 1,
            std::cmp::Ordering::Greater => b += 1,
            std::cmp::Ordering::Equal => {
                out.push((a, b));
                a += 1;
                b += 1;
            }
        }
    }
    out
}

fn sorted_eigh(a: &Mat<f64>) -> Result<(Vec<f64>, Mat<f64>), SiError> {
    let evd = a
        .self_adjoint_eigen(Side::Lower)
        .map_err(|e| SiError::runtime(format!("eigh: {e:?}")))?;
    let s = evd.S().column_vector();
    let n = s.nrows();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| s[i].total_cmp(&s[j]));
    let u = evd.U();
    Ok((
        order.iter().map(|&i| s[i]).collect(),
        Mat::from_fn(a.nrows(), n, |r, c| u[(r, order[c])]),
    ))
}

fn cols(a: &Mat<f64>, range: std::ops::Range<usize>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), range.len(), |i, j| a[(i, range.start + j)])
}

fn hcat(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), a.ncols() + b.ncols(), |i, j| {
        if j < a.ncols() {
            a[(i, j)]
        } else {
            b[(i, j - a.ncols())]
        }
    })
}

fn complexify(a: &Mat<f64>) -> Mat<c64> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| c64::new(a[(i, j)], 0.0))
}

fn fro(a: &Mat<c64>) -> f64 {
    let mut s = 0.0;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            s += a[(i, j)].re * a[(i, j)].re + a[(i, j)].im * a[(i, j)].im;
        }
    }
    s.sqrt()
}

impl SlabDomain {
    /// Build the slab from `pes(xs, ys) → V` evaluated slice by slice.
    ///
    /// # Errors
    ///
    /// An error of `pes`, a wrong-length answer, or an empty slice.
    pub fn new<F>(params: SlabParams, mut pes: F) -> Result<Self, SiError>
    where
        F: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, SiError>,
    {
        let dx = params.dx;
        let t = 1.0 / (2.0 * params.mass * dx * dx);
        let ny = ((params.y_stop - dx) / dx).ceil() as usize;
        let ys: Vec<f64> = (0..ny).map(|k| dx + k as f64 * dx).collect();
        let nx = (params.length / dx).round() as usize;
        let mut slices = Vec::with_capacity(nx + 1);
        for k in 0..=nx {
            let x = k as f64 * dx;
            let floor = params.wedge_slope * x + params.wedge_offset;
            let good: Vec<usize> = (0..ny).filter(|&i| ys[i] > floor).collect();
            let yy: Vec<f64> = good.iter().map(|&i| ys[i]).collect();
            let xs = vec![x; yy.len()];
            let vv = pes(&xs, &yy)?;
            if vv.len() != yy.len() {
                return Err(SiError::value("PES returned the wrong number of energies"));
            }
            let mut idx = Vec::new();
            let mut v = Vec::new();
            for (j, &g) in good.iter().enumerate() {
                if vv[j] < params.v_cut {
                    idx.push(g);
                    v.push(vv[j]);
                }
            }
            if idx.is_empty() {
                return Err(SiError::value(format!(
                    "slice {k} keeps no point below v_cut"
                )));
            }
            let s = ((x - params.cap_start) / (params.length - params.cap_start)).max(0.0);
            slices.push(Slice {
                idx,
                v,
                w: params.cap_strength * s * s,
            });
        }
        Ok(Self { params, t, slices })
    }

    /// Largest slice index.
    pub fn nx(&self) -> usize {
        self.slices.len() - 1
    }

    /// Slice `i`, mirrored for negative `i`.
    pub fn slice(&self, i: isize) -> &Slice {
        &self.slices[i.unsigned_abs()]
    }

    /// Grid points.
    pub fn dof(&self) -> usize {
        self.slices[0].idx.len() + 2 * self.slices[1..].iter().map(|s| s.idx.len()).sum::<usize>()
    }

    /// Real transverse block `diag(V + diag_t · t) + T_y`, fourth order in `y`.
    pub fn transverse(&self, i: isize, diag_t: f64) -> Mat<f64> {
        let s = self.slice(i);
        let n = s.idx.len();
        let mut a = Mat::<f64>::from_fn(n, n, |r, c| {
            if r == c {
                s.v[r] + diag_t * self.t
            } else {
                0.0
            }
        });
        for (q, val) in [(1usize, -4.0 * self.t / 3.0), (2, self.t / 12.0)] {
            for (u, v) in matches(&s.idx, &s.idx, q) {
                a[(u, v)] = val;
                a[(v, u)] = val;
            }
        }
        a
    }

    /// Longitudinal coefficient between slices `|i − j| ∈ {1, 2}`.
    pub fn coupling_value(&self, gap: usize) -> f64 {
        match gap {
            1 => -4.0 * self.t / 3.0,
            2 => self.t / 12.0,
            _ => 0.0,
        }
    }

    /// Point pairs coupled between slices `i` and `j`.
    pub fn coupling_pairs(&self, i: isize, j: isize) -> Vec<(usize, usize)> {
        matches(&self.slice(i).idx, &self.slice(j).idx, 0)
    }

    /// Real Hamiltonian block `(i, j)`; zero beyond the stencil.
    pub fn h_block(&self, i: isize, j: isize) -> Mat<f64> {
        if i == j {
            return self.transverse(i, 5.0);
        }
        let (ni, nj) = (self.slice(i).idx.len(), self.slice(j).idx.len());
        let mut m = Mat::<f64>::zeros(ni, nj);
        let gap = i.abs_diff(j);
        if gap <= 2 {
            let val = self.coupling_value(gap);
            for (a, b) in self.coupling_pairs(i, j) {
                m[(a, b)] = val;
            }
        }
        m
    }
}

/// Paired-slice block-tridiagonal operator: outer groups `[nx], …, [2, 3]`
/// (the half domain `x ≥ 2`) eliminated inward onto the center `[−1, 0, 1]`.
#[derive(Debug, Clone)]
pub struct GroupedSlab {
    rows: Vec<Mat<c64>>,
    couplings: Vec<Mat<c64>>,
    center: Mat<c64>,
    c_center: Mat<c64>,
    perm: Vec<usize>,
}

/// Outer slice groups, outermost first.
fn outer_groups(nx: usize, from: usize) -> Vec<Vec<isize>> {
    let mut g: Vec<Vec<isize>> = (from..=nx)
        .step_by(2)
        .map(|k| (k..(k + 2).min(nx + 1)).map(|i| i as isize).collect())
        .collect();
    g.reverse();
    g
}

impl GroupedSlab {
    /// Build from a block function `block(i, j)` (complex, including the CAP)
    /// and per-slice dimensions `dim(i)`.
    pub fn new<B, D>(nx: usize, mut block: B, dim: D) -> Self
    where
        B: FnMut(isize, isize) -> Mat<c64>,
        D: Fn(isize) -> usize,
    {
        let mut calc = |g1: &[isize], g2: &[isize]| -> Mat<c64> {
            let r: Vec<usize> = g1.iter().map(|&i| dim(i)).collect();
            let c: Vec<usize> = g2.iter().map(|&i| dim(i)).collect();
            let mut out = Mat::<c64>::zeros(r.iter().sum(), c.iter().sum());
            let mut u = 0;
            for (a, &i) in g1.iter().enumerate() {
                let mut v = 0;
                for (b, &j) in g2.iter().enumerate() {
                    if i.abs_diff(j) <= 2 {
                        let blk = block(i, j);
                        for p in 0..r[a] {
                            for q in 0..c[b] {
                                out[(u + p, v + q)] = blk[(p, q)];
                            }
                        }
                    }
                    v += c[b];
                }
                u += r[a];
            }
            out
        };
        let groups = outer_groups(nx, 2);
        let rows = groups.iter().map(|g| calc(g, g)).collect();
        let couplings = groups.windows(2).map(|w| calc(&w[0], &w[1])).collect();
        let center_g = [-1isize, 0, 1];
        let center = calc(&center_g, &center_g);
        let c_center = groups.last().map_or_else(
            || Mat::zeros(0, center.ncols()),
            |group| calc(group, &center_g),
        );
        let n1 = dim(1);
        let n0 = dim(0);
        let perm = (n1 + n0..2 * n1 + n0)
            .chain(n1..n1 + n0)
            .chain(0..n1)
            .collect();
        Self {
            rows,
            couplings,
            center,
            c_center,
            perm,
        }
    }

    /// Lead dimension (one side).
    pub fn lead_dim(&self) -> usize {
        self.rows.iter().map(Mat::nrows).sum()
    }

    /// Center dimension.
    pub fn center_dim(&self) -> usize {
        self.center.nrows()
    }

    /// Right self-energy on the center, `Σ_R = C ᵀ A⁻¹ C`.
    pub fn sigma_right(&self, e: f64) -> Mat<c64> {
        let mut prev: Option<Mat<c64>> = None;
        let last = self.rows.len() - 1;
        for (k, row) in self.rows.iter().enumerate() {
            let mut a = row.clone();
            for i in 0..a.nrows() {
                a[(i, i)] -= c64::new(e, 0.0);
            }
            if let Some(p) = &prev {
                a -= self.couplings[k - 1].transpose() * p;
            }
            let mut z = if k == last {
                self.c_center.clone()
            } else {
                self.couplings[k].clone()
            };
            a.partial_piv_lu()
                .solve_in_place_with_conj(Conj::No, z.as_mut());
            prev = Some(z);
        }
        match prev {
            Some(p) => self.c_center.transpose() * p,
            None => Mat::zeros(self.c_center.ncols(), self.c_center.ncols()),
        }
    }

    /// Transmission `P(E)`.
    pub fn eval(&self, e: f64) -> f64 {
        let r = self.sigma_right(e);
        let n = r.nrows();
        let l = Mat::<c64>::from_fn(n, n, |i, j| r[(self.perm[i], self.perm[j])]);
        let mut z = self.center.clone();
        z -= &r;
        z -= &l;
        for i in 0..n {
            z[(i, i)] -= c64::new(e, 0.0);
        }
        let mut g = Mat::<c64>::from_fn(n, 2 * n, |i, j| {
            if j < n {
                c64::new(2.0 * l[(i, j)].im, 0.0)
            } else {
                c64::new(2.0 * r[(i, j - n)].im, 0.0)
            }
        });
        z.partial_piv_lu()
            .solve_in_place_with_conj(Conj::No, g.as_mut());
        let mut p = 0.0;
        for i in 0..n {
            for j in 0..n {
                let a = g[(i, j)];
                let b = g[(j, n + i)];
                p += a.re * b.re + a.im * b.im;
            }
        }
        p
    }
}

/// The full-grid operator of a slab.
pub fn full_slab(domain: &SlabDomain) -> GroupedSlab {
    GroupedSlab::new(
        domain.nx(),
        |i, j| {
            let mut b = complexify(&domain.h_block(i, j));
            if i == j {
                let w = domain.slice(i).w;
                for k in 0..b.nrows() {
                    b[(k, k)].im -= w;
                }
            }
            b
        },
        |i| domain.slice(i).idx.len(),
    )
}

/// The `count` lowest eigenvalues of the symmetric tridiagonal matrix with
/// diagonal `diag` and constant off-diagonal `off`, by Sturm-count
/// bisection to the spacing of adjacent doubles.
pub fn tridiagonal_lowest(diag: &[f64], off: f64, count: usize) -> Vec<f64> {
    let below = |x: f64| {
        let mut n = 0;
        let mut q = 1.0;
        for (i, &d) in diag.iter().enumerate() {
            q = d - x - if i == 0 { 0.0 } else { off * off / q };
            if q == 0.0 {
                q = f64::MIN_POSITIVE;
            }
            if q < 0.0 {
                n += 1;
            }
        }
        n
    };
    let lo = diag.iter().copied().fold(f64::INFINITY, f64::min) - 2.0 * off.abs();
    let hi = diag.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 2.0 * off.abs();
    (0..count)
        .map(|k| {
            let (mut a, mut b) = (lo, hi);
            loop {
                let m = 0.5 * (a + b);
                if m <= a || m >= b {
                    break 0.5 * (a + b);
                }
                if below(m) > k {
                    b = m;
                } else {
                    a = m;
                }
            }
        })
        .collect()
}

/// Lowest vibrational levels of the reactant diatom: the collinear surface
/// along `r₁` with the third atom `far` bohr away, on the grid
/// `r = dx, 2 dx, … < r_max` with a second-order stencil and reduced mass
/// `mass / 2`. `pes(r₁, r₂)` returns energies for bond-length arrays.
///
/// # Errors
///
/// Any error of `pes`.
pub fn diatom_levels<F>(
    mut pes: F,
    mass: f64,
    dx: f64,
    r_max: f64,
    far: f64,
    count: usize,
) -> Result<Vec<f64>, SiError>
where
    F: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, SiError>,
{
    let n = ((r_max - dx) / dx).ceil() as usize;
    let r: Vec<f64> = (1..=n)
        .map(|i| i as f64 * dx)
        .filter(|&x| x < r_max)
        .collect();
    let v = pes(&r, &vec![far; r.len()])?;
    let t = 1.0 / (mass * dx * dx);
    let diag: Vec<f64> = v.iter().map(|&x| 2.0 * t + x).collect();
    Ok(tridiagonal_lowest(&diag, -t, count))
}

/// Local exact high-channel elimination after dropping high-high
/// interslice links: a passive comparison model, not a certificate.
///
/// Each slice keeps its `k` lowest transverse modes; slices are grouped in
/// fours outward from `x = 3` with the center `[−2, 2]`. Every slice's
/// higher modes (CAP-shifted, `w − i·cap`) are eliminated exactly against
/// the retained modes of the slices within two steps, after their mutual
/// high-high links are dropped, which leaves a diagonal energy-dependent
/// closure. The left lead is the mirror of the right.
#[derive(Debug, Clone)]
pub struct LocalClosed {
    base: Vec<Mat<c64>>,
    off: Vec<Mat<c64>>,
    closures: Vec<(Vec<c64>, Vec<(usize, Mat<f64>)>)>,
    perm: Vec<usize>,
    /// Retained lead dimension (all groups but the center).
    pub lead: usize,
    /// Center dimension.
    pub center: usize,
}

impl LocalClosed {
    /// Build with `k` retained modes per slice.
    ///
    /// # Errors
    ///
    /// A failed transverse eigensolve.
    pub fn new(domain: &SlabDomain, k: usize) -> Result<Self, SiError> {
        let nx = domain.nx() as isize;
        let mut groups: Vec<Vec<isize>> = (3..=nx)
            .step_by(4)
            .map(|i| (i..(i + 4).min(nx + 1)).collect())
            .collect();
        groups.reverse();
        groups.push((-2..=2).collect());
        let mut modes: BTreeMap<isize, (Vec<f64>, Mat<f64>)> = BTreeMap::new();
        for i in 0..=nx {
            let a = domain.transverse(i, 5.0);
            let eig = a
                .self_adjoint_eigen(Side::Lower)
                .map_err(|e| SiError::runtime(format!("transverse eigen {i}: {e:?}")))?;
            let w: Vec<f64> = (0..a.nrows()).map(|r| eig.S().column_vector()[r]).collect();
            modes.insert(i, (w, eig.U().to_owned()));
        }
        let mode = |i: isize| &modes[&i.abs()];
        let cplx = |i: isize, e: f64| c64::new(e, -domain.slice(i).w);
        let mut cuts: BTreeMap<isize, (usize, usize, usize)> = BTreeMap::new();
        let mut sizes = Vec::new();
        for (g, members) in groups.iter().enumerate() {
            let mut off = 0;
            for &i in members {
                let n = k.min(mode(i).0.len());
                cuts.insert(i, (g, off, n));
                off += n;
            }
            sizes.push(off);
        }
        // coupling(i, j)[a, b] over modes a of i and b of j.
        let coupling = |i: isize, j: isize| -> Mat<f64> {
            let (ui, uj) = (&mode(i).1, &mode(j).1);
            let val = domain.coupling_value(i.abs_diff(j));
            let mut c = Mat::<f64>::zeros(ui.ncols(), uj.ncols());
            for (pa, pb) in domain.coupling_pairs(i, j) {
                for a in 0..ui.ncols() {
                    let x = val * ui[(pa, a)];
                    for b in 0..uj.ncols() {
                        c[(a, b)] += x * uj[(pb, b)];
                    }
                }
            }
            c
        };
        let mut base: Vec<Mat<c64>> = sizes.iter().map(|&n| Mat::zeros(n, n)).collect();
        let mut off: Vec<Mat<c64>> = sizes.windows(2).map(|w| Mat::zeros(w[0], w[1])).collect();
        for (&i, &(gi, si, ni)) in &cuts {
            for r in 0..ni {
                base[gi][(si + r, si + r)] = cplx(i, mode(i).0[r]);
            }
            for j in [i + 1, i + 2] {
                let Some(&(gj, sj, nj)) = cuts.get(&j) else {
                    continue;
                };
                let c = coupling(i, j);
                for a in 0..ni {
                    for b in 0..nj {
                        let v = c64::new(c[(a, b)], 0.0);
                        if gi == gj {
                            base[gi][(si + a, sj + b)] = v;
                            base[gi][(sj + b, si + a)] = v;
                        } else if gj + 1 == gi {
                            off[gj][(sj + b, si + a)] = v;
                        } else {
                            return Err(SiError::runtime(format!(
                                "local closure links groups {gi} and {gj}"
                            )));
                        }
                    }
                }
            }
        }
        let mut closures = Vec::new();
        for i in -nx.min(4)..=nx {
            let all = &mode(i).0;
            if all.len() <= k {
                continue;
            }
            let w: Vec<c64> = all[k..].iter().map(|&e| cplx(i, e)).collect();
            let mut blocks: BTreeMap<usize, Mat<f64>> = BTreeMap::new();
            for j in [i - 2, i - 1, i + 1, i + 2] {
                let Some(&(gj, sj, nj)) = cuts.get(&j) else {
                    continue;
                };
                let c = coupling(i, j);
                let blk = blocks
                    .entry(gj)
                    .or_insert_with(|| Mat::zeros(w.len(), sizes[gj]));
                for a in 0..w.len() {
                    for b in 0..nj {
                        blk[(a, sj + b)] = c[(k + a, b)];
                    }
                }
            }
            if !blocks.is_empty() {
                closures.push((w, blocks.into_iter().collect::<Vec<_>>()));
            }
        }
        let last = groups.len() - 1;
        let perm = groups[last]
            .iter()
            .flat_map(|&i| {
                let (_, s, n) = cuts[&-i];
                s..s + n
            })
            .collect();
        Ok(Self {
            lead: sizes[..last].iter().sum(),
            center: sizes[last],
            base,
            off,
            closures,
            perm,
        })
    }

    /// Transmission `P(E)`.
    pub fn eval(&self, e: f64) -> f64 {
        let mut b = self.base.clone();
        let mut off = self.off.clone();
        for m in &mut b {
            for i in 0..m.nrows() {
                m[(i, i)] -= c64::new(e, 0.0);
            }
        }
        for (w, blocks) in &self.closures {
            let inv: Vec<c64> = w.iter().map(|&x| (x - c64::new(e, 0.0)).inv()).collect();
            let scaled =
                |c: &Mat<f64>| Mat::<c64>::from_fn(c.nrows(), c.ncols(), |a, j| inv[a] * c[(a, j)]);
            let real = |c: &Mat<f64>| {
                Mat::<c64>::from_fn(c.nrows(), c.ncols(), |a, j| c64::new(c[(a, j)], 0.0))
            };
            for (g, c) in blocks {
                b[*g] -= real(c).transpose() * scaled(c);
            }
            if let [(g, cg), (l, cl)] = blocks.as_slice() {
                debug_assert_eq!(*l, g + 1);
                off[*g] -= real(cg).transpose() * scaled(cl);
            }
        }
        let last = b.len() - 1;
        let mut prev: Option<Mat<c64>> = None;
        for i in 0..last {
            let mut m = b[i].clone();
            if let Some(p) = &prev {
                m -= off[i - 1].transpose() * p;
            }
            let mut z = off[i].clone();
            m.partial_piv_lu()
                .solve_in_place_with_conj(Conj::No, z.as_mut());
            prev = Some(z);
        }
        let r = match prev {
            Some(p) => off[last - 1].transpose() * p,
            None => Mat::zeros(b[last].nrows(), b[last].ncols()),
        };
        let n = r.nrows();
        let l = Mat::<c64>::from_fn(n, n, |i, j| r[(self.perm[i], self.perm[j])]);
        let mut z = b[last].clone();
        z -= &r;
        z -= &l;
        let mut g = Mat::<c64>::from_fn(n, 2 * n, |i, j| {
            if j < n {
                c64::new(2.0 * l[(i, j)].im, 0.0)
            } else {
                c64::new(2.0 * r[(i, j - n)].im, 0.0)
            }
        });
        z.partial_piv_lu()
            .solve_in_place_with_conj(Conj::No, g.as_mut());
        let mut p = 0.0;
        for i in 0..n {
            for j in 0..n {
                let (a, bb) = (g[(i, j)], g[(j, n + i)]);
                p += a.re * bb.re + a.im * bb.im;
            }
        }
        p
    }
}

/// Whole-grid sparse direct baseline: `P(E) = 4 Tr[W_L G W_R G*]` with
/// `G = (E − H + iW)⁻¹` from one sparse LU of the full complex grid operator
/// per energy, solved against the left CAP columns. This is the standard
/// direct CAP flux evaluation, independent of the slice grouping and of
/// [`GroupedSlab`].
#[derive(Debug, Clone)]
pub struct FullSparse {
    base: SparseColMat<usize, c64>,
    diag: Vec<usize>,
    symbolic: SymbolicLu<usize>,
    /// Grid index and CAP height of each left (x < 0) absorbing point.
    left: Vec<(usize, f64)>,
    /// Grid index and CAP height of each right (x > 0) absorbing point.
    right: Vec<(usize, f64)>,
}

impl FullSparse {
    /// Assemble `H − iW` on every slice `−nx..=nx`.
    ///
    /// # Errors
    ///
    /// An assembly or symbolic-analysis failure.
    pub fn new(domain: &SlabDomain) -> Result<Self, SiError> {
        let nx = domain.nx() as isize;
        let mut off = std::collections::BTreeMap::new();
        let mut n = 0usize;
        for i in -nx..=nx {
            off.insert(i, n);
            n += domain.slice(i).idx.len();
        }
        let mut trip = Vec::new();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for i in -nx..=nx {
            for j in (i - 2).max(-nx)..=(i + 2).min(nx) {
                let b = domain.h_block(i, j);
                for r in 0..b.nrows() {
                    for c in 0..b.ncols() {
                        if b[(r, c)] != 0.0 || (i == j && r == c) {
                            trip.push(Triplet::new(
                                off[&i] + r,
                                off[&j] + c,
                                c64::new(b[(r, c)], 0.0),
                            ));
                        }
                    }
                }
            }
            let w = domain.slice(i).w;
            let o = off[&i];
            for k in 0..domain.slice(i).idx.len() {
                if w > 0.0 {
                    trip.push(Triplet::new(o + k, o + k, c64::new(0.0, -w)));
                    if i < 0 {
                        left.push((o + k, w));
                    } else {
                        right.push((o + k, w));
                    }
                }
            }
        }
        let base = SparseColMat::try_new_from_triplets(n, n, &trip)
            .map_err(|e| SiError::runtime(format!("full grid assembly: {e:?}")))?;
        let diag: Vec<usize> = (0..n)
            .map(|j| value_index(&base, j, j))
            .collect::<Result<_, _>>()?;
        let symbolic = SymbolicLu::try_new(base.symbolic())
            .map_err(|e| SiError::runtime(format!("full grid symbolic: {e:?}")))?;
        Ok(Self {
            base,
            diag,
            symbolic,
            left,
            right,
        })
    }

    /// Grid dimension.
    pub fn dim(&self) -> usize {
        self.base.nrows()
    }

    /// `H − iW` at `E = 0`, with an explicit diagonal.
    pub fn matrix(&self) -> &SparseColMat<usize, c64> {
        &self.base
    }

    /// Grid index and CAP height of the left and right absorbing points.
    pub fn absorbers(&self) -> (&[(usize, f64)], &[(usize, f64)]) {
        (&self.left, &self.right)
    }

    /// Absorbing points on each side.
    pub fn ports(&self) -> (usize, usize) {
        (self.left.len(), self.right.len())
    }

    /// Transmission `P(E)`.
    ///
    /// # Errors
    ///
    /// A singular grid operator.
    pub fn eval(&self, e: f64) -> Result<f64, SiError> {
        let mut a = self.base.clone();
        {
            let vals = a.val_mut();
            for &k in &self.diag {
                vals[k] -= c64::new(e, 0.0);
            }
        }
        let lu = Lu::try_new_with_symbolic(self.symbolic.clone(), a.as_ref())
            .map_err(|err| SiError::runtime(format!("full grid LU at E = {e}: {err:?}")))?;
        // (H − iW − E) X = √W_L: X = −G √W_L, and the sign drops in |X|².
        // Left ports go through in blocks so the right-hand side stays small.
        const BLOCK: usize = 256;
        let mut p = 0.0;
        for chunk in self.left.chunks(BLOCK) {
            let mut x = Mat::<c64>::zeros(self.dim(), chunk.len());
            for (c, &(k, w)) in chunk.iter().enumerate() {
                x[(k, c)] = c64::new(w.sqrt(), 0.0);
            }
            lu.solve_in_place_with_conj(Conj::No, x.as_mut());
            for &(k, w) in &self.right {
                let row: f64 = (0..x.ncols()).map(|c| x[(k, c)].norm_sqr()).sum();
                p += w * row;
            }
        }
        Ok(4.0 * p)
    }
}

/// Index into the value array of the stored entry `(i, j)` of a CSC matrix.
fn value_index<T>(a: &SparseColMat<usize, T>, i: usize, j: usize) -> Result<usize, SiError> {
    let sym = a.symbolic();
    let at = sym
        .row_idx_of_col_raw(j)
        .iter()
        .position(|&r| r == i)
        .ok_or_else(|| SiError::runtime("missing stored matrix entry"))?;
    Ok(sym.col_ptr()[j] + at)
}

/// Response-enriched slice basis.
#[derive(Debug, Clone)]
pub struct ChannelBasis {
    /// Retained columns `P_i` for `i = 0..=nx`.
    pub p: Vec<Mat<f64>>,
    /// Orthonormal complement `O_i` inside the high eigenspace.
    pub o: Vec<Mat<f64>>,
    /// Lowest discarded transverse eigenvalue over slices, longitudinal
    /// diagonal `2.5 t` removed: a lower bound on the omitted real part.
    pub floor: f64,
    /// Response singular values per slice.
    pub response: Vec<Vec<f64>>,
    /// Seed count `m`.
    pub seed: usize,
    /// Total count `k`.
    pub total: usize,
}

impl ChannelBasis {
    /// Seed `m` eigenvectors per slice, enrich to `k` with the response to the
    /// neighbours' seeds at `e_ref`.
    ///
    /// # Errors
    ///
    /// Eigen or SVD failure.
    pub fn build(domain: &SlabDomain, m: usize, k: usize, e_ref: f64) -> Result<Self, SiError> {
        let nx = domain.nx() as isize;
        let base: Vec<(Vec<f64>, Mat<f64>)> = (0..=nx)
            .map(|i| sorted_eigh(&domain.transverse(i, 5.0)))
            .collect::<Result<_, _>>()?;
        let mut p = Vec::new();
        let mut o = Vec::new();
        let mut response = Vec::new();
        let mut floor = f64::INFINITY;
        for i in 0..=nx {
            let (w, u) = &base[i as usize];
            let n = w.len();
            let m0 = m.min(n);
            let k0 = k.min(n);
            let low = cols(u, 0..m0);
            let high = cols(u, m0..n);
            if m0 < n {
                floor = floor.min(w[m0] - 2.5 * domain.t);
            }
            let mut blocks: Vec<Mat<f64>> = Vec::new();
            for di in [-2isize, -1, 1, 2] {
                let j = i + di;
                if j.abs() > nx {
                    continue;
                }
                let (_, vj) = &base[j.unsigned_abs()];
                let mj = m.min(vj.ncols());
                let coef = domain.coupling_value(di.unsigned_abs());
                let pairs = domain.coupling_pairs(i, j);
                let mut c = Mat::<f64>::zeros(n - m0, mj);
                for &(a, b) in &pairs {
                    for r in 0..n - m0 {
                        let h = high[(a, r)] * coef;
                        for q in 0..mj {
                            c[(r, q)] += h * vj[(b, q)];
                        }
                    }
                }
                for r in 0..n - m0 {
                    let d = w[m0 + r] - e_ref;
                    for q in 0..mj {
                        c[(r, q)] /= d;
                    }
                }
                blocks.push(c);
            }
            let total: usize = blocks.iter().map(Mat::ncols).sum();
            let (pi, oi, s) = if n == m0 {
                (low, Mat::<f64>::zeros(n, 0), Vec::new())
            } else if total == 0 {
                (
                    hcat(&low, &cols(&high, 0..k0 - m0)),
                    cols(&high, k0 - m0..n - m0),
                    Vec::new(),
                )
            } else {
                let mut r = Mat::<f64>::zeros(n - m0, total);
                let mut off = 0;
                for b in &blocks {
                    for a in 0..b.nrows() {
                        for q in 0..b.ncols() {
                            r[(a, off + q)] = b[(a, q)];
                        }
                    }
                    off += b.ncols();
                }
                let svd = r
                    .svd()
                    .map_err(|e| SiError::runtime(format!("response SVD: {e:?}")))?;
                let sv = svd.S().column_vector();
                let s: Vec<f64> = (0..sv.nrows()).map(|i| sv[i]).collect();
                if s.windows(2).any(|w| w[0] < w[1]) {
                    return Err(SiError::runtime(
                        "response singular values are not descending",
                    ));
                }
                let wfull = svd.U().to_owned();
                let lead = cols(&wfull, 0..k0 - m0);
                let rest = cols(&wfull, k0 - m0..n - m0);
                (hcat(&low, &(&high * &lead)), &high * &rest, s)
            };
            p.push(pi);
            o.push(oi);
            response.push(s);
        }
        Ok(Self {
            p,
            o,
            floor,
            response,
            seed: m,
            total: k,
        })
    }

    /// `P_i` (mirrored for negative `i`).
    pub fn p_of(&self, i: isize) -> &Mat<f64> {
        &self.p[i.unsigned_abs()]
    }

    /// Galerkin reduced operator on the slab.
    pub fn reduced(&self, domain: &SlabDomain) -> GroupedSlab {
        GroupedSlab::new(
            domain.nx(),
            |i, j| {
                let h = domain.h_block(i, j);
                let r = self.p_of(i).transpose() * &h * self.p_of(j);
                let mut b = complexify(&r);
                if i == j {
                    let w = domain.slice(i).w;
                    for k in 0..b.nrows() {
                        b[(k, k)].im -= w;
                    }
                }
                b
            },
            |i| self.p_of(i).ncols(),
        )
    }
}

/// Real symmetric block matrix over slices `0..n_slices`, lower blocks
/// `(s, s')` with `s ≥ s'` stored densely.
#[derive(Debug, Clone, Default)]
pub struct SliceBlocks {
    /// `(s, s') → block` with `s ≥ s'`.
    pub blocks: BTreeMap<(usize, usize), Mat<f64>>,
}

impl SliceBlocks {
    fn add(&mut self, s: usize, t: usize, m: Mat<f64>) {
        debug_assert!(s >= t);
        self.blocks
            .entry((s, t))
            .and_modify(|b| *b += &m)
            .or_insert(m);
    }
}

/// Assemble `J = [[A − G, W], [W, −A]]`, interleaved per slice as
/// `[Re_s, Im_s]`, into an envelope. `slice_reach` is the largest `s − s'`
/// of any stored block.
fn assemble_j(
    dims: &[usize],
    a: &SliceBlocks,
    w: &SliceBlocks,
    g: &SliceBlocks,
    slice_reach: usize,
) -> EnvelopeMatrix {
    let mut base = vec![0usize; dims.len() + 1];
    for s in 0..dims.len() {
        base[s + 1] = base[s] + 2 * dims[s];
    }
    let n = base[dims.len()];
    let mut first = vec![0usize; n];
    for s in 0..dims.len() {
        let f = base[s.saturating_sub(slice_reach)];
        for r in base[s]..base[s + 1] {
            first[r] = f;
        }
    }
    let Ok(mut j) = EnvelopeMatrix::zeros(first) else {
        return EnvelopeMatrix::empty();
    };
    // rows (s, block row index) → global; Re block at base, Im block at base + dim.
    let mut put = |s: usize, t: usize, row_im: bool, col_im: bool, m: &Mat<f64>, sign: f64| {
        let ro = base[s] + if row_im { dims[s] } else { 0 };
        let co = base[t] + if col_im { dims[t] } else { 0 };
        for r in 0..m.nrows() {
            for c in 0..m.ncols() {
                let (gi, gj) = (ro + r, co + c);
                if gj <= gi && m[(r, c)] != 0.0 {
                    j.add(gi, gj, sign * m[(r, c)]);
                }
            }
        }
    };
    for (&(s, t), m) in &a.blocks {
        put(s, t, false, false, m, 1.0);
        put(s, t, true, true, m, -1.0);
    }
    for (&(s, t), m) in &g.blocks {
        put(s, t, false, false, m, -1.0);
    }
    for (&(s, t), m) in &w.blocks {
        put(s, t, true, false, m, 1.0);
        if s != t {
            put(s, t, false, true, m, 1.0);
        }
    }
    j
}

/// `G_{s s'} = Σ_j C_{j s}ᵀ diag(1/(ev_j − shift)) C_{j s'}` from coupling
/// blocks `C_{j s}` keyed `(j, s)`.
fn gram(c: &BTreeMap<(usize, usize), Mat<f64>>, ev: &[Vec<f64>], shift: f64) -> SliceBlocks {
    let mut by_j: BTreeMap<usize, Vec<(usize, &Mat<f64>)>> = BTreeMap::new();
    for (&(j, s), m) in c {
        by_j.entry(j).or_default().push((s, m));
    }
    let mut g = SliceBlocks::default();
    for (j, list) in by_j {
        let d: Vec<f64> = ev[j].iter().map(|&e| 1.0 / (e - shift)).collect();
        // `list` is ascending in s, so a ≥ b gives s_a ≥ s_b.
        for (a, &(sa, ca)) in list.iter().enumerate() {
            for &(sb, cb) in &list[..=a] {
                let scaled = Mat::<f64>::from_fn(cb.nrows(), cb.ncols(), |r, q| d[r] * cb[(r, q)]);
                g.add(sa, sb, ca.transpose() * &scaled);
            }
        }
    }
    g
}

/// Result of one inertia test of [`WeightedModel::test`].
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct InertiaRow {
    /// Energy.
    pub energy: f64,
    /// Physical gap lower bound `floor − E`.
    pub gap: f64,
    /// The `γ = 0` count passed.
    pub passes: bool,
    /// Largest bisected `γ` that passed.
    pub gamma: f64,
    /// Negative pivots at that `γ`.
    pub negative: usize,
    /// Retained dimension `p`.
    pub p: usize,
    /// Smallest pivot.
    pub min_pivot: f64,
    /// Largest multiplier.
    pub growth: f64,
    /// Wall time.
    pub seconds: f64,
}

/// Fixed-basis weighted inertia model on the whole slab.
#[derive(Debug, Clone)]
pub struct WeightedModel {
    /// Retained dimension per slice `s = i + nx`.
    pub dims: Vec<usize>,
    /// `Hs` blocks (lower).
    pub hs: SliceBlocks,
    /// CAP per slice.
    pub w: Vec<f64>,
    /// `C_{j s} = Q_jᵀ H_{j s} P_s`.
    pub c: BTreeMap<(usize, usize), Mat<f64>>,
    /// Transverse metric eigenvalues of the omitted space per slice.
    pub ev: Vec<Vec<f64>>,
    /// Global gap floor.
    pub floor: f64,
    /// Total retained dimension.
    pub p: usize,
}

/// Rotate the complement of slice `i` into the eigenbasis of its transverse
/// metric `Qᵀ (h − 2.5 t) Q`.
fn metric_complement(
    domain: &SlabDomain,
    basis: &ChannelBasis,
    i: isize,
) -> Result<(Vec<f64>, Mat<f64>), SiError> {
    let o = &basis.o[i.unsigned_abs()];
    if o.ncols() == 0 {
        return Ok((Vec::new(), o.clone()));
    }
    let h = domain.transverse(i, 2.5);
    let r = o.transpose() * &h * o;
    let (ev, v) = sorted_eigh(&r)?;
    Ok((ev, o * &v))
}

impl WeightedModel {
    /// Assemble from a basis.
    ///
    /// # Errors
    ///
    /// Eigen failure.
    pub fn new(domain: &SlabDomain, basis: &ChannelBasis) -> Result<Self, SiError> {
        let nx = domain.nx() as isize;
        let ns = (2 * nx + 1) as usize;
        let sl = |s: usize| s as isize - nx;
        let dims: Vec<usize> = (0..ns).map(|s| basis.p_of(sl(s)).ncols()).collect();
        let mut q = Vec::with_capacity(ns);
        let mut ev = Vec::with_capacity(ns);
        for s in 0..ns {
            let (e, qq) = metric_complement(domain, basis, sl(s))?;
            ev.push(e);
            q.push(qq);
        }
        let mut hs = SliceBlocks::default();
        let mut c = BTreeMap::new();
        for s in 0..ns {
            for t in s.saturating_sub(2)..(s + 3).min(ns) {
                let h = domain.h_block(sl(s), sl(t));
                if t <= s {
                    hs.add(s, t, basis.p_of(sl(s)).transpose() * &h * basis.p_of(sl(t)));
                }
                if q[s].ncols() > 0 {
                    c.insert((s, t), q[s].transpose() * &h * basis.p_of(sl(t)));
                }
            }
        }
        let p = dims.iter().sum();
        Ok(Self {
            dims,
            hs,
            w: (0..ns).map(|s| domain.slice(sl(s)).w).collect(),
            c,
            ev,
            floor: basis.floor,
            p,
        })
    }

    /// `J(E, γ)` as an envelope.
    pub fn j(&self, e: f64, gamma: f64) -> EnvelopeMatrix {
        let mut a = self.hs.clone();
        for (s, &d) in self.dims.iter().enumerate() {
            let shift = Mat::<f64>::from_fn(d, d, |r, q| if r == q { -e } else { 0.0 });
            a.add(s, s, shift);
        }
        let mut w = SliceBlocks::default();
        for (s, &d) in self.dims.iter().enumerate() {
            w.add(
                s,
                s,
                Mat::<f64>::from_fn(d, d, |r, q| if r == q { -self.w[s] } else { 0.0 }),
            );
        }
        let g = gram(&self.c, &self.ev, e + gamma);
        assemble_j(&self.dims, &a, &w, &g, 4)
    }

    /// Two-sided count of `J(E_c, γ + δ)` shifted by `∓δ`: `Some((min pivot,
    /// growth))` when both show `p` negative pivots.
    ///
    /// # Errors
    ///
    /// A zero or non-finite pivot.
    pub fn panel_test(
        &self,
        center: f64,
        half: f64,
        gamma: f64,
    ) -> Result<Option<(f64, f64)>, SiError> {
        let j = self.j(center, gamma + half);
        let a = match envelope_ldl(&j, -half) {
            Ok(f) => f.count,
            Err(_) => return Ok(None),
        };
        let b = match envelope_ldl(&j, half) {
            Ok(f) => f.count,
            Err(_) => return Ok(None),
        };
        Ok((a.negative == self.p && b.negative == self.p)
            .then_some((a.min_pivot.min(b.min_pivot), a.growth.max(b.growth))))
    }

    /// Count at `γ = 0`, then bisect the largest `γ ∈ [0, floor − E]` that passes.
    pub fn test(&self, e: f64, bisections: usize) -> InertiaRow {
        let start = std::time::Instant::now();
        let gap = self.floor - e;
        let count = |gamma: f64| -> Option<PivotCount> {
            envelope_ldl(&self.j(e, gamma), 0.0).ok().map(|f| f.count)
        };
        let first = count(0.0);
        let mut row = InertiaRow {
            energy: e,
            gap,
            passes: false,
            gamma: 0.0,
            negative: first.map_or(usize::MAX, |c| c.negative),
            p: self.p,
            min_pivot: first.map_or(0.0, |c| c.min_pivot),
            growth: first.map_or(f64::INFINITY, |c| c.growth),
            seconds: 0.0,
        };
        if first.is_some_and(|c| c.negative == self.p) {
            row.passes = true;
            let (mut lo, mut hi) = (0.0, gap);
            for _ in 0..bisections {
                let mid = 0.5 * (lo + hi);
                match count(mid) {
                    Some(c) if c.negative == self.p => {
                        lo = mid;
                        row.negative = c.negative;
                        row.min_pivot = c.min_pivot;
                        row.growth = c.growth;
                    }
                    _ => hi = mid,
                }
            }
            row.gamma = lo;
        }
        row.seconds = start.elapsed().as_secs_f64();
        row
    }
}

/// Hybrid certificate model: interior `|i| ≤ cut` with the enriched basis,
/// the interface slices `|i| ≥ cut − 1` kept whole, and exact optical wings.
#[derive(Debug, Clone)]
pub struct Hybrid {
    cut: usize,
    dims: Vec<usize>,
    poff: Vec<usize>,
    qoff: Vec<usize>,
    /// Retained dimension.
    pub p: usize,
    /// Omitted dimension.
    pub q: usize,
    hs: Vec<(usize, usize, Mat<f64>)>,
    b: Vec<(usize, usize, Mat<f64>)>,
    d: Vec<(usize, usize, Mat<f64>)>,
    // Complex copies of the B and D blocks for faer matmul.
    bc: Vec<(usize, usize, Mat<c64>)>,
    dc: Vec<(usize, usize, Mat<c64>)>,
    ev: Vec<Vec<f64>>,
    /// Smallest omitted transverse eigenvalue.
    pub ev_min: f64,
    floor: f64,
    /// Interface DOF (retained coordinates, right side).
    pub bp: Vec<usize>,
    rflip: Vec<usize>,
    qflip: Vec<usize>,
    wing_h: Vec<Mat<f64>>,
    wing_w: Vec<Vec<f64>>,
    wing_c: Vec<Mat<f64>>,
    // The patterns of S(E) and D − E do not depend on E: one symbolic
    // analysis each, reused by every energy's numeric factorization.
    s_symbolic: Option<SymbolicLu<usize>>,
    d_symbolic: Option<SymbolicLlt<usize>>,
    // D at E = 0 with an explicit diagonal, and the value index of each
    // diagonal entry, so D − E is a copy and q subtractions.
    d_base: Option<SparseColMat<usize, f64>>,
    d_diag: Vec<usize>,
}

/// One energy of [`Hybrid::solve`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct HybridRow {
    /// Energy.
    pub energy: f64,
    /// Galerkin hybrid `‖T₀‖_F²`.
    pub hybrid: f64,
    /// Enclosure of the full discrete `P(E)`.
    pub enclosure: TraceEnclosure,
    /// Certified `γ`.
    pub gamma: f64,
    /// Ports kept (all optical directions).
    pub ports: usize,
    /// Residual rank corrected.
    pub residual_rank: usize,
    /// Tail bound of the omitted residual directions.
    pub residual_tail: f64,
    /// FGMRES iterations.
    pub iterations: usize,
    /// FGMRES final relative residual.
    pub relative_residual: f64,
    /// Wing time.
    pub wing_seconds: f64,
    /// Inertia time.
    pub inertia_seconds: f64,
    /// Numeric LU of S and the port solve.
    pub s_seconds: f64,
    /// Residual SVD and the numeric Cholesky of D − E.
    pub setup_seconds: f64,
    /// FGMRES and the correction.
    pub krylov_seconds: f64,
    /// Total time.
    pub seconds: f64,
}

impl Hybrid {
    /// Build the hybrid split at slice `cut`.
    ///
    /// # Errors
    ///
    /// `cut` outside `3..nx − 1`, or an eigen failure.
    pub fn new(domain: &SlabDomain, basis: &ChannelBasis, cut: usize) -> Result<Self, SiError> {
        let nx = domain.nx();
        if cut < 3 || cut + 2 > nx {
            return Err(SiError::value(
                "hybrid cut must leave two interior and two wing slices",
            ));
        }
        let c = cut as isize;
        let ns = 2 * cut + 1;
        let sl = |s: usize| s as isize - c;
        let mut pm: Vec<Mat<f64>> = Vec::with_capacity(ns);
        let mut qm: Vec<Mat<f64>> = Vec::with_capacity(ns);
        let mut ev: Vec<Vec<f64>> = Vec::with_capacity(ns);
        for s in 0..ns {
            let i = sl(s);
            let n = domain.slice(i).idx.len();
            if i.unsigned_abs() + 1 >= cut {
                pm.push(Mat::<f64>::identity(n, n));
                qm.push(Mat::<f64>::zeros(n, 0));
                ev.push(Vec::new());
            } else {
                pm.push(basis.p_of(i).clone());
                let (e, q) = metric_complement(domain, basis, i)?;
                qm.push(q);
                ev.push(e);
            }
        }
        let dims: Vec<usize> = pm.iter().map(Mat::ncols).collect();
        let qdims: Vec<usize> = qm.iter().map(Mat::ncols).collect();
        let mut poff = vec![0];
        let mut qoff = vec![0];
        for s in 0..ns {
            poff.push(poff[s] + dims[s]);
            qoff.push(qoff[s] + qdims[s]);
        }
        let (mut hs, mut b, mut d) = (Vec::new(), Vec::new(), Vec::new());
        for s in 0..ns {
            for t in s.saturating_sub(2)..(s + 3).min(ns) {
                let h = domain.h_block(sl(s), sl(t));
                hs.push((s, t, pm[s].transpose() * &h * &pm[t]));
                if qdims[s] > 0 {
                    b.push((s, t, qm[s].transpose() * &h * &pm[t]));
                    if qdims[t] > 0 {
                        d.push((s, t, qm[s].transpose() * &h * &qm[t]));
                    }
                }
            }
        }
        let flip = |off: &[usize], dims: &[usize]| -> Vec<usize> {
            let mut f = vec![0; off[ns]];
            for s in 0..ns {
                for l in 0..dims[s] {
                    f[off[s] + l] = off[ns - 1 - s] + l;
                }
            }
            f
        };
        let rflip = flip(&poff, &dims);
        let qflip = flip(&qoff, &qdims);
        // Interface: interior points of slices cut - 1, cut coupled to slices
        // cut + 1, cut + 2.
        let mut ib: Vec<(isize, usize)> = Vec::new();
        for i in [c - 1, c] {
            let n = domain.slice(i).idx.len();
            for l in 0..n {
                let hit = [c + 1, c + 2].iter().any(|&e| {
                    e - i <= 2 && domain.coupling_pairs(i, e).iter().any(|&(a, _)| a == l)
                });
                if hit {
                    ib.push((i, l));
                }
            }
        }
        let bp: Vec<usize> = ib
            .iter()
            .map(|&(i, l)| poff[(i + c) as usize] + l)
            .collect();
        let groups = outer_groups(nx, cut + 1);
        let mut wing_h = Vec::new();
        let mut wing_w = Vec::new();
        let mut wing_c = Vec::new();
        let dim = |i: isize| domain.slice(i).idx.len();
        for (gi, g) in groups.iter().enumerate() {
            let n: usize = g.iter().map(|&i| dim(i)).sum();
            let mut h = Mat::<f64>::zeros(n, n);
            let mut w = Vec::with_capacity(n);
            let mut u = 0;
            for &i in g {
                let mut v = 0;
                for &j in g {
                    let blk = domain.h_block(i, j);
                    for r in 0..dim(i) {
                        for q in 0..dim(j) {
                            h[(u + r, v + q)] = blk[(r, q)];
                        }
                    }
                    v += dim(j);
                }
                w.extend(std::iter::repeat_n(domain.slice(i).w, dim(i)));
                u += dim(i);
            }
            let cc = if gi + 1 < groups.len() {
                let next = &groups[gi + 1];
                let m: usize = next.iter().map(|&i| dim(i)).sum();
                let mut cm = Mat::<f64>::zeros(n, m);
                let mut u = 0;
                for &i in g {
                    let mut v = 0;
                    for &j in next {
                        if i.abs_diff(j) <= 2 {
                            let blk = domain.h_block(i, j);
                            for r in 0..dim(i) {
                                for q in 0..dim(j) {
                                    cm[(u + r, v + q)] = blk[(r, q)];
                                }
                            }
                        }
                        v += dim(j);
                    }
                    u += dim(i);
                }
                cm
            } else {
                let mut cm = Mat::<f64>::zeros(n, ib.len());
                let mut u = 0;
                for &i in g {
                    for (col, &(j, l)) in ib.iter().enumerate() {
                        if i.abs_diff(j) <= 2 {
                            let val = domain.coupling_value(i.abs_diff(j));
                            for (a, bb) in domain.coupling_pairs(i, j) {
                                if bb == l {
                                    cm[(u + a, col)] = val;
                                }
                            }
                        }
                    }
                    u += dim(i);
                }
                cm
            };
            wing_h.push(h);
            wing_w.push(w);
            wing_c.push(cc);
        }
        let ev_min = ev.iter().flatten().copied().fold(f64::INFINITY, f64::min);
        let mut hy = Self {
            cut,
            p: poff[ns],
            q: qoff[ns],
            dims,
            poff,
            qoff,
            hs,
            bc: to_complex(&b),
            dc: to_complex(&d),
            b,
            d,
            ev,
            ev_min,
            floor: basis.floor,
            bp,
            rflip,
            qflip,
            wing_h,
            wing_w,
            wing_c,
            s_symbolic: None,
            d_symbolic: None,
            d_base: None,
            d_diag: Vec::new(),
        };
        let m = hy.bp.len();
        let pattern = hy.s_matrix(0.0, &Mat::<c64>::from_fn(m, m, |_, _| c64::new(1.0, 1.0)))?;
        hy.s_symbolic = Some(
            SymbolicLu::try_new(pattern.symbolic())
                .map_err(|e| SiError::runtime(format!("S symbolic: {e:?}")))?,
        );
        let d = hy.d_matrix(0.0)?;
        hy.d_diag = (0..hy.q)
            .map(|j| {
                let rows = d.symbolic().row_idx_of_col_raw(j);
                let at = rows
                    .iter()
                    .position(|&i| i == j)
                    .ok_or_else(|| SiError::runtime("missing explicit diagonal entry"))?;
                Ok(d.symbolic().col_ptr()[j] + at)
            })
            .collect::<Result<Vec<_>, SiError>>()?;
        hy.d_symbolic = Some(
            SymbolicLlt::try_new(d.symbolic(), Side::Lower)
                .map_err(|e| SiError::runtime(format!("D symbolic: {e:?}")))?,
        );
        hy.d_base = Some(d);
        Ok(hy)
    }

    fn d_matrix(&self, e: f64) -> Result<SparseColMat<usize, f64>, SiError> {
        let mut trip = Vec::new();
        for (s, t, m) in &self.d {
            for a in 0..m.nrows() {
                for b in 0..m.ncols() {
                    if m[(a, b)] != 0.0 {
                        trip.push(Triplet::new(
                            self.qoff[*s] + a,
                            self.qoff[*t] + b,
                            m[(a, b)],
                        ));
                    }
                }
            }
        }
        for i in 0..self.q {
            trip.push(Triplet::new(i, i, -e));
        }
        SparseColMat::try_new_from_triplets(self.q, self.q, &trip)
            .map_err(|e| SiError::runtime(format!("D assembly: {e:?}")))
    }

    /// Split slice.
    pub fn cut(&self) -> usize {
        self.cut
    }

    /// Interface self-energy and real optical factor of the right wing.
    ///
    /// # Errors
    ///
    /// Wing elimination or SVD failure.
    pub fn wing(&self, e: f64) -> Result<(Mat<c64>, Mat<f64>), SiError> {
        let w = optical_wing(&self.wing_h, &self.wing_w, &self.wing_c, e)?;
        let (fr, _) = real_optical_factor(&w.y)?;
        Ok((w.sigma, fr))
    }

    fn s_matrix(&self, e: f64, sigma: &Mat<c64>) -> Result<SparseColMat<usize, c64>, SiError> {
        let mut trip = Vec::new();
        for (s, t, m) in &self.hs {
            for r in 0..m.nrows() {
                for c in 0..m.ncols() {
                    if m[(r, c)] != 0.0 {
                        trip.push(Triplet::new(
                            self.poff[*s] + r,
                            self.poff[*t] + c,
                            c64::new(m[(r, c)], 0.0),
                        ));
                    }
                }
            }
        }
        for i in 0..self.p {
            trip.push(Triplet::new(i, i, c64::new(-e, 0.0)));
        }
        for (a, &ra) in self.bp.iter().enumerate() {
            for (b, &rb) in self.bp.iter().enumerate() {
                let v = -sigma[(a, b)];
                trip.push(Triplet::new(ra, rb, v));
                trip.push(Triplet::new(self.rflip[ra], self.rflip[rb], v));
            }
        }
        SparseColMat::try_new_from_triplets(self.p, self.p, &trip)
            .map_err(|e| SiError::runtime(format!("S assembly: {e:?}")))
    }

    /// `J(E, γ)` of the hybrid, interface self-energies included.
    pub fn j_matrix(&self, e: f64, sigma: &Mat<c64>, gamma: f64) -> EnvelopeMatrix {
        let mut a = SliceBlocks::default();
        for (s, t, m) in &self.hs {
            if t <= s {
                a.add(*s, *t, m.clone());
            }
        }
        for (s, &d) in self.dims.iter().enumerate() {
            a.add(
                s,
                s,
                Mat::<f64>::from_fn(d, d, |r, q| if r == q { -e } else { 0.0 }),
            );
        }
        // Re S and Im S pick up −Σ at the two interfaces.
        let slice_of = |g: usize| -> (usize, usize) {
            let s = self.poff.partition_point(|&o| o <= g) - 1;
            (s, g - self.poff[s])
        };
        let mut pending: BTreeMap<(usize, usize), (Mat<f64>, Mat<f64>)> = BTreeMap::new();
        let left: Vec<usize> = self.bp.iter().map(|&g| self.rflip[g]).collect();
        for rows in [&self.bp, &left] {
            for (x, &gx) in rows.iter().enumerate() {
                for (y, &gy) in rows.iter().enumerate() {
                    let (s, r) = slice_of(gx);
                    let (t, q) = slice_of(gy);
                    if t > s {
                        continue;
                    }
                    let (re, im) = pending.entry((s, t)).or_insert_with(|| {
                        (
                            Mat::<f64>::zeros(self.dims[s], self.dims[t]),
                            Mat::<f64>::zeros(self.dims[s], self.dims[t]),
                        )
                    });
                    re[(r, q)] -= sigma[(x, y)].re;
                    im[(r, q)] -= sigma[(x, y)].im;
                }
            }
        }
        let mut w = SliceBlocks::default();
        for ((s, t), (re, im)) in pending {
            a.add(s, t, re);
            w.add(s, t, im);
        }
        let cmap: BTreeMap<(usize, usize), Mat<f64>> = self
            .b
            .iter()
            .map(|(s, t, m)| ((*s, *t), m.clone()))
            .collect();
        let g = gram(&cmap, &self.ev, e + gamma);
        assemble_j(&self.dims, &a, &w, &g, 4)
    }

    /// Largest `γ = (floor − E) / 2^k` whose inertia count passes.
    pub fn gap(&self, e: f64, sigma: &Mat<c64>) -> Option<(f64, PivotCount)> {
        let mut gamma = self.floor - e;
        for _ in 0..50 {
            if gamma >= self.ev_min - e {
                gamma *= 0.5;
                continue;
            }
            if let Ok(f) = envelope_ldl(&self.j_matrix(e, sigma, gamma), 0.0) {
                if f.count.negative == self.p {
                    return Some((gamma, f.count));
                }
            }
            gamma *= 0.5;
        }
        None
    }

    fn b_apply(&self, x: &Mat<c64>) -> Mat<c64> {
        let mut y = Mat::<c64>::zeros(self.q, x.ncols());
        for (s, t, m) in &self.bc {
            block_mul(&mut y, self.qoff[*s], m.as_ref(), x, self.poff[*t]);
        }
        y
    }

    fn bt_apply(&self, x: &Mat<c64>) -> Mat<c64> {
        let mut y = Mat::<c64>::zeros(self.p, x.ncols());
        for (s, t, m) in &self.bc {
            block_mul(&mut y, self.poff[*t], m.transpose(), x, self.qoff[*s]);
        }
        y
    }

    fn d_apply(&self, e: f64, x: &Mat<c64>) -> Mat<c64> {
        let mut y = Mat::<c64>::from_fn(self.q, x.ncols(), |i, j| x[(i, j)] * (-e));
        for (s, t, m) in &self.dc {
            block_mul(&mut y, self.qoff[*s], m.as_ref(), x, self.qoff[*t]);
        }
        y
    }

    /// Enclose the full discrete `P(E)` to relative width `target`.
    ///
    /// # Errors
    ///
    /// A failed factorization, a failed inertia certificate, or FGMRES failure.
    pub fn solve(&self, e: f64, target: f64) -> Result<HybridRow, SiError> {
        let start = std::time::Instant::now();
        let (sigma, fr) = self.wing(e)?;
        let wing_seconds = start.elapsed().as_secs_f64();
        let (g, _) = self
            .gap(e, &sigma)
            .ok_or_else(|| SiError::runtime(format!("no certified gap at E = {e}")))?;
        let inertia_seconds = start.elapsed().as_secs_f64() - wing_seconds;
        let mark = std::time::Instant::now();
        let r = fr.ncols();
        let s = self.s_matrix(e, &sigma)?;
        let symbolic = self
            .s_symbolic
            .clone()
            .ok_or_else(|| SiError::runtime("S symbolic missing"))?;
        let s_lu = Lu::try_new_with_symbolic(symbolic, s.as_ref())
            .map_err(|e| SiError::runtime(format!("S LU: {e:?}")))?;
        let mut fl = Mat::<c64>::zeros(self.p, r);
        for (a, &row) in self.bp.iter().enumerate() {
            for j in 0..r {
                fl[(row, j)] = c64::new(fr[(a, j)], 0.0);
            }
        }
        let mut xl = fl.clone();
        s_lu.solve_in_place_with_conj(Conj::No, xl.as_mut());
        let fr_rows = Mat::<c64>::from_fn(self.p, r, |i, j| fl[(self.rflip[i], j)]);
        let t0 = fr_rows.transpose() * &xl;
        let s_seconds = mark.elapsed().as_secs_f64();
        let mark = std::time::Instant::now();
        let nr = fro(&t0);
        let goal = target * nr / ((1.0 + target).sqrt() + 1.0);
        let mut rfull = self.b_apply(&xl);
        for v in rfull.as_mut().col_iter_mut() {
            for z in v.iter_mut() {
                *z = -*z;
            }
        }
        // Right singular pairs from the small Gram rᴴr; the tail of a rank-k
        // projection is measured on r itself, ‖r − r V_k V_kᴴ‖_F, so no small
        // singular value is read from a squared spectrum.
        let gram_r = rfull.adjoint() * &rfull;
        let evd = gram_r
            .self_adjoint_eigen(Side::Lower)
            .map_err(|e| SiError::runtime(format!("residual Gram eigen: {e:?}")))?;
        let lam = evd.S().column_vector();
        let mut order: Vec<usize> = (0..r).collect();
        order.sort_by(|&i, &j| lam[j].re.total_cmp(&lam[i].re));
        let sv: Vec<f64> = order.iter().map(|&i| lam[i].re.max(0.0).sqrt()).collect();
        let vecs = evd.U();
        let s1 = sv.first().copied().unwrap_or(0.0);
        let (guess, _) = residual_rank(&sv, g, goal / 2.0);
        let mut rank = guess.max(1).min(r);
        let mut trunc;
        loop {
            let vk = Mat::<c64>::from_fn(r, rank, |i, j| vecs[(i, order[j])]);
            let proj = &rfull * &vk * vk.adjoint();
            let mut tail = rfull.clone();
            tail -= &proj;
            trunc = if rank == r {
                0.0
            } else {
                2.0 * s1 * fro(&tail) / g
            };
            if trunc <= goal / 2.0 || rank == r {
                break;
            }
            rank += 1;
        }
        let vk = Mat::<c64>::from_fn(r, rank, |i, j| vecs[(i, order[j])]);
        // r_k = (r V_k) V_kᴴ: rr = r V_k and vh = V_kᴴ.
        let rr = &rfull * &vk;
        let vh = vk.adjoint().to_owned();
        // D − E ⪰ A(E) − E ≻ γ I on a certified energy, so the exact
        // preconditioner is a sparse Cholesky factor; failure is a refusal.
        let mut d_mat = self
            .d_base
            .clone()
            .ok_or_else(|| SiError::runtime("D base missing"))?;
        {
            let vals = d_mat.val_mut();
            for &k in &self.d_diag {
                vals[k] -= e;
            }
        }
        let d_symbolic = self
            .d_symbolic
            .clone()
            .ok_or_else(|| SiError::runtime("D symbolic missing"))?;
        let d_lu = Llt::try_new_with_symbolic(d_symbolic, d_mat.as_ref(), Side::Lower)
            .map_err(|e| SiError::runtime(format!("D − E is not positive definite: {e:?}")))?;
        let setup_seconds = mark.elapsed().as_secs_f64();
        let mark = std::time::Instant::now();
        let q = self.q;
        let unpack = |x: ArrayView1<f64>| {
            Mat::<c64>::from_fn(q, rank, |i, j| {
                c64::new(x[2 * q * j + i], x[2 * q * j + q + i])
            })
        };
        let pack = |m: &Mat<c64>| {
            let mut out = Array1::<f64>::zeros(2 * q * rank);
            for j in 0..rank {
                for i in 0..q {
                    out[2 * q * j + i] = m[(i, j)].re;
                    out[2 * q * j + q + i] = m[(i, j)].im;
                }
            }
            out
        };
        let k_apply = |m: &Mat<c64>| -> Mat<c64> {
            let mut y = self.bt_apply(m);
            s_lu.solve_in_place_with_conj(Conj::No, y.as_mut());
            let by = self.b_apply(&y);
            let mut out = self.d_apply(e, m);
            out -= &by;
            out
        };
        let rhs = pack(&rr);
        let rhs_norm = rhs.dot(&rhs).sqrt();
        let allowed = (g * (goal - trunc).max(0.5 * goal)).sqrt();
        let rtol = (allowed / rhs_norm).clamp(1e-14, 0.5);
        let config = rgmin::Fgmres::default()
            .with_rtol(rtol)
            .with_restart(40)
            .with_max_products(400);
        let report = rgmin::fgmres::<_, _, _, SiError>(
            |x| Ok(pack(&k_apply(&unpack(x)))),
            |x| {
                let mut m = Mat::<f64>::from_fn(q, 2 * rank, |i, j| x[q * j + i]);
                d_lu.solve_in_place_with_conj(Conj::No, m.as_mut());
                let mut out = Array1::<f64>::zeros(2 * q * rank);
                for j in 0..2 * rank {
                    for i in 0..q {
                        out[q * j + i] = m[(i, j)];
                    }
                }
                Ok(out)
            },
            rhs.view(),
            None,
            &config,
            |_| {},
        )?;
        let um = unpack(report.x.view());
        let ku = k_apply(&um);
        let mut res = rr.clone();
        res -= &ku;
        let flip_rows =
            |m: &Mat<c64>| Mat::<c64>::from_fn(q, m.ncols(), |i, j| m[(self.qflip[i], j)]);
        let rr_r = flip_rows(&rr);
        let um_r = flip_rows(&um);
        let mut corr = rr_r.transpose() * &um;
        corr += um_r.transpose() * &rr;
        corr -= um_r.transpose() * &ku;
        let mut tc = t0.clone();
        tc += vh.transpose() * &corr * &vh;
        let res_norm = fro(&res);
        let enclosure = bilinear_enclosure(fro(&tc), res_norm, res_norm, g, trunc);
        let krylov_seconds = mark.elapsed().as_secs_f64();
        Ok(HybridRow {
            energy: e,
            hybrid: nr * nr,
            enclosure,
            gamma: g,
            ports: r,
            residual_rank: rank,
            residual_tail: trunc,
            iterations: report.iterations,
            relative_residual: res_norm / rhs_norm.max(f64::MIN_POSITIVE),
            wing_seconds,
            inertia_seconds,
            s_seconds,
            setup_seconds,
            krylov_seconds,
            seconds: start.elapsed().as_secs_f64(),
        })
    }
}

fn to_complex(blocks: &[(usize, usize, Mat<f64>)]) -> Vec<(usize, usize, Mat<c64>)> {
    blocks
        .iter()
        .map(|(s, t, m)| {
            (
                *s,
                *t,
                Mat::<c64>::from_fn(m.nrows(), m.ncols(), |i, j| c64::new(m[(i, j)], 0.0)),
            )
        })
        .collect()
}

/// `y[row.., :] += m · x[col.., :]` on the block's rows and columns.
fn block_mul(y: &mut Mat<c64>, row: usize, m: faer::MatRef<'_, c64>, x: &Mat<c64>, col: usize) {
    let n = x.ncols();
    faer::linalg::matmul::matmul(
        y.as_mut().submatrix_mut(row, 0, m.nrows(), n),
        faer::Accum::Add,
        m,
        x.as_ref().submatrix(col, 0, m.ncols(), n),
        c64::new(1.0, 0.0),
        faer::Par::Seq,
    );
}

/// Direct dense elimination of the right wing, for comparison with the QR
/// factor recursion: returns `Σ` and `F = Re(X* X)` from the stacked
/// `√(2W) A⁻¹ C` of the whole wing.
///
/// # Errors
///
/// A singular wing.
pub fn wing_direct(h: &Hybrid, e: f64) -> Result<(Mat<c64>, Mat<f64>), SiError> {
    let sizes: Vec<usize> = h.wing_h.iter().map(Mat::nrows).collect();
    let n: usize = sizes.iter().sum();
    let mut off = Vec::with_capacity(sizes.len() + 1);
    let mut acc = 0usize;
    off.push(acc);
    for &s in &sizes {
        acc += s;
        off.push(acc);
    }
    let m = h
        .wing_c
        .last()
        .ok_or_else(|| SiError::value("empty wing coupling list"))?
        .ncols();
    let mut a = Mat::<c64>::zeros(n, n);
    let mut w = vec![0.0; n];
    for (k, blk) in h.wing_h.iter().enumerate() {
        for i in 0..sizes[k] {
            for j in 0..sizes[k] {
                a[(off[k] + i, off[k] + j)] = c64::new(blk[(i, j)], 0.0);
            }
            a[(off[k] + i, off[k] + i)] -= c64::new(e, h.wing_w[k][i]);
            w[off[k] + i] = h.wing_w[k][i];
        }
        if k + 1 < sizes.len() {
            let c = &h.wing_c[k];
            for i in 0..sizes[k] {
                for j in 0..sizes[k + 1] {
                    a[(off[k] + i, off[k + 1] + j)] = c64::new(c[(i, j)], 0.0);
                    a[(off[k + 1] + j, off[k] + i)] = c64::new(c[(i, j)], 0.0);
                }
            }
        }
    }
    let last = sizes.len() - 1;
    let mut cfull = Mat::<c64>::zeros(n, m);
    for i in 0..sizes[last] {
        for j in 0..m {
            cfull[(off[last] + i, j)] = c64::new(h.wing_c[last][(i, j)], 0.0);
        }
    }
    let mut z = cfull.clone();
    a.partial_piv_lu()
        .solve_in_place_with_conj(Conj::No, z.as_mut());
    let sigma = cfull.transpose() * &z;
    let x = Mat::<c64>::from_fn(n, m, |i, j| z[(i, j)] * (2.0 * w[i]).sqrt());
    let f = x.adjoint() * &x;
    Ok((sigma, Mat::<f64>::from_fn(m, m, |i, j| f[(i, j)].re)))
}

/// Local closed-channel Schur certificate on slice `i` at energy `e`: seed
/// `m`, total rank `k`, response probes at `e_ref`, high block metric
/// `h − 2.5 t` (the longitudinal kinetic is positive semidefinite).
///
/// # Errors
///
/// Eigen, SVD or factorization failure.
pub fn local_closed_check(
    domain: &SlabDomain,
    i: isize,
    m: usize,
    k: usize,
    e_ref: f64,
    e: f64,
) -> Result<Option<crate::coherent_certificate::ClosedSchurCheck>, SiError> {
    let nx = domain.nx() as isize;
    let (w, u) = sorted_eigh(&domain.transverse(i, 2.5))?;
    let n = w.len();
    let lo = m.min(n);
    if lo == n {
        return Ok(None);
    }
    let hi = cols(&u, lo..n);
    let eig: Vec<f64> = w[lo..].iter().map(|v| v + 2.5 * domain.t).collect();
    let mut blocks = Vec::new();
    for di in [-2isize, -1, 1, 2] {
        let j = i + di;
        if j.abs() > nx {
            continue;
        }
        let (_, vj) = sorted_eigh(&domain.transverse(j, 2.5))?;
        let mj = m.min(vj.ncols());
        let coef = domain.coupling_value(di.unsigned_abs());
        let mut c = Mat::<f64>::zeros(n - lo, mj);
        for (a, b) in domain.coupling_pairs(i, j) {
            for r in 0..n - lo {
                for q in 0..mj {
                    c[(r, q)] += coef * hi[(a, r)] * vj[(b, q)];
                }
            }
        }
        blocks.push(c);
    }
    let total: usize = blocks.iter().map(Mat::ncols).sum();
    let mut c = Mat::<f64>::zeros(n - lo, total);
    let mut off = 0;
    for b in &blocks {
        for r in 0..b.nrows() {
            for q in 0..b.ncols() {
                c[(r, off + q)] = b[(r, q)];
            }
        }
        off += b.ncols();
    }
    let probe = Mat::<f64>::from_fn(n - lo, total, |r, q| c[(r, q)] / (eig[r] - e_ref));
    let svd = probe
        .svd()
        .map_err(|e| SiError::runtime(format!("local SVD: {e:?}")))?;
    let keep = (k.saturating_sub(m)).min(n - lo);
    let v = cols(&svd.U().to_owned(), 0..keep);
    let d: Vec<f64> = eig.iter().map(|x| x - e).collect();
    crate::coherent_certificate::galerkin_closed_schur(&d, &c, &v).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Symmetric Eckart barrier along `x` with a bending harmonic channel and a
    /// coupling that changes the transverse frequency through the barrier.
    fn toy() -> SlabDomain {
        let params = SlabParams {
            dx: 0.25,
            length: 4.0,
            cap_start: 2.5,
            v_cut: 0.9,
            cap_strength: 0.25,
            mass: 8.0,
            wedge_slope: 0.0,
            wedge_offset: -1.0,
            y_stop: 3.0,
        };
        SlabDomain::new(params, |xs, ys| {
            Ok(xs
                .iter()
                .zip(ys)
                .map(|(&x, &y)| {
                    let c = 1.0 / x.cosh();
                    let om = 0.8 * (1.0 - 0.3 * c * c);
                    0.2 * c * c + 0.5 * om * om * (y - 1.5 - 0.1 * x * x).powi(2)
                })
                .collect())
        })
        .unwrap()
    }

    #[test]
    fn full_enrichment_reproduces_the_full_grid() {
        let d = toy();
        let full = full_slab(&d);
        let max_n = d.slices.iter().map(|s| s.idx.len()).max().unwrap();
        let basis = ChannelBasis::build(&d, max_n, max_n, 0.05).unwrap();
        let red = basis.reduced(&d);
        for e in [0.08, 0.15, 0.3] {
            let a = full.eval(e);
            let b = red.eval(e);
            assert!((a - b).abs() <= 1e-10 * a.abs().max(1e-12), "{e}: {a} {b}");
            assert!(a > 0.0 && a < 2.0);
        }
    }

    #[test]
    fn sparse_direct_flux_matches_the_grouped_caroli_trace() {
        let d = toy();
        let full = full_slab(&d);
        let direct = FullSparse::new(&d).unwrap();
        assert_eq!(direct.dim(), d.dof());
        for e in [0.08, 0.15, 0.3] {
            let a = full.eval(e);
            let b = direct.eval(e).unwrap();
            assert!((a - b).abs() <= 1e-9 * a.abs().max(1e-12), "{e}: {a} {b}");
        }
    }

    #[test]
    fn tridiagonal_bisection_finds_harmonic_levels() {
        let (dx, n) = (0.01, 2001);
        let t = 1.0 / (dx * dx);
        let diag: Vec<f64> = (0..n)
            .map(|i| {
                let x = (i as f64 - 1000.0) * dx;
                2.0 * t + 0.5 * x * x * 2.0
            })
            .collect();
        // H = −d² + x², a harmonic oscillator with levels 2j + 1; the
        // second-order grid is accurate to O(dx²).
        let ev = tridiagonal_lowest(&diag, -t, 3);
        for (j, e) in ev.iter().enumerate() {
            let exact = 2.0 * j as f64 + 1.0;
            assert!((e - exact).abs() < 1e-3, "{j}: {e} {exact}");
        }
    }

    #[test]
    fn local_closed_with_every_mode_is_the_full_grid() {
        let d = toy();
        let full = full_slab(&d);
        let max_n = d.slices.iter().map(|s| s.idx.len()).max().unwrap();
        let closed = LocalClosed::new(&d, max_n).unwrap();
        for e in [0.08, 0.15, 0.3] {
            let a = full.eval(e);
            let b = closed.eval(e);
            assert!((a - b).abs() <= 1e-9 * a.abs().max(1e-12), "{e}: {a} {b}");
        }
    }

    #[test]
    fn response_enrichment_beats_plain_eigenbasis_at_equal_rank() {
        let d = toy();
        let full = full_slab(&d);
        let e = 0.15;
        let p = full.eval(e);
        let plain = ChannelBasis::build(&d, 4, 4, 0.05)
            .unwrap()
            .reduced(&d)
            .eval(e);
        let enriched = ChannelBasis::build(&d, 2, 4, 0.05)
            .unwrap()
            .reduced(&d)
            .eval(e);
        assert!(
            (enriched - p).abs() < (plain - p).abs(),
            "{p} {plain} {enriched}"
        );
    }

    #[test]
    fn weighted_inertia_certifies_the_dense_omitted_gap() {
        let d = toy();
        let basis = ChannelBasis::build(&d, 3, 5, 0.05).unwrap();
        let model = WeightedModel::new(&d, &basis).unwrap();
        let e = 0.1;
        let row = model.test(e, 10);
        assert!(row.passes, "{row:?}");
        assert!(row.gamma > 0.0);
        // Dense check: Herm(K) ⪰ γ I for K = D − B S⁻¹ Bᵀ on the whole slab.
        let nx = d.nx() as isize;
        let mut pcols = Vec::new();
        let mut qcols = Vec::new();
        let mut off = vec![0];
        for i in -nx..=nx {
            off.push(off.last().unwrap() + d.slice(i).idx.len());
        }
        let n = *off.last().unwrap();
        let mut h = Mat::<c64>::zeros(n, n);
        for i in -nx..=nx {
            for j in -nx..=nx {
                if i.abs_diff(j) <= 2 {
                    let b = d.h_block(i, j);
                    let (oi, oj) = (off[(i + nx) as usize], off[(j + nx) as usize]);
                    for r in 0..b.nrows() {
                        for c in 0..b.ncols() {
                            h[(oi + r, oj + c)] = c64::new(b[(r, c)], 0.0);
                        }
                    }
                }
            }
            let oi = off[(i + nx) as usize];
            for r in 0..d.slice(i).idx.len() {
                h[(oi + r, oi + r)] -= c64::new(e, d.slice(i).w);
            }
            let (_, q) = metric_complement(&d, &basis, i).unwrap();
            pcols.push((oi, basis.p_of(i).clone()));
            qcols.push((oi, q));
        }
        let embed = |list: &[(usize, Mat<f64>)]| {
            let m: usize = list.iter().map(|(_, x)| x.ncols()).sum();
            let mut out = Mat::<c64>::zeros(n, m);
            let mut c0 = 0;
            for (o, x) in list {
                for r in 0..x.nrows() {
                    for c in 0..x.ncols() {
                        out[(o + r, c0 + c)] = c64::new(x[(r, c)], 0.0);
                    }
                }
                c0 += x.ncols();
            }
            out
        };
        let pm = embed(&pcols);
        let qm = embed(&qcols);
        let s = pm.transpose() * &h * &pm;
        let b = qm.transpose() * &h * &pm;
        let dd = qm.transpose() * &h * &qm;
        let mut sib = b.transpose().to_owned();
        s.partial_piv_lu()
            .solve_in_place_with_conj(Conj::No, sib.as_mut());
        let k = &dd - &b * &sib;
        let herm = Mat::<f64>::from_fn(k.nrows(), k.ncols(), |i, j| {
            0.5 * (k[(i, j)].re + k[(j, i)].re)
        });
        let ev = herm.self_adjoint_eigenvalues(Side::Lower).unwrap();
        let min = ev.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(min >= row.gamma * (1.0 - 1e-9), "{min} < {}", row.gamma);
    }

    #[test]
    fn hybrid_enclosure_contains_the_full_grid_transmission() {
        let d = toy();
        let full = full_slab(&d);
        let basis = ChannelBasis::build(&d, 3, 5, 0.05).unwrap();
        let hy = Hybrid::new(&d, &basis, 6).unwrap();
        assert!(hy.q > 0 && hy.p > 0);
        for e in [0.1, 0.2] {
            let truth = full.eval(e);
            let row = hy.solve(e, 1e-6).unwrap();
            let enc = row.enclosure;
            assert!(
                enc.lower <= truth && truth <= enc.upper,
                "{e}: {truth} not in {enc:?}"
            );
            assert!((enc.upper - enc.center) <= 1e-5 * truth, "{enc:?}");
            let (sd, _) = wing_direct(&hy, e).unwrap();
            let (sq, _) = hy.wing(e).unwrap();
            let n = sd.nrows();
            let diff: f64 = (0..n)
                .flat_map(|a| (0..n).map(move |b| (a, b)))
                .map(|(a, b)| (sd[(a, b)] - sq[(a, b)]).norm())
                .fold(0.0, f64::max);
            assert!(diff < 1e-12, "{diff}");
        }
    }
}
