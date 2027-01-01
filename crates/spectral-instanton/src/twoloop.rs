//! Two-loop (order ħ) correction around the periodic orbit, in the cosine basis.
//!
//! One degree of freedom, ħ = 1. The orbit is `x(τ) = Σ c_k cos(2πkτ/β)`.
//! Expanding the action `S[x_cl + η]` to quartic order, the order-ħ correction
//! to the orbit's contribution is the sum of four Wick diagrams on the closed
//! orbit, with `G = L⁻¹` the fluctuation propagator of
//! `L = −m∂τ² + V''(x_cl(τ))` on the complement of the time-translation zero
//! mode (the negative mode stays in `G`):
//!
//! * figure-eight, `−(1/8) ∫ V⁗ G(τ,τ)²`;
//! * dumbbell, `(1/8) ∬ V‴(τ) G(τ,τ) G(τ,τ') G(τ',τ') V‴(τ')`;
//! * sunset, `(1/12) ∬ V‴(τ) G(τ,τ')³ V‴(τ')`;
//! * the Faddeev–Popov term of the zero-mode collective coordinate,
//!   `(1/2B) ∫ V‴(τ) G(τ,τ) (G m ẍ_cl)(τ)`, with `B = ∮ m ẋ_cl²`.
//!
//! Their sum is `Γ₁`, the first coefficient of the ħ series of the orbit's
//! rate factor. It is the same number as `Γ(x)+Γ(t)−Γ(r)` of the ring-polymer
//! instanton rate with perturbative corrections (RPI+PC; Dušek, Lawrence and
//! Richardson, arXiv:2509.01454, Eqs. (9)–(12)), which is an expansion in
//! imaginary-time beads of the same Wick sum. Their exponentiated form,
//! Eq. (43), is the cumulant `κ_inst exp(Γ₁)` here. That paper states that
//! RPI+PC is not accurate near crossover. What is new here is the
//! cosine-basis evaluation, the split of `Γ₁` into the part that the energy
//! integral over the orbit family reproduces and the part that does not, and
//! a heuristic uniform completion.
//!
//! The propagator in the truncated basis is `G^K`. Its ultraviolet tail is
//! replaced by the analytic periodic Green function of `−m∂τ² + mν²`,
//! `G = G_ν + (G^K − G_ν^K)`, so the remaining truncation error is a power of
//! `1/K`. A Richardson ladder in `K` and a Romberg ladder in the trapezoid
//! step (the kink of `G` at `τ = τ'` leaves an even power series in the step)
//! give the value; the differences between the last two rungs are the bars.
//!
//! References: Richardson, J. Chem. Phys. 148, 202330 (2018) and Richardson and
//! Althorpe, ibid. 131, 214106 (2009) for ring-polymer instantons;
//! Kryvohuz, J. Chem. Phys. 134, 114103 (2011) for the semiclassical
//! thermal-rate expansion about the instanton; Lawrence, J. Chem. Phys. 161,
//! 184115 (2024) for the uniform treatment at crossover; Kemble, Phys. Rev. 48,
//! 549 (1935) for the uniform barrier transmission; Dunne and Ünsal, Phys. Rev.
//! D 89, 105009 (2014) for the resurgent structure of the ħ series.

use ndarray::Array2;
use std::f64::consts::PI;

use crate::counter::CallCounter;
use crate::error::{SiError, TwoLoopRefusal};
use crate::hill::{action_tolerance, LN_KAPPA_CERTIFICATION_BAR};
use crate::linalg;
use crate::orbit::{solve_orbit, OrbitSeed};
use crate::outward::{add_up, div_up, neg_ln_one_minus_up, sub_down};
use crate::pes::Pes;
use crate::quad::gauss_legendre_rule;

/// Largest Fourier truncation of the propagator the dense kernels hold.
const K_TOP_LIMIT: usize = 512;

fn lt(a: f64, b: f64) -> bool {
    a.partial_cmp(&b) == Some(std::cmp::Ordering::Less)
}

fn le(a: f64, b: f64) -> bool {
    matches!(
        a.partial_cmp(&b),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    )
}

fn refuse(r: TwoLoopRefusal) -> SiError {
    SiError::two_loop(r)
}

/// `max |v|` over `values`, or the typed refusal at `stage` when an entry is
/// NaN or infinite. A bare `fold` with `f64::max` drops NaN.
fn checked_sup(values: &[f64], stage: &'static str) -> Result<f64, SiError> {
    let mut sup = 0.0_f64;
    for v in values {
        if !v.is_finite() {
            return Err(refuse(TwoLoopRefusal::NonFinite {
                stage: stage.into(),
            }));
        }
        if v.abs() > sup {
            sup = v.abs();
        }
    }
    Ok(sup)
}

struct Derivs {
    v0: Vec<f64>,
    v1: Vec<f64>,
    v2: Vec<f64>,
    v3: Vec<f64>,
    v4: Vec<f64>,
}

fn derivatives<P: Pes>(pes: &mut P, x: &[f64]) -> Result<Derivs, SiError> {
    let n = x.len();
    let ev = pes.evaluate(x, n, 1, 1);
    let v1 = ev
        .gradient
        .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
    let mut v2 = Vec::with_capacity(n);
    let mut v3 = Vec::with_capacity(n);
    let mut v4 = Vec::with_capacity(n);
    for &xi in x {
        let d = pes.directional(&[xi], &[1.0])?;
        v2.push(d.value[0]);
        v3.push(d.cubic[0]);
        v4.push(d.quartic[0]);
    }
    let finite = |v: &[f64]| v.iter().all(|a| a.is_finite());
    if !(finite(&ev.energy) && finite(&v1) && finite(&v2) && finite(&v3) && finite(&v4)) {
        return Err(refuse(TwoLoopRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("surface_derivatives"),
        }));
    }
    Ok(Derivs {
        v0: ev.energy,
        v1,
        v2,
        v3,
        v4,
    })
}

fn cos_matrix(k_count: usize, theta: &[f64]) -> Array2<f64> {
    Array2::from_shape_fn((theta.len(), k_count), |(j, k)| {
        rgsafemath_core::cos_certified(theta[j] * k as f64)
    })
}

fn full_circle(n: usize) -> Vec<f64> {
    (0..n).map(|j| 2.0 * PI * j as f64 / n as f64).collect()
}

/// `8 K` uniform nodes integrate `cos(nθ)` exactly for `n < 8 K`, so the
/// projection of a force that is a polynomial of degree at most seven in
/// `x(θ)` onto the `K` cosines is alias-free.
fn galerkin_nodes(k_count: usize) -> usize {
    8 * k_count
}

/// Cosine-Galerkin residual and Jacobian of `m ν² x'' = V'(x)` on a uniform
/// circle grid; `coefficient k` of the residual is `m ν² k² c_k + P_k[V'(x)]`.
fn galerkin_system<P: Pes>(
    pes: &mut P,
    mass: f64,
    beta: f64,
    coeff: &[f64],
    c: &Array2<f64>,
) -> Result<(Vec<f64>, Array2<f64>, Derivs), SiError> {
    let kc = coeff.len();
    let ng = c.nrows();
    let s0 = (2.0 * PI / beta).powi(2);
    let cv = ndarray::Array1::from(coeff.to_vec());
    let x: Vec<f64> = c.dot(&cv).to_vec();
    let d = derivatives(pes, &x)?;
    let weight = |k: usize| {
        if k == 0 {
            1.0 / ng as f64
        } else {
            2.0 / ng as f64
        }
    };
    let f1 = ndarray::Array1::from(d.v1.clone());
    let proj = c.t().dot(&f1);
    let mut r = vec![0.0; kc];
    for k in 0..kc {
        r[k] = mass * s0 * (k * k) as f64 * coeff[k] + weight(k) * proj[k];
    }
    let mut weighted = c.clone();
    for j in 0..ng {
        for k in 0..kc {
            weighted[[j, k]] *= d.v2[j];
        }
    }
    let mut jac = c.t().dot(&weighted);
    for k in 0..kc {
        for l in 0..kc {
            jac[[k, l]] *= weight(k);
        }
        jac[[k, k]] += mass * s0 * (k * k) as f64;
    }
    Ok((r, jac, d))
}

fn polish<P: Pes>(pes: &mut P, mass: f64, beta: f64, coeff: &[f64]) -> Result<Vec<f64>, SiError> {
    let kc = coeff.len();
    let theta = full_circle(galerkin_nodes(kc));
    let c = cos_matrix(kc, &theta);
    let mut cur = coeff.to_vec();
    let tol = action_tolerance();
    let mut last = f64::INFINITY;
    for _ in 0..40 {
        let (r, jac, _) = galerkin_system(pes, mass, beta, &cur, &c)?;
        let rhs: Vec<f64> = r.iter().map(|v| -v).collect();
        let jv: Vec<f64> = jac.iter().copied().collect();
        let step = linalg::solve(&jv, kc, &rhs)?;
        let size = checked_sup(&step, "orbit_polish")?;
        let scale = checked_sup(&cur, "orbit_polish")?;
        for k in 0..kc {
            cur[k] += step[k];
        }
        last = size;
        if size <= tol * scale {
            return Ok(cur);
        }
    }
    Err(refuse(TwoLoopRefusal::NotConverged {
        stage: std::borrow::Cow::Borrowed("orbit_polish"),
        bar: last,
        tolerance: tol,
    }))
}

/// Energy `E(β')`, action integral `W(β') = ∮ m ẋ²` and their Taylor
/// derivatives with respect to the period at the polished orbit. Index `j`
/// holds the `j`-th derivative, `0..=3`.
#[derive(Debug, Clone)]
pub struct Jets {
    pub beta: f64,
    pub e: [f64; 4],
    pub w: [f64; 4],
}

fn series_mul(a: &[f64; 4], b: &[f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    for i in 0..4 {
        for j in 0..4 - i {
            out[i + j] += a[i] * b[j];
        }
    }
    out
}

fn period_composition(f: &[f64; 4], s0: f64, beta: f64) -> [f64; 4] {
    let t1 = -2.0 * s0 / beta;
    let t2 = 3.0 * s0 / (beta * beta);
    let t3 = -4.0 * s0 / (beta * beta * beta);
    let g0 = f[0];
    let g1 = f[1] * t1;
    let g2 = f[1] * t2 + f[2] * t1 * t1;
    let g3 = f[1] * t3 + 2.0 * f[2] * t1 * t2 + f[3] * t1 * t1 * t1;
    [g0, g1, 2.0 * g2, 6.0 * g3]
}

fn jets<P: Pes>(pes: &mut P, mass: f64, beta: f64, coeff: &[f64]) -> Result<Jets, SiError> {
    let kc = coeff.len();
    let theta = full_circle(galerkin_nodes(kc));
    let ng = theta.len();
    let c = cos_matrix(kc, &theta);
    let (_, jac, d) = galerkin_system(pes, mass, beta, coeff, &c)?;
    let jv: Vec<f64> = jac.iter().copied().collect();
    let s0 = (2.0 * PI / beta).powi(2);
    let weight = |k: usize| {
        if k == 0 {
            1.0 / ng as f64
        } else {
            2.0 / ng as f64
        }
    };
    let project = |f: &[f64]| -> Vec<f64> {
        let p = c.t().dot(&ndarray::Array1::from(f.to_vec()));
        (0..kc).map(|k| weight(k) * p[k]).collect()
    };
    let on_grid = |cj: &[f64]| -> Vec<f64> { c.dot(&ndarray::Array1::from(cj.to_vec())).to_vec() };

    let mut cs: Vec<Vec<f64>> = vec![coeff.to_vec()];
    let mut a: Vec<Vec<f64>> = vec![vec![0.0; ng]];
    for order in 1..=3usize {
        let rest: Vec<f64> = (0..ng)
            .map(|j| match order {
                1 => 0.0,
                2 => 0.5 * d.v3[j] * a[1][j] * a[1][j],
                _ => d.v3[j] * a[1][j] * a[2][j] + d.v4[j] * a[1][j] * a[1][j] * a[1][j] / 6.0,
            })
            .collect();
        let pr = project(&rest);
        let rhs: Vec<f64> = (0..kc)
            .map(|k| -mass * (k * k) as f64 * cs[order - 1][k] - pr[k])
            .collect();
        let cj = linalg::solve(&jv, kc, &rhs)?;
        a.push(on_grid(&cj));
        cs.push(cj);
    }
    let a0 = |j: usize| a[j][0];
    let (v0, v1, v2, v3) = (d.v0[0], d.v1[0], d.v2[0], d.v3[0]);
    let e_t = [
        v0,
        v1 * a0(1),
        v1 * a0(2) + 0.5 * v2 * a0(1) * a0(1),
        v1 * a0(3) + v2 * a0(1) * a0(2) + v3 * a0(1).powi(3) / 6.0,
    ];
    let mut q = [0.0; 4];
    for k in 1..kc {
        let kk = (k * k) as f64;
        let (c0, c1, c2, c3) = (cs[0][k], cs[1][k], cs[2][k], cs[3][k]);
        q[0] += kk * c0 * c0;
        q[1] += kk * 2.0 * c0 * c1;
        q[2] += kk * (2.0 * c0 * c2 + c1 * c1);
        q[3] += kk * (2.0 * c0 * c3 + 2.0 * c1 * c2);
    }
    let rs = s0.sqrt();
    let root = [
        rs,
        rs / (2.0 * s0),
        -rs / (8.0 * s0 * s0),
        rs / (16.0 * s0 * s0 * s0),
    ];
    let mut w_t = series_mul(&root, &q);
    for v in w_t.iter_mut() {
        *v *= mass * PI;
    }
    Ok(Jets {
        beta,
        e: period_composition(&e_t, s0, beta),
        w: period_composition(&w_t, s0, beta),
    })
}

/// Temporal (Laplace) data of the energy integral in the Legendre variable
/// `E`: `W''`, `W'''`, `W⁗` and the two Laplace terms they give.
#[derive(Debug, Clone)]
pub struct Laplace {
    pub w2: f64,
    pub w3: f64,
    pub w4: f64,
    pub quartic: f64,
    pub cubic: f64,
}

fn legendre(j: &Jets) -> Result<Laplace, SiError> {
    let (e1, e2, e3) = (j.e[1], j.e[2], j.e[3]);
    if !lt(e1, 0.0) {
        return Err(refuse(TwoLoopRefusal::FamilyNotMonotone {
            energy_slope: e1,
        }));
    }
    let w2 = -1.0 / e1;
    let w3 = e2 / (e1 * e1 * e1);
    let w4 = e3 / e1.powi(4) - 3.0 * e2 * e2 / e1.powi(5);
    let quartic = -w4 / (8.0 * w2 * w2);
    let cubic = 5.0 * w3 * w3 / (24.0 * w2 * w2 * w2);
    if ![w2, w3, w4, quartic, cubic].iter().all(|v| v.is_finite()) {
        return Err(refuse(TwoLoopRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("legendre"),
        }));
    }
    Ok(Laplace {
        w2,
        w3,
        w4,
        quartic,
        cubic,
    })
}

struct Setup<'a> {
    mass: f64,
    beta: f64,
    nu: f64,
    coeff: &'a [f64],
    nf: usize,
    v3: Vec<f64>,
    v4: Vec<f64>,
    force: Vec<f64>,
    what: Vec<f64>,
    b_kin: f64,
}

impl<'a> Setup<'a> {
    fn new<P: Pes>(
        pes: &mut P,
        mass: f64,
        beta: f64,
        coeff: &'a [f64],
        nf: usize,
        n_modes: usize,
    ) -> Result<Self, SiError> {
        let nu = 2.0 * PI / beta;
        let kc = coeff.len();
        let theta = full_circle(nf);
        let c = cos_matrix(kc, &theta);
        let x: Vec<f64> = c.dot(&ndarray::Array1::from(coeff.to_vec())).to_vec();
        let d = derivatives(pes, &x)?;
        let mut force = vec![0.0; nf];
        for j in 0..nf {
            let mut s = 0.0;
            for k in 1..kc {
                s += (k * k) as f64 * coeff[k] * c[[j, k]];
            }
            force[j] = -mass * nu * nu * s;
        }
        let mut what = vec![0.0; n_modes + 1];
        for (n, w) in what.iter_mut().enumerate() {
            let mut s = 0.0;
            for (v, th) in d.v2.iter().zip(theta.iter()) {
                s += v * rgsafemath_core::cos_certified(n as f64 * th);
            }
            *w = s / nf as f64;
        }
        let mut b_kin = 0.0;
        for (k, ck) in coeff.iter().enumerate().skip(1) {
            b_kin += (k * k) as f64 * ck * ck;
        }
        b_kin *= mass * PI * nu;
        Ok(Self {
            mass,
            beta,
            nu,
            coeff,
            nf,
            v3: d.v3,
            v4: d.v4,
            force,
            what,
            b_kin,
        })
    }
}

/// The four diagram values `[figure-eight, dumbbell, sunset, jacobian]` on one
/// `K` rung and one grid of `n` trapezoid nodes, and a first-order bound on
/// the rounding error of their sum `Γ₁`.
struct Grid {
    value: [f64; 4],
    roundoff: f64,
}

/// One parity sector of the fluctuation operator on a `K` rung: its
/// eigenvectors in the cosine (or sine) basis, the propagator minus its free
/// diagonal, and the weights that turn a change of `Γ₁` with `G` into a
/// first-order bound on the eigensolver's rounding.
///
/// With `R = LṼ − ṼΛ̃` the measured residual, `G̃ = Ṽ Λ̃⁻¹ Ṽᵀ` inverts
/// `L + E`, `E = −RṼᵀ`, when `Ṽ` is orthogonal, and to first order
/// `Ṽᵀ (G̃ − G) Ṽ = Λ̃⁻¹ (ṼᵀR) Λ̃⁻¹` entrywise (for the projected zero mode
/// `z`, which rotates into mode `j`, the factor is `1/λ̃_j²`). So
/// `|δΓ₁| ≤ Σᵢⱼ |(Ṽᵀ P Ṽ)ᵢⱼ| weightᵢⱼ` for `P = ∂Γ₁/∂G`, and the
/// departure from orthogonality adds `‖ṼᵀṼ − I‖_F ‖P‖_F / min|λ̃|`.
struct Sector {
    v: Array2<f64>,
    g: Array2<f64>,
    weight: Array2<f64>,
    orthogonality: f64,
}

impl Sector {
    fn new(
        l: &Array2<f64>,
        v: Array2<f64>,
        w: &[f64],
        zero_mode: Option<usize>,
        free: impl Fn(usize) -> f64,
    ) -> Self {
        let dim = w.len();
        let inv: Vec<f64> = (0..dim)
            .map(|j| {
                if Some(j) == zero_mode {
                    0.0
                } else {
                    1.0 / w[j]
                }
            })
            .collect();
        let mut scaled = v.clone();
        for j in 0..dim {
            for a in 0..dim {
                scaled[[a, j]] *= inv[j];
            }
        }
        let mut g = scaled.dot(&v.t());
        for k in 0..dim {
            g[[k, k]] -= free(k);
        }
        let mut r = l.dot(&v);
        for (j, wj) in w.iter().enumerate() {
            for a in 0..dim {
                r[[a, j]] -= wj * v[[a, j]];
            }
        }
        let c = v.t().dot(&r);
        let size: Vec<f64> = inv.iter().map(|x| x.abs()).collect();
        let weight = Array2::from_shape_fn((dim, dim), |(i, j)| {
            let factor = match (Some(i) == zero_mode, Some(j) == zero_mode) {
                (false, false) => size[i] * size[j],
                (true, false) => size[j] * size[j],
                (false, true) => size[i] * size[i],
                (true, true) => 0.0,
            };
            c[[i, j]].abs() * factor
        });
        let mut o = v.t().dot(&v);
        for j in 0..dim {
            o[[j, j]] -= 1.0;
        }
        let largest = size.iter().fold(0.0_f64, |a, b| a.max(*b));
        Self {
            orthogonality: frobenius(&o) * largest,
            v,
            g,
            weight,
        }
    }

    /// First-order bound on the shift of `Γ₁` from this sector's rounding,
    /// for `p = ∂Γ₁/∂G` in the sector's basis.
    fn shift(&self, p: &Array2<f64>) -> f64 {
        let pt = self.v.t().dot(p).dot(&self.v);
        let entries: f64 = pt
            .iter()
            .zip(self.weight.iter())
            .map(|(a, b)| a.abs() * b)
            .sum();
        entries + frobenius(p) * self.orthogonality
    }
}

fn frobenius(m: &Array2<f64>) -> f64 {
    m.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The two parity sectors of one `K` rung. They do not depend on the grid.
struct Spectrum {
    even: Sector,
    odd: Sector,
}

fn spectrum(s: &Setup, kf: usize) -> Result<Spectrum, SiError> {
    let (m, nu) = (s.mass, s.nu);
    let what = &s.what;
    let mut le = Array2::<f64>::zeros((kf, kf));
    le[[0, 0]] = what[0];
    for l in 1..kf {
        le[[0, l]] = 2.0f64.sqrt() * what[l];
        le[[l, 0]] = le[[0, l]];
    }
    for k in 1..kf {
        for l in 1..kf {
            le[[k, l]] = what[k.abs_diff(l)] + what[k + l];
        }
        le[[k, k]] += m * nu * nu * (k * k) as f64;
    }
    let ko = kf - 1;
    let mut lo = Array2::<f64>::zeros((ko, ko));
    for k in 1..kf {
        for l in 1..kf {
            lo[[k - 1, l - 1]] = what[k.abs_diff(l)] - what[k + l];
        }
        lo[[k - 1, k - 1]] += m * nu * nu * (k * k) as f64;
    }
    let (we, ve) = linalg::eigh(&le.iter().copied().collect::<Vec<_>>(), kf)?;
    let (wo, vo) = linalg::eigh(&lo.iter().copied().collect::<Vec<_>>(), ko)?;
    if we.iter().any(|&v| v == 0.0 || !v.is_finite()) {
        return Err(refuse(TwoLoopRefusal::SingularFluctuation));
    }
    if !wo
        .iter()
        .chain(vo.iter())
        .chain(ve.iter())
        .all(|v| v.is_finite())
    {
        return Err(refuse(TwoLoopRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("fluctuation_eigenpairs"),
        }));
    }
    let ve = Array2::from_shape_vec((kf, kf), ve).map_err(|e| SiError::runtime(e.to_string()))?;
    let vo = Array2::from_shape_vec((ko, ko), vo).map_err(|e| SiError::runtime(e.to_string()))?;

    let mut u = vec![0.0; ko];
    for k in 1..kf.min(s.coeff.len()) {
        u[k - 1] = k as f64 * s.coeff[k];
    }
    let un = u.iter().map(|v| v * v).sum::<f64>().sqrt();
    let overlaps: Vec<f64> = (0..ko)
        .map(|j| (0..ko).map(|k| u[k] / un * vo[[k, j]]).sum::<f64>().abs())
        .collect();
    checked_sup(&overlaps, "odd_sector")?;
    let iz = overlaps
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|p| p.0)
        .ok_or_else(|| SiError::runtime("empty odd sector"))?;
    let smallest = wo
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|p| p.0)
        .ok_or_else(|| SiError::runtime("empty odd sector"))?;
    if iz != smallest {
        return Err(refuse(TwoLoopRefusal::ZeroModeUnresolved {
            overlap_deficit: 1.0 - overlaps[iz] * overlaps[iz],
        }));
    }
    let free = |k: usize| 1.0 / (m * ((k as f64 * nu).powi(2) + nu * nu));
    Ok(Spectrum {
        even: Sector::new(&le, ve, &we, None, free),
        odd: Sector::new(&lo, vo, &wo, Some(iz), |k| free(k + 1)),
    })
}

fn diagrams_on_grid(s: &Setup, sp: &Spectrum, n: usize) -> Result<Grid, SiError> {
    let (m, beta, nu) = (s.mass, s.beta, s.nu);
    let kf = sp.even.g.nrows();
    let ko = kf - 1;
    let omega = nu;
    let (ge, go) = (&sp.even.g, &sp.odd.g);

    let h = beta / n as f64;
    let stride = s.nf / n;
    let mut ec = Array2::<f64>::zeros((n, kf));
    let mut es = Array2::<f64>::zeros((n, ko));
    for j in 0..n {
        let th = 2.0 * PI * j as f64 / n as f64;
        ec[[j, 0]] = 1.0 / beta.sqrt();
        for k in 1..kf {
            let amp = (2.0 / beta).sqrt();
            ec[[j, k]] = amp * rgsafemath_core::cos_certified(k as f64 * th);
            es[[j, k - 1]] = amp * rgsafemath_core::sin_certified(k as f64 * th);
        }
    }
    let mut g = ec.dot(ge).dot(&ec.t());
    g += &es.dot(go).dot(&es.t());
    let sh = rgsafemath_core::sinh_certified(omega * beta / 2.0);
    let table: Vec<f64> = (0..n)
        .map(|d| {
            rgsafemath_core::cosh_certified(omega * (beta / 2.0 - d as f64 * h))
                / (2.0 * m * omega * sh)
        })
        .collect();
    for i in 0..n {
        for j in 0..n {
            g[[i, j]] += table[(i + n - j) % n];
        }
    }
    let v3: Vec<f64> = (0..n).map(|i| s.v3[i * stride]).collect();
    let v4: Vec<f64> = (0..n).map(|i| s.v4[i * stride]).collect();
    let fo: Vec<f64> = (0..n).map(|i| s.force[i * stride]).collect();
    let ([fig8, dumb, sun, jac], abs_sum) = diagrams(h, &g, &v3, &v4, &fo, s.b_kin);
    let grad = diagram_gradient(h, &g, &v3, &v4, &fo, s.b_kin);
    let roundoff = grid_roundoff(sp, &ec, &es, &grad, abs_sum);
    if ![fig8, dumb, sun, jac, roundoff]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(refuse(TwoLoopRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("diagrams"),
        }));
    }
    Ok(Grid {
        value: [fig8, dumb, sun, jac],
        roundoff,
    })
}

/// The figure-eight, dumbbell, sunset and Jacobian diagrams on an `n`-point
/// grid of step `h` with propagator `g`, and the sum of the absolute values
/// of their terms.
fn diagrams(
    h: f64,
    g: &Array2<f64>,
    v3: &[f64],
    v4: &[f64],
    fo: &[f64],
    b_kin: f64,
) -> ([f64; 4], f64) {
    let n = v3.len();
    let gd: Vec<f64> = (0..n).map(|i| g[[i, i]]).collect();
    let fig8 = -0.125 * h * (0..n).map(|i| v4[i] * gd[i] * gd[i]).sum::<f64>();
    let tad = ndarray::Array1::from((0..n).map(|i| v3[i] * gd[i]).collect::<Vec<_>>());
    let dumb = 0.125 * h * h * tad.dot(&g.dot(&tad));
    let v3a = ndarray::Array1::from(v3.to_vec());
    let cube = g.mapv(|v| v * v * v);
    let sun = h * h * v3a.dot(&cube.dot(&v3a)) / 12.0;
    let gf = g.dot(&ndarray::Array1::from(fo.to_vec()));
    let jac = h * h * (0..n).map(|i| v3[i] * gd[i] * gf[i]).sum::<f64>() / (2.0 * b_kin);
    let ga = g.mapv(f64::abs);
    let v3_abs = v3a.mapv(f64::abs);
    let tad_abs = tad.mapv(f64::abs);
    let fo_abs = ndarray::Array1::from(fo.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let abs_sum = 0.125 * h * (0..n).map(|i| (v4[i] * gd[i] * gd[i]).abs()).sum::<f64>()
        + 0.125 * h * h * tad_abs.dot(&ga.dot(&tad_abs))
        + h * h * v3_abs.dot(&cube.mapv(f64::abs).dot(&v3_abs)) / 12.0
        + h * h * tad_abs.dot(&ga.dot(&fo_abs)) / (2.0 * b_kin.abs());
    ([fig8, dumb, sun, jac], abs_sum)
}

/// `∂Γ₁/∂g` of [`diagrams`] with the entries of a symmetric `g` taken
/// independent.
fn diagram_gradient(
    h: f64,
    g: &Array2<f64>,
    v3: &[f64],
    v4: &[f64],
    fo: &[f64],
    b_kin: f64,
) -> Array2<f64> {
    let n = v3.len();
    let gd: Vec<f64> = (0..n).map(|i| g[[i, i]]).collect();
    let tad = ndarray::Array1::from((0..n).map(|i| v3[i] * gd[i]).collect::<Vec<_>>());
    let gf = g.dot(&ndarray::Array1::from(fo.to_vec()));
    let gt = g.dot(&tad);
    let jac_scale = h * h / (2.0 * b_kin);
    let mut grad = Array2::<f64>::zeros((n, n));
    for a in 0..n {
        for b in 0..n {
            grad[[a, b]] = 0.125 * h * h * tad[a] * tad[b]
                + 0.25 * h * h * v3[a] * g[[a, b]] * g[[a, b]] * v3[b]
                + jac_scale * v3[a] * gd[a] * fo[b];
        }
        grad[[a, a]] +=
            -0.25 * h * v4[a] * gd[a] + 0.25 * h * h * v3[a] * gt[a] + jac_scale * v3[a] * gf[a];
    }
    grad
}

/// The rounding bound of one grid: `∂Γ₁/∂g` carried to the two parity
/// sectors through their bases `ec`, `es` (see [`Sector`]), and the
/// rounding of the sums.
fn grid_roundoff(
    sp: &Spectrum,
    ec: &Array2<f64>,
    es: &Array2<f64>,
    grad: &Array2<f64>,
    abs_sum: f64,
) -> f64 {
    sp.even.shift(&ec.t().dot(grad).dot(ec))
        + sp.odd.shift(&es.t().dot(grad).dot(es))
        + sum_rounding(grad.nrows(), abs_sum)
}

/// Rounding of the grid sums and the free-part subtractions: `4 n ε` of the
/// absolute sum of the terms.
fn sum_rounding(n: usize, abs_sum: f64) -> f64 {
    4.0 * f64::EPSILON * n as f64 * abs_sum
}

/// The Romberg value of one `K` rung, the gap to its second column (the
/// step-ladder bar) and the rounding bound it carries: the value is
/// `(64 t₂ − 20 t₁ + t₀)/45`.
struct Rung3 {
    value: [f64; 4],
    step_bar: f64,
    roundoff: f64,
}

fn romberg(t: &[Grid; 3]) -> Rung3 {
    let mut value = [0.0; 4];
    let mut step_bar: f64 = 0.0;
    for (c, v) in value.iter_mut().enumerate() {
        let e1 = (4.0 * t[1].value[c] - t[0].value[c]) / 3.0;
        let e2 = (4.0 * t[2].value[c] - t[1].value[c]) / 3.0;
        let f = (16.0 * e2 - e1) / 15.0;
        *v = f;
        step_bar += (f - e2).abs();
    }
    Rung3 {
        value,
        step_bar,
        roundoff: (64.0 * t[2].roundoff + 20.0 * t[1].roundoff + t[0].roundoff) / 45.0,
    }
}

fn k_rung(s: &Setup, kf: usize) -> Result<Rung3, SiError> {
    let sp = spectrum(s, kf)?;
    let t = [
        diagrams_on_grid(s, &sp, kf << 1)?,
        diagrams_on_grid(s, &sp, kf << 2)?,
        diagrams_on_grid(s, &sp, kf << 3)?,
    ];
    Ok(romberg(&t))
}

/// The order-ħ correction around one orbit and what it feeds.
#[derive(Debug, Clone)]
pub struct TwoLoop {
    pub beta: f64,
    pub mass: f64,
    pub figure_eight: f64,
    pub dumbbell: f64,
    pub sunset: f64,
    pub jacobian: f64,
    pub gamma1: f64,
    /// Laplace terms of the energy integral over the orbit family.
    pub temporal_quartic: f64,
    pub temporal_cubic: f64,
    /// `Γ₁` minus the temporal terms: the shift of the transmission exponent
    /// at fixed energy.
    pub spatial: f64,
    pub jets: Jets,
    pub laplace: Laplace,
    pub ln_kappa_instanton: f64,
    /// Bound on the numerical error of `Γ₁`: the sum of the four terms
    /// below. Each is a bound under the hypothesis its doc names; a
    /// hypothesis that the data contradict is a typed refusal instead.
    pub bar_numeric: f64,
    /// `(4/21) |D₂|`: the K-ladder remainder of the Richardson value when
    /// every later rung difference contracts inside the ratio window
    /// `K_RATIO_WINDOW`, as the measured [`Self::k_ladder_ratio`] does.
    pub bar_k_ladder: f64,
    /// Step-ladder (Romberg) gaps of the two K rungs in the Richardson
    /// value, weighted by their coefficients. The trapezoid residual also
    /// shrinks with the K ladder; this adds it again so that the ratio
    /// hypothesis need cover the K remainder alone.
    pub bar_step_ladder: f64,
    /// First-order rounding bound of the Richardson value.
    pub bar_roundoff: f64,
    /// Orbit-truncation bound on `Γ₁` (`truncation_bound`). Both jumps
    /// above the Richardson rounding bar use the geometric tail at the
    /// measured ratio; jumps inside that bar are summed with it. A measured
    /// ratio that does not contract is a refusal, not a bar.
    pub bar_orbit: f64,
    /// `D₂/D₁` of the certified K ladder.
    pub k_ladder_ratio: f64,
    /// Orbit-truncation bound on the two Laplace terms, summed.
    pub bar_laplace: f64,
    /// Orbit-truncation bound on [`Self::ln_kappa_instanton`].
    pub bar_instanton: f64,
    pub top_modes: usize,
    pub orbit_modes: usize,
    /// Cosine counts of the orbit truncations the orbit-truncation bounds
    /// compare: `orbit_modes`, twice and four times it.
    pub truncation_modes: [usize; 3],
    /// `β (V‡ − E) − W`: how far the orbit's Boltzmann weight sits below the
    /// weight of the barrier top. Near crossover it is small and the Laplace
    /// form of the energy integral, which ignores that the transmission
    /// saturates at one above the top, fails.
    pub action_deficit: f64,
    /// `dc̃/dβ` measured on the orbit family, or why it could not be.
    pub spatial_slope: Result<SpatialSlope, TwoLoopRefusal>,
}

/// The slope of the spatial shift `c̃` along the orbit family, from central
/// differences of `c̃` at `β ± h` and `β ± 2h`, `h = (β − β_c)/8`.
///
/// Every estimator here evaluates `c̃` at the instanton energy only (the
/// uniform completion holds it fixed over the whole family). Over the thermal
/// energy window, of width `W''(E)^{-1/2}`, it moves by
/// `|dc̃/dE| W''^{-1/2} = |dc̃/dβ| W''^{1/2}`. The next order of the series
/// carries that variation; on the Eckart barriers `c̃` is constant and the
/// term vanishes.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialSlope {
    /// `(c̃(β+h) − c̃(β−h)) / 2h`.
    pub slope: f64,
    /// The gap to the `2h` difference plus the numerical bounds of the two
    /// `±h` values ([`TwoLoop::bar_spatial`]) divided by `2h`.
    pub bar: f64,
    pub step: f64,
}

impl TwoLoop {
    pub fn ln_kappa_linear(&self) -> f64 {
        self.ln_kappa_instanton + rgsafemath_core::ln_certified(1.0 + self.gamma1)
    }
    pub fn ln_kappa_cumulant(&self) -> f64 {
        self.ln_kappa_instanton + self.gamma1
    }
    /// Numerical bound on [`Self::spatial`]: the bound on `Γ₁` and the
    /// truncation bound on the two Laplace terms subtracted from it.
    pub fn bar_spatial(&self) -> f64 {
        self.bar_numeric + self.bar_laplace
    }
    /// Scale of the first neglected order: the sum of the squares of `Γ₁` and
    /// of the two Laplace terms that sum into it. The ħ series is asymptotic;
    /// this is a scale for the next coefficient, not a bound on it.
    pub fn bar_series(&self) -> f64 {
        let sq = |v: f64| v * v;
        sq(self.gamma1) + sq(self.temporal_quartic) + sq(self.temporal_cubic)
    }
    /// `exp(-(β(V‡−E) − W))`, the relative weight of the barrier-top region,
    /// where the transmission is one instead of `exp(-W)`. Neither the linear
    /// nor the cumulant form sees it.
    pub fn bar_top(&self) -> f64 {
        rgsafemath_core::exp_certified(-self.action_deficit)
    }
    /// `(|dc̃/dβ| + bar) W''^{1/2}`: the variation of the spatial shift over
    /// the thermal energy window, which the series truncated at order ħ
    /// leaves out. Refuses when the slope was not measured.
    pub fn bar_spatial_variation(&self) -> Result<f64, SiError> {
        let s = self.spatial_slope.as_ref().map_err(|r| refuse(r.clone()))?;
        Ok((s.slope.abs() + s.bar) * self.laplace.w2.sqrt())
    }
    /// Heuristic scale of the physics error of the order-ħ estimates (their
    /// gap to the exact rate): the next-order series scale, the barrier-top
    /// weight and the spatial-shift variation. It is not a bound and no
    /// certification reads it; the referee gaps of the anharmonic table are
    /// compared with it. Refuses when a term is not finite or the slope of
    /// `c̃` was not measured.
    pub fn physics_scale(&self) -> Result<f64, SiError> {
        let scale = self.bar_series() + self.bar_top() + self.bar_spatial_variation()?;
        if !scale.is_finite() {
            return Err(refuse(TwoLoopRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("physics_scale"),
            }));
        }
        Ok(scale)
    }
    /// Bound on the numerical error of [`Self::ln_kappa_cumulant`]: the
    /// orbit-truncation bound of `ln κ_inst` plus the bound on `Γ₁`.
    pub fn numeric_bound_cumulant(&self) -> f64 {
        self.bar_instanton + self.bar_numeric
    }
    /// Bound on the numerical error of [`Self::ln_kappa_linear`]:
    /// `|ln(1+Γ₁±δ) − ln(1+Γ₁)| ≤ −ln(1 − δ/(1+Γ₁))` for `δ < 1+Γ₁`, and
    /// NaN or infinite otherwise. Every step is rounded upward.
    pub fn numeric_bound_linear(&self) -> f64 {
        let factor = sub_down(1.0, -self.gamma1);
        if factor <= 0.0 {
            return f64::NAN;
        }
        let ratio = div_up(self.bar_numeric, factor);
        add_up(self.bar_instanton, neg_ln_one_minus_up(ratio))
    }
    /// Numerical bound of the uniform completion: its quadrature bound, the
    /// bounds of this expansion on `Γ₁`, the Laplace terms and `ln κ_inst`,
    /// and the action tolerance of the orbit family.
    fn uniform_numeric_bound(&self, quadrature: f64) -> f64 {
        quadrature + self.bar_numeric + self.bar_laplace + self.bar_instanton + action_tolerance()
    }
    /// The cumulant estimate when its numerical bound is inside
    /// [`LN_KAPPA_CERTIFICATION_BAR`] and `Γ₁`, the instanton log-rate and
    /// their sum are finite. A non-finite input or sum is
    /// [`TwoLoopRefusal::NonFinite`]. This certifies that the number is the
    /// order-ħ cumulant to that bar; how far the order-ħ cumulant is from
    /// the exact rate is the physics error, which [`Self::physics_scale`]
    /// estimates and nothing certifies.
    pub fn certified_cumulant(&self) -> Result<f64, SiError> {
        let estimate = self.ln_kappa_cumulant();
        if !self.gamma1.is_finite() || !self.ln_kappa_instanton.is_finite() || !estimate.is_finite()
        {
            return Err(refuse(TwoLoopRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("ln_kappa_cumulant"),
            }));
        }
        certify(self.numeric_bound_cumulant(), "ln_kappa_cumulant").map(|_| estimate)
    }
    /// The linear (RPI+PC) estimate when its numerical bound is inside
    /// [`LN_KAPPA_CERTIFICATION_BAR`] and `Γ₁`, the instanton log-rate,
    /// `ln(1+Γ₁)` and their sum are finite. A non-finite input, logarithm
    /// or sum is [`TwoLoopRefusal::NonFinite`].
    pub fn certified_linear(&self) -> Result<f64, SiError> {
        let ln_one_plus = rgsafemath_core::ln_certified(1.0 + self.gamma1);
        let estimate = self.ln_kappa_instanton + ln_one_plus;
        if !self.gamma1.is_finite()
            || !self.ln_kappa_instanton.is_finite()
            || !ln_one_plus.is_finite()
            || !estimate.is_finite()
        {
            return Err(refuse(TwoLoopRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("ln_kappa_linear"),
            }));
        }
        certify(self.numeric_bound_linear(), "ln_kappa_linear").map(|_| estimate)
    }
}

/// `Ok` when the numerical bound `bar` on `ln κ` is inside
/// [`LN_KAPPA_CERTIFICATION_BAR`]; a larger or NaN bar is
/// [`TwoLoopRefusal::NotConverged`] at `stage`.
fn certify(bar: f64, stage: &'static str) -> Result<(), SiError> {
    if le(bar, LN_KAPPA_CERTIFICATION_BAR) {
        Ok(())
    } else {
        Err(refuse(TwoLoopRefusal::NotConverged {
            stage: stage.into(),
            bar,
            tolerance: LN_KAPPA_CERTIFICATION_BAR,
        }))
    }
}

struct Saddle {
    x: f64,
    energy: f64,
    curvature: f64,
}

fn saddle_data<P: Pes>(pes: &mut P, x_ts: f64) -> Result<Saddle, SiError> {
    let ev = pes.evaluate(&[x_ts], 1, 1, 0);
    let d = pes.directional(&[x_ts], &[1.0])?;
    Ok(Saddle {
        x: x_ts,
        energy: ev.energy[0],
        curvature: d.value[0],
    })
}

impl Saddle {
    fn energy_gap(&self, j: &Jets, beta: f64) -> f64 {
        beta * (self.energy - j.e[0]) - j.w[0]
    }
}

fn crossover(mass: f64, s: &Saddle) -> Result<f64, SiError> {
    if !lt(s.curvature, 0.0) {
        return Err(SiError::value("the saddle has no negative curvature"));
    }
    Ok(2.0 * PI * (mass / -s.curvature).sqrt())
}

struct Orbit {
    coeff: Vec<f64>,
    jets: Jets,
}

fn finish_orbit<P: Pes>(
    pes: &mut P,
    mass: f64,
    beta: f64,
    coeff: &[f64],
) -> Result<Orbit, SiError> {
    let coeff = polish(pes, mass, beta, coeff)?;
    let j = jets(pes, mass, beta, &coeff)?;
    Ok(Orbit { coeff, jets: j })
}

fn orbit_at<P: Pes>(
    pes: &mut P,
    mass: f64,
    x_ts: f64,
    saddle: &Saddle,
    beta: f64,
    counter: &mut CallCounter,
) -> Result<Orbit, SiError> {
    let beta_c = crossover(mass, saddle)?;
    if !lt(beta_c, beta) {
        return Err(refuse(TwoLoopRefusal::NoOrbit {
            beta,
            beta_crossover: beta_c,
        }));
    }
    let inst = solve_orbit(
        &OrbitSeed::Saddle {
            x_ts: &[x_ts],
            rayleigh: saddle.curvature,
            mode: &[1.0],
        },
        &crate::orbit::OrbitFrame {
            masses: &[mass],
            motion: crate::spectral::ExternalMotion::None,
        },
        saddle.energy,
        beta,
        pes,
        counter,
        action_tolerance(),
    )
    .map_err(|e| {
        // The orbit seed guard refuses a non-finite saddle quartic before a
        // coefficient exists. That jet is a surface derivative, so it keeps
        // the two-loop name instead of looking like a missing orbit.
        match &e {
            SiError::Value(msg) if msg == "the saddle quartic jet must be finite" => {
                refuse(TwoLoopRefusal::NonFinite {
                    stage: std::borrow::Cow::Borrowed("surface_derivatives"),
                })
            }
            _ => refuse(TwoLoopRefusal::OrbitSolveFailed {
                beta,
                beta_crossover: beta_c,
                detail: e.to_string(),
            }),
        }
    })?;
    finish_orbit(pes, mass, beta, &inst.coeff)
}

fn orbit_continued<P: Pes>(
    pes: &mut P,
    mass: f64,
    saddle: &Saddle,
    from: &Orbit,
    beta_from: f64,
    beta: f64,
    counter: &mut CallCounter,
) -> Result<Orbit, SiError> {
    let inst = solve_orbit(
        &OrbitSeed::OrbitAt {
            coeff: &from.coeff,
            k: from.coeff.len(),
            beta_from,
        },
        &crate::orbit::OrbitFrame {
            masses: &[mass],
            motion: crate::spectral::ExternalMotion::None,
        },
        saddle.energy,
        beta,
        pes,
        counter,
        action_tolerance(),
    )?;
    finish_orbit(pes, mass, beta, &inst.coeff)
}

fn finite_inputs(inputs: &[(&'static str, f64)]) -> Result<(), SiError> {
    match inputs.iter().find(|(_, v)| !v.is_finite()) {
        Some((stage, _)) => Err(refuse(TwoLoopRefusal::NonFinite {
            stage: (*stage).into(),
        })),
        None => Ok(()),
    }
}

fn ln_kappa_instanton(saddle: &Saddle, beta: f64, j: &Jets, l: &Laplace) -> f64 {
    rgsafemath_core::ln_certified(beta) + beta * (saddle.energy - j.e[0]) - j.w[0]
        + 0.5 * rgsafemath_core::ln_certified(2.0 * PI / l.w2)
}

/// The order-ħ correction at period `beta` about the instanton of the
/// one-dimensional surface `pes` with mass `mass` and saddle at `x_ts`.
pub fn two_loop<P: Pes>(
    pes: &mut P,
    n_dof: usize,
    mass: f64,
    x_ts: f64,
    beta: f64,
    counter: &mut CallCounter,
) -> Result<TwoLoop, SiError> {
    if n_dof != 1 {
        return Err(refuse(TwoLoopRefusal::UnsupportedDimension {
            dimensions: n_dof,
        }));
    }
    finite_inputs(&[
        ("input_mass", mass),
        ("input_x_ts", x_ts),
        ("input_beta", beta),
    ])?;
    let saddle = saddle_data(pes, x_ts)?;
    let orbit = orbit_at(pes, mass, x_ts, &saddle, beta, counter)?;
    two_loop_on(pes, mass, &saddle, orbit, beta, None, counter)
}

/// [`two_loop`] with the orbit solved from the saddle at `seed_beta` and
/// continued in the period to `beta`, for surfaces where the solve from the
/// saddle at `beta` itself does not converge (the tilted double well). The
/// continuation costs several times the direct solve where both converge,
/// and gives the same orbit there.
pub fn two_loop_from_seed<P: Pes>(
    pes: &mut P,
    n_dof: usize,
    mass: f64,
    x_ts: f64,
    beta: f64,
    seed_beta: f64,
    counter: &mut CallCounter,
) -> Result<TwoLoop, SiError> {
    if n_dof != 1 {
        return Err(refuse(TwoLoopRefusal::UnsupportedDimension {
            dimensions: n_dof,
        }));
    }
    finite_inputs(&[
        ("input_mass", mass),
        ("input_x_ts", x_ts),
        ("input_beta", beta),
        ("input_seed_beta", seed_beta),
    ])?;
    let saddle = saddle_data(pes, x_ts)?;
    let seed = orbit_at(pes, mass, x_ts, &saddle, seed_beta, counter)?;
    let orbit = orbit_continued(pes, mass, &saddle, &seed, seed_beta, beta, counter)?;
    two_loop_on(
        pes,
        mass,
        &saddle,
        orbit,
        beta,
        Some((&seed, seed_beta)),
        counter,
    )
}

fn two_loop_on<P: Pes>(
    pes: &mut P,
    mass: f64,
    saddle: &Saddle,
    orbit: Orbit,
    beta: f64,
    seed: Option<(&Orbit, f64)>,
    counter: &mut CallCounter,
) -> Result<TwoLoop, SiError> {
    let mut tl = expand(pes, mass, saddle, &orbit, beta)?;
    tl.spatial_slope = spatial_slope(pes, mass, saddle, beta, seed, counter);
    Ok(tl)
}

fn spatial_slope<P: Pes>(
    pes: &mut P,
    mass: f64,
    saddle: &Saddle,
    beta: f64,
    seed: Option<(&Orbit, f64)>,
    counter: &mut CallCounter,
) -> Result<SpatialSlope, TwoLoopRefusal> {
    let unavailable = |e: SiError| TwoLoopRefusal::SpatialSlopeUnavailable {
        beta,
        detail: e.to_string(),
    };
    let beta_c = crossover(mass, saddle).map_err(unavailable)?;
    let h = (beta - beta_c) / 8.0;
    let lowest = beta - 2.0 * h;
    let mut prev = match seed {
        Some((o, b)) if lt(b, lowest) => {
            orbit_continued(pes, mass, saddle, o, b, lowest, counter).map_err(unavailable)?
        }
        _ => orbit_at(pes, mass, saddle.x, saddle, lowest, counter).map_err(unavailable)?,
    };
    let mut prev_beta = lowest;
    let mut at = [(0.0, 0.0); 4];
    for (i, (slot, offset)) in at.iter_mut().zip([-2.0, -1.0, 1.0, 2.0]).enumerate() {
        let b = beta + offset * h;
        if i > 0 {
            prev = orbit_continued(pes, mass, saddle, &prev, prev_beta, b, counter)
                .map_err(unavailable)?;
            prev_beta = b;
        }
        let t = expand(pes, mass, saddle, &prev, b).map_err(unavailable)?;
        *slot = (t.spatial, t.bar_spatial());
    }
    central_slope(&at, h)
}

/// The slope of `c̃` from its values and numerical bounds at `β − 2h, β − h,
/// β + h, β + 2h`.
fn central_slope(at: &[(f64, f64); 4], h: f64) -> Result<SpatialSlope, TwoLoopRefusal> {
    let d1 = (at[2].0 - at[1].0) / (2.0 * h);
    let d2 = (at[3].0 - at[0].0) / (4.0 * h);
    let bar = (d1 - d2).abs() + (at[1].1 + at[2].1) / (2.0 * h);
    if ![d1, bar].iter().all(|v| v.is_finite()) {
        return Err(TwoLoopRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("spatial_slope"),
        });
    }
    Ok(SpatialSlope {
        slope: d1,
        bar,
        step: h,
    })
}

/// Window the K-ladder contraction `ρ = D₂/D₁` must lie in, with
/// `Dᵢ = Γ₁(2ⁱ k0) − Γ₁(2ⁱ⁻¹ k0)` of the Romberg rung values. The
/// propagator tail leaves a `K⁻³` remainder (`ρ = 1/8`); the window allows
/// twice that rate of decay and the `K⁻⁶` decay of the trapezoid residual,
/// whose grid shrinks with `K`.
const K_RATIO_WINDOW: (f64, f64) = (1.0 / 64.0, 1.0 / 4.0);

/// `max over ρ ∈ (lo, hi)` of `|ρ/(1−ρ) − 1/7|`: with every later
/// difference `D_{j+1}/D_j` inside the window, the limit lies in
/// `R₂ + D₂ [ρ_lo/(1−ρ_lo), ρ_hi/(1−ρ_hi)]`, and its distance to the
/// Richardson value `R₂ + D₂/7` is at most this times `|D₂|`.
fn k_tail_factor((lo, hi): (f64, f64)) -> f64 {
    let tail = |r: f64| r / (1.0 - r);
    (tail(hi) - 1.0 / 7.0).max(1.0 / 7.0 - tail(lo))
}

/// The Richardson value of the four diagrams on the rungs `k0, 2k0, 4k0`
/// and its bound.
struct Ladder {
    value: [f64; 4],
    /// Romberg value of the lowest rung, which the orbit-truncation term
    /// compares against.
    lowest: [f64; 4],
    ratio: f64,
    k_bar: f64,
    step_bar: f64,
    roundoff: f64,
    bar: f64,
}

fn k_ladder(setup: &Setup, k0: usize) -> Result<Ladder, SiError> {
    Ok(richardson_ladder(&[
        k_rung(setup, k0)?,
        k_rung(setup, 2 * k0)?,
        k_rung(setup, 4 * k0)?,
    ]))
}

/// The Richardson value and bound of the rungs `k0, 2k0, 4k0`.
fn richardson_ladder(rungs: &[Rung3; 3]) -> Ladder {
    // The value is `(8 r₂ − r₁)/7`; rung 0 enters only the ratio and the
    // bound.
    let step_bar = (8.0 * rungs[2].step_bar + rungs[1].step_bar) / 7.0;
    let roundoff = (8.0 * rungs[2].roundoff + rungs[1].roundoff) / 7.0;
    let mut value = [0.0; 4];
    for (c, v) in value.iter_mut().enumerate() {
        *v = (8.0 * rungs[2].value[c] - rungs[1].value[c]) / 7.0;
    }
    let sum = |r: &Rung3| r.value.iter().sum::<f64>();
    let (d1, d2) = (
        sum(&rungs[1]) - sum(&rungs[0]),
        sum(&rungs[2]) - sum(&rungs[1]),
    );
    let k_bar = k_tail_factor(K_RATIO_WINDOW) * d2.abs();
    Ladder {
        value,
        lowest: rungs[0].value,
        ratio: d2 / d1,
        k_bar,
        step_bar,
        roundoff,
        bar: k_bar + step_bar + roundoff,
    }
}

/// What the K ladder does after the ladder on `k0` measured `bar` with
/// contraction `ratio`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rung {
    Certified,
    /// The bar is NaN, or above the certification bar with the next
    /// ladder's top rung past the kernels.
    Refused,
    /// The contraction is outside [`K_RATIO_WINDOW`] and the next ladder
    /// would not fit the kernels, so the remainder is not bounded.
    Unbounded,
    Doubled,
}

fn next_rung(bar: f64, ratio: f64, k0: usize, target: f64) -> Rung {
    let (lo, hi) = K_RATIO_WINDOW;
    let bounded = le(lo, ratio) && le(ratio, hi);
    let room = 8 * k0 <= K_TOP_LIMIT;
    if bounded && le(bar, target) {
        Rung::Certified
    } else if bar.is_nan() {
        Rung::Refused
    } else if room {
        Rung::Doubled
    } else if bounded {
        Rung::Refused
    } else {
        Rung::Unbounded
    }
}

/// The K ladder from `k0`, doubled until its bound on `Γ₁` is inside
/// `target`, and the `k0` it stopped at.
fn converged_ladder<P: Pes>(
    pes: &mut P,
    mass: f64,
    beta: f64,
    coeff: &[f64],
    mut k0: usize,
    target: f64,
) -> Result<(Ladder, usize), SiError> {
    loop {
        let setup = Setup::new(pes, mass, beta, coeff, 32 * k0, 8 * k0)?;
        let ladder = k_ladder(&setup, k0)?;
        match next_rung(ladder.bar, ladder.ratio, k0, target) {
            Rung::Certified => return Ok((ladder, k0)),
            Rung::Refused => {
                return Err(refuse(TwoLoopRefusal::NotConverged {
                    stage: std::borrow::Cow::Borrowed("gamma1"),
                    bar: ladder.bar,
                    tolerance: target,
                }))
            }
            Rung::Unbounded => {
                return Err(refuse(TwoLoopRefusal::NumericsUnbounded {
                    stage: std::borrow::Cow::Borrowed("gamma1"),
                    ratio: ladder.ratio,
                    window: K_RATIO_WINDOW,
                }))
            }
            Rung::Doubled => k0 *= 2,
        }
    }
}

/// `ρ = |x₄ − x₂| / |x₂ − x₁|` of an orbit truncation. Open at 1: a ratio
/// of 1 does not contract, so the geometric tail is not a bound.
const TRUNCATION_RATIO_WINDOW: (f64, f64) = (0.0, 1.0);

/// Truncation error at `x[0]` from the values at `kc, 2kc, 4kc`.
///
/// `d₁ = |x₂ − x₁|` and `d₂ = |x₄ − x₂|`. A jump above `allowance` (the
/// Richardson rounding bar, on a solved orbit) is a measurement. When both
/// jumps are measurements, `ρ = d₂/d₁` has to lie in
/// [`TRUNCATION_RATIO_WINDOW`] and the bound is the geometric tail
/// `d₁/(1−ρ) = d₁ + d₂/(1−ρ)`. A second jump that leaves the allowance
/// while the first did not, or a measured `ρ` outside the window, is
/// [`TwoLoopRefusal::NumericsUnbounded`]: the tail is then not a bound.
/// Otherwise the ratio is rounding noise, and the bound sums the two jumps
/// with the allowance. A non-finite sample, allowance or tail is
/// [`TwoLoopRefusal::NonFinite`].
fn truncation_bound(x: [f64; 3], allowance: f64) -> Result<f64, SiError> {
    if x.iter().any(|v| !v.is_finite()) || !allowance.is_finite() {
        return Err(refuse(TwoLoopRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("orbit_truncation"),
        }));
    }
    let d1 = (x[1] - x[0]).abs();
    let d2 = (x[2] - x[1]).abs();
    let resolved = |d: f64| lt(allowance, d);
    let ratio = if d1 == 0.0 { f64::INFINITY } else { d2 / d1 };
    let (lo, hi) = TRUNCATION_RATIO_WINDOW;
    let contracts = le(lo, ratio) && lt(ratio, hi);
    let bound = if resolved(d1) && resolved(d2) {
        if !contracts {
            return Err(refuse(TwoLoopRefusal::NumericsUnbounded {
                stage: std::borrow::Cow::Borrowed("orbit_truncation"),
                ratio,
                window: TRUNCATION_RATIO_WINDOW,
            }));
        }
        d1 / (1.0 - ratio)
    } else if resolved(d2) {
        return Err(refuse(TwoLoopRefusal::NumericsUnbounded {
            stage: std::borrow::Cow::Borrowed("orbit_truncation"),
            ratio,
            window: TRUNCATION_RATIO_WINDOW,
        }));
    } else {
        d1 + d2 + allowance
    };
    if !bound.is_finite() {
        return Err(refuse(TwoLoopRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("orbit_truncation"),
        }));
    }
    Ok(bound)
}

/// The orbit-truncation bounds at `kc` cosines on `Γ₁` (from the Romberg
/// value of the lowest rung `k0`), on the two Laplace terms and on
/// `ln κ_inst`, from the orbit padded to `2kc` and `4kc` cosines and
/// polished again.
struct Truncation {
    gamma1: f64,
    laplace: f64,
    instanton: f64,
}

/// The quantities that [`Truncation`] bounds, at orbit truncations `kc`,
/// `2kc` and `4kc` (`modes`).
struct Truncations {
    modes: [usize; 3],
    gamma1: [f64; 3],
    quartic: [f64; 3],
    cubic: [f64; 3],
    instanton: [f64; 3],
}

impl Truncations {
    fn bounds(&self, allowance: f64) -> Result<Truncation, SiError> {
        let quartic = truncation_bound(self.quartic, allowance)?;
        let cubic = truncation_bound(self.cubic, allowance)?;
        Ok(Truncation {
            gamma1: truncation_bound(self.gamma1, allowance)?,
            laplace: quartic + cubic,
            instanton: truncation_bound(self.instanton, allowance)?,
        })
    }
}

fn orbit_truncation<P: Pes>(
    pes: &mut P,
    mass: f64,
    saddle: &Saddle,
    orbit: &Orbit,
    beta: f64,
    k0: usize,
    at_kc: (f64, &Laplace, f64),
) -> Result<Truncations, SiError> {
    let (gamma_kc, laplace_kc, instanton_kc) = at_kc;
    let kc = orbit.coeff.len();
    let mut t = Truncations {
        modes: [kc, 0, 0],
        gamma1: [gamma_kc, 0.0, 0.0],
        quartic: [laplace_kc.quartic, 0.0, 0.0],
        cubic: [laplace_kc.cubic, 0.0, 0.0],
        instanton: [instanton_kc, 0.0, 0.0],
    };
    for (i, factor) in [(1, 2), (2, 4)] {
        let mut padded = orbit.coeff.clone();
        padded.resize(factor * kc, 0.0);
        let refined = finish_orbit(pes, mass, beta, &padded)?;
        let laplace = legendre(&refined.jets)?;
        let setup = Setup::new(pes, mass, beta, &refined.coeff, 32 * k0, 8 * k0)?;
        t.modes[i] = refined.coeff.len();
        t.gamma1[i] = k_rung(&setup, k0)?.value.iter().sum();
        t.quartic[i] = laplace.quartic;
        t.cubic[i] = laplace.cubic;
        t.instanton[i] = ln_kappa_instanton(saddle, beta, &refined.jets, &laplace);
    }
    Ok(t)
}

/// The diagrams, Laplace data and bars at one period. The slope of `c̃` is
/// filled in by [`two_loop_on`].
fn expand<P: Pes>(
    pes: &mut P,
    mass: f64,
    saddle: &Saddle,
    orbit: &Orbit,
    beta: f64,
) -> Result<TwoLoop, SiError> {
    let laplace = legendre(&orbit.jets)?;
    let kc = orbit.coeff.len();
    // The odd sector must hold the orbit velocity, cosines `1..kc`, so the
    // lowest rung starts at `kc` modes; it doubles until the bound on `Γ₁`
    // is inside the certification bar or the kernels are full.
    let k0 = kc.next_power_of_two();
    if 4 * k0 > K_TOP_LIMIT {
        return Err(refuse(TwoLoopRefusal::NotConverged {
            stage: std::borrow::Cow::Borrowed("orbit_modes"),
            bar: kc as f64,
            tolerance: (K_TOP_LIMIT / 4) as f64,
        }));
    }
    let (ladder, k0) = converged_ladder(
        pes,
        mass,
        beta,
        &orbit.coeff,
        k0,
        LN_KAPPA_CERTIFICATION_BAR,
    )?;
    let value = ladder.value;
    let gamma1: f64 = value.iter().sum();
    if !lt(gamma1.abs(), 1.0) {
        return Err(refuse(TwoLoopRefusal::ExpansionNotSmall { gamma1 }));
    }
    let ln_inst = ln_kappa_instanton(saddle, beta, &orbit.jets, &laplace);
    let action_deficit = saddle.energy_gap(&orbit.jets, beta);
    let truncations = orbit_truncation(
        pes,
        mass,
        saddle,
        orbit,
        beta,
        k0,
        (ladder.lowest.iter().sum(), &laplace, ln_inst),
    )?;
    let truncation = truncations.bounds(ladder.roundoff)?;
    let bar_numeric = ladder.bar + truncation.gamma1;
    if ![bar_numeric, truncation.laplace, truncation.instanton]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(refuse(TwoLoopRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("numeric_bound"),
        }));
    }
    Ok(TwoLoop {
        beta,
        mass,
        figure_eight: value[0],
        dumbbell: value[1],
        sunset: value[2],
        jacobian: value[3],
        gamma1,
        temporal_quartic: laplace.quartic,
        temporal_cubic: laplace.cubic,
        spatial: gamma1 - laplace.quartic - laplace.cubic,
        jets: orbit.jets.clone(),
        laplace,
        ln_kappa_instanton: ln_inst,
        bar_numeric,
        bar_k_ladder: ladder.k_bar,
        bar_step_ladder: ladder.step_bar,
        bar_roundoff: ladder.roundoff,
        bar_orbit: truncation.gamma1,
        k_ladder_ratio: ladder.ratio,
        bar_laplace: truncation.laplace,
        bar_instanton: truncation.instanton,
        top_modes: 4 * k0,
        orbit_modes: kc,
        truncation_modes: truncations.modes,
        action_deficit,
        spatial_slope: Err(TwoLoopRefusal::SpatialSlopeUnavailable {
            beta,
            detail: "not measured".to_string(),
        }),
    })
}

fn gl_integrate<F: FnMut(f64) -> Result<f64, SiError>>(
    a: f64,
    b: f64,
    n: usize,
    mut f: F,
) -> Result<f64, SiError> {
    let rule = gauss_legendre_rule(n)?;
    let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
    let mut s = 0.0;
    for (x, w) in rule.nodes.iter().zip(&rule.weights) {
        s += w * f(mid + half * x)?;
    }
    Ok(half * s)
}

/// Kemble factor `1/(1 + e^w)` without overflow.
fn kemble(w: f64) -> f64 {
    if w > 0.0 {
        let e = rgsafemath_core::exp_certified(-w);
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + rgsafemath_core::exp_certified(w))
    }
}

/// Heuristic uniform completion of the standard instanton at and near
/// crossover. It is a Kemble integral over the orbit family, not the uniform
/// asymptotic series of Lawrence, J. Chem. Phys. 161, 184115 (2024).
///
/// The thermal integral `κ = β ∫ e^{β(V‡−E)} P(E) dE` with the Kemble
/// transmission `P(E) = 1/(1 + e^{W(E) − c̃})`, `W(E)` the exact orbit-family
/// action and `c̃` the spatial one-loop shift of [`TwoLoop`] (held fixed at
/// its value on the instanton orbit). Near crossover the integral is not
/// Gaussian in `E`, which is why the Laplace estimates fail there.
#[derive(Debug, Clone)]
pub struct Uniform {
    pub ln_kappa: f64,
    pub ln_kappa_instanton: f64,
    pub integral: f64,
    /// Gauss–Legendre gaps between the two node counts of every panel, over
    /// the integral: the error of the finer count when the error at least
    /// halves when the count doubles.
    pub bar_quadrature: f64,
    /// Bound on the numerical error of `ln κ`, which certification reads:
    /// [`Self::bar_quadrature`]; the numerical bounds of `c̃`
    /// ([`TwoLoop::bar_numeric`] and [`TwoLoop::bar_laplace`]), which pass
    /// through `∂ ln κ/∂c̃ ∈ (0, 1)`; [`TwoLoop::bar_instanton`] for the
    /// orbit truncation of the family exponents, taken at the instanton;
    /// and the orbit solver's action tolerance, through `∂ ln κ/∂W ∈ (−1, 0)`.
    pub bar_numeric: f64,
    /// Model scales, not bounds: half the analytic tail model below the
    /// longest period, the gap between the two anchorings of the integral,
    /// and `bar_model`.
    pub bar_tail: f64,
    pub bar_continuation: f64,
    /// Response of `ln κ` to a shift of `c̃` by the series scale
    /// [`TwoLoop::bar_series`] plus the spatial-shift variation
    /// [`TwoLoop::bar_spatial_variation`], which the fixed `c̃` leaves out.
    pub bar_model: f64,
    /// `bar_tail + bar_continuation + bar_model`: heuristic scale of the
    /// physics error of the completion, which no certification reads.
    pub physics_scale: f64,
    pub period_ratio: f64,
    pub nodes: usize,
}

struct Node {
    beta: f64,
    energy: f64,
    slope: f64,
    action: f64,
}

/// Family orbits at the ascending periods `betas`: the first from the saddle,
/// each next one continued in `beta` from the one before it.
fn family_chain<P: Pes>(
    pes: &mut P,
    mass: f64,
    saddle: &Saddle,
    threshold: f64,
    betas: &[f64],
    seed_beta: Option<f64>,
    counter: &mut CallCounter,
) -> Result<Vec<Node>, SiError> {
    let mut out: Vec<Node> = Vec::with_capacity(betas.len());
    let mut prev: Option<(Orbit, f64)> = match seed_beta {
        None => None,
        Some(b) => Some((orbit_at(pes, mass, saddle.x, saddle, b, counter)?, b)),
    };
    for &b in betas {
        let orbit = match &prev {
            None => orbit_at(pes, mass, saddle.x, saddle, b, counter)?,
            Some((o, bf)) => orbit_continued(pes, mass, saddle, o, *bf, b, counter)?,
        };
        let energy = orbit.jets.e[0];
        if !(energy > threshold && energy < saddle.energy) {
            return Err(refuse(TwoLoopRefusal::WrongBranch { energy }));
        }
        if !lt(orbit.jets.e[1], 0.0) {
            return Err(refuse(TwoLoopRefusal::FamilyNotMonotone {
                energy_slope: orbit.jets.e[1],
            }));
        }
        out.push(Node {
            beta: b,
            energy,
            slope: orbit.jets.e[1],
            action: orbit.jets.w[0],
        });
        prev = Some((orbit, b));
    }
    Ok(out)
}

fn lookup(nodes: &[Node], beta: f64) -> Result<&Node, SiError> {
    nodes
        .binary_search_by(|n| n.beta.total_cmp(&beta))
        .map(|i| &nodes[i])
        .map_err(|_| SiError::runtime("family node missing from the chain"))
}

/// The points of [`gl_integrate`], bit for bit: [`lookup`] compares for equality.
fn gl_points(a: f64, b: f64, n: usize) -> Result<Vec<f64>, SiError> {
    let rule = gauss_legendre_rule(n)?;
    let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
    Ok(rule.nodes.iter().map(|x| mid + half * x).collect())
}

/// The uniform estimate. `threshold` is the energy below which the
/// transmission vanishes (the reactant asymptote).
pub fn uniform_rate<P: Pes>(
    pes: &mut P,
    mass: f64,
    x_ts: f64,
    threshold: f64,
    tl: &TwoLoop,
    counter: &mut CallCounter,
) -> Result<Uniform, SiError> {
    uniform_chain(pes, mass, x_ts, threshold, tl, None, counter)
}

/// [`uniform_rate`] with the first family orbit continued from the orbit
/// solved from the saddle at `seed_beta`, which must lie below the first node.
pub fn uniform_rate_from_seed<P: Pes>(
    pes: &mut P,
    mass: f64,
    x_ts: f64,
    threshold: f64,
    tl: &TwoLoop,
    seed_beta: f64,
    counter: &mut CallCounter,
) -> Result<Uniform, SiError> {
    uniform_chain(pes, mass, x_ts, threshold, tl, Some(seed_beta), counter)
}

fn uniform_chain<P: Pes>(
    pes: &mut P,
    mass: f64,
    x_ts: f64,
    threshold: f64,
    tl: &TwoLoop,
    seed_beta: Option<f64>,
    counter: &mut CallCounter,
) -> Result<Uniform, SiError> {
    finite_inputs(&[
        ("input_mass", mass),
        ("input_x_ts", x_ts),
        ("input_threshold", threshold),
    ])?;
    if let Some(b) = seed_beta {
        finite_inputs(&[("input_seed_beta", b)])?;
    }
    let variation = tl.bar_spatial_variation()?;
    let saddle = saddle_data(pes, x_ts)?;
    let beta = tl.beta;
    let beta_c = crossover(mass, &saddle)?;
    let ctil = tl.spatial;
    let weight = |e: f64| rgsafemath_core::exp_certified(beta * (saddle.energy - e));
    let anchors = [
        beta_c + 0.25 * (beta - beta_c),
        beta_c + 0.5 * (beta - beta_c),
    ];
    let ratio = 4.0;
    let beta_hi = ratio * beta;
    let n_inner = [8usize, 16];
    let n_outer = [12usize, 24];

    let mut betas: Vec<f64> = vec![anchors[0], anchors[1], beta_hi];
    for &n in &n_inner {
        betas.extend(gl_points(anchors[0], anchors[1], n)?);
    }
    for &n in &n_outer {
        betas.extend(gl_points(anchors[1], beta, n)?);
        betas.extend(gl_points(beta, beta_hi, n)?);
    }
    betas.sort_by(f64::total_cmp);
    betas.dedup_by(|a, b| a.to_bits() == b.to_bits());
    if let Some(b) = seed_beta {
        if !lt(b, betas[0]) {
            return Err(SiError::value(
                "the seed period is not below the first family node",
            ));
        }
    }
    let nodes = family_chain(pes, mass, &saddle, threshold, &betas, seed_beta, counter)?;

    let integral = |ctil: f64| -> Result<([f64; 3], [f64; 3]), SiError> {
        let family = |b: f64| -> Result<f64, SiError> {
            let nd = lookup(&nodes, b)?;
            Ok(weight(nd.energy) * kemble(nd.action - ctil) * (-nd.slope))
        };
        let mut a_vals = [0.0; 2];
        for (i, &n) in n_inner.iter().enumerate() {
            a_vals[i] = gl_integrate(anchors[0], anchors[1], n, &family)?;
        }
        let mut b_vals = [0.0; 2];
        for (i, &n) in n_outer.iter().enumerate() {
            b_vals[i] = gl_integrate(anchors[1], beta, n, &family)?
                + gl_integrate(beta, beta_hi, n, &family)?;
        }
        let mut bar_quad = (a_vals[1] - a_vals[0]).abs() + (b_vals[1] - b_vals[0]).abs();
        let far = lookup(&nodes, beta_hi)?;
        let t_model = gl_integrate(threshold, far.energy, 32, |e| {
            let w = far.action - beta_hi * (e - far.energy);
            Ok(weight(e) * kemble(w - ctil))
        })?;
        let tail = 0.5 * t_model;
        let bar_tail = 0.5 * t_model.abs();
        let above = |anchor: f64| -> Result<[f64; 2], SiError> {
            let nd = lookup(&nodes, anchor)?;
            let w2 = -1.0 / nd.slope;
            let reach = -rgsafemath_core::ln_certified(f64::EPSILON) / beta;
            let mut out = [0.0; 2];
            for (i, &panels) in [8usize, 16].iter().enumerate() {
                let mut sum = 0.0;
                for p in 0..panels {
                    let lo = reach * p as f64 / panels as f64;
                    let hi = reach * (p + 1) as f64 / panels as f64;
                    sum += gl_integrate(lo, hi, 16, |x| {
                        let w = nd.action - anchor * x + 0.5 * w2 * x * x;
                        Ok(weight(nd.energy + x) * kemble(w - ctil))
                    })?;
                }
                out[i] = sum;
            }
            Ok(out)
        };
        let up1 = above(anchors[0])?;
        let up2 = above(anchors[1])?;
        bar_quad += (up1[1] - up1[0]).abs() + (up2[1] - up2[0]).abs();
        let total1 = a_vals[1] + b_vals[1] + up1[1] + tail;
        let total2 = b_vals[1] + up2[1] + tail;
        Ok(([total1, total2, 0.0], [bar_quad, bar_tail, 0.0]))
    };
    let (tot, bars) = integral(ctil)?;
    let (total1, total2) = (tot[0], tot[1]);
    let bar_quad = bars[0];
    let bar_tail = bars[1];
    let bar_cont = (total1 - total2).abs();
    let model = tl.bar_series() + variation;
    let (up, _) = integral(ctil + model)?;
    let (dn, _) = integral(ctil - model)?;
    let bar_model =
        0.5 * (rgsafemath_core::ln_certified(up[0]) - rgsafemath_core::ln_certified(dn[0])).abs();

    let n_k = total1;
    if !lt(0.0, n_k) {
        return Err(refuse(TwoLoopRefusal::NonPositiveIntegral {
            integral: n_k,
        }));
    }
    let ln_kappa = rgsafemath_core::ln_certified(beta) + rgsafemath_core::ln_certified(n_k);
    let physics_scale = (bar_tail + bar_cont) / n_k + bar_model;
    if !physics_scale.is_finite() {
        return Err(refuse(TwoLoopRefusal::NonFinite {
            stage: std::borrow::Cow::Borrowed("uniform_physics_scale"),
        }));
    }
    let bar_numeric = tl.uniform_numeric_bound(bar_quad / n_k);
    certify(bar_numeric, "uniform")?;
    Ok(Uniform {
        ln_kappa,
        ln_kappa_instanton: tl.ln_kappa_instanton,
        integral: n_k,
        bar_quadrature: bar_quad / n_k,
        bar_numeric,
        bar_tail: bar_tail / n_k,
        bar_continuation: bar_cont / n_k,
        bar_model,
        physics_scale,
        period_ratio: ratio,
        nodes: betas.len(),
    })
}

/// The asymmetric Eckart barrier `V = A s + B s (1 − s)`, `s = 1/(1 + e^{-x/ℓ})`,
/// with `V(−∞) = 0` and `V(+∞) = A`. Its transmission is known in closed form
/// (Eckart, Phys. Rev. 35, 1303 (1930)), which makes it a referee surface for
/// the asymmetric case. `|A| < B`.
#[derive(Debug, Clone)]
pub struct AsymmetricEckart {
    pub a: f64,
    pub b: f64,
    pub ell: f64,
    pub mass: f64,
}

impl AsymmetricEckart {
    pub fn saddle(&self) -> f64 {
        let s = (self.a + self.b) / (2.0 * self.b);
        self.ell * rgsafemath_core::ln_certified(s / (1.0 - s))
    }
    pub fn barrier(&self) -> f64 {
        (self.a + self.b) * (self.a + self.b) / (4.0 * self.b)
    }
    fn derivs(&self, x: f64) -> [f64; 5] {
        let s = 1.0 / (1.0 + rgsafemath_core::exp_certified(-x / self.ell));
        let mut poly = vec![0.0, self.a + self.b, -self.b];
        let mut out = [0.0; 5];
        let eval = |p: &[f64]| p.iter().rev().fold(0.0, |acc, c| acc * s + c);
        out[0] = eval(&poly);
        for slot in out.iter_mut().skip(1) {
            let dp: Vec<f64> = (1..poly.len()).map(|k| k as f64 * poly[k]).collect();
            let mut next = vec![0.0; dp.len() + 2];
            for (k, c) in dp.iter().enumerate() {
                next[k + 1] += c / self.ell;
                next[k + 2] -= c / self.ell;
            }
            poly = next;
            *slot = eval(&poly);
        }
        out
    }
}

impl Pes for AsymmetricEckart {
    fn evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> crate::pes::PesDeriv {
        if n_dof != 1 || xs.len() != n_geom {
            return crate::pes::PesDeriv {
                energy: vec![f64::NAN; n_geom],
                gradient: (deriv >= 1).then(|| vec![f64::NAN; n_geom * n_dof]),
                hessian: None,
            };
        }
        let energy: Vec<f64> = xs.iter().map(|&x| self.derivs(x)[0]).collect();
        let gradient = if deriv >= 1 {
            Some(xs.iter().map(|&x| self.derivs(x)[1]).collect())
        } else {
            None
        };
        crate::pes::PesDeriv {
            energy,
            gradient,
            hessian: None,
        }
    }

    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<crate::pes::DirectionalProduct, SiError> {
        if x.len() != 1 || v.len() != 1 {
            return Err(SiError::value(
                "asymmetric Eckart directional-product length",
            ));
        }
        let d = self.derivs(x[0]);
        Ok(crate::pes::DirectionalProduct {
            value: vec![d[2] * v[0]],
            cubic: vec![d[3] * v[0] * v[0]],
            quartic: vec![d[4] * v[0] * v[0] * v[0]],
            ops: 64,
            scale: d[2].abs() + d[3].abs() + d[4].abs(),
        })
    }
}

/// `V(x) + f x₀` for a surface `V`, with `x₀` the first coordinate of each
/// geometry. Tilting the symmetric [`crate::DoubleWell`] gives an asymmetric
/// double well. The tilt is linear, so the second and higher derivatives are
/// those of `V`.
#[derive(Debug, Clone)]
pub struct Tilted<P> {
    pub inner: P,
    pub force: f64,
}

impl<P: Pes> Pes for Tilted<P> {
    fn evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> crate::pes::PesDeriv {
        let mut ev = self.inner.evaluate(xs, n_geom, n_dof, deriv);
        for (g, e) in ev.energy.iter_mut().enumerate() {
            *e += self.force * xs[g * n_dof];
        }
        if let Some(grad) = ev.gradient.as_mut() {
            for g in 0..n_geom {
                grad[g * n_dof] += self.force;
            }
        }
        ev
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.inner.product(x, v)
    }

    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<crate::pes::DirectionalProduct, SiError> {
        self.inner.directional(x, v)
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.inner.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.inner.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
        self.inner.rigid_symmetry(x, masses)
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, crate::error::SiError> {
        self.inner.certified_bernstein_hessian_bound(orbit)
    }

    fn certified_real_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, crate::error::SiError> {
        self.inner.certified_real_hessian_bound(orbit)
    }

    fn coupled_well_mpfr_v0(&self) -> Result<f64, crate::error::SiError> {
        self.inner.coupled_well_mpfr_v0()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantum_rate::Eckart;

    /// Eckart barrier of opacity `gamma = pi a sqrt(2 m V0)` at width one.
    fn eckart(gamma: f64, mass: f64) -> Eckart {
        Eckart {
            barrier: gamma * gamma / (2.0 * PI * PI * mass),
            width: 1.0,
            mass,
        }
    }

    fn beta_for(gamma: f64, mass: f64, b: f64) -> f64 {
        b * 2.0 * PI * PI * mass / gamma
    }

    /// The ħ-coefficient of the Eckart orbit is `π²/(4γ)` at every period, and
    /// the numerical value lies inside its own measured bar.
    #[test]
    fn eckart_gamma1_is_pi_squared_over_four_gamma() {
        let gamma = 12.0;
        for &b in &[1.2f64, 1.5, 3.0] {
            let mut pes = eckart(gamma, 1.0);
            let mut counter = CallCounter::default();
            let t = two_loop(&mut pes, 1, 1.0, 0.0, beta_for(gamma, 1.0, b), &mut counter).unwrap();
            let exact = PI * PI / (4.0 * gamma);
            assert!(
                (t.gamma1 - exact).abs() <= t.bar_numeric,
                "b={b}: {} vs {exact}, bar {}",
                t.gamma1,
                t.bar_numeric
            );
            assert!(t.numeric_bound_cumulant() <= LN_KAPPA_CERTIFICATION_BAR);
            assert_eq!(t.certified_cumulant().unwrap(), t.ln_kappa_cumulant());
        }
    }

    /// The bound on `Γ₁` is the sum of its four terms, the certified ladder
    /// contracts inside the window, and the K term is `(4/21) |D₂|`.
    #[test]
    fn the_numeric_bound_sums_its_terms_and_covers_the_exact_coefficient() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let t = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.02),
            &mut counter,
        )
        .unwrap();
        assert_eq!(
            t.bar_numeric,
            t.bar_k_ladder + t.bar_step_ladder + t.bar_roundoff + t.bar_orbit
        );
        assert!((k_tail_factor(K_RATIO_WINDOW) - 4.0 / 21.0).abs() <= f64::EPSILON);
        let (lo, hi) = K_RATIO_WINDOW;
        assert!(
            lo <= t.k_ladder_ratio && t.k_ladder_ratio <= hi,
            "{}",
            t.k_ladder_ratio
        );
        for term in [
            t.bar_k_ladder,
            t.bar_step_ladder,
            t.bar_roundoff,
            t.bar_orbit,
        ] {
            assert!(term > 0.0 && term.is_finite(), "{t:?}");
        }
        assert_eq!(t.numeric_bound_cumulant(), t.bar_instanton + t.bar_numeric);
        let exact = PI * PI / (4.0 * gamma);
        assert!(
            (t.gamma1 - exact).abs() <= t.bar_numeric,
            "{} vs {exact}, bar {}",
            t.gamma1,
            t.bar_numeric
        );
    }

    /// Under a target below the bound of the first ladder the ladder
    /// doubles, and the doubled ladder's bound covers the exact coefficient.
    #[test]
    fn the_k_ladder_doubles_until_its_bound_meets_the_target() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let beta = beta_for(gamma, 1.0, 1.5);
        let saddle = saddle_data(&mut pes, 0.0).unwrap();
        let orbit = orbit_at(&mut pes, 1.0, 0.0, &saddle, beta, &mut counter).unwrap();
        let k0 = orbit.coeff.len().next_power_of_two();
        let (first, at) = converged_ladder(&mut pes, 1.0, beta, &orbit.coeff, k0, 1.0).unwrap();
        assert_eq!(at, k0);
        let target = 0.25 * first.bar;
        let (doubled, at) =
            converged_ladder(&mut pes, 1.0, beta, &orbit.coeff, k0, target).unwrap();
        assert!(
            at > k0 && at % k0 == 0 && (at / k0).is_power_of_two(),
            "{at} {k0}"
        );
        assert!(doubled.bar <= target, "{} {target}", doubled.bar);
        let exact = PI * PI / (4.0 * gamma);
        let gamma1: f64 = doubled.value.iter().sum();
        assert!(
            (gamma1 - exact).abs() <= doubled.bar,
            "{gamma1} {exact} {}",
            doubled.bar
        );
    }

    /// A bound at the target with the contraction inside the window (edges
    /// included) certifies; a bound above it doubles while the kernels hold
    /// the next ladder and refuses after; a contraction outside the window
    /// doubles and then is unbounded; a NaN bound refuses at once.
    #[test]
    fn the_k_ladder_refuses_a_nan_bar_an_unbounded_tail_and_a_rung_past_the_kernels() {
        let bar = LN_KAPPA_CERTIFICATION_BAR;
        let above = 2.0 * bar;
        let last = K_TOP_LIMIT / 8;
        let (lo, hi) = K_RATIO_WINDOW;
        let rung = |b: f64, r: f64, k0: usize| next_rung(b, r, k0, bar);
        for r in [lo, 0.125, hi] {
            assert_eq!(rung(bar, r, 2 * last), Rung::Certified);
            assert_eq!(rung(above, r, 1), Rung::Doubled);
            assert_eq!(rung(above, r, last), Rung::Doubled);
            assert_eq!(rung(above, r, 2 * last), Rung::Refused);
            assert_eq!(rung(f64::NAN, r, 1), Rung::Refused);
            assert_eq!(rung(f64::INFINITY, r, 2 * last), Rung::Refused);
        }
        let below = f64::from_bits(lo.to_bits() - 1);
        let beyond = f64::from_bits(hi.to_bits() + 1);
        for r in [below, beyond, -0.125, f64::NAN, f64::INFINITY] {
            assert_eq!(rung(0.0, r, last), Rung::Doubled, "{r}");
            assert_eq!(rung(0.0, r, 2 * last), Rung::Unbounded, "{r}");
            assert_eq!(rung(f64::NAN, r, 1), Rung::Refused, "{r}");
        }
    }

    #[test]
    fn an_orbit_with_more_cosines_than_the_kernels_hold_is_refused() {
        let mut pes = eckart(12.0, 1.0);
        let kc = K_TOP_LIMIT / 4 + 1;
        let orbit = Orbit {
            coeff: vec![0.0; kc],
            jets: Jets {
                beta: 1.0,
                e: [0.0, -1.0, 0.0, 0.0],
                w: [0.0; 4],
            },
        };
        let saddle = Saddle {
            x: 0.0,
            energy: 1.0,
            curvature: -1.0,
        };
        match expand(&mut pes, 1.0, &saddle, &orbit, 1.0) {
            Err(SiError::TwoLoop(TwoLoopRefusal::NotConverged {
                stage: std::borrow::Cow::Borrowed("orbit_modes"),
                bar,
                tolerance,
            })) => {
                assert_eq!(bar, kc as f64);
                assert_eq!(tolerance, (K_TOP_LIMIT / 4) as f64);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn eckart_temporal_terms_cancel() {
        let gamma = 12.0;
        let b = 1.5;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let t = two_loop(&mut pes, 1, 1.0, 0.0, beta_for(gamma, 1.0, b), &mut counter).unwrap();
        let a = 15.0 * b / (16.0 * gamma);
        assert!(
            (t.temporal_quartic + a).abs() < 1e-7,
            "{}",
            t.temporal_quartic
        );
        assert!((t.temporal_cubic - a).abs() < 1e-7, "{}", t.temporal_cubic);
        assert!((t.spatial - PI * PI / (4.0 * gamma)).abs() <= t.bar_numeric + 1e-7);
    }

    /// Mass enters the propagator, the zero-mode norm and the period at
    /// crossover; `π²/(4γ)` does not depend on it.
    #[test]
    fn mass_does_not_change_the_eckart_coefficient() {
        let gamma = 9.0;
        let mass = 2.5;
        let mut pes = eckart(gamma, mass);
        let mut counter = CallCounter::default();
        let t = two_loop(
            &mut pes,
            1,
            mass,
            0.0,
            beta_for(gamma, mass, 1.5),
            &mut counter,
        )
        .unwrap();
        let exact = PI * PI / (4.0 * gamma);
        assert!(
            (t.gamma1 - exact).abs() <= t.bar_numeric,
            "{} vs {exact}",
            t.gamma1
        );
    }

    /// The Legendre data from the orbit jets: `dW/dβ' = -β' dE/dβ'`, and the
    /// leading-order rate is the closed form `2 sqrt(π γ/b) exp(γ (b-1)²/b)`.
    #[test]
    fn jets_obey_the_legendre_identity_and_give_the_leading_order_rate() {
        let gamma = 12.0;
        let b = 1.5;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let beta = beta_for(gamma, 1.0, b);
        let t = two_loop(&mut pes, 1, 1.0, 0.0, beta, &mut counter).unwrap();
        let j = &t.jets;
        assert!((j.w[1] + beta * j.e[1]).abs() < 1e-9 * j.w[1].abs());
        let lo = (2.0 * (PI * gamma / b).sqrt()).ln() + gamma * (b - 1.0).powi(2) / b;
        assert!(
            (t.ln_kappa_instanton - lo).abs() < 1e-8,
            "{} vs {lo}",
            t.ln_kappa_instanton
        );
    }

    #[test]
    fn refuses_what_it_cannot_expand() {
        let mut pes = eckart(12.0, 1.0);
        let mut counter = CallCounter::default();
        match two_loop(&mut pes, 2, 1.0, 0.0, 3.0, &mut counter) {
            Err(SiError::TwoLoop(TwoLoopRefusal::UnsupportedDimension { dimensions: 2 })) => {}
            other => panic!("{other:?}"),
        }
        let below = 0.9 * 2.0 * PI * PI / 12.0;
        match two_loop(&mut pes, 1, 1.0, 0.0, below, &mut counter) {
            Err(SiError::TwoLoop(TwoLoopRefusal::NoOrbit { .. })) => {}
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn asymmetric_eckart_derivatives_match_the_gradient() {
        let mut pes = AsymmetricEckart {
            a: -0.4,
            b: 3.2,
            ell: 0.5,
            mass: 1.0,
        };
        let x = 0.37;
        let h = 1e-4;
        let g =
            |pes: &mut AsymmetricEckart, x: f64| pes.evaluate(&[x], 1, 1, 1).gradient.unwrap()[0];
        let d = pes.directional(&[x], &[1.0]).unwrap();
        let num2 = (g(&mut pes, x + h) - g(&mut pes, x - h)) / (2.0 * h);
        assert!((d.value[0] - num2).abs() < 1e-7);
        let hess = |pes: &mut AsymmetricEckart, x: f64| pes.directional(&[x], &[1.0]).unwrap();
        let num3 = (hess(&mut pes, x + h).value[0] - hess(&mut pes, x - h).value[0]) / (2.0 * h);
        assert!((d.cubic[0] - num3).abs() < 1e-6);
        let num4 = (hess(&mut pes, x + h).cubic[0] - hess(&mut pes, x - h).cubic[0]) / (2.0 * h);
        assert!((d.quartic[0] - num4).abs() < 1e-5);
        let top = pes.saddle();
        assert!(g(&mut pes, top).abs() < 1e-12);
    }

    /// Exact value from `certify/certify_anharm.py` (mpmath, 40 digits):
    /// ln κ = 2.700202036766653 at γ = 12, β = 1.2 β_c.
    #[test]
    fn uniform_estimate_is_close_to_the_referee_near_crossover() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let t = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.2),
            &mut counter,
        )
        .unwrap();
        let u = uniform_rate(&mut pes, 1.0, 0.0, 0.0, &t, &mut counter).unwrap();
        let exact = 2.700202036766653;
        let gap = (u.ln_kappa - exact).abs();
        assert!(gap < 2e-3, "{} vs {exact}", u.ln_kappa);
        assert!((t.ln_kappa_cumulant() - exact).abs() > 0.3);
        assert!(u.bar_numeric <= LN_KAPPA_CERTIFICATION_BAR, "{u:?}");
        assert!(gap > u.bar_numeric && gap <= u.physics_scale, "{u:?}");
        assert_eq!(
            u.physics_scale,
            u.bar_tail + u.bar_continuation + u.bar_model
        );
    }

    /// Close to crossover the cumulant is numerically certified while its
    /// physics scale exceeds the correction `Γ₁`: the series is not in its
    /// asymptotic regime there, which the physics scale reports and no
    /// certificate hides. At `b = 3` the weight of the barrier-top region is
    /// `1e-7` and the physics scale is below `Γ₁`.
    #[test]
    fn the_cumulant_certifies_its_numerics_and_reports_its_physics_scale() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let near = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.1),
            &mut counter,
        )
        .unwrap();
        assert_eq!(near.certified_cumulant().unwrap(), near.ln_kappa_cumulant());
        assert_eq!(near.certified_linear().unwrap(), near.ln_kappa_linear());
        assert!(near.physics_scale().unwrap() > near.gamma1);
        let deep = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 3.0),
            &mut counter,
        )
        .unwrap();
        assert!(deep.bar_top() < 1e-6);
        assert_eq!(deep.certified_cumulant().unwrap(), deep.ln_kappa_cumulant());
        assert!(deep.certified_linear().unwrap() < deep.ln_kappa_cumulant());
        assert!(deep.physics_scale().unwrap() < deep.gamma1);
    }

    /// A bound above the certification bar, or NaN, refuses each estimate
    /// with its stage; a bound at the bar certifies. The linear bound is
    /// infinite or NaN once `δ ≥ 1 + Γ₁`.
    #[test]
    fn certification_reads_the_numeric_bound_against_the_bar() {
        let bar = LN_KAPPA_CERTIFICATION_BAR;
        assert!(certify(bar, "ln_kappa_cumulant").is_ok());
        for value in [f64::from_bits(bar.to_bits() + 1), f64::NAN, f64::INFINITY] {
            match certify(value, "ln_kappa_linear") {
                Err(SiError::TwoLoop(TwoLoopRefusal::NotConverged {
                    stage: std::borrow::Cow::Borrowed("ln_kappa_linear"),
                    bar: got,
                    tolerance,
                })) => {
                    assert_eq!(got.to_bits(), value.to_bits());
                    assert_eq!(tolerance, bar);
                }
                other => panic!("{value}: {other:?}"),
            }
        }
    }

    #[test]
    fn numeric_bounds_compose_their_terms() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let mut t = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.5),
            &mut counter,
        )
        .unwrap();
        t.gamma1 = 0.25;
        t.bar_numeric = 0.5;
        t.bar_laplace = 0.0625;
        t.bar_instanton = 0.125;
        assert_eq!(t.numeric_bound_cumulant(), 0.125 + 0.5);
        let linear = 0.125 - 0.6f64.ln();
        assert!(
            (t.numeric_bound_linear() - linear).abs() <= 1e-15,
            "{}",
            t.numeric_bound_linear()
        );
        assert_eq!(
            t.uniform_numeric_bound(1.0),
            1.0 + 0.5 + 0.0625 + 0.125 + action_tolerance()
        );
        // `−ln(1 − x) > x`, also where `1 − x` rounds to one.
        t.gamma1 = 0.0;
        t.bar_numeric = 1e-17;
        t.bar_instanton = 0.0;
        assert!(t.numeric_bound_linear() > 1e-17);
        t.bar_instanton = 0.125;
        assert!(t.numeric_bound_linear() > 0.125);
        // `1 + Γ₁` is negative, so `ln(1 + Γ₁)` has no value to bound.
        t.gamma1 = -2.0;
        for bar in [1e-17, 0.0] {
            t.bar_numeric = bar;
            assert!(t.numeric_bound_linear().is_nan());
        }
    }

    #[test]
    fn series_bar_is_the_sum_of_the_three_squares() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let t = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.5),
            &mut counter,
        )
        .unwrap();
        let sum = t.gamma1 * t.gamma1
            + t.temporal_quartic * t.temporal_quartic
            + t.temporal_cubic * t.temporal_cubic;
        assert_eq!(t.bar_series(), sum);
        assert!(t.bar_series() > t.temporal_quartic * t.temporal_quartic + t.gamma1 * t.gamma1);
    }

    /// NaN in a numerical bound refuses both certified estimates and the
    /// uniform completion; NaN Laplace terms refuse the physics scales (a
    /// `max` of squares would have dropped them).
    #[test]
    fn nan_bounds_and_temporal_terms_refuse_what_reads_them() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let t = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.5),
            &mut counter,
        )
        .unwrap();
        let refused = |r: Result<f64, SiError>, want: &str| match r {
            Err(SiError::TwoLoop(TwoLoopRefusal::NotConverged { stage, bar, .. })) => {
                assert_eq!(stage, want);
                assert!(bar.is_nan());
            }
            other => panic!("{want}: {other:?}"),
        };
        for field in 0..2 {
            let mut bad = t.clone();
            if field == 0 {
                bad.bar_numeric = f64::NAN;
            } else {
                bad.bar_instanton = f64::NAN;
            }
            refused(bad.certified_cumulant(), "ln_kappa_cumulant");
            refused(bad.certified_linear(), "ln_kappa_linear");
            match uniform_rate(&mut pes, 1.0, 0.0, 0.0, &bad, &mut counter) {
                Err(SiError::TwoLoop(TwoLoopRefusal::NotConverged {
                    stage: std::borrow::Cow::Borrowed("uniform"),
                    bar,
                    ..
                })) => assert!(bar.is_nan()),
                other => panic!("{other:?}"),
            }
        }
        for both in [false, true] {
            let mut bad = t.clone();
            bad.temporal_cubic = f64::NAN;
            if both {
                bad.temporal_quartic = f64::NAN;
            }
            assert!(bad.bar_series().is_nan());
            non_finite(bad.physics_scale(), "physics_scale");
            non_finite(
                uniform_rate(&mut pes, 1.0, 0.0, 0.0, &bad, &mut counter),
                "uniform_physics_scale",
            );
            assert!(bad.certified_cumulant().is_ok());
        }
    }

    /// `gamma1` and `ln_kappa_instanton` are public fields, so a caller can
    /// put a non-finite number in either one while the numeric bounds stay
    /// inside the certification bar. The certified cumulant must refuse
    /// instead of returning that non-finite estimate. A finite pair whose
    /// sum overflows is the same refusal.
    #[test]
    fn certified_cumulant_refuses_a_non_finite_gamma1_or_instanton() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let t = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.5),
            &mut counter,
        )
        .unwrap();
        assert!(t.certified_cumulant().is_ok());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut gamma_bad = t.clone();
            gamma_bad.gamma1 = bad;
            non_finite(gamma_bad.certified_cumulant(), "ln_kappa_cumulant");
            let mut instanton_bad = t.clone();
            instanton_bad.ln_kappa_instanton = bad;
            non_finite(instanton_bad.certified_cumulant(), "ln_kappa_cumulant");
        }
        let mut overflow = t.clone();
        overflow.gamma1 = 1e308;
        overflow.ln_kappa_instanton = 1e308;
        assert!(overflow.gamma1.is_finite() && overflow.ln_kappa_instanton.is_finite());
        assert!(overflow.ln_kappa_cumulant().is_infinite());
        non_finite(overflow.certified_cumulant(), "ln_kappa_cumulant");
    }

    /// `gamma1` and `ln_kappa_instanton` are public fields. A non-finite
    /// value in either, or a finite `Γ₁` whose `ln(1+Γ₁)` is not finite,
    /// must refuse the linear estimate instead of returning it.
    #[test]
    fn certified_linear_refuses_a_non_finite_gamma1_or_instanton() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let t = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.5),
            &mut counter,
        )
        .unwrap();
        assert_eq!(t.certified_linear().unwrap(), t.ln_kappa_linear());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut instanton_bad = t.clone();
            instanton_bad.ln_kappa_instanton = bad;
            non_finite(instanton_bad.certified_linear(), "ln_kappa_linear");
            let mut gamma_bad = t.clone();
            gamma_bad.gamma1 = bad;
            non_finite(gamma_bad.certified_linear(), "ln_kappa_linear");
        }
        for gamma1 in [-1.0, -2.0] {
            let mut singular = t.clone();
            singular.gamma1 = gamma1;
            assert!(singular.gamma1.is_finite() && singular.ln_kappa_instanton.is_finite());
            assert!(!singular.ln_kappa_linear().is_finite());
            non_finite(singular.certified_linear(), "ln_kappa_linear");
        }
    }

    /// Eckart with NaN in the fourth derivative at every node.
    struct NanQuartic(Eckart);

    impl Pes for NanQuartic {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            self.0.evaluate(xs, n_geom, n_dof, deriv)
        }
        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let mut d = self.0.directional(x, v)?;
            d.quartic[0] = f64::NAN;
            Ok(d)
        }
    }

    #[test]
    fn checked_sup_refuses_nan_and_infinite_entries() {
        assert_eq!(checked_sup(&[0.5, -2.0, 1.0], "orbit_polish").unwrap(), 2.0);
        assert_eq!(checked_sup(&[], "orbit_polish").unwrap(), 0.0);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for values in [vec![bad, 1.0], vec![1.0, bad], vec![bad]] {
                match checked_sup(&values, "orbit_polish") {
                    Err(SiError::TwoLoop(TwoLoopRefusal::NonFinite {
                        stage: std::borrow::Cow::Borrowed("orbit_polish"),
                    })) => {}
                    other => panic!("{values:?}: {other:?}"),
                }
            }
        }
    }

    /// Two grid points, `h = 1/2`, `g = [[2, 1], [1, 3]]`, `V''' = (1, −2)`,
    /// `V'''' = (3, −1)`, force `(1, 2)`, `B = 4`, summed by hand.
    #[test]
    fn diagrams_and_their_absolute_sum_match_a_hand_sum() {
        let g = ndarray::arr2(&[[2.0, 1.0], [1.0, 3.0]]);
        let (value, abs_sum) = diagrams(0.5, &g, &[1.0, -2.0], &[3.0, -1.0], &[1.0, 2.0], 4.0);
        assert_eq!(value, [-0.1875, 2.875, 28.0 / 12.0, -1.0625]);
        assert_eq!(abs_sum, 1.3125 + 4.375 + 2.5 + 1.5625);
        assert_eq!(sum_rounding(64, 2.0), 512.0 * f64::EPSILON);
    }

    /// The gradient that the rounding bound reads is the derivative of the
    /// diagram sum. The sum is cubic in each entry of `g`, so the central
    /// difference misses it by `δ²/6` of the third derivative.
    #[test]
    fn the_diagram_gradient_is_the_derivative_of_the_diagram_sum() {
        let g = ndarray::arr2(&[[2.0, 1.0, -0.5], [1.0, 3.0, 0.25], [-0.5, 0.25, 1.5]]);
        let (h, v3, v4, fo, b_kin) = (
            0.5,
            [1.0, -2.0, 0.5],
            [3.0, -1.0, 2.0],
            [1.0, 2.0, -1.0],
            4.0,
        );
        let total = |g: &Array2<f64>| diagrams(h, g, &v3, &v4, &fo, b_kin).0.iter().sum::<f64>();
        let grad = diagram_gradient(h, &g, &v3, &v4, &fo, b_kin);
        let delta = 1e-4;
        for a in 0..3 {
            for b in 0..3 {
                let (mut up, mut down) = (g.clone(), g.clone());
                up[[a, b]] += delta;
                down[[a, b]] -= delta;
                let fd = (total(&up) - total(&down)) / (2.0 * delta);
                assert!(
                    (fd - grad[[a, b]]).abs() <= 1e-7,
                    "({a},{b}): {fd} {}",
                    grad[[a, b]]
                );
            }
        }
    }

    /// The grid's rounding bound adds both sector shifts and the rounding of
    /// the sums; here the even basis is skewed, so its residual and its
    /// departure from orthogonality are not zero, and the odd one is scaled.
    #[test]
    fn the_grid_roundoff_adds_both_sectors_and_the_sum_rounding() {
        let sp = Spectrum {
            even: Sector::new(
                &ndarray::arr2(&[[2.0, 0.0], [0.0, 4.0]]),
                ndarray::arr2(&[[1.0, 1e-3], [0.0, 1.0]]),
                &[2.0, 4.0],
                None,
                |_| 0.0,
            ),
            odd: Sector::new(
                &ndarray::arr2(&[[3.0]]),
                ndarray::arr2(&[[1.001]]),
                &[3.0],
                None,
                |_| 0.0,
            ),
        };
        let ec = ndarray::arr2(&[[1.0, 0.5], [1.0, -0.5]]);
        let es = ndarray::arr2(&[[0.25], [-0.75]]);
        let grad = ndarray::arr2(&[[1.0, 2.0], [3.0, 4.0]]);
        let even = sp.even.shift(&ec.t().dot(&grad).dot(&ec));
        let odd = sp.odd.shift(&es.t().dot(&grad).dot(&es));
        let sums = sum_rounding(2, 2.0);
        assert!(even > 0.0 && odd > 0.0 && sums > 0.0, "{even} {odd} {sums}");
        assert_eq!(grid_roundoff(&sp, &ec, &es, &grad, 2.0), even + odd + sums);
    }

    /// A one-mode sector with `L = 5`, `Ṽ = 2`, `λ̃ = 4`: the residual is
    /// `R = 2`, `ṼᵀR = 4`, the weight `4/16`, and `ṼᵀṼ − I = 3`. For
    /// `P = 3` the shift is `12 · 1/4 + 3 · 3/4`.
    #[test]
    fn a_sector_shift_adds_the_residual_and_orthogonality_terms() {
        let sector = Sector::new(
            &ndarray::arr2(&[[5.0]]),
            ndarray::arr2(&[[2.0]]),
            &[4.0],
            None,
            |_| 0.0,
        );
        assert_eq!(sector.shift(&ndarray::arr2(&[[3.0]])), 3.0 + 2.25);
        assert_eq!(frobenius(&ndarray::arr2(&[[3.0, 4.0], [0.0, 0.0]])), 5.0);
    }

    /// Allowance 0 resolves every positive jump. `ρ = 1/2` recovers
    /// `|d₁| + 2|d₂|`; a faster ratio uses its own tail, and a slower ratio
    /// below 1 uses a larger tail than the unchecked halving formula. The
    /// Laplace bar is the sum of the two tails.
    #[test]
    fn truncation_bounds_combine_the_three_truncations() {
        let allowance = 0.0;
        let gamma = truncation_bound([1.0, 0.5, 0.25], allowance).unwrap();
        let faster = truncation_bound([0.0, 1.0, 1.25], allowance).unwrap();
        let slower = truncation_bound([0.0, 1.0, 1.75], allowance).unwrap();
        let flat = truncation_bound([2.0, 2.0, 2.0], allowance).unwrap();
        assert_eq!(gamma, 0.5 + 2.0 * 0.25);
        assert_eq!(faster, 1.0 / 0.75);
        assert!(faster < 1.0 + 2.0 * 0.25);
        assert_eq!(slower, 4.0);
        assert!(slower > 1.0 + 2.0 * 0.75);
        assert_eq!(flat, 0.0);
        let t = Truncations {
            modes: [8, 16, 32],
            gamma1: [1.0, 0.5, 0.25],
            quartic: [0.0, 1.0, 1.25],
            cubic: [0.0, 1.0, 1.75],
            instanton: [2.0, 2.0, 2.0],
        }
        .bounds(allowance)
        .unwrap();
        assert_eq!(t.gamma1, gamma);
        assert_eq!(t.laplace, faster + slower);
        assert!(t.laplace > faster && t.laplace > slower);
        assert_eq!(t.instanton, flat);
    }

    /// Jumps inside the rounding allowance are not a ratio. The bar sums
    /// them with the allowance. The same samples above the allowance refuse.
    #[test]
    fn truncation_jumps_inside_the_rounding_allowance_sum_with_it() {
        let samples = [1.0, 1.125, 1.375];
        let allowance = 0.25;
        assert_eq!(
            truncation_bound(samples, allowance).unwrap(),
            0.125 + 0.25 + allowance
        );
        match truncation_bound(samples, 0.0) {
            Err(SiError::TwoLoop(TwoLoopRefusal::NumericsUnbounded {
                stage: std::borrow::Cow::Borrowed("orbit_truncation"),
                ratio,
                window,
            })) => {
                assert_eq!(ratio, 2.0);
                assert_eq!(window, TRUNCATION_RATIO_WINDOW);
            }
            other => panic!("{other:?}"),
        }
    }

    /// A resolved ratio outside the window, and a jump that grows out of
    /// the allowance, both refuse. Neither returns a finite bar.
    #[test]
    fn a_truncation_that_does_not_contract_refuses() {
        let refused = |samples: [f64; 3], allowance: f64| match truncation_bound(samples, allowance)
        {
            Err(SiError::TwoLoop(TwoLoopRefusal::NumericsUnbounded {
                stage: std::borrow::Cow::Borrowed("orbit_truncation"),
                ratio,
                window,
            })) => {
                assert_eq!(window, TRUNCATION_RATIO_WINDOW);
                assert!(!lt(ratio, 1.0) || ratio.is_infinite(), "{ratio}");
            }
            other => panic!("{samples:?} allowance {allowance}: {other:?}"),
        };
        refused([0.0, 1.0, 2.0], 0.0);
        refused([0.0, 1.0, 3.0], 0.0);
        refused([1.0, 0.5, 0.0], 0.0);
        refused([0.0, 1.0, 2.0], 0.1);
        refused([0.0, 0.0, 1.0], 0.0);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            match truncation_bound([bad, 1.0, 1.0], 0.0) {
                Err(SiError::TwoLoop(TwoLoopRefusal::NonFinite {
                    stage: std::borrow::Cow::Borrowed("orbit_truncation"),
                })) => {}
                other => panic!("{bad}: {other:?}"),
            }
        }
    }

    /// The truncation bounds compare the orbit with itself padded to twice
    /// and four times its cosines.
    #[test]
    fn the_orbit_truncation_pads_to_two_and_four_times_the_cosines() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let beta = beta_for(gamma, 1.0, 1.5);
        let saddle = saddle_data(&mut pes, 0.0).unwrap();
        let orbit = orbit_at(&mut pes, 1.0, 0.0, &saddle, beta, &mut counter).unwrap();
        let kc = orbit.coeff.len();
        let laplace = legendre(&orbit.jets).unwrap();
        let t = orbit_truncation(
            &mut pes,
            1.0,
            &saddle,
            &orbit,
            beta,
            kc.next_power_of_two(),
            (0.0, &laplace, 0.0),
        )
        .unwrap();
        assert_eq!(t.modes, [kc, 2 * kc, 4 * kc]);
    }

    /// On a window whose lower end sets the factor, it is `1/7 − ρ_lo/(1−ρ_lo)`.
    #[test]
    fn the_k_tail_factor_takes_the_farther_end_of_its_window() {
        assert!((k_tail_factor((1.0 / 64.0, 1.0 / 8.0)) - 8.0 / 63.0).abs() <= f64::EPSILON);
        assert!((k_tail_factor((1.0 / 8.0, 1.0 / 4.0)) - 4.0 / 21.0).abs() <= f64::EPSILON);
    }

    fn grid(value: f64, roundoff: f64) -> Grid {
        Grid {
            value: [value, 0.0, -value, 0.5 * value],
            roundoff,
        }
    }

    #[test]
    fn romberg_combines_three_grids() {
        let r = romberg(&[grid(3.0, 1.0), grid(6.0, 2.0), grid(9.0, 4.0)]);
        let (e1, e2) = ((4.0 * 6.0 - 3.0) / 3.0, (4.0 * 9.0 - 6.0) / 3.0);
        let f = (16.0 * e2 - e1) / 15.0;
        assert_eq!(r.value[0], f);
        assert_eq!(r.value[2], -f);
        let half = |x: f64| 0.5 * x;
        let (h1, h2) = (
            (4.0 * half(6.0) - half(3.0)) / 3.0,
            (4.0 * half(9.0) - half(6.0)) / 3.0,
        );
        let fh = (16.0 * h2 - h1) / 15.0;
        assert_eq!(r.value[3], fh);
        assert_eq!(r.step_bar, 2.0 * (f - e2).abs() + (fh - h2).abs());
        assert_eq!(r.roundoff, (64.0 * 4.0 + 20.0 * 2.0 + 1.0) / 45.0);
    }

    #[test]
    fn the_richardson_ladder_combines_three_rungs() {
        let rung = |value: [f64; 4], step_bar: f64, roundoff: f64| Rung3 {
            value,
            step_bar,
            roundoff,
        };
        let l = richardson_ladder(&[
            rung([1.0, 0.0, 0.0, 0.0], 0.5, 0.25),
            rung([0.5, 0.25, 0.0, 0.0], 0.125, 0.0625),
            rung([0.5, 0.25, -0.03125, 0.0], 0.0078125, 0.00390625),
        ]);
        assert_eq!(l.value, [0.5, 0.25, -0.25 / 7.0, 0.0]);
        assert_eq!(l.lowest, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(l.ratio, 0.125);
        assert_eq!(l.k_bar, k_tail_factor(K_RATIO_WINDOW) * 0.03125);
        assert_eq!(l.step_bar, 0.1875 / 7.0);
        assert_eq!(l.roundoff, 0.09375 / 7.0);
        assert_eq!(l.bar, l.k_bar + l.step_bar + l.roundoff);
    }

    /// An orbit resting at the saddle has no velocity to normalise, so its
    /// overlaps with the odd modes are NaN and the odd sector refuses.
    #[test]
    fn a_resting_orbit_refuses_the_odd_sector() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let coeff = vec![0.0; 8];
        let setup = Setup::new(&mut pes, 1.0, beta_for(gamma, 1.0, 1.5), &coeff, 64, 16).unwrap();
        match spectrum(&setup, 8) {
            Err(SiError::TwoLoop(TwoLoopRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("odd_sector"),
            })) => {}
            Err(other) => panic!("{other:?}"),
            Ok(_) => panic!("a resting orbit gave a spectrum"),
        }
    }

    #[test]
    fn non_finite_surface_derivatives_refuse() {
        let gamma = 12.0;
        let mut pes = NanQuartic(eckart(gamma, 1.0));
        let mut counter = CallCounter::default();
        match two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.5),
            &mut counter,
        ) {
            Err(SiError::TwoLoop(TwoLoopRefusal::NonFinite {
                stage: std::borrow::Cow::Borrowed("surface_derivatives"),
            })) => {}
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_mis_shaped_eckart_batch_answers_nan() {
        let mut pes = AsymmetricEckart {
            a: -0.4,
            b: 3.2,
            ell: 0.5,
            mass: 1.0,
        };
        let wrong_dof = pes.evaluate(&[0.1, 0.2], 1, 2, 1);
        assert!(wrong_dof.energy.iter().all(|e| e.is_nan()));
        assert!(wrong_dof.gradient.unwrap().iter().all(|g| g.is_nan()));
        let wrong_len = pes.evaluate(&[0.1, 0.2, 0.3], 2, 1, 1);
        assert_eq!(wrong_len.energy.len(), 2);
        assert!(wrong_len.energy.iter().all(|e| e.is_nan()));
        let right = pes.evaluate(&[0.1, 0.2], 2, 1, 1);
        assert!(right
            .energy
            .iter()
            .chain(right.gradient.unwrap().iter())
            .all(|v| v.is_finite()));
    }

    #[test]
    fn asymmetric_eckart_scale_sums_the_derivative_magnitudes() {
        let mut pes = AsymmetricEckart {
            a: -0.4,
            b: 3.2,
            ell: 0.5,
            mass: 1.0,
        };
        let x = 0.37;
        let d = pes.directional(&[x], &[1.0]).unwrap();
        let sum = d.value[0].abs() + d.cubic[0].abs() + d.quartic[0].abs();
        assert_eq!(d.scale, sum);
    }

    #[test]
    fn tilt_shifts_only_energy_and_gradient() {
        let mut flat = crate::doublewell::DoubleWell::new(0.8);
        let mut tilted = Tilted {
            inner: crate::doublewell::DoubleWell::new(0.8),
            force: -0.03,
        };
        let x = [0.7];
        let a = flat.evaluate(&x, 1, 1, 1);
        let b = tilted.evaluate(&x, 1, 1, 1);
        assert_eq!(b.energy[0], a.energy[0] - 0.03 * 0.7);
        assert_eq!(b.gradient.unwrap()[0], a.gradient.unwrap()[0] - 0.03);
        let da = flat.directional(&x, &[1.0]).unwrap();
        let db = tilted.directional(&x, &[1.0]).unwrap();
        assert_eq!(
            (da.value, da.cubic, da.quartic),
            (db.value, db.cubic, db.quartic)
        );
    }

    #[test]
    fn uniform_refuses_a_numeric_bound_above_the_bar() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let mut t = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.5),
            &mut counter,
        )
        .unwrap();
        let u = uniform_rate(&mut pes, 1.0, 0.0, 0.0, &t, &mut counter).unwrap();
        assert!(u.bar_numeric <= LN_KAPPA_CERTIFICATION_BAR);
        t.bar_laplace += LN_KAPPA_CERTIFICATION_BAR;
        match uniform_rate(&mut pes, 1.0, 0.0, 0.0, &t, &mut counter) {
            Err(SiError::TwoLoop(TwoLoopRefusal::NotConverged {
                stage: std::borrow::Cow::Borrowed("uniform"),
                bar,
                tolerance,
            })) => {
                assert_eq!(tolerance, LN_KAPPA_CERTIFICATION_BAR);
                assert!(
                    bar > tolerance && bar - u.bar_numeric >= 0.99 * tolerance,
                    "{bar:e}"
                );
            }
            other => panic!("{other:?}"),
        }
    }

    /// Continuing the orbit from a shorter period lands on the orbit solved
    /// directly, and a seed at or past the first family node is refused.
    #[test]
    fn seeded_continuation_matches_the_direct_solve() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let beta = beta_for(gamma, 1.0, 1.5);
        let direct = two_loop(&mut pes, 1, 1.0, 0.0, beta, &mut counter).unwrap();
        let seeded = two_loop_from_seed(
            &mut pes,
            1,
            1.0,
            0.0,
            beta,
            beta_for(gamma, 1.0, 1.2),
            &mut counter,
        )
        .unwrap();
        assert!((seeded.ln_kappa_instanton - direct.ln_kappa_instanton).abs() < 1e-9);
        assert!((seeded.gamma1 - direct.gamma1).abs() <= direct.bar_numeric + seeded.bar_numeric);
        match uniform_rate_from_seed(&mut pes, 1.0, 0.0, 0.0, &direct, beta, &mut counter) {
            Err(SiError::Value(_)) => {}
            other => panic!("{other:?}"),
        }
    }

    fn non_finite(r: Result<impl std::fmt::Debug, SiError>, want: &str) {
        match r {
            Err(SiError::TwoLoop(TwoLoopRefusal::NonFinite { stage })) => assert_eq!(stage, want),
            other => panic!("{want}: {other:?}"),
        }
    }

    /// An infinite period used to send the orbit solver into an endless seed
    /// ladder; every non-finite input is refused before any solve.
    #[test]
    fn non_finite_inputs_refuse_before_any_solve() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let beta = beta_for(gamma, 1.0, 1.5);
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            non_finite(
                two_loop(&mut pes, 1, 1.0, 0.0, bad, &mut counter),
                "input_beta",
            );
            non_finite(
                two_loop(&mut pes, 1, bad, 0.0, beta, &mut counter),
                "input_mass",
            );
            non_finite(
                two_loop(&mut pes, 1, 1.0, bad, beta, &mut counter),
                "input_x_ts",
            );
            non_finite(
                two_loop_from_seed(&mut pes, 1, 1.0, 0.0, bad, beta, &mut counter),
                "input_beta",
            );
            non_finite(
                two_loop_from_seed(&mut pes, 1, 1.0, 0.0, beta, bad, &mut counter),
                "input_seed_beta",
            );
        }
        assert_eq!(counter, CallCounter::default());
        let t = two_loop(&mut pes, 1, 1.0, 0.0, beta, &mut counter).unwrap();
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            non_finite(
                uniform_rate(&mut pes, 1.0, 0.0, bad, &t, &mut counter),
                "input_threshold",
            );
            non_finite(
                uniform_rate(&mut pes, bad, 0.0, 0.0, &t, &mut counter),
                "input_mass",
            );
            non_finite(
                uniform_rate_from_seed(&mut pes, 1.0, 0.0, 0.0, &t, bad, &mut counter),
                "input_seed_beta",
            );
        }
    }

    /// The crossover seed stays outside the quartic window, so the direct
    /// solve from the saddle at `b = 2` reaches the Eckart orbit. Continuing
    /// from `b = 1.5` lands on that orbit. A base-solver refusal still names
    /// the seeded path.
    #[test]
    fn the_guarded_seed_reaches_twice_crossover_with_the_seeded_path() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let beta = beta_for(gamma, 1.0, 2.0);
        let direct = two_loop(&mut pes, 1, 1.0, 0.0, beta, &mut counter).unwrap();
        assert!(direct.certified_cumulant().is_ok());
        let exact = PI * PI / (4.0 * gamma);
        assert!((direct.gamma1 - exact).abs() <= direct.bar_numeric);
        let seeded = two_loop_from_seed(
            &mut pes,
            1,
            1.0,
            0.0,
            beta,
            beta_for(gamma, 1.0, 1.5),
            &mut counter,
        )
        .unwrap();
        assert!(seeded.certified_cumulant().is_ok());
        assert!((seeded.ln_kappa_instanton - direct.ln_kappa_instanton).abs() < 1e-9);
        assert!((seeded.gamma1 - direct.gamma1).abs() <= direct.bar_numeric + seeded.bar_numeric);
        let named = SiError::two_loop(TwoLoopRefusal::OrbitSolveFailed {
            beta,
            beta_crossover: beta / 2.0,
            detail: "stopped".to_string(),
        })
        .to_string();
        assert!(named.contains("two_loop_from_seed"), "{named}");
    }

    /// Without a measured slope of `c̃` the physics scale and the uniform
    /// completion, which hold `c̃` fixed, refuse; the numerical certificate
    /// of the cumulant does not read the slope.
    #[test]
    fn a_missing_spatial_slope_refuses_the_physics_scale_and_the_uniform() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let mut t = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 3.0),
            &mut counter,
        )
        .unwrap();
        assert!(t.certified_cumulant().is_ok());
        let missing = TwoLoopRefusal::SpatialSlopeUnavailable {
            beta: t.beta,
            detail: "test".to_string(),
        };
        t.spatial_slope = Err(missing.clone());
        assert!(t.certified_cumulant().is_ok() && t.certified_linear().is_ok());
        for r in [t.physics_scale(), t.bar_spatial_variation()] {
            match r {
                Err(SiError::TwoLoop(r)) => assert_eq!(r, missing),
                other => panic!("{other:?}"),
            }
        }
        match uniform_rate(&mut pes, 1.0, 0.0, 0.0, &t, &mut counter) {
            Err(SiError::TwoLoop(r)) => assert_eq!(r, missing),
            other => panic!("{other:?}"),
        }
    }

    /// On Eckart `c̃ = π²/4γ` at every period, so the measured slope is zero
    /// inside its bar and the variation term adds nothing to the bar.
    #[test]
    fn eckart_spatial_slope_vanishes_inside_its_bar() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        for b in [1.2, 1.5, 3.0] {
            let t = two_loop(&mut pes, 1, 1.0, 0.0, beta_for(gamma, 1.0, b), &mut counter).unwrap();
            let s = t.spatial_slope.clone().unwrap();
            assert!(s.slope.abs() <= s.bar, "b={b}: {s:?}");
            assert!(t.bar_spatial_variation().unwrap() < 1e-4, "b={b}");
        }
    }

    /// The bound on `c̃` carries the truncation bound of the Laplace terms
    /// subtracted from `Γ₁`, and the slope bar carries it at both inner
    /// points.
    #[test]
    fn the_slope_bar_carries_the_bound_on_the_subtracted_laplace_terms() {
        let gamma = 12.0;
        let mut pes = eckart(gamma, 1.0);
        let mut counter = CallCounter::default();
        let mut t = two_loop(
            &mut pes,
            1,
            1.0,
            0.0,
            beta_for(gamma, 1.0, 1.5),
            &mut counter,
        )
        .unwrap();
        t.bar_laplace += 1e-3;
        assert_eq!(t.bar_spatial(), t.bar_numeric + t.bar_laplace);
        let s = central_slope(&[(t.spatial, t.bar_spatial()); 4], 0.25).unwrap();
        assert_eq!(s.slope, 0.0);
        assert_eq!(s.bar, (t.bar_numeric + t.bar_laplace) / 0.25);
    }

    /// Symmetric double well `V0 = 6`. The mpmath referee
    /// (`certify_anharm.py`) puts ln κ at 33.290129 for `b = 1.5` and
    /// 10.804838 for `b = 1.2`. At `b = 1.5` the linear, cumulant and uniform
    /// estimates miss it by 0.059, 0.056 and 0.069: that is physics error,
    /// four orders above their numerical bounds, which certify. The physics
    /// scales, which carry the variation of `c̃`, are above those gaps; at
    /// `b = 1.2` the gaps are at most 0.0016 and inside the scale too.
    #[test]
    fn double_well_referee_gaps_are_physics_error_inside_the_physics_scale() {
        let mut pes = crate::doublewell::DoubleWell::new(6.0);
        let beta_c = 2.0 * PI / 0.4;
        let mut counter = CallCounter::default();
        for (b, exact) in [(1.5, 33.290129), (1.2, 10.804838)] {
            let t = two_loop(&mut pes, 1, 1.0, 0.0, b * beta_c, &mut counter).unwrap();
            let scale = t.physics_scale().unwrap();
            for (value, bound) in [
                (t.certified_linear().unwrap(), t.numeric_bound_linear()),
                (t.certified_cumulant().unwrap(), t.numeric_bound_cumulant()),
            ] {
                let gap = (value - exact).abs();
                assert!(
                    gap > 1e3 * bound && gap <= scale,
                    "b={b}: {gap} {bound} {scale}"
                );
            }
            if b == 1.5 {
                assert!(t.bar_spatial_variation().unwrap() > t.bar_series());
                assert!((t.ln_kappa_cumulant() - exact).abs() > 0.05);
                let u = uniform_rate(&mut pes, 1.0, 0.0, 0.0, &t, &mut counter).unwrap();
                let gap = (u.ln_kappa - exact).abs();
                assert!(gap > 0.06 && gap <= u.physics_scale, "{gap} {u:?}");
                assert!(u.bar_numeric <= LN_KAPPA_CERTIFICATION_BAR);
            }
        }
    }
}
