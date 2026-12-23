//! Four-panel Gauss--Lobatto spectral-element generalized nonadiabatic instanton
//! rate theory spanning the golden-rule (GR), intermediate, and Born--Oppenheimer
//! (BO) regimes via the generalized dividing-surface formulation of
//! Zarotiadis, Lawrence, and Richardson (*J. Chem. Phys.* **163**, 044114, 2025).
//!
//! # Unified Spectral-Element / Ring-Polymer Representation
//!
//! Each of the four imaginary-time panels between the two flux operators
//! (`v_0, v_2`) and the reactant/product Heaviside projections (`v_1, v_3`) is
//! partitioned into `elems_per_panel >= 1` equal Gauss--Lobatto--Legendre
//! elements of polynomial degree `degree >= 1`:
//!
//! - `degree >= 2` (e.g. `elems_per_panel = 2, degree = 5`, 40 nodes per ring):
//!   high-order spectral elements with element-mean bubble regularization
//!   on every interior bubble block, eliminating the finite-`p` UV determinant
//!   defect while reducing Hessian evaluations relative to primitive ring
//!   polymers.
//! - `degree = 1, elems_per_panel = N / 4`: exact primitive ring-polymer
//!   instanton (RPI) with `N` uniform beads, half-bead endpoint splittings
//!   `M^{1/2}` around every projector, and exact `Lambda^{-N}` path measure.
//!
//! Also provides the exact two-channel 1D quantum scattering oracle
//! (Manolopoulos log-derivative propagator with Redheffer star-product
//! composition) and the limiting Marcus, Eyring TST, golden-rule instanton,
//! and Born--Oppenheimer instanton rates for the symmetric double-harmonic
//! benchmark.

use rgsafemath_core::{exact_sum_f64, log_sinh_positive};

use crate::error::SiError;
use crate::quad::{gauss_legendre_rule, gauss_lobatto_rule, legendre_p_and_deriv};

const PI: f64 = std::f64::consts::PI;

/// 1D two-state diabatic model for generalized nonadiabatic instanton rates.
pub trait GeneralizedNaModel {
    /// Diabatic reactant potential and derivatives `(V_0(x), V_0'(x), V_0''(x))`.
    fn v0_jet(&self, x: f64) -> (f64, f64, f64);
    /// Diabatic product potential and derivatives `(V_1(x), V_1'(x), V_1''(x))`.
    fn v1_jet(&self, x: f64) -> (f64, f64, f64);
    /// Nuclear mass `m`.
    fn mass(&self) -> f64;
    /// Reduced Planck constant `hbar`.
    fn hbar(&self) -> f64;
    /// Representative reactant-well coordinate for initial-guess seeding.
    fn x_reactant_guess(&self) -> f64;
    /// Representative product-well coordinate for initial-guess seeding.
    fn x_product_guess(&self) -> f64;
    /// Whether `V_1(x) = V_0(-x)` (enables exact symmetry reduction across branches).
    fn is_symmetric(&self) -> bool {
        false
    }
}

/// Symmetric truncated double-harmonic scattering model of
/// Zarotiadis, Lawrence, and Richardson (2025), Appendix A:
///
/// - `V_0(x) = 0.5 * m * omega^2 * (x + x0)^2` for `x > -x0`, else `0`
/// - `V_1(x) = 0.5 * m * omega^2 * (x - x0)^2` for `x < x0`, else `0`
#[derive(Debug, Clone, Copy)]
pub struct ZarotiadisDoubleHarmonic {
    pub hbar: f64,
    pub mass: f64,
    pub omega: f64,
    pub x0: f64,
    pub beta: f64,
}

impl ZarotiadisDoubleHarmonic {
    /// Canonical parameters from Zarotiadis et al. (2025):
    /// `hbar = 1, m = 1, omega = 1, x0 = 4, beta = 6`.
    pub fn paper_default() -> Self {
        Self {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0: 4.0,
            beta: 6.0,
        }
    }

    /// Reorganization energy `lambda = 2 m omega^2 x0^2`.
    pub fn reorganization_energy(&self) -> f64 {
        2.0 * self.mass * self.omega * self.omega * self.x0 * self.x0
    }
}

impl GeneralizedNaModel for ZarotiadisDoubleHarmonic {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        let k = self.mass * self.omega * self.omega;
        if x > -self.x0 {
            let d = x + self.x0;
            (0.5 * k * d * d, k * d, k)
        } else {
            (0.0, 0.0, 0.0)
        }
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        let k = self.mass * self.omega * self.omega;
        if x < self.x0 {
            let d = x - self.x0;
            (0.5 * k * d * d, k * d, k)
        } else {
            (0.0, 0.0, 0.0)
        }
    }

    fn mass(&self) -> f64 {
        self.mass
    }

    fn hbar(&self) -> f64 {
        self.hbar
    }

    fn x_reactant_guess(&self) -> f64 {
        -0.575 * self.x0
    }

    fn x_product_guess(&self) -> f64 {
        0.575 * self.x0
    }

    fn is_symmetric(&self) -> bool {
        true
    }
}

// ===========================================================================
// 1. Exact 2-channel 1D scattering oracle (Manolopoulos 1986 + Redheffer)
// ===========================================================================

/// Options for [`exact_two_channel_scattering_rate`].
#[derive(Debug, Clone, Copy)]
pub struct ExactScatteringOptions {
    /// Outer asymptotic box boundary `x_max > x0` (default `12.0`).
    pub x_max: f64,
    /// Number of Manolopoulos sectors on `[-x_max, -x0]`, `[-x0, x0]`, `[x0, x_max]`.
    pub sectors_outer: usize,
    pub sectors_inner: usize,
    /// Upper integration cutoff in `u = sqrt(E)` (default `14.0`, i.e. `E_max = 196`).
    pub u_max: f64,
    /// Composite Gauss--Legendre subintervals and order per subinterval in `u`.
    pub u_panels: usize,
    pub u_gl_order: usize,
}

impl Default for ExactScatteringOptions {
    fn default() -> Self {
        Self {
            x_max: 12.0,
            sectors_outer: 120,
            sectors_inner: 240,
            u_max: 14.0,
            u_panels: 14,
            u_gl_order: 24,
        }
    }
}

#[inline]
fn inv2x2(m: [[f64; 2]; 2]) -> Option<[[f64; 2]; 2]> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if !det.is_finite() || det.abs() < 1e-300 {
        return None;
    }
    let id = 1.0 / det;
    Some([[m[1][1] * id, -m[0][1] * id], [-m[1][0] * id, m[0][0] * id]])
}

#[inline]
fn mul2x2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

#[inline]
fn add2x2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1]],
    ]
}

#[inline]
fn sub2x2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] - b[0][0], a[0][1] - b[0][1]],
        [a[1][0] - b[1][0], a[1][1] - b[1][1]],
    ]
}

#[inline]
fn neg2x2(a: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [[-a[0][0], -a[0][1]], [-a[1][0], -a[1][1]]]
}

#[derive(Clone, Copy)]
struct SectorLogDeriv {
    y1: [[f64; 2]; 2],
    y2: [[f64; 2]; 2],
    y3: [[f64; 2]; 2],
    y4: [[f64; 2]; 2],
}

/// Redheffer star product composing adjacent sector log-derivative blocks `a` and `b`.
fn redheffer_compose(a: SectorLogDeriv, b: SectorLogDeriv) -> Option<SectorLogDeriv> {
    let inv = inv2x2(add2x2(a.y4, b.y1))?;
    let a2_inv = mul2x2(a.y2, inv);
    let b3_inv = mul2x2(b.y3, inv);
    Some(SectorLogDeriv {
        y1: sub2x2(a.y1, mul2x2(a2_inv, a.y3)),
        y2: neg2x2(mul2x2(a2_inv, b.y2)),
        y3: neg2x2(mul2x2(b3_inv, a.y3)),
        y4: sub2x2(b.y4, mul2x2(b3_inv, b.y2)),
    })
}

/// Manolopoulos (1986) improved log-derivative sector propagator on `[xa, xb]`
/// for the 2-channel Schrodinger equation `psi'' = W(x) psi`,
/// `W(x) = (2m / hbar^2) (V(x) - E I)`.
fn manolopoulos_sector(
    model: &ZarotiadisDoubleHarmonic,
    delta: f64,
    energy: f64,
    xa: f64,
    xb: f64,
) -> Option<SectorLogDeriv> {
    let h = 0.5 * (xb - xa);
    let xm = 0.5 * (xa + xb);
    let pref = 2.0 * model.mass / (model.hbar * model.hbar);

    let w_at = |x: f64| -> [[f64; 2]; 2] {
        let v0 = model.v0_jet(x).0;
        let v1 = model.v1_jet(x).0;
        [
            [pref * (v0 - energy), pref * delta],
            [pref * delta, pref * (v1 - energy)],
        ]
    };

    let wa = w_at(xa);
    let wm = w_at(xm);
    let wb = w_at(xb);

    // Reference constant matrix = diagonal part of W(xm).
    let mut y1 = [[0.0; 2]; 2];
    let mut y2 = [[0.0; 2]; 2];
    for c in 0..2 {
        let p2 = wm[c][c];
        if p2 > 1e-12 {
            let p = p2.sqrt();
            let ph = p * h;
            let coth = if ph > 25.0 {
                1.0
            } else {
                ph.cosh() / ph.sinh()
            };
            let csch = if ph > 300.0 { 0.0 } else { 1.0 / ph.sinh() };
            y1[c][c] = p * coth;
            y2[c][c] = p * csch;
        } else if p2 < -1e-12 {
            let p = (-p2).sqrt();
            let ph = p * h;
            y1[c][c] = p / ph.tan();
            y2[c][c] = p / ph.sin();
        } else {
            y1[c][c] = 1.0 / h + p2 * h / 3.0;
            y2[c][c] = 1.0 / h - p2 * h / 6.0;
        }
    }
    let y4 = y1;
    let y3 = y2;

    // Residual potentials Q = W - diag(W_m) at endpoints and midpoint.
    let q_res = |w: [[f64; 2]; 2]| -> [[f64; 2]; 2] {
        [[w[0][0] - wm[0][0], w[0][1]], [w[1][0], w[1][1] - wm[1][1]]]
    };
    let qa = q_res(wa);
    let qm = q_res(wm);
    let qb = q_res(wb);

    // Half-sector Simpson / Manolopoulos quadrature weights:
    // Q_c(xm) = (I - (h^2/6) Q_m)^{-1} Q_m
    let eye = [[1.0, 0.0], [0.0, 1.0]];
    let scale_m = h * h / 6.0;
    let inv_m = inv2x2([
        [eye[0][0] - scale_m * qm[0][0], -scale_m * qm[0][1]],
        [-scale_m * qm[1][0], eye[1][1] - scale_m * qm[1][1]],
    ])?;
    let qc = mul2x2(inv_m, qm);

    let scale_end = h / 3.0;
    let scale_mid = (2.0 * h) / 3.0;

    let half_left = SectorLogDeriv {
        y1: add2x2(
            y1,
            [
                [scale_end * qa[0][0], scale_end * qa[0][1]],
                [scale_end * qa[1][0], scale_end * qa[1][1]],
            ],
        ),
        y2,
        y3,
        y4: add2x2(
            y4,
            [
                [scale_mid * qc[0][0], scale_mid * qc[0][1]],
                [scale_mid * qc[1][0], scale_mid * qc[1][1]],
            ],
        ),
    };
    let half_right = SectorLogDeriv {
        y1: add2x2(
            y1,
            [
                [scale_mid * qc[0][0], scale_mid * qc[0][1]],
                [scale_mid * qc[1][0], scale_mid * qc[1][1]],
            ],
        ),
        y2,
        y3,
        y4: add2x2(
            y4,
            [
                [scale_end * qb[0][0], scale_end * qb[0][1]],
                [scale_end * qb[1][0], scale_end * qb[1][1]],
            ],
        ),
    };

    redheffer_compose(half_left, half_right)
}

/// Cumulative reaction probability `N(E)` at scattering energy `E > 0` for the
/// 2-channel double-harmonic model using Manolopoulos log-derivative propagation.
pub fn two_channel_cumulative_reaction_prob(
    model: &ZarotiadisDoubleHarmonic,
    delta: f64,
    energy: f64,
    opts: &ExactScatteringOptions,
) -> Result<f64, SiError> {
    if !(energy > 0.0) {
        return Ok(0.0);
    }
    let x_max = opts.x_max.max(model.x0 + 6.0);
    // Pin sector edges strictly on -x0 and +x0 so C^1 potential kinks never sit inside a sector.
    let mut edges = Vec::with_capacity(2 * opts.sectors_outer + opts.sectors_inner + 1);
    for i in 0..opts.sectors_outer {
        edges.push(-x_max + (-model.x0 + x_max) * (i as f64) / (opts.sectors_outer as f64));
    }
    for i in 0..opts.sectors_inner {
        edges.push(-model.x0 + (2.0 * model.x0) * (i as f64) / (opts.sectors_inner as f64));
    }
    for i in 0..=opts.sectors_outer {
        edges.push(model.x0 + (x_max - model.x0) * (i as f64) / (opts.sectors_outer as f64));
    }

    let mut total = manolopoulos_sector(model, delta, energy, edges[0], edges[1])
        .ok_or_else(|| SiError::runtime("Manolopoulos initial sector singular"))?;
    for w in edges.windows(2).skip(1) {
        let sec = manolopoulos_sector(model, delta, energy, w[0], w[1])
            .ok_or_else(|| SiError::runtime("Manolopoulos sector singular"))?;
        total = redheffer_compose(total, sec)
            .ok_or_else(|| SiError::runtime("Redheffer composition singular"))?;
    }

    // Asymptotic channel wavevectors at left (-x_max) and right (+x_max) boundaries.
    // Diagonalize V(-x_max) and V(+x_max) to match exact open/closed asymptotic eigenchannels.
    let asymp_eig = |x: f64| -> ([[f64; 2]; 2], [f64; 2]) {
        let v0 = model.v0_jet(x).0;
        let v1 = model.v1_jet(x).0;
        let vbar = 0.5 * (v0 + v1);
        let dv = 0.5 * (v0 - v1);
        let r = dv.hypot(delta);
        let (c, s) = if r < 1e-15 {
            (1.0, 0.0)
        } else if dv >= 0.0 {
            let nrm = delta.hypot(dv + r);
            (delta / nrm, -(dv + r) / nrm)
        } else {
            let nrm = (r - dv).hypot(delta);
            ((r - dv) / nrm, -delta / nrm)
        };
        // Columns of Q are eigenvectors for lam0 = vbar - r, lam1 = vbar + r.
        let q = [[c, -s], [s, c]];
        (q, [vbar - r, vbar + r])
    };

    let (ql, el) = asymp_eig(-x_max);
    let (qr, er) = asymp_eig(x_max);
    let pref = 2.0 * model.mass / (model.hbar * model.hbar);

    // Transform log-derivative block Y = [[Y1, Y2], [Y3, Y4]] into asymptotic eigenbases:
    //   Yt1 = QL^T Y1 QL, Yt2 = QL^T Y2 QR, Yt3 = QR^T Y3 QL, Yt4 = QR^T Y4 QR.
    let qlt = [[ql[0][0], ql[1][0]], [ql[0][1], ql[1][1]]];
    let qrt = [[qr[0][0], qr[1][0]], [qr[0][1], qr[1][1]]];
    let yt1 = mul2x2(mul2x2(qlt, total.y1), ql);
    let yt2 = mul2x2(mul2x2(qlt, total.y2), qr);
    let yt3 = mul2x2(mul2x2(qrt, total.y3), ql);
    let yt4 = mul2x2(mul2x2(qrt, total.y4), qr);

    // Build 4x4 complex linear system for outgoing amplitudes on open channels and
    // evanescent decay on closed channels:
    // At left:  psi_L = A_in + A_out,   psi_L' = i k_L A_in - i k_L A_out  (open)
    //           psi_L = A_out,          psi_L' = +kappa_L A_out            (closed, decay as x -> -inf)
    // At right: psi_R = B_out,          psi_R' = +i k_R B_out              (open, outgoing +x)
    //           psi_R = B_out,          psi_R' = -kappa_R B_out            (closed, decay as x -> +inf)
    // Log-derivative relation:
    //   [ -psi_L' ]   [ Yt1  Yt2 ] [ psi_L ]
    //   [ +psi_R' ] = [ Yt3  Yt4 ] [ psi_R ]
    // Check signs! For free particle psi(x) = a e^{ikx} + b e^{-ikx}:
    //   Manolopoulos convention: Y1 = psi'(xa)/psi(xa) when psi(xb)=0 => for psi = sin(k(xb-x)),
    //   psi'(xa) = -k cos(k L), so -psi'(xa)/psi(xa) = +k cot(k L) = Y1!
    //   And psi'(xb) = -k, so +psi'(xb)/psi(xa) = -k csc(k L) = -Y2 (Wait: Manolopoulos defines
    // Redheffer composition with -u_a' = Y1 u_a + Y2 u_b, +u_b' = Y3 u_a + Y4 u_b
    // preserves the negative off-diagonal sign (y2, y3 < 0) across arbitrary sector chaining.

    // Complex 4x4 system: (Y_tot - D_out) [A_out; B_out] = (D_in - Y_tot_L) A_in
    // Row 0..2 (left):  (Yt1 - i k_L) A_out + Yt2 B_out = -(Yt1 + i k_L) A_in (open)
    //                   (Yt1 + kappa_L) A_out + Yt2 B_out = 0                  (closed)
    // Row 2..4 (right): Yt3 A_out + (Yt4 - i k_R) B_out = -Yt3 A_in            (open)
    //                   Yt3 A_out + (Yt4 + kappa_R) B_out = -Yt3 A_in          (closed)
    let mut k_left = [0.0; 2];
    let mut open_left = [false; 2];
    let mut k_right = [0.0; 2];
    let mut open_right = [false; 2];
    let mut zl = [(0.0, 0.0); 2];
    let mut zr = [(0.0, 0.0); 2];
    for c in 0..2 {
        let dl = pref * (energy - el[c]);
        if dl > 1e-15 {
            open_left[c] = true;
            k_left[c] = dl.sqrt();
            zl[c] = (0.0, -k_left[c]); // -i k_L
        } else {
            zl[c] = ((-dl).max(0.0).sqrt(), 0.0); // +kappa_L
        }
        let dr = pref * (energy - er[c]);
        if dr > 1e-15 {
            open_right[c] = true;
            k_right[c] = dr.sqrt();
            zr[c] = (0.0, -k_right[c]); // -i k_R
        } else {
            zr[c] = ((-dr).max(0.0).sqrt(), 0.0); // +kappa_R
        }
    }

    // Build 4x4 complex matrix M = [[Yt1 + diag(zl), Yt2], [Yt3, Yt4 + diag(zr)]].
    let mut mat = [[(0.0_f64, 0.0_f64); 4]; 4];
    for i in 0..2 {
        for j in 0..2 {
            mat[i][j] = (yt1[i][j], 0.0);
            mat[i][2 + j] = (yt2[i][j], 0.0);
            mat[2 + i][j] = (yt3[i][j], 0.0);
            mat[2 + i][2 + j] = (yt4[i][j], 0.0);
        }
        mat[i][i].0 += zl[i].0;
        mat[i][i].1 += zl[i].1;
        mat[2 + i][2 + i].0 += zr[i].0;
        mat[2 + i][2 + i].1 += zr[i].1;
    }

    // Sum transmission |t_{r, l}|^2 * (k_r / k_l) over all open left -> open right channels.
    let mut crp = 0.0;
    for l in 0..2 {
        if !open_left[l] {
            continue;
        }
        let mut rhs = [(0.0, 0.0); 4];
        for i in 0..2 {
            rhs[i] = (-yt1[i][l], 0.0);
            rhs[2 + i] = (-yt3[i][l], 0.0);
        }
        rhs[l].1 -= k_left[l]; // -(Yt1 + i k_L)
        let sol = solve_complex_4x4(mat, rhs)?;
        for r in 0..2 {
            if !open_right[r] {
                continue;
            }
            let b = sol[2 + r];
            let prob = (b.0 * b.0 + b.1 * b.1) * (k_right[r] / k_left[l]);
            crp += prob;
        }
    }
    Ok(crp)
}

fn solve_complex_4x4(
    mut a: [[(f64, f64); 4]; 4],
    mut b: [(f64, f64); 4],
) -> Result<[(f64, f64); 4], SiError> {
    let cmul = |x: (f64, f64), y: (f64, f64)| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
    let cdiv = |x: (f64, f64), y: (f64, f64)| {
        let d = y.0 * y.0 + y.1 * y.1;
        ((x.0 * y.0 + x.1 * y.1) / d, (x.1 * y.0 - x.0 * y.1) / d)
    };
    let cnorm2 = |x: (f64, f64)| x.0 * x.0 + x.1 * x.1;

    for col in 0..4 {
        let mut piv = col;
        let mut best = cnorm2(a[col][col]);
        for row in (col + 1)..4 {
            let n2 = cnorm2(a[row][col]);
            if n2 > best {
                best = n2;
                piv = row;
            }
        }
        if best < 1e-300 || !best.is_finite() {
            return Err(SiError::runtime("complex 4x4 scattering solve singular"));
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..4 {
            let f = cdiv(a[row][col], diag);
            for k in col..4 {
                let prod = cmul(f, a[col][k]);
                a[row][k].0 -= prod.0;
                a[row][k].1 -= prod.1;
            }
            let pb = cmul(f, b[col]);
            b[row].0 -= pb.0;
            b[row].1 -= pb.1;
        }
    }
    let mut x = [(0.0, 0.0); 4];
    for i in (0..4).rev() {
        let mut s = b[i];
        for j in (i + 1)..4 {
            let prod = cmul(a[i][j], x[j]);
            s.0 -= prod.0;
            s.1 -= prod.1;
        }
        x[i] = cdiv(s, a[i][i]);
    }
    Ok(x)
}

/// Exact quantum mechanical thermal rate `k_QM Z_R = (1 / (2 pi hbar)) int_0^inf e^{-beta E} N(E) dE`
/// using the substitution `E = u^2`, `dE = 2 u du` on `[0, u_max]`.
pub fn exact_two_channel_scattering_rate(
    model: &ZarotiadisDoubleHarmonic,
    delta: f64,
    opts: &ExactScatteringOptions,
) -> Result<f64, SiError> {
    let gl = gauss_legendre_rule(opts.u_gl_order)?;
    let du = opts.u_max / (opts.u_panels as f64);
    let mut terms = Vec::with_capacity(opts.u_panels * opts.u_gl_order);
    for p in 0..opts.u_panels {
        let ua = (p as f64) * du;
        let ub = ua + du;
        let mid = 0.5 * (ua + ub);
        let half = 0.5 * (ub - ua);
        for k in 0..opts.u_gl_order {
            let u = mid + half * gl.nodes[k];
            let e = u * u;
            let bolt = (-model.beta * e).exp();
            if bolt < 1e-300 {
                continue;
            }
            let crp = two_channel_cumulative_reaction_prob(model, delta, e, opts)?;
            let w_u = half * gl.weights[k];
            terms.push(w_u * 2.0 * u * bolt * crp);
        }
    }
    Ok(exact_sum_f64(&terms) / (2.0 * PI * model.hbar))
}

// ===========================================================================
// 2. Limiting analytic & 1D Born-Oppenheimer instanton rates
// ===========================================================================

/// Classical Marcus theory `k_Marcus Z_R` for the symmetric double-harmonic model.
///
/// With `Z_R^cl = 1 / (beta hbar omega)` and `k_Marcus = (Delta^2 / hbar) sqrt(pi beta / lambda) exp(-beta lambda / 4)`:
/// `k_Marcus Z_R = (Delta^2 / (beta hbar^2 omega)) sqrt(pi beta / lambda) exp(-beta lambda / 4)`.
pub fn marcus_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> f64 {
    let lam = model.reorganization_energy();
    let k_m = (delta * delta / model.hbar)
        * (PI * model.beta / lam).sqrt()
        * (-0.25 * model.beta * lam).exp();
    let z_r_cl = 1.0 / (model.beta * model.hbar * model.omega);
    k_m * z_r_cl
}

/// Classical Eyring transition-state theory `k_Eyring Z_R = (1 / (2 pi beta hbar)) exp(-beta V_ad^ddagger)`
/// on the lower adiabatic surface `E_-(x) = V_bar(x) - sqrt(dV(x)^2 + Delta^2)`.
/// Returns `None` when the adiabatic barrier vanishes (`Delta >= m omega^2 x0^2` or `V_ad^ddagger <= 0`).
pub fn eyring_tst_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> Option<f64> {
    let k = model.mass * model.omega * model.omega;
    if delta >= k * model.x0 * model.x0 {
        return None;
    }
    let v_bar_0 = 0.5 * k * model.x0 * model.x0;
    let v_ddagger = v_bar_0 - delta;
    if v_ddagger <= 0.0 {
        return None;
    }
    Some((-model.beta * v_ddagger).exp() / (2.0 * PI * model.beta * model.hbar))
}

/// Exact analytic golden-rule instanton rate `k_GR Z_R` on untruncated harmonic wells:
/// `S = 2 m omega x0^2 tanh(omega beta hbar / 4)`,
/// `-d^2 S / dtau^2 = 2 m omega^3 x0^2 / sinh(omega beta hbar / 2)`,
/// `k_GR Z_R = (Delta^2 / hbar^2) * sqrt(2 pi hbar / (-S'')) / (2 sinh(omega beta hbar / 2)) * exp(-S / hbar)`.
pub fn golden_rule_analytic_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> f64 {
    let b = model.beta * model.hbar;
    let w = model.omega;
    let s = 2.0 * model.mass * w * model.x0 * model.x0 * (0.25 * w * b).tanh();
    let neg_s2 = 2.0 * model.mass * w * w * w * model.x0 * model.x0 / (0.5 * w * b).sinh();
    let c0 = (delta * delta / (model.hbar * model.hbar)) / (2.0 * (0.5 * w * b).sinh())
        * (-s / model.hbar).exp();
    (2.0 * PI * model.hbar / neg_s2).sqrt() * c0
}

/// 1D Born--Oppenheimer instanton rate `k_BO Z_R` on the lower adiabatic surface
/// `E_-(x) = V_bar(x) - sqrt(dV(x)^2 + Delta^2)`, computed with a folded Lobatto
/// spectral-element half-bounce (`x_dot(0) = x_dot(B/2) = 0`), element-mean
/// bubble regularized fluctuation determinant, and the discrete cyclic-shift zero-mode
/// tangent norm `||dq/dt||_2`.
///
/// Returns `None` when no non-trivial instanton exists (`beta |omega_ddagger| <= 2 pi`),
/// or when `Delta` is too small for the BO surface to be physical (`Delta < 0.20`).
pub fn bo_instanton_1d_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> Option<f64> {
    let k_ho = model.mass * model.omega * model.omega;
    if delta < 0.20 || delta >= k_ho * model.x0 * model.x0 {
        return None;
    }
    // Check crossover criterion beta * hbar * |omega_ddagger| > 2 pi at x = 0.
    // E_-''(0) = k_ho - (k_ho * x0)^2 / delta.
    let e_dd0 = k_ho - (k_ho * model.x0).powi(2) / delta;
    if e_dd0 >= 0.0 {
        return None;
    }
    let omega_dd = (-e_dd0 / model.mass).sqrt();
    if model.beta * model.hbar * omega_dd <= 2.0 * PI * 1.01 {
        return None;
    }

    let adiabat_jet = |x: f64| -> (f64, f64, f64) {
        let (v0, dv0, d2v0) = model.v0_jet(x);
        let (v1, dv1, d2v1) = model.v1_jet(x);
        let vb = 0.5 * (v0 + v1);
        let dvb = 0.5 * (dv0 + dv1);
        let d2vb = 0.5 * (d2v0 + d2v1);
        let dv = 0.5 * (v0 - v1);
        let ddv = 0.5 * (dv0 - dv1);
        let d2dv = 0.5 * (d2v0 - d2v1);
        let r = dv.hypot(delta);
        let dr = (dv * ddv) / r;
        let d2r = (ddv * ddv + dv * d2dv) / r - (dv * dv * ddv * ddv) / (r * r * r);
        (vb - r, dvb - dr, d2vb - d2r)
    };

    // Discretize folded half-bounce on [0, B/2] with symmetric graded GLL elements
    // clustered toward the avoided crossing t = B/4 so sharp cusps at small Delta
    // remain spectrally resolved and satisfy sqrt(|W_bar|) * h << pi on every element.
    let b_tot = model.beta * model.hbar;
    let q_tot = 0.25 * b_tot;
    let elems_q = 5usize;
    let elems_half = 2 * elems_q;
    let p = 6usize;
    let gll = build_gll_element(p).ok()?;

    let h_inner = (q_tot / (elems_q as f64))
        .min(0.35 / omega_dd)
        .max(1e-3 * q_tot);
    let mut w_q = vec![q_tot / (elems_q as f64); elems_q];
    if h_inner < 0.999 * q_tot / (elems_q as f64) {
        let target = q_tot / h_inner;
        let mut lo = 1.0_f64;
        let mut hi = target.max(2.0);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let mut sum = 0.0;
            let mut pw = 1.0;
            for _ in 0..elems_q {
                sum += pw;
                pw *= mid;
            }
            if sum < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let r = 0.5 * (lo + hi);
        let mut pw = 1.0;
        for j in 0..elems_q {
            w_q[j] = h_inner * pw;
            pw *= r;
        }
    }
    let mut h_half = Vec::with_capacity(elems_half);
    for j in (0..elems_q).rev() {
        h_half.push(w_q[j]);
    }
    for j in 0..elems_q {
        h_half.push(w_q[j]);
    }

    let n_half = elems_half * p + 1;

    // Initial guess: smooth cosine from -x_init to +x_init on [0, B/2].
    let x_init = (0.65 * model.x0).min(model.x0 - 0.3);
    let mut q = vec![0.0; n_half];
    let mut t_start = 0.0;
    for e in 0..elems_half {
        let he = h_half[e];
        for k in 0..=p {
            let t = t_start + 0.5 * he * (gll.x[k] + 1.0);
            q[e * p + k] = -x_init * (2.0 * PI * t / b_tot).cos();
        }
        t_start += he;
    }

    // Solve stationary point of folded half-action S_half(q) = sum_e [ (m/h_e) q^T Kref q + (h_e/2) sum_k w_k E_-(q_k) ]
    // with free endpoints (Neumann x'(0) = x'(B/2) = 0) and antisymmetry pinned at midpoint q[n_half/2] = 0
    // to eliminate the time-translation zero mode during Newton!
    let mid_idx = n_half / 2;
    q[mid_idx] = 0.0;
    let free_idx: Vec<usize> = (0..n_half).filter(|&i| i != mid_idx).collect();
    let nf = free_idx.len();

    let mut converged = false;
    for _it in 0..100 {
        let mut grad = vec![0.0; n_half];
        let mut hess = vec![vec![0.0; n_half]; n_half];
        for e in 0..elems_half {
            let off = e * p;
            let he = h_half[e];
            let fac = 2.0 * model.mass / he;
            for i in 0..=p {
                let gi = off + i;
                let (_, dv, d2v) = adiabat_jet(q[gi]);
                let wt = 0.5 * he * gll.w[i];
                grad[gi] += wt * dv;
                hess[gi][gi] += wt * d2v;
                for j in 0..=p {
                    let gj = off + j;
                    let kval = fac * gll.k_ref[i][j];
                    grad[gi] += kval * q[gj];
                    hess[gi][gj] += kval;
                }
            }
        }
        let mut gmax = 0.0_f64;
        let mut gf = vec![0.0; nf];
        let mut hff = vec![vec![0.0; nf]; nf];
        for a in 0..nf {
            gf[a] = grad[free_idx[a]];
            gmax = gmax.max(gf[a].abs());
            for b in 0..nf {
                hff[a][b] = hess[free_idx[a]][free_idx[b]];
            }
        }
        if !gmax.is_finite() {
            return None;
        }
        if gmax < 1e-11 {
            converged = true;
            break;
        }
        // Full indefinite Newton solve (bounce has 1 negative mode!).
        let step = dense_lu_solve(&hff, &gf)?;
        let mut alpha = 1.0;
        let step_max = step.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
        if step_max > 0.35 {
            alpha = 0.35 / step_max;
        }
        for a in 0..nf {
            q[free_idx[a]] -= alpha * step[a];
        }
        q[mid_idx] = 0.0;
    }
    if !converged {
        return None;
    }

    // Check non-triviality (amplitude must exceed 0.1).
    let amp = q.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
    if amp < 0.1 {
        return None;
    }

    // Unfold to full periodic ring of E_full = 2 * elems_half elements (N_ring = 2 * elems_half * p nodes).
    let e_full = 2 * elems_half;
    let n_ring = e_full * p;
    let mut h_full = Vec::with_capacity(e_full);
    h_full.extend_from_slice(&h_half);
    h_full.extend(h_half.iter().rev().copied());
    let mut q_ring = vec![0.0; n_ring];
    for i in 0..n_half {
        q_ring[i] = q[i];
    }
    for i in 1..(n_half - 1) {
        q_ring[n_ring - i] = q[i];
    }

    // Compute full bounce action S_full, full ring Hessian H_ring,
    // and element-mean regularized free measure.
    let mut s_full = 0.0;
    let mut h_ring = vec![vec![0.0; n_ring]; n_ring];
    let mut log_pref_reg = 0.0;

    for e in 0..e_full {
        let he = h_full[e];
        let mut qe = vec![0.0; p + 1];
        for k in 0..=p {
            qe[k] = q_ring[(e * p + k) % n_ring];
        }
        let mut s_kin_e = 0.0;
        let mut s_pot_e = 0.0;
        let fac = 2.0 * model.mass / he;
        let mut h_bb = vec![vec![0.0; p - 1]; p - 1];
        for i in 0..=p {
            let gi = (e * p + i) % n_ring;
            let (v, _, d2v) = adiabat_jet(qe[i]);
            let wt = 0.5 * he * gll.w[i];
            s_pot_e += wt * v;
            h_ring[gi][gi] += wt * d2v;
            if i >= 1 && i < p {
                h_bb[i - 1][i - 1] += wt * d2v;
            }
            for j in 0..=p {
                let gj = (e * p + j) % n_ring;
                let kval = fac * gll.k_ref[i][j];
                s_kin_e += 0.5 * kval * qe[i] * qe[j];
                h_ring[gi][gj] += kval;
                if i >= 1 && i < p && j >= 1 && j < p {
                    h_bb[i - 1][j - 1] += kval;
                }
            }
        }
        s_full += s_kin_e + s_pot_e;
        log_pref_reg += element_reg_log_measure(he, model.mass, model.hbar, &h_bb, &gll)?;
    }

    // Compute the discrete cyclic-shift zero-mode tangent vector u[i] = dq/dt
    // directly from the GLL differentiation matrix D (averaging left/right element
    // derivatives at shared vertices). Under the path-integral coordinate measure,
    // ||u||_2 / sqrt(det' H_ring) is an exact algebraic invariant of arbitrary mesh grading.
    let mut u_zero = vec![0.0; n_ring];
    let mut count = vec![0usize; n_ring];
    for e in 0..e_full {
        let he = h_full[e];
        let mut qe = vec![0.0; p + 1];
        for k in 0..=p {
            qe[k] = q_ring[(e * p + k) % n_ring];
        }
        for i in 0..=p {
            let mut dq_dxi = 0.0;
            for j in 0..=p {
                dq_dxi += gll.d_mat[i][j] * qe[j];
            }
            let gi = (e * p + i) % n_ring;
            u_zero[gi] += (2.0 / he) * dq_dxi;
            count[gi] += 1;
        }
    }
    for i in 0..n_ring {
        u_zero[i] /= count[i] as f64;
    }
    let u_norm = u_zero.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(u_norm > 1e-10) {
        return None;
    }
    // Verify u_zero is genuinely in the near-nullspace of H_ring.
    let mut hu_norm2 = 0.0;
    for i in 0..n_ring {
        let mut s = 0.0;
        for j in 0..n_ring {
            s += h_ring[i][j] * u_zero[j];
        }
        hu_norm2 += s * s;
    }
    if hu_norm2.sqrt() / u_norm > 1e-2 {
        return None;
    }

    // Symmetrize H_ring and compute all eigenvalues via Jacobi.
    let evals = sym_eigenvalues(&h_ring);
    // Locate the zero mode (smallest |lambda|) and verify exactly 1 negative mode.
    let mut zero_idx = 0usize;
    let mut min_abs = f64::INFINITY;
    for (i, &ev) in evals.iter().enumerate() {
        if ev.abs() < min_abs {
            min_abs = ev.abs();
            zero_idx = i;
        }
    }
    if min_abs > 1e-2 {
        return None;
    }
    let mut neg_count = 0usize;
    let mut log_abs_det_prime = 0.0;
    for (i, &ev) in evals.iter().enumerate() {
        if i == zero_idx {
            continue;
        }
        if ev < 0.0 {
            neg_count += 1;
        }
        if ev.abs() < 1e-14 {
            return None;
        }
        log_abs_det_prime += ev.abs().ln();
    }
    if neg_count != 1 {
        return None;
    }

    // Analytic continuation of the single negative fluctuation mode contributes a
    // factor of 1/2 to Im Z_ring, cancelling the factor of 2 in k Z_R = (2 / B) Im Z_ring.
    // Dividing out the cyclic S^1 orbit length B yields the prefactor u_norm.
    let log_rate = -s_full / model.hbar
        + log_pref_reg
        + 0.5 * ((n_ring - 1) as f64) * (2.0 * PI * model.hbar).ln()
        - 0.5 * log_abs_det_prime
        + u_norm.ln();
    Some(log_rate.exp())
}

// ===========================================================================
// 3. Spectral-element GLL reference basis & 2x2 overflow-safe matrix exponential
// ===========================================================================

struct GllElement {
    p: usize,
    x: Vec<f64>,
    w: Vec<f64>,
    d_mat: Vec<Vec<f64>>,
    k_ref: Vec<Vec<f64>>,
}

fn build_gll_element(p: usize) -> Result<GllElement, SiError> {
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

#[inline]
fn sinhc(z: f64) -> f64 {
    if z.abs() < 1e-4 {
        let z2 = z * z;
        1.0 + z2 / 6.0 + z2 * z2 / 120.0 + z2 * z2 * z2 / 5040.0
    } else {
        z.sinh() / z
    }
}

struct MatExp2x2Jet {
    scale: f64,
    m: [[f64; 2]; 2],
    dm: [[f64; 2]; 2],
    d2m: [[f64; 2]; 2],
}

/// Overflow-safe `exp(-alpha * V(x)) = exp(scale) * M` and exact 1st and 2nd
/// Frechet derivatives wrt `x` for the 2x2 symmetric diabatic potential matrix
/// `V(x) = [[V_0(x), delta], [delta, V_1(x)]]`.
fn mat_exp_2x2_jet(model: &dyn GeneralizedNaModel, alpha: f64, x: f64, delta: f64) -> MatExp2x2Jet {
    let (v0, dv0, d2v0) = model.v0_jet(x);
    let (v1, dv1, d2v1) = model.v1_jet(x);
    let vbar = 0.5 * (v0 + v1);
    let dv = 0.5 * (v0 - v1);
    let r = dv.hypot(delta);

    let (c, s) = if r < 1e-15 {
        (1.0, 0.0)
    } else if dv >= 0.0 {
        let a = delta;
        let b = -(dv + r);
        let nrm = a.hypot(b);
        (a / nrm, b / nrm)
    } else {
        let a = r - dv;
        let b = -delta;
        let nrm = a.hypot(b);
        (a / nrm, b / nrm)
    };

    let scale = -alpha * (vbar - r);
    let z = 2.0 * alpha * r;
    let e1 = (-z).exp();

    let f00 = -alpha;
    let f11 = -alpha * e1;
    let f01 = -alpha * (-alpha * r).exp() * sinhc(alpha * r);
    let f000 = 0.5 * alpha * alpha;
    let f111 = 0.5 * alpha * alpha * e1;
    let (f001, f011) = if z < 1e-4 {
        let z2 = z * z;
        let z3 = z2 * z;
        (
            alpha * alpha * (0.5 - z / 6.0 + z2 / 24.0 - z3 / 120.0),
            alpha * alpha * (0.5 - z / 3.0 + z2 / 8.0 - z3 / 30.0),
        )
    } else {
        ((f01 - f00) / (2.0 * r), (f11 - f01) / (2.0 * r))
    };

    let c2 = c * c;
    let s2 = s * s;
    let cs = c * s;

    let b00 = c2 * dv0 + s2 * dv1;
    let b11 = s2 * dv0 + c2 * dv1;
    let b01 = cs * (dv1 - dv0);
    let c00 = c2 * d2v0 + s2 * d2v1;
    let c11 = s2 * d2v0 + c2 * d2v1;
    let c01 = cs * (d2v1 - d2v0);

    let d00 = f00 * b00;
    let d11 = f11 * b11;
    let d01 = f01 * b01;
    let dd00 = f00 * c00 + 2.0 * (f000 * b00 * b00 + f001 * b01 * b01);
    let dd11 = f11 * c11 + 2.0 * (f011 * b01 * b01 + f111 * b11 * b11);
    let dd01 = f01 * c01 + 2.0 * (f001 * b00 * b01 + f011 * b01 * b11);

    let back = |a00: f64, a01: f64, a11: f64| -> [[f64; 2]; 2] {
        let off = cs * (a00 - a11) + (c2 - s2) * a01;
        [
            [c2 * a00 - 2.0 * cs * a01 + s2 * a11, off],
            [off, s2 * a00 + 2.0 * cs * a01 + c2 * a11],
        ]
    };

    MatExp2x2Jet {
        scale,
        m: back(1.0, 0.0, e1),
        dm: back(d00, d01, d11),
        d2m: back(dd00, dd01, dd11),
    }
}

// ===========================================================================
// 4. Dense linear algebra, erfc, Gaussian integrals, and bubble regularization
// ===========================================================================

fn cholesky_decomp(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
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

fn cholesky_solve(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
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

fn cholesky_logdet(l: &[Vec<f64>]) -> f64 {
    let mut s = 0.0;
    for i in 0..l.len() {
        s += 2.0 * l[i][i].ln();
    }
    s
}

fn dense_lu_solve(a_in: &[Vec<f64>], b_in: &[f64]) -> Option<Vec<f64>> {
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

fn sym_eigenvalues(a_in: &[Vec<f64>]) -> Vec<f64> {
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
fn gauss_int_1d(a: f64, b: f64, mu: f64, prec: f64) -> f64 {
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

/// Element-mean bubble regularized log-measure for a single GLL element of length `h`.
///
/// For `p == 1` (RPI, zero bubbles), returns the exact primitive ring-polymer measure
/// `0.5 * ln(m / (2 pi hbar h))`.
/// For `p >= 2`, extracts the element-mean curvature `W_bar` from `H_bb - H_free,bb`
/// and replaces the finite-`p` UV bubble tail with the exact continuum Dirichlet ratio
/// `sinh(sqrt(W_bar) h) / (sqrt(W_bar) h)` (or `sin(z) / z` for `W_bar < 0`).
fn element_reg_log_measure(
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

// ===========================================================================
// 5. Four-panel generalized NA-instanton solver (Lobatto spectral elements & RPI)
// ===========================================================================

/// Options for [`lobatto_generalized_na_rate`].
#[derive(Debug, Clone)]
pub struct GeneralizedLobattoOptions {
    /// Spectral elements per panel (`>= 1`). Total elements on the 4-panel ring is `4 * elems_per_panel`.
    pub elems_per_panel: usize,
    /// Gauss--Lobatto polynomial degree per element (`>= 1`; `degree == 1` gives exact RPI).
    pub degree: usize,
    /// Coarse grid of dividing-surface positions `x_alpha >= 0` scanned before golden-section refinement.
    pub xa_grid: Vec<f64>,
    /// Whether to refine `x_alpha*` by golden-section search around the best coarse grid point.
    pub refine_xa: bool,
    /// Use exact reflection symmetry when `model.is_symmetric()` is true.
    pub use_symmetry: bool,
    /// Maximum Newton iterations per `(branch, tau)` optimization.
    pub max_newton_iters: usize,
    /// Infinity-norm projected-gradient convergence tolerance.
    pub grad_tol: f64,
}

impl Default for GeneralizedLobattoOptions {
    fn default() -> Self {
        Self {
            elems_per_panel: 2,
            degree: 5,
            xa_grid: vec![
                0.0, 0.02, 0.05, 0.10, 0.16, 0.22, 0.30, 0.38, 0.48, 0.58, 0.68, 0.80, 0.95, 1.15,
            ],
            refine_xa: true,
            use_symmetry: true,
            max_newton_iters: 50,
            grad_tol: 1e-10,
        }
    }
}

/// Output of [`lobatto_generalized_na_rate`] and [`rpi_generalized_na_rate`].
#[derive(Debug, Clone)]
pub struct GeneralizedNaRate {
    pub rate_zr: f64,
    pub c0_total: f64,
    pub x_alpha_star: f64,
    pub rate_nn: f64,
    pub rate_ne_en: f64,
    pub rate_ee: f64,
    pub frac_nn: f64,
    pub frac_ne_en: f64,
    pub frac_ee: f64,
    pub pot_evals: usize,
    pub hess_evals: usize,
    pub quad_nodes_per_instanton: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BranchKind {
    Nn,
    Ne,
    En,
    Ee,
}

#[derive(Debug, Clone, Copy)]
struct BranchSpec {
    kind: BranchKind,
    phi1: usize,
    kap1: usize,
    phi2: usize,
    kap2: usize,
    mult: f64,
}

fn build_branches(symmetric: bool) -> Vec<BranchSpec> {
    let mut out = Vec::new();
    if symmetric {
        // Under x -> -x, 0 <-> 1, (v0, v1, v2, v3) -> (-v2, -v3, -v0, -v1),
        // nn(p1, k1, p2, k2) maps to nn(1-p2, 1-k2, 1-p1, 1-k1).
        // Group all 16 nn branches into exact equivalence classes (zero dropped terms!).
        let mut seen = [[[[false; 2]; 2]; 2]; 2];
        for p1 in 0..2 {
            for k1 in 0..2 {
                for p2 in 0..2 {
                    for k2 in 0..2 {
                        if seen[p1][k1][p2][k2] {
                            continue;
                        }
                        let (qp1, qk1, qp2, qk2) = (1 - p2, 1 - k2, 1 - p1, 1 - k1);
                        seen[p1][k1][p2][k2] = true;
                        let mult = if (qp1, qk1, qp2, qk2) == (p1, k1, p2, k2) {
                            1.0
                        } else {
                            seen[qp1][qk1][qp2][qk2] = true;
                            2.0
                        };
                        out.push(BranchSpec {
                            kind: BranchKind::Nn,
                            phi1: p1,
                            kap1: k1,
                            phi2: p2,
                            kap2: k2,
                            mult,
                        });
                    }
                }
            }
        }
        // Under reflection (x -> -x, 0 <-> 1) and time-reversal,
        // Ne(p1, k1, k2) == Ne(1-p1, 1-k2, 1-k1) == En(1-k2, 1-p1, 1-k1) == En(k1, p1, k2),
        // partitioning all 16 Ne + En branches into 4 exact multiplicity-4 equivalence classes.
        for &(k1, k2) in &[(0, 1), (0, 0), (1, 1), (1, 0)] {
            out.push(BranchSpec {
                kind: BranchKind::Ne,
                phi1: 0,
                kap1: k1,
                phi2: 0,
                kap2: k2,
                mult: 4.0,
            });
        }
        // Under reflection + time-reversal, Ee(k1, k2) == Ee(1-k2, 1-k1):
        // (0,1) [mult 1], (0,0) <-> (1,1) [mult 2], (1,0) [mult 1] (4 total).
        for &(k1, k2, mult) in &[(0, 1, 1.0), (0, 0, 2.0), (1, 0, 1.0)] {
            out.push(BranchSpec {
                kind: BranchKind::Ee,
                phi1: 0,
                kap1: k1,
                phi2: 1,
                kap2: k2,
                mult,
            });
        }
    } else {
        for p1 in 0..2 {
            for k1 in 0..2 {
                for p2 in 0..2 {
                    for k2 in 0..2 {
                        out.push(BranchSpec {
                            kind: BranchKind::Nn,
                            phi1: p1,
                            kap1: k1,
                            phi2: p2,
                            kap2: k2,
                            mult: 1.0,
                        });
                    }
                }
            }
        }
        for p1 in 0..2 {
            for k1 in 0..2 {
                for k2 in 0..2 {
                    out.push(BranchSpec {
                        kind: BranchKind::Ne,
                        phi1: p1,
                        kap1: k1,
                        phi2: 0,
                        kap2: k2,
                        mult: 1.0,
                    });
                }
            }
        }
        for k1 in 0..2 {
            for p2 in 0..2 {
                for k2 in 0..2 {
                    out.push(BranchSpec {
                        kind: BranchKind::En,
                        phi1: 0,
                        kap1: k1,
                        phi2: p2,
                        kap2: k2,
                        mult: 1.0,
                    });
                }
            }
        }
        for k1 in 0..2 {
            for k2 in 0..2 {
                out.push(BranchSpec {
                    kind: BranchKind::Ee,
                    phi1: 0,
                    kap1: k1,
                    phi2: 1,
                    kap2: k2,
                    mult: 1.0,
                });
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct EvalCounts {
    pot_evals: usize,
    hess_evals: usize,
}

struct PanelEval {
    s_kin: f64,
    g_kin: Vec<f64>,
    h_elem: f64,
    total_scale: f64,
    k_mat: [[f64; 2]; 2],
    dk: Vec<[[f64; 2]; 2]>,
    d2k: Vec<Vec<[[f64; 2]; 2]>>,
}

/// Evaluate one panel of total duration `tau_panel` subdivided into `elems` GLL elements of degree `p`.
/// Unique nodes in the panel: `m_nodes = elems * p + 1`.
fn eval_panel(
    model: &dyn GeneralizedNaModel,
    tau_panel: f64,
    q: &[f64],
    delta: f64,
    elems: usize,
    gll: &GllElement,
    counts: &mut EvalCounts,
) -> PanelEval {
    let p = gll.p;
    let m_nodes = elems * p + 1;
    let h_e = tau_panel / (elems as f64);
    let mass = model.mass();

    let mut s_kin = 0.0;
    let mut g_kin = vec![0.0; m_nodes];
    let mut alphas = vec![0.0; m_nodes];

    for e in 0..elems {
        let off = e * p;
        for i in 0..=p {
            alphas[off + i] += 0.5 * h_e * gll.w[i];
            let mut s = 0.0;
            for j in 0..=p {
                s += gll.k_ref[i][j] * q[off + j];
            }
            g_kin[off + i] += (2.0 * mass / h_e) * s;
            s_kin += (mass / h_e) * q[off + i] * s;
        }
    }

    // One matrix exponential per unique panel node (shared inter-element vertices merge weights!).
    // `alphas[k]` has imaginary-time units (beta * hbar); divide by hbar for exp(-alpha_k V / hbar).
    let inv_hbar = 1.0 / model.hbar();
    let mut mats = Vec::with_capacity(m_nodes);
    let mut total_scale = 0.0;
    for k in 0..m_nodes {
        let jet = mat_exp_2x2_jet(model, alphas[k] * inv_hbar, q[k], delta);
        total_scale += jet.scale;
        mats.push(jet);
    }
    counts.pot_evals += m_nodes;
    counts.hess_evals += m_nodes;

    let mut pref = vec![[[1.0, 0.0], [0.0, 1.0]]; m_nodes];
    for k in 1..m_nodes {
        pref[k] = mul2x2(pref[k - 1], mats[k - 1].m);
    }
    let mut suff = vec![[[1.0, 0.0], [0.0, 1.0]]; m_nodes];
    for k in (0..(m_nodes - 1)).rev() {
        suff[k] = mul2x2(mats[k + 1].m, suff[k + 1]);
    }
    let k_mat = mul2x2(pref[m_nodes - 1], mats[m_nodes - 1].m);

    let mut dk = Vec::with_capacity(m_nodes);
    for k in 0..m_nodes {
        dk.push(mul2x2(mul2x2(pref[k], mats[k].dm), suff[k]));
    }
    let mut d2k = vec![vec![[[0.0; 2]; 2]; m_nodes]; m_nodes];
    for i in 0..m_nodes {
        d2k[i][i] = mul2x2(mul2x2(pref[i], mats[i].d2m), suff[i]);
        let mut mid = mul2x2(pref[i], mats[i].dm);
        for j in (i + 1)..m_nodes {
            let v = mul2x2(mul2x2(mid, mats[j].dm), suff[j]);
            d2k[i][j] = v;
            d2k[j][i] = v;
            mid = mul2x2(mid, mats[j].m);
        }
    }

    PanelEval {
        s_kin,
        g_kin,
        h_elem: h_e,
        total_scale,
        k_mat,
        dk,
        d2k,
    }
}

struct RingEval {
    s_eff: f64,
    sign: f64,
    grad: Vec<f64>,
    hess: Vec<Vec<f64>>,
    panels: Vec<PanelEval>,
    valid: bool,
}

fn eval_ring(
    model: &dyn GeneralizedNaModel,
    taus: [f64; 4],
    q: &[f64],
    delta: f64,
    elems: usize,
    gll: &GllElement,
    branch: BranchSpec,
    counts: &mut EvalCounts,
) -> RingEval {
    let p = gll.p;
    let m_step = elems * p; // nodes per panel (excluding end vertex)
    let m_nodes = m_step + 1;
    let n_tot = 4 * m_step;
    let mass = model.mass();
    let hbar = model.hbar();

    let mut panels = Vec::with_capacity(4);
    for s in 0..4 {
        let mut qp = vec![0.0; m_nodes];
        for k in 0..m_nodes {
            qp[k] = q[(s * m_step + k) % n_tot];
        }
        panels.push(eval_panel(model, taus[s], &qp, delta, elems, gll, counts));
    }

    let mut s_kin = 0.0;
    let mut log_w = 0.0;
    let valid = true;
    let mut grad = vec![0.0; n_tot];
    let mut hess = vec![vec![0.0; n_tot]; n_tot];

    for s in 0..4 {
        s_kin += panels[s].s_kin;
        log_w += panels[s].total_scale;
        let h_e = panels[s].h_elem;
        let fac = 2.0 * mass / h_e;
        for k in 0..m_nodes {
            grad[(s * m_step + k) % n_tot] += panels[s].g_kin[k];
        }
        for e in 0..elems {
            let off = s * m_step + e * p;
            for i in 0..=p {
                let gi = (off + i) % n_tot;
                for j in 0..=p {
                    let gj = (off + j) % n_tot;
                    hess[gi][gj] += fac * gll.k_ref[i][j];
                }
            }
        }
    }

    struct RingAcc {
        valid: bool,
        sign: f64,
        log_w: f64,
        grad: Vec<f64>,
        hess: Vec<Vec<f64>>,
        m_nodes: usize,
        m_step: usize,
        n_tot: usize,
        hbar: f64,
    }

    impl RingAcc {
        fn add_scalar(&mut self, panels: &[PanelEval], s: usize, a: usize, b: usize) {
            let pe = &panels[s];
            let val = pe.k_mat[a][b];
            if !(val.abs() > 1e-300) || !val.is_finite() {
                self.valid = false;
                return;
            }
            self.sign *= val.signum();
            self.log_w += val.abs().ln();
            let inv = 1.0 / val;
            let mut d1 = vec![0.0; self.m_nodes];
            for i in 0..self.m_nodes {
                d1[i] = pe.dk[i][a][b] * inv;
                self.grad[(s * self.m_step + i) % self.n_tot] -= self.hbar * d1[i];
            }
            for i in 0..self.m_nodes {
                let gi = (s * self.m_step + i) % self.n_tot;
                for j in 0..self.m_nodes {
                    let gj = (s * self.m_step + j) % self.n_tot;
                    let d2ij = pe.d2k[i][j][a][b] * inv;
                    self.hess[gi][gj] -= self.hbar * (d2ij - d1[i] * d1[j]);
                }
            }
        }

        fn add_commutator(
            &mut self,
            panels: &[PanelEval],
            s_a: usize,
            s_b: usize,
            diag_a: (usize, usize),
            diag_b: (usize, usize),
            off_a: (usize, usize),
            off_b: (usize, usize),
        ) {
            let pa = &panels[s_a];
            let pb = &panels[s_b];
            let a = pa.k_mat[diag_a.0][diag_a.1];
            let b = pb.k_mat[diag_b.0][diag_b.1];
            let c = pa.k_mat[off_a.0][off_a.1];
            let d = pb.k_mat[off_b.0][off_b.1];
            let f_val = a * b - c * d;
            if !(f_val.abs() > 1e-300) || !f_val.is_finite() {
                self.valid = false;
                return;
            }
            self.sign *= f_val.signum();
            self.log_w += f_val.abs().ln();
            let inv_f = 1.0 / f_val;
            let mut g1 = vec![0.0; self.m_nodes];
            let mut g2 = vec![0.0; self.m_nodes];
            for i in 0..self.m_nodes {
                g1[i] = (pa.dk[i][diag_a.0][diag_a.1] * b - pa.dk[i][off_a.0][off_a.1] * d) * inv_f;
                g2[i] = (a * pb.dk[i][diag_b.0][diag_b.1] - c * pb.dk[i][off_b.0][off_b.1]) * inv_f;
                self.grad[(s_a * self.m_step + i) % self.n_tot] -= self.hbar * g1[i];
                self.grad[(s_b * self.m_step + i) % self.n_tot] -= self.hbar * g2[i];
            }
            for i in 0..self.m_nodes {
                let g1i = (s_a * self.m_step + i) % self.n_tot;
                let g2i = (s_b * self.m_step + i) % self.n_tot;
                for j in 0..self.m_nodes {
                    let g1j = (s_a * self.m_step + j) % self.n_tot;
                    let g2j = (s_b * self.m_step + j) % self.n_tot;
                    let h11 = (pa.d2k[i][j][diag_a.0][diag_a.1] * b
                        - pa.d2k[i][j][off_a.0][off_a.1] * d)
                        * inv_f
                        - g1[i] * g1[j];
                    let h22 = (a * pb.d2k[i][j][diag_b.0][diag_b.1]
                        - c * pb.d2k[i][j][off_b.0][off_b.1])
                        * inv_f
                        - g2[i] * g2[j];
                    let h12 = (pa.dk[i][diag_a.0][diag_a.1] * pb.dk[j][diag_b.0][diag_b.1]
                        - pa.dk[i][off_a.0][off_a.1] * pb.dk[j][off_b.0][off_b.1])
                        * inv_f
                        - g1[i] * g2[j];
                    self.hess[g1i][g1j] -= self.hbar * h11;
                    self.hess[g2i][g2j] -= self.hbar * h22;
                    self.hess[g1i][g2j] -= self.hbar * h12;
                    self.hess[g2j][g1i] -= self.hbar * h12;
                }
            }
        }
    }

    let mut acc = RingAcc {
        valid,
        sign: 1.0,
        log_w,
        grad,
        hess,
        m_nodes,
        m_step,
        n_tot,
        hbar,
    };

    match branch.kind {
        BranchKind::Nn => {
            let idx = [
                (branch.phi1, branch.kap1),
                (branch.kap1, branch.phi2),
                (branch.phi2, branch.kap2),
                (branch.kap2, branch.phi1),
            ];
            for (s, &(a, b)) in idx.iter().enumerate() {
                acc.add_scalar(&panels, s, a, b);
            }
        }
        BranchKind::Ne => {
            acc.add_scalar(&panels, 0, branch.phi1, branch.kap1);
            acc.add_scalar(&panels, 3, branch.kap2, branch.phi1);
            acc.add_commutator(
                &panels,
                1,
                2,
                (branch.kap1, 0),
                (1, branch.kap2),
                (branch.kap1, 1),
                (0, branch.kap2),
            );
        }
        BranchKind::En => {
            acc.add_commutator(
                &panels,
                0,
                3,
                (0, branch.kap1),
                (branch.kap2, 1),
                (1, branch.kap1),
                (branch.kap2, 0),
            );
            acc.add_scalar(&panels, 1, branch.kap1, branch.phi2);
            acc.add_scalar(&panels, 2, branch.phi2, branch.kap2);
        }
        BranchKind::Ee => {
            acc.add_commutator(
                &panels,
                0,
                3,
                (0, branch.kap1),
                (branch.kap2, 1),
                (1, branch.kap1),
                (branch.kap2, 0),
            );
            acc.add_commutator(
                &panels,
                1,
                2,
                (branch.kap1, 0),
                (1, branch.kap2),
                (branch.kap1, 1),
                (0, branch.kap2),
            );
        }
    }

    RingEval {
        s_eff: s_kin - hbar * acc.log_w,
        sign: acc.sign,
        grad: acc.grad,
        hess: acc.hess,
        panels,
        valid: acc.valid,
    }
}

#[derive(Clone, Copy)]
struct VertexConstraint {
    lo: f64,
    hi: f64,
    is_delta: bool,
}

fn vertex_constraints(branch: BranchSpec, xa: f64) -> [VertexConstraint; 4] {
    let inf = 1e9;
    let c1 = if branch.kap1 == 0 {
        VertexConstraint {
            lo: -inf,
            hi: xa,
            is_delta: false,
        }
    } else {
        VertexConstraint {
            lo: -inf,
            hi: -xa,
            is_delta: false,
        }
    };
    let c3 = if branch.kap2 == 0 {
        VertexConstraint {
            lo: xa,
            hi: inf,
            is_delta: false,
        }
    } else {
        VertexConstraint {
            lo: -xa,
            hi: inf,
            is_delta: false,
        }
    };
    match branch.kind {
        BranchKind::Nn => {
            let x0f = if branch.phi1 == 0 { xa } else { -xa };
            let x2f = if branch.phi2 == 0 { xa } else { -xa };
            [
                VertexConstraint {
                    lo: x0f,
                    hi: x0f,
                    is_delta: true,
                },
                c1,
                VertexConstraint {
                    lo: x2f,
                    hi: x2f,
                    is_delta: true,
                },
                c3,
            ]
        }
        BranchKind::Ne => {
            let x0f = if branch.phi1 == 0 { xa } else { -xa };
            [
                VertexConstraint {
                    lo: x0f,
                    hi: x0f,
                    is_delta: true,
                },
                c1,
                VertexConstraint {
                    lo: -xa,
                    hi: xa,
                    is_delta: false,
                },
                c3,
            ]
        }
        BranchKind::En => {
            let x2f = if branch.phi2 == 0 { xa } else { -xa };
            [
                VertexConstraint {
                    lo: -xa,
                    hi: xa,
                    is_delta: false,
                },
                c1,
                VertexConstraint {
                    lo: x2f,
                    hi: x2f,
                    is_delta: true,
                },
                c3,
            ]
        }
        BranchKind::Ee => [
            VertexConstraint {
                lo: -xa,
                hi: xa,
                is_delta: false,
            },
            c1,
            VertexConstraint {
                lo: -xa,
                hi: xa,
                is_delta: false,
            },
            c3,
        ],
    }
}

fn minimize_ring(
    model: &dyn GeneralizedNaModel,
    taus: [f64; 4],
    delta: f64,
    elems: usize,
    gll: &GllElement,
    branch: BranchSpec,
    xa: f64,
    q_init: &[f64],
    opts: &GeneralizedLobattoOptions,
    counts: &mut EvalCounts,
) -> (Vec<f64>, RingEval, [VertexConstraint; 4]) {
    let m_step = elems * gll.p;
    let n_tot = 4 * m_step;
    let vc = vertex_constraints(branch, xa);
    let mut lo = vec![-1e9; n_tot];
    let mut hi = vec![1e9; n_tot];
    for v in 0..4 {
        lo[v * m_step] = vc[v].lo;
        hi[v * m_step] = vc[v].hi;
    }

    let mut q = q_init.to_vec();
    for i in 0..n_tot {
        q[i] = q[i].clamp(lo[i], hi[i]);
    }
    let mut cur = eval_ring(model, taus, &q, delta, elems, gll, branch, counts);

    for _it in 0..opts.max_newton_iters {
        if !cur.valid {
            break;
        }
        let mut free = Vec::with_capacity(n_tot);
        let mut pgnorm = 0.0_f64;
        for i in 0..n_tot {
            if lo[i] == hi[i] {
                continue;
            }
            let at_lo = q[i] <= lo[i] + 1e-12 && cur.grad[i] >= 0.0;
            let at_hi = q[i] >= hi[i] - 1e-12 && cur.grad[i] <= 0.0;
            if !at_lo && !at_hi {
                free.push(i);
                pgnorm = pgnorm.max(cur.grad[i].abs());
            }
        }
        if pgnorm < opts.grad_tol || free.is_empty() {
            break;
        }
        let nf = free.len();
        let mut hff = vec![vec![0.0; nf]; nf];
        let mut gf = vec![0.0; nf];
        for a in 0..nf {
            gf[a] = cur.grad[free[a]];
            for b in 0..nf {
                hff[a][b] = cur.hess[free[a]][free[b]];
            }
        }
        let mut chol_l = cholesky_decomp(&hff);
        let mut damp = 1e-6;
        while chol_l.is_none() && damp < 1e6 {
            let mut hd = hff.clone();
            for a in 0..nf {
                hd[a][a] += damp;
            }
            chol_l = cholesky_decomp(&hd);
            damp *= 10.0;
        }
        let Some(lmat) = chol_l else {
            break;
        };
        let step = cholesky_solve(&lmat, &gf);
        let mut alpha = 1.0;
        let mut accepted = false;
        while alpha > 1e-8 {
            let mut qt = q.clone();
            for a in 0..nf {
                let idx = free[a];
                qt[idx] = (q[idx] - alpha * step[a]).clamp(lo[idx], hi[idx]);
            }
            let ev = eval_ring(model, taus, &qt, delta, elems, gll, branch, counts);
            if ev.valid && ev.s_eff <= cur.s_eff + 1e-12 {
                q = qt;
                cur = ev;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    if cur.valid {
        let mut final_pgnorm = 0.0_f64;
        for i in 0..n_tot {
            if lo[i] == hi[i] {
                continue;
            }
            let at_lo = q[i] <= lo[i] + 1e-12 && cur.grad[i] >= 0.0;
            let at_hi = q[i] >= hi[i] - 1e-12 && cur.grad[i] <= 0.0;
            if !at_lo && !at_hi {
                final_pgnorm = final_pgnorm.max(cur.grad[i].abs());
            }
        }
        if !final_pgnorm.is_finite() || final_pgnorm > 1e3 * opts.grad_tol.max(1e-9) {
            cur.valid = false;
        }
    }
    (q, cur, vc)
}

struct TauEval {
    c: f64,
    s_eff: f64,
    q: Vec<f64>,
    action_valid: bool,
}

fn eval_branch_at_tau(
    model: &dyn GeneralizedNaModel,
    beta_hbar: f64,
    tau: f64,
    delta: f64,
    xa: f64,
    elems: usize,
    gll: &GllElement,
    gl24: &crate::quad::QuadratureRule,
    branch: BranchSpec,
    q_init: &[f64],
    opts: &GeneralizedLobattoOptions,
    counts: &mut EvalCounts,
) -> TauEval {
    // At x_alpha == 0, electronic flux intervals [-xa, xa] have measure zero -> exact c = 0!
    if xa <= 1e-14 && branch.kind != BranchKind::Nn {
        return TauEval {
            c: 0.0,
            s_eff: f64::INFINITY,
            q: q_init.to_vec(),
            action_valid: false,
        };
    }

    let p = gll.p;
    let m_step = elems * p;
    let n_tot = 4 * m_step;
    let mass = model.mass();
    let hbar = model.hbar();
    let taus = [
        0.5 * tau,
        0.5 * tau,
        0.5 * (beta_hbar - tau),
        0.5 * (beta_hbar - tau),
    ];

    let (q, cur, vc) = minimize_ring(
        model, taus, delta, elems, gll, branch, xa, q_init, opts, counts,
    );
    if !cur.valid || !cur.s_eff.is_finite() {
        return TauEval {
            c: 0.0,
            s_eff: f64::INFINITY,
            q,
            action_valid: false,
        };
    }

    // Partition ring DOFs into delta-pinned, tight (non-Gaussian / finite-window / near-boundary),
    // and deep interior (eliminated analytically via Cholesky Schur complement).
    let mut lo = vec![-1e9; n_tot];
    let mut hi = vec![1e9; n_tot];
    let mut is_delta = vec![false; n_tot];
    for v in 0..4 {
        lo[v * m_step] = vc[v].lo;
        hi[v * m_step] = vc[v].hi;
        is_delta[v * m_step] = vc[v].is_delta;
    }

    let mut tight = Vec::new();
    let mut interior = Vec::new();
    for i in 0..n_tot {
        if is_delta[i] {
            continue;
        }
        let is_vert = i % m_step == 0;
        if !is_vert {
            interior.push(i);
            continue;
        }
        let has_two_sided = lo[i] > -1e8 && hi[i] < 1e8;
        if has_two_sided {
            tight.push(i);
            continue;
        }
        let sig = 1.0 / (cur.hess[i][i] / hbar).max(1e-6).sqrt();
        if (q[i] - lo[i]) < 4.5 * sig || (hi[i] - q[i]) < 4.5 * sig {
            tight.push(i);
        } else {
            interior.push(i);
        }
    }

    let ni = interior.len();
    let nt = tight.len();
    let mut hii = vec![vec![0.0; ni]; ni];
    for a in 0..ni {
        for b in 0..ni {
            hii[a][b] = cur.hess[interior[a]][interior[b]];
        }
    }
    let Some(lii) = cholesky_decomp(&hii) else {
        return TauEval {
            c: 0.0,
            s_eff: cur.s_eff,
            q,
            action_valid: true,
        };
    };

    // Regularized measure across all 4 * elems GLL elements.
    let mut log_pref = 0.0;
    let nb = p - 1;
    for s in 0..4 {
        let h_e = taus[s] / (elems as f64);
        for e in 0..elems {
            let mut h_bb = vec![vec![0.0; nb]; nb];
            let off = s * m_step + e * p;
            for i in 0..nb {
                for j in 0..nb {
                    h_bb[i][j] = cur.hess[(off + 1 + i) % n_tot][(off + 1 + j) % n_tot];
                }
            }
            let Some(lp) = element_reg_log_measure(h_e, mass, hbar, &h_bb, gll) else {
                return TauEval {
                    c: 0.0,
                    s_eff: cur.s_eff,
                    q,
                    action_valid: true,
                };
            };
            log_pref += lp;
        }
    }
    let log_int = 0.5 * (ni as f64) * (2.0 * PI * hbar).ln() - 0.5 * cholesky_logdet(&lii);

    let mut stt = vec![vec![0.0; nt]; nt];
    let mut gt = vec![0.0; nt];
    if nt > 0 {
        let mut hit = vec![vec![0.0; ni]; nt];
        for a in 0..nt {
            for b in 0..ni {
                hit[a][b] = cur.hess[interior[b]][tight[a]];
            }
        }
        let inv_hit: Vec<Vec<f64>> = hit.iter().map(|col| cholesky_solve(&lii, col)).collect();
        for a in 0..nt {
            gt[a] = cur.grad[tight[a]];
            for b in 0..nt {
                let mut s = cur.hess[tight[a]][tight[b]];
                for k in 0..ni {
                    s -= hit[a][k] * inv_hit[b][k];
                }
                stt[a][b] = s;
            }
        }
    }

    // Tight integral I0 and 1st/2nd moments for Appendix C boundary-pinned flux corrections.
    let i0: f64;
    let mut mean_u = vec![0.0; nt];
    let mut mean_u2 = vec![0.0; nt];
    let mut mean_u0u1 = 0.0_f64;
    if nt == 0 {
        i0 = 1.0;
    } else if nt == 1 {
        let idx = tight[0];
        let a = lo[idx] - q[idx];
        let b = hi[idx] - q[idx];
        let prec = stt[0][0] / hbar;
        let g0 = gt[0] / hbar;
        if prec > 1e-12 && b > a {
            let mu = -g0 / prec;
            let sig = 1.0 / prec.sqrt();
            let center = mu.clamp(a, b);
            let slope = prec * (center - mu).abs();
            let span = if slope > 1e-12 {
                (8.0 * sig).min(36.0 / slope)
            } else {
                8.0 * sig
            };
            let u_lo = a.max(center - span);
            let u_hi = b.min(center + span);
            if u_hi > u_lo {
                let mid = 0.5 * (u_lo + u_hi);
                let half = 0.5 * (u_hi - u_lo);
                let (mut s0, mut s1, mut s2) = (0.0, 0.0, 0.0);
                for k in 0..gl24.nodes.len() {
                    let u = mid + half * gl24.nodes[k];
                    let w = half * gl24.weights[k];
                    let expo = -(g0 * u + 0.5 * prec * u * u);
                    if expo > -700.0 && expo < 700.0 {
                        let v = w * expo.exp();
                        s0 += v;
                        s1 += v * u;
                        s2 += v * u * u;
                    }
                }
                i0 = s0;
                if s0 > 0.0 {
                    mean_u[0] = s1 / s0;
                    mean_u2[0] = s2 / s0;
                }
            } else {
                i0 = 0.0;
            }
        } else {
            i0 = 0.0;
        }
    } else if nt == 2 {
        let i_a = tight[0];
        let i_b = tight[1];
        let a0 = lo[i_a] - q[i_a];
        let b0 = hi[i_a] - q[i_a];
        let a1 = lo[i_b] - q[i_b];
        let b1 = hi[i_b] - q[i_b];
        let s00 = stt[0][0] / hbar;
        let s01 = stt[0][1] / hbar;
        let s11 = stt[1][1] / hbar;
        let g0 = gt[0] / hbar;
        let g1 = gt[1] / hbar;
        let det = s00 * s11 - s01 * s01;
        if det > 1e-14 && s11 > 1e-14 && b0 > a0 && b1 > a1 {
            let a_marg = det / s11;
            let sig0 = 1.0 / a_marg.sqrt();
            let sig1 = 1.0 / s11.sqrt();
            let mu0 = -(s11 * g0 - s01 * g1) / det;
            let center0 = mu0.clamp(a0, b0);
            let slope0 = a_marg * (center0 - mu0).abs();
            let span0 = if slope0 > 1e-12 {
                (8.0 * sig0).min(36.0 / slope0)
            } else {
                8.0 * sig0
            };
            let u0_lo = a0.max(center0 - span0);
            let u0_hi = b0.min(center0 + span0);
            let (mut s0, mut su0, mut su0sq, mut su1, mut su1sq, mut su0u1) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            if u0_hi > u0_lo {
                let mid0 = 0.5 * (u0_lo + u0_hi);
                let half0 = 0.5 * (u0_hi - u0_lo);
                for k0 in 0..gl24.nodes.len() {
                    let u0 = mid0 + half0 * gl24.nodes[k0];
                    let w0 = half0 * gl24.weights[k0];
                    let mu1 = -(g1 + s01 * u0) / s11;
                    let c1 = mu1.clamp(a1, b1);
                    let slope1 = s11 * (c1 - mu1).abs();
                    let span1 = if slope1 > 1e-12 {
                        (8.0 * sig1).min(36.0 / slope1)
                    } else {
                        8.0 * sig1
                    };
                    let u1_lo = a1.max(c1 - span1);
                    let u1_hi = b1.min(c1 + span1);
                    if !(u1_hi > u1_lo) {
                        continue;
                    }
                    let peak_exp = -(g0 * u0
                        + g1 * c1
                        + 0.5 * (s00 * u0 * u0 + 2.0 * s01 * u0 * c1 + s11 * c1 * c1));
                    if !(peak_exp > -700.0 && peak_exp < 700.0) {
                        continue;
                    }
                    let w0_peak = w0 * peak_exp.exp();
                    let mid1 = 0.5 * (u1_lo + u1_hi);
                    let half1 = 0.5 * (u1_hi - u1_lo);
                    let (mut j0, mut j1, mut j2) = (0.0, 0.0, 0.0);
                    for k1 in 0..gl24.nodes.len() {
                        let u1 = mid1 + half1 * gl24.nodes[k1];
                        let w1 = half1 * gl24.weights[k1];
                        let rel_exp = -0.5 * s11 * (u1 - c1) * (u1 + c1 - 2.0 * mu1);
                        if rel_exp > -700.0 {
                            let v = w1 * rel_exp.exp();
                            j0 += v;
                            j1 += v * u1;
                            j2 += v * u1 * u1;
                        }
                    }
                    let dj0 = w0_peak * j0;
                    let dj1 = w0_peak * j1;
                    let dj2 = w0_peak * j2;
                    s0 += dj0;
                    su0 += dj0 * u0;
                    su0sq += dj0 * u0 * u0;
                    su1 += dj1;
                    su1sq += dj2;
                    su0u1 += dj1 * u0;
                }
            }
            i0 = s0;
            if s0 > 0.0 {
                mean_u[0] = su0 / s0;
                mean_u2[0] = su0sq / s0;
                mean_u[1] = su1 / s0;
                mean_u2[1] = su1sq / s0;
                mean_u0u1 = su0u1 / s0;
            }
        } else {
            i0 = 0.0;
        }
    } else if nt == 3 {
        // Rare 3D tight case: nested GL12 + analytic inner Gaussian.
        if let Ok(gl12) = gauss_legendre_rule(12) {
            let (i_a, i_b, i_c) = (tight[0], tight[1], tight[2]);
            let (a0, b0) = (lo[i_a] - q[i_a], hi[i_a] - q[i_a]);
            let (a1, b1) = (lo[i_b] - q[i_b], hi[i_b] - q[i_b]);
            let (a2, b2) = (lo[i_c] - q[i_c], hi[i_c] - q[i_c]);
            let sig0 = 1.0 / (stt[0][0] / hbar).max(1e-6).sqrt();
            let sig1 = 1.0 / (stt[1][1] / hbar).max(1e-6).sqrt();
            let (u0_lo, u0_hi) = (a0.max(-8.0 * sig0), b0.min(8.0 * sig0));
            let (u1_lo, u1_hi) = (a1.max(-8.0 * sig1), b1.min(8.0 * sig1));
            let s22 = stt[2][2] / hbar;
            let mut sum = 0.0;
            if u0_hi > u0_lo && u1_hi > u1_lo && s22 > 1e-12 {
                let (m0, h0) = (0.5 * (u0_lo + u0_hi), 0.5 * (u0_hi - u0_lo));
                let (m1, h1) = (0.5 * (u1_lo + u1_hi), 0.5 * (u1_hi - u1_lo));
                for k0 in 0..12 {
                    let u0 = m0 + h0 * gl12.nodes[k0];
                    let w0 = h0 * gl12.weights[k0];
                    for k1 in 0..12 {
                        let u1 = m1 + h1 * gl12.nodes[k1];
                        let w1 = h1 * gl12.weights[k1];
                        let b2eff = (gt[2] + stt[0][2] * u0 + stt[1][2] * u1) / hbar;
                        let mu2 = -b2eff / s22;
                        let exp01 = -(gt[0] * u0
                            + gt[1] * u1
                            + 0.5
                                * (stt[0][0] * u0 * u0
                                    + 2.0 * stt[0][1] * u0 * u1
                                    + stt[1][1] * u1 * u1))
                            / hbar
                            + 0.5 * s22 * mu2 * mu2;
                        if exp01 > -700.0 {
                            sum += w0 * w1 * exp01.exp() * gauss_int_1d(a2, b2, mu2, s22);
                        }
                    }
                }
            }
            i0 = sum;
        } else {
            i0 = 0.0;
        }
    } else if nt == 4 {
        // Rare 4D tight case (Ee with all 4 vertices near boundaries): nested GL8 + analytic 4th Gaussian.
        if let Ok(gl8) = gauss_legendre_rule(8) {
            let (i_a, i_b, i_c, i_d) = (tight[0], tight[1], tight[2], tight[3]);
            let (a0, b0) = (lo[i_a] - q[i_a], hi[i_a] - q[i_a]);
            let (a1, b1) = (lo[i_b] - q[i_b], hi[i_b] - q[i_b]);
            let (a2, b2) = (lo[i_c] - q[i_c], hi[i_c] - q[i_c]);
            let (a3, b3) = (lo[i_d] - q[i_d], hi[i_d] - q[i_d]);
            let sig0 = 1.0 / (stt[0][0] / hbar).max(1e-6).sqrt();
            let sig1 = 1.0 / (stt[1][1] / hbar).max(1e-6).sqrt();
            let sig2 = 1.0 / (stt[2][2] / hbar).max(1e-6).sqrt();
            let (u0_lo, u0_hi) = (a0.max(-7.0 * sig0), b0.min(7.0 * sig0));
            let (u1_lo, u1_hi) = (a1.max(-7.0 * sig1), b1.min(7.0 * sig1));
            let (u2_lo, u2_hi) = (a2.max(-7.0 * sig2), b2.min(7.0 * sig2));
            let s33 = stt[3][3] / hbar;
            let mut sum = 0.0;
            if u0_hi > u0_lo && u1_hi > u1_lo && u2_hi > u2_lo && s33 > 1e-12 {
                let (m0, h0) = (0.5 * (u0_lo + u0_hi), 0.5 * (u0_hi - u0_lo));
                let (m1, h1) = (0.5 * (u1_lo + u1_hi), 0.5 * (u1_hi - u1_lo));
                let (m2, h2) = (0.5 * (u2_lo + u2_hi), 0.5 * (u2_hi - u2_lo));
                for k0 in 0..8 {
                    let u0 = m0 + h0 * gl8.nodes[k0];
                    let w0 = h0 * gl8.weights[k0];
                    for k1 in 0..8 {
                        let u1 = m1 + h1 * gl8.nodes[k1];
                        let w1 = h1 * gl8.weights[k1];
                        for k2 in 0..8 {
                            let u2 = m2 + h2 * gl8.nodes[k2];
                            let w2 = h2 * gl8.weights[k2];
                            let b3eff =
                                (gt[3] + stt[0][3] * u0 + stt[1][3] * u1 + stt[2][3] * u2) / hbar;
                            let mu3 = -b3eff / s33;
                            let q012 = gt[0] * u0
                                + gt[1] * u1
                                + gt[2] * u2
                                + 0.5
                                    * (stt[0][0] * u0 * u0
                                        + stt[1][1] * u1 * u1
                                        + stt[2][2] * u2 * u2
                                        + 2.0 * stt[0][1] * u0 * u1
                                        + 2.0 * stt[0][2] * u0 * u2
                                        + 2.0 * stt[1][2] * u1 * u2);
                            let exp012 = -q012 / hbar + 0.5 * s33 * mu3 * mu3;
                            if exp012 > -700.0 {
                                sum += w0 * w1 * w2 * exp012.exp() * gauss_int_1d(a3, b3, mu3, s33);
                            }
                        }
                    }
                }
            }
            i0 = sum;
        } else {
            i0 = 0.0;
        }
    } else {
        i0 = 0.0;
    }

    if !(i0 > 0.0) || !i0.is_finite() {
        return TauEval {
            c: 0.0,
            s_eff: cur.s_eff,
            q,
            action_valid: true,
        };
    }

    let panel_boundary_grads = |s: usize, a: usize, b: usize| -> (f64, f64) {
        let pe = &cur.panels[s];
        let kab = pe.k_mat[a][b];
        if !kab.is_finite() || kab.abs() < 1e-300 {
            return (f64::NAN, f64::NAN);
        }
        let last = pe.g_kin.len() - 1;
        let d0 = pe.g_kin[0] - hbar * pe.dk[0][a][b] / kab;
        let dp = pe.g_kin[last] - hbar * pe.dk[last][a][b] / kab;
        (d0, dp)
    };

    let flux_pref = match branch.kind {
        BranchKind::Ee => cur.sign * (delta / hbar) * (delta / hbar),
        BranchKind::Ne => {
            let (d0, _) = panel_boundary_grads(0, branch.phi1, branch.kap1);
            let (_, d3) = panel_boundary_grads(3, branch.kap2, branch.phi1);
            -cur.sign * (delta / hbar) * ((d0 - d3) / (2.0 * mass))
        }
        BranchKind::En => {
            let (_, d1) = panel_boundary_grads(1, branch.kap1, branch.phi2);
            let (d2, _) = panel_boundary_grads(2, branch.phi2, branch.kap2);
            -cur.sign * (delta / hbar) * ((d1 - d2) / (2.0 * mass))
        }
        BranchKind::Nn => {
            let (ds0_0, _) = panel_boundary_grads(0, branch.phi1, branch.kap1);
            let (_, ds1_p) = panel_boundary_grads(1, branch.kap1, branch.phi2);
            let (ds2_0, _) = panel_boundary_grads(2, branch.phi2, branch.kap2);
            let (_, ds3_p) = panel_boundary_grads(3, branch.kap2, branch.phi1);

            // Exact Appendix C Eq. (C7)-(C11) half-ring cross-second-derivatives and dg/dx.
            let half_ring = |start_panel: usize| -> Option<(f64, f64, f64, usize)> {
                let va = (start_panel * m_step) % n_tot;
                let vmid = ((start_panel + 1) * m_step) % n_tot;
                let vb = ((start_panel + 2) * m_step) % n_tot;
                let mid_is_tight = tight.contains(&vmid);
                let mut mn = Vec::with_capacity(2 * m_step);
                for k in 1..m_step {
                    mn.push((start_panel * m_step + k) % n_tot);
                }
                if !mid_is_tight {
                    mn.push(vmid);
                }
                for k in 1..m_step {
                    mn.push(((start_panel + 1) * m_step + k) % n_tot);
                }
                let nm = mn.len();
                let mut hmm = vec![vec![0.0; nm]; nm];
                for i in 0..nm {
                    for j in 0..nm {
                        hmm[i][j] = cur.hess[mn[i]][mn[j]];
                    }
                }
                let lmm = cholesky_decomp(&hmm)?;
                let mut ha = vec![0.0; nm];
                let mut hb = vec![0.0; nm];
                for i in 0..nm {
                    ha[i] = cur.hess[mn[i]][va];
                    hb[i] = cur.hess[mn[i]][vb];
                }
                let inv_ha = cholesky_solve(&lmm, &ha);
                let inv_hb = cholesky_solve(&lmm, &hb);
                let mut d2s = cur.hess[va][vb];
                for i in 0..nm {
                    d2s -= ha[i] * inv_hb[i];
                }
                let mut dg_a = if mid_is_tight {
                    cur.hess[vmid][va]
                } else {
                    0.0
                };
                let mut dg_b = if mid_is_tight {
                    cur.hess[vmid][vb]
                } else {
                    0.0
                };
                if mid_is_tight {
                    for i in 0..nm {
                        dg_a -= cur.hess[vmid][mn[i]] * inv_ha[i];
                        dg_b -= cur.hess[vmid][mn[i]] * inv_hb[i];
                    }
                }
                Some((d2s, dg_a, dg_b, vmid))
            };

            let (Some((d2s_01, dg01_0, dg01_2, vm1)), Some((d2s_23, dg23_2, dg23_0, vm3))) =
                (half_ring(0), half_ring(2))
            else {
                return TauEval {
                    c: 0.0,
                    s_eff: cur.s_eff,
                    q,
                    action_valid: true,
                };
            };
            let (mut eu1, mut eu1sq, mut eu3, mut eu3sq, mut eu1u3) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut idx1, mut idx3) = (None, None);
            for k in 0..nt {
                if tight[k] == vm1 {
                    eu1 = mean_u[k];
                    eu1sq = mean_u2[k];
                    idx1 = Some(k);
                }
                if tight[k] == vm3 {
                    eu3 = mean_u[k];
                    eu3sq = mean_u2[k];
                    idx3 = Some(k);
                }
            }
            if nt == 2 && idx1.is_some() && idx3.is_some() {
                eu1u3 = mean_u0u1;
            }
            let d0 = ds0_0 - ds3_p;
            let d2 = ds1_p - ds2_0;
            let vel_exp = d0 * d2
                + d0 * (dg01_2 * eu1 - dg23_2 * eu3)
                + d2 * (dg01_0 * eu1 - dg23_0 * eu3)
                + dg01_0 * dg01_2 * eu1sq
                + dg23_0 * dg23_2 * eu3sq
                - (dg01_0 * dg23_2 + dg23_0 * dg01_2) * eu1u3;
            (vel_exp - hbar * (d2s_01 + d2s_23)) / (4.0 * mass * mass)
        }
    };

    let allow_neg = matches!(branch.kind, BranchKind::Ne | BranchKind::En)
        && (branch.kap1, branch.kap2) == (1, 0);
    if !flux_pref.is_finite() || flux_pref == 0.0 || (!allow_neg && !(flux_pref > 0.0)) {
        return TauEval {
            c: 0.0,
            s_eff: cur.s_eff,
            q,
            action_valid: true,
        };
    }

    let log_abs_c = -cur.s_eff / hbar + log_pref + log_int + i0.ln() + flux_pref.abs().ln();
    TauEval {
        c: flux_pref.signum() * log_abs_c.exp(),
        s_eff: cur.s_eff,
        q,
        action_valid: true,
    }
}

fn build_seed_q(v_pos: [f64; 4], elems: usize, gll: &GllElement) -> Vec<f64> {
    let p = gll.p;
    let m_step = elems * p;
    let n_tot = 4 * m_step;
    let mut q = vec![0.0; n_tot];
    for s in 0..4 {
        let a = v_pos[s];
        let b = v_pos[(s + 1) % 4];
        for e in 0..elems {
            for k in 0..p {
                let frac = ((e as f64) + 0.5 * (gll.x[k] + 1.0)) / (elems as f64);
                q[s * m_step + e * p + k] = a + frac * (b - a);
            }
        }
    }
    q
}

fn eval_branch_rate(
    model: &dyn GeneralizedNaModel,
    beta_hbar: f64,
    delta: f64,
    xa: f64,
    elems: usize,
    gll: &GllElement,
    gl24: &crate::quad::QuadratureRule,
    branch: BranchSpec,
    opts: &GeneralizedLobattoOptions,
    counts: &mut EvalCounts,
) -> (f64, f64) {
    if xa <= 1e-14 && branch.kind != BranchKind::Nn {
        return (0.0, 0.0);
    }
    let vc = vertex_constraints(branch, xa);
    let xr = model.x_reactant_guess();
    let xp = model.x_product_guess();

    // Candidate 1: vertices in reactant/product wells (clamped to bounds) — catches adiabatic mixing!
    let vp_well = [
        0.0_f64.clamp(vc[0].lo, vc[0].hi),
        xr.clamp(vc[1].lo, vc[1].hi),
        0.0_f64.clamp(vc[2].lo, vc[2].hi),
        xp.clamp(vc[3].lo, vc[3].hi),
    ];
    let q_well = build_seed_q(vp_well, elems, gll);

    // Candidate 2 (only needed for mismatched electronic states kap1==1 or kap2==0):
    // pin mismatched vertex at its boundary to avoid starting deep in the forbidden diabatic well.
    let mut seeds = vec![q_well];
    if branch.kap1 == 1 || branch.kap2 == 0 {
        let vp_pin = [
            0.0_f64.clamp(vc[0].lo, vc[0].hi),
            (if branch.kap1 == 0 { xr } else { -xa }).clamp(vc[1].lo, vc[1].hi),
            0.0_f64.clamp(vc[2].lo, vc[2].hi),
            (if branch.kap2 == 1 { xp } else { xa }).clamp(vc[3].lo, vc[3].hi),
        ];
        seeds.push(build_seed_q(vp_pin, elems, gll));
    }

    let is_sym_tau = model.is_symmetric()
        && ((branch.kind == BranchKind::Ee && branch.kap1 + branch.kap2 == 1)
            || (branch.kind == BranchKind::Nn
                && branch.phi1 + branch.phi2 == 1
                && branch.kap1 + branch.kap2 == 1));

    // Pick best initial seed at tau = beta_hbar / 2.
    let mut best_seed = seeds[0].clone();
    if seeds.len() > 1 {
        let e_a = eval_branch_at_tau(
            model,
            beta_hbar,
            0.5 * beta_hbar,
            delta,
            xa,
            elems,
            gll,
            gl24,
            branch,
            &seeds[0],
            opts,
            counts,
        );
        let e_b = eval_branch_at_tau(
            model,
            beta_hbar,
            0.5 * beta_hbar,
            delta,
            xa,
            elems,
            gll,
            gl24,
            branch,
            &seeds[1],
            opts,
            counts,
        );
        best_seed = match (e_a.action_valid, e_b.action_valid) {
            (true, true) => {
                if e_b.s_eff < e_a.s_eff {
                    e_b.q
                } else {
                    e_a.q
                }
            }
            (false, true) => e_b.q,
            _ => e_a.q,
        };
    }

    let max_score = |e: &TauEval| -> f64 {
        if e.action_valid && e.s_eff.is_finite() {
            e.s_eff
        } else {
            f64::NEG_INFINITY
        }
    };

    let (tau_star, mid) = if is_sym_tau {
        let ts = 0.5 * beta_hbar;
        let ev = eval_branch_at_tau(
            model, beta_hbar, ts, delta, xa, elems, gll, gl24, branch, &best_seed, opts, counts,
        );
        (ts, ev)
    } else {
        // Golden-section search maximizing S_eff(tau) on [0.12*B, 0.88*B].
        let mut a = 0.12 * beta_hbar;
        let mut b = 0.88 * beta_hbar;
        let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
        let mut c1 = b - gr * (b - a);
        let mut c2 = a + gr * (b - a);
        let mut e1 = eval_branch_at_tau(
            model, beta_hbar, c1, delta, xa, elems, gll, gl24, branch, &best_seed, opts, counts,
        );
        let mut e2 = eval_branch_at_tau(
            model, beta_hbar, c2, delta, xa, elems, gll, gl24, branch, &best_seed, opts, counts,
        );
        for _ in 0..20 {
            if max_score(&e1) > max_score(&e2) {
                b = c2;
                c2 = c1;
                e2 = e1;
                c1 = b - gr * (b - a);
                e1 = eval_branch_at_tau(
                    model, beta_hbar, c1, delta, xa, elems, gll, gl24, branch, &e2.q, opts, counts,
                );
            } else {
                a = c1;
                c1 = c2;
                e1 = e2;
                c2 = a + gr * (b - a);
                e2 = eval_branch_at_tau(
                    model, beta_hbar, c2, delta, xa, elems, gll, gl24, branch, &e1.q, opts, counts,
                );
            }
            if b - a < 2e-4 * beta_hbar {
                break;
            }
        }
        let ts = 0.5 * (a + b);
        let seed_mid = if max_score(&e1) >= max_score(&e2) {
            &e1.q
        } else {
            &e2.q
        };
        let ev = eval_branch_at_tau(
            model, beta_hbar, ts, delta, xa, elems, gll, gl24, branch, seed_mid, opts, counts,
        );
        (ts, ev)
    };

    if !mid.action_valid || mid.c == 0.0 || !mid.c.is_finite() {
        return (0.0, 0.0);
    }

    let dt = (5e-4 * beta_hbar).min(3e-3);
    let ep = eval_branch_at_tau(
        model,
        beta_hbar,
        tau_star + dt,
        delta,
        xa,
        elems,
        gll,
        gl24,
        branch,
        &mid.q,
        opts,
        counts,
    );
    let em = eval_branch_at_tau(
        model,
        beta_hbar,
        tau_star - dt,
        delta,
        xa,
        elems,
        gll,
        gl24,
        branch,
        &mid.q,
        opts,
        counts,
    );
    if !ep.action_valid || !em.action_valid {
        return (0.0, 0.0);
    }
    let neg_d2s = -(ep.s_eff - 2.0 * mid.s_eff + em.s_eff) / (dt * dt);
    if !(neg_d2s > 1e-8) || !neg_d2s.is_finite() {
        return (0.0, 0.0);
    }
    let k_val = (2.0 * PI * model.hbar() / neg_d2s).sqrt() * mid.c;
    (k_val, mid.c)
}

#[derive(Clone, Copy)]
struct XaEval {
    xa: f64,
    c_tot: f64,
    k_tot: f64,
    k_nn: f64,
    k_ne_en: f64,
    k_ee: f64,
}

fn eval_total_at_xa(
    model: &dyn GeneralizedNaModel,
    beta_hbar: f64,
    delta: f64,
    xa: f64,
    elems: usize,
    gll: &GllElement,
    gl24: &crate::quad::QuadratureRule,
    branches: &[BranchSpec],
    opts: &GeneralizedLobattoOptions,
    counts: &mut EvalCounts,
) -> XaEval {
    let (mut c_tot, mut k_nn, mut k_ne, mut k_ee) = (0.0, 0.0, 0.0, 0.0);
    for &br in branches {
        let (k, c) = eval_branch_rate(
            model, beta_hbar, delta, xa, elems, gll, gl24, br, opts, counts,
        );
        c_tot += br.mult * c;
        match br.kind {
            BranchKind::Nn => k_nn += br.mult * k,
            BranchKind::Ne | BranchKind::En => k_ne += br.mult * k,
            BranchKind::Ee => k_ee += br.mult * k,
        }
    }
    XaEval {
        xa,
        c_tot,
        k_tot: k_nn + k_ne + k_ee,
        k_nn,
        k_ne_en: k_ne,
        k_ee,
    }
}

/// Evaluate the four-panel Gauss--Lobatto spectral-element generalized nonadiabatic
/// instanton rate `k_NA Z_R`, variationally optimizing the dividing-surface parameter
/// `x_alpha >= 0` to minimize `c(0; x_alpha)` (Zarotiadis et al. 2025, Sec. VI).
pub fn lobatto_generalized_na_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    opts: &GeneralizedLobattoOptions,
) -> Result<GeneralizedNaRate, SiError> {
    if !(beta > 0.0) || !(delta > 0.0) {
        return Err(SiError::runtime("beta and delta must be positive"));
    }
    if opts.elems_per_panel == 0 || opts.degree == 0 {
        return Err(SiError::runtime("elems_per_panel and degree must be >= 1"));
    }
    let gll = build_gll_element(opts.degree)?;
    let gl24 = gauss_legendre_rule(24)?;
    let beta_hbar = beta * model.hbar();
    let branches = build_branches(opts.use_symmetry && model.is_symmetric());
    let mut counts = EvalCounts {
        pot_evals: 0,
        hess_evals: 0,
    };

    let grid = if opts.xa_grid.is_empty() {
        vec![0.0]
    } else {
        opts.xa_grid.clone()
    };

    let mut best_idx = 0usize;
    let mut grid_evals: Vec<XaEval> = Vec::with_capacity(grid.len());
    for (idx, &xa) in grid.iter().enumerate() {
        let ev = eval_total_at_xa(
            model,
            beta_hbar,
            delta,
            xa,
            opts.elems_per_panel,
            &gll,
            &gl24,
            &branches,
            opts,
            &mut counts,
        );
        if ev.c_tot > 0.0
            && ev.c_tot.is_finite()
            && (grid_evals.is_empty()
                || !(grid_evals[best_idx].c_tot > 0.0)
                || ev.c_tot < grid_evals[best_idx].c_tot)
        {
            best_idx = idx;
        }
        grid_evals.push(ev);
    }

    let mut best = grid_evals[best_idx];

    let c_score = |r: &XaEval| -> f64 {
        if r.c_tot > 0.0 && r.c_tot.is_finite() {
            r.c_tot
        } else {
            f64::INFINITY
        }
    };

    if opts.refine_xa && grid.len() >= 2 {
        let lo_bound = if best_idx == 0 {
            0.0
        } else {
            grid[best_idx - 1]
        };
        let hi_bound = if best_idx + 1 < grid.len() {
            grid[best_idx + 1]
        } else {
            grid[best_idx] + 0.25
        };
        // Only refine if best is not already strictly at 0 with monotone increase right away.
        let skip_refine = best_idx == 0
            && grid.len() >= 2
            && grid_evals[0].c_tot > 0.0
            && grid_evals[1].c_tot > 1.005 * grid_evals[0].c_tot;
        if !skip_refine && hi_bound > lo_bound + 1e-4 {
            let mut a = lo_bound;
            let mut b = hi_bound;
            let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
            let mut x1 = b - gr * (b - a);
            let mut x2 = a + gr * (b - a);
            let mut r1 = eval_total_at_xa(
                model,
                beta_hbar,
                delta,
                x1,
                opts.elems_per_panel,
                &gll,
                &gl24,
                &branches,
                opts,
                &mut counts,
            );
            let mut r2 = eval_total_at_xa(
                model,
                beta_hbar,
                delta,
                x2,
                opts.elems_per_panel,
                &gll,
                &gl24,
                &branches,
                opts,
                &mut counts,
            );
            for _ in 0..10 {
                if c_score(&r1) < c_score(&r2) {
                    b = x2;
                    x2 = x1;
                    r2 = r1;
                    x1 = b - gr * (b - a);
                    r1 = eval_total_at_xa(
                        model,
                        beta_hbar,
                        delta,
                        x1,
                        opts.elems_per_panel,
                        &gll,
                        &gl24,
                        &branches,
                        opts,
                        &mut counts,
                    );
                } else {
                    a = x1;
                    x1 = x2;
                    r1 = r2;
                    x2 = a + gr * (b - a);
                    r2 = eval_total_at_xa(
                        model,
                        beta_hbar,
                        delta,
                        x2,
                        opts.elems_per_panel,
                        &gll,
                        &gl24,
                        &branches,
                        opts,
                        &mut counts,
                    );
                }
                if b - a < 5e-3 {
                    break;
                }
            }
            for cand in [r1, r2] {
                if cand.c_tot > 0.0
                    && cand.c_tot.is_finite()
                    && (!(best.c_tot > 0.0) || cand.c_tot < best.c_tot)
                {
                    best = cand;
                }
            }
        }
    }

    let denom = best.k_tot.max(1e-300);
    Ok(GeneralizedNaRate {
        rate_zr: best.k_tot,
        c0_total: best.c_tot,
        x_alpha_star: best.xa,
        rate_nn: best.k_nn,
        rate_ne_en: best.k_ne_en,
        rate_ee: best.k_ee,
        frac_nn: best.k_nn / denom,
        frac_ne_en: best.k_ne_en / denom,
        frac_ee: best.k_ee / denom,
        pot_evals: counts.pot_evals,
        hess_evals: counts.hess_evals,
        quad_nodes_per_instanton: 4 * opts.elems_per_panel * opts.degree,
    })
}

/// Evaluate the primitive `n_beads`-bead generalized nonadiabatic ring-polymer instanton
/// rate (`degree = 1, elems_per_panel = n_beads / 4`) at a given or variationally optimized
/// `x_alpha`.
pub fn rpi_generalized_na_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    n_beads: usize,
    xa_fixed: Option<f64>,
) -> Result<GeneralizedNaRate, SiError> {
    if n_beads < 8 || n_beads % 4 != 0 {
        return Err(SiError::runtime("n_beads must be a multiple of 4 and >= 8"));
    }
    let opts = match xa_fixed {
        Some(xa) => GeneralizedLobattoOptions {
            elems_per_panel: n_beads / 4,
            degree: 1,
            xa_grid: vec![xa],
            refine_xa: false,
            use_symmetry: true,
            max_newton_iters: 40,
            grad_tol: 1e-9,
        },
        None => GeneralizedLobattoOptions {
            elems_per_panel: n_beads / 4,
            degree: 1,
            xa_grid: vec![0.0, 0.03, 0.15, 0.30, 0.55, 0.80],
            refine_xa: false,
            use_symmetry: true,
            max_newton_iters: 40,
            grad_tol: 1e-9,
        },
    };
    lobatto_generalized_na_rate(model, beta, delta, &opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat_exp_2x2_derivatives_match_finite_difference() {
        let m = ZarotiadisDoubleHarmonic::paper_default();
        let alpha = 0.35;
        let delta = 0.75;
        let h = 1e-6;
        let h2 = 1e-4;
        for &x in &[-2.1, -0.3, 0.0, 0.45, 2.3] {
            let c = mat_exp_2x2_jet(&m, alpha, x, delta);
            let p = mat_exp_2x2_jet(&m, alpha, x + h, delta);
            let q = mat_exp_2x2_jet(&m, alpha, x - h, delta);
            let p2 = mat_exp_2x2_jet(&m, alpha, x + h2, delta);
            let q2 = mat_exp_2x2_jet(&m, alpha, x - h2, delta);
            let full_m = |j: &MatExp2x2Jet| -> [[f64; 2]; 2] {
                let s = (j.scale - c.scale).exp();
                [
                    [s * j.m[0][0], s * j.m[0][1]],
                    [s * j.m[1][0], s * j.m[1][1]],
                ]
            };
            let full_dm = |j: &MatExp2x2Jet| -> [[f64; 2]; 2] {
                let s = (j.scale - c.scale).exp();
                [
                    [s * j.dm[0][0], s * j.dm[0][1]],
                    [s * j.dm[1][0], s * j.dm[1][1]],
                ]
            };
            let fp = full_m(&p);
            let fq = full_m(&q);
            let fc = full_m(&c);
            let fp2 = full_m(&p2);
            let fq2 = full_m(&q2);
            let dmp = full_dm(&p);
            let dmq = full_dm(&q);
            for a in 0..2 {
                for b in 0..2 {
                    let fd1 = (fp[a][b] - fq[a][b]) / (2.0 * h);
                    let fd2_dm = (dmp[a][b] - dmq[a][b]) / (2.0 * h);
                    let fd2_m = (fp2[a][b] - 2.0 * fc[a][b] + fq2[a][b]) / (h2 * h2);
                    assert!(
                        (c.dm[a][b] - fd1).abs() < 1e-8 * (1.0 + fd1.abs()),
                        "dM mismatch at x={x} ({a},{b}): {} vs {fd1}",
                        c.dm[a][b]
                    );
                    assert!(
                        (c.d2m[a][b] - fd2_dm).abs() < 1e-8 * (1.0 + fd2_dm.abs()),
                        "d2M (from dM FD) mismatch at x={x} ({a},{b}): {} vs {fd2_dm}",
                        c.d2m[a][b]
                    );
                    assert!(
                        (c.d2m[a][b] - fd2_m).abs() < 1e-6 * (1.0 + fd2_m.abs()),
                        "d2M (from M FD) mismatch at x={x} ({a},{b}): {} vs {fd2_m}",
                        c.d2m[a][b]
                    );
                }
            }
        }
    }

    #[test]
    fn regularized_four_panel_harmonic_partition_function_is_exact() {
        let m = ZarotiadisDoubleHarmonic::paper_default();
        let gll = build_gll_element(6).unwrap();
        let elems = 1usize;
        let p = gll.p;
        let n_tot = 4 * elems * p;
        let q = vec![-3.99999; n_tot];
        let br = BranchSpec {
            kind: BranchKind::Nn,
            phi1: 0,
            kap1: 0,
            phi2: 0,
            kap2: 0,
            mult: 1.0,
        };
        let mut cnt = EvalCounts {
            pot_evals: 0,
            hess_evals: 0,
        };
        let ev = eval_ring(&m, [1.5; 4], &q, 0.0, elems, &gll, br, &mut cnt);
        let l = cholesky_decomp(&ev.hess).unwrap();
        let mut log_pref = 0.0;
        for s in 0..4 {
            let mut h_bb = vec![vec![0.0; p - 1]; p - 1];
            for i in 0..(p - 1) {
                for j in 0..(p - 1) {
                    h_bb[i][j] = ev.hess[s * p + 1 + i][s * p + 1 + j];
                }
            }
            log_pref += element_reg_log_measure(1.5, m.mass, m.hbar, &h_bb, &gll).unwrap();
        }
        let z_num =
            (log_pref + 0.5 * (n_tot as f64) * (2.0 * PI).ln() - 0.5 * cholesky_logdet(&l)).exp();
        let z_exact = 1.0 / (2.0 * (0.5 * m.beta).sinh());
        assert!(
            (z_num / z_exact - 1.0).abs() < 1e-9,
            "Z_HO={z_num:.12} vs exact={z_exact:.12}"
        );
    }

    #[test]
    fn exact_two_channel_scattering_matches_zarotiadis_table1() {
        let m = ZarotiadisDoubleHarmonic::paper_default();
        let opts = ExactScatteringOptions::default();
        for &(delta, expected) in &[(1e-4, 1.95e-22), (0.25, 1.25e-15), (3.0, 1.12e-11)] {
            let rate = exact_two_channel_scattering_rate(&m, delta, &opts).unwrap();
            let ratio = rate / expected;
            assert!(
                (ratio - 1.0).abs() < 0.03,
                "Delta={delta}: QM rate={rate:.4e} vs Table I {expected:.2e} (ratio={ratio:.4})"
            );
        }
    }

    #[test]
    fn lobatto_generalized_na_matches_zarotiadis_table1_across_regimes() {
        let m = ZarotiadisDoubleHarmonic::paper_default();
        let opts = GeneralizedLobattoOptions::default(); // 2 elems/panel, degree 5 (40 nodes)
        for &(delta, pub_k, max_rel) in &[
            (1e-4, 1.77e-22, 0.05),
            (0.25, 1.16e-15, 0.06),
            (3.0, 1.01e-11, 0.06),
        ] {
            let res = lobatto_generalized_na_rate(&m, m.beta, delta, &opts).unwrap();
            let ratio = res.rate_zr / pub_k;
            assert!(
                (ratio - 1.0).abs() < max_rel,
                "Delta={delta}: k={:.4e} vs pub {pub_k:.2e} (ratio={ratio:.4}, xa*={:.3})",
                res.rate_zr,
                res.x_alpha_star
            );
        }
        // Verify exact GR limit at large x_alpha.
        let gr_opts = GeneralizedLobattoOptions {
            elems_per_panel: 2,
            degree: 5,
            xa_grid: vec![10.0],
            refine_xa: false,
            ..Default::default()
        };
        let gr_res = lobatto_generalized_na_rate(&m, m.beta, 1e-4, &gr_opts).unwrap();
        let gr_exact = golden_rule_analytic_rate_zr(&m, 1e-4);
        assert!(
            (gr_res.rate_zr / gr_exact - 1.0).abs() < 1e-3,
            "GR limit: {:.6e} vs {:.6e}",
            gr_res.rate_zr,
            gr_exact
        );
    }

    #[test]
    fn bo_instanton_1d_matches_zarotiadis_table1() {
        let m = ZarotiadisDoubleHarmonic::paper_default();
        // Exact continuum 1D BO instanton rates (Miller 1975 / Richardson 2016 periodic-orbit
        // integral k_BO Z_R = (2 pi hbar (-dT/dE))^{-1/2} exp(-S/hbar)).
        // At Delta = 0.5, 1.5, 3.0 these match Zarotiadis et al. (2025) Table I (1.05e-13,
        // 3.99e-13, 1.72e-11) to < 0.4%; at Delta = 0.25 the sharp avoided-crossing cusp
        // (E_-''(0) = -63) causes N = 300 uniform RPI to overshoot the continuum limit
        // (9.02e-14 vs Table I 1.06e-13), whereas the graded GLL bounce recovers the
        // continuum limit to < 0.5%.
        for &(delta, exact_bo) in &[
            (0.25, 9.0158e-14),
            (0.5, 1.0489e-13),
            (1.5, 3.9784e-13),
            (3.0, 1.7142e-11),
        ] {
            let k_bo = bo_instanton_1d_rate_zr(&m, delta)
                .unwrap_or_else(|| panic!("BO instanton missing at Delta={delta}"));
            let ratio = k_bo / exact_bo;
            assert!(
                (ratio - 1.0).abs() < 0.02,
                "BO Delta={delta}: {k_bo:.4e} vs exact continuum {exact_bo:.4e} (ratio={ratio:.4})"
            );
        }
    }

    #[test]
    fn eval_ring_gradient_and_hessian_match_fd_for_all_branches_and_nonunit_hbar() {
        let mut m = ZarotiadisDoubleHarmonic::paper_default();
        m.hbar = 2.5;
        let gll = build_gll_element(3).unwrap();
        let elems = 1usize;
        let n_tot = 4 * elems * gll.p;
        let taus = [1.4, 1.6, 1.5, 1.5];
        let delta = 0.65;
        let q: Vec<f64> = (0..n_tot)
            .map(|i| {
                let th = 2.0 * PI * (i as f64) / (n_tot as f64);
                -2.0 * th.sin() + 0.07 * (2.0 * th).cos()
            })
            .collect();
        let eps = 1e-6;
        for kind in [
            BranchKind::Nn,
            BranchKind::Ne,
            BranchKind::En,
            BranchKind::Ee,
        ] {
            for &(kap1, kap2) in &[(0, 1), (0, 0), (1, 1), (1, 0)] {
                let br = BranchSpec {
                    kind,
                    phi1: 0,
                    kap1,
                    phi2: 1,
                    kap2,
                    mult: 1.0,
                };
                let mut cnt = EvalCounts {
                    pot_evals: 0,
                    hess_evals: 0,
                };
                let c = eval_ring(&m, taus, &q, delta, elems, &gll, br, &mut cnt);
                assert!(c.valid, "branch {kind:?} ({kap1},{kap2}) should be valid");
                for i in 0..n_tot {
                    let mut qp = q.clone();
                    let mut qm = q.clone();
                    qp[i] += eps;
                    qm[i] -= eps;
                    let ep = eval_ring(&m, taus, &qp, delta, elems, &gll, br, &mut cnt);
                    let em = eval_ring(&m, taus, &qm, delta, elems, &gll, br, &mut cnt);
                    let fd_g = (ep.s_eff - em.s_eff) / (2.0 * eps);
                    assert!(
                        (c.grad[i] - fd_g).abs() < 1e-6 * (1.0 + fd_g.abs()),
                        "branch {kind:?} ({kap1},{kap2}) grad[{i}]: analytic={} vs fd={fd_g}",
                        c.grad[i]
                    );
                    for j in 0..n_tot {
                        let fd_h = (ep.grad[j] - em.grad[j]) / (2.0 * eps);
                        assert!(
                            (c.hess[i][j] - fd_h).abs() < 1e-5 * (1.0 + fd_h.abs()),
                            "branch {kind:?} ({kap1},{kap2}) hess[{i}][{j}]: analytic={} vs fd={fd_h}",
                            c.hess[i][j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn symmetric_branch_orbits_match_full_36_branch_enumeration() {
        let m = ZarotiadisDoubleHarmonic::paper_default();
        let base = GeneralizedLobattoOptions {
            elems_per_panel: 2,
            degree: 4,
            xa_grid: vec![0.35],
            refine_xa: false,
            use_symmetry: true,
            ..Default::default()
        };
        let full = GeneralizedLobattoOptions {
            use_symmetry: false,
            ..base.clone()
        };
        let r_sym = lobatto_generalized_na_rate(&m, m.beta, 3.0, &base).unwrap();
        let r_full = lobatto_generalized_na_rate(&m, m.beta, 3.0, &full).unwrap();
        for (name, a, b) in [
            ("rate_zr", r_sym.rate_zr, r_full.rate_zr),
            ("c0_total", r_sym.c0_total, r_full.c0_total),
            ("rate_nn", r_sym.rate_nn, r_full.rate_nn),
            ("rate_ne_en", r_sym.rate_ne_en, r_full.rate_ne_en),
            ("rate_ee", r_sym.rate_ee, r_full.rate_ee),
        ] {
            let rel = (a - b).abs() / b.abs().max(1e-300);
            assert!(
                rel < 1e-6,
                "{name}: sym={a:.12e} vs full={b:.12e} (rel={rel:.3e})"
            );
        }
    }
}
