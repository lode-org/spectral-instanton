//! Exact two-channel scattering: Manolopoulos log-derivative propagation with
//! Redheffer composition.

use rgsafemath_core::exact_sum_f64;

use super::mat2::{add2x2, inv2x2, mul2x2, neg2x2, sub2x2};
use super::{GeneralizedNaModel, ZarotiadisDoubleHarmonic, PI};
use crate::error::SiError;
use crate::quad::gauss_legendre_rule;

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
