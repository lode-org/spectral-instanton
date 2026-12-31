//! Ring-polymer tunnelling factor of H + CH4 with Hessians from the surface jet.
//!
//! A ring of `N = 2m − 2` beads that is symmetric under reversal of the bead
//! index is stored as its `m` distinct beads. In mass-weighted coordinates
//! `y = M^{1/2} x` the Hessian of `U_N` splits into an even sector of `m`
//! blocks, which holds the six Eckart modes and the unstable mode, and an odd
//! sector of `m − 2` blocks, which holds the phase mode. Both sectors are
//! block tridiagonal with off-diagonal blocks `−c s I`, `s = 1/β_N²`, where
//! `c = √2` for the two end couplings of the even sector and `c = 1`
//! otherwise.
//!
//! Every bead Hessian is assembled from `d` Hessian-vector products of the
//! forward-mode jet of the analytic gradient ([`CbePes::product`]). Nothing is
//! differenced, so the ring carries no step defect of the kind that adds a
//! series in `1/N`.
//!
//! The stationary ring is found by Newton's method in the even sector,
//! bordered by the Eckart basis. `det′` is the product of the even sector
//! bordered by the Eckart basis and the odd sector bordered by the phase
//! eigenvector, which inverse iteration takes from the bead tangent. A
//! bordered block LDLᵀ eliminates bead by bead and factors the last bead
//! together with the border, so the near-zero phase eigenvalue is never
//! divided out. The factor is
//!
//! ```text
//! ln κ = 7 ln N − (N d − 7) ln β_N − ½ ln|det′|
//!      + ½ ln(2π N B_N / β)
//!      + ½ (ln 8π + ln det I_N − 3 ln β_N) − 3 ln N
//!      − ½ (ln 8π + ln det I_‡ − 3 ln β)
//!      + Σ_a ln(2 sinh(β ω_a / 2)) − S,
//! ```
//!
//! with `S = β_N Σ_i (V_i − V_‡) + B_N / (2 β_N)`.

use crate::cbe::{masses, CbePes};
use crate::error::SiError;
use crate::linalg;
use crate::pes::Pes;
use crate::spectral::{eckart_basis, ts_terms, ExternalMotion};

const SQRT2: f64 = std::f64::consts::SQRT_2;

/// One rung of the ladder.
#[derive(Debug, Clone)]
pub struct RingRung {
    pub beads: usize,
    pub log_kappa: f64,
    pub action: f64,
    pub raw: f64,
    pub phase_log: f64,
    pub log_rot: f64,
    pub log_det_even: f64,
    pub log_det_odd: f64,
    /// Negative eigenvalues of the even and odd sectors, borders removed.
    pub negative: (usize, usize),
    /// Rayleigh quotient of the phase eigenvector in the odd sector.
    pub phase_eigenvalue: f64,
    /// Largest mass-weighted gradient component of `U_N` on the ring.
    pub gradient: f64,
    pub newton_steps: usize,
    /// Hessian-vector products of the surface jet.
    pub products: u64,
    pub gradients: u64,
}

/// Saddle terms shared by every rung.
#[derive(Debug, Clone)]
pub struct RingSaddle {
    pub energy: f64,
    pub log_det_i: f64,
    pub log_2sinh: f64,
    pub unstable: f64,
}

/// Block tridiagonal symmetric matrix with scalar off-diagonal blocks `e_j I`
/// and an optional dense border of `k` columns.
#[derive(Clone)]
pub(crate) struct Sector {
    pub(crate) m: usize,
    pub(crate) d: usize,
    pub(crate) diag: Vec<Vec<f64>>,
    pub(crate) off: Vec<f64>,
    /// Row-major `m d × k`.
    pub(crate) border: Vec<f64>,
    pub(crate) k: usize,
}

/// `V diag(1/λ) Vᵀ`, `Σ ln|λ|` and the count of negative `λ`.
fn inverse(block: &[f64], d: usize) -> Result<(Vec<f64>, f64, usize), SiError> {
    let (values, vectors) = linalg::eigh(block, d)?;
    let mut inv = vec![0.0; d * d];
    let mut logabs = 0.0;
    let mut negative = 0;
    for (k, lambda) in values.iter().enumerate() {
        if *lambda == 0.0 || !lambda.is_finite() {
            return Err(SiError::runtime("a bead pivot of the ring is singular"));
        }
        logabs += rgsafemath_core::ln_certified(lambda.abs());
        if *lambda < 0.0 {
            negative += 1;
        }
        for i in 0..d {
            let vi = vectors[i * d + k] / lambda;
            for j in 0..d {
                inv[i * d + j] += vi * vectors[j * d + k];
            }
        }
    }
    Ok((inv, logabs, negative))
}

fn apply(a: &[f64], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut y = vec![0.0; rows];
    for i in 0..rows {
        let mut acc = 0.0;
        for j in 0..cols {
            acc += a[i * cols + j] * x[j];
        }
        y[i] = acc;
    }
    y
}

#[derive(Clone)]
pub(crate) struct Factor {
    sinv: Vec<Vec<f64>>,
    what: Vec<Vec<f64>>,
    last: Vec<f64>,
    pub(crate) logabs: f64,
    /// Negative eigenvalues of the bordered matrix, one of them per border.
    pub(crate) negative: usize,
}

impl Sector {
    fn border_block(&self, j: usize) -> Vec<f64> {
        let (d, k) = (self.d, self.k);
        self.border[j * d * k..(j + 1) * d * k].to_vec()
    }

    /// Bead-by-bead elimination with the last bead factored with the border.
    ///
    /// The bead is a curvature and the corner of the border the inverse of one.
    /// The eigenvalues of both together are off by the rounding of the larger
    /// one, so the columns of the border get the unit in which the two are alike.
    pub(crate) fn factor(&self) -> Result<Factor, SiError> {
        let (m, d, k) = (self.m, self.d, self.k);
        let mut sinv = Vec::with_capacity(m);
        let mut what = Vec::with_capacity(m);
        let mut s = self.diag[0].clone();
        let mut w = self.border_block(0);
        let mut corner = vec![0.0; k * k];
        let mut logabs = 0.0;
        let mut negative = 0;
        for j in 0..m - 1 {
            let (inv, l, n) = inverse(&s, d)?;
            logabs += l;
            negative += n;
            // corner -= Wᵀ S⁻¹ W
            let mut sw = vec![0.0; d * k];
            for c in 0..k {
                let col: Vec<f64> = (0..d).map(|i| w[i * k + c]).collect();
                let v = apply(&inv, &col, d, d);
                for i in 0..d {
                    sw[i * k + c] = v[i];
                }
            }
            for a in 0..k {
                for b in 0..k {
                    let mut acc = 0.0;
                    for i in 0..d {
                        acc += w[i * k + a] * sw[i * k + b];
                    }
                    corner[a * k + b] -= acc;
                }
            }
            let e = self.off[j];
            let mut next = self.diag[j + 1].clone();
            for (x, y) in next.iter_mut().zip(&inv) {
                *x -= e * e * y;
            }
            let mut wn = self.border_block(j + 1);
            for (x, y) in wn.iter_mut().zip(&sw) {
                *x -= e * y;
            }
            sinv.push(inv);
            what.push(w);
            s = next;
            w = wn;
        }
        let largest = |v: &[f64]| v.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        let unit = match (largest(&s), largest(&corner), largest(&w)) {
            (bead, corner, _) if bead > 0.0 && corner > 0.0 => (bead / corner).sqrt(),
            (bead, _, border) if bead > 0.0 && border > 0.0 => bead / border,
            _ => 1.0,
        };
        let n = d + k;
        let mut last = vec![0.0; n * n];
        for i in 0..d {
            for j in 0..d {
                last[i * n + j] = 0.5 * (s[i * d + j] + s[j * d + i]);
            }
            for c in 0..k {
                last[i * n + d + c] = unit * w[i * k + c];
                last[(d + c) * n + i] = unit * w[i * k + c];
            }
        }
        for a in 0..k {
            for b in 0..k {
                last[(d + a) * n + d + b] =
                    0.5 * unit * (corner[a * k + b] + corner[b * k + a]) * unit;
            }
        }
        let (mut lastinv, l, neg) = inverse(&last, n)?;
        for (cell, value) in lastinv.iter_mut().enumerate() {
            for index in [cell / n, cell % n] {
                if index >= d {
                    *value *= unit;
                }
            }
        }
        what.push(w);
        Ok(Factor {
            sinv,
            what,
            last: lastinv,
            logabs: logabs + l - 2.0 * k as f64 * rgsafemath_core::ln_certified(unit),
            negative: negative + neg,
        })
    }

    /// Solve the bordered system for `(z, λ)` with right side `(r, c)`.
    pub(crate) fn solve(&self, f: &Factor, r: &[f64], c: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (m, d, k) = (self.m, self.d, self.k);
        let mut rh: Vec<Vec<f64>> = (0..m).map(|j| r[j * d..(j + 1) * d].to_vec()).collect();
        let mut ch = c.to_vec();
        for j in 0..m - 1 {
            let t = apply(&f.sinv[j], &rh[j], d, d);
            for a in 0..k {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += f.what[j][i * k + a] * t[i];
                }
                ch[a] -= acc;
            }
            let e = self.off[j];
            for i in 0..d {
                rh[j + 1][i] -= e * t[i];
            }
        }
        let n = d + k;
        let mut tail = rh[m - 1].clone();
        tail.extend_from_slice(&ch);
        let sol = apply(&f.last, &tail, n, n);
        let mut z = vec![0.0; m * d];
        z[(m - 1) * d..].copy_from_slice(&sol[..d]);
        let lambda = sol[d..].to_vec();
        for j in (0..m - 1).rev() {
            let e = self.off[j];
            let mut rhs = rh[j].clone();
            for i in 0..d {
                rhs[i] -= e * z[(j + 1) * d + i];
                for a in 0..k {
                    rhs[i] -= f.what[j][i * k + a] * lambda[a];
                }
            }
            let zj = apply(&f.sinv[j], &rhs, d, d);
            z[j * d..(j + 1) * d].copy_from_slice(&zj);
        }
        (z, lambda)
    }

    pub(crate) fn product(&self, x: &[f64]) -> Vec<f64> {
        let (m, d) = (self.m, self.d);
        let mut y = vec![0.0; m * d];
        for j in 0..m {
            let block = apply(&self.diag[j], &x[j * d..(j + 1) * d], d, d);
            for i in 0..d {
                y[j * d + i] += block[i];
            }
            if j + 1 < m {
                let e = self.off[j];
                for i in 0..d {
                    y[j * d + i] += e * x[(j + 1) * d + i];
                    y[(j + 1) * d + i] += e * x[j * d + i];
                }
            }
        }
        y
    }
}

/// Mass-weighted Hessians of `beads` (each `d` long) from jet products.
///
/// `inv_root` holds `m^{-1/2}` for each coordinate and `products` counts the
/// Hessian-vector products spent.
pub fn bead_hessians(
    pes: &CbePes,
    beads: &[Vec<f64>],
    inv_root: &[f64],
    products: &mut u64,
) -> Result<Vec<Vec<f64>>, SiError> {
    let d = inv_root.len();
    let chunk = 256;
    let mut out = Vec::with_capacity(beads.len());
    for group in beads.chunks(chunk) {
        let mut xs = Vec::with_capacity(group.len() * d * d);
        let mut vs = vec![0.0; group.len() * d * d];
        for (g, bead) in group.iter().enumerate() {
            for a in 0..d {
                xs.extend_from_slice(bead);
                vs[(g * d + a) * d + a] = 1.0;
            }
        }
        let hv = pes.product(&xs, &vs)?;
        *products += (group.len() * d) as u64;
        for g in 0..group.len() {
            let mut h = vec![0.0; d * d];
            for a in 0..d {
                for b in 0..d {
                    // column a of H is hv of direction e_a
                    let hab = hv[(g * d + a) * d + b];
                    let hba = hv[(g * d + b) * d + a];
                    h[b * d + a] = 0.5 * (hab + hba) * inv_root[a] * inv_root[b];
                }
            }
            out.push(h);
        }
    }
    Ok(out)
}

/// Saddle terms with the saddle Hessian from jet products.
pub fn ring_saddle(pes: &mut CbePes, x_ts: &[f64], beta: f64) -> Result<RingSaddle, SiError> {
    let m = masses();
    let d = m.len();
    let energy = pes.evaluate(x_ts, 1, d, 0).energy[0];
    let ones = vec![1.0; d];
    let mut count = 0;
    let hw = bead_hessians(pes, &[x_ts.to_vec()], &ones, &mut count)?;
    let terms = ts_terms(
        x_ts,
        &hw[0],
        &m,
        beta,
        ExternalMotion::Molecule { linear: false },
    )?;
    Ok(RingSaddle {
        energy,
        log_det_i: terms.log_det_i,
        log_2sinh: terms.log_2sinh,
        unstable: terms.unstable,
    })
}

/// Stationary symmetric ring of `beads` beads from the half-ring seed `seed`
/// (`m = beads/2 + 1` Cartesian geometries), and its tunnelling factor.
pub fn ring_rung(
    pes: &mut CbePes,
    saddle: &RingSaddle,
    beta: f64,
    beads: usize,
    seed: &[Vec<f64>],
    gradient_target: f64,
    max_steps: usize,
) -> Result<(RingRung, Vec<Vec<f64>>), SiError> {
    let mass = masses();
    let d = mass.len();
    if beads < 8 || beads % 2 != 0 {
        return Err(SiError::value(
            "the ring needs an even number of at least 8 beads",
        ));
    }
    let m = beads / 2 + 1;
    if seed.len() != m || seed.iter().any(|b| b.len() != d) {
        return Err(SiError::value("the seed is not m = N/2 + 1 geometries"));
    }
    let beta_n = beta / beads as f64;
    let spring = 1.0 / (beta_n * beta_n);
    let root: Vec<f64> = mass.iter().map(|v| v.sqrt()).collect();
    let inv_root: Vec<f64> = root.iter().map(|v| 1.0 / v).collect();
    let weight = |j: usize| if j == 0 || j == m - 1 { 1.0 } else { SQRT2 };
    let mut x: Vec<Vec<f64>> = seed.to_vec();
    let mut products = 0u64;
    let mut gradients = 0u64;
    let mut steps = 0usize;

    let full_ring = |x: &[Vec<f64>]| -> Vec<f64> {
        let mut out = Vec::with_capacity(beads * d);
        for i in 0..beads {
            let j = if i < m { i } else { beads - i };
            out.extend_from_slice(&x[j]);
        }
        out
    };
    let even_offsets = |j: usize| -> f64 {
        if j == 0 || j == m - 2 {
            -SQRT2 * spring
        } else {
            -spring
        }
    };

    // Gradient of U_N in the even coordinates u_j = w_j y_j, and energies.
    let gradient = |pes: &mut CbePes, x: &[Vec<f64>], count: &mut u64| -> (Vec<f64>, Vec<f64>) {
        let flat: Vec<f64> = x.concat();
        let out = pes.evaluate(&flat, m, d, 1);
        *count += m as u64;
        let g = out.gradient.expect("CBE gradient");
        let y: Vec<Vec<f64>> = x
            .iter()
            .map(|b| b.iter().zip(&root).map(|(a, r)| a * r).collect())
            .collect();
        let mut gu = vec![0.0; m * d];
        for j in 0..m {
            let prev = if j == 0 { 1 } else { j - 1 };
            let next = if j == m - 1 { m - 2 } else { j + 1 };
            for a in 0..d {
                let gy =
                    g[j * d + a] * inv_root[a] + spring * (2.0 * y[j][a] - y[prev][a] - y[next][a]);
                gu[j * d + a] = weight(j) * gy;
            }
        }
        (gu, out.energy)
    };

    let eckart_even = |x: &[Vec<f64>]| -> Result<(Vec<f64>, f64), SiError> {
        let full = full_ring(x);
        let big: Vec<f64> = (0..beads).flat_map(|_| mass.iter().copied()).collect();
        let (q, log_i, _) = eckart_basis(&full, &big)?;
        let k = q.len() / (beads * d);
        if k != 6 {
            return Err(SiError::runtime("the ring does not have six Eckart modes"));
        }
        let mut qe = vec![0.0; m * d * k];
        for j in 0..m {
            for a in 0..d {
                for c in 0..k {
                    qe[(j * d + a) * k + c] = weight(j) * q[(j * d + a) * k + c];
                }
            }
        }
        Ok((qe, log_i))
    };

    let even_sector = |h: &[Vec<f64>], border: Vec<f64>| -> Sector {
        let diag = h
            .iter()
            .map(|b| {
                let mut s = b.clone();
                for a in 0..d {
                    s[a * d + a] += 2.0 * spring;
                }
                s
            })
            .collect();
        Sector {
            m,
            d,
            diag,
            off: (0..m - 1).map(even_offsets).collect(),
            border,
            k: 6,
        }
    };

    let max_abs = |v: &[f64]| v.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
    let (mut gu, mut energies) = gradient(pes, &x, &mut gradients);
    let mut gnorm = max_abs(&gu);
    // Newton stops at the target, or at the roundoff floor of the spring
    // terms, which grows with N: a full step that no longer lowers the
    // gradient is not taken, and a floor within 100 times the target is
    // accepted.
    let mut stalled = false;
    while gnorm > gradient_target && steps < max_steps && !stalled {
        let h = bead_hessians(pes, &x, &inv_root, &mut products)?;
        let (qe, _) = eckart_even(&x)?;
        let sector = even_sector(&h, qe);
        let factor = sector.factor()?;
        let rhs: Vec<f64> = gu.iter().map(|v| -v).collect();
        let (du, _) = sector.solve(&factor, &rhs, &[0.0; 6]);
        let mut scale = 1.0;
        loop {
            let trial: Vec<Vec<f64>> = (0..m)
                .map(|j| {
                    (0..d)
                        .map(|a| x[j][a] + scale * du[j * d + a] / weight(j) * inv_root[a])
                        .collect()
                })
                .collect();
            let (gt, et) = gradient(pes, &trial, &mut gradients);
            let gt_norm = max_abs(&gt);
            if gt_norm < gnorm {
                x = trial;
                gu = gt;
                energies = et;
                gnorm = gt_norm;
                break;
            }
            if scale < 1.0 / 64.0 {
                stalled = true;
                break;
            }
            scale *= 0.5;
        }
        steps += 1;
    }
    if gnorm > gradient_target && !(stalled && gnorm <= 100.0 * gradient_target) {
        return Err(SiError::runtime(format!(
            "ring of {beads} beads stops at gradient {gnorm:.3e} after {steps} Newton steps"
        )));
    }

    let h = bead_hessians(pes, &x, &inv_root, &mut products)?;
    let (qe, log_i_ring) = eckart_even(&x)?;
    let even = even_sector(&h, qe);
    let even_factor = even.factor()?;

    // Odd sector on beads 1..m-2, bordered by the phase eigenvector.
    let mo = m - 2;
    let odd_diag: Vec<Vec<f64>> = h[1..m - 1]
        .iter()
        .map(|b| {
            let mut s = b.clone();
            for a in 0..d {
                s[a * d + a] += 2.0 * spring;
            }
            s
        })
        .collect();
    let bare = Sector {
        m: mo,
        d,
        diag: odd_diag.clone(),
        off: vec![-spring; mo - 1],
        border: vec![],
        k: 0,
    };
    let y: Vec<Vec<f64>> = x
        .iter()
        .map(|b| b.iter().zip(&root).map(|(a, r)| a * r).collect())
        .collect();
    let mut q = vec![0.0; mo * d];
    for j in 1..m - 1 {
        for a in 0..d {
            q[(j - 1) * d + a] = SQRT2 * (y[j + 1][a] - y[j - 1][a]);
        }
    }
    let normalize = |v: &mut Vec<f64>| {
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter_mut().for_each(|x| *x /= n);
    };
    normalize(&mut q);
    let bare_factor = bare.factor()?;
    for _ in 0..3 {
        let (z, _) = bare.solve(&bare_factor, &q, &[]);
        q = z;
        normalize(&mut q);
    }
    let hq = bare.product(&q);
    let phase_eigenvalue: f64 = q.iter().zip(&hq).map(|(a, b)| a * b).sum();
    let odd = Sector {
        m: mo,
        d,
        diag: odd_diag,
        off: vec![-spring; mo - 1],
        border: q,
        k: 1,
    };
    let odd_factor = odd.factor()?;

    let negative = (
        even_factor.negative.checked_sub(6).ok_or_else(|| {
            SiError::runtime("the even sector has fewer negative pivots than its border")
        })?,
        odd_factor.negative.checked_sub(1).ok_or_else(|| {
            SiError::runtime("the odd sector has fewer negative pivots than its border")
        })?,
    );

    let n = beads as f64;
    let mut bn = 0.0;
    for j in 0..m - 1 {
        for a in 0..d {
            let dy = y[j + 1][a] - y[j][a];
            bn += 2.0 * dy * dy;
        }
    }
    let mut potential = 0.0;
    for (j, e) in energies.iter().enumerate() {
        let multiplicity = if j == 0 || j == m - 1 { 1.0 } else { 2.0 };
        potential += multiplicity * (e - saddle.energy);
    }
    let log_det = even_factor.logabs + odd_factor.logabs;
    let removed = 7.0;
    let raw = removed * rgsafemath_core::ln_certified(n)
        - (n * d as f64 - removed) * rgsafemath_core::ln_certified(beta_n)
        - 0.5 * log_det;
    let phase_log = 0.5 * rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI * bn * n / beta);
    let action = beta_n * potential + 0.5 * bn / beta_n;
    let eight_pi = rgsafemath_core::ln_certified(8.0 * std::f64::consts::PI);
    let log_rot = 0.5 * (eight_pi + log_i_ring - 3.0 * rgsafemath_core::ln_certified(beta_n))
        - 3.0 * rgsafemath_core::ln_certified(n)
        - 0.5 * (eight_pi + saddle.log_det_i - 3.0 * rgsafemath_core::ln_certified(beta));
    let log_kappa = raw + phase_log + log_rot + saddle.log_2sinh - action;
    Ok((
        RingRung {
            beads,
            log_kappa,
            action,
            raw,
            phase_log,
            log_rot,
            log_det_even: even_factor.logabs,
            log_det_odd: odd_factor.logabs,
            negative,
            phase_eigenvalue,
            gradient: gnorm,
            newton_steps: steps,
            products,
            gradients,
        },
        x,
    ))
}

/// Conditional extrapolation interval for `ln κ(∞)` on a doubling ladder.
///
/// Each endpoint sums the geometric tail `D r / (1 − r)` from the final
/// difference `D`. Enclosure requires every subsequent difference ratio
/// to lie between `1/4` and the last observed ratio. A contracting final
/// step alone cannot establish this assumption.
pub fn even_power_bracket(log_kappa: &[f64]) -> Result<(f64, f64, f64), SiError> {
    let n = log_kappa.len();
    if n < 3 {
        return Err(SiError::value("the bracket needs three rungs"));
    }
    let d_last = log_kappa[n - 1] - log_kappa[n - 2];
    let d_prev = log_kappa[n - 2] - log_kappa[n - 3];
    let ratio = d_last / d_prev;
    if !(ratio.is_finite() && ratio > 0.0 && ratio < 1.0) {
        return Err(SiError::runtime(format!(
            "the last ratio of differences {ratio:.6} is not a contraction"
        )));
    }
    let tail = |r: f64| d_last * r / (1.0 - r);
    let a = log_kappa[n - 1] + tail(0.25);
    let b = log_kappa[n - 1] + tail(ratio);
    Ok((a.min(b), a.max(b), ratio))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Six beads with an unstable, a stiff and a free coordinate. The free one
    /// is bordered. All curvatures have the factor `unit`.
    fn ring(unit: f64) -> Sector {
        let (m, d) = (6, 3);
        let bead = |j: usize| {
            let spring = if j == 0 || j == m - 1 { 1.0 } else { 2.0 };
            let block = [
                [spring - 0.03, 0.02, 0.0],
                [0.02, spring + 5.0, 0.0],
                [0.0, 0.0, spring],
            ];
            block.concat().iter().map(|value| unit * value).collect()
        };
        Sector {
            m,
            d,
            diag: (0..m).map(bead).collect(),
            off: vec![-unit; m - 1],
            border: [0.0, 0.0, 1.0].repeat(m),
            k: 1,
        }
    }

    /// The vibrations of heavy atoms on a soft surface are the same ring in
    /// another unit. At 1e-9 the corner of the border is 1e18 times the bead.
    #[test]
    fn a_softer_ring_has_the_same_factor_in_its_unit() {
        let right: Vec<f64> = (0..18).map(|i| 0.3 + 0.1 * f64::from(i % 7)).collect();
        let stiff = ring(1.0);
        let known = stiff.factor().expect("a factor");
        assert_eq!(known.negative, 2);
        let (moved, held) = stiff.solve(&known, &right, &[0.2]);
        for unit in [1.0e-3, 1.0e-9, 1.0e-15] {
            let soft = ring(unit);
            let factor = soft.factor().expect("a factor");
            assert_eq!(factor.negative, known.negative, "{unit:e}");
            // The determinant has 18 curvatures and loses one to the border.
            let log = factor.logabs - 17.0 * unit.ln();
            assert!((log - known.logabs).abs() < 1.0e-10, "{unit:e}: {log}");
            let load: Vec<f64> = right.iter().map(|value| unit * value).collect();
            let (now, force) = soft.solve(&factor, &load, &[0.2]);
            for (now, then) in now.iter().zip(&moved) {
                assert!((now - then).abs() < 1.0e-10, "{unit:e}: {now} {then}");
            }
            assert!((force[0] / unit - held[0]).abs() < 1.0e-10, "{unit:e}");
        }
    }
}
