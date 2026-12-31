//! The symmetry-protected soft doublet of the H + CH4 ring, integrated whole.
//!
//! ```text
//! si-cbe-doublet --saddle x_ts.f64 [--temperature 150] [--beads 64]
//!     [--kb 3.1668152e-6] [--radial 33] [--angular 5] [--disk 4]
//! ```
//!
//! `--saddle` is the saddle as 18 little-endian f64 values in bohr. The
//! stationary ring comes from [`ring_rung`], seeded by the spectral orbit.
//! On that ring the driver
//!
//! 1. fixes the seven-vector gauge slice of translations, rotations and the
//!    time origin, and diagonalizes the projected ring Hessian;
//! 2. finds the three-fold permutation-rotation and the mirror that map the
//!    ring onto itself, and the characters of the lowest modes under both;
//! 3. takes the cubic and the hard-relaxed quartic of the soft `E` doublet
//!    from differences of the ring gradient and integrates the quartic
//!    carrier ([`C3vDoubletJet`]);
//! 4. continues the hard-stationary chart over a disk of `--disk` thermal
//!    radii with a signed Newton solve at every node, recording the action,
//!    the signed hard determinant and the gauge determinant, and integrates
//!    the three weights over the disk by Simpson's rule.
//!
//! One JSON object goes to stdout. The disk ratios are relative to the
//! harmonic doublet integral; they are a local fluctuation factor of the
//! finite ring, not a rate.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use ndarray::{Array1, Array2};
use serde_json::json;
use spectral_instanton::cbe_ring::{bead_hessians, ring_rung, ring_saddle};
use spectral_instanton::soft_doublet::{procrustes_rotation, simpson_uniform, C3vDoubletJet};
use spectral_instanton::{
    cbe_ln_kappa, cbe_masses, cosine_path, dense_solve, eigh, ldl_logabs_inertia, CbePes, Pes,
    KB_DEFAULT,
};
use std::f64::consts::PI;

const ATOMS: usize = 6;
const GAUGE: usize = 7;

fn argument(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|item| item == name)
        .and_then(|index| args.get(index + 1).cloned())
}

fn parsed<T: std::str::FromStr>(name: &str, default: T) -> T {
    match argument(name) {
        Some(text) => text
            .parse()
            .unwrap_or_else(|_| panic!("{name} does not parse")),
        None => default,
    }
}

/// The ring in mass-weighted coordinates and the counters of surface calls.
struct Ring {
    pes: CbePes,
    n: usize,
    d: usize,
    dt: f64,
    root: Vec<f64>,
    inv_root: Vec<f64>,
    gradients: u64,
    products: u64,
}

impl Ring {
    fn cartesian(&self, q: &[f64]) -> Vec<f64> {
        q.iter()
            .enumerate()
            .map(|(i, v)| v * self.inv_root[i % self.d])
            .collect()
    }

    fn spring(&self, q: &[f64]) -> Vec<f64> {
        let (n, d) = (self.n, self.d);
        let s = 1.0 / (self.dt * self.dt);
        let mut out = vec![0.0; n * d];
        for i in 0..n {
            let prev = (i + n - 1) % n;
            let next = (i + 1) % n;
            for a in 0..d {
                out[i * d + a] = s * (2.0 * q[i * d + a] - q[prev * d + a] - q[next * d + a]);
            }
        }
        out
    }

    /// Action over `ħ` and its gradient.
    fn action_gradient(&mut self, q: &[f64]) -> (f64, Vec<f64>) {
        let (n, d) = (self.n, self.d);
        let out = self.pes.evaluate(&self.cartesian(q), n, d, 1);
        self.gradients += n as u64;
        let g = out.gradient.expect("CBE gradient");
        let kq = self.spring(q);
        let kinetic: f64 = q.iter().zip(&kq).map(|(a, b)| a * b).sum();
        let action = self.dt * (out.energy.iter().sum::<f64>() + 0.5 * kinetic);
        let grad = (0..n * d)
            .map(|i| self.dt * (g[i] * self.inv_root[i % d] + kq[i]))
            .collect();
        (action, grad)
    }

    /// Mass-weighted bead Hessians, `n` blocks of `d × d`.
    fn bead_blocks(&mut self, q: &[f64]) -> Vec<Vec<f64>> {
        let x = self.cartesian(q);
        let beads: Vec<Vec<f64>> = x.chunks_exact(self.d).map(|b| b.to_vec()).collect();
        bead_hessians(&self.pes, &beads, &self.inv_root, &mut self.products)
            .unwrap_or_else(|error| panic!("bead Hessians: {error}"))
    }

    /// The seven gauge generators at `q` as columns (`nd × 7`, row-major).
    fn generators(&self, q: &[f64]) -> Vec<f64> {
        let (n, d) = (self.n, self.d);
        let mut g = vec![0.0; n * d * GAUGE];
        for i in 0..n {
            for atom in 0..ATOMS {
                let at = i * d + atom * 3;
                let r = [q[at], q[at + 1], q[at + 2]];
                for c in 0..3 {
                    g[(at + c) * GAUGE + c] = self.root[atom * 3];
                    // Rotation about axis c: e_c × r.
                    let (a, b) = ((c + 1) % 3, (c + 2) % 3);
                    g[(at + a) * GAUGE + 3 + c] = -r[b];
                    g[(at + b) * GAUGE + 3 + c] = r[a];
                }
            }
        }
        // Spectral time derivative with the Nyquist mode dropped.
        let period = self.dt * n as f64;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let mut weight = 0.0;
                for k in 1..n / 2 {
                    let w = 2.0 * PI * k as f64 / period;
                    weight -= 2.0
                        * w
                        * rgsafemath_core::sin_certified(
                            2.0 * PI * k as f64 * (i as f64 - j as f64) / n as f64,
                        );
                }
                weight /= n as f64;
                // d/dτ q_i = Σ_j D_ij q_j, D_ij = −(2/N) Σ_k ω_k sin(2πk(i−j)/N).
                for a in 0..d {
                    g[(i * d + a) * GAUGE + 6] += weight * q[j * d + a];
                }
            }
        }
        g
    }
}

/// Orthonormal columns spanning the columns of `a` (`rows × cols`,
/// row-major), by two passes of modified Gram–Schmidt.
fn orthonormal_columns(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut q: Vec<Vec<f64>> = (0..cols).map(|c| column(a, rows, cols, c)).collect();
    for c in 0..cols {
        for _ in 0..2 {
            for p in 0..c {
                let overlap = dot(&q[c], &q[p]);
                let (head, tail) = q.split_at_mut(c);
                for (v, w) in tail[0].iter_mut().zip(&head[p]) {
                    *v -= overlap * w;
                }
            }
        }
        let norm = dot(&q[c], &q[c]).sqrt();
        assert!(norm > 0.0, "the gauge generators are dependent");
        for v in &mut q[c] {
            *v /= norm;
        }
    }
    let mut out = vec![0.0; rows * cols];
    for (c, col) in q.iter().enumerate() {
        for (r, v) in col.iter().enumerate() {
            out[r * cols + c] = *v;
        }
    }
    out
}

/// Sign and `ln|det|` of a small row-major matrix by partial-pivot LU.
fn slogdet(a: &[f64], n: usize) -> (f64, f64) {
    let mut m = a.to_vec();
    let mut sign = 1.0;
    let mut log = 0.0;
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&i, &j| m[i * n + c].abs().total_cmp(&m[j * n + c].abs()))
            .expect("pivot row");
        if pivot != c {
            for k in 0..n {
                m.swap(c * n + k, pivot * n + k);
            }
            sign = -sign;
        }
        let p = m[c * n + c];
        if p == 0.0 {
            return (0.0, f64::NEG_INFINITY);
        }
        sign *= p.signum();
        log += rgsafemath_core::ln_certified(p.abs());
        for r in c + 1..n {
            let f = m[r * n + c] / p;
            for k in c..n {
                m[r * n + k] -= f * m[c * n + k];
            }
        }
    }
    (sign, log)
}

/// `(v[:, perm] R)` on a ring vector: atom `a` of each bead takes the vector
/// of atom `perm[a]`, rotated as a row vector.
fn apply_operation(v: &[f64], d: usize, perm: &[usize; ATOMS], r: &[f64; 9]) -> Vec<f64> {
    let mut out = vec![0.0; v.len()];
    for (bead_out, bead) in out.chunks_exact_mut(d).zip(v.chunks_exact(d)) {
        for a in 0..ATOMS {
            let src = perm[a] * 3;
            for j in 0..3 {
                bead_out[a * 3 + j] = (0..3).map(|i| bead[src + i] * r[i * 3 + j]).sum();
            }
        }
    }
    out
}

fn column(m: &[f64], rows: usize, cols: usize, c: usize) -> Vec<f64> {
    (0..rows).map(|r| m[r * cols + c]).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn inf_norm(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn main() {
    let temperature: f64 = parsed("--temperature", 150.0);
    let beads: usize = parsed("--beads", 64);
    let kb: f64 = parsed("--kb", KB_DEFAULT);
    let n_radial: usize = parsed("--radial", 33);
    let n_angular: usize = parsed("--angular", 5);
    let disk: f64 = parsed("--disk", 4.0);
    assert!(
        n_radial % 8 == 1 && n_angular % 4 == 1,
        "--radial is 8k+1 and --angular is 4k+1, so the two coarser Simpson grids nest"
    );
    let saddle_path = argument("--saddle").expect("--saddle");
    let bytes = std::fs::read(&saddle_path).unwrap_or_else(|error| panic!("read saddle: {error}"));
    assert!(
        bytes.len() == 18 * 8,
        "the saddle file is not 18 f64 values"
    );
    let x_ts: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|word| f64::from_le_bytes(word.try_into().expect("f64 word")))
        .collect();
    let beta = 1.0 / (kb * temperature);

    let mut pes = CbePes::open_located().unwrap_or_else(|error| panic!("libcbe: {error}"));
    let d = pes.dimension();
    let e_ts = pes.evaluate(&x_ts, 1, d, 0).energy[0];
    let orbit = cbe_ln_kappa(&mut pes, &x_ts, e_ts, temperature)
        .unwrap_or_else(|error| panic!("spectral orbit: {error}"));
    let saddle =
        ring_saddle(&mut pes, &x_ts, beta).unwrap_or_else(|error| panic!("saddle: {error}"));
    let m = beads / 2 + 1;
    let tau: Vec<f64> = (0..m).map(|j| beta * j as f64 / beads as f64).collect();
    let path = cosine_path(&orbit.coeff, orbit.k_count, d, beta, &tau);
    let seed: Vec<Vec<f64>> = path.chunks_exact(d).map(|b| b.to_vec()).collect();
    let (rung, half) = ring_rung(&mut pes, &saddle, beta, beads, &seed, 1e-10, 40)
        .unwrap_or_else(|error| panic!("ring: {error}"));

    let mass = cbe_masses();
    let root: Vec<f64> = mass.iter().map(|v| v.sqrt()).collect();
    let inv_root: Vec<f64> = root.iter().map(|v| 1.0 / v).collect();
    let n = beads;
    let nd = n * d;
    let mut ring = Ring {
        pes,
        n,
        d,
        dt: beta / n as f64,
        root,
        inv_root,
        gradients: 0,
        products: 0,
    };
    let mut q0 = Vec::with_capacity(nd);
    for i in 0..n {
        let j = if i < m { i } else { n - i };
        q0.extend(half[j].iter().zip(&ring.root).map(|(x, r)| x * r));
    }
    let (s0, g0) = ring.action_gradient(&q0);

    // Gauge slice and projected Hessian.
    let u = orthonormal_columns(&ring.generators(&q0), nd, GAUGE);
    let blocks = ring.bead_blocks(&q0);
    let dt = ring.dt;
    let spring = 1.0 / (dt * dt);
    let mut h = vec![0.0; nd * nd];
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let next = (i + 1) % n;
        for a in 0..d {
            let row = i * d + a;
            for b in 0..d {
                h[row * nd + i * d + b] = dt * blocks[i][a * d + b];
            }
            h[row * nd + row] += 2.0 * dt * spring;
            h[row * nd + prev * d + a] -= dt * spring;
            h[row * nd + next * d + a] -= dt * spring;
        }
    }
    let ua = Array2::from_shape_vec((nd, GAUGE), u.clone()).expect("gauge shape");
    let mut hp = Array2::from_shape_vec((nd, nd), h).expect("Hessian shape");
    let hu = hp.dot(&ua);
    let uhu = ua.t().dot(&hu);
    hp = hp - hu.dot(&ua.t()) - ua.dot(&hu.t()) + ua.dot(&uhu).dot(&ua.t());
    let hp_flat: Vec<f64> = hp.iter().copied().collect();
    let (w, vecs) = eigh(&hp_flat, nd).unwrap_or_else(|error| panic!("eigh: {error}"));
    // Eigenvectors inside the gauge span are dropped; the rest keep order.
    let kept: Vec<usize> = (0..nd)
        .filter(|&c| {
            let v = column(&vecs, nd, nd, c);
            let inside: f64 = (0..GAUGE)
                .map(|k| dot(&v, &column(&u, nd, GAUGE, k)).powi(2))
                .sum();
            inside < 0.5
        })
        .collect();
    assert!(
        kept.len() == nd - GAUGE,
        "the projected Hessian does not have seven gauge vectors"
    );
    let lam: Vec<f64> = kept.iter().map(|&c| w[c]).collect();
    assert!(
        lam[0] < 0.0 && lam[1] > 0.0,
        "the ring is not an index-one saddle on the slice"
    );
    let stationarity = {
        let gu: Vec<f64> = (0..GAUGE)
            .map(|k| dot(&g0, &column(&u, nd, GAUGE, k)))
            .collect();
        let projected: Vec<f64> = (0..nd)
            .map(|r| g0[r] - (0..GAUGE).map(|k| u[r * GAUGE + k] * gu[k]).sum::<f64>())
            .collect();
        inf_norm(&projected)
    };

    // Spatial stabilizer: three-fold cycle of three hydrogens, then a mirror.
    let total: f64 = (0..ATOMS).map(|a| mass[a * 3]).sum();
    let mut z0 = q0.clone();
    for bead in z0.chunks_exact_mut(d) {
        for c in 0..3 {
            let com: f64 = (0..ATOMS)
                .map(|a| mass[a * 3] * bead[a * 3 + c] * ring.inv_root[a * 3])
                .sum::<f64>()
                / total;
            for a in 0..ATOMS {
                bead[a * 3 + c] -= com * ring.root[a * 3];
            }
        }
    }
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let hydrogens = [0usize, 2, 3, 4, 5];
    let mut cycles = Vec::new();
    for a in 0..hydrogens.len() {
        for b in a + 1..hydrogens.len() {
            for c in b + 1..hydrogens.len() {
                let tr = [hydrogens[a], hydrogens[b], hydrogens[c]];
                let mut perm = [0, 1, 2, 3, 4, 5];
                perm[tr[0]] = tr[2];
                perm[tr[1]] = tr[0];
                perm[tr[2]] = tr[1];
                let moved = apply_operation(&z0, d, &perm, &identity);
                let (r, res) = procrustes_rotation(&moved, &z0, false)
                    .unwrap_or_else(|error| panic!("Procrustes: {error}"));
                cycles.push((res, tr, perm, r));
            }
        }
    }
    cycles.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (cycle_error, tr, perm, rot) = cycles[0];
    let next_cycle_error = cycles[1].0;
    let mut mperm = [0, 1, 2, 3, 4, 5];
    mperm.swap(tr[0], tr[1]);
    let moved = apply_operation(&z0, d, &mperm, &identity);
    let (mir, mirror_error) = procrustes_rotation(&moved, &z0, true)
        .unwrap_or_else(|error| panic!("Procrustes: {error}"));

    // ‖S H Sᵀ − H‖_F / ‖H‖_F for both operations.
    let conjugated = |perm: &[usize; ATOMS], r: &[f64; 9]| -> f64 {
        let apply_columns = |a: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; nd * nd];
            for c in 0..nd {
                let moved = apply_operation(&column(a, nd, nd, c), d, perm, r);
                for (row, v) in moved.iter().enumerate() {
                    out[row * nd + c] = *v;
                }
            }
            out
        };
        let transpose = |a: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; nd * nd];
            for r in 0..nd {
                for c in 0..nd {
                    out[c * nd + r] = a[r * nd + c];
                }
            }
            out
        };
        let sh = apply_columns(&hp_flat);
        let shst = transpose(&apply_columns(&transpose(&sh)));
        let diff: f64 = shst
            .iter()
            .zip(&hp_flat)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        diff / hp_flat.iter().map(|v| v * v).sum::<f64>().sqrt()
    };
    let commutator_rotation = conjugated(&perm, &rot);
    let commutator_mirror = conjugated(&mperm, &mir);

    let low: Vec<Vec<f64>> = (0..5).map(|k| column(&vecs, nd, nd, kept[k])).collect();
    let representation = |perm: &[usize; ATOMS], r: &[f64; 9]| -> Vec<Vec<f64>> {
        let moved: Vec<Vec<f64>> = low.iter().map(|v| apply_operation(v, d, perm, r)).collect();
        low.iter()
            .map(|a| moved.iter().map(|b| dot(a, b)).collect())
            .collect()
    };
    let rep_rotation = representation(&perm, &rot);
    let rep_mirror = representation(&mperm, &mir);
    let character =
        |rep: &[Vec<f64>], modes: &[usize]| -> f64 { modes.iter().map(|&k| rep[k][k]).sum() };

    // Doublet frame with the first axis even under the mirror.
    let (m11, m12) = (
        rep_mirror[1][1],
        0.5 * (rep_mirror[1][2] + rep_mirror[2][1]),
    );
    let half_angle = 0.5 * rgsafemath_core::atan2_certified(m12, m11);
    let (c, s) = (
        rgsafemath_core::cos_certified(half_angle),
        rgsafemath_core::sin_certified(half_angle),
    );
    let e1: Vec<f64> = low[1]
        .iter()
        .zip(&low[2])
        .map(|(a, b)| c * a + s * b)
        .collect();
    let e2: Vec<f64> = low[1]
        .iter()
        .zip(&low[2])
        .map(|(a, b)| -s * a + c * b)
        .collect();
    let lam_soft = 0.5 * (lam[1] + lam[2]);
    let rth = 1.0 / lam_soft.sqrt();

    // Hard frame: every kept mode but the doublet.
    let hard: Vec<usize> = std::iter::once(0).chain(3..kept.len()).collect();
    let nh = hard.len();
    let mut f = Array2::<f64>::zeros((nd, nh));
    for (j, &k) in hard.iter().enumerate() {
        for r in 0..nd {
            f[[r, j]] = vecs[r * nd + kept[k]];
        }
    }
    let lam_hard: Vec<f64> = hard.iter().map(|&k| lam[k]).collect();
    let log_hard: f64 = lam_hard
        .iter()
        .map(|v| rgsafemath_core::ln_certified(v.abs()))
        .sum();
    let hard_solve = |t: &[f64]| -> Vec<f64> {
        let mut y = f.t().dot(&Array1::from(t.to_vec()));
        for (v, l) in y.iter_mut().zip(&lam_hard) {
            *v /= l;
        }
        f.dot(&y).to_vec()
    };
    let direction = |theta: f64| -> Vec<f64> {
        e1.iter()
            .zip(&e2)
            .map(|(a, b)| {
                rgsafemath_core::cos_certified(theta) * a
                    + rgsafemath_core::sin_certified(theta) * b
            })
            .collect()
    };
    let shifted = |q: &[f64], step: f64, v: &[f64]| -> Vec<f64> {
        q.iter().zip(v).map(|(a, b)| a + step * b).collect()
    };

    // Cubic and hard-relaxed quartic from differences of the ring gradient.
    let mut jet_levels = Vec::new();
    let mut effective = Vec::new();
    let mut third_axis = 0.0;
    for level in 3..=7 {
        let step = rth / f64::from(1u32 << level);
        let mut rows = Vec::new();
        let mut sum = 0.0;
        for k in 0..12 {
            let theta = PI * k as f64 / 6.0;
            let v = direction(theta);
            let gp = ring.action_gradient(&shifted(&q0, step, &v)).1;
            let gp2 = ring.action_gradient(&shifted(&q0, 2.0 * step, &v)).1;
            let gm = ring.action_gradient(&shifted(&q0, -step, &v)).1;
            let gm2 = ring.action_gradient(&shifted(&q0, -2.0 * step, &v)).1;
            let t: Vec<f64> = (0..nd)
                .map(|i| {
                    (-gp2[i] + 16.0 * gp[i] - 30.0 * g0[i] + 16.0 * gm[i] - gm2[i])
                        / (12.0 * step * step)
                })
                .collect();
            let q4: Vec<f64> = (0..nd)
                .map(|i| (-gm2[i] + 2.0 * gm[i] - 2.0 * gp[i] + gp2[i]) / (2.0 * step.powi(3)))
                .collect();
            let third = dot(&t, &v);
            let bare = dot(&q4, &v);
            let relax = -3.0 * dot(&t, &hard_solve(&t));
            if level == 7 && k == 0 {
                third_axis = third;
            }
            sum += bare + relax;
            rows.push(json!({
                "theta": theta, "h": step, "third": third,
                "D4_bare": bare, "D4_relax": relax, "D4_effective": bare + relax,
            }));
        }
        effective.push(sum / 12.0);
        jet_levels.push(rows);
    }
    let fine = effective[effective.len() - 1];
    let coarse = effective[effective.len() - 2];
    let cubic = third_axis / 6.0;
    let quartic = (4.0 * fine - coarse) / 3.0 / 24.0;
    let d4_bare_mean = {
        let rows = jet_levels.last().expect("jet level");
        rows.iter()
            .map(|r| r["D4_bare"].as_f64().expect("number"))
            .sum::<f64>()
            / 12.0
    };
    let jet = C3vDoubletJet::new(lam_soft, cubic, quartic);
    let carrier = jet.as_ref().ok().and_then(|j| j.carrier(1.0, 1e-12).ok());

    // Hard-stationary continuation over the disk.
    let kt = {
        let mut kf = Array2::<f64>::zeros((nd, nh));
        for i in 0..n {
            let prev = (i + n - 1) % n;
            let next = (i + 1) % n;
            for a in 0..d {
                for j in 0..nh {
                    kf[[i * d + a, j]] = spring
                        * (2.0 * f[[i * d + a, j]] - f[[prev * d + a, j]] - f[[next * d + a, j]]);
                }
            }
        }
        f.t().dot(&kf) * dt
    };
    let hard_hessian = |ring: &mut Ring, t: &[f64]| -> Vec<f64> {
        let blocks = ring.bead_blocks(t);
        let mut wf = Array2::<f64>::zeros((nd, nh));
        for (i, bead) in blocks.iter().enumerate().take(n) {
            let block = Array2::from_shape_vec((d, d), bead.clone()).expect("block");
            let rows = f.slice(ndarray::s![i * d..(i + 1) * d, ..]);
            wf.slice_mut(ndarray::s![i * d..(i + 1) * d, ..])
                .assign(&block.dot(&rows));
        }
        let a = &kt + &(f.t().dot(&wf) * dt);
        let mut out = vec![0.0; nh * nh];
        for r in 0..nh {
            for c in 0..nh {
                out[r * nh + c] = 0.5 * (a[[r, c]] + a[[c, r]]);
            }
        }
        out
    };
    let hard_gradient = |ring: &mut Ring, t: &[f64]| -> (f64, Vec<f64>) {
        let (s, g) = ring.action_gradient(t);
        (s, f.t().dot(&Array1::from(g)).to_vec())
    };
    let gauge = |ring: &Ring, t: &[f64]| -> (f64, f64) {
        let g = Array2::from_shape_vec((nd, GAUGE), ring.generators(t)).expect("generators");
        let small = ua.t().dot(&g);
        slogdet(&small.iter().copied().collect::<Vec<f64>>(), GAUGE)
    };
    let gauge0 = gauge(&ring, &q0);

    let radii: Vec<f64> = (0..n_radial)
        .map(|i| disk * i as f64 / (n_radial - 1) as f64)
        .collect();
    let angles: Vec<f64> = (0..n_angular)
        .map(|i| PI / 3.0 * i as f64 / (n_angular - 1) as f64)
        .collect();
    let mut chart: Vec<Vec<serde_json::Value>> = Vec::new();
    let mut table = vec![vec![[0.0f64; 3]; n_radial]; n_angular];
    let mut compatible_all = true;
    let mut max_hard_residual: f64 = 0.0;
    for (ia, &theta) in angles.iter().enumerate() {
        let v = direction(theta);
        let mut z = vec![0.0; nd];
        let mut rows = Vec::new();
        for (ir, &s) in radii.iter().enumerate() {
            let t = shifted(&q0, rth * s, &v);
            let at = |z: &[f64]| -> Vec<f64> { t.iter().zip(z).map(|(a, b)| a + b).collect() };
            let mut iterations = 0;
            for k in 0..12 {
                iterations = k;
                let (_, old) = hard_gradient(&mut ring, &at(&z));
                if inf_norm(&old) < 1e-10 {
                    break;
                }
                let norm = dot(&old, &old).sqrt();
                let hess = hard_hessian(&mut ring, &at(&z));
                let rhs: Vec<f64> = old.iter().map(|v| -v).collect();
                let step = dense_solve(&hess, nh, &rhs)
                    .unwrap_or_else(|error| panic!("hard solve: {error}"));
                let dz = f.dot(&Array1::from(step)).to_vec();
                let mut accepted = false;
                for j in 0..13 {
                    let scale = 0.5f64.powi(j);
                    let trial: Vec<f64> = z.iter().zip(&dz).map(|(a, b)| a + scale * b).collect();
                    let (_, g) = hard_gradient(&mut ring, &at(&trial));
                    if dot(&g, &g).sqrt() < norm {
                        z = trial;
                        accepted = true;
                        break;
                    }
                }
                if !accepted {
                    break;
                }
            }
            let point = at(&z);
            let (action, g) = hard_gradient(&mut ring, &point);
            let hard_error = inf_norm(&g);
            let hess = hard_hessian(&mut ring, &point);
            let (logdet, negative) = ldl_logabs_inertia(&hess, nh, 0.0)
                .unwrap_or_else(|error| panic!("hard inertia: {error}"));
            let (gauge_sign, gauge_log) = gauge(&ring, &point);
            let compatible = negative == 1 && hard_error < 1e-9 && gauge_sign == gauge0.0;
            let row = [
                action - s0,
                -0.5 * (logdet - log_hard),
                gauge_log - gauge0.1,
            ];
            table[ia][ir] = row;
            max_hard_residual = max_hard_residual.max(hard_error);
            rows.push(json!({
                "angle": theta, "s": s, "iterations": iterations,
                "hard_error": hard_error, "hard_neg": negative,
                "sign_gauge": gauge_sign, "compatible": compatible,
                "S": row[0], "log_amp": row[1], "log_gauge": row[2],
            }));
            if !compatible {
                compatible_all = false;
                break;
            }
        }
        chart.push(rows);
        if !compatible_all {
            break;
        }
    }

    // Simpson over s and θ, relative to the harmonic doublet ∫ s e^{−s²/2} ds = 1.
    let mut disk_integrals = serde_json::Map::new();
    if compatible_all {
        for (rs, ts) in [(1usize, 1usize), (2, 2), (4, 2)] {
            let ri: Vec<usize> = (0..n_radial).step_by(rs).collect();
            let ti: Vec<usize> = (0..n_angular).step_by(ts).collect();
            let hs = radii[ri[1]] - radii[ri[0]];
            let ht = angles[ti[1]] - angles[ti[0]];
            let integral = |weight: &dyn Fn(&[f64; 3]) -> f64| -> f64 {
                let inner: Vec<f64> = ti
                    .iter()
                    .map(|&ia| {
                        let fs: Vec<f64> = ri
                            .iter()
                            .map(|&ir| {
                                radii[ir] * rgsafemath_core::exp_certified(weight(&table[ia][ir]))
                            })
                            .collect();
                        simpson_uniform(&fs, hs).expect("radial Simpson")
                    })
                    .collect();
                simpson_uniform(&inner, ht).expect("angular Simpson") / (PI / 3.0)
            };
            disk_integrals.insert(
                format!("{}x{}", ri.len(), ti.len()),
                json!({
                    "action": integral(&|r| -r[0]),
                    "hard": integral(&|r| -r[0] + r[1]),
                    "hard_and_gauge": integral(&|r| -r[0] + r[1] + r[2]),
                }),
            );
        }
    }
    let outer: Vec<f64> = table.iter().map(|row| row[n_radial - 1][0]).collect();

    println!(
        "{}",
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "temperature_K": temperature,
            "kb": kb,
            "beta": beta,
            "beads": n,
            "ring": {
                "log_kappa": rung.log_kappa,
                "action": rung.action,
                "gradient": rung.gradient,
                "newton_steps": rung.newton_steps,
                "negative_even": rung.negative.0,
                "negative_odd": rung.negative.1,
            },
            "action_over_hbar": s0,
            "projected_stationarity": stationarity,
            "eigenvalues": lam[..8].to_vec(),
            "symmetry": {
                "cycle": tr,
                "cycle_error": cycle_error,
                "next_cycle_error": next_cycle_error,
                "mirror_swap": [tr[0], tr[1]],
                "mirror_error": mirror_error,
                "commutator_rotation": commutator_rotation,
                "commutator_mirror": commutator_mirror,
                "character_rotation": {
                    "unstable": character(&rep_rotation, &[0]),
                    "doublet": character(&rep_rotation, &[1, 2]),
                },
                "character_mirror": {
                    "unstable": character(&rep_mirror, &[0]),
                    "doublet": character(&rep_mirror, &[1, 2]),
                },
                "unstable_doublet_mixing": [
                    rep_rotation[0][1].abs().max(rep_rotation[0][2].abs()),
                    rep_mirror[0][1].abs().max(rep_mirror[0][2].abs()),
                ],
            },
            "doublet": {
                "lambda": [lam[1], lam[2]],
                "lambda_soft": lam_soft,
                "r_thermal": rth,
                "cubic": cubic,
                "quartic": quartic,
                "D4_bare": d4_bare_mean,
                "D4_effective": [coarse, fine],
                "scaled_cubic": cubic * rth.powi(3),
                "scaled_quartic": quartic * rth.powi(4),
                "hard_negative": lam[0],
                "hard_min_positive": lam[3],
                "quartic_to_harmonic": carrier.and_then(|c| c.ratio_to_harmonic),
                "quartic_relative_tail": carrier.map(|c| c.relative_tail),
                "outer_stationary_point": jet.as_ref().ok().map(|j| j.has_outer_stationary_point()),
                "refused": jet.as_ref().err().map(|e| e.to_string()),
            },
            "disk": {
                "radius": disk,
                "radial": n_radial,
                "angular": n_angular,
                "compatible": compatible_all,
                "max_hard_residual": max_hard_residual,
                "action_at_outer": [
                    outer.iter().copied().fold(f64::INFINITY, f64::min),
                    outer.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                ],
                "integrals": disk_integrals,
            },
            "calls": { "gradients": ring.gradients, "products": ring.products },
            "jet": jet_levels,
            "chart": chart,
        })
    );
}
