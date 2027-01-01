//! Evidence record for the projected NLO kernel, the reaction-measure
//! bracket, scattering composition, resonant blocks and the ordered loop
//! contraction, and the saddle normal form built from fourth-order jets.
//! Prints one JSON object.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use serde_json::json;
use spectral_instanton::{
    coherent_range, compression_rank, delta_barrier, free_segment, lanczos, log_laplace,
    logistic_transmission, ordered_loops, phase_averaged, projected_nlo, thermal_bracket,
    thermal_coefficients, ActionChart, Amplitude, Jet, JetSource, NloOptions, NloResult,
    ResonantBlock, Sample, SiError,
};
use spectral_instanton::{
    gauss_legendre_rule, matched_thermal, saddle_normal_form, NormalForm, Primitive,
};
use std::time::Instant;

/// `S = ½(h₀x² + h₁y²) + (t/6)(x³ + 3xy²) + (q/24)(x² + y²)²`, amplitude
/// `A = 1 + a x + ½ b x²`.
const H: [f64; 2] = [1.0, 1.7];
const T: f64 = 0.6;
const Q: f64 = 1.2;
const A1: f64 = 0.4;
const A2: f64 = 0.3;

fn action(x: f64, y: f64) -> f64 {
    let r2 = x * x + y * y;
    0.5 * (H[0] * x * x + H[1] * y * y)
        + T / 6.0 * (x * x * x + 3.0 * x * y * y)
        + Q / 24.0 * r2 * r2
}

struct Model;

impl ActionChart for Model {
    fn dimension(&self) -> usize {
        2
    }
    fn source(&self) -> JetSource {
        JetSource::Analytic
    }
    fn gradient(&mut self) -> NloResult<Vec<f64>> {
        Ok(vec![0.0, 0.0])
    }
    fn directional(&mut self, v: &[f64]) -> NloResult<Jet> {
        // At the origin: D3 S(v,v,·) and D4 S(v,v,v,·) of the polynomial.
        let (a, b) = (v[0], v[1]);
        let cubic = vec![T * (a * a + b * b), T * 2.0 * a * b];
        let r2 = a * a + b * b;
        let quartic = vec![Q * r2 * a, Q * r2 * b];
        Ok(Jet {
            value: vec![H[0] * a, H[1] * b],
            cubic,
            quartic,
        })
    }
}

fn nlo_ladder() -> serde_json::Value {
    let amplitude = Amplitude {
        value: 1.0,
        gradient: vec![A1, 0.0],
        hessian: vec![vec![A2, 0.0], vec![0.0, 0.0]],
    };
    let z = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let r = projected_nlo(&mut Model, &z, &amplitude, NloOptions::default()).unwrap();
    let gamma = r.terms.total();
    let gauss_norm = |hbar: f64| 2.0 * std::f64::consts::PI * hbar / (H[0] * H[1]).sqrt();
    let mut rows = Vec::new();
    for hbar in [0.04_f64, 0.02, 0.01, 0.005] {
        let half = 12.0 * hbar.sqrt();
        let n = 801;
        let step = 2.0 * half / (n - 1) as f64;
        let mut sum = 0.0;
        for i in 0..n {
            let x = -half + step * i as f64;
            for j in 0..n {
                let y = -half + step * j as f64;
                sum += (1.0 + A1 * x + 0.5 * A2 * x * x)
                    * rgsafemath_core::exp_certified(-action(x, y) / hbar);
            }
        }
        let log_ratio = rgsafemath_core::ln_certified(sum * step * step / gauss_norm(hbar));
        rows.push(json!({
            "hbar": hbar,
            "log_ratio": log_ratio,
            "nlo": hbar * gamma,
            "residual": log_ratio - hbar * gamma,
        }));
    }
    json!({
        "terms": r.terms.array(),
        "gamma": gamma,
        "directional_calls": r.diagnostics.directional_calls,
        "ladder": rows,
    })
}

fn measure_record() -> serde_json::Value {
    let (g1, g2, length) = (3.0, 7.0, 16.0);
    let (count, kmax) = (5344usize, 8.0);
    let dk = kmax / count as f64;
    let (x, w): (Vec<f64>, Vec<f64>) = (0..count)
        .map(|i| {
            let k = (i as f64 + 0.5) * dk;
            let t = delta_barrier(k, g1)
                .then(free_segment(k, length))
                .then(delta_barrier(k, g2))
                .transmission();
            (k * k, 2.0 * k * t * dk)
        })
        .collect();
    let jacobi = lanczos(&x, &w, 64).unwrap();
    let betas = [0.2, 0.5, 1.0, 2.0];
    let ranks: Vec<_> = betas
        .iter()
        .map(|&b| {
            json!({
                "beta": b,
                "rank": compression_rank(&jacobi, 0.0, &[b], 1e-3).unwrap(),
            })
        })
        .collect();
    let mut brackets = Vec::new();
    for m in [4, 8, 16, 32] {
        for &beta in &betas {
            let exact = log_laplace(&x, &w, beta);
            let (lo, hi) = thermal_bracket(&jacobi, m, 0.0, beta).unwrap();
            brackets.push(json!({
                "rank": m, "beta": beta,
                "lower": rgsafemath_core::expm1_certified(lo - exact), "upper": rgsafemath_core::expm1_certified(hi - exact),
                "holds": lo <= exact + 1e-12 && hi >= exact - 1e-12,
            }));
        }
    }
    json!({"masses": count, "lanczos": jacobi.rank(), "ranks": ranks, "brackets": brackets})
}

fn composition_record() -> serde_json::Value {
    let (k, g) = (1.0, 6.0);
    let t1 = delta_barrier(k, g).transmission();
    let (lo, hi) = coherent_range(t1, t1);
    let samples: Vec<f64> = (0..100_000)
        .map(|i| {
            let l = 4.0 + i as f64 * std::f64::consts::PI / 100_000.0;
            delta_barrier(k, g)
                .then(free_segment(k, l))
                .then(delta_barrier(k, g))
                .transmission()
        })
        .collect();
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    json!({
        "local_transmission": t1,
        "resonant": samples.iter().cloned().fold(0.0_f64, f64::max),
        "antiresonant": samples.iter().cloned().fold(1.0_f64, f64::min),
        "coherent_range": [lo, hi],
        "phase_mean": mean,
        "series_resistance": phase_averaged(t1, t1),
    })
}

/// Eigenvalues of a symmetric 2×2 matrix, ascending.
fn eig2(m: [f64; 4]) -> [f64; 2] {
    let half = 0.5 * (m[0] + m[3]);
    let rad = (0.25 * (m[0] - m[3]).powi(2) + m[1] * m[1]).sqrt();
    [half - rad, half + rad]
}

/// Energy and the `A`, `B`, `D` matrices of a 2×2 block, row-major.
type Block2 = (f64, [f64; 4], [f64; 4], [f64; 4]);

fn resonant_record() -> serde_json::Value {
    let lambda = 1.1;
    // Two noncommuting 2×2 blocks and one singlet.
    let blocks: [Block2; 2] = [
        (
            1.35,
            [0.4, 0.3, 0.3, -0.2],
            [0.1, -0.25, -0.25, 0.35],
            [-0.3, 0.15, 0.15, 0.2],
        ),
        (
            2.25,
            [-0.15, 0.2, 0.2, 0.3],
            [0.3, 0.1, 0.1, -0.4],
            [0.2, -0.3, -0.3, 0.1],
        ),
    ];
    let singlet = (0.45, 0.375, -0.05, -0.09);
    let exact = |e: f64, hbar: f64| -> f64 {
        let root = |g: &dyn Fn(f64) -> f64, i0: f64| {
            let (mut lo, mut hi) = (i0 - 2.0, i0 + 2.0);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if g(mid) > 0.0 {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            logistic_transmission(0.5 * (lo + hi))
        };
        let mut total = 0.0;
        let (s, a, b, d) = singlet;
        total += root(
            &|i: f64| e - s - lambda * i - hbar * (a * i * i + b * i + d),
            (e - s) / lambda,
        );
        for (s, a, b, d) in blocks {
            for k in 0..2 {
                let g = |i: f64| {
                    let q = [0, 1, 2, 3].map(|p| a[p] * i * i + b[p] * i + d[p]);
                    e - s - lambda * i - hbar * eig2(q)[k]
                };
                total += root(&g, (e - s) / lambda);
            }
        }
        total
    };
    let traces: Vec<ResonantBlock> = std::iter::once(ResonantBlock {
        energy: singlet.0,
        degeneracy: 1,
        trace_a: singlet.1,
        trace_b: singlet.2,
        trace_d: singlet.3,
    })
    .chain(blocks.iter().map(|(s, a, b, d)| ResonantBlock {
        energy: *s,
        degeneracy: 2,
        trace_a: a[0] + a[3],
        trace_b: b[0] + b[3],
        trace_d: d[0] + d[3],
    }))
    .collect();
    let mut rows = Vec::new();
    for hbar in [0.12, 0.06, 0.03, 0.015] {
        let (mut lo_err, mut nlo_err) = (0.0_f64, 0.0_f64);
        for e in [0.2, 0.9, 1.6, 2.4] {
            let reference = exact(e, hbar);
            let lead: f64 = traces.iter().map(|b| b.transmission(e, lambda, 0.0)).sum();
            let nlo: f64 = traces.iter().map(|b| b.transmission(e, lambda, hbar)).sum();
            lo_err = lo_err.max((lead / reference - 1.0).abs());
            nlo_err = nlo_err.max((nlo / reference - 1.0).abs());
        }
        rows.push(json!({"hbar": hbar, "lo": lo_err, "nlo": nlo_err}));
    }
    let thermal: Vec<_> = [0.5, 2.0, 4.0]
        .iter()
        .map(|&tau| {
            let (k0, k1) = thermal_coefficients(&traces, lambda, tau).unwrap();
            json!({"tau": tau, "k0": k0, "k1": k1})
        })
        .collect();
    json!({"lambda": lambda, "ladder": rows, "thermal": thermal})
}

fn loops_record() -> serde_json::Value {
    let (d, r) = (2usize, 2usize);
    let omega = [1.3, 2.9];
    let u = [0.8, -0.6, 0.6, 0.8];
    let build = |n: usize| {
        let mut weights = Vec::with_capacity(n);
        let mut cubic = Vec::with_capacity(n);
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        for k in 0..n {
            let t = (k as f64 + 0.5) / n as f64;
            weights.push(1.0 / n as f64);
            let mut l = vec![0.0; d * r];
            let mut rr = vec![0.0; d * r];
            for i in 0..d {
                for a in 0..r {
                    let w = omega[a];
                    l[i * r + a] = u[i * 2 + a] * rgsafemath_core::sinh_certified(w * t);
                    rr[i * r + a] = u[i * 2 + a] * rgsafemath_core::sinh_certified(w * (1.0 - t))
                        / (w * rgsafemath_core::sinh_certified(w));
                }
            }
            let c = rgsafemath_core::cos_certified(3.0 * t);
            let s = rgsafemath_core::sin_certified(5.0 * t);
            // Symmetric cubic vertex varying along the arc.
            cubic.push(vec![c, s, s, 0.5 * c, s, 0.5 * c, 0.5 * c, -s]);
            left.push(l);
            right.push(rr);
        }
        (weights, cubic, left, right)
    };
    let dense = |w: &[f64], cubic: &[Vec<f64>], left: &[Vec<f64>], right: &[Vec<f64>]| {
        let n = w.len();
        let mut sunset = 0.0;
        for j in 0..n {
            for k in 0..n {
                let (a, b, flip) = if j <= k { (j, k, false) } else { (k, j, true) };
                let mut g = [0.0; 4];
                for i in 0..d {
                    for l in 0..d {
                        let v: f64 = (0..r)
                            .map(|x| left[a][i * r + x] * right[b][l * r + x])
                            .sum();
                        if flip {
                            g[l * d + i] = v
                        } else {
                            g[i * d + l] = v
                        }
                    }
                }
                let mut s = 0.0;
                for p in 0..8 {
                    let (i1, i2, i3) = (p >> 2, (p >> 1) & 1, p & 1);
                    for q in 0..8 {
                        let (l1, l2, l3) = (q >> 2, (q >> 1) & 1, q & 1);
                        s += cubic[j][p]
                            * cubic[k][q]
                            * g[i1 * 2 + l1]
                            * g[i2 * 2 + l2]
                            * g[i3 * 2 + l3];
                    }
                }
                sunset += w[j] * w[k] * s;
            }
        }
        sunset
    };
    let mut rows = Vec::new();
    for n in [128usize, 256, 512, 1024, 65536] {
        let (w, cubic, left, right) = build(n);
        let samples: Vec<Sample> = (0..n)
            .map(|k| Sample {
                weight: w[k],
                cubic: &cubic[k],
                left: &left[k],
                right: &right[k],
            })
            .collect();
        let start = Instant::now();
        let fast = ordered_loops(&samples, d, r);
        let prefix_sec = start.elapsed().as_secs_f64();
        let (dense_sec, gap) = if n <= 1024 {
            let start = Instant::now();
            let slow = dense(&w, &cubic, &left, &right);
            (
                Some(start.elapsed().as_secs_f64()),
                Some((fast.sunset - slow).abs() / slow.abs()),
            )
        } else {
            (None, None)
        };
        rows.push(json!({
            "samples": n, "sunset": fast.sunset, "tadpole": fast.tadpole,
            "prefix_sec": prefix_sec, "dense_sec": dense_sec, "relative_gap": gap,
            "dense_green_bytes": (n as f64).powi(2) * (d * d) as f64 * 8.0,
        }));
    }
    json!({"rank": r, "dimension": d, "rows": rows})
}

/// Row-major symmetric tensor of rank `rank` on `n` coordinates with the
/// value `v` on every permutation of `index`.
fn symmetric(n: usize, rank: usize, index: &[usize], v: f64, out: &mut [f64]) {
    let total = n.pow(rank as u32);
    let mut sorted = index.to_vec();
    sorted.sort_unstable();
    for (flat, slot) in out.iter_mut().enumerate().take(total) {
        let mut idx = Vec::with_capacity(rank);
        let mut rem = flat;
        for _ in 0..rank {
            idx.push(rem % n);
            rem /= n;
        }
        idx.sort_unstable();
        if idx == sorted {
            *slot = v;
        }
    }
}

fn cumulative(nf: &NormalForm, e: f64, hbar: f64) -> (f64, f64) {
    let mut lo = 0.0;
    let mut nlo = 0.0;
    for block in nf.blocks(40) {
        lo += block.transmission(e, nf.lambda, 0.0);
        nlo += block.transmission(e, nf.lambda, hbar);
    }
    (lo, nlo)
}

fn eckart(e_abs: f64, v0: f64, a: f64, hbar: f64) -> f64 {
    let c = std::f64::consts::PI * (2.0 * e_abs).sqrt() / hbar * a;
    let b = 0.5 * std::f64::consts::PI * (8.0 * v0 * a * a / (hbar * hbar) - 1.0).sqrt();
    let ratio = rgsafemath_core::exp_certified(2.0 * (b - c))
        * ((1.0 + rgsafemath_core::exp_certified(-2.0 * b))
            / (1.0 - rgsafemath_core::exp_certified(-2.0 * c)))
        .powi(2);
    1.0 / (1.0 + ratio)
}

fn normal_form_record() -> serde_json::Value {
    let lambda = 2.0_f64.sqrt();
    let hbars = [0.24, 0.12, 0.06, 0.03];
    // Two-dimensional benchmark: exp(−x²) + ω²y²/2 + (g x + k x²) exp(−x²) y².
    let (omega, g, k) = (0.9, 0.12, 0.08);
    let mut t3 = vec![0.0; 8];
    symmetric(2, 3, &[0, 1, 1], 2.0 * g, &mut t3);
    let mut t4 = vec![0.0; 16];
    t4[0] = 12.0;
    symmetric(2, 4, &[0, 0, 1, 1], 4.0 * k, &mut t4);
    let start = Instant::now();
    let nf2 = saddle_normal_form(lambda, &[omega], &t3, &t4).unwrap();
    let build2 = start.elapsed().as_secs_f64();
    let mut rows2 = Vec::new();
    for hbar in hbars {
        for e in [0.0, 0.5, 1.0, 1.5] {
            let (lo, nlo) = cumulative(&nf2, e, hbar);
            rows2.push(json!({"hbar": hbar, "e": e, "lo": lo, "nlo": nlo}));
        }
    }
    // Three-dimensional 1:1 block: exp(−x²) + ω²(y² + w²)/2 + exp(−x²)(k x² y w + q y⁴).
    let (k3, q3) = (0.08, 0.04);
    let c3 = vec![0.0; 27];
    let mut q4 = vec![0.0; 81];
    q4[0] = 12.0;
    symmetric(3, 4, &[1, 1, 1, 1], 24.0 * q3, &mut q4);
    symmetric(3, 4, &[0, 0, 1, 2], 2.0 * k3, &mut q4);
    let nf3 = saddle_normal_form(lambda, &[omega, omega], &c3, &q4).unwrap();
    let mut rows3 = Vec::new();
    for hbar in hbars {
        for e in [0.0, 0.75, 1.5] {
            let (lo, nlo) = cumulative(&nf3, e, hbar);
            rows3.push(json!({"hbar": hbar, "e": e, "lo": lo, "nlo": nlo}));
        }
    }
    // One-dimensional Eckart barrier V₀ sech²(x/a), V₀ = a = 1.
    let nf1 = saddle_normal_form(lambda, &[], &[0.0], &[16.0]).unwrap();
    let single = nf1.channel(&[]);
    let mut rows1 = Vec::new();
    for hbar in [0.16, 0.08, 0.04, 0.02, 0.01] {
        let mut lo_err = 0.0_f64;
        let mut nlo_err = 0.0_f64;
        for e in [-0.6, -0.3, 0.0, 0.3, 0.6] {
            let exact = eckart(1.0 + hbar * e, 1.0, 1.0, hbar);
            lo_err = lo_err.max((single.transmission(e, lambda, 0.0) / exact - 1.0).abs());
            nlo_err = nlo_err.max((single.transmission(e, lambda, hbar) / exact - 1.0).abs());
        }
        rows1.push(json!({"hbar": hbar, "lo": lo_err, "nlo": nlo_err}));
    }
    json!({
        "benchmark": {
            "a": nf2.a, "b": nf2.b[0], "c": nf2.c[0], "d_weyl": nf2.d_weyl, "d": nf2.d,
            "build_seconds": build2, "rows": rows2,
        },
        "resonant": {"block_coupling": nf3.block_coupling, "a": nf3.a, "d": nf3.d, "rows": rows3},
        "eckart": rows1,
    })
}

/// Exact thermal transform `(τ/ħ)∫ e^{τ(V₀−E)/ħ} T(E) dE` of `V₀ sech² x`
/// (V₀ = 1, unit mass) by composite Gauss–Legendre quadrature.
fn eckart_thermal(tau: f64, hbar: f64) -> Result<f64, SiError> {
    let rule = gauss_legendre_rule(20)?;
    let log_t = |e: f64| {
        let c = std::f64::consts::PI * (2.0 * e).sqrt() / hbar;
        let b = 0.5 * std::f64::consts::PI * (8.0 / (hbar * hbar) - 1.0).sqrt();
        let lr = 2.0 * (b - c)
            + 2.0
                * (rgsafemath_core::ln1p_certified(rgsafemath_core::exp_certified(-2.0 * b))
                    - rgsafemath_core::ln_certified(-rgsafemath_core::expm1_certified(-2.0 * c)));
        -(lr.max(0.0) + rgsafemath_core::ln1p_certified(rgsafemath_core::exp_certified(-lr.abs())))
    };
    let mut total = 0.0;
    for (lo, hi, n) in [(1e-14, 1.0, 8000), (1.0, 1.0 + 80.0 * hbar / tau, 4000)] {
        let width = (hi - lo) / n as f64;
        for p in 0..n {
            for (x, w) in rule.nodes.iter().zip(&rule.weights) {
                let e = lo + (p as f64 + 0.5 * (x + 1.0)) * width;
                total += 0.5
                    * w
                    * width
                    * rgsafemath_core::exp_certified(tau * (1.0 - e) / hbar + log_t(e));
            }
        }
    }
    Ok(tau / hbar * total)
}

fn matched_record() -> Result<serde_json::Value, SiError> {
    let lambda = 2.0_f64.sqrt();
    let c = 2.0 * std::f64::consts::PI / lambda;
    let nf = saddle_normal_form(lambda, &[], &[0.0], &[16.0]).unwrap();
    let blocks = vec![nf.channel(&[])];
    let action =
        |d: f64| 2.0 * std::f64::consts::PI * 2.0_f64.sqrt() * (1.0 - (1.0 - d).max(0.0).sqrt());
    let first = std::f64::consts::PI / (4.0 * 2.0_f64.sqrt());
    let one = |_: f64| 1.0;
    let a1 = move |_: f64| first;
    let prim = Primitive {
        action: &action,
        leading: &one,
        first: &a1,
        depth: 1.0 - 1e-12,
    };
    let ratios = [0.8, 0.9, 0.95, 0.99, 1.0, 1.01, 1.05, 1.1, 1.15, 1.3];
    let mut rows = Vec::new();
    for hbar in [0.16, 0.08, 0.04, 0.02] {
        for r in ratios {
            let tau = r * c;
            let exact = eckart_thermal(tau, hbar)?;
            let k = matched_thermal(&blocks, lambda, tau, hbar, &prim, 8000).unwrap();
            let qnf = thermal_coefficients(&blocks, lambda, tau)
                .ok()
                .map(|(k0, k1)| (k0 + hbar * k1) / exact - 1.0);
            rows.push(json!({
                "hbar": hbar, "ratio": r, "exact": exact,
                "matched": k.total / exact - 1.0,
                "leading": k.leading / exact - 1.0,
                "qnf": qnf,
            }));
        }
    }
    Ok(json!({"lambda": lambda, "rows": rows}))
}

fn main() -> Result<(), SiError> {
    let record = json!({
        "projected_nlo": nlo_ladder(),
        "reaction_measure": measure_record(),
        "composition": composition_record(),
        "resonant_blocks": resonant_record(),
        "ordered_loops": loops_record(),
        "normal_form": normal_form_record(),
        "matched_thermal": matched_record()?,
    });
    println!("{}", serde_json::to_string_pretty(&record).unwrap());
    Ok(())
}
