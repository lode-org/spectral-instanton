//! Accuracy and scaling of the nonexpansive Green transfer.
//!
//! Prints `check` lines comparing the transfer with a dense contraction on
//! small chains, `serial` lines timing the one-pass contraction against the
//! chain length, and `strong` lines timing the chunked contraction at a
//! fixed length against the thread count.
#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use spectral_instanton::{ChainNode, GreenTransfer, SignedBorder};
use std::time::Instant;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }
}

fn symmetric(rng: &mut Lcg, d: usize, order: u32) -> Vec<f64> {
    let size = d.pow(order);
    let raw: Vec<f64> = (0..size).map(|_| rng.next()).collect();
    (0..size)
        .map(|idx| {
            let mut digits: Vec<usize> = (0..order).map(|k| (idx / d.pow(k)) % d).collect();
            digits.sort_unstable();
            raw[digits.iter().rev().fold(0, |acc, &x| acc * d + x)]
        })
        .collect()
}

/// The discretised `−ẍ + Ω²x` on a cycle of `n` steps of `h` in a frame
/// that rotates from node to node, with random symmetric vertices.
fn chain(rng: &mut Lcg, d: usize, n: usize, h: f64) -> Vec<ChainNode> {
    (0..n)
        .map(|i| {
            let mut diagonal = vec![0.0; d * d];
            for a in 0..d {
                for b in 0..a {
                    let x = 0.05 * rng.next();
                    diagonal[a * d + b] = x;
                    diagonal[b * d + a] = x;
                }
                diagonal[a * d + a] = 2.0 / (h * h) + 1.0 + 0.5 * a as f64;
            }
            // K_i = −Q_i/h² with Q_i = (I − S)^{−1}(I + S) orthogonal, S
            // antisymmetric: a frame that turns from node to node, and
            // H ⪰ Ω² for every h and d.
            let mut skew = vec![0.0; d * d];
            for a in 0..d {
                for b in 0..a {
                    let x = 0.05 * rng.next() * ((i % 3) as f64);
                    skew[a * d + b] = x;
                    skew[b * d + a] = -x;
                }
            }
            let mut minus = vec![0.0; d * d];
            for a in 0..d {
                for b in 0..d {
                    minus[a * d + b] = if a == b { 1.0 } else { 0.0 } - skew[a * d + b];
                }
            }
            let inv = inverse(minus, d);
            let mut coupling = vec![0.0; d * d];
            for a in 0..d {
                for b in 0..d {
                    let mut q = inv[a * d + b];
                    for c in 0..d {
                        q += inv[a * d + c] * skew[c * d + b];
                    }
                    coupling[a * d + b] = -q / (h * h);
                }
            }
            ChainNode {
                diagonal,
                coupling,
                cubic: symmetric(rng, d, 3),
                quartic: symmetric(rng, d, 4),
            }
        })
        .collect()
}

/// Gauss–Jordan inverse with partial pivoting, for the small checks.
fn inverse(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&x, &y| a[x * n + col].abs().total_cmp(&a[y * n + col].abs()))
            .unwrap();
        for k in 0..n {
            a.swap(col * n + k, pivot * n + k);
            inv.swap(col * n + k, pivot * n + k);
        }
        let p = a[col * n + col];
        for k in 0..n {
            a[col * n + k] /= p;
            inv[col * n + k] /= p;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let f = a[row * n + col];
            if f == 0.0 {
                continue;
            }
            for k in 0..n {
                a[row * n + k] -= f * a[col * n + k];
                inv[row * n + k] -= f * inv[col * n + k];
            }
        }
    }
    inv
}

fn dense(d: usize, nodes: &[ChainNode], border: &SignedBorder) -> (f64, f64, f64) {
    let n = nodes.len();
    let dim = n * d;
    let mut h = vec![0.0; dim * dim];
    for i in 0..n {
        for a in 0..d {
            for b in 0..d {
                h[(i * d + a) * dim + i * d + b] = nodes[i].diagonal[a * d + b];
            }
        }
        let next = (i + 1) % n;
        for a in 0..d {
            for b in 0..d {
                let k = nodes[i].coupling[a * d + b];
                h[(i * d + a) * dim + next * d + b] += k;
                h[(next * d + b) * dim + i * d + a] += k;
            }
        }
    }
    let mut g = inverse(h, dim);
    let k = border.signs.len();
    for i in 0..n {
        for j in 0..n {
            for a in 0..d {
                for b in 0..d {
                    let s: f64 = (0..k)
                        .map(|c| {
                            border.signs[c] * border.rows[i][a * k + c] * border.rows[j][b * k + c]
                        })
                        .sum();
                    g[(i * d + a) * dim + j * d + b] += s;
                }
            }
        }
    }
    let gg = |i: usize, a: usize, j: usize, b: usize| g[(i * d + a) * dim + j * d + b];
    let (mut q, mut u, mut t) = (0.0, 0.0, 0.0);
    let mut v = vec![0.0; dim];
    for i in 0..n {
        let nd = &nodes[i];
        for a in 0..d {
            for b in 0..d {
                for c in 0..d {
                    v[i * d + a] += nd.cubic[(a * d + b) * d + c] * gg(i, b, i, c);
                    for e in 0..d {
                        q += nd.quartic[((a * d + b) * d + c) * d + e]
                            * gg(i, a, i, b)
                            * gg(i, c, i, e);
                    }
                }
            }
        }
    }
    for i in 0..dim {
        for j in 0..dim {
            u += v[i] * g[i * dim + j] * v[j];
        }
    }
    for i in 0..n {
        for j in 0..n {
            for a in 0..d {
                for b in 0..d {
                    for c in 0..d {
                        let t1 = nodes[i].cubic[(a * d + b) * d + c];
                        for x in 0..d {
                            for y in 0..d {
                                for z in 0..d {
                                    t += t1
                                        * nodes[j].cubic[(x * d + y) * d + z]
                                        * gg(i, a, j, x)
                                        * gg(i, b, j, y)
                                        * gg(i, c, j, z);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (q, u, t)
}

fn border(rng: &mut Lcg, d: usize, n: usize) -> SignedBorder {
    SignedBorder {
        rows: (0..n)
            .map(|_| (0..2 * d).map(|_| 0.1 * rng.next()).collect())
            .collect(),
        signs: vec![1.0, -1.0],
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let d: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(12);
    let top: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32768);
    let mut rng = Lcg(2026);

    for (dd, n) in [(2, 64), (4, 32), (6, 24)] {
        let nodes = chain(&mut rng, dd, n, 0.2);
        let bd = border(&mut rng, dd, n);
        let gt = GreenTransfer::new(dd, &nodes, true, Some(&bd)).unwrap();
        let fast = gt.contract(&nodes).unwrap();
        let (q, u, t) = dense(dd, &nodes, &bd);
        println!(
            "check d={dd} n={n} quartic_gap={:.3e} tadpole_gap={:.3e} sunset_gap={:.3e} norm_sq={:.17} anchor={:.3e}",
            ((fast.quartic - q) / q).abs(),
            ((fast.tadpole - u) / u).abs(),
            ((fast.sunset - t) / t).abs(),
            gt.transfer_norm_sq,
            gt.anchor_conditioning
        );
    }

    let mut n = 512;
    while n <= top {
        let nodes = chain(&mut rng, d, n, 8.0 / n as f64);
        let start = Instant::now();
        let gt = GreenTransfer::new(d, &nodes, true, None).unwrap();
        let factor = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let one = gt.contract(&nodes).unwrap();
        let contract = start.elapsed().as_secs_f64();
        println!(
            "serial d={d} r={} n={n} factor_s={factor:.6} contract_s={contract:.6} gamma={:.12e} sunset={:.12e} norm_sq={:.17} dense_gib={:.3}",
            gt.r,
            one.gamma,
            one.sunset,
            gt.transfer_norm_sq,
            ((n * d) as f64).powi(2) * 8.0 / (1u64 << 30) as f64
        );
        n *= 4;
    }

    let nodes = chain(&mut rng, d, top, 8.0 / top as f64);
    let gt = GreenTransfer::new(d, &nodes, true, None).unwrap();
    let reference = gt.contract(&nodes).unwrap();
    let max = std::thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(1);
    // Powers of two, then the whole node when it is not one.
    let mut counts: Vec<usize> = std::iter::successors(Some(1usize), |t| Some(t * 2))
        .take_while(|&t| t <= max)
        .collect();
    if *counts.last().expect("one thread") != max {
        counts.push(max);
    }
    // The best of three runs, so a stray interrupt does not set the row.
    let best_of = |threads: usize, gt: &GreenTransfer, nodes: &[ChainNode]| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut best = f64::INFINITY;
        let mut out = None;
        for _ in 0..3 {
            let start = Instant::now();
            let many = pool
                .install(|| gt.contract_chunked(nodes, threads))
                .unwrap();
            best = best.min(start.elapsed().as_secs_f64());
            out = Some(many);
        }
        (best, out.expect("three runs"))
    };
    for &threads in &counts {
        let (wall, many) = best_of(threads, &gt, &nodes);
        println!(
            "strong d={d} n={top} threads={threads} wall_s={wall:.6} sunset_gap={:.3e} gamma_gap={:.3e}",
            ((many.sunset - reference.sunset) / reference.sunset).abs(),
            ((many.gamma - reference.gamma) / reference.gamma).abs()
        );
    }
    drop((nodes, gt));

    // Weak scaling: a fixed number of nodes per thread.
    let per: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1024);
    for &threads in &counts {
        let n = per * threads;
        let nodes = chain(&mut rng, d, n, 8.0 / n as f64);
        let gt = GreenTransfer::new(d, &nodes, true, None).unwrap();
        let (wall, many) = best_of(threads, &gt, &nodes);
        println!(
            "weak d={d} n={n} per={per} threads={threads} wall_s={wall:.6} gamma={:.12e}",
            many.gamma
        );
    }
}
