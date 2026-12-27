//! Block-circulant log-determinants and the 1/N^2 bead tail.
//!
//! A ring with the same bead Hessian on every bead is block-circulant. Its
//! determinant is the product of the Fourier symbols
//! `H + 4 spring sin^2(theta/2) I`. A low-rank change of those bead Hessians
//! is a Fredholm determinant on the perturbation, by the matrix-determinant
//! lemma, and does not assemble the `P n` matrix. The harmonic bead partition
//! approaches the exact quantum oscillator with an error that starts at
//! `1/N^2`, which is the Szego / Euler-Maclaurin tail of that symbol.

use std::cell::RefCell;

use rgsaddle::eigensolve::relative_zero_tolerance;
use rgsaddle::SaddleError;
use rustfft::num_complex::Complex;
use rustfft::FftPlanner;

use crate::logdet::{dense_logabs, jacobi_sym, tally, Spectrum};
use crate::GenericPesError;
use rgsafemath_core::{hypot_certified, ln_certified, sinpi_certified};

thread_local! {
    static DFT_FORWARD: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
    static DFT_INVERSE: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
}

fn fft_forward_real(values: &[f64]) -> Vec<(f64, f64)> {
    let n = values.len();
    let mut buf: Vec<Complex<f64>> = values.iter().map(|&r| Complex::new(r, 0.0)).collect();
    DFT_FORWARD.with(|p| p.borrow_mut().plan_fft_forward(n).process(&mut buf));
    buf.into_iter().map(|c| (c.re, c.im)).collect()
}

fn fft_inverse_real(mixed: &[(f64, f64)]) -> Vec<f64> {
    let n = mixed.len();
    let mut buf: Vec<Complex<f64>> = mixed.iter().map(|&(r, i)| Complex::new(r, i)).collect();
    DFT_INVERSE.with(|p| p.borrow_mut().plan_fft_inverse(n).process(&mut buf));
    let scale = 1.0 / n as f64;
    buf.into_iter().map(|c| c.re * scale).collect()
}

/// Dense factorization is used below this order. At and above it the
/// block-circulant symbol product is the default.
pub const LOGDET_CROSSOVER: usize = 400;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogdetRoute {
    Dense,
    Circulant,
}

/// Log-absolute-determinant of a constant ring, dense below [`LOGDET_CROSSOVER`]
/// and the Fourier symbol product at and above it.
pub fn logdet_auto(
    mean: &[f64],
    n: usize,
    spring: f64,
    beads: usize,
) -> Result<(f64, usize, LogdetRoute), GenericPesError> {
    let order = beads.saturating_mul(n);
    if order < LOGDET_CROSSOVER {
        let diag = vec![mean.to_vec(); beads];
        let full = crate::logdet::assemble_cyclic(&diag, n, spring);
        let spec = jacobi_sym(&full, order)?;
        Ok((spec.log_abs_det, spec.n_negative, LogdetRoute::Dense))
    } else {
        let (log_abs, n_neg) = logdet_constant_ring(mean, n, spring, beads)?;
        Ok((log_abs, n_neg, LogdetRoute::Circulant))
    }
}

/// The spectrum of the Hessian of one bead in a constant ring.
///
/// The Fourier symbol of mode `j` is that Hessian with `4 spring sin^2(pi j / P)`
/// added to its diagonal. So every symbol has the same eigenvectors, and one
/// diagonalization serves the ring.
struct ConstantRing {
    bead: Spectrum,
    n: usize,
    spring: f64,
    beads: usize,
}

impl ConstantRing {
    /// `mean` as in [`logdet_constant_ring`].
    fn new(mean: &[f64], n: usize, spring: f64, beads: usize) -> Result<Self, GenericPesError> {
        let mut hessian = mean.to_vec();
        for a in 0..n {
            hessian[a * n + a] -= 2.0 * spring;
        }
        Ok(Self {
            bead: jacobi_sym(&hessian, n)?,
            n,
            spring,
            beads,
        })
    }

    /// The eigenvalues of the symbol of mode `j`.
    fn symbol(&self, j: usize) -> impl Iterator<Item = f64> + Clone + '_ {
        let sine = sinpi_certified(j as f64 / self.beads as f64);
        let shift = 4.0 * self.spring * sine * sine;
        self.bead.eigenvalues.iter().map(move |lam| lam + shift)
    }

    fn logdet(&self) -> (f64, usize) {
        let mut log_abs = 0.0;
        let mut n_neg = 0usize;
        for j in 0..self.beads {
            let (log, negative, _) = tally(self.symbol(j), self.n);
            log_abs += log;
            n_neg += negative;
        }
        (log_abs, n_neg)
    }
}

/// Log-absolute-determinant and inertia of a constant-coefficient bead ring.
///
/// `mean` is one bead block already carrying the `2 spring` diagonal shift
/// used by [`crate::logdet::logdet_cyclic_blocks`]. Neighbor blocks are
/// `-spring` times the identity, including the corner.
pub fn logdet_constant_ring(
    mean: &[f64],
    n: usize,
    spring: f64,
    beads: usize,
) -> Result<(f64, usize), GenericPesError> {
    Ok(ConstantRing::new(mean, n, spring, beads)?.logdet())
}

/// `log|det(C + U diag(s) U^T)|` for a scalar circulant plus diagonal spikes.
///
/// `C` is the symmetric circulant with the given first column. Each spike is
/// `(index, value)`. The correction is `log|det(I + S G)|`, where `G` holds
/// the corresponding entries of `C^{-1}`.
pub fn logdet_circulant_spikes(
    first_column: &[f64],
    spikes: &[(usize, f64)],
) -> Result<f64, GenericPesError> {
    let n = first_column.len();
    let lam = fft_forward_real(first_column);
    let mut scale = 0.0_f64;
    for (re, im) in &lam {
        let norm = hypot_certified(*re, *im);
        if norm > scale {
            scale = norm;
        }
    }
    let zero_tol = relative_zero_tolerance(scale, n);
    let mut log_c = 0.0;
    for (k, (re, im)) in lam.iter().enumerate() {
        let norm = hypot_certified(*re, *im);
        if norm <= zero_tol {
            return Err(GenericPesError::Saddle(SaddleError::Singular(k)));
        }
        log_c += ln_certified(norm);
    }
    let r = spikes.len();
    let mut gram = vec![0.0; r * r];
    for a in 0..r {
        gram[a * r + a] = 1.0;
        let mut rhs = vec![0.0; n];
        rhs[spikes[a].0] = 1.0;
        let column = circulant_solve(first_column, &rhs);
        for b in 0..r {
            gram[a * r + b] += spikes[a].1 * column[spikes[b].0];
        }
    }
    Ok(log_c + dense_logabs(&gram, r)?)
}

fn circulant_solve(first_column: &[f64], rhs: &[f64]) -> Vec<f64> {
    let n = first_column.len();
    let lam = fft_forward_real(first_column);
    let hat = fft_forward_real(rhs);
    let mut mixed = vec![(0.0, 0.0); n];
    let mut scale = 0.0_f64;
    for (re, im) in &lam {
        let norm = hypot_certified(*re, *im);
        if norm > scale {
            scale = norm;
        }
    }
    let floor = relative_zero_tolerance(scale, n);
    for k in 0..n {
        let (lr, li) = lam[k];
        let norm = hypot_certified(lr, li);
        let (lr, li) = if norm <= floor {
            (floor, 0.0)
        } else {
            (lr, li)
        };
        let den = lr * lr + li * li;
        let (hr, hi) = hat[k];
        mixed[k] = ((hr * lr + hi * li) / den, (hi * lr - hr * li) / den);
    }
    fft_inverse_real(&mixed)
}

/// Log-absolute-determinant of a constant ring plus a rank-one update on
/// selected beads: bead `i` gains `s_i u u^T`.
///
/// `mean` includes the `2 spring` shift. `spikes` are `(bead, s_i)`. The
/// Fredholm matrix is `beads_touched` by `beads_touched`.
pub fn logdet_ring_plus_spikes(
    mean: &[f64],
    n: usize,
    spring: f64,
    beads: usize,
    u: &[f64],
    spikes: &[(usize, f64)],
) -> Result<f64, GenericPesError> {
    let ring = ConstantRing::new(mean, n, spring, beads)?;
    let (log_c, _) = ring.logdet();
    let r = spikes.len();
    let mut gram = vec![0.0; r * r];
    for a in 0..r {
        gram[a * r + a] = 1.0;
        let mut rhs = vec![0.0; beads * n];
        let bead = spikes[a].0;
        for c in 0..n {
            rhs[bead * n + c] = u[c];
        }
        let column = solve_constant_ring(&ring, &rhs);
        for b in 0..r {
            let mut g = 0.0;
            let bead_b = spikes[b].0;
            for c in 0..n {
                g += u[c] * column[bead_b * n + c];
            }
            gram[a * r + b] += spikes[a].1 * g;
        }
    }
    Ok(log_c + dense_logabs(&gram, r)?)
}

fn solve_constant_ring(ring: &ConstantRing, rhs: &[f64]) -> Vec<f64> {
    let (n, beads) = (ring.n, ring.beads);
    // DFT across beads for each component, solve the symbol, inverse DFT.
    let mut hat = vec![(0.0, 0.0); beads * n];
    for c in 0..n {
        let mut series = vec![0.0; beads];
        for bead in 0..beads {
            series[bead] = rhs[bead * n + c];
        }
        let freq = fft_forward_real(&series);
        for bead in 0..beads {
            hat[bead * n + c] = freq[bead];
        }
    }
    let mut solved = vec![(0.0, 0.0); beads * n];
    for j in 0..beads {
        let symbol: Vec<f64> = ring.symbol(j).collect();
        let mut rhs_re = vec![0.0; n];
        let mut rhs_im = vec![0.0; n];
        for c in 0..n {
            rhs_re[c] = hat[j * n + c].0;
            rhs_im[c] = hat[j * n + c].1;
        }
        let (re, im) = apply_inverse(&symbol, &ring.bead.vectors, n, &rhs_re, &rhs_im);
        for c in 0..n {
            solved[j * n + c] = (re[c], im[c]);
        }
    }
    let mut out = vec![0.0; beads * n];
    for c in 0..n {
        let mut mixed = vec![(0.0, 0.0); beads];
        for j in 0..beads {
            mixed[j] = solved[j * n + c];
        }
        let column = fft_inverse_real(&mixed);
        for bead in 0..beads {
            out[bead * n + c] = column[bead];
        }
    }
    out
}

fn apply_inverse(
    evals: &[f64],
    vectors: &[f64],
    n: usize,
    rhs_re: &[f64],
    rhs_im: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    let mut scale = 0.0_f64;
    for &lam in evals {
        if lam.abs() > scale {
            scale = lam.abs();
        }
    }
    let floor = relative_zero_tolerance(scale, n);
    for col in 0..n {
        let lam = evals[col];
        if lam.abs() <= floor {
            continue;
        }
        let inv = 1.0 / lam;
        let mut pr = 0.0;
        let mut pi = 0.0;
        for i in 0..n {
            pr += vectors[i * n + col] * rhs_re[i];
            pi += vectors[i * n + col] * rhs_im[i];
        }
        for i in 0..n {
            re[i] += vectors[i * n + col] * inv * pr;
            im[i] += vectors[i * n + col] * inv * pi;
        }
    }
    (re, im)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harmonic_bead_log_q;
    use crate::harmonic_exact_log_q;
    use crate::logdet::{assemble_cyclic, block_work, logdet_cyclic_blocks, reset_block_work};

    #[test]
    fn constant_ring_matches_the_block_thomas_logdet() {
        let n = 2usize;
        let beads = 8usize;
        let spring = 0.4;
        let mut mean = vec![1.5, 0.2, 0.2, 2.4];
        for i in 0..n {
            mean[i * n + i] += 2.0 * spring;
        }
        let (fast, neg) = logdet_constant_ring(&mean, n, spring, beads).unwrap();
        let diag = vec![mean.clone(); beads];
        let (slow, neg_slow) = logdet_cyclic_blocks(&diag, n, spring).unwrap();
        assert!((fast - slow).abs() < 1e-8, "{fast} vs {slow}");
        assert_eq!(neg, neg_slow);
    }

    #[test]
    fn spiked_ring_matches_the_dense_determinant() {
        let n = 2usize;
        let beads = 6usize;
        let spring = 0.35;
        let mut mean = vec![2.0, 0.1, 0.1, 2.5];
        for i in 0..n {
            mean[i * n + i] += 2.0 * spring;
        }
        let u = vec![0.8, 0.6];
        let spikes = [(1usize, 0.4), (4usize, -0.25)];
        let fast = logdet_ring_plus_spikes(&mean, n, spring, beads, &u, &spikes).unwrap();
        let mut diag = vec![mean.clone(); beads];
        for (bead, s) in spikes {
            for a in 0..n {
                for b in 0..n {
                    diag[bead][a * n + b] += s * u[a] * u[b];
                }
            }
        }
        let full = assemble_cyclic(&diag, n, spring);
        let slow = dense_logabs(&full, beads * n).unwrap();
        assert!((fast - slow).abs() < 1e-7, "{fast} vs {slow}");
    }

    #[test]
    fn a_constant_ring_diagonalizes_one_bead() {
        let (n, beads, spring) = (3usize, 12usize, 0.7);
        let mut mean = vec![0.1; n * n];
        for i in 0..n {
            mean[i * n + i] = 1.0 + i as f64 + 2.0 * spring;
        }
        reset_block_work();
        logdet_constant_ring(&mean, n, spring, beads).unwrap();
        assert_eq!(block_work().eigenproblems, 1);

        let spikes = [(1usize, 0.4), (4usize, -0.25), (7usize, 0.1)];
        reset_block_work();
        logdet_ring_plus_spikes(&mean, n, spring, beads, &[0.8, 0.0, 0.6], &spikes).unwrap();
        assert_eq!(block_work().eigenproblems, 1);
    }

    #[test]
    fn scalar_spikes_match_a_dense_circulant() {
        let n = 10usize;
        let mut col = vec![0.0; n];
        col[0] = 3.0;
        col[1] = 0.4;
        col[n - 1] = 0.4;
        let spikes = [(2usize, 0.5), (7usize, -0.2)];
        let fast = logdet_circulant_spikes(&col, &spikes).unwrap();
        let mut dense = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                dense[i * n + j] = col[(i + n - j) % n];
            }
        }
        for (i, value) in spikes {
            dense[i * n + i] += value;
        }
        let slow = dense_logabs(&dense, n).unwrap();
        assert!((fast - slow).abs() < 1e-8, "{fast} vs {slow}");
    }

    #[test]
    fn auto_logdet_switches_at_the_crossover_and_matches() {
        let n = 4usize;
        let spring = 0.2;
        let mut mean = vec![0.0; n * n];
        for i in 0..n {
            mean[i * n + i] = 1.5 + 0.1 * i as f64 + 2.0 * spring;
            if i + 1 < n {
                mean[i * n + i + 1] = 0.05;
                mean[(i + 1) * n + i] = 0.05;
            }
        }
        let small = 20usize;
        assert!(small * n < LOGDET_CROSSOVER);
        let (dense, neg_d, route_d) = logdet_auto(&mean, n, spring, small).unwrap();
        assert_eq!(route_d, LogdetRoute::Dense);
        let (fast_small, neg_f) = logdet_constant_ring(&mean, n, spring, small).unwrap();
        assert!((dense - fast_small).abs() < 1e-8, "{dense} vs {fast_small}");
        assert_eq!(neg_d, neg_f);
        let beads = LOGDET_CROSSOVER.div_ceil(n);
        assert!(beads * n >= LOGDET_CROSSOVER);
        let (auto, neg_a, route_a) = logdet_auto(&mean, n, spring, beads).unwrap();
        assert_eq!(route_a, LogdetRoute::Circulant);
        let (direct, neg_b) = logdet_constant_ring(&mean, n, spring, beads).unwrap();
        assert!((auto - direct).abs() < 1e-10);
        assert_eq!(neg_a, neg_b);
    }

    #[test]
    fn harmonic_bead_tail_is_one_over_n_squared() {
        let omega = 0.2;
        let beta = 24.0;
        let exact = harmonic_exact_log_q(omega, beta);
        let mut prev = None;
        for n in [32usize, 64, 128] {
            let delta = (harmonic_bead_log_q(omega, beta, n) - exact).abs();
            if let Some(earlier) = prev {
                assert!(delta < 0.4 * earlier, "N {n} delta {delta} after {earlier}");
            }
            prev = Some(delta);
        }
    }
}
