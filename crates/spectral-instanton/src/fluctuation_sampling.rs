//! Anharmonic factor of the stable fluctuations about a periodic path.
//!
//! The instanton rate integrates the fluctuations about the orbit as a
//! Gaussian. With `A` the second variation of the action on a uniform
//! imaginary-time grid and `η` a mass-weighted fluctuation, the exact
//! integral over the stable directions differs from the Gaussian one by
//!
//! ```text
//! f = E_{η ~ N(0, A⁻¹)} [ exp(−ΔS(η)) ],
//! ΔS(η) = Δτ Σ_i [ V(x_i + η_i) − V(x_i) − g_i·η_i − ½ η_iᵀ W_i η_i ].
//! ```
//!
//! The kinetic action is exactly quadratic, so only the potential enters
//! `ΔS`, and the definition needs no stationarity of the path. The zero
//! modes and the unstable direction are excluded from the draw: they belong
//! to the collective coordinates and to the longitudinal transmission. The
//! same function applied to a constant path at the reactant minimum gives
//! the anharmonic factor of the reactant partition function, and the ratio
//! of the two corrects the harmonic rate.
//!
//! The draw uses antithetic pairs, which cancel the odd part of `ΔS`
//! exactly, and the tail of the weights is judged by the Pareto shape of
//! `rgmin::laplace_quad::psis_smooth_log_weights`.

use crate::counter::CallCounter;
use crate::error::SiError;
use crate::linalg::eigh;
use crate::pes::Pes;
use crate::spectral::fluctuation_samples;
use rgmin::laplace_quad::psis_smooth_log_weights;
use rgsafemath_core::log_sum_exp_certified;
use std::f64::consts::PI;

/// Result of [`anharmonic_fluctuation_factor`].
#[derive(Clone, Debug)]
pub struct AnharmonicFactor {
    /// `ln f`, the log of the mean weight.
    pub ln_factor: f64,
    /// One standard error of `ln_factor` from the antithetic pairs.
    pub bar: f64,
    /// Mean and variance of `ΔS` under the Gaussian; `−mean + ½ var` is the
    /// second-cumulant estimate of `ln f`.
    pub mean_shift: f64,
    pub variance_shift: f64,
    /// Pareto shape of the weight tail; above 0.7 the mean is unreliable.
    pub k_hat: f64,
    /// Effective sample size of the raw weights.
    pub ess: f64,
    pub draws: usize,
    /// Draws whose path left the domain of the surface (weight zero).
    pub rejected: usize,
    /// Negative eigenvalues of the second variation outside the removed set.
    pub negative: usize,
    /// Largest removed and smallest kept `|eigenvalue|`.
    pub removed_max: f64,
    pub kept_min: f64,
    pub energies: u64,
}

struct Xoshiro([u64; 4]);

impl Xoshiro {
    fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self([next(), next(), next(), next()])
    }
    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * rgsafemath_core::ln_certified(self.uniform())).sqrt()
            * rgsafemath_core::cos_certified(2.0 * PI * self.uniform())
    }
}

fn log_mean_exp(v: &[f64]) -> f64 {
    log_sum_exp_certified(v) - rgsafemath_core::ln_certified(v.len() as f64)
}

/// The second variation about a path, diagonalized, with what a draw needs.
struct Fluctuations {
    nq: usize,
    d: usize,
    dt: f64,
    x: Vec<f64>,
    w: Vec<f64>,
    gradient: Vec<f64>,
    base: Vec<f64>,
    root: Vec<f64>,
    vectors: Vec<f64>,
    kept: Vec<usize>,
    scale: Vec<f64>,
    negative: usize,
    removed_max: f64,
    kept_min: f64,
    energies: u64,
}

impl Fluctuations {
    fn new<P: Pes>(
        pes: &mut P,
        coeff: &[f64],
        k_count: usize,
        beta: f64,
        masses: &[f64],
        nq: usize,
        n_remove: usize,
        transverse: bool,
    ) -> Result<Self, SiError> {
        let d = masses.len();
        if d == 0 || nq < 4 || nq % 2 != 0 || coeff.len() != k_count * d {
            return Err(SiError::value(
                "the fluctuation draw needs coordinates, and an even grid of four or more nodes",
            ));
        }
        let n = nq * d;
        if n_remove >= n {
            return Err(SiError::value(
                "more zero modes than fluctuation coordinates",
            ));
        }
        let dt = beta / nq as f64;
        let mut counter = CallCounter::default();
        let (w, x) = fluctuation_samples(coeff, k_count, beta, masses, pes, &mut counter, nq)?;
        let base = pes.try_evaluate(&x, nq, d, 1)?;
        let gradient = base
            .gradient
            .ok_or_else(|| SiError::value("the surface returned no gradient"))?;
        let root: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();

        // Second variation: the spectral kinetic operator plus the Hessians.
        let omega = 2.0 * PI / beta;
        let kernel: Vec<f64> = (0..nq)
            .map(|s| {
                let mut sum = 0.0;
                for k in 1..=nq / 2 {
                    let nu = omega * k as f64;
                    let weight = if k == nq / 2 { 1.0 } else { 2.0 };
                    sum += weight
                        * nu
                        * nu
                        * rgsafemath_core::cos_certified(2.0 * PI * (k * s) as f64 / nq as f64);
                }
                sum / nq as f64
            })
            .collect();
        let mut a = vec![0.0; n * n];
        for i in 0..nq {
            for j in 0..nq {
                let kij = kernel[(i + nq - j) % nq] * dt;
                for c in 0..d {
                    a[(i * d + c) * n + j * d + c] += kij;
                }
            }
            for p in 0..d {
                for q in 0..d {
                    a[(i * d + p) * n + i * d + q] += dt * w[(i * d + p) * d + q];
                }
            }
        }
        // Pointwise projection off the path tangent: the fluctuations along
        // the path at every imaginary time belong to the one-dimensional
        // barrier in arc length, whose transmission is computed separately.
        let mut n_remove = n_remove;
        if transverse {
            let mut tangent = vec![0.0; n];
            for i in 0..nq {
                let (mut velocity, mut acceleration) = (vec![0.0; d], vec![0.0; d]);
                for k in 1..k_count {
                    let nu = omega * k as f64;
                    let (s, c) = rgsafemath_core::sincos_certified(nu * dt * i as f64);
                    for p in 0..d {
                        let amp = coeff[k * d + p] * root[p];
                        velocity[p] -= nu * amp * s;
                        acceleration[p] -= nu * nu * amp * c;
                    }
                }
                // At a turning point the tangent is the acceleration.
                let turning = i == 0 || 2 * i == nq;
                let along = if turning { &acceleration } else { &velocity };
                let norm = along.iter().map(|v| v * v).sum::<f64>().sqrt();
                if !(norm > 0.0) {
                    return Err(SiError::value("the path has no tangent to project off"));
                }
                for p in 0..d {
                    tangent[i * d + p] = along[p] / norm;
                }
            }
            // A <- P A P with P = 1 - t tᵀ on each node.
            for i in 0..nq {
                let t = &tangent[i * d..(i + 1) * d];
                for col in 0..n {
                    let dot: f64 = (0..d).map(|p| t[p] * a[(i * d + p) * n + col]).sum();
                    for p in 0..d {
                        a[(i * d + p) * n + col] -= t[p] * dot;
                    }
                }
            }
            for j in 0..nq {
                let t = &tangent[j * d..(j + 1) * d];
                for row in 0..n {
                    let dot: f64 = (0..d).map(|q| a[row * n + j * d + q] * t[q]).sum();
                    for q in 0..d {
                        a[row * n + j * d + q] -= dot * t[q];
                    }
                }
            }
            n_remove += nq;
        }
        let (values, vectors) = eigh(&a, n)?;
        drop(a);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&p, &q| values[p].abs().total_cmp(&values[q].abs()));
        let removed_max = if n_remove > 0 {
            values[order[n_remove - 1]].abs()
        } else {
            0.0
        };
        let rest = &order[n_remove..];
        let kept_min = values[rest[0]].abs();
        let negative = rest.iter().filter(|&&i| values[i] < 0.0).count();
        let kept: Vec<usize> = rest.iter().cloned().filter(|&i| values[i] > 0.0).collect();
        let scale: Vec<f64> = kept.iter().map(|&i| 1.0 / values[i].sqrt()).collect();
        Ok(Self {
            nq,
            d,
            dt,
            x,
            w,
            gradient,
            base: base.energy,
            root,
            vectors,
            kept,
            scale,
            negative,
            removed_max,
            kept_min,
            energies: nq as u64,
        })
    }

    /// Mass-weighted fluctuation of the unit-normal coordinates `z`.
    fn displacement(&self, z: &[f64], eta: &mut [f64]) {
        let n = self.nq * self.d;
        eta.iter_mut().for_each(|v| *v = 0.0);
        for ((&col, &s), &zj) in self.kept.iter().zip(&self.scale).zip(z) {
            let a = zj * s;
            for (row, e) in eta.iter_mut().enumerate() {
                *e += a * self.vectors[row * n + col];
            }
        }
    }

    /// Linear and quadratic parts of the potential along `eta`, per unit `Δτ`.
    fn taylor(&self, eta: &[f64]) -> (f64, f64) {
        let (nq, d) = (self.nq, self.d);
        let (mut linear, mut quadratic) = (0.0, 0.0);
        for i in 0..nq {
            let e = &eta[i * d..(i + 1) * d];
            for p in 0..d {
                linear += self.gradient[i * d + p] / self.root[p] * e[p];
                let mut row = 0.0;
                for q in 0..d {
                    row += self.w[(i * d + p) * d + q] * e[q];
                }
                quadratic += 0.5 * e[p] * row;
            }
        }
        (linear, quadratic)
    }

    /// `ΔS` of `sign · eta`; infinite when the path leaves the surface.
    fn shift<P: Pes>(&mut self, pes: &mut P, eta: &[f64], sign: f64, taylor: (f64, f64)) -> f64 {
        let (nq, d) = (self.nq, self.d);
        let path: Vec<f64> = (0..nq * d)
            .map(|r| self.x[r] + sign * eta[r] / self.root[r % d])
            .collect();
        self.energies += nq as u64;
        match pes.try_evaluate(&path, nq, d, 0) {
            Ok(out) if out.energy.iter().all(|v| v.is_finite()) => {
                let dv: f64 = out.energy.iter().zip(&self.base).map(|(e, b)| e - b).sum();
                self.dt * (dv - sign * taylor.0 - taylor.1)
            }
            _ => f64::INFINITY,
        }
    }
}

/// Anharmonic factor of the stable fluctuations about the cosine path
/// `coeff` (Cartesian, mode-major, `k_count` modes) of period `beta`.
///
/// `nq` is the uniform grid, `n_remove` the number of zero modes (those of
/// smallest `|eigenvalue|`), and `pairs` the number of antithetic pairs.
/// Negative eigenvalues outside the removed set are excluded from the draw
/// and counted in [`AnharmonicFactor::negative`].
#[allow(clippy::too_many_arguments)]
pub fn anharmonic_fluctuation_factor<P: Pes>(
    pes: &mut P,
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    nq: usize,
    n_remove: usize,
    pairs: usize,
    seed: u64,
) -> Result<AnharmonicFactor, SiError> {
    if pairs < 2 {
        return Err(SiError::value(
            "the fluctuation draw needs two or more pairs",
        ));
    }
    let mut fl = Fluctuations::new(pes, coeff, k_count, beta, masses, nq, n_remove, false)?;
    let n = fl.nq * fl.d;
    let mut z = vec![0.0; fl.kept.len()];
    let mut rng = Xoshiro::new(seed);
    let mut eta = vec![0.0; n];
    let mut logs = Vec::with_capacity(2 * pairs);
    let mut shifts = Vec::with_capacity(2 * pairs);
    let mut pair_weights = Vec::with_capacity(pairs);
    let mut rejected = 0usize;
    for _ in 0..pairs {
        z.iter_mut().for_each(|v| *v = rng.normal());
        fl.displacement(&z, &mut eta);
        let taylor = fl.taylor(&eta);
        let mut pair = [f64::NEG_INFINITY; 2];
        for (slot, sign) in [1.0, -1.0].into_iter().enumerate() {
            let shift = fl.shift(pes, &eta, sign, taylor);
            if shift.is_finite() {
                shifts.push(shift);
            } else {
                rejected += 1;
            }
            pair[slot] = -shift;
            logs.push(-shift);
        }
        pair_weights.push(pair);
    }
    if shifts.len() < 2 {
        return Err(SiError::value("every fluctuation draw left the surface"));
    }
    let ln_factor = log_mean_exp(&logs);
    let per_pair: Vec<f64> = pair_weights
        .iter()
        .map(|p| {
            0.5 * (rgsafemath_core::exp_certified(p[0] - ln_factor)
                + rgsafemath_core::exp_certified(p[1] - ln_factor))
        })
        .collect();
    let mean = per_pair.iter().sum::<f64>() / pairs as f64;
    let spread = per_pair.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (pairs - 1) as f64;
    let bar = (spread / pairs as f64).sqrt() / mean;
    let mean_shift = shifts.iter().sum::<f64>() / shifts.len() as f64;
    let variance_shift =
        shifts.iter().map(|v| (v - mean_shift).powi(2)).sum::<f64>() / (shifts.len() - 1) as f64;
    let finite: Vec<f64> = logs.iter().cloned().filter(|v| v.is_finite()).collect();
    let (_, k_hat, ess) = psis_smooth_log_weights(&finite);
    Ok(AnharmonicFactor {
        ln_factor,
        bar,
        mean_shift,
        variance_shift,
        k_hat,
        ess,
        draws: 2 * pairs,
        rejected,
        negative: fl.negative,
        removed_max: fl.removed_max,
        kept_min: fl.kept_min,
        energies: fl.energies,
    })
}

/// Result of [`annealed_fluctuation_factor`].
#[derive(Clone, Debug)]
pub struct AnnealedFactor {
    /// `ln f`, the sum of the log mean incremental weights.
    pub ln_factor: f64,
    /// Temperatures of the ladder after zero, ending at one.
    pub ladder: Vec<f64>,
    /// Mean acceptance of the rejuvenation moves.
    pub acceptance: f64,
    /// Smallest effective sample size met along the ladder.
    pub min_ess: f64,
    pub negative: usize,
    pub energies: u64,
}

/// The factor of [`anharmonic_fluctuation_factor`] by a population annealed
/// from the Gaussian to the full weight.
///
/// The population carries `exp(−λ ΔS)` relative to the Gaussian, with `λ`
/// raised from zero to one. Each step is chosen by bisection so that the
/// effective sample size of the incremental weights is four fifths of the
/// population, the population is resampled, and each member takes `moves`
/// preconditioned Crank–Nicolson steps, which leave the Gaussian invariant
/// and are accepted on the change of `λ ΔS` alone. No gradient is used.
///
/// With `transverse` the draw is confined, at every imaginary time, to the
/// plane perpendicular to the path, and `n_remove` counts the zero modes
/// other than time translation, which lies along the path. The fluctuations
/// along the path are those of a one-dimensional barrier in arc length and
/// are left to its transmission.
#[allow(clippy::too_many_arguments)]
pub fn annealed_fluctuation_factor<P: Pes>(
    pes: &mut P,
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    nq: usize,
    n_remove: usize,
    population: usize,
    moves: usize,
    transverse: bool,
    seed: u64,
) -> Result<AnnealedFactor, SiError> {
    const ESS_TARGET: f64 = 0.8;
    if population < 8 || moves == 0 {
        return Err(SiError::value(
            "the annealed draw needs eight or more members and a move",
        ));
    }
    let mut fl = Fluctuations::new(pes, coeff, k_count, beta, masses, nq, n_remove, transverse)?;
    let n = fl.nq * fl.d;
    let m = fl.kept.len();
    let mut rng = Xoshiro::new(seed);
    let mut eta = vec![0.0; n];
    let mut z: Vec<Vec<f64>> = Vec::with_capacity(population);
    let mut ds = Vec::with_capacity(population);
    for _ in 0..population {
        let zi: Vec<f64> = (0..m).map(|_| rng.normal()).collect();
        fl.displacement(&zi, &mut eta);
        let taylor = fl.taylor(&eta);
        ds.push(fl.shift(pes, &eta, 1.0, taylor));
        z.push(zi);
    }
    let ess_of = |ds: &[f64], step: f64| -> f64 {
        let lo = ds.iter().cloned().fold(f64::INFINITY, f64::min);
        let (mut s1, mut s2) = (0.0, 0.0);
        for &v in ds {
            let wgt = if v.is_finite() {
                rgsafemath_core::exp_certified(-step * (v - lo))
            } else {
                0.0
            };
            s1 += wgt;
            s2 += wgt * wgt;
        }
        if s2 > 0.0 {
            s1 * s1 / s2
        } else {
            0.0
        }
    };
    let mut lambda = 0.0;
    let mut ln_factor = 0.0;
    let mut ladder = Vec::new();
    let mut min_ess = population as f64;
    let mut rho: f64 = 0.2;
    let (mut accepted, mut proposed) = (0u64, 0u64);
    while lambda < 1.0 {
        let target = ESS_TARGET * population as f64;
        let mut step = 1.0 - lambda;
        if ess_of(&ds, step) < target {
            let (mut lo, mut hi) = (0.0, step);
            for _ in 0..50 {
                let mid = 0.5 * (lo + hi);
                if ess_of(&ds, mid) < target {
                    hi = mid
                } else {
                    lo = mid
                }
            }
            step = lo.max(1.0e-6);
        }
        min_ess = min_ess.min(ess_of(&ds, step));
        let logs: Vec<f64> = ds.iter().map(|v| -step * v).collect();
        ln_factor += log_mean_exp(&logs);
        lambda = (lambda + step).min(1.0);
        ladder.push(lambda);
        // Systematic resampling on the incremental weights.
        let top = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = logs
            .iter()
            .map(|v| rgsafemath_core::exp_certified(v - top))
            .collect();
        let total: f64 = weights.iter().sum();
        let offset = rng.uniform();
        let (mut cursor, mut running) = (0usize, weights[0]);
        let mut picks = Vec::with_capacity(population);
        for slot in 0..population {
            let mark = (slot as f64 + offset) / population as f64 * total;
            while running < mark && cursor + 1 < population {
                cursor += 1;
                running += weights[cursor];
            }
            picks.push(cursor);
        }
        z = picks.iter().map(|&i| z[i].clone()).collect();
        ds = picks.iter().map(|&i| ds[i]).collect();
        // Rejuvenation at the new temperature.
        let (mut hit, mut tried) = (0u64, 0u64);
        let mut trial = vec![0.0; m];
        for _ in 0..moves {
            let keep = (1.0 - rho * rho).sqrt();
            for i in 0..population {
                for (t, &old) in trial.iter_mut().zip(&z[i]) {
                    *t = keep * old + rho * rng.normal();
                }
                fl.displacement(&trial, &mut eta);
                let taylor = fl.taylor(&eta);
                let new = fl.shift(pes, &eta, 1.0, taylor);
                tried += 1;
                if new.is_finite()
                    && rgsafemath_core::ln_certified(rng.uniform()) < -lambda * (new - ds[i])
                {
                    z[i].copy_from_slice(&trial);
                    ds[i] = new;
                    hit += 1;
                }
            }
            // Keep the acceptance near one in four.
            let rate = hit as f64 / tried as f64;
            rho = (rho
                * if rate > 0.3 {
                    1.3
                } else if rate < 0.15 {
                    0.7
                } else {
                    1.0
                })
            .clamp(1.0e-3, 1.0);
        }
        accepted += hit;
        proposed += tried;
    }
    Ok(AnnealedFactor {
        ln_factor,
        ladder,
        acceptance: accepted as f64 / proposed.max(1) as f64,
        min_ess,
        negative: fl.negative,
        energies: fl.energies,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::PesDeriv;

    /// Two uncoupled modes: `½ a x² + c x⁴` and `½ b y²`.
    struct Quartic {
        a: f64,
        b: f64,
        c: f64,
    }

    impl Pes for Quartic {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, deriv: u8) -> PesDeriv {
            let mut energy = Vec::with_capacity(n_geom);
            let mut gradient = Vec::new();
            let mut hessian = Vec::new();
            for g in 0..n_geom {
                let (x, y) = (xs[2 * g], xs[2 * g + 1]);
                energy.push(0.5 * self.a * x * x + self.c * x.powi(4) + 0.5 * self.b * y * y);
                if deriv >= 1 {
                    gradient.extend([self.a * x + 4.0 * self.c * x.powi(3), self.b * y]);
                }
                if deriv >= 2 {
                    hessian.extend([self.a + 12.0 * self.c * x * x, 0.0, 0.0, self.b]);
                }
            }
            PesDeriv {
                energy,
                gradient: (deriv >= 1).then_some(gradient),
                hessian: (deriv >= 2).then_some(hessian),
            }
        }
        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(x.chunks(2)
                .zip(v.chunks(2))
                .flat_map(|(p, q)| [(self.a + 12.0 * self.c * p[0] * p[0]) * q[0], self.b * q[1]])
                .collect())
        }
    }

    /// Partition function of `p²/2 + ½ a x² + c x⁴` from a sinc-DVR spectrum.
    fn quartic_partition(a: f64, c: f64, beta: f64) -> f64 {
        let n = 301;
        let h = 0.06;
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            let xi = (i as f64 - (n / 2) as f64) * h;
            for j in 0..n {
                m[i * n + j] = if i == j {
                    PI * PI / (6.0 * h * h) + 0.5 * a * xi * xi + c * xi.powi(4)
                } else {
                    let s = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                    s / (h * h * ((i as f64 - j as f64).powi(2)))
                };
            }
        }
        let (values, _) = eigh(&m, n).unwrap();
        values.iter().map(|e| (-beta * e).exp()).sum()
    }

    /// Eckart barrier in `x` with a Morse mode in `y` whose anharmonicity
    /// depends on `x`; derivatives by central differences of the energy.
    struct EckartMorse {
        v0: f64,
        a: f64,
        m: f64,
        omega: f64,
        chi_inf: f64,
        chi_0: f64,
        sigma: Option<f64>,
    }

    impl EckartMorse {
        fn energy(&self, x: f64, y: f64) -> f64 {
            let chi = match self.sigma {
                Some(s) => {
                    self.chi_inf + (self.chi_0 - self.chi_inf) * (-x * x / (2.0 * s * s)).exp()
                }
                None => self.chi_inf,
            };
            let z = (-(2.0 * self.m * self.omega * chi).sqrt() * y).exp();
            self.v0 / (x / self.a).cosh().powi(2) + self.omega / (4.0 * chi) * (1.0 - z) * (1.0 - z)
        }
        fn grad(&self, x: f64, y: f64) -> [f64; 2] {
            let h = 1.0e-4;
            [
                (self.energy(x + h, y) - self.energy(x - h, y)) / (2.0 * h),
                (self.energy(x, y + h) - self.energy(x, y - h)) / (2.0 * h),
            ]
        }
    }

    impl Pes for EckartMorse {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, deriv: u8) -> PesDeriv {
            let energy = (0..n_geom)
                .map(|g| self.energy(xs[2 * g], xs[2 * g + 1]))
                .collect();
            let gradient = (deriv >= 1).then(|| {
                (0..n_geom)
                    .flat_map(|g| self.grad(xs[2 * g], xs[2 * g + 1]))
                    .collect()
            });
            PesDeriv {
                energy,
                gradient,
                hessian: None,
            }
        }
        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let h = 1.0e-3;
            Ok(x.chunks(2)
                .zip(v.chunks(2))
                .flat_map(|(p, q)| {
                    let up = self.grad(p[0] + h * q[0], p[1] + h * q[1]);
                    let dn = self.grad(p[0] - h * q[0], p[1] - h * q[1]);
                    [(up[0] - dn[0]) / (2.0 * h), (up[1] - dn[1]) / (2.0 * h)]
                })
                .collect())
        }
    }

    #[test]
    #[ignore = "diagnostic: the sampled transverse factor beside the coupled-channel rate"]
    fn diag_eckart_morse() {
        use crate::acc1x::{converged_eckart_morse, eckart_morse_rate, paper_eckart};
        let paper = paper_eckart();
        let (beta, v0) = (paper.beta(), paper.barrier());
        let nodes = 512;
        let amplitude = (paper.reduced_beta * paper.reduced_beta - 1.0).sqrt();
        let k_count = 32;
        let mut coeff = vec![0.0; 2 * k_count];
        for i in 0..nodes {
            let phase = 2.0 * PI * i as f64 / nodes as f64;
            let x = paper.width * (amplitude * phase.cos()).asinh();
            for k in 0..k_count {
                let weight = if k == 0 { 1.0 } else { 2.0 } / nodes as f64;
                coeff[2 * k] += weight * x * (k as f64 * phase).cos();
            }
        }
        let uncoupled = converged_eckart_morse(None).unwrap();
        let sigma_list = [0.5, 1.0, 2.0];
        let mut reference = None;
        for (sigma, transverse) in [
            (None, false),
            (Some(sigma_list[1]), false),
            (Some(sigma_list[2]), false),
            (None, true),
            (Some(sigma_list[0]), true),
            (Some(sigma_list[1]), true),
            (Some(sigma_list[2]), true),
        ] {
            let mut pes = EckartMorse {
                v0,
                a: paper.width,
                m: paper.mass,
                omega: paper.omega,
                chi_inf: paper.chi_inf,
                chi_0: paper.chi_0,
                sigma,
            };
            let masses = [paper.mass, paper.mass];
            let plain = anharmonic_fluctuation_factor(
                &mut pes, &coeff, k_count, beta, &masses, 128, 1, 4000, 5,
            )
            .unwrap();
            let runs: Vec<f64> = (0..3)
                .map(|r| {
                    annealed_fluctuation_factor(
                        &mut pes,
                        &coeff,
                        k_count,
                        beta,
                        &masses,
                        128,
                        if transverse { 0 } else { 1 },
                        1024,
                        6,
                        transverse,
                        100 + r,
                    )
                    .unwrap()
                    .ln_factor
                })
                .collect();
            let mean = runs.iter().sum::<f64>() / 3.0;
            println!(
                "sigma={sigma:?} transverse={transverse} plain ln_f={:+.5} bar={:.5} k_hat={:.3} negative={} removed={:.2e} kept={:.2e} annealed={runs:+.5?} mean={mean:+.5}",
                plain.ln_factor, plain.bar, plain.k_hat, plain.negative, plain.removed_max, plain.kept_min
            );
            match sigma {
                None => reference = Some((plain.ln_factor, mean)),
                Some(s) => {
                    let exact = converged_eckart_morse(Some(s)).unwrap();
                    let wick = eckart_morse_rate(s).map(|r| r.gamma1_transverse);
                    let (p0, a0) = reference.unwrap();
                    println!(
                        "sigma={s} transverse={transverse} exact_shift={:+.5} (bars {:.1e} {:.1e}) sampled_plain={:+.5} sampled_annealed={:+.5} first_order={wick:?}",
                        exact.ln_kappa - uncoupled.ln_kappa,
                        exact.bar,
                        uncoupled.bar,
                        plain.ln_factor - p0,
                        mean - a0
                    );
                }
            }
        }
    }

    #[test]
    fn the_factor_matches_a_quartic_oscillator() {
        let (a, b, c, beta) = (1.0, 2.25, 0.05, 3.0);
        let mut pes = Quartic { a, b, c };
        let out = anharmonic_fluctuation_factor(
            &mut pes,
            &[0.0, 0.0],
            1,
            beta,
            &[1.0, 1.0],
            64,
            0,
            6000,
            7,
        )
        .unwrap();
        let harmonic = 1.0 / (2.0 * (0.5 * beta * a.sqrt()).sinh());
        let exact = (quartic_partition(a, c, beta) / harmonic).ln();
        assert_eq!(out.negative, 0);
        assert!(out.k_hat < 0.7, "k_hat {}", out.k_hat);
        let annealed = annealed_fluctuation_factor(
            &mut pes,
            &[0.0, 0.0],
            1,
            beta,
            &[1.0, 1.0],
            64,
            0,
            2000,
            4,
            false,
            11,
        )
        .unwrap();
        assert!(
            (annealed.ln_factor - exact).abs() < 2.0e-2,
            "annealed ln f {} exact {}",
            annealed.ln_factor,
            exact
        );
        assert!(
            (out.ln_factor - exact).abs() < 4.0 * out.bar + 2.0e-3,
            "ln f {} exact {} bar {}",
            out.ln_factor,
            exact,
            out.bar
        );
    }
}
