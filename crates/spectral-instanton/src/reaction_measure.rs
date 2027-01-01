//! Positive reaction measure: two-sided thermal brackets from few atoms.
//!
//! The cumulative reaction probability `N(E) = tr t†t` defines a positive
//! measure `dμ(E)` whose Laplace transform `Z(β) = ∫ e^{-βE} dμ(E)` is
//! completely monotone in `E`. For a completely monotone integrand every
//! even derivative is positive and every odd derivative negative, so the
//! `m`-point Gauss rule of `μ` undershoots and the `m`-point Radau rule with
//! a node fixed at a lower bound `a ≤ inf supp μ` overshoots:
//!
//! ```text
//! Z_Gauss,m(β) ≤ Z(β) ≤ Z_Radau,m(β)   for every β > 0.
//! ```
//!
//! Both rules come from one Lanczos tridiagonalization of the measure, so a
//! sampled spectrum of thousands of masses compresses to a handful of atoms
//! with a certified width at every temperature at once. The inequalities hold
//! for the exact input masses; floating sums and continuum sampling are
//! separate error sources, reported separately.
//!
//! [`cumulative_certificate`] gives a temperature-free comparison of two
//! measures on `E ≥ 0`: if their cumulative distributions satisfy
//! `(1 − ε) C ≤ Ĉ ≤ (1 + ε) C`, then `|Ẑ/Z − 1| ≤ ε` for all `β`, because
//! `Z(β) = β ∫ e^{-βE} C(E) dE`.

use crate::error::SiError;
use crate::linalg;

/// Lanczos coefficients of a positive discrete measure.
#[derive(Debug, Clone)]
pub struct Jacobi {
    pub mass: f64,
    pub alpha: Vec<f64>,
    pub beta: Vec<f64>,
}

/// Atoms `(x_k, w_k)` of a quadrature rule for the measure.
#[derive(Debug, Clone)]
pub struct Atoms {
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
}

impl Atoms {
    /// `ln Σ w_k e^{-β x_k}`, evaluated with a running maximum.
    pub fn log_laplace(&self, beta: f64) -> f64 {
        log_laplace(&self.nodes, &self.weights, beta)
    }
}

/// `ln Σ w_k e^{-β x_k}` of positive masses.
pub fn log_laplace(nodes: &[f64], weights: &[f64], beta: f64) -> f64 {
    let top = nodes
        .iter()
        .zip(weights)
        .filter(|(_, &w)| w > 0.0)
        .map(|(&x, &w)| rgsafemath_core::ln_certified(w) - beta * x)
        .fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return top;
    }
    let sum: f64 = nodes
        .iter()
        .zip(weights)
        .filter(|(_, &w)| w > 0.0)
        .map(|(&x, &w)| {
            rgsafemath_core::exp_certified(rgsafemath_core::ln_certified(w) - beta * x - top)
        })
        .sum();
    top + rgsafemath_core::ln_certified(sum)
}

/// Lanczos on `diag(x)` from the start vector `√(w/Σw)`, with full
/// reorthogonalization, for at most `steps` coefficients.
pub fn lanczos(nodes: &[f64], weights: &[f64], steps: usize) -> Result<Jacobi, SiError> {
    if nodes.len() != weights.len() || nodes.is_empty() || steps == 0 {
        return Err(SiError::value(
            "reaction measure needs matching nonempty masses",
        ));
    }
    if nodes.iter().any(|x| !x.is_finite()) || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(SiError::value(
            "reaction measure masses must be finite and nonnegative",
        ));
    }
    let mass: f64 = weights.iter().sum();
    if mass <= 0.0 {
        return Err(SiError::value("reaction measure has no mass"));
    }
    let scale = nodes
        .iter()
        .fold(0.0_f64, |m, x| m.max(x.abs()))
        .max(f64::MIN_POSITIVE);
    let mut q: Vec<f64> = weights.iter().map(|w| (w / mass).sqrt()).collect();
    let mut prev = vec![0.0; q.len()];
    let mut off = 0.0;
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let (mut alpha, mut beta) = (Vec::new(), Vec::new());
    for step in 0..steps.min(nodes.len()) {
        basis.push(q.clone());
        let mut z: Vec<f64> = nodes
            .iter()
            .zip(&q)
            .zip(&prev)
            .map(|((x, qi), pi)| x * qi - off * pi)
            .collect();
        let a: f64 = q.iter().zip(&z).map(|(u, v)| u * v).sum();
        z.iter_mut().zip(&q).for_each(|(zi, qi)| *zi -= a * qi);
        for _ in 0..2 {
            for u in &basis {
                let t: f64 = u.iter().zip(&z).map(|(a, b)| a * b).sum();
                z.iter_mut().zip(u).for_each(|(zi, ui)| *zi -= t * ui);
            }
        }
        alpha.push(a);
        if step + 1 == steps {
            break;
        }
        off = z.iter().map(|v| v * v).sum::<f64>().sqrt();
        if off <= f64::EPSILON * scale {
            break;
        }
        beta.push(off);
        prev = std::mem::replace(&mut q, z.iter().map(|v| v / off).collect());
    }
    Ok(Jacobi { mass, alpha, beta })
}

impl Jacobi {
    pub fn rank(&self) -> usize {
        self.alpha.len()
    }

    fn rule(&self, alpha: &[f64], beta: &[f64]) -> Result<Atoms, SiError> {
        let m = alpha.len();
        let mut t = vec![0.0; m * m];
        for i in 0..m {
            t[i * m + i] = alpha[i];
            if i + 1 < m {
                t[i * m + i + 1] = beta[i];
                t[(i + 1) * m + i] = beta[i];
            }
        }
        let (nodes, vectors) = linalg::eigh(&t, m)?;
        let weights = (0..m)
            .map(|k| self.mass * vectors[k] * vectors[k])
            .collect();
        Ok(Atoms { nodes, weights })
    }

    /// The `m`-point Gauss rule: a lower bound on every completely monotone
    /// Laplace transform of the measure.
    pub fn gauss(&self, m: usize) -> Result<Atoms, SiError> {
        if m == 0 || m > self.rank() {
            return Err(SiError::value("Gauss rank exceeds the Lanczos depth"));
        }
        self.rule(&self.alpha[..m], &self.beta[..m - 1])
    }

    /// The `m`-point Radau rule with a node fixed at `left ≤ inf supp μ`:
    /// an upper bound on every completely monotone Laplace transform.
    pub fn left_radau(&self, m: usize, left: f64) -> Result<Atoms, SiError> {
        if m == 0 || m > self.rank() || !left.is_finite() {
            return Err(SiError::value("Radau rank exceeds the Lanczos depth"));
        }
        if m > self.beta.len() + 1 {
            return Err(SiError::value("Radau needs one more Lanczos coefficient"));
        }
        let mut alpha = self.alpha[..m].to_vec();
        if m == 1 {
            alpha[0] = left;
            return self.rule(&alpha, &[]);
        }
        let k = m - 1;
        let mut j = vec![0.0; k * k];
        for i in 0..k {
            j[i * k + i] = self.alpha[i] - left;
            if i + 1 < k {
                j[i * k + i + 1] = self.beta[i];
                j[(i + 1) * k + i] = self.beta[i];
            }
        }
        let mut e = vec![0.0; k];
        e[k - 1] = 1.0;
        let delta = linalg::solve(&j, k, &e)?;
        alpha[k] = left + self.beta[k - 1] * self.beta[k - 1] * delta[k - 1];
        self.rule(&alpha, &self.beta[..k])
    }
}

/// Lower and upper `ln Z(β)` from the rank-`m` Gauss and Radau rules.
pub fn thermal_bracket(
    jacobi: &Jacobi,
    m: usize,
    left: f64,
    beta: f64,
) -> Result<(f64, f64), SiError> {
    Ok((
        jacobi.gauss(m)?.log_laplace(beta),
        jacobi.left_radau(m, left)?.log_laplace(beta),
    ))
}

/// Smallest rank whose bracket has relative width `≤ tol` at every `β`.
pub fn compression_rank(
    jacobi: &Jacobi,
    left: f64,
    betas: &[f64],
    tol: f64,
) -> Result<Option<usize>, SiError> {
    for m in 1..jacobi.rank() {
        let mut ok = true;
        for &beta in betas {
            let (lo, hi) = thermal_bracket(jacobi, m, left, beta)?;
            if rgsafemath_core::expm1_certified(hi - lo) > tol {
                ok = false;
                break;
            }
        }
        if ok {
            return Ok(Some(m));
        }
    }
    Ok(None)
}

/// `max |Ĉ(E)/C(E) − 1|` over every breakpoint of two measures on `E ≥ 0`.
/// The value bounds `|Ẑ(β)/Z(β) − 1|` uniformly in `β`.
pub fn cumulative_certificate(
    nodes: &[f64],
    weights: &[f64],
    other_nodes: &[f64],
    other_weights: &[f64],
) -> Result<f64, SiError> {
    let mut events: Vec<(f64, f64, f64)> = nodes
        .iter()
        .zip(weights)
        .map(|(&x, &w)| (x, w, 0.0))
        .chain(
            other_nodes
                .iter()
                .zip(other_weights)
                .map(|(&x, &w)| (x, 0.0, w)),
        )
        .collect();
    if events
        .iter()
        .any(|(x, a, b)| *x < 0.0 || !x.is_finite() || *a < 0.0 || *b < 0.0)
    {
        return Err(SiError::value(
            "cumulative certificate needs masses on E ≥ 0",
        ));
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut c, mut chat, mut worst) = (0.0, 0.0, 0.0_f64);
    let mut i = 0;
    while i < events.len() {
        let x = events[i].0;
        while i < events.len() && events[i].0 == x {
            c += events[i].1;
            chat += events[i].2;
            i += 1;
        }
        if c > 0.0 {
            worst = worst.max((chat / c - 1.0).abs());
        } else if chat > 0.0 {
            return Ok(f64::INFINITY);
        }
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A positive measure with a threshold, resonances and a smooth tail.
    fn sampled_measure(count: usize) -> (Vec<f64>, Vec<f64>) {
        let top = 64.0;
        (0..count)
            .map(|i| {
                let x = top * (i as f64 + 0.5) / count as f64;
                let k = x.sqrt();
                let resonance = 1.0 / (1.0 + 4.0 * (k - 2.3).powi(2) * 40.0);
                let t = k.powi(4) / (k.powi(4) + 9.0) * (0.3 + 0.7 * resonance);
                (x, t * top / count as f64)
            })
            .unzip()
    }

    #[test]
    fn gauss_and_radau_bracket_the_laplace_transform_at_every_rank() {
        let (x, w) = sampled_measure(4096);
        let jacobi = lanczos(&x, &w, 40).unwrap();
        for m in [1, 2, 4, 8, 12, 16, 24] {
            for beta in [0.2, 0.5, 1.0, 2.0, 4.0, 8.0] {
                let exact = log_laplace(&x, &w, beta);
                let (lo, hi) = thermal_bracket(&jacobi, m, 0.0, beta).unwrap();
                assert!(lo <= exact + 1e-12, "m={m} β={beta}: {lo} > {exact}");
                assert!(hi >= exact - 1e-12, "m={m} β={beta}: {hi} < {exact}");
            }
        }
    }

    #[test]
    fn the_gauss_rule_reproduces_moments_through_degree_two_m_minus_one() {
        let (x, w) = sampled_measure(1024);
        let jacobi = lanczos(&x, &w, 6).unwrap();
        let rule = jacobi.gauss(6).unwrap();
        let s = 1.0 / 64.0;
        for degree in 0..12 {
            let exact: f64 = x
                .iter()
                .zip(&w)
                .map(|(x, w)| w * (x * s).powi(degree))
                .sum();
            let approx: f64 = rule
                .nodes
                .iter()
                .zip(&rule.weights)
                .map(|(x, w)| w * (x * s).powi(degree))
                .sum();
            assert!((approx / exact - 1.0).abs() < 1e-10, "degree {degree}");
        }
    }

    #[test]
    fn thousands_of_masses_compress_to_a_few_atoms_at_a_tenth_of_a_percent() {
        let (x, w) = sampled_measure(5344);
        let jacobi = lanczos(&x, &w, 48).unwrap();
        let rank = compression_rank(&jacobi, 0.0, &[0.2, 0.5, 1.0], 1e-3)
            .unwrap()
            .unwrap();
        assert!(rank <= 40, "rank {rank}");
    }

    #[test]
    fn a_cumulative_ratio_bounds_the_partition_ratio_at_every_temperature() {
        let (x, w) = sampled_measure(512);
        let perturbed: Vec<f64> = w
            .iter()
            .enumerate()
            .map(|(i, w)| w * (1.0 + 0.01 * ((i as f64) * 0.37).sin()))
            .collect();
        let eps = cumulative_certificate(&x, &w, &x, &perturbed).unwrap();
        assert!(eps <= 0.01);
        for beta in [0.01, 0.1, 1.0, 10.0, 100.0] {
            let ratio = (log_laplace(&x, &perturbed, beta) - log_laplace(&x, &w, beta)).exp_m1();
            assert!(ratio.abs() <= eps + 1e-14, "β={beta}: {ratio} > {eps}");
        }
    }
}
