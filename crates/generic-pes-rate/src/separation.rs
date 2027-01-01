//! Separation quadrature for a periodic bead orbit.
//!
//! The only inputs are the orbit and an action. Nothing here knows about
//! H+H₂. `δ` is the change in the gap between the two speed peaks: each core
//! is read at `τ ∓ δ/2`. The Jacobian is the tangent `∂q/∂δ = ±½ q̇`, so
//! `J = √B / 2` with `B = ∫ q̇² dτ`. The domain runs from one half-maximum
//! core merger to the other. The weight is
//! `ln ∫ J exp(−ΔS) dδ − ½ ln(2π)`.

use gauss_jacobi_quad::SpectralError;

/// One sample of a separation family.
#[derive(Clone, Copy, Debug)]
pub struct SepSample {
    pub delta: f64,
    pub delta_s: f64,
    pub jacobian: f64,
}

/// Tangent weight, the flat integral, and the two quadratures of one table.
#[derive(Clone, Debug)]
pub struct SeparationScore {
    pub weight: f64,
    pub flat: f64,
    pub domain: f64,
    pub jacobian: f64,
    pub end_panel: f64,
    pub domain_tail: f64,
    /// Trapezoid of `J exp(−ΔS)`.
    pub trap: f64,
    /// Integral of the piecewise-linear interpolant of `J` and `ΔS`.
    pub linear: f64,
    /// Trapezoid using the chord `‖Δq‖/Δδ` in place of the tangent.
    pub chord: f64,
    pub samples: Vec<SepSample>,
}

/// `√B / 2`, the bead norm of `∂q/∂δ = ±½ q̇`.
pub fn tangent_jacobian(beads: &[f64], n: usize, dof: usize, beta: f64) -> f64 {
    let beta_n = beta / n as f64;
    let mut b = 0.0;
    for t in 0..n {
        let nxt = (t + 1) % n;
        for a in 0..dof {
            let dq = beads[nxt * dof + a] - beads[t * dof + a];
            b += dq * dq;
        }
    }
    0.5 * (b / beta_n).sqrt()
}

/// Trapezoid and linear-interpolant weights, both minus `½ ln(2π)`.
pub fn integrate_table(samples: &[SepSample]) -> Result<(f64, f64), SpectralError> {
    let (trap, exact) = gauss_jacobi_quad::piecewise_exponential_integral_by(samples, |sample| {
        gauss_jacobi_quad::ExponentialSample {
            coordinate: sample.delta,
            exponent: sample.delta_s,
            amplitude: sample.jacobian,
        }
    })?;
    let ln = |z: f64| {
        if !(z > 0.0 && z.is_finite()) {
            return Err(SpectralError::Positive {
                name: "separation integral",
                value: z,
            });
        }
        Ok(rgsafemath_core::ln_certified(z)
            - 0.5 * rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI))
    };
    Ok((ln(trap)?, ln(exact)?))
}

/// Half-maximum separation integral of `action` along `beads`.
///
/// `beads` is row-major, `n` beads of `dof` coordinates. `action` is the
/// ring action of a path in that layout, barrier subtracted by the caller.
pub fn separation_quadrature<A>(
    beads: &[f64],
    n: usize,
    dof: usize,
    beta: f64,
    panels: usize,
    mut action: A,
) -> Result<SeparationScore, SpectralError>
where
    A: FnMut(&[f64]) -> f64,
{
    if n < 4 {
        return Err(SpectralError::PanelCount {
            name: "separation beads",
            panels: n,
            minimum: 4,
        });
    }
    if dof == 0 {
        return Err(SpectralError::Dimension {
            name: "separation coordinates",
        });
    }
    if !(beta > 0.0 && beta.is_finite()) {
        return Err(SpectralError::Positive {
            name: "separation beta",
            value: beta,
        });
    }
    if panels < 4 {
        return Err(SpectralError::PanelCount {
            name: "separation quadrature",
            panels,
            minimum: 4,
        });
    }
    let expected = n.checked_mul(dof).ok_or(SpectralError::SizeOverflow {
        name: "separation orbit",
    })?;
    if beads.len() != expected {
        return Err(SpectralError::Shape {
            name: "separation orbit",
            expected,
            actual: beads.len(),
        });
    }
    let speed = speeds(beads, n, dof, beta);
    for (index, value) in speed.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(SpectralError::NonFinite {
                name: "separation speed",
                index,
                value,
            });
        }
    }
    let (i1, i2) = two_peaks(&speed)?;
    let w1 = half_width(&speed, i1, n, beta, 0.5);
    let w2 = half_width(&speed, i2, n, beta, 0.5);
    let c1 = i1 as f64 * beta / n as f64;
    let c2 = i2 as f64 * beta / n as f64;
    let d12 = forward(c1, c2, beta);
    let d21 = beta - d12;
    // A bead interpolation cannot resolve a domain shorter than one time
    // slice. This is a discretization bound, not a numerical positivity floor.
    let slice = beta / n as f64;
    let delta_hi = (d12 - w1 - w2).max(slice);
    let delta_lo = -(d21 - w1 - w2).max(slice);
    let signs = signs_of(n, i1, i2);
    let s0 = action(beads);
    let j0 = tangent_jacobian(beads, n, dof, beta);
    if !s0.is_finite() {
        return Err(SpectralError::NonFinite {
            name: "reference separation action",
            index: 0,
            value: s0,
        });
    }
    if !(j0 > 0.0 && j0.is_finite()) {
        return Err(SpectralError::Positive {
            name: "reference separation Jacobian",
            value: j0,
        });
    }
    let mut deltas = Vec::new();
    let mut ds = Vec::new();
    let mut js = Vec::new();
    let mut paths: Vec<Vec<f64>> = Vec::new();
    let push = |action: &mut A,
                deltas: &mut Vec<f64>,
                ds: &mut Vec<f64>,
                js: &mut Vec<f64>,
                paths: &mut Vec<Vec<f64>>,
                delta: f64|
     -> Result<(), SpectralError> {
        let q = warp(beads, n, dof, beta, &signs, delta);
        let s = action(&q);
        let j = tangent_jacobian(&q, n, dof, beta);
        if !s.is_finite() {
            return Err(SpectralError::NonFinite {
                name: "separation action",
                index: deltas.len(),
                value: s,
            });
        }
        if !(j > 0.0 && j.is_finite()) {
            return Err(SpectralError::Positive {
                name: "separation Jacobian",
                value: j,
            });
        }
        deltas.push(delta);
        ds.push(s - s0);
        js.push(j);
        paths.push(q);
        Ok(())
    };
    let n_base = panels;
    for i in 0..=n_base {
        push(
            &mut action,
            &mut deltas,
            &mut ds,
            &mut js,
            &mut paths,
            delta_lo + (delta_hi - delta_lo) * i as f64 / n_base as f64,
        )?;
    }
    let mut end_shift = 1.0_f64;
    for _ in 0..48 {
        let (t0, l0) = weights_of(&deltas, &ds, &js)?;
        if (t0 - l0).abs() < 1.0e-4 {
            end_shift = (t0 - l0).abs();
            break;
        }
        let mut worst = 0.0_f64;
        let mut which = 0usize;
        for i in 0..deltas.len() - 1 {
            let gap = panel_gap(
                deltas[i + 1] - deltas[i],
                js[i],
                js[i + 1],
                ds[i],
                ds[i + 1],
            )?;
            if gap >= worst {
                worst = gap;
                which = i;
            }
        }
        let mid = 0.5 * (deltas[which] + deltas[which + 1]);
        push(&mut action, &mut deltas, &mut ds, &mut js, &mut paths, mid)?;
        let last = deltas.len() - 1;
        let item = (deltas[last], ds[last], js[last], paths.remove(last));
        deltas.pop();
        ds.pop();
        js.pop();
        deltas.insert(which + 1, item.0);
        ds.insert(which + 1, item.1);
        js.insert(which + 1, item.2);
        paths.insert(which + 1, item.3);
        let (t1, l1) = weights_of(&deltas, &ds, &js)?;
        end_shift = (t1 - t0).abs().max((l1 - l0).abs());
    }
    let (trap, linear) = weights_of(&deltas, &ds, &js)?;
    let chord_j = chord_jacobians(&paths, &deltas, n, dof, beta)?;
    let (chord, _) = weights_of(&deltas, &ds, &chord_j)?;
    let range = delta_hi - delta_lo;
    let flat = rgsafemath_core::ln_certified(j0 * range)
        - 0.5 * rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI);
    let (ring_trap, _) = weights_of(&deltas, &ds, &vec![j0; deltas.len()])?;
    let samples = deltas
        .iter()
        .zip(ds.iter())
        .zip(js.iter())
        .map(|((d, s), j)| SepSample {
            delta: *d,
            delta_s: *s,
            jacobian: *j,
        })
        .collect();
    Ok(SeparationScore {
        weight: trap,
        flat,
        domain: range,
        jacobian: j0,
        end_panel: end_shift,
        domain_tail: (ring_trap - flat).abs(),
        trap,
        linear,
        chord,
        samples,
    })
}

fn panel_gap(h: f64, j0: f64, j1: f64, s0: f64, s1: f64) -> Result<f64, SpectralError> {
    let e0 = rgsafemath_core::exp_certified(-s0);
    let e1 = rgsafemath_core::exp_certified(-s1);
    let trap = 0.5 * (j0 * e0 + j1 * e1) * h;
    let exact = gauss_jacobi_quad::piecewise_exponential_panel(h, j0, j1, s0, s1)?;
    Ok((trap - exact).abs())
}

fn weights_of(deltas: &[f64], ds: &[f64], js: &[f64]) -> Result<(f64, f64), SpectralError> {
    let samples: Vec<SepSample> = deltas
        .iter()
        .zip(ds.iter())
        .zip(js.iter())
        .map(|((d, s), j)| SepSample {
            delta: *d,
            delta_s: *s,
            jacobian: *j,
        })
        .collect();
    integrate_table(&samples)
}

fn chord_jacobians(
    paths: &[Vec<f64>],
    deltas: &[f64],
    n: usize,
    dof: usize,
    beta: f64,
) -> Result<Vec<f64>, SpectralError> {
    let beta_n = beta / n as f64;
    let mut j = vec![0.0; paths.len()];
    for i in 0..paths.len() {
        let k = if i + 1 < paths.len() { i + 1 } else { i - 1 };
        let h = (deltas[k] - deltas[i]).abs();
        if !(h > 0.0 && h.is_finite()) {
            return Err(SpectralError::Positive {
                name: "separation chord width",
                value: h,
            });
        }
        let mut mu = 0.0;
        for t in 0..n * dof {
            let dq = (paths[k][t] - paths[i][t]) / h;
            mu += dq * dq;
        }
        j[i] = (mu * beta_n).sqrt();
    }
    Ok(j)
}

fn speeds(beads: &[f64], n: usize, dof: usize, beta: f64) -> Vec<f64> {
    let mut sp = vec![0.0; n];
    for t in 0..n {
        let nxt = (t + 1) % n;
        let mut s = 0.0;
        for a in 0..dof {
            let dq = beads[nxt * dof + a] - beads[t * dof + a];
            s += dq * dq;
        }
        sp[t] = s.sqrt() * n as f64 / beta;
    }
    sp
}

fn two_peaks(speed: &[f64]) -> Result<(usize, usize), SpectralError> {
    let n = speed.len();
    for (index, value) in speed.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(SpectralError::NonFinite {
                name: "separation peak speed",
                index,
                value,
            });
        }
    }
    let peak = speed.iter().copied().fold(0.0_f64, f64::max);
    if peak <= 0.0 {
        return Err(SpectralError::Positive {
            name: "separation peak speed",
            value: peak,
        });
    }
    let mut tops: Vec<(usize, f64)> = Vec::new();
    for t in 0..n {
        let prev = if t == 0 { n - 1 } else { t - 1 };
        let next = (t + 1) % n;
        if speed[t] >= speed[prev] && speed[t] > speed[next] && speed[t] > 0.2 * peak {
            tops.push((t, speed[t]));
        }
    }
    tops.sort_by(|a, b| b.1.total_cmp(&a.1));
    if tops.len() < 2 {
        return Ok((0, n / 2));
    }
    let mut a = tops[0].0;
    let mut b = tops[1].0;
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    Ok((a, b))
}

fn half_width(speed: &[f64], center: usize, n: usize, beta: f64, frac: f64) -> f64 {
    let peak = speed[center];
    let mut k = 1usize;
    while k < n / 4 && speed[(center + k) % n].max(speed[(center + n - k) % n]) > frac * peak {
        k += 1;
    }
    k as f64 * beta / n as f64
}

fn forward(c1: f64, c2: f64, beta: f64) -> f64 {
    (c2 - c1).rem_euclid(beta)
}

fn signs_of(n: usize, i1: usize, i2: usize) -> Vec<f64> {
    let mut signs = vec![1.0; n];
    for t in 0..n {
        let d0 = (t as isize - i1 as isize)
            .unsigned_abs()
            .min(n - (t as isize - i1 as isize).unsigned_abs());
        let d1 = (t as isize - i2 as isize)
            .unsigned_abs()
            .min(n - (t as isize - i2 as isize).unsigned_abs());
        signs[t] = if d0 <= d1 { 1.0 } else { -1.0 };
    }
    signs
}

fn warp(beads: &[f64], n: usize, dof: usize, beta: f64, signs: &[f64], delta: f64) -> Vec<f64> {
    let mut out = vec![0.0; n * dof];
    for t in 0..n {
        let tau = t as f64 * beta / n as f64;
        let u = (tau - 0.5 * delta * signs[t]).rem_euclid(beta);
        let x = sample_at(beads, n, dof, beta, u);
        for a in 0..dof {
            out[t * dof + a] = x[a];
        }
    }
    out
}

fn sample_at(beads: &[f64], n: usize, dof: usize, beta: f64, tau: f64) -> Vec<f64> {
    let u = tau.rem_euclid(beta) / beta * n as f64;
    let i0 = (u.floor() as usize) % n;
    let f = u - u.floor();
    let i1 = (i0 + 1) % n;
    let mut x = vec![0.0; dof];
    for a in 0..dof {
        x[a] = beads[i0 * dof + a] * (1.0 - f) + beads[i1 * dof + a] * f;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double_well_pair() -> (Vec<f64>, f64, f64, f64) {
        let v0 = 1.0_f64;
        let x0 = 5.0 * v0.sqrt();
        let omega = (8.0 * v0 / (x0 * x0)).sqrt();
        let action = (4.0 / 3.0) * x0 * (2.0 * v0).sqrt();
        let kappa = 0.5 * omega;
        let n = 4096usize;
        let beta = 40.0 / kappa;
        let mut q = vec![0.0; n];
        let c1 = 0.30 * beta;
        let c2 = 0.70 * beta;
        for i in 0..n {
            let tau = beta * i as f64 / n as f64;
            // Both tails sit in the left well, so the periodic ends match.
            q[i] = x0 * ((kappa * (tau - c1)).tanh() + (kappa * (c2 - tau)).tanh() - 1.0);
        }
        (q, beta, action, x0)
    }

    fn well_action(q: &[f64], beta: f64, v0: f64, x0: f64, barrier: f64) -> f64 {
        let n = q.len();
        let beta_n = beta / n as f64;
        let mut pot = 0.0;
        let mut kin = 0.0;
        for i in 0..n {
            let u = q[i] / x0;
            let v = v0 * (u * u - 1.0).powi(2);
            pot += (v - barrier) * beta_n;
            let dq = q[(i + 1) % n] - q[i];
            kin += dq * dq;
        }
        pot + 0.5 * kin / beta_n
    }

    #[test]
    fn peak_search_refuses_nonfinite_speed_by_index() -> Result<(), &'static str> {
        match two_peaks(&[1.0, f64::NAN, 0.5, 0.25]) {
            Err(SpectralError::NonFinite {
                name: "separation peak speed",
                index: 1,
                value,
            }) if value.is_nan() => Ok(()),
            _ => Err("nonfinite peak speed was not refused by typed index"),
        }
    }

    #[test]
    fn double_well_tangent_is_the_one_instanton_factor() -> Result<(), SpectralError> {
        let (q, beta, action, x0) = double_well_pair();
        let j = tangent_jacobian(&q, q.len(), 1, beta);
        let b = (2.0 * j).powi(2);
        let one = (0.5 * b / (2.0 * std::f64::consts::PI)).sqrt();
        let exact = (action / (2.0 * std::f64::consts::PI)).sqrt();
        eprintln!("pair B {b:.6} one-instanton {one:.6} √(S/2π) {exact:.6} J {j:.6}");
        assert!((one - exact).abs() < 0.02 * exact, "{one} vs {exact}");
        let v0 = 1.0;
        let barrier = 0.0;
        let score = separation_quadrature(&q, q.len(), 1, beta, 8, |path| {
            well_action(path, beta, v0, x0, barrier)
        })?;
        eprintln!(
            "double well weight {:.6} flat {:.6} trap {:.6} lin {:.6} chord {:.6} domain {:.3}",
            score.weight, score.flat, score.trap, score.linear, score.chord, score.domain
        );
        assert!(
            (score.trap - score.linear).abs() < 1.0e-4,
            "trap {} lin {}",
            score.trap,
            score.linear
        );
        assert!((score.jacobian - j).abs() < 1e-8);
        let doubled = integrate_table(
            &score
                .samples
                .iter()
                .map(|s| SepSample {
                    jacobian: 2.0 * s.jacobian,
                    ..*s
                })
                .collect::<Vec<_>>(),
        )?;
        let drop_two_pi = score.weight - 0.5 * (2.0 * std::f64::consts::PI).ln();
        eprintln!(
            "J→2J shifts {:.6}; dropping another ½ ln(2π) shifts {:.6}",
            doubled.0 - score.weight,
            drop_two_pi - score.weight
        );
        assert!((doubled.0 - score.weight - 2.0_f64.ln()).abs() < 1e-6);
        assert!(
            (drop_two_pi - score.weight + 0.5 * (2.0 * std::f64::consts::PI).ln()).abs() < 1e-9
        );
        let _ = barrier;
        Ok::<(), SpectralError>(())
    }

    #[test]
    fn asymmetric_eckart_uses_the_same_stop() -> Result<(), SpectralError> {
        // V = sech²(x/a) + v∞ / (1 + e^{2x/a}), the asymmetric Eckart barrier.
        let v0 = 13.5 / std::f64::consts::PI;
        let vinf = -18.0 / std::f64::consts::PI;
        let a = 8.0 / (3.0 * std::f64::consts::PI).sqrt();
        let potential = |x: f64| {
            let u = x / a;
            v0 / u.cosh().powi(2) + vinf / (1.0 + (-2.0 * u).exp())
        };
        let n = 2048usize;
        let beta = 24.0_f64;
        let b = beta / 12.0;
        let rho = (b * b - 1.0).sqrt();
        let mut q = vec![0.0; n];
        for i in 0..n {
            let theta = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            q[i] = a * (rho * theta.cos()).asinh();
        }
        let barrier = potential(0.0);
        let action = |path: &[f64]| {
            let beta_n = beta / n as f64;
            let mut pot = 0.0;
            let mut kin = 0.0;
            for i in 0..n {
                pot += (potential(path[i]) - barrier) * beta_n;
                let dq = path[(i + 1) % n] - path[i];
                kin += dq * dq;
            }
            pot + 0.5 * kin / beta_n
        };
        let j = tangent_jacobian(&q, n, 1, beta);
        let score = separation_quadrature(&q, n, 1, beta, 8, action)?;
        eprintln!(
            "eckart J {:.6} score J {:.6} weight {:.6} flat {:.6} trap {:.6} lin {:.6} chord {:.6} domain {:.3} tail {:.3e}",
            j, score.jacobian, score.weight, score.flat, score.trap, score.linear, score.chord, score.domain, score.domain_tail
        );
        assert!((score.jacobian - j).abs() < 1e-8);
        assert!(score.domain > 0.0 && score.domain < beta);
        assert!(
            (score.trap - score.linear).abs() < 1.0e-3,
            "eckart trap {} lin {}",
            score.trap,
            score.linear
        );
        assert!(score.end_panel < 1.0e-3);
        assert!(score.weight.is_finite() && score.chord.is_finite());
        Ok::<(), SpectralError>(())
    }
}
