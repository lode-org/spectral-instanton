//! Clenshaw-Curtis cosine transforms through one cached real FFT.
//!
//! The half-period grid is `theta_t = pi t / m`, with trapezoid weights
//! `beta/m` and half weight at both endpoints. That weighted cosine sum is
//! a DCT-I. The even extension of the samples has length `2m`, and one
//! unnormalized FFT evaluates every retained mode. Synthesis is the matching
//! unnormalized inverse FFT. Modes `k > m` alias with `2m - k` and are not
//! requested. The dealias rule keeps `k < m/2` of a path, and the test of its
//! basis reads the projection of its gradient up to `k < m`.

use gauss_jacobi_quad::SpectralError;
use rustfft::num_complex::Complex;

use crate::error::SiError;

/// Unnormalized forward FFT (`FftPlanner` caches the plan on this thread).
pub(crate) fn forward_inplace(buf: &mut [Complex<f64>]) -> Result<(), SiError> {
    crate::fft::forward_inplace(buf)
}

/// Weighted cosine projection on the Clenshaw-Curtis grid of `m` panels.
///
/// Same values as [`crate::galerkin::project_force`] on `cc_grid(m, beta)`.
pub fn cc_project(
    samples: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
) -> Result<Vec<f64>, SiError> {
    if m < 2 || k_count > m + 1 {
        return direct_project(samples, m, k_count, d, beta);
    }
    let mut out = vec![0.0; k_count * d];
    let scale = beta / (2.0 * m as f64);
    crate::fft::with_forward_plan(2 * m, |plan| {
        let mut wave = vec![Complex::new(0.0, 0.0); 2 * m];
        for a in 0..d {
            wave[0] = Complex::new(samples[a], 0.0);
            wave[m] = Complex::new(samples[m * d + a], 0.0);
            for t in 1..m {
                let v = Complex::new(samples[t * d + a], 0.0);
                wave[t] = v;
                wave[2 * m - t] = v;
            }
            plan.process(&mut wave);
            for k in 0..k_count {
                out[k * d + a] = wave[k].re * scale;
            }
        }
    })?;
    Ok(out)
}

/// Cosine series on the same grid. Matches [`spectral::cosine_at`].
pub fn cc_synthesize(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    m: usize,
) -> Result<Vec<f64>, SiError> {
    if m < 2 || k_count > m + 1 {
        let (theta, _, _) = crate::galerkin::cc_grid(m, 1.0)?;
        return Ok(crate::spectral::cosine_at(coeff, k_count, d, &theta));
    }
    let mut out = vec![0.0; (m + 1) * d];
    let len = 2 * m;
    crate::fft::with_inverse_plan(len, |plan| {
        let mut spec = vec![Complex::new(0.0, 0.0); len];
        for a in 0..d {
            spec.fill(Complex::new(0.0, 0.0));
            spec[0] = Complex::new(coeff[a], 0.0);
            // The two halves of mode `m` meet in one entry.
            for k in 1..k_count {
                let half = Complex::new(0.5 * coeff[k * d + a], 0.0);
                spec[k] += half;
                spec[len - k] += half;
            }
            plan.process(&mut spec);
            for t in 0..=m {
                out[t * d + a] = spec[t].re;
            }
        }
    })?;
    Ok(out)
}

/// `d > 0` and `k_count <= m + 1`; returns the node count `m + 1`.
fn check_sine_modes(
    m: usize,
    k_count: usize,
    d: usize,
    name: &'static str,
) -> Result<usize, SiError> {
    if d == 0 {
        return Err(SpectralError::Dimension { name }.into());
    }
    let nodes = m
        .checked_add(1)
        .ok_or(SpectralError::SizeOverflow { name })?;
    if k_count > nodes {
        return Err(SpectralError::ModeCount {
            name,
            modes: k_count,
            panels: m,
        }
        .into());
    }
    Ok(nodes)
}

fn check_sine_len(actual: usize, rows: usize, d: usize, name: &'static str) -> Result<(), SiError> {
    let expected = rows
        .checked_mul(d)
        .ok_or(SpectralError::SizeOverflow { name })?;
    if actual != expected {
        return Err(SpectralError::Shape {
            name,
            expected,
            actual,
        }
        .into());
    }
    Ok(())
}

/// Weighted sine projection on the same grid: `(beta/m) sum_t sin(k theta_t) s_t`.
///
/// The odd extension of the samples has length `2m`; its FFT at mode `k`
/// is `-2i sum_t s_t sin(k theta_t)`. The endpoint samples carry no sine
/// weight and are not read. Mode `0` is identically zero.
pub fn dst_project(
    samples: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
) -> Result<Vec<f64>, SiError> {
    let nodes = check_sine_modes(m, k_count, d, "sine samples")?;
    check_sine_len(samples.len(), nodes, d, "sine samples")?;
    if !beta.is_finite() || beta <= 0.0 {
        return Err(SpectralError::Positive {
            name: "sine projection beta",
            value: beta,
        }
        .into());
    }
    if m < 2 {
        return Ok(vec![0.0; k_count * d]);
    }
    let mut out = vec![0.0; k_count * d];
    let scale = -beta / (2.0 * m as f64);
    crate::fft::with_forward_plan(2 * m, |plan| {
        let mut wave = vec![Complex::new(0.0, 0.0); 2 * m];
        for a in 0..d {
            wave.fill(Complex::new(0.0, 0.0));
            for t in 1..m {
                let v = samples[t * d + a];
                wave[t] = Complex::new(v, 0.0);
                wave[2 * m - t] = Complex::new(-v, 0.0);
            }
            plan.process(&mut wave);
            for k in 1..k_count {
                out[k * d + a] = wave[k].im * scale;
            }
        }
    })?;
    Ok(out)
}

/// Sine series `sum_k b_k sin(k theta_t)` on the grid; `b_0` is not read.
pub fn dst_synthesize(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    m: usize,
) -> Result<Vec<f64>, SiError> {
    check_sine_modes(m, k_count, d, "sine coefficients")?;
    check_sine_len(coeff.len(), k_count, d, "sine coefficients")?;
    if m < 2 {
        return Ok(vec![0.0; (m + 1) * d]);
    }
    let mut out = vec![0.0; (m + 1) * d];
    let len = 2 * m;
    crate::fft::with_inverse_plan(len, |plan| {
        let mut spec = vec![Complex::new(0.0, 0.0); len];
        for a in 0..d {
            spec.fill(Complex::new(0.0, 0.0));
            for k in 1..k_count {
                let half = 0.5 * coeff[k * d + a];
                spec[k] = Complex::new(0.0, -half);
                spec[len - k] = Complex::new(0.0, half);
            }
            plan.process(&mut spec);
            for t in 1..m {
                out[t * d + a] = spec[t].re;
            }
        }
    })?;
    Ok(out)
}

/// Direct sum, kept as the reference for the FFT path.
pub fn direct_project(
    samples: &[f64],
    m: usize,
    k_count: usize,
    d: usize,
    beta: f64,
) -> Result<Vec<f64>, SiError> {
    let (theta, _, weights) = crate::galerkin::cc_grid(m, beta)?;
    Ok(crate::galerkin::project_force(
        samples, &theta, &weights, k_count, d,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(m: usize, d: usize, seed: u64) -> Vec<f64> {
        let mut x = vec![0.0; (m + 1) * d];
        let mut s = seed;
        for v in &mut x {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((s >> 33) as i32 as f64) / 1.0e9;
        }
        x
    }

    #[test]
    fn fft_projection_matches_the_direct_weights() {
        let m = 32usize;
        let k = 16usize;
        let d = 8usize;
        let beta = 2.5;
        let samples = sample(m, d, 7);
        let fft = cc_project(&samples, m, k, d, beta).expect("cc_project");
        let direct = direct_project(&samples, m, k, d, beta).expect("direct_project");
        let gap = fft
            .iter()
            .zip(&direct)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(gap < 1e-12, "project gap {gap}");
        let again = cc_project(&samples, m, k, d, beta).expect("cc_project");
        let reuse = fft
            .iter()
            .zip(&again)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(reuse == 0.0, "plan reuse changed a value by {reuse}");
    }

    #[test]
    fn fft_synthesis_matches_the_direct_cosine_and_the_endpoints() {
        let m = 32usize;
        let k = 16usize;
        let d = 8usize;
        let coeff = sample(k - 1, d, 11);
        let coeff = {
            let mut c = vec![0.0; k * d];
            c[..coeff.len()].copy_from_slice(&coeff);
            c
        };
        let fft = cc_synthesize(&coeff, k, d, m).expect("cc_synthesize");
        let (theta, _, _) = crate::galerkin::cc_grid(m, 1.0).expect("cc_grid");
        let direct = crate::spectral::cosine_at(&coeff, k, d, &theta);
        let gap = fft
            .iter()
            .zip(&direct)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(gap < 1e-12, "synthesis gap {gap}");
        for a in 0..d {
            let mut end0 = 0.0;
            let mut endm = 0.0;
            for mode in 0..k {
                end0 += coeff[mode * d + a];
                let sign = if mode % 2 == 0 { 1.0 } else { -1.0 };
                endm += sign * coeff[mode * d + a];
            }
            assert!((fft[a] - end0).abs() < 1e-12);
            assert!((fft[m * d + a] - endm).abs() < 1e-12);
        }
    }

    #[test]
    fn fft_synthesis_reaches_the_last_mode_of_the_grid() {
        let (m, d) = (16usize, 3usize);
        let coeff = sample(m, d, 11);
        let fft = cc_synthesize(&coeff, m + 1, d, m).expect("cc_synthesize");
        let (theta, _, _) = crate::galerkin::cc_grid(m, 1.0).expect("cc_grid");
        let direct = crate::spectral::cosine_at(&coeff, m + 1, d, &theta);
        let gap = fft
            .iter()
            .zip(&direct)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(gap < 1e-12, "synthesis gap {gap}");
    }

    #[test]
    fn sine_transforms_match_the_direct_sums() {
        let m = 32usize;
        let k = 16usize;
        let d = 3usize;
        let beta = 2.5;
        let samples = sample(m, d, 5);
        let (theta, _, weights) = crate::galerkin::cc_grid(m, beta).expect("cc_grid");
        let fft = dst_project(&samples, m, k, d, beta).expect("dst_project");
        let synth = dst_synthesize(&fft, k, d, m).expect("dst_synthesize");
        let mut gap = 0.0_f64;
        let mut scale = 0.0_f64;
        for mode in 0..k {
            for a in 0..d {
                let mut direct = 0.0;
                for t in 0..=m {
                    direct += weights[t] * (mode as f64 * theta[t]).sin() * samples[t * d + a];
                }
                gap = gap.max((direct - fft[mode * d + a]).abs());
                scale = scale.max(direct.abs());
            }
        }
        for t in 0..=m {
            for a in 0..d {
                let mut direct = 0.0;
                for mode in 1..k {
                    direct += fft[mode * d + a] * (mode as f64 * theta[t]).sin();
                }
                gap = gap.max((direct - synth[t * d + a]).abs());
            }
        }
        let bound = (m * k) as f64 * f64::EPSILON * scale;
        assert!(gap <= bound, "sine gap {gap} above {bound}");
    }

    #[test]
    fn dst_project_refuses_bad_shape_modes_and_beta() {
        let (m, k, d) = (8usize, 4usize, 2usize);
        let samples = sample(m, d, 11);
        assert!(matches!(
            dst_project(&[], m, k, 0, 1.0),
            Err(SiError::Spectral(SpectralError::Dimension { .. }))
        ));
        for beta in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    dst_project(&samples, m, k, d, beta),
                    Err(SiError::Spectral(SpectralError::Positive { .. }))
                ),
                "beta {beta} was accepted"
            );
        }
        assert!(matches!(
            dst_project(&samples[..samples.len() - 1], m, k, d, 1.0),
            Err(SiError::Spectral(SpectralError::Shape {
                expected: 18,
                actual: 17,
                ..
            }))
        ));
        assert!(matches!(
            dst_project(&samples, m, m + 2, d, 1.0),
            Err(SiError::Spectral(SpectralError::ModeCount {
                modes: 10,
                panels: 8,
                ..
            }))
        ));
        assert!(dst_project(&samples, m, m + 1, d, 1.0).is_ok());
    }

    #[test]
    fn dst_synthesize_refuses_bad_shape_and_modes() {
        let (m, k, d) = (8usize, 4usize, 2usize);
        let coeff = sample(k - 1, d, 13);
        assert!(matches!(
            dst_synthesize(&[], k, 0, m),
            Err(SiError::Spectral(SpectralError::Dimension { .. }))
        ));
        assert!(matches!(
            dst_synthesize(&coeff[..coeff.len() - 1], k, d, m),
            Err(SiError::Spectral(SpectralError::Shape {
                expected: 8,
                actual: 7,
                ..
            }))
        ));
        let wide = sample(m + 1, d, 17);
        assert!(matches!(
            dst_synthesize(&wide, m + 2, d, m),
            Err(SiError::Spectral(SpectralError::ModeCount {
                modes: 10,
                panels: 8,
                ..
            }))
        ));
        assert!(dst_synthesize(&coeff, k, d, m).is_ok());
    }

    #[test]
    fn retained_modes_do_not_see_the_nyquist_sample() {
        let m = 16usize;
        let k = 8usize;
        let d = 6usize;
        let mut samples = vec![0.0; (m + 1) * d];
        for t in 0..=m {
            let nyquist = if t % 2 == 0 { 1.0 } else { -1.0 };
            for a in 0..d {
                samples[t * d + a] = nyquist;
            }
        }
        let fft = cc_project(&samples, m, k, d, 1.0).expect("cc_project");
        let direct = direct_project(&samples, m, k, d, 1.0).expect("direct_project");
        let agree = fft
            .iter()
            .zip(&direct)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(agree < 1e-12, "nyquist paths differ by {agree}");
        let peak = fft.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            peak < 1e-12,
            "nyquist leaked into a retained mode at {peak}"
        );
    }

    #[test]
    fn serial_eight_degree_batch_reports_setup_and_memory() {
        let d = 8usize;
        let k = 64usize;
        let m = 128usize;
        let beta = 3.0;
        let samples = sample(m, d, 99);
        let coeff = sample(k - 1, d, 101);
        let mut coeff_full = vec![0.0; k * d];
        coeff_full[..coeff.len()].copy_from_slice(&coeff);
        let direct = direct_project(&samples, m, k, d, beta).expect("direct_project");
        let t0 = std::time::Instant::now();
        let first = cc_project(&samples, m, k, d, beta).expect("cc_project");
        let setup = t0.elapsed();
        let gap = first
            .iter()
            .zip(&direct)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(gap < 1e-11, "bench project gap {gap}");
        let reps = 40usize;
        let t1 = std::time::Instant::now();
        let mut acc = 0.0;
        for _ in 0..reps {
            acc += cc_project(&samples, m, k, d, beta).expect("cc_project")[0];
            acc += cc_synthesize(&coeff_full, k, d, m).expect("cc_synthesize")[0];
        }
        let steady = t1.elapsed();
        let t2 = std::time::Instant::now();
        for _ in 0..reps {
            acc += direct_project(&samples, m, k, d, beta).expect("direct_project")[0];
        }
        let direct_time = t2.elapsed();
        let hwm = vm_hwm_kb();
        println!(
            "fft serial d {d} k {k} m {m} reps {reps} setup_us {} steady_us {} direct_project_us {} VmHWM_kB {hwm} acc {acc}",
            setup.as_micros(),
            steady.as_micros(),
            direct_time.as_micros()
        );
    }

    fn vm_hwm_kb() -> u64 {
        let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                return rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("0")
                    .parse()
                    .unwrap_or(0);
            }
        }
        0
    }

    #[test]
    fn cc_rate_shapes_report_steady_state() {
        for (d, k, m, reps) in [(18usize, 12, 24, 400), (18, 12, 8, 400), (2, 48, 96, 200)] {
            let samples = vec![0.01; (m + 1) * d];
            let coeff = vec![0.01; k * d];
            let beta = 1.0;
            let t0 = std::time::Instant::now();
            let mut acc = 0.0;
            for _ in 0..reps {
                acc += cc_project(&samples, m, k, d, beta).expect("cc_project")[0];
                acc += cc_synthesize(&coeff, k, d, m).expect("cc_synthesize")[0];
            }
            let ns = t0.elapsed().as_nanos() / (2 * reps) as u128;
            println!("dct_shape d {d} k {k} m {m} mean_ns_per_transform {ns} acc {acc}");
        }
    }
}

#[cfg(test)]
mod microbench {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    type BenchOp = (&'static str, Box<dyn Fn()>);

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    #[test]
    fn dct_microbench() {
        let shapes: [(usize, usize, usize); 12] = [
            (18, 12, 8),
            (18, 12, 16),
            (18, 12, 24),
            (18, 12, 32),
            (2, 6, 8),
            (2, 12, 24),
            (2, 48, 96),
            (2, 96, 192),
            (2, 192, 384),
            (18, 48, 96),
            (18, 96, 192),
            (8, 64, 128),
        ];
        for (d, k, m) in shapes {
            let samples: Vec<f64> = (0..(m + 1) * d).map(|i| (i as f64 * 0.37).sin()).collect();
            let coeff: Vec<f64> = (0..k * d).map(|i| (i as f64 * 0.11).cos()).collect();
            let reps = (4_000_000 / ((2 * m).max(8) * d)).max(50);
            let mut ops: Vec<BenchOp> = Vec::new();
            let (s1, c1) = (samples.clone(), coeff.clone());
            ops.push((
                "cc_project",
                Box::new({
                    let s = s1.clone();
                    move || {
                        black_box(cc_project(black_box(&s), m, k, d, 1.0).expect("cc_project"));
                    }
                }),
            ));
            ops.push((
                "cc_synthesize",
                Box::new({
                    let c = c1.clone();
                    move || {
                        black_box(cc_synthesize(black_box(&c), k, d, m).expect("cc_synthesize"));
                    }
                }),
            ));
            // The sine transforms have no direct fallback above `m + 1` modes.
            if k <= m + 1 {
                ops.push((
                    "dst_project",
                    Box::new({
                        let s = s1.clone();
                        move || {
                            black_box(
                                dst_project(black_box(&s), m, k, d, 1.0).expect("dst_project"),
                            );
                        }
                    }),
                ));
                ops.push((
                    "dst_synthesize",
                    Box::new({
                        let c = c1.clone();
                        move || {
                            black_box(
                                dst_synthesize(black_box(&c), k, d, m).expect("dst_synthesize"),
                            );
                        }
                    }),
                ));
            }
            for (name, f) in &ops {
                for _ in 0..reps / 4 + 5 {
                    f();
                }
                let mut t = Vec::new();
                for _ in 0..9 {
                    let t0 = Instant::now();
                    for _ in 0..reps {
                        f();
                    }
                    t.push(t0.elapsed().as_nanos() as f64 / reps as f64);
                }
                println!("MB {name} d {d} k {k} m {m} median_ns {:.1}", median(t));
            }
        }
    }
}
