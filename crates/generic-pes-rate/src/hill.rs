//! Determinant of the fluctuations about a periodic orbit, in a Fourier basis.
//!
//! In units of `(2π/β)²` the operator on one period is `n² + W̃(θ)`, with the
//! Fourier index `n`, `θ = 2πτ/β` and the mass-weighted curvature
//! `W̃ = (β/2π)² M^(-1/2) H M^(-1/2)` along the orbit. An orbit that runs from
//! one turning point to the other and back makes `W̃` even in `θ`, so cosines
//! and sines do not mix and the spectrum is that of two real symmetric
//! blocks. The eigenvalues of a finite window `|n| ≤ M` of this matrix are
//! Hill's method, analysed by Curtis and Deconinck, Math. Comp. 79, 169
//! (2010).
//!
//! The determinant of the window alone is off by the sum of `tr W̃/n²` over
//! the indices left out, which falls only like `1/M`. That sum is known: it is
//! added here to every order in the part of `W̃` that is local in `θ`, and to
//! second order in the rest, including the coupling to the window. The first
//! term left out is of third order in `W̃` and falls like `M^(-6)`.

use gauss_jacobi_quad::cc_project;
use rgsaddle::eigensolve::relative_zero_tolerance;

use crate::instanton::require_morse_index;
use crate::logdet::eigenvalues;
use crate::GenericPesError;

/// Functions of one parity in `θ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Parity {
    Even,
    Odd,
}

/// `√2 cosine_norm(n) cos nθ` has mean square one.
pub(crate) fn cosine_norm(n: usize) -> f64 {
    if n == 0 {
        std::f64::consts::FRAC_1_SQRT_2
    } else {
        1.0
    }
}

/// The block of `n² + W̃` on the cosines `0..=last` or the sines `1..=last`,
/// both of mean square one.
///
/// `moments` holds the mean of `W̃ cos lθ` for `l = 0..=panels`, from samples
/// on `panels` intervals of the half period. On that grid `cos lθ` and
/// `cos (2 panels − l)θ` agree, which gives the moments beyond.
pub(crate) fn parity_block(
    moments: &[f64],
    panels: usize,
    d: usize,
    parity: Parity,
    last: usize,
) -> Vec<f64> {
    let (first, sign) = match parity {
        Parity::Even => (0, 1.0),
        Parity::Odd => (1, -1.0),
    };
    let norm = |n: usize| match parity {
        Parity::Even => cosine_norm(n),
        Parity::Odd => 1.0,
    };
    let moment = |l: usize| {
        let l = if l > panels { 2 * panels - l } else { l };
        &moments[l * d * d..(l + 1) * d * d]
    };
    let order = d * (last + 1 - first);
    let mut block = vec![0.0; order * order];
    for n in first..=last {
        for p in first..=last {
            let (near, far) = (moment(n.abs_diff(p)), moment(n + p));
            let scale = norm(n) * norm(p);
            for a in 0..d {
                let start = (d * (n - first) + a) * order + d * (p - first);
                let row = &mut block[start..start + d];
                for (b, cell) in row.iter_mut().enumerate() {
                    *cell = scale * (near[a * d + b] + sign * far[a * d + b]);
                }
            }
        }
        for a in 0..d {
            let i = d * (n - first) + a;
            block[i * order + i] += (n * n) as f64;
        }
    }
    block
}

/// `Σ_(n>m) ln(1 + x/n²)` for `x > −(m + 1)²`: the first terms one by one, the
/// others by the Euler–Maclaurin formula.
fn log_product_tail(x: f64, m: usize) -> f64 {
    let start = (m + 1).max(256).max((8.0 * x.abs().sqrt()).ceil() as usize);
    let head: f64 = (m + 1..start)
        .map(|n| rgsafemath_core::ln1p_certified(x / (n as f64).powi(2)))
        .sum();
    let t = start as f64;
    let first = rgsafemath_core::ln1p_certified(x / (t * t));
    let root = x.abs().sqrt();
    let angle = if x >= 0.0 {
        rgsafemath_core::atan_certified(root / t)
    } else {
        -rgsafemath_core::atanh_certified(root / t)
    };
    let integral = 2.0 * root * angle - t * first;
    let cube = t * (t * t + x);
    let slope = 3.0 * t * t + x;
    let third = 2.0 * x * (6.0 * t / cube.powi(2) - 2.0 * slope.powi(2) / cube.powi(3));
    head + integral + 0.5 * first + x / (6.0 * cube) + third / 720.0
}

/// `Σ_(n>m) n^(-p)` for `p ≥ 2`, in the same way.
fn inverse_power_tail(p: i32, m: usize) -> f64 {
    let start = (m + 1).max(256);
    let (t, q) = (start as f64, f64::from(p));
    let tail = t.powi(-p)
        * (t / (q - 1.0) + 0.5 + q / (12.0 * t) - q * (q + 1.0) * (q + 2.0) / (720.0 * t.powi(3)));
    (m + 1..start)
        .rev()
        .fold(tail, |sum, n| sum + (n as f64).powi(-p))
}

/// Spectrum of `n² + W̃` on the window `|n| ≤ last`, and the logarithm of the
/// product over all other indices relative to `n²`.
struct Window {
    d: usize,
    even: Vec<f64>,
    odd: Vec<f64>,
    odd_block: Vec<f64>,
    exterior: f64,
}

impl Window {
    /// `curvature` is `W̃` on `2 last` equal intervals of the half period.
    fn new(curvature: &[f64], d: usize, last: usize) -> Result<Self, GenericPesError> {
        let panels = 2 * last;
        let moments = cc_project(curvature, panels, panels + 1, d * d, 1.0)?;
        let exterior = exterior(curvature, &moments, d, last)?;
        let even = parity_block(&moments, panels, d, Parity::Even, last);
        let odd_block = parity_block(&moments, panels, d, Parity::Odd, last);
        Ok(Self {
            d,
            even: eigenvalues(&even, d * (last + 1))?,
            odd: eigenvalues(&odd_block, d * last)?,
            odd_block,
            exterior,
        })
    }

    /// `ln |det(n² + W̃)| − Σ_(n≠0) d ln n²`, without the eigenvalue `skip` of
    /// the odd block, and `Σ 1/|λ|` over the eigenvalues kept.
    ///
    /// Each eigenvalue is divided by the free one of its rank before the
    /// logarithms are added, so that none of the terms is large.
    fn log_product(&self, skip: Option<usize>) -> (f64, f64) {
        let mut value = self.exterior;
        let mut response = 0.0;
        let free = |n: usize| if n == 0 { 1.0 } else { (n * n) as f64 };
        for (rank, lambda) in self.even.iter().enumerate() {
            value += rgsafemath_core::ln_certified(lambda.abs() / free(rank / self.d));
            response += lambda.abs().recip();
        }
        for (rank, lambda) in self.odd.iter().enumerate() {
            let free = free(rank / self.d + 1);
            if skip == Some(rank) {
                value -= rgsafemath_core::ln_certified(free);
            } else {
                value += rgsafemath_core::ln_certified(lambda.abs() / free);
                response += lambda.abs().recip();
            }
        }
        (value, response)
    }
}

/// `Σ_(|n|>M) tr ln(1 + W̃/n²)` with the coupling of these indices to each
/// other and to the window `|n| ≤ M`.
///
/// With `w_l` the mean of `W̃ cos lθ`, the second-order term of the logarithm
/// has the pair sums `Σ_(n>M) n^(-2) (n − l)^(-2)`, `l = 1..=M`, in place of
/// the `Σ_(n>M) n^(-4)` that the first term contains for every `l`.
fn exterior(
    curvature: &[f64],
    moments: &[f64],
    d: usize,
    window: usize,
) -> Result<f64, GenericPesError> {
    let panels = 2 * window;
    let mut local = 0.0;
    for (j, node) in curvature.chunks_exact(d * d).enumerate() {
        let weight = if j == 0 || j == panels { 0.5 } else { 1.0 } / panels as f64;
        for x in eigenvalues(node, d)? {
            if x <= -((window + 1) as f64).powi(2) {
                return Err(GenericPesError::SpectralExclusion(format!(
                    "{window} Fourier indices do not reach the scaled curvature {x:.3e} of the orbit"
                )));
            }
            local += weight * log_product_tail(x, window);
        }
    }
    let (square, fourth) = (inverse_power_tail(2, window), inverse_power_tail(4, window));
    let mut shifted = square;
    let mut reciprocal = 0.0;
    let mut coupling = 0.0;
    for l in 1..=window {
        let n = (window - l + 1) as f64;
        shifted += (n * n).recip();
        reciprocal += n.recip();
        let l2 = (l * l) as f64;
        let pairs = (square + shifted) / l2 - 2.0 * reciprocal / (l2 * l as f64);
        let w = &moments[l * d * d..(l + 1) * d * d];
        let trace: f64 = (0..d * d).map(|i| w[i] * w[(i % d) * d + i / d]).sum();
        coupling += trace * (pairs - fourth);
    }
    Ok(2.0 * (local - coupling))
}

/// Logarithm of a determinant and the part of its error that a larger window
/// does not remove.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LogProduct {
    pub(crate) value: f64,
    pub(crate) rounding: f64,
}

/// `ln |det'(n² + W̃)| − Σ_(n≠0) d ln n²`, the prime for the time translation.
///
/// `velocity` holds the sine coefficients `√m_a n c_(n,a)`, `n = 1..=window`,
/// of the orbit's mass-weighted velocity. It is the null vector of the odd
/// block: the block must have exactly one eigenvalue within the residual of
/// that vector. One other eigenvalue has to be negative and none may vanish.
///
/// `rounding` is `(|λ_t| + √N ε ‖λ‖) Σ 1/|λ|`, `λ_t` being the eigenvalue of
/// the time translation: what keeps it from zero moves the others as well.
/// `√N ε` is the usual size of the error of `N` rounded steps.
pub(crate) fn primed_log_product(
    curvature: &[f64],
    d: usize,
    window: usize,
    velocity: &[f64],
) -> Result<LogProduct, GenericPesError> {
    let spectrum = Window::new(curvature, d, window)?;
    let (even, odd) = (&spectrum.even, &spectrum.odd);
    let scale = even.iter().chain(odd).fold(0.0_f64, |s, v| s.max(v.abs()));
    let floor = relative_zero_tolerance(scale, even.len());
    let time = (0..odd.len())
        .min_by(|&i, &j| odd[i].abs().total_cmp(&odd[j].abs()))
        .ok_or_else(|| GenericPesError::InvalidInput("an empty Fourier window".into()))?;
    let kept: Vec<f64> = even
        .iter()
        .chain(&odd[..time])
        .chain(&odd[time + 1..])
        .copied()
        .collect();
    let negative = kept.iter().filter(|v| **v < -floor).count();
    let vanishing = kept.iter().find(|v| v.abs() <= floor);
    // The missing negative eigenvalue may be the one that vanishes.
    if negative > 1 || vanishing.is_none() {
        require_morse_index(1, negative)?;
    }

    debug_assert_eq!(velocity.len(), odd.len());
    let length2: f64 = velocity.iter().map(|v| v * v).sum();
    if length2 == 0.0 {
        return Err(GenericPesError::SpectralExclusion(
            "the orbit is at rest and has no time translation".into(),
        ));
    }
    let image: Vec<f64> = spectrum
        .odd_block
        .chunks_exact(odd.len())
        .map(|row| row.iter().zip(velocity).map(|(m, v)| m * v).sum())
        .collect();
    let rayleigh = image.iter().zip(velocity).map(|(i, v)| i * v).sum::<f64>() / length2;
    let residual = (image
        .iter()
        .zip(velocity)
        .map(|(i, v)| (i - rayleigh * v).powi(2))
        .sum::<f64>()
        / length2)
        .sqrt();
    let near = |v: f64| (v - rayleigh).abs() <= residual + floor;
    let count = odd.iter().filter(|v| near(**v)).count();
    if count != 1 || !near(odd[time]) {
        return Err(GenericPesError::SpectralExclusion(format!(
            "the velocity of the orbit does not single out the time translation: Rayleigh quotient {rayleigh:.3e}, residual {residual:.3e}, {count} eigenvalues within it, {:.3e} nearest zero",
            odd[time]
        )));
    }
    if let Some(zero) = vanishing {
        return Err(GenericPesError::SpectralExclusion(format!(
            "a second eigenvalue {zero:.3e} vanishes besides the time translation"
        )));
    }
    let (value, response) = spectrum.log_product(Some(time));
    let steps = (even.len() as f64).sqrt() * f64::EPSILON * scale;
    Ok(LogProduct {
        value,
        rounding: (rayleigh.abs() + (odd[time] - rayleigh).abs() + steps) * response,
    })
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::logdet::dense_logabs;

    /// `ln |sinh(π√x)/(π√x)|`, or the sine for `x < 0`: the product over `n ≥ 1`.
    fn whole_product(x: f64) -> f64 {
        let a = PI * x.abs().sqrt();
        if x > 0.0 {
            a + (-(-2.0 * a).exp_m1()).ln() - (2.0 * a).ln()
        } else {
            (a.sin() / a).abs().ln()
        }
    }

    #[test]
    fn the_scalar_tail_completes_the_product_of_the_hyperbolic_sine() {
        for (x, m) in [
            (0.3, 0),
            (0.3, 7),
            (17.0, 3),
            (900.0, 40),
            (-0.4, 0),
            (-15.2, 4),
            (-300.7, 20),
            (2.5e4, 600),
        ] {
            let inside: f64 = (1..=m)
                .map(|n| (1.0 + x / (n as f64).powi(2)).abs().ln())
                .sum();
            let whole = whole_product(x);
            let error = inside + log_product_tail(x, m) - whole;
            let bound = 1.0e-13 * (1.0 + inside.abs() + whole.abs());
            assert!(error.abs() <= bound, "x={x} m={m}: {error:.2e}");
        }
    }

    #[test]
    fn the_power_tails_complete_the_zeta_function() {
        for (p, zeta) in [(2, PI.powi(2) / 6.0), (4, PI.powi(4) / 90.0)] {
            for m in [0, 1, 30, 255, 700] {
                let inside: f64 = (1..=m).rev().map(|n| (n as f64).powi(-p)).sum();
                let error = inside + inverse_power_tail(p, m) - zeta;
                assert!(error.abs() <= 1.0e-15, "p={p} m={m}: {error:.2e}");
            }
        }
    }

    /// Curvature and velocity along the orbit `sinh q = √(b² − 1) cos θ` of the
    /// barrier `sech² q` at `b = T_c/T`: `W̃ = b² s (2 − 3s)`, `s = sech² q`.
    /// The closed form of its rate makes the primed product `ln(b − 1)`.
    fn barrier(b: f64, window: usize) -> (Vec<f64>, Vec<f64>) {
        let panels = 2 * window;
        let node = |j: usize| (b * b - 1.0).sqrt() * (PI * j as f64 / panels as f64).cos();
        let curvature = (0..=panels)
            .map(|j| {
                let s = (1.0 + node(j).powi(2)).recip();
                b * b * s * (2.0 - 3.0 * s)
            })
            .collect();
        let orbit: Vec<f64> = (0..=panels).map(|j| node(j).asinh()).collect();
        let cosines = cc_project(&orbit, panels, window + 1, 1, 2.0).expect("cosines");
        let velocity = (1..=window).map(|n| n as f64 * cosines[n]).collect();
        (curvature, velocity)
    }

    #[test]
    fn the_primed_product_of_a_barrier_has_its_closed_form() {
        for (b, window) in [
            (1.02, 32),
            (1.5, 64),
            (2.0, 64),
            (5.0, 256),
            (10.0, 512),
            (20.0, 1024),
        ] {
            let (curvature, velocity) = barrier(b, window);
            let product = primed_log_product(&curvature, 1, window, &velocity).expect("product");
            let error = product.value - (b - 1.0).ln();
            println!(
                "b={b} {window}: {error:.2e} rounding {:.2e}",
                product.rounding
            );
            assert!(error.abs() <= 1.0e-8 + product.rounding, "{b}: {error:.2e}");
            assert!(product.rounding <= 1.0e-6, "{b}: {:.2e}", product.rounding);
        }
    }

    #[test]
    fn what_the_exterior_leaves_out_falls_with_the_sixth_power_of_the_window() {
        let error = |window: usize| {
            let (curvature, velocity) = barrier(3.0, window);
            let product = primed_log_product(&curvature, 1, window, &velocity).expect("product");
            (product.value - 2.0_f64.ln()).abs()
        };
        let errors = [24, 48, 96].map(error);
        println!("{errors:?}");
        for pair in errors.windows(2) {
            let order = (pair[0] / pair[1]).log2();
            assert!(order > 5.5, "order {order:.2}: {errors:?}");
        }
    }

    /// `diag(p, q)` turned by `angle`.
    fn turned(p: f64, q: f64, angle: f64) -> [f64; 4] {
        let (sin, cos) = angle.sin_cos();
        let mixed = (p - q) * sin * cos;
        [
            p * cos * cos + q * sin * sin,
            mixed,
            mixed,
            p * sin * sin + q * cos * cos,
        ]
    }

    /// A harmonic coordinate adds `2 ln(2 sinh π√x) − 2 ln 2π`, in any axes.
    #[test]
    fn a_harmonic_coordinate_multiplies_the_product_by_its_own() {
        let (b, window) = (2.0, 96);
        let (curvature, velocity) = barrier(b, window);
        for x in [0.02_f64, 0.9, 30.0] {
            let extra = 2.0 * whole_product(x) + x.ln();
            for angle in [0.0_f64, 0.8] {
                let both: Vec<f64> = curvature
                    .iter()
                    .flat_map(|&w| turned(w, x, angle))
                    .collect();
                let (sin, cos) = angle.sin_cos();
                let velocity: Vec<f64> = velocity.iter().flat_map(|v| [cos * v, sin * v]).collect();
                let product = primed_log_product(&both, 2, window, &velocity).expect("product");
                let error = product.value - (b - 1.0).ln() - extra;
                assert!(
                    error.abs() <= 1.0e-9 + product.rounding,
                    "x={x} angle={angle}: {error:.2e} {:.2e}",
                    product.rounding
                );
            }
        }
    }

    /// `ln |det(Φ − 1)| − 2 d ln 2π`, `Φ` the solution of `y'' = W̃ y` over one
    /// period: the whole product for periodic boundary conditions by the
    /// theorem of Forman, Invent. Math. 88, 447 (1987).
    fn product_from_the_flow(w: impl Fn(f64) -> [f64; 4]) -> f64 {
        const STEPS: usize = 40_000;
        let h = 2.0 * PI / STEPS as f64;
        let mut flow = vec![0.0; 16];
        for i in 0..4 {
            flow[i * 5] = 1.0;
        }
        let slope = |theta: f64, y: &[f64; 4]| {
            let w = w(theta);
            [
                y[2],
                y[3],
                w[0] * y[0] + w[1] * y[1],
                w[2] * y[0] + w[3] * y[1],
            ]
        };
        for column in 0..4 {
            let mut y = [0, 1, 2, 3].map(|row| flow[row * 4 + column]);
            for step in 0..STEPS {
                let theta = step as f64 * h;
                let at = |k: &[f64; 4], c: f64| [0, 1, 2, 3].map(|i| y[i] + c * h * k[i]);
                let k1 = slope(theta, &y);
                let k2 = slope(theta + 0.5 * h, &at(&k1, 0.5));
                let k3 = slope(theta + 0.5 * h, &at(&k2, 0.5));
                let k4 = slope(theta + h, &at(&k3, 1.0));
                y = [0, 1, 2, 3]
                    .map(|i| y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
            }
            for row in 0..4 {
                flow[row * 4 + column] = y[row];
            }
        }
        for i in 0..4 {
            flow[i * 5] -= 1.0;
        }
        dense_logabs(&flow, 4).expect("flow") - 4.0 * (2.0 * PI).ln()
    }

    /// The axes turn along the orbit, so the curvature at one time does not
    /// commute with the curvature at another.
    #[test]
    fn coupled_coordinates_agree_with_the_flow_over_one_period() {
        let w = |theta: f64| {
            turned(
                -1.3 + 0.9 * theta.cos(),
                2.2 + 1.4 * (2.0 * theta).cos(),
                0.6 * theta.cos() + 0.3,
            )
        };
        let exact = product_from_the_flow(w);
        let error = |window: usize| {
            let panels = 2 * window;
            let curvature: Vec<f64> = (0..=panels)
                .flat_map(|j| w(PI * j as f64 / panels as f64))
                .collect();
            Window::new(&curvature, 2, window)
                .expect("window")
                .log_product(None)
                .0
                - exact
        };
        let errors = [8, 16, 32, 64].map(error);
        println!("exact {exact:.12} errors {errors:?}");
        for pair in errors.windows(2) {
            let order = (pair[0] / pair[1]).abs().log2();
            assert!(order > 5.0, "order {order:.2}: {errors:?}");
        }
        assert!(errors[3].abs() <= 1.0e-9, "{errors:?}");
    }

    #[test]
    fn an_orbit_at_rest_and_a_second_zero_mode_are_refused() {
        let window = 64;
        let (curvature, velocity) = barrier(2.0, window);
        let rest = primed_log_product(&curvature, 1, window, &vec![0.0; window]);
        assert!(
            matches!(&rest, Err(GenericPesError::SpectralExclusion(message)) if message.contains("at rest")),
            "{rest:?}"
        );
        let free: Vec<f64> = curvature
            .iter()
            .flat_map(|&w| turned(w, 0.0, 0.0))
            .collect();
        let along: Vec<f64> = velocity.iter().flat_map(|v| [*v, 0.0]).collect();
        let second = primed_log_product(&free, 2, window, &along);
        assert!(
            matches!(&second, Err(GenericPesError::SpectralExclusion(_))),
            "{second:?}"
        );
    }

    #[test]
    fn a_second_negative_direction_is_an_index_error() {
        let window = 64;
        let (curvature, velocity) = barrier(2.0, window);
        // `n² − 0.5` is negative for `n = 0` alone.
        let unstable: Vec<f64> = curvature
            .iter()
            .flat_map(|&w| turned(w, -0.5, 0.0))
            .collect();
        let along: Vec<f64> = velocity.iter().flat_map(|v| [*v, 0.0]).collect();
        let got = primed_log_product(&unstable, 2, window, &along);
        assert!(
            matches!(
                got,
                Err(GenericPesError::Index {
                    expected: 1,
                    found: 2
                })
            ),
            "{got:?}"
        );
    }

    #[test]
    fn a_window_below_the_curvature_is_refused() {
        let curvature = vec![-30.0; 9];
        let got = primed_log_product(&curvature, 1, 4, &[1.0, 0.0, 0.0, 0.0]);
        assert!(
            matches!(&got, Err(GenericPesError::SpectralExclusion(message)) if message.contains("do not reach")),
            "{got:?}"
        );
    }
}
