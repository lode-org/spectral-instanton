//! Hill determinant of the instanton fluctuation operator.
//!
//! `w_samples` is `(nq, d, d)`, row-major, the mass-weighted Hessian on a
//! uniform periodic grid. The primed log-determinant, divided by the free
//! Matsubara product and completed by the sinh tail of the mean curvature,
//! is the same ratio `hill_log_ratio` returns in hill.py.

use rgmin::vecops::Acc;
use rustfft::num_complex::Complex;

use crate::error::{PrefactorRefusal, SiError};
use crate::hill_band::{
    harmonic_error, hill_core_determinant, HillCore, HillCoreDeterminant, HillSectorWork,
    FREQUENCY, UNIT,
};
use crate::linalg::{self, EPS};

fn prefactor_invalid(detail: &'static str) -> SiError {
    SiError::prefactor(PrefactorRefusal::InvalidInput { detail })
}

fn prefactor_numerical(stage: &'static str) -> SiError {
    SiError::prefactor(PrefactorRefusal::NumericalFailure { stage })
}

/// Chosen ln κ accuracy shared by every system.
///
/// `1e-7` is the smallest power of ten above the relative half-widths of
/// the three bead references. It is an allocated target, not a sensitivity
/// bound on `d(ln κ)/dz`.
pub const LN_KAPPA_TARGET: f64 = 1e-7;
/// PI-set project certification bar for comparisons with independent ln κ referees.
pub const LN_KAPPA_CERTIFICATION_BAR: f64 = 1e-4;
const PI: f64 = std::f64::consts::PI;

/// Choices of one Hill-route solve. Two solves that share a process each keep
/// the choices they were given.
///
/// The defaults are two-grid acceptance on, interpolation of the fluctuation
/// Hessians off, reuse of the index Hessians on, and [`LN_KAPPA_TARGET`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct HillOptions {
    /// Accept a cosine count by the second-order estimate of
    /// [`crate::orbit::OrbitOptions::two_grid_curvature`] instead of solving
    /// again at twice the count.
    pub two_grid: bool,
    /// Measure the fluctuation Hessians on nested coarser grids and interpolate
    /// them in the cosine basis of the orbit.
    pub interpolation: bool,
    /// Reuse the Cartesian Hessians the bordered Jacobian of the final orbit
    /// index measured, instead of measuring those nodes again.
    pub hessian_reuse: bool,
    /// `ln κ` target of this solve. `None` selects [`LN_KAPPA_TARGET`].
    pub ln_kappa_target: Option<f64>,
}

impl Default for HillOptions {
    fn default() -> Self {
        Self {
            two_grid: true,
            interpolation: false,
            hessian_reuse: true,
            ln_kappa_target: None,
        }
    }
}

impl HillOptions {
    /// Accept the cosine count by the two-grid estimate when `enabled` is set.
    pub fn with_two_grid(mut self, enabled: bool) -> Self {
        self.two_grid = enabled;
        self
    }

    /// Interpolate fluctuation Hessians from nested grids when `enabled` is set.
    pub fn with_interpolation(mut self, enabled: bool) -> Self {
        self.interpolation = enabled;
        self
    }

    /// Reuse the index Hessians in the Hill stage when `enabled` is set.
    pub fn with_hessian_reuse(mut self, enabled: bool) -> Self {
        self.hessian_reuse = enabled;
        self
    }

    /// Set this solve's `ln κ` target. `None` keeps [`LN_KAPPA_TARGET`].
    ///
    /// # Errors
    ///
    /// A target that is not finite and positive.
    pub fn with_ln_kappa_target(mut self, target: Option<f64>) -> Result<Self, SiError> {
        self.ln_kappa_target = target;
        self.check()?;
        Ok(self)
    }

    /// Refuse a target that is not finite and positive.
    ///
    /// # Errors
    ///
    /// The message is `the ln kappa target must be finite and positive`.
    pub fn check(self) -> Result<(), SiError> {
        match self.ln_kappa_target {
            None => Ok(()),
            Some(value) if value.is_finite() && value > 0.0 => Ok(()),
            Some(_) => Err(SiError::value(
                "the ln kappa target must be finite and positive",
            )),
        }
    }

    /// The `ln κ` target of this solve.
    pub fn target(self) -> f64 {
        self.ln_kappa_target.unwrap_or(LN_KAPPA_TARGET)
    }

    /// Log-determinant tolerance of this solve: the target itself.
    pub fn logdet_tolerance(self) -> f64 {
        self.target()
    }

    /// Orbit allowance of this solve: half the target.
    pub fn action_tolerance(self) -> f64 {
        0.5 * self.target()
    }
}

/// The library `ln κ` target, [`LN_KAPPA_TARGET`].
///
/// A solve that carries [`HillOptions`] uses that value instead.
pub fn ln_kappa_target() -> f64 {
    LN_KAPPA_TARGET
}

pub fn logdet_tolerance() -> f64 {
    ln_kappa_target()
}

/// Chosen orbit allowance: half of [`LN_KAPPA_TARGET`].
///
/// The split is an error-budget allocation. It is not derived from a
/// Lipschitz map of the path metric into ln κ.
pub fn action_tolerance() -> f64 {
    0.5 * ln_kappa_target()
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HillRatio {
    pub log_ratio: f64,
    pub raw: f64,
    pub modes: usize,
    pub n_negative_kept: usize,
    pub dropped_abs: Vec<f64>,
    pub mean_eigenvalues: Vec<f64>,
    pub logdet_inst: f64,
    pub tail: f64,
    pub coupling: f64,
    /// Error budget of the log-determinant, charged by its magnitude: the
    /// third-order diagram, the omitted terms of the tail, the bound on the
    /// couplings the bordered core drops, `rounding`, and the error of
    /// differenced Hessian products on a translation. The sign is that of the
    /// diagram.
    pub third_order: f64,
    /// Bound on the rounding error of the log-determinant of the section. The
    /// eigenvalue nearest zero sets it, so it grows as `exp(omega beta / 2)`
    /// with the separation of a kink and its mirror image.
    pub rounding: f64,
    /// How the bordered core was factored, one entry per parity sector. Empty
    /// for the unbordered matrix, which is diagonalized.
    pub sectors: Vec<HillSectorWork>,
}

/// System-derived low-rank and low-frequency diagnostics for an opt-in Hill
/// determinant route.
#[derive(Debug, Clone)]
pub struct HillLowRankAudit {
    /// Selected positive-frequency cutoff `J`.
    pub modes: usize,
    /// Number `2J + 1` of real Fourier blocks in the Hill section.
    pub window_width: usize,
    /// Smallest `K_s` satisfying the spectral-cluster half-width bound.
    pub skeleton_modes: usize,
    /// Number `2K_s - 1` of real Fourier blocks in the skeleton.
    pub skeleton_width: usize,
    /// Whether the derived skeleton occupies the complete Hill window.
    pub skeleton_fills_window: bool,
    /// Maximum spectral norm of `W(tau) - mean(W)`.
    pub max_deviation: f64,
    /// Singular-value envelope of `W(tau) - mean(W)`, descending.
    pub max_singular_values: Vec<f64>,
    /// Eigenvalues of the mean mass-weighted Hessian.
    pub mean_eigenvalues: Vec<f64>,
}

pub(crate) fn fft_axis0(
    w: &[f64],
    nq: usize,
    d: usize,
) -> Result<Vec<Complex<f64>>, crate::error::SiError> {
    let mut hat = vec![Complex::new(0.0, 0.0); nq * d * d];
    let mut buf = vec![Complex::new(0.0, 0.0); nq];
    let scale = nq as f64;
    for a in 0..d {
        for b in 0..d {
            for t in 0..nq {
                buf[t] = Complex::new(w[(t * d + a) * d + b], 0.0);
            }
            crate::dct::forward_inplace(&mut buf)?;
            for t in 0..nq {
                hat[(t * d + a) * d + b] = buf[t] / scale;
            }
        }
    }
    Ok(hat)
}

fn mod_index(n: i32, nq: usize) -> usize {
    n.rem_euclid(nq as i32) as usize
}

fn blk<'a>(src: &'a [f64], n: usize, d: usize) -> &'a [f64] {
    let o = n * d * d;
    &src[o..o + d * d]
}

fn blk_c<'a>(src: &'a [Complex<f64>], n: usize, d: usize) -> &'a [Complex<f64>] {
    let o = n * d * d;
    &src[o..o + d * d]
}

fn rotate(w: &[Complex<f64>], rot: &[f64], d: usize) -> Vec<Complex<f64>> {
    if d <= 3 {
        let mut tmp = vec![Complex::new(0.0, 0.0); d * d];
        for k in 0..d {
            for b in 0..d {
                let mut s = Complex::new(0.0, 0.0);
                for j in 0..d {
                    s += w[k * d + j] * rot[j * d + b];
                }
                tmp[k * d + b] = s;
            }
        }
        let mut out = vec![Complex::new(0.0, 0.0); d * d];
        for a in 0..d {
            for b in 0..d {
                let mut s = Complex::new(0.0, 0.0);
                for k in 0..d {
                    s += Complex::new(rot[k * d + a], 0.0) * tmp[k * d + b];
                }
                out[a * d + b] = s;
            }
        }
        return out;
    }
    let (re, im) = rotate_split(w, rot, d);
    re.into_iter()
        .zip(im)
        .map(|(r, i)| Complex::new(r, i))
        .collect()
}

/// Compute `Rᵀ W R` in split real/imaginary `d × d` row-major buffers using BLAS GEMM.
fn rotate_split(w: &[Complex<f64>], rot: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    use ndarray::linalg::general_mat_mul;
    use ndarray::{ArrayView2, ArrayViewMut2};
    let dd = d * d;
    let mut w_re = vec![0.0; dd];
    let mut w_im = vec![0.0; dd];
    let mut has_im = false;
    for (idx, z) in w.iter().enumerate() {
        w_re[idx] = z.re;
        w_im[idx] = z.im;
        if z.im != 0.0 {
            has_im = true;
        }
    }
    let rv = ArrayView2::from_shape((d, d), rot).expect("d × d rot");
    let mut tmp = vec![0.0; dd];
    let mut out_re = vec![0.0; dd];
    {
        let wrv = ArrayView2::from_shape((d, d), &w_re).expect("d × d re");
        let mut tv = ArrayViewMut2::from_shape((d, d), &mut tmp).expect("d × d tmp");
        general_mat_mul(1.0, &wrv, &rv, 0.0, &mut tv);
    }
    {
        let tv = ArrayView2::from_shape((d, d), &tmp).expect("d × d tmp");
        let mut ov = ArrayViewMut2::from_shape((d, d), &mut out_re).expect("d × d out_re");
        general_mat_mul(1.0, &rv.t(), &tv, 0.0, &mut ov);
    }
    let mut out_im = vec![0.0; dd];
    if has_im {
        {
            let wiv = ArrayView2::from_shape((d, d), &w_im).expect("d × d im");
            let mut tv = ArrayViewMut2::from_shape((d, d), &mut tmp).expect("d × d tmp");
            general_mat_mul(1.0, &wiv, &rv, 0.0, &mut tv);
        }
        {
            let tv = ArrayView2::from_shape((d, d), &tmp).expect("d × d tmp");
            let mut ov = ArrayViewMut2::from_shape((d, d), &mut out_im).expect("d × d out_im");
            general_mat_mul(1.0, &rv.t(), &tv, 0.0, &mut ov);
        }
    }
    (out_re, out_im)
}

fn frobenius_sq_c(w: &[Complex<f64>]) -> f64 {
    w.iter().map(|z| z.norm_sqr()).sum()
}

fn matsubara_j_cut(beta: f64, power_sum: f64, eta: f64) -> usize {
    let pref = (beta / (2.0 * PI)).powi(4) * power_sum / 3.0;
    if pref <= eta {
        return 2;
    }
    let j = rgsafemath_core::pow_certified(pref / eta, 1.0 / 3.0).ceil() as usize;
    j.max(2)
}

fn sinh_tail(omega2: f64, beta: f64, modes: usize) -> f64 {
    let mut partial = 0.0;
    for k in 1..=modes {
        let nu = 2.0 * PI * k as f64 / beta;
        let nu2 = nu * nu;
        partial += rgsafemath_core::ln_certified((nu2 + omega2).abs())
            - rgsafemath_core::ln_certified(nu2);
    }
    let full = if omega2 > 0.0 {
        let arg = 0.5 * beta * omega2.sqrt();
        let sinh = rgsafemath_core::sinh_certified(arg);
        if sinh.is_finite() {
            rgsafemath_core::ln_certified(sinh / arg)
        } else {
            // sinh overflows past arg ~ 710 (a stiff mode at low temperature);
            // ln(sinh(x) / x) = ln(2 sinh x) - ln 2 - ln x stays finite.
            crate::spectral::log_two_sinh(arg).map_or(f64::NAN, |value| {
                value - std::f64::consts::LN_2 - rgsafemath_core::ln_certified(arg)
            })
        }
    } else if omega2 < 0.0 {
        let arg = 0.5 * beta * (-omega2).sqrt();
        rgsafemath_core::ln_certified((rgsafemath_core::sin_certified(arg) / arg).abs())
    } else {
        0.0
    };
    2.0 * (full - partial)
}

/// `1/(ν j² + ω)`. `None` is a pole. A zero curvature at `j = 0` is the mode
/// the Hill window removes, so that term is zero and is not a pole.
fn g_scalar(j: i32, omega: f64, nu: f64) -> Option<f64> {
    let j2 = (j as f64) * (j as f64);
    let den = nu * j2 + omega;
    if den.abs() > EPS * (nu * j2 + omega.abs()) {
        Some(1.0 / den)
    } else if omega == 0.0 && j == 0 {
        Some(0.0)
    } else {
        None
    }
}

fn resolved_j_cut(modes: usize, j_cut: Option<usize>) -> usize {
    j_cut.unwrap_or(2 * modes)
}

/// Weight `π coth(π √u)/√u`, continued to `-π cot(π √(-u))/√(-u)` for `u < 0`.
///
/// `cot` is singular when `√(-u)` is within `1e-10` of an integer. That
/// case, and a non-finite value, return `None`.
fn curvature_weight(u: f64) -> Option<f64> {
    if !(u.is_finite() && u != 0.0) {
        return None;
    }
    if u > 0.0 {
        let s = u.sqrt();
        let y = PI * s;
        // coth(y) = 1/y + y/3 + O(y³), so the weight is 1/u + π²/3 + O(u).
        if y < 1.0e-6 {
            return Some(1.0 / u + PI * PI / 3.0);
        }
        let coth = if y > 40.0 {
            let e = rgsafemath_core::exp_certified(-2.0 * y);
            1.0 + 2.0 * e / (1.0 - e)
        } else {
            rgsafemath_core::cosh_certified(y) / rgsafemath_core::sinh_certified(y)
        };
        let weight = PI * coth / s;
        if weight.is_finite() {
            Some(weight)
        } else {
            None
        }
    } else {
        let s = (-u).sqrt();
        let y = PI * s;
        let sine = rgsafemath_core::sin_certified(y);
        if sine.abs() <= 1.0e-10 {
            return None;
        }
        let weight = -PI * rgsafemath_core::cos_certified(y) / sine / s;
        if weight.is_finite() {
            Some(weight)
        } else {
            None
        }
    }
}

fn weighted_piece(u: f64, v: f64, n2: f64) -> Option<f64> {
    let weight = curvature_weight(u)?;
    let re = n2 + v - u;
    let mod2 = re * re + 4.0 * n2 * u;
    if !(mod2.is_finite() && mod2 != 0.0) {
        return None;
    }
    let term = weight * re / mod2;
    if term.is_finite() {
        Some(term)
    } else {
        None
    }
}

/// `Σ_j 1/(j² + u)²`, the `n = 0` diagonal. A real pole returns `None`.
fn equal_square(u: f64) -> Option<f64> {
    if !(u.is_finite() && u != 0.0) {
        return None;
    }
    let sum = if u > 0.0 {
        let s = u.sqrt();
        let y = PI * s;
        if y < 1.0e-4 {
            1.0 / (u * u) + PI.powi(4) / 45.0
        } else {
            let (coth, csch2) = if y > 40.0 {
                let e = rgsafemath_core::exp_certified(-y);
                let e2 = e * e;
                let coth = 1.0 + 2.0 * e2 / (1.0 - e2);
                let csch = 2.0 * e / (1.0 - e2);
                (coth, csch * csch)
            } else {
                let sinh = rgsafemath_core::sinh_certified(y);
                (
                    rgsafemath_core::cosh_certified(y) / sinh,
                    1.0 / (sinh * sinh),
                )
            };
            PI * coth / (2.0 * s.powi(3)) + PI * PI * csch2 / (2.0 * s * s)
        }
    } else {
        let t = (-u).sqrt();
        let y = PI * t;
        let sine = rgsafemath_core::sin_certified(y);
        if sine.abs() <= 1.0e-10 {
            return None;
        }
        let cot = rgsafemath_core::cos_certified(y) / sine;
        PI * cot / (2.0 * t.powi(3)) + PI * PI / (sine * sine * 2.0 * t * t)
    };
    if sum.is_finite() {
        Some(sum)
    } else {
        None
    }
}

/// Sum over `j ≠ 0` and `j ≠ n` of `1/(j² (j-n)²)`.
fn pair_both_zero(n: i32) -> f64 {
    if n == 0 {
        return PI.powi(4) / 45.0;
    }
    let n2 = (n as f64) * (n as f64);
    2.0 * PI * PI / (3.0 * n2) - 6.0 / (n2 * n2)
}

/// Sum over `j ≠ 0` of `1/(j² ((j-n)² + other))`.
fn pair_omitting_zero(n2: f64, other: f64) -> Option<f64> {
    let weight = curvature_weight(other)?;
    let nn = n2 + other;
    if !(nn.is_finite() && nn != 0.0) {
        return None;
    }
    let first = PI * PI / (3.0 * nn) - 1.0 / (nn * nn) - (2.0 * n2 - 2.0 * other) / (nn * nn * nn);
    let second = weight * (n2 - other) / (nn * nn);
    let sum = first + second;
    if sum.is_finite() {
        Some(sum)
    } else {
        None
    }
}

fn sincospi(x: f64) -> (f64, f64) {
    let k = x.round();
    let (s, c) = rgsafemath_core::sincos_certified(PI * (x - k));
    if k % 2.0 == 0.0 {
        (s, c)
    } else {
        (-s, -c)
    }
}

/// Nonzero-lag negative-negative dimensionless pair sum
/// `Σ_j 1 / ((j² + u) ((j - n)² + v))` for `u = -a² < 0`, `v = -b² < 0`, `n ≠ 0`.
///
/// Uses the divided-difference identity in `a ± b` so removable lag
/// coincidences (`a + b = |n|` or `|a - b| = |n|`) remain smooth while true
/// integer Matsubara poles (`|sin(π a)| ≤ 1e-10` or `|sin(π b)| ≤ 1e-10`)
/// still return `None`.
fn dimensionless_pair_neg_neg(n: i32, u: f64, v: f64) -> Option<f64> {
    if n == 0 || !(u < 0.0 && v < 0.0 && u.is_finite() && v.is_finite()) {
        return None;
    }
    let ni = i64::from(n.unsigned_abs());
    let nf = ni as f64;
    let a = (-u.min(v)).sqrt();
    let b = (-u.max(v)).sqrt();
    let (sa, ca) = sincospi(a);
    let (sb, cb) = sincospi(b);
    if sa.abs() <= 1.0e-10 || sb.abs() <= 1.0e-10 {
        return None;
    }
    let pair = |x: f64, sin_px: f64| {
        let d = x - nf;
        let ratio = if d.abs() <= 0.5 {
            let t = PI * d;
            let sinc = if t == 0.0 {
                1.0
            } else {
                rgsafemath_core::sin_certified(t) / t
            };
            if ni % 2 == 0 {
                PI * sinc
            } else {
                -PI * sinc
            }
        } else {
            sin_px / d
        };
        (x / (x + nf)) * ratio
    };
    let plus = pair(a + b, sa * cb + ca * sb);
    let minus = pair(a - b, sa * cb - ca * sb);
    let out = ((PI / (2.0 * a)) / b) * (plus + minus) / (sa * sb);
    out.is_finite().then_some(out)
}

fn dimensionless_pair(n: i32, u: f64, v: f64) -> Option<f64> {
    let n2 = (n as f64) * (n as f64);
    if u == 0.0 && v == 0.0 {
        return Some(pair_both_zero(n));
    }
    if n == 0 && u == v {
        return equal_square(u);
    }
    if u == 0.0 {
        return pair_omitting_zero(n2, v);
    }
    if v == 0.0 {
        return pair_omitting_zero(n2, u);
    }
    if n != 0 && u < 0.0 && v < 0.0 {
        return dimensionless_pair_neg_neg(n, u, v);
    }
    let left = weighted_piece(u, v, n2)?;
    let right = weighted_piece(v, u, n2)?;
    let sum = left + right;
    if sum.is_finite() {
        Some(sum)
    } else {
        None
    }
}

/// `Σ_j g(j) g(j-n)` with `g(j) = 1/(ν j² + ω)`.
///
/// The sum is even in the integer lag. A zero curvature omits the index
/// `g_scalar` drops, and two zero curvatures omit both. A real pole returns
/// `None`.
fn matsubara_pair_sum(n: i32, omega_a: f64, omega_b: f64, nu: f64) -> Option<f64> {
    if !(nu.is_finite() && nu > 0.0 && omega_a.is_finite() && omega_b.is_finite()) {
        return None;
    }
    let dimless = dimensionless_pair(n, omega_a / nu, omega_b / nu)?;
    let sum = dimless / (nu * nu);
    if sum.is_finite() {
        Some(sum)
    } else {
        None
    }
}

fn green_is_dropped(j: i32, omega: f64, nu: f64) -> bool {
    let j2 = (j as f64) * (j as f64);
    let den = nu * j2 + omega;
    !matches!(
        den.abs().partial_cmp(&(EPS * (nu * j2 + omega.abs()))),
        Some(std::cmp::Ordering::Greater)
    )
}

/// Scaled Hurwitz zeta `J^s ζ(s, J) = Σ_{m ≥ 0} (J / (J + m))^s` for integer
/// `s ≥ 4` and `J ≥ 1`, evaluated by direct prefix summation plus Euler-Maclaurin.
///
/// Keeping the leading `J^s` factor avoids underflow for large `J` and `s`.
fn scaled_hurwitz_zeta(s: u32, j: f64) -> f64 {
    debug_assert!(s >= 4 && j >= 1.0);
    const B2: [f64; 8] = [
        1.0 / 6.0,
        -1.0 / 30.0,
        1.0 / 42.0,
        -1.0 / 30.0,
        5.0 / 66.0,
        -691.0 / 2730.0,
        7.0 / 6.0,
        -3617.0 / 510.0,
    ];
    let si = s as i32;
    let sf = s as f64;
    let target_a = 1.6 * sf + 16.0;
    let mut partial = 0.0;
    let mut m = 0usize;
    let mut a = j;
    while a < target_a {
        let ratio = j / a;
        let term = ratio.powi(si);
        partial += term;
        m += 1;
        a = j + m as f64;
        let next_scale = (j / a).powi(si);
        if next_scale * (a / (sf - 1.0)) <= 1.0e-18 * partial {
            break;
        }
    }
    let scale = (j / a).powi(si);
    if scale == 0.0 {
        return partial;
    }
    let mut tail = scale * (a / (sf - 1.0) + 0.5);
    let inv_a2 = 1.0 / (a * a);
    let mut p = scale * sf / (2.0 * a);
    for (idx, &b) in B2.iter().enumerate() {
        let contrib = b * p;
        tail += contrib;
        if contrib.abs() <= 1.0e-18 * tail.abs() {
            break;
        }
        let r = (idx + 1) as f64;
        p *= (sf + 2.0 * r - 1.0) * (sf + 2.0 * r) / ((2.0 * r + 1.0) * (2.0 * r + 2.0)) * inv_a2;
    }
    partial + tail
}

/// [`scaled_hurwitz_zeta`] at `s = 4, 5, ...` for each start `J` met so far.
///
/// The Laurent coefficients carry the curvatures and the lag, so the pairs
/// that start at one `J` share these values.
#[derive(Default)]
struct ZetaTable(std::collections::HashMap<i64, Vec<f64>>);

impl ZetaTable {
    fn first(&mut self, j: i64, count: usize) -> &[f64] {
        let values = self.0.entry(j).or_default();
        while values.len() < count {
            values.push(scaled_hurwitz_zeta(values.len() as u32 + 4, j as f64));
        }
        &values[..count]
    }
}

/// Subtraction-free exterior pair sum `Σ_{j ∉ [lo, hi]} g(j; ω_a) g(j - n; ω_b)`
/// for `|n| ≤ 2 M + 1` via wing reflection (`j → n - j`) and the reciprocal
/// Laurent / Hurwitz-zeta series.
///
/// Returns `Ok(Some(val))` when evaluated directly, `Ok(None)` when `R ≫ J`
/// exceeds the bounded peeling cap (so the caller can fall back to the
/// closed-sum difference, where no cancellation occurs), and `Err(())` when an
/// exterior discrete pole is encountered.
fn exterior_pair_laurent(
    n: i32,
    omega_a: f64,
    omega_b: f64,
    nu: f64,
    modes: usize,
    zeta: &mut ZetaTable,
) -> Result<Option<f64>, ()> {
    const MAX_PEEL: i64 = 4096;
    const MAX_K: usize = 96;
    let n_abs = i64::from(n.unsigned_abs());
    let j_start = (modes + 1) as i64;
    if n_abs > 2 * (modes as i64) + 1 {
        return Ok(None);
    }
    let u = omega_a / nu;
    let v = omega_b / nu;
    if !(u.is_finite() && v.is_finite()) {
        return Err(());
    }
    let nf = n_abs as f64;
    let a = u.abs().sqrt();
    let b = v.abs().sqrt();
    let r_max = a.max(b).max(a + nf).max(b + nf);
    if !r_max.is_finite() {
        return Err(());
    }
    if r_max == 0.0 {
        let jf = j_start as f64;
        let val = 2.0 * zeta.first(j_start, 1)[0] / (jf.powi(4) * nu * nu);
        return if val.is_finite() {
            Ok(Some(val))
        } else {
            Err(())
        };
    }
    if r_max > 1.0e12 {
        return Ok(None);
    }
    let j_min = (2.0 * r_max).ceil() as i64 + 1;
    let j_eff = j_start.max(j_min);
    if j_eff - j_start > MAX_PEEL {
        return Ok(None);
    }
    let mut peeled = 0.0;
    for j in j_start..j_eff {
        let ji = i32::try_from(j).map_err(|_| ())?;
        let shifted = i32::try_from(j - n_abs).map_err(|_| ())?;
        if (green_is_dropped(ji, omega_a, nu) && !(omega_a == 0.0 && ji == 0))
            || (green_is_dropped(shifted, omega_b, nu) && !(omega_b == 0.0 && shifted == 0))
            || (green_is_dropped(ji, omega_b, nu) && !(omega_b == 0.0 && ji == 0))
            || (green_is_dropped(shifted, omega_a, nu) && !(omega_a == 0.0 && shifted == 0))
        {
            return Err(());
        }
        let (Some(forward_a), Some(forward_b), Some(backward_b), Some(backward_a)) = (
            g_scalar(ji, omega_a, nu),
            g_scalar(shifted, omega_b, nu),
            g_scalar(ji, omega_b, nu),
            g_scalar(shifted, omega_a, nu),
        ) else {
            return Err(());
        };
        peeled += forward_a * forward_b + backward_b * backward_a;
    }
    let jf = j_eff as f64;
    let rho = 0.5 * (1.0 / r_max + 1.0 / jf);
    let q = 1.0 / (rho * jf);
    if !(q > 0.0 && q < 1.0) {
        return Ok(None);
    }
    let major = |w1: f64, r1: f64, w2: f64, r2: f64| -> Option<f64> {
        let _ = w1;
        let f1 = (1.0 - rho * r1).powi(2);
        let f2 = if w2 <= 0.0 {
            (1.0 - rho * (nf + r2)) * (1.0 - rho * (nf - r2).abs())
        } else {
            (1.0 - rho * (nf * nf + w2).sqrt()).powi(2)
        };
        let den = f1 * f2;
        if den > 0.0 && den.is_finite() {
            Some(1.0 / den)
        } else {
            None
        }
    };
    let (Some(m_uv), Some(m_vu)) = (major(u, a, v, b), major(v, b, u, a)) else {
        return Ok(None);
    };
    let z4 = zeta.first(j_eff, 1)[0];
    let target = 1.0e-17 * z4;
    let mut rem = (m_uv + m_vu) * z4 / (1.0 - q);
    let mut k_terms = 1usize;
    rem *= q;
    while rem > target && k_terms < MAX_K {
        k_terms += 1;
        rem *= q;
    }
    let inv_j = 1.0 / jf;
    let inv_j2 = inv_j * inv_j;
    let inv_j3 = inv_j2 * inv_j;
    let inv_j4 = inv_j2 * inv_j2;
    let p_uv = [
        -2.0 * nf * inv_j,
        (nf * nf + u + v) * inv_j2,
        -2.0 * nf * u * inv_j3,
        u * (nf * nf + v) * inv_j4,
    ];
    let p_vu = [
        -2.0 * nf * inv_j,
        (nf * nf + v + u) * inv_j2,
        -2.0 * nf * v * inv_j3,
        v * (nf * nf + u) * inv_j4,
    ];
    let mut c_uv = Vec::with_capacity(k_terms);
    let mut c_vu = Vec::with_capacity(k_terms);
    c_uv.push(1.0);
    c_vu.push(1.0);
    for k in 1..k_terms {
        let mut s_uv = 0.0;
        let mut s_vu = 0.0;
        let span = k.min(4);
        for i in 1..=span {
            s_uv -= p_uv[i - 1] * c_uv[k - i];
            s_vu -= p_vu[i - 1] * c_vu[k - i];
        }
        c_uv.push(s_uv);
        c_vu.push(s_vu);
    }
    let mut scaled_sum = (c_uv[0] + c_vu[0]) * z4;
    for (k, value) in zeta.first(j_eff, k_terms).iter().enumerate().skip(1) {
        scaled_sum += (c_uv[k] + c_vu[k]) * value;
    }
    let tail_phys = scaled_sum / (jf.powi(4) * nu * nu);
    let total = peeled + tail_phys;
    if total.is_finite() {
        Ok(Some(total))
    } else {
        Err(())
    }
}

/// Exterior pair matrix from the subtraction-free Laurent / Hurwitz-zeta sum
/// (or closed sum when `|n| > 2 modes` or `R ≫ J`).
///
/// `None` means a pole or a dropped denominator the closed sum does not
/// reproduce. The caller then uses the integral tail.
///
/// `j -> n - j` keeps the window and exchanges the curvatures, so the matrix
/// is symmetric and the pairs below the diagonal are copied.
fn exterior_matrix_closed(
    n: i32,
    omega: &[f64],
    beta: f64,
    modes: usize,
    zeta: &mut ZetaTable,
) -> Option<Vec<f64>> {
    let d = omega.len();
    let nu = (2.0 * PI / beta).powi(2);
    if !(nu.is_finite() && nu > 0.0) {
        return None;
    }
    for &curvature in omega {
        if !curvature.is_finite() {
            return None;
        }
        if curvature < 0.0 && curvature_weight(curvature / nu).is_none() {
            return None;
        }
    }
    let modes_i = modes as i32;
    let lo = (-modes_i).max(-modes_i + n);
    let hi = modes_i.min(modes_i + n);
    if lo <= hi {
        let mut j = lo;
        while j <= hi {
            for &curvature in omega {
                if green_is_dropped(j, curvature, nu) && !(curvature == 0.0 && j == 0) {
                    return None;
                }
                if green_is_dropped(j - n, curvature, nu) && !(curvature == 0.0 && j == n) {
                    return None;
                }
            }
            j += 1;
        }
    }
    let mut ext = vec![0.0; d * d];
    for a in 0..d {
        for b in a..d {
            let value = if lo > hi {
                // Interior window is empty; the closed sum needs no subtraction.
                matsubara_pair_sum(n, omega[a], omega[b], nu)?
            } else {
                match exterior_pair_laurent(n, omega[a], omega[b], nu, modes, zeta) {
                    Ok(Some(v)) => v,
                    Err(()) => return None,
                    Ok(None) => {
                        let full = matsubara_pair_sum(n, omega[a], omega[b], nu)?;
                        let mut interior = 0.0;
                        let mut j = lo;
                        while j <= hi {
                            let (Some(left), Some(right)) =
                                (g_scalar(j, omega[a], nu), g_scalar(j - n, omega[b], nu))
                            else {
                                return None;
                            };
                            interior += left * right;
                            j += 1;
                        }
                        full - interior
                    }
                }
            };
            if !value.is_finite() {
                return None;
            }
            ext[a * d + b] = value;
            ext[b * d + a] = value;
        }
    }
    Some(ext)
}

/// Closed cotangent sum of `g(j) g(j-n)` outside the Hill window.
///
/// The integral through `J^{-7}` is the fallback when that sum has a real
/// pole. Its first omitted endpoint is `O(J^{-4})`, larger than the `J^{-5}`
/// and `J^{-7}` terms it keeps.
fn exterior_matrix(
    n: i32,
    omega: &[f64],
    beta: f64,
    modes: usize,
    j_cut: Option<usize>,
    zeta: &mut ZetaTable,
) -> Result<Vec<f64>, SiError> {
    if let Some(closed) = exterior_matrix_closed(n, omega, beta, modes, zeta) {
        return Ok(closed);
    }
    exterior_matrix_integral(n, omega, beta, modes, j_cut)
}

fn exterior_matrix_integral(
    n: i32,
    omega: &[f64],
    beta: f64,
    modes: usize,
    j_cut: Option<usize>,
) -> Result<Vec<f64>, SiError> {
    let d = omega.len();
    let j_cut = resolved_j_cut(modes, j_cut) as i32;
    let modes_i = modes as i32;
    let lo = (-modes_i).max(-modes_i + n);
    let hi = modes_i.min(modes_i + n);
    let mut js = Vec::new();
    let mut j = -j_cut;
    while j < lo {
        js.push(j);
        j += 1;
    }
    j = hi + 1;
    while j <= j_cut {
        js.push(j);
        j += 1;
    }
    let nu = (2.0 * PI / beta).powi(2);
    let mut ext = vec![0.0; d * d];
    for &jj in &js {
        for a in 0..d {
            let ga = g_scalar(jj, omega[a], nu)
                .ok_or_else(|| prefactor_invalid("the Green function has a pole"))?;
            for b in 0..d {
                let gb = g_scalar(jj - n, omega[b], nu)
                    .ok_or_else(|| prefactor_invalid("the Green function has a pole"))?;
                ext[a * d + b] += ga * gb;
            }
        }
    }
    let fac = (beta / (2.0 * PI)).powi(2);
    let n2 = (n as f64) * (n as f64);
    let jf = j_cut as f64;
    let scale = fac * fac;
    let mut a2 = vec![0.0; d];
    for a in 0..d {
        a2[a] = fac * omega[a];
    }
    for a in 0..d {
        for b in 0..d {
            let m7 = (2.0 * a2[a] * a2[a] + 2.0 * a2[b] * a2[b] + 2.0 * a2[a] * a2[b]
                - 6.0 * a2[a] * n2
                - 20.0 * a2[b] * n2
                + 10.0 * n2 * n2)
                / 7.0;
            ext[a * d + b] += scale
                * (2.0 / (3.0 * jf.powi(3))
                    + (6.0 * n2 - 2.0 * a2[a] - 2.0 * a2[b]) / (5.0 * jf.powi(5))
                    + m7 / jf.powi(7));
        }
    }
    Ok(ext)
}

/// Second order bubble of positive omitted power at one lag.
///
/// `g(j) = 1/((2 π j / β)^2 + w)` with `w` finite and positive.
/// One positive bin of power `P` moves `raw` by `P/2` times the pair sum.
/// The summand is `g(j) g(j-n)`.
/// The pair sum is even in the lag, so both frequency signs are included.
/// The sum falls as the lag grows.
/// The suffix charges each omitted bin at its own lag.
/// A stiffer curvature makes `g` smaller.
/// This `w` covers every positive direction.
/// The value is the closed cotangent sum.
/// It keeps the `j = 0` leg `g(0) = 1/w`.
/// `select_modes` keeps the max with the massless integral.
/// `fourier_vertex_nmax` massless term is `tail * (beta / 2 π)^4 / 3`.
/// The suffix adds the nonpositive charge of each bin to this charge.
/// The tested stop is the max of the massless term and that suffix.
/// [`harmonic_abs_charge`] prices a nonpositive eigenvalue.
fn omitted_bubble_bound(power: f64, lag: usize, beta: f64, w_min: f64) -> f64 {
    if power == 0.0 {
        return 0.0;
    }
    if !(power.is_finite() && power > 0.0 && w_min.is_finite() && w_min > 0.0 && lag >= 1) {
        return f64::INFINITY;
    }
    let nu = (2.0 * PI / beta).powi(2);
    match matsubara_pair_sum(lag as i32, w_min, w_min, nu) {
        Some(sum) if sum.is_finite() && sum >= 0.0 => 0.5 * power * sum,
        _ => f64::INFINITY,
    }
}

/// `true` in the `1e-10` sine neighbourhood of an integer index.
/// A zero curvature is a pole.
/// A nonfinite curvature is a pole.
/// `g_or_pole` returns `None` at an `EPS` denominator.
/// The scale on that test is `ν j² + |w|`.
fn curvature_is_pole(w: f64, nu: f64) -> bool {
    if !(w.is_finite() && nu.is_finite() && nu > 0.0) {
        return true;
    }
    if w == 0.0 {
        return true;
    }
    w < 0.0 && curvature_weight(w / nu).is_none()
}

fn g_or_pole(j: i64, omega: f64, nu: f64) -> Option<f64> {
    if !omega.is_finite() || !nu.is_finite() || nu <= 0.0 {
        return None;
    }
    if omega == 0.0 && j == 0 {
        return None;
    }
    let jf = j as f64;
    let j2 = jf * jf;
    let den = nu * j2 + omega;
    if den.abs() > EPS * (nu * j2 + omega.abs()) {
        Some(1.0 / den)
    } else {
        None
    }
}

/// Largest integer whose denominator `ν j² + w` is negative.
///
/// A positive curvature has no such index.
fn negative_radius(w: f64, nu: f64) -> Option<i64> {
    if w > 0.0 {
        return Some(-1);
    }
    if !(w.is_finite() && w < 0.0 && nu.is_finite() && nu > 0.0) {
        return None;
    }
    let alpha = (-w / nu).sqrt();
    if !(alpha.is_finite() && alpha < 1.0e6) {
        return None;
    }
    Some(alpha.floor() as i64)
}

/// Sum of `|g(j) g(j-n)|` on the indices where the product is negative.
fn negative_product_sum(n: i64, w_a: f64, w_b: f64, nu: f64) -> Option<(f64, f64)> {
    let ra = negative_radius(w_a, nu)?;
    let rb = negative_radius(w_b, nu)?;
    let mut acc = 0.0;
    let mut count = 0.0;
    if ra >= 0 {
        for j in -ra..=ra {
            let shift = j - n;
            if rb >= 0 && shift.abs() <= rb {
                continue;
            }
            let prod = g_or_pole(j, w_a, nu)? * g_or_pole(shift, w_b, nu)?;
            if prod < 0.0 {
                acc += -prod;
                count += 1.0;
            }
        }
    }
    if rb >= 0 {
        for shift in -rb..=rb {
            let j = shift + n;
            if ra >= 0 && j.abs() <= ra {
                continue;
            }
            let prod = g_or_pole(j, w_a, nu)? * g_or_pole(shift, w_b, nu)?;
            if prod < 0.0 {
                acc += -prod;
                count += 1.0;
            }
        }
    }
    if acc.is_finite() {
        Some((acc, count))
    } else {
        None
    }
}

fn uv_factor(gap: f64, w: f64, nu: f64) -> Option<f64> {
    if w >= 0.0 {
        return Some(1.0);
    }
    let alpha2 = -w / nu;
    let gap2 = gap * gap;
    if !(gap2.is_finite() && gap2 > alpha2) {
        return None;
    }
    let factor = gap2 / (gap2 - alpha2);
    if factor.is_finite() && factor >= 1.0 {
        Some(factor * (1.0 + 8.0 * f64::EPSILON))
    } else {
        None
    }
}

/// Upper bound on `Σ_{|j| > J} |g(j) g(j-n)|` with `gap = J - |n|`.
fn absolute_pair_tail(gap: f64, w_a: f64, w_b: f64, nu: f64) -> Option<f64> {
    if !(gap >= 1.0 && nu.is_finite() && nu > 0.0) {
        return None;
    }
    let factor_a = uv_factor(gap, w_a, nu)?;
    let factor_b = uv_factor(gap, w_b, nu)?;
    let tail = 2.0 * factor_a * factor_b / (nu * nu) / (3.0 * gap.powi(3));
    if tail.is_finite() && tail >= 0.0 {
        Some(tail * (1.0 + 8.0 * f64::EPSILON))
    } else {
        None
    }
}

/// Absolute factor `1 / (|ν j² + w| - guard)`.
///
/// The guard is four units of `EPS` on `ν j² + |w|`.
/// `curvature_guard` is eight units of `EPS` on `|w_a| + |w_b|`.
/// A denominator inside the guard returns `None`.
fn g_abs_upper(j: i64, omega: f64, nu: f64, curvature_guard: f64) -> Option<f64> {
    if !omega.is_finite() || !nu.is_finite() || nu <= 0.0 || !curvature_guard.is_finite() {
        return None;
    }
    let jf = j as f64;
    let j2 = jf * jf;
    let scale = nu * j2 + omega.abs();
    let den = nu * j2 + omega;
    let guard = 4.0 * EPS * scale + curvature_guard;
    let room = den.abs() - guard;
    if !(room > 0.0 && room.is_finite()) {
        return None;
    }
    let magnitude = 1.0 / room;
    if magnitude.is_finite() {
        Some(magnitude)
    } else {
        None
    }
}

/// Explicit absolute pair sum plus a rigorous ultraviolet tail.
///
/// Each factor uses [`g_abs_upper`].
/// The closed cotangent sum is singular at a removable lag.
/// This sum is the bound on that lag.
/// A window whose tail is too large grows by the terms it lacks.
fn absolute_pair_direct(n: i32, w_a: f64, w_b: f64, nu: f64) -> Option<f64> {
    let n_abs = i64::from(n.unsigned_abs());
    let reach = |w: f64| -> Option<i64> {
        if w >= 0.0 {
            return Some(0);
        }
        let alpha = (-w / nu).sqrt();
        if !(alpha.is_finite() && alpha < 1.0e6) {
            return None;
        }
        Some(alpha.ceil() as i64)
    };
    let mut j_cap = n_abs
        .saturating_add(reach(w_a)?.max(reach(w_b)?))
        .saturating_add(8)
        .clamp(8, 200_000);
    let curvature_guard = 8.0 * EPS * (w_a.abs() + w_b.abs());
    let term = |j: i64| -> Option<f64> {
        let ga = g_abs_upper(j, w_a, nu, curvature_guard)?;
        let gb = g_abs_upper(j - i64::from(n), w_b, nu, curvature_guard)?;
        Some(ga * gb)
    };
    let mut partial = term(0)?;
    let mut summed = 0i64;
    loop {
        for j in summed + 1..=j_cap {
            partial += term(j)? + term(-j)?;
        }
        summed = j_cap;
        if !partial.is_finite() {
            return None;
        }
        let terms = (2 * j_cap + 1) as f64;
        let window = partial * (1.0 + 8.0 * terms * f64::EPSILON);
        let gap = (j_cap - n_abs) as f64;
        let tail = absolute_pair_tail(gap, w_a, w_b, nu)?;
        if tail <= window * 1.0e-9 + 1.0e-18 || j_cap >= 200_000 {
            let sum = window + tail;
            if sum.is_finite() && sum >= 0.0 {
                return Some(sum);
            }
            return None;
        }
        j_cap = (j_cap.saturating_mul(2)).min(200_000);
    }
}

/// `true` when `√(-w/ν)` lies in `[0.5, 1e6)`.
fn explicit_pair_helps(w: f64, nu: f64) -> bool {
    if !(w < 0.0 && w.is_finite() && nu.is_finite() && nu > 0.0) {
        return false;
    }
    let alpha = (-w / nu).sqrt();
    alpha.is_finite() && (0.5..1.0e6).contains(&alpha)
}

/// Upper bound on `Σ_j |g(j)| |g(j-n)|`.
///
/// `g(j) = 1/(ν j² + w)`.
/// The closed sum supplies the signed total.
/// A negative product is restored by twice its absolute value.
/// A Matsubara pole returns `None`.
/// The cushion covers the rounding of that restoration.
/// A curvature with `√(-w/ν)` in `[0.5, 1e6)` takes the explicit window.
/// A root at `1e6` or above refuses the pair sum.
/// The bound keeps the larger of the closed sum and that window.
/// A guard failure on that window refuses the pair sum.
fn absolute_pair_sum(n: i32, w_a: f64, w_b: f64, nu: f64) -> Option<f64> {
    if n == 0 || !(nu.is_finite() && nu > 0.0 && w_a.is_finite() && w_b.is_finite()) {
        return None;
    }
    if curvature_is_pole(w_a, nu) || curvature_is_pole(w_b, nu) {
        return None;
    }
    let closed = match matsubara_pair_sum(n, w_a, w_b, nu) {
        Some(signed) => {
            let (neg, count) = negative_product_sum(i64::from(n), w_a, w_b, nu)?;
            let raw = signed + 2.0 * neg;
            if !raw.is_finite() {
                return None;
            }
            let scale = signed.abs() + 2.0 * neg;
            let magnitude = raw.max(signed.abs());
            let cushion = scale * (1.0e-9 + count * f64::EPSILON);
            let sum = magnitude + cushion;
            if sum.is_finite() && sum >= 0.0 {
                Some(sum)
            } else {
                None
            }
        }
        None => None,
    };
    if !explicit_pair_helps(w_a, nu) && !explicit_pair_helps(w_b, nu) {
        return match closed {
            Some(sum) => Some(sum),
            None => absolute_pair_direct(n, w_a, w_b, nu),
        };
    }
    let explicit = absolute_pair_direct(n, w_a, w_b, nu)?;
    Some(match closed {
        Some(sum) => sum.max(explicit),
        None => explicit,
    })
}

/// Absolute second order charge of one rotated Fourier bin.
///
/// `j -> -j` maps the pair sum at `-lag` to the one at `lag`, and `j -> lag - j`
/// exchanges its curvatures. One sum prices both signs and both orders.
fn harmonic_abs_charge(
    rotated: &[Complex<f64>],
    d: usize,
    omega: &[f64],
    bad: &[bool],
    lag: i32,
    nu: f64,
) -> f64 {
    let mut acc = 0.0;
    for a in 0..d {
        for b in a..d {
            if !bad[a] && !bad[b] {
                continue;
            }
            let mut power = rotated[a * d + b].norm_sqr();
            if b != a {
                power += rotated[b * d + a].norm_sqr();
            }
            if power == 0.0 {
                continue;
            }
            let Some(sum) = absolute_pair_sum(lag, omega[a], omega[b], nu) else {
                return f64::INFINITY;
            };
            acc += 0.5 * power * sum;
            if !acc.is_finite() {
                return f64::INFINITY;
            }
        }
    }
    acc
}

/// Add finite nonnegative computed bounds without rounding a sum down.
/// This protects accumulation, not the FFT, rotation or pair formula.
fn suffix_bound_add(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::INFINITY;
    }
    if a == 0.0 {
        return b;
    }
    if b == 0.0 {
        return a;
    }
    if !a.is_finite() || !b.is_finite() {
        return (a + b).next_up();
    }
    let sum = crate::outward::add_up(a, b);
    if sum.is_finite() {
        sum
    } else {
        f64::INFINITY
    }
}

/// At index m, store the power and pair charge of harmonics strictly past m.
#[derive(Clone, Copy, Default)]
struct FourierTail {
    power: f64,
    bubble: f64,
}

fn fourier_tail_suffix(
    hat: &[Complex<f64>],
    nq: usize,
    omega: &[f64],
    rot: &[f64],
    beta: f64,
) -> Vec<FourierTail> {
    let d = omega.len();
    let n_avail = nq / 2 - 1;
    let (w_pos, bad) = soft_curvature(omega);
    let mixed = bad.iter().any(|flag| *flag);
    let nu = (2.0 * PI / beta).powi(2);
    let mut tails = vec![FourierTail::default(); n_avail + 1];
    // Both callers retain at least harmonic 1. Do not evaluate its pair here.
    for n in (2..=n_avail).rev() {
        let block = blk_c(hat, n, d);
        let power = frobenius_sq_c(block);
        let (positive, exceptional) = if !mixed {
            (power, 0.0)
        } else if block.iter().all(|z| z.re == 0.0 && z.im == 0.0) {
            (0.0, 0.0)
        } else {
            let rotated = rotate(block, rot, d);
            let mut positive = 0.0;
            for a in 0..d {
                for b in 0..d {
                    if !bad[a] && !bad[b] {
                        positive = suffix_bound_add(positive, rotated[a * d + b].norm_sqr());
                    }
                }
            }
            (
                positive,
                harmonic_abs_charge(&rotated, d, omega, &bad, n as i32, nu),
            )
        };
        // The softest positive curvature bounds every positive-positive
        // pair pointwise. Price each lag at its own pair sum, not the first
        // omitted lag, before combining with the exceptional-channel charge.
        let positive_charge = omitted_bubble_bound(positive, n, beta, w_pos);
        tails[n - 1] = FourierTail {
            power: suffix_bound_add(tails[n].power, power),
            bubble: suffix_bound_add(
                tails[n].bubble,
                suffix_bound_add(positive_charge, exceptional),
            ),
        };
    }
    tails
}

/// Softest positive eigenvalue, and a flag for every other eigenvalue.
fn soft_curvature(omega: &[f64]) -> (f64, Vec<bool>) {
    let mut w_pos = f64::INFINITY;
    let mut bad = vec![false; omega.len()];
    for (i, &w) in omega.iter().enumerate() {
        if w.is_finite() && w > 0.0 {
            w_pos = w_pos.min(w);
        } else {
            bad[i] = true;
        }
    }
    (w_pos, bad)
}

/// Last harmonic of the vertex sum, from the `suffix` of [`fourier_tail_suffix`].
fn fourier_vertex_nmax(
    suffix: &[FourierTail],
    nq: usize,
    beta: f64,
    eta: f64,
) -> Result<usize, SiError> {
    let n_avail = nq / 2 - 1;
    if n_avail < 1 {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Fourier tail",
        ));
    }
    let massless_coeff = (beta / (2.0 * PI)).powi(4) / 3.0;
    for (n, tail) in suffix.iter().enumerate().skip(1) {
        let covered = (tail.power * massless_coeff).max(tail.bubble);
        if covered <= eta {
            return Ok(n);
        }
    }
    Ok(n_avail)
}

fn coupling_logdet_tail(
    hat: &[Complex<f64>],
    nq: usize,
    omega: &[f64],
    rot: &[f64],
    beta: f64,
    modes: usize,
    nmax: Option<usize>,
    j_cut: Option<usize>,
    eta: f64,
) -> Result<f64, SiError> {
    let d = omega.len();
    // An omitted lag uses the tolerance of this solve. The library constant
    // would ignore a caller that asked for a different target.
    let nmax = match nmax {
        Some(n) => n,
        None => {
            let suffix = fourier_tail_suffix(hat, nq, omega, rot, beta);
            fourier_vertex_nmax(&suffix, nq, beta, eta)?
        }
    };
    let mut acc = 0.0;
    let mut zeta = ZetaTable::default();
    for n in 1..=nmax {
        // `j -> -j` maps the exterior sum at `-n` to the one at `n`.
        let mut exterior: Option<Vec<f64>> = None;
        for sign in [1i32, -1] {
            let nn = sign * n as i32;
            let un = rotate(blk_c(hat, mod_index(nn, nq), d), rot, d);
            let mut any = false;
            let mut mag2 = vec![0.0; d * d];
            for i in 0..d * d {
                mag2[i] = un[i].norm_sqr();
                if mag2[i] != 0.0 {
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let ext = match exterior.take() {
                Some(ext) => ext,
                None => exterior_matrix(n as i32, omega, beta, modes, j_cut, &mut zeta)?,
            };
            for i in 0..d * d {
                acc += mag2[i] * ext[i];
            }
            exterior = Some(ext);
        }
    }
    Ok(-0.5 * acc)
}

fn slice_cos(d: usize, k: usize) -> usize {
    if k == 0 {
        0
    } else {
        d + (k - 1) * 2 * d
    }
}

fn write_translation_columns(
    vectors: &mut [f64],
    masses: &[f64],
    rank: usize,
    spatial: usize,
) -> Result<(), SiError> {
    let atoms = masses.len() / spatial;
    for axis in 0..spatial {
        let column = 1 + axis;
        for atom in 0..atoms {
            let coordinate = spatial * atom + axis;
            let mass = masses[coordinate];
            if !(mass.is_finite() && mass > 0.0) {
                return Err(SiError::value("rigid-mode mass"));
            }
            vectors[coordinate * rank + column] = mass.sqrt();
        }
    }
    Ok(())
}

pub(crate) fn orthonormalize_kernel(
    vectors: &mut [f64],
    rows: usize,
    rank: usize,
) -> Result<(), SiError> {
    for column in 0..rank {
        for _ in 0..2 {
            for previous in 0..column {
                let mut overlap = 0.0;
                for row in 0..rows {
                    overlap += vectors[row * rank + previous] * vectors[row * rank + column];
                }
                for row in 0..rows {
                    vectors[row * rank + column] -= overlap * vectors[row * rank + previous];
                }
            }
        }
        let mut norm2 = 0.0;
        for row in 0..rows {
            let value = vectors[row * rank + column];
            norm2 += value * value;
        }
        if !(norm2.is_finite() && norm2 > 0.0) {
            return Err(SiError::value("an analytic kernel vector vanished"));
        }
        let inverse = norm2.sqrt().recip();
        for row in 0..rows {
            vectors[row * rank + column] *= inverse;
        }
    }
    Ok(())
}

/// The border `n_remove` is the phase mode, or the phase mode plus the rigid
/// motions of a free molecule or a periodic cell whose count is `n_remove`.
/// A pure translation outside these frames comes only from the count the
/// cold secant schedule passes to [`hill_log_ratio_bordered_declared`].
pub(crate) fn hill_border_motion(
    d: usize,
    n_remove: usize,
) -> Result<crate::spectral::ExternalMotion, SiError> {
    if n_remove == 1 {
        return Ok(crate::spectral::ExternalMotion::None);
    }
    let atoms = crate::spectral::cartesian_atoms(d).ok_or_else(|| {
        SiError::value(
            "the analytic Hill border supports the phase mode or the phase mode plus the rigid motions of a Cartesian frame",
        )
    })?;
    let frames = [
        crate::spectral::ExternalMotion::Molecule { linear: false },
        crate::spectral::ExternalMotion::Molecule { linear: true },
        crate::spectral::ExternalMotion::Periodic,
    ];
    for motion in frames {
        if crate::spectral::rigid_modes(motion, atoms).with_phase() == n_remove {
            return Ok(motion);
        }
    }
    Err(SiError::value(
        "the analytic Hill border supports the phase mode or the phase mode plus the rigid motions of a Cartesian frame",
    ))
}

/// The cold schedule declares zero rotations, so a declared border is the
/// phase mode plus `spatial` translations of `d / spatial` atoms.
fn declared_translation_border(spatial: usize, n_remove: usize, d: usize) -> Result<(), SiError> {
    if spatial == 0 || spatial.checked_add(1) != Some(n_remove) || d % spatial != 0 {
        return Err(SiError::value(
            "a declared translation count does not match the Hill border",
        ));
    }
    Ok(())
}

pub(crate) fn analytic_kernel_vectors(
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    beta: f64,
    modes: usize,
    n_remove: usize,
    declared_translations: Option<usize>,
) -> Result<(Vec<f64>, usize), SiError> {
    let d = masses.len();
    // An empty border refuses here, since `rank - 1` underflows at zero.
    if n_remove == 0 || d == 0 {
        return Err(SiError::value(
            "the Hill border does not match the coordinate count",
        ));
    }
    if k_count < 2 || coeff.len() != k_count * d {
        return Err(SiError::value("analytic kernel dimensions"));
    }
    if !(beta.is_finite() && beta > 0.0) {
        return Err(SiError::value("a Hill period is not finite and positive"));
    }
    let cartesian = hill_border_motion(d, n_remove);
    let rank = n_remove;
    let nmat = d * (2 * modes + 1);
    let mut vectors = vec![0.0; nmat * rank];
    let retained = modes.min(k_count - 1);
    let root_two = 2.0_f64.sqrt();
    for k in 1..=retained {
        let sin = slice_cos(d, k) + d;
        let frequency = 2.0 * PI * k as f64 / beta;
        for coordinate in 0..d {
            vectors[(sin + coordinate) * rank] =
                -frequency * masses[coordinate].sqrt() * coeff[k * d + coordinate] / root_two;
        }
    }
    // A declared translation count is the border even when a Cartesian
    // frame has the same `n_remove`. The cold schedule declares zero
    // rotations on this path, so the border is the phase mode plus those
    // translations: `n_remove == t + 1`. The declared count is checked
    // before any `Ok` return, including the phase-only kernel.
    if let Some(spatial) = declared_translations {
        declared_translation_border(spatial, n_remove, d)?;
        write_translation_columns(&mut vectors, masses, rank, spatial)?;
        orthonormalize_kernel(&mut vectors, nmat, rank)?;
        return Ok((vectors, rank));
    }
    if rank == 1 {
        orthonormalize_kernel(&mut vectors, nmat, rank)?;
        return Ok((vectors, rank));
    }

    match cartesian {
        Ok(motion) => {
            let atoms = d / 3;
            let total_mass: f64 = (0..atoms).map(|atom| masses[3 * atom]).sum();
            if !(total_mass.is_finite() && total_mass > 0.0) {
                return Err(SiError::value("rigid-mode mass"));
            }
            let modes = crate::spectral::rigid_modes(motion, atoms);
            let axes = crate::spectral::rotation_axes(&coeff[..d], masses, modes.rotations)?;
            for axis in 0..modes.translations {
                let column = 1 + axis;
                for atom in 0..atoms {
                    let coordinate = 3 * atom + axis;
                    vectors[coordinate * rank + column] = masses[coordinate].sqrt();
                }
            }
            for k in 0..=retained {
                let mut center = [0.0; 3];
                for atom in 0..atoms {
                    let mass = masses[3 * atom];
                    for coordinate in 0..3 {
                        center[coordinate] += mass * coeff[k * d + 3 * atom + coordinate];
                    }
                }
                for value in &mut center {
                    *value /= total_mass;
                }
                let cosine = slice_cos(d, k);
                let scale = if k == 0 { 1.0 } else { root_two.recip() };
                for atom in 0..atoms {
                    let base = k * d + 3 * atom;
                    let position = [
                        coeff[base] - center[0],
                        coeff[base + 1] - center[1],
                        coeff[base + 2] - center[2],
                    ];
                    for (axis, e) in axes.iter().enumerate() {
                        let rotated = [
                            e[1] * position[2] - e[2] * position[1],
                            e[2] * position[0] - e[0] * position[2],
                            e[0] * position[1] - e[1] * position[0],
                        ];
                        let column = 1 + modes.translations + axis;
                        for coordinate in 0..3 {
                            let row = cosine + 3 * atom + coordinate;
                            vectors[row * rank + column] =
                                scale * masses[3 * atom + coordinate].sqrt() * rotated[coordinate];
                        }
                    }
                }
            }
        }
        Err(err) => return Err(err),
    }
    orthonormalize_kernel(&mut vectors, nmat, rank)?;
    Ok((vectors, rank))
}

pub(crate) fn real_hill_matrix(
    re: &[f64],
    im: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    modes: usize,
    band: usize,
) -> Vec<f64> {
    let n = d * (2 * modes + 1);
    let mut a = vec![0.0; n * n];
    let add = |a: &mut [f64],
               r0: usize,
               c0: usize,
               src_n: usize,
               scale: f64,
               part_im: bool,
               trans: bool| {
        let src = if part_im { im } else { re };
        let base = src_n * d * d;
        for i in 0..d {
            for j in 0..d {
                let v = if trans {
                    src[base + j * d + i]
                } else {
                    src[base + i * d + j]
                };
                a[(r0 + i) * n + (c0 + j)] += scale * v;
            }
        }
    };
    for k in 0..=modes {
        let nu2 = (2.0 * PI * k as f64 / beta).powi(2);
        let sc = slice_cos(d, k);
        for i in 0..d {
            a[(sc + i) * n + (sc + i)] += nu2;
        }
        add(&mut a, sc, sc, 0, 1.0, false, false);
        if k == 0 {
            continue;
        }
        let ss = sc + d;
        for i in 0..d {
            a[(ss + i) * n + (ss + i)] += nu2;
        }
        add(&mut a, ss, ss, 0, 1.0, false, false);
        let n2 = (2 * k) as i32;
        if (n2.unsigned_abs() as usize) <= band {
            let ix = mod_index(n2, nq);
            add(&mut a, sc, sc, ix, 1.0, false, false);
            add(&mut a, ss, ss, ix, -1.0, false, false);
            add(&mut a, sc, ss, ix, -1.0, true, false);
            add(&mut a, ss, sc, ix, -1.0, true, false);
        }
        if k <= band {
            let ix = mod_index(k as i32, nq);
            let s2 = 2.0_f64.sqrt();
            add(&mut a, 0, sc, ix, s2, false, false);
            add(&mut a, sc, 0, ix, s2, false, false);
            add(&mut a, 0, ss, ix, -s2, true, false);
            add(&mut a, ss, 0, ix, -s2, true, false);
        }
    }
    let lag_max = band.min(modes.saturating_sub(1));
    for lag in 1..=lag_max {
        let r_neg = mod_index(-(lag as i32), nq);
        let i_pos = mod_index(lag as i32, nq);
        for j in 1..=(modes - lag) {
            let k = j + lag;
            let sum_idx = (j + k) as i32;
            let use_sum = (sum_idx.unsigned_abs() as usize) <= band;
            let sum_n = if use_sum { mod_index(sum_idx, nq) } else { 0 };
            let jc = slice_cos(d, j);
            let js = jc + d;
            let kc = slice_cos(d, k);
            let ks = kc + d;
            for r in 0..d {
                for c in 0..d {
                    let rn = re[r_neg * d * d + r * d + c];
                    let rs = if use_sum {
                        re[sum_n * d * d + r * d + c]
                    } else {
                        0.0
                    };
                    let rn_t = re[r_neg * d * d + c * d + r];
                    let rs_t = if use_sum {
                        re[sum_n * d * d + c * d + r]
                    } else {
                        0.0
                    };
                    a[(jc + r) * n + (kc + c)] += rn + rs;
                    a[(kc + r) * n + (jc + c)] += rn_t + rs_t;
                    let sv = rn - rs;
                    a[(js + r) * n + (ks + c)] += sv;
                    let rn_st = re[r_neg * d * d + c * d + r];
                    let rs_st = if use_sum {
                        re[sum_n * d * d + c * d + r]
                    } else {
                        0.0
                    };
                    a[(ks + r) * n + (js + c)] += rn_st - rs_st;
                    let ineg = im[r_neg * d * d + r * d + c];
                    let is = if use_sum {
                        im[sum_n * d * d + r * d + c]
                    } else {
                        0.0
                    };
                    let mj = ineg - is;
                    a[(jc + r) * n + (ks + c)] += mj;
                    let ineg_t = im[r_neg * d * d + c * d + r];
                    let is_t = if use_sum {
                        im[sum_n * d * d + c * d + r]
                    } else {
                        0.0
                    };
                    a[(ks + r) * n + (jc + c)] += ineg_t - is_t;
                    let ipos = im[i_pos * d * d + r * d + c];
                    let mk = ipos - is;
                    a[(kc + r) * n + (js + c)] += mk;
                    let ipos_t = im[i_pos * d * d + c * d + r];
                    a[(js + r) * n + (kc + c)] += ipos_t - is_t;
                }
            }
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            let s = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = s;
            a[j * n + i] = s;
        }
    }
    a
}

/// Build the real Fourier Hill matrix up to positive frequency `modes` in the
/// eigenbasis of the mean Hessian `W_0`, returning `(matrix, mean_eigenvalues)`.
pub(crate) fn real_hill_matrix_in_mean_basis(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    modes: usize,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    if nq < 4 || d == 0 || !beta.is_finite() || beta <= 0.0 || w_samples.len() != nq * d * d {
        return Err(SiError::value(
            "invalid Hill sample dimensions or inverse temperature",
        ));
    }
    if w_samples.iter().any(|x| !x.is_finite()) {
        return Err(SiError::value("Hill samples must be finite"));
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    let mut w0 = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            w0[i * d + j] = 0.5 * (hat[i * d + j].re + hat[j * d + i].re);
        }
    }
    let (mean_evals, rot) = linalg::eigh(&w0, d)?;
    let mut re = vec![0.0; nq * d * d];
    let mut im = vec![0.0; nq * d * d];
    for n in 0..nq {
        let rotated = rotate(blk_c(&hat, n, d), &rot, d);
        let base = n * d * d;
        for idx in 0..d * d {
            re[base + idx] = rotated[idx].re;
            im[base + idx] = rotated[idx].im;
        }
    }
    let band = nq / 2;
    let matrix = real_hill_matrix(&re, &im, nq, d, beta, modes, band);
    Ok((matrix, mean_evals))
}

fn vertex_shell(hat: &[Complex<f64>], nq: usize, d: usize) -> (Vec<f64>, usize, f64) {
    let n_avail = nq / 2 - 1;
    let mut norms = vec![0.0; n_avail];
    for n in 1..=n_avail {
        norms[n - 1] = frobenius_sq_c(blk_c(hat, n, d)).sqrt();
    }
    let total: f64 = norms.iter().sum();
    let mut nmax = 2usize;
    let mut relative = 1.0;
    if total > 0.0 {
        loop {
            let tail: f64 = if nmax < norms.len() {
                norms[nmax..].iter().sum()
            } else {
                0.0
            };
            relative = 3.0 * tail / total;
            if relative <= 1.0 || nmax * 2 >= n_avail {
                break;
            }
            nmax *= 2;
        }
    }
    (norms, nmax, relative)
}

/// Pre-rotated positive Fourier harmonics `U_k = Rᵀ Ŵ_k R` (`k >= 1`) in
/// split real/imaginary layout, shared across `third_order` and
/// `diagram_matsubara_bound` within `select_modes`.
struct RotatedHarmonics {
    d: usize,
    /// Index `k - 1` stores harmonic `k >= 1`.
    blocks: Vec<RotatedBlock>,
}

struct RotatedBlock {
    re: Vec<f64>,
    im: Vec<f64>,
    has_im: bool,
    /// Elementwise `|U_k[a, b]|^2`.
    mag2: Vec<f64>,
    /// Column squared norms `Σ_a |U_k[a, c]|^2`.
    col_sq: Vec<f64>,
    /// Frobenius norm `‖U_k‖_F`.
    norm_frob: f64,
}

impl RotatedHarmonics {
    fn new(d: usize) -> Self {
        Self {
            d,
            blocks: Vec::new(),
        }
    }

    fn ensure(&mut self, hat: &[Complex<f64>], nq: usize, rot: &[f64], max_k: usize) {
        let d = self.d;
        while self.blocks.len() < max_k {
            let k = self.blocks.len() + 1;
            let (re, im) = rotate_split(blk_c(hat, mod_index(k as i32, nq), d), rot, d);
            let has_im = im.iter().any(|&v| v != 0.0);
            let mut mag2 = vec![0.0; d * d];
            let mut col_sq = vec![0.0; d];
            let mut frob2 = 0.0;
            for a in 0..d {
                let row = a * d;
                for b in 0..d {
                    let m2 = re[row + b] * re[row + b] + im[row + b] * im[row + b];
                    mag2[row + b] = m2;
                    col_sq[b] += m2;
                    frob2 += m2;
                }
            }
            self.blocks.push(RotatedBlock {
                re,
                im,
                has_im,
                mag2,
                col_sq,
                norm_frob: frob2.sqrt(),
            });
        }
    }

    #[inline]
    fn get(&self, k_abs: usize) -> &RotatedBlock {
        &self.blocks[k_abs - 1]
    }
}

fn third_order(
    hat: &[Complex<f64>],
    nq: usize,
    omega: &[f64],
    rot: &[f64],
    beta: f64,
    modes: usize,
    nmax: usize,
) -> f64 {
    let mut cache = RotatedHarmonics::new(omega.len());
    cache.ensure(hat, nq, rot, 2 * nmax);
    third_order_cached(&cache, omega, beta, modes, nmax)
}

/// Magnitude an explicit cutoff charges: the diagram, the power tail past
/// `modes`, and the vertex and Matsubara remainders of that diagram.
#[allow(clippy::too_many_arguments)]
fn explicit_cutoff_charge(
    hat: &[Complex<f64>],
    nq: usize,
    omega: &[f64],
    rot: &[f64],
    beta: f64,
    modes: usize,
    diagram: f64,
    v_nmax: usize,
    suffix: &[FourierTail],
) -> f64 {
    let (norms, _, _) = vertex_shell(hat, nq, omega.len());
    let n_avail = nq / 2 - 1;
    let n_hi = (n_avail.saturating_sub(1)).min(v_nmax.saturating_mul(2));
    let long = if n_hi > v_nmax {
        third_order(hat, nq, omega, rot, beta, modes, n_hi)
    } else {
        diagram
    };
    let delta = (long - diagram).abs();
    let nxt = n_hi.saturating_mul(2);
    let vertex_remainder = if delta == 0.0 || nxt == 0 || nxt > norms.len() || n_hi == 0 {
        0.0
    } else if norms[n_hi - 1] > 0.0 && norms[nxt - 1] < norms[n_hi - 1] {
        let ratio = norms[nxt - 1] / norms[n_hi - 1];
        if ratio < 1.0 {
            delta * ratio / (1.0 - ratio)
        } else {
            delta
        }
    } else {
        delta
    };
    let mut cache = RotatedHarmonics::new(omega.len());
    cache.ensure(hat, nq, rot, 2 * n_hi.max(1));
    let matsubara_remainder = diagram_matsubara_bound_cached(&cache, omega, beta, modes, n_hi);
    let tail = suffix.get(modes).copied().unwrap_or(FourierTail {
        power: f64::INFINITY,
        bubble: f64::INFINITY,
    });
    let scale = (beta / (2.0 * PI)).powi(4);
    let massless = 0.5 * tail.power * scale * (2.0 / (3.0 * (modes as f64).powi(3)));
    massless.max(tail.bubble) + diagram.abs() + vertex_remainder + matsubara_remainder
}

fn third_order_cached(
    cache: &RotatedHarmonics,
    omega: &[f64],
    beta: f64,
    modes: usize,
    nmax: usize,
) -> f64 {
    use ndarray::linalg::general_mat_mul;
    use ndarray::{ArrayView2, ArrayViewMut2};
    let d = omega.len();
    let dd = d * d;
    let nmax_i = nmax as i32;
    let jmax = (modes + modes).max(2 * nmax + 2) as i32;
    let span = (2 * nmax) as i32;
    let nu = (2.0 * PI / beta).powi(2);
    // `g_j = (ν j² + ω)⁻¹` depends only on `|j|`, so store `0..=jmax`.
    let n_abs_j = jmax as usize + 1;
    let mut green = vec![0.0; n_abs_j * d];
    for j in 0..n_abs_j {
        let j2 = (j as f64) * (j as f64);
        let row = &mut green[j * d..(j + 1) * d];
        for a in 0..d {
            let den = nu * j2 + omega[a];
            if den.abs() > EPS * (nu * j2 + omega[a].abs()) {
                row[a] = 1.0 / den;
            }
        }
    }
    let g_row = |j: i32| -> Option<&[f64]> {
        let ja = j.unsigned_abs() as usize;
        if ja > jmax as usize {
            None
        } else {
            Some(&green[ja * d..(ja + 1) * d])
        }
    };
    let mut ns_m = Vec::with_capacity(2 * nmax);
    for m in -nmax_i..=nmax_i {
        if m != 0 {
            ns_m.push(m);
        }
    }
    let modes_i = modes as i32;
    let mut acc = 0.0;
    let mut scaled_re = vec![0.0; dd];
    let mut scaled_im = vec![0.0; dd];
    let mut inner_re = vec![0.0; dd];
    let mut inner_im = vec![0.0; dd];
    // For real `W(τ)`, `U_{-k} = conj(U_k)` and `G_{-j} = G_j`, so
    // `(n, m, p, j)` and `(-n, -m, -p, -j)` contribute identical real parts.
    // Summing over `n in 1..=nmax` and doubling is algebraically exact.
    let use_gemm = d >= 6;
    for n in 1..=nmax_i {
        let un = cache.get(n as usize);
        for &m in &ns_m {
            let p = -(n + m);
            if p == 0 || p < -span || p > span {
                continue;
            }
            let um = cache.get(m.unsigned_abs() as usize);
            let up = cache.get(p.unsigned_abs() as usize);
            let sm = if m > 0 { 1.0 } else { -1.0 };
            let sp = if p > 0 { 1.0 } else { -1.0 };
            let need_inner_im = un.has_im && (um.has_im || up.has_im);
            let um_re_v = ArrayView2::from_shape((d, d), &um.re).expect("d × d um_re");
            let um_im_v = ArrayView2::from_shape((d, d), &um.im).expect("d × d um_im");
            for j in -jmax..=jmax {
                let jn = j - n;
                let jp = jn - m;
                if j.abs().max(jn.abs()).max(jp.abs()) <= modes_i {
                    continue;
                }
                let (Some(g0), Some(gn), Some(gp)) = (g_row(j), g_row(jn), g_row(jp)) else {
                    continue;
                };
                for c in 0..d {
                    let w = gp[c];
                    let off = c * d;
                    for a in 0..d {
                        scaled_re[off + a] = up.re[off + a] * w;
                    }
                    if up.has_im {
                        let wi = sp * w;
                        for a in 0..d {
                            scaled_im[off + a] = up.im[off + a] * wi;
                        }
                    }
                }
                if use_gemm {
                    let sr_v = ArrayView2::from_shape((d, d), &scaled_re).expect("d × d sr");
                    let mut ir_v =
                        ArrayViewMut2::from_shape((d, d), &mut inner_re).expect("d × d ir");
                    general_mat_mul(1.0, &um_re_v, &sr_v, 0.0, &mut ir_v);
                    if um.has_im && up.has_im {
                        let si_v = ArrayView2::from_shape((d, d), &scaled_im).expect("d × d si");
                        general_mat_mul(-sm, &um_im_v, &si_v, 1.0, &mut ir_v);
                    }
                    if need_inner_im {
                        let mut ii_v =
                            ArrayViewMut2::from_shape((d, d), &mut inner_im).expect("d × d ii");
                        if up.has_im {
                            let si_v =
                                ArrayView2::from_shape((d, d), &scaled_im).expect("d × d si");
                            general_mat_mul(1.0, &um_re_v, &si_v, 0.0, &mut ii_v);
                            if um.has_im {
                                general_mat_mul(sm, &um_im_v, &sr_v, 1.0, &mut ii_v);
                            }
                        } else {
                            general_mat_mul(sm, &um_im_v, &sr_v, 0.0, &mut ii_v);
                        }
                    }
                } else {
                    inner_re.fill(0.0);
                    for b in 0..d {
                        let row = &mut inner_re[b * d..(b + 1) * d];
                        for c in 0..d {
                            let lr = um.re[b * d + c];
                            let right = &scaled_re[c * d..(c + 1) * d];
                            for (out, &val) in row.iter_mut().zip(right) {
                                *out += lr * val;
                            }
                            if um.has_im && up.has_im {
                                let li = -sm * um.im[b * d + c];
                                let right_i = &scaled_im[c * d..(c + 1) * d];
                                for (out, &val) in row.iter_mut().zip(right_i) {
                                    *out += li * val;
                                }
                            }
                        }
                    }
                    if need_inner_im {
                        inner_im.fill(0.0);
                        for b in 0..d {
                            let row = &mut inner_im[b * d..(b + 1) * d];
                            for c in 0..d {
                                if up.has_im {
                                    let lr = um.re[b * d + c];
                                    let right_i = &scaled_im[c * d..(c + 1) * d];
                                    for (out, &val) in row.iter_mut().zip(right_i) {
                                        *out += lr * val;
                                    }
                                }
                                if um.has_im {
                                    let li = sm * um.im[b * d + c];
                                    let right_r = &scaled_re[c * d..(c + 1) * d];
                                    for (out, &val) in row.iter_mut().zip(right_r) {
                                        *out += li * val;
                                    }
                                }
                            }
                        }
                    }
                }
                let mut term = 0.0;
                if need_inner_im {
                    for a in 0..d {
                        let mut partial = 0.0;
                        let a_off = a * d;
                        for b in 0..d {
                            let ba = b * d + a;
                            partial += gn[b]
                                * (un.re[a_off + b] * inner_re[ba]
                                    - un.im[a_off + b] * inner_im[ba]);
                        }
                        term += g0[a] * partial;
                    }
                } else {
                    for a in 0..d {
                        let mut partial = 0.0;
                        let a_off = a * d;
                        for b in 0..d {
                            partial += gn[b] * (un.re[a_off + b] * inner_re[b * d + a]);
                        }
                        term += g0[a] * partial;
                    }
                }
                acc += term;
            }
        }
    }
    (2.0 * acc) / 3.0
}

#[cfg(test)]
fn diagram_matsubara_bound(
    hat: &[Complex<f64>],
    nq: usize,
    omega: &[f64],
    rot: &[f64],
    beta: f64,
    modes: usize,
    nmax: usize,
) -> f64 {
    let mut cache = RotatedHarmonics::new(omega.len());
    cache.ensure(hat, nq, rot, 2 * nmax);
    diagram_matsubara_bound_cached(&cache, omega, beta, modes, nmax)
}

fn diagram_matsubara_bound_cached(
    cache: &RotatedHarmonics,
    omega: &[f64],
    beta: f64,
    modes: usize,
    nmax: usize,
) -> f64 {
    let d = omega.len();
    let nmax_i = nmax as i32;
    let mut ns = Vec::with_capacity(2 * nmax);
    for n in -nmax_i..=nmax_i {
        if n != 0 {
            ns.push(n);
        }
    }
    let nu = (2.0 * PI / beta).powi(2);
    let j_lo = 2 * modes as i32 + 1;
    let j_hi = 4 * modes as i32;
    let max_k = (j_hi + 2 * nmax_i) as usize;
    // Precompute `g_k[a]²` for all `|k| <= j_hi + 2*nmax` once.
    let mut g2 = vec![0.0; (max_k + 1) * d];
    for k in 0..=max_k {
        let k2 = (k as f64) * (k as f64);
        let row = &mut g2[k * d..(k + 1) * d];
        for a in 0..d {
            let den = nu * k2 + omega[a];
            if den.abs() > EPS * (nu * k2 + omega[a].abs()) {
                let g = 1.0 / den;
                row[a] = g * g;
            }
        }
    }
    // `j -> -j` maps `(n, m, p) -> (-n, -m, -p)` with identical `|U_k|²` and
    // `g_k²`, so summing `j = +jabs` and multiplying by 2 is exact.
    let mut acc = 0.0;
    for jabs in j_lo..=j_hi {
        let g0_sq = &g2[jabs as usize * d..(jabs as usize + 1) * d];
        for &n in &ns {
            let jn = jabs - n;
            let gn_sq = &g2[jn.unsigned_abs() as usize * d..(jn.unsigned_abs() as usize + 1) * d];
            let un = cache.get(n.unsigned_abs() as usize);
            let mut s_a = 0.0;
            for a in 0..d {
                let g0a = g0_sq[a];
                if g0a == 0.0 {
                    continue;
                }
                let row = &un.mag2[a * d..(a + 1) * d];
                let mut inner = 0.0;
                for b in 0..d {
                    inner += row[b] * gn_sq[b];
                }
                s_a += g0a * inner;
            }
            if s_a == 0.0 {
                continue;
            }
            let sqrt_sa = s_a.sqrt();
            for &m in &ns {
                let p = -(n + m);
                if p == 0 || p > 2 * nmax_i || p < -2 * nmax_i {
                    continue;
                }
                let sqrt_sb = cache.get(m.unsigned_abs() as usize).norm_frob;
                if sqrt_sb == 0.0 {
                    continue;
                }
                let jp = (jn - m).unsigned_abs() as usize;
                let gp_sq = &g2[jp * d..(jp + 1) * d];
                let up_col_sq = &cache.get(p.unsigned_abs() as usize).col_sq;
                let mut s_c = 0.0;
                for c in 0..d {
                    s_c += gp_sq[c] * up_col_sq[c];
                }
                acc += sqrt_sa * sqrt_sb * s_c.sqrt();
            }
        }
    }
    2.0 * acc
}

struct Cutoff {
    modes: usize,
    bound: f64,
    third_order: f64,
    vertex_nmax: usize,
    #[allow(dead_code)]
    vertex_relative: f64,
    test_met: bool,
    vertex_remainder: f64,
    matsubara_remainder: f64,
}

/// Name the explicit cutoff when a near-zero mean curvature is what stops
/// the search. The audits keep the translations, so a free molecule has no
/// automatic cutoff even though the rate route removes those channels.
fn explicit_cutoff_hint(omega: &[f64]) -> String {
    let scale = omega
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let smallest = omega
        .iter()
        .fold(f64::INFINITY, |least, value| least.min(value.abs()));
    let level = rgsaddle::eigensolve::relative_zero_tolerance(scale, omega.len());
    if smallest <= level {
        format!(
            "; the smallest mean curvature {smallest:.6e} is within {level:.6e} of zero, so pass an explicit cutoff: this audit keeps the translations when it chooses one"
        )
    } else {
        String::new()
    }
}

fn select_modes(
    hat: &[Complex<f64>],
    nq: usize,
    omega: &[f64],
    rot: &[f64],
    beta: f64,
    tol: f64,
    suffix: &[FourierTail],
) -> Result<Cutoff, SiError> {
    let d = omega.len();
    let n_avail = nq / 2 - 1;
    // Mode k couples to itself through the Fourier weight at 2k. That bin is
    // past the Nyquist index nq/2 once 4k >= nq, and the periodic DFT then
    // returns the conjugate of harmonic nq-2k instead of harmonic 2k.
    let mode_limit = nq / 4;
    if n_avail <= 2 || mode_limit <= 2 {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill cutoff",
        ));
    }
    let scale = (beta / (2.0 * PI)).powi(4);
    let (norms, v_nmax, relative) = vertex_shell(hat, nq, d);
    let mut cache = RotatedHarmonics::new(d);
    cache.ensure(hat, nq, rot, 2 * v_nmax);
    let mut tried: Vec<Cutoff> = Vec::new();
    let mut seen = vec![false; n_avail + 1];
    let mut passed: Option<usize> = None;

    let eval_basic = |m: usize, cache: &RotatedHarmonics| -> Cutoff {
        let tail = suffix[m];
        let massless = 0.5 * tail.power * scale * (2.0 / (3.0 * (m as f64).powi(3)));
        let bound = massless.max(tail.bubble);
        let third = third_order_cached(cache, omega, beta, m, v_nmax);
        let third_band = third.abs() * (1.0 + relative);
        Cutoff {
            modes: m,
            bound,
            third_order: third,
            vertex_nmax: v_nmax,
            vertex_relative: relative,
            test_met: bound < tol && third_band < tol,
            vertex_remainder: 0.0,
            matsubara_remainder: 0.0,
        }
    };

    let consider = |m: usize,
                    cache: &mut RotatedHarmonics,
                    tried: &mut Vec<Cutoff>,
                    seen: &mut [bool],
                    passed: &mut Option<usize>| {
        if m < 2 || m >= mode_limit || seen[m] {
            return false;
        }
        let mut row = eval_basic(m, cache);
        seen[m] = true;
        if row.test_met {
            let n_lo = row.vertex_nmax;
            let n_hi = (n_avail - 1).min(n_lo * 2);
            cache.ensure(hat, nq, rot, 2 * n_hi);
            let long = third_order_cached(cache, omega, beta, m, n_hi);
            let delta = (long - row.third_order).abs();
            let nxt = n_hi * 2;
            let shell_rem = if delta == 0.0 || nxt > norms.len() {
                0.0
            } else if norms[n_hi - 1] > 0.0 && norms[nxt - 1] < norms[n_hi - 1] {
                let r = norms[nxt - 1] / norms[n_hi - 1];
                delta * r / (1.0 - r)
            } else {
                delta
            };
            let tail_rem = diagram_matsubara_bound_cached(cache, omega, beta, m, n_hi);
            row.third_order = long;
            row.vertex_remainder = shell_rem;
            row.matsubara_remainder = tail_rem;
            row.test_met = row.bound < tol && long.abs() + shell_rem + tail_rem < tol;
            tried.push(row);
            if tried.last().unwrap().test_met {
                *passed = Some(tried.len() - 1);
            }
        } else {
            tried.push(row);
        }
        true
    };

    consider(2, &mut cache, &mut tried, &mut seen, &mut passed);
    while passed.is_none() {
        let mut pred: Option<usize> = None;
        if tried.len() >= 2 {
            let aim = if relative > -1.0 {
                tol / (1.0 + relative)
            } else {
                tol
            };
            pred = geometric_mode(
                tried[tried.len() - 2].modes,
                tried[tried.len() - 2].third_order,
                tried[tried.len() - 1].modes,
                tried[tried.len() - 1].third_order,
                aim,
                mode_limit,
            );
        }
        if let Some(p) = pred {
            if !seen[p] {
                consider(p, &mut cache, &mut tried, &mut seen, &mut passed);
                continue;
            }
        }
        let last_m = tried.last().map(|r| r.modes).unwrap_or(2);
        let mut step = 2usize;
        while step * 2 <= last_m {
            step *= 2;
        }
        let mut nxt = step * 2;
        while nxt < mode_limit && seen[nxt] {
            nxt *= 2;
        }
        if nxt >= mode_limit {
            break;
        }
        if !consider(nxt, &mut cache, &mut tried, &mut seen, &mut passed) {
            break;
        }
    }
    match passed {
        Some(i) => Ok(tried.swap_remove(i)),
        // The harmonics that a finer grid adds carry rounding noise at least,
        // so a curvature at a pole keeps its infinite price on every grid.
        None if suffix[mode_limit - 1].bubble.is_infinite() => Err(SiError::runtime(format!(
            "no Hill cutoff below the sample Nyquist index meets the tolerance: an omitted harmonic couples to a mean curvature at a Matsubara pole{}",
            explicit_cutoff_hint(omega)
        ))),
        None => Err(SiError::coarse(format!(
            "no Hill cutoff below the sample Nyquist index meets the tolerance{}",
            explicit_cutoff_hint(omega)
        ))),
    }
}

fn geometric_mode(
    m0: usize,
    third0: f64,
    m1: usize,
    third1: f64,
    tol: f64,
    nmax: usize,
) -> Option<usize> {
    let a0 = third0.abs();
    let a1 = third1.abs();
    if m1 <= m0 || !(a0 > a1 && a1 > tol) {
        return None;
    }
    let ratio = a1 / a0;
    if !(ratio > 0.0 && ratio < 1.0) {
        return None;
    }
    let steps = rgsafemath_core::ln_certified(tol / a1) / rgsafemath_core::ln_certified(ratio);
    if steps <= 0.0 {
        return None;
    }
    let guess = (m1 as f64 + (m1 - m0) as f64 * steps).ceil() as usize;
    if guess <= m1 || guess >= nmax {
        return None;
    }
    Some(guess)
}

pub fn hill_log_ratio(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
) -> Result<HillRatio, SiError> {
    hill_log_ratio_with_index::<1>(w_samples, nq, d, beta, n_remove, modes, coupling_tail)
}

pub(crate) fn hill_log_ratio_with_index<const EXPECTED_INDEX: usize>(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
) -> Result<HillRatio, SiError> {
    hill_log_ratio_tol_impl::<EXPECTED_INDEX>(
        w_samples,
        nq,
        d,
        beta,
        n_remove,
        modes,
        coupling_tail,
        logdet_tolerance(),
        None,
        None,
    )
}

/// Hill determinant with the time-translation mode removed by its analytic
/// mass-weighted Fourier coefficients.
///
/// A border that holds more than the phase mode states that the surface is
/// invariant under total translations. The three translations are then null
/// vectors of every sampled Hessian, and the sums over the modes past the
/// cutoff run in their orthogonal complement. The function refuses unequal
/// masses within an atom. It also refuses when `||W t|| / ||W||` over the
/// three translations is above the rounding level of a dot product of
/// length `d`: a pinned atom or an external field moves those channels, and
/// dropping them would drop physical curvature. Samples formed from
/// differences of forces are above that level too. The rates on an orbit
/// settle those with the forces of the surface. A curvature at zero would put
/// an infinite price on an omitted harmonic that couples to it. The retained
/// section and its normalization keep all coordinates. A non-finite
/// `log_ratio`, `raw` or `third_order` is refused.
pub fn hill_log_ratio_bordered(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
) -> Result<HillRatio, SiError> {
    hill_log_ratio_bordered_tol(
        w_samples,
        nq,
        d,
        beta,
        coeff,
        k_count,
        masses,
        n_remove,
        modes,
        coupling_tail,
        logdet_tolerance(),
    )
}

/// [`hill_log_ratio_bordered`] with the log-determinant tolerance of one solve.
#[allow(clippy::too_many_arguments)]
pub fn hill_log_ratio_bordered_tol(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
    eta: f64,
) -> Result<HillRatio, SiError> {
    if masses.len() != d {
        return Err(SiError::value("analytic phase mode dimensions"));
    }
    let orbit = HillOrbit {
        coeff,
        k_count,
        masses,
        beta,
        n_remove,
    };
    let leak = translation_rounding(d);
    hill_log_ratio_on_orbit(&orbit, w_samples, nq, modes, coupling_tail, eta, leak)
}

/// [`hill_log_ratio_bordered_tol`] that accepts `||W t|| / ||W||` up to
/// `leak`, a level from [`translation_level`].
///
/// What a ratio above the rounding level can do to `ln kappa` is added to the
/// error budget `third_order`.
pub(crate) fn hill_log_ratio_on_orbit(
    orbit: &HillOrbit<'_>,
    w_samples: &[f64],
    nq: usize,
    modes: Option<usize>,
    coupling_tail: bool,
    eta: f64,
    leak: f64,
) -> Result<HillRatio, SiError> {
    let d = orbit.masses.len();
    let mut result = hill_log_ratio_tol_impl::<1>(
        w_samples,
        nq,
        d,
        orbit.beta,
        orbit.n_remove,
        modes,
        coupling_tail,
        eta,
        Some((orbit, leak)),
        None,
    )?;
    let rounding = translation_rounding(d);
    if orbit.n_remove > 1 && leak > rounding {
        let (ratio, norm) = translation_leak(w_samples, nq, d, orbit.masses);
        if ratio > rounding {
            // `ln kappa` holds minus one half of the log-determinant.
            let charge = 2.0 * translation_charge(ratio, norm, orbit.beta);
            result.third_order += charge.copysign(result.third_order);
        }
    }
    Ok(result)
}

/// The analytic border of [`hill_log_ratio_bordered_declared`]: the orbit
/// cosines, the masses, the removed count and the translation count the cold
/// secant schedule declared.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeclaredHillBorder<'a> {
    pub(crate) coeff: &'a [f64],
    pub(crate) k_count: usize,
    pub(crate) masses: &'a [f64],
    pub(crate) n_remove: usize,
    pub(crate) translations: Option<usize>,
}

/// [`hill_log_ratio_bordered`] with the translation count the cold secant
/// schedule declared. `Some(t)` builds those translations and the phase mode
/// (`n_remove == t + 1`) in place of a Cartesian frame of the same count.
/// `None` leaves a count that [`hill_border_motion`] rejects as that error.
pub(crate) fn hill_log_ratio_bordered_declared(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    border: DeclaredHillBorder<'_>,
    modes: Option<usize>,
    coupling_tail: bool,
) -> Result<HillRatio, SiError> {
    let orbit = HillOrbit {
        coeff: border.coeff,
        k_count: border.k_count,
        masses: border.masses,
        beta,
        n_remove: border.n_remove,
    };
    let leak = translation_rounding(d);
    hill_log_ratio_tol_impl::<1>(
        w_samples,
        nq,
        d,
        beta,
        border.n_remove,
        modes,
        coupling_tail,
        logdet_tolerance(),
        Some((&orbit, leak)),
        border.translations,
    )
}

/// [`hill_log_ratio_bordered`] with a rigid border: a border of the phase mode
/// alone is refused.
#[allow(clippy::too_many_arguments)]
pub fn hill_log_ratio_bordered_translation_tail(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
) -> Result<HillRatio, SiError> {
    if n_remove <= 1 || d < 6 || masses.len() != d {
        return Err(SiError::value(
            "translation-reduced Hill requires a rigid border",
        ));
    }
    hill_log_ratio_bordered(
        w_samples,
        nq,
        d,
        beta,
        coeff,
        k_count,
        masses,
        n_remove,
        modes,
        coupling_tail,
    )
}

/// Largest `||W t|| / ||W||` that the rounding of a dot product of length `d`
/// explains.
///
/// `t` is a mass-weighted Cartesian translation, normalized. A translation
/// invariant surface has `W t = 0`, and Higham's Theorem 3.1 bounds what is
/// left of the computed product by `gamma_d = d u / (1 - d u)` times `||W||`.
fn translation_rounding(d: usize) -> f64 {
    let width = d as f64;
    width * f64::EPSILON / (1.0 - width * f64::EPSILON)
}

/// `||W t|| / ||W||` over the three translations and all samples, and the
/// root mean square of `||W||` over the samples.
fn translation_leak(w_samples: &[f64], nq: usize, d: usize, masses: &[f64]) -> (f64, f64) {
    let atoms = d / 3;
    let total: f64 = masses.iter().step_by(3).sum();
    let mut w2 = 0.0;
    let mut wt2 = 0.0;
    for node in 0..nq {
        let w = &w_samples[node * d * d..(node + 1) * d * d];
        w2 += w.iter().map(|value| value * value).sum::<f64>();
        for axis in 0..3 {
            let mut column = 0.0;
            for i in 0..d {
                let mut dot = 0.0;
                for atom in 0..atoms {
                    let j = 3 * atom + axis;
                    dot += w[i * d + j] * masses[j].sqrt();
                }
                column += dot * dot;
            }
            wt2 += column;
        }
    }
    let ratio = if w2 > 0.0 && total > 0.0 {
        (wt2 / (total * w2)).sqrt()
    } else {
        0.0
    };
    (ratio, (w2 / nq as f64).sqrt())
}

/// Bound on the change of `ln kappa` from curvatures on the three translations
/// that give `||W t|| / ||W|| = ratio`.
///
/// The modes of a free coordinate with the small curvature `lambda` change
/// `ln kappa` by `sum_{k >= 1} lambda / (2 pi k / beta)^2 = lambda beta^2 / 24`.
/// The three curvatures add up to at most `sqrt(3)` times their norm.
fn translation_charge(ratio: f64, norm: f64, beta: f64) -> f64 {
    3.0_f64.sqrt() * ratio * norm * beta * beta / 24.0
}

/// Refuse a Hessian that a translation moves by more than `level`.
///
/// `t` is the mass-weighted translation along one of `axes` spatial axes,
/// normalized. A translation-invariant surface has `W t = 0`. The computed
/// product is then only the rounding of a dot product of length `d`, which
/// Higham's Theorem 3.1 bounds by `gamma_d = d u / (1 - d u)` times
/// `||W||`. A larger ratio means the translation is a physical direction,
/// and stripping it from the tail would drop that curvature.
/// The check compares the upper bound of [`translation_leak_ratio`] with its
/// lower bound on `gamma_d`. A `level` above [`translation_rounding`] is
/// the level [`translation_level`] settled from the forces, and the upper
/// bound is compared with that level.
fn refuse_translation_leak(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    masses: &[f64],
    axes: usize,
    level: f64,
) -> Result<(), SiError> {
    let (ratio, gamma) = translation_leak_ratio(w_samples, nq, d, masses, axes);
    if level > translation_rounding(d) {
        if !(ratio.is_finite() && ratio <= level) {
            return Err(SiError::runtime(format!(
                "the Hessian is not translation invariant: ||W t||/||W|| is {ratio:.6e}, above the level {level:.6e}"
            )));
        }
        return Ok(());
    }
    let allowed = if level < gamma { level } else { gamma };
    if !(ratio.is_finite() && level.is_finite() && ratio <= allowed) {
        return Err(SiError::runtime(format!(
            "the Hessian is not translation invariant: ||W t||/||W|| is {ratio:.6e}, above the rounding level {allowed:.6e}"
        )));
    }
    Ok(())
}

/// Upper bound on `||W t|| / ||W||` summed over the `axes` translations and
/// the `nq` samples, and a lower bound on `gamma_d`.
///
/// `t` holds `sqrt(m_j / M)` on one axis, with `M` the mass of one copy of
/// each atom. Each entry of `W t` is an [`rgsafemath_core::Interval`] sum,
/// over the distinct masses, of an enclosure of `sqrt(m)` times the summed
/// entries of the atoms with that mass. The squares and sums take
/// the rounding that raises `||W t||^2` and lowers `M ||W||^2` from
/// [`crate::outward`].
fn translation_leak_ratio(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    masses: &[f64],
    axes: usize,
) -> (f64, f64) {
    use crate::outward::{add_up, mul_down, sqrt_down, sqrt_up, sub_down};
    use rgsafemath_core::Interval;
    let atoms = d / axes;
    let total = masses
        .iter()
        .step_by(axes)
        .fold(0.0, |sum, mass| sub_down(sum, -mass));
    // Atoms of one mass share one root, so their entries are summed before
    // the product. Two separate enclosures of the same root would widen a
    // cancelling sum.
    let mut groups: Vec<Vec<(f64, Interval, Vec<usize>)>> = vec![Vec::new(); axes];
    for (axis, axis_groups) in groups.iter_mut().enumerate() {
        for atom in 0..atoms {
            let j = axes * atom + axis;
            let mass = masses[j];
            match axis_groups
                .iter_mut()
                .find(|(shared, _, _)| *shared == mass)
            {
                Some((_, _, columns)) => columns.push(j),
                None => {
                    let root = Interval::new(sqrt_down(mass), sqrt_up(mass));
                    axis_groups.push((mass, root, vec![j]));
                }
            }
        }
    }
    let mut w2 = 0.0;
    let mut wt2 = 0.0;
    for node in 0..nq {
        let w = &w_samples[node * d * d..(node + 1) * d * d];
        for &value in w {
            w2 = sub_down(w2, -mul_down(value, value));
        }
        for axis_groups in &groups {
            for i in 0..d {
                let mut dot = Interval::point(0.0);
                for (_, root, columns) in axis_groups {
                    let mut entries = Interval::point(0.0);
                    for &j in columns {
                        entries = entries + Interval::point(w[i * d + j]);
                    }
                    dot = dot + entries * *root;
                }
                wt2 = add_up(wt2, dot.square().hi);
            }
        }
    }
    (leak_ratio_upper(wt2, total, w2), rounding_level(d))
}

/// `sqrt(wt2 / (total w2))` rounded upward, for an upper bound `wt2` and
/// lower bounds `total` and `w2`. A zero `wt2` is a zero ratio. A positive
/// `wt2` over a denominator that is not positive is infinite.
fn leak_ratio_upper(wt2: f64, total: f64, w2: f64) -> f64 {
    if wt2 == 0.0 {
        return 0.0;
    }
    let denominator = crate::outward::mul_down(total, w2);
    if denominator.is_nan() || denominator <= 0.0 {
        return f64::INFINITY;
    }
    crate::outward::sqrt_up(crate::outward::div_up(wt2, denominator))
}

/// Lower bound on `gamma_d = d u / (1 - d u)` at `u = f64::EPSILON`.
fn rounding_level(d: usize) -> f64 {
    let width = crate::outward::mul_down(d as f64, f64::EPSILON);
    crate::outward::div_down(width, crate::outward::add_up(1.0, -width))
}

/// Displacement in bohr of the whole molecule in
/// [`refuse_forces_of_a_translation`]. It is short against the length over
/// which an external field changes and long against the rounding of a
/// coordinate.
const TRANSLATION_SHIFT: f64 = 0.0625;

/// Half-period points of the orbit where the forces are compared.
const TRANSLATION_POINTS: usize = 9;

/// Refuse a surface whose forces change when the whole molecule is displaced.
///
/// The forces are compared at both ends of a displacement along each axis. The
/// odd part of the change is the curvature along the translation. The even
/// part is zero for a molecule on its own, so its measured size is the error
/// of the forces. `norm` is the size of the mass-weighted Hessian.
fn refuse_forces_of_a_translation<P: crate::pes::Pes>(
    pes: &mut P,
    orbit: &HillOrbit<'_>,
    norm: f64,
    counter: &mut crate::counter::CallCounter,
) -> Result<(), SiError> {
    let HillOrbit {
        coeff,
        k_count,
        masses,
        beta,
        ..
    } = *orbit;
    let d = masses.len();
    let tau: Vec<f64> = (0..TRANSLATION_POINTS)
        .map(|j| 0.5 * beta * j as f64 / (TRANSLATION_POINTS - 1) as f64)
        .collect();
    let path = crate::spectral::cosine_path(coeff, k_count, d, beta, &tau);
    let mut moved = Vec::with_capacity(7 * path.len());
    for x in path.chunks_exact(d) {
        moved.extend_from_slice(x);
        for axis in 0..3 {
            for shift in [TRANSLATION_SHIFT, -TRANSLATION_SHIFT] {
                moved.extend(x.iter().enumerate().map(|(i, value)| {
                    if i % 3 == axis {
                        value + shift
                    } else {
                        *value
                    }
                }));
            }
        }
    }
    let geometries = 7 * TRANSLATION_POINTS;
    let gradient = pes
        .try_evaluate(&moved, geometries, d, 1)?
        .gradient
        .filter(|g| g.len() == moved.len() && g.iter().all(|value| value.is_finite()))
        .ok_or_else(|| {
            SiError::runtime("the translation check needs the forces of the displaced molecule")
        })?;
    counter.add(geometries, 1);
    let total: f64 = masses.iter().step_by(3).sum();
    let mut odd2 = 0.0;
    let mut even2 = 0.0;
    let mut place2 = 0.0;
    for (g, x) in gradient.chunks_exact(7 * d).zip(path.chunks_exact(d)) {
        for axis in 0..3 {
            for i in 0..d {
                let plus = g[(1 + 2 * axis) * d + i];
                let minus = g[(2 + 2 * axis) * d + i];
                let odd = 0.5 * (plus - minus);
                let even = 0.5 * (plus + minus) - g[i];
                odd2 += odd * odd / masses[i];
                even2 += even * even / masses[i];
            }
        }
        for (value, mass) in x.iter().zip(masses) {
            place2 += mass * (value.abs() + TRANSLATION_SHIFT).powi(2);
        }
    }
    let scale = norm * TRANSLATION_SHIFT * (total * TRANSLATION_POINTS as f64).sqrt();
    let felt = odd2.sqrt() / scale;
    // A displaced coordinate is rounded once, along each of the three axes,
    // and `||W||` carries that to the forces.
    let place = rgsafemath_core::unit_roundoff() * norm * (3.0 * place2).sqrt();
    let resolved = (even2.sqrt() + place) / scale;
    if !(felt.is_finite() && felt <= resolved) {
        return Err(SiError::runtime(format!(
            "the Hessian is not translation invariant: the forces change along a translation by {felt:.6e} of the curvature, above their own error {resolved:.6e}"
        )));
    }
    Ok(())
}

/// The `||W t|| / ||W||` that the samples `w_samples` of the surface `pes` may
/// show, for [`hill_log_ratio_on_orbit`].
///
/// A ratio within [`translation_rounding`] needs no more than that. Products
/// formed from differences of the forces exceed it on every surface, because
/// the error of a difference is far above the rounding of a sum. The samples
/// alone cannot tell that error from a surface that feels the translation, so
/// a larger ratio is settled by [`refuse_forces_of_a_translation`]. That
/// verdict belongs to the orbit, and `forces_checked` keeps it for the next
/// grid. The level depends on the samples, so each grid needs its own.
///
/// When the forces do not change, all of `W t` is the error of the products.
/// It is accepted while [`translation_charge`] stays within `eta`.
pub(crate) fn translation_level<P: crate::pes::Pes>(
    pes: &mut P,
    orbit: &HillOrbit<'_>,
    w_samples: &[f64],
    nq: usize,
    eta: f64,
    counter: &mut crate::counter::CallCounter,
    forces_checked: &mut bool,
) -> Result<f64, SiError> {
    let HillOrbit {
        masses,
        beta,
        n_remove,
        ..
    } = *orbit;
    let d = masses.len();
    let rounding = translation_rounding(d);
    if n_remove <= 1 || d < 6 || d % 3 != 0 || nq == 0 || w_samples.len() != nq * d * d {
        return Ok(rounding);
    }
    let (ratio, norm) = translation_leak(w_samples, nq, d, masses);
    // The refusal of a ratio that is not finite belongs to the determinant.
    if !ratio.is_finite() || ratio <= rounding {
        return Ok(rounding);
    }
    if !*forces_checked {
        refuse_forces_of_a_translation(pes, orbit, norm, counter)?;
        *forces_checked = true;
    }
    let harmless = eta / translation_charge(1.0, norm, beta);
    if !(harmless.is_finite() && ratio <= harmless) {
        return Err(SiError::runtime(format!(
            "the Hessian products are not accurate enough: ||W t||/||W|| is {ratio:.6e} where the forces do not change, and the tolerance allows {harmless:.6e}"
        )));
    }
    Ok(harmless)
}

/// Householder on atom indices, tensored with the `axes` spatial axes.
/// First `axes` transformed coordinates are the kinetic-only translation
/// channels. Strip their rows and columns from each *exterior* harmonic.
/// Relative work O(nq d²); no new force evaluations or curvature thresholds.
fn translation_free_harmonics(
    hat: &[Complex<f64>],
    masses: &[f64],
    d: usize,
    nq: usize,
    axes: usize,
) -> Result<Vec<Complex<f64>>, SiError> {
    if masses.len() != d
        || axes == 0
        || d < 2 * axes
        || d % axes != 0
        || !masses
            .chunks_exact(axes)
            .all(|m| m[0] > 0.0 && m[0].is_finite() && m.iter().all(|mass| *mass == m[0]))
    {
        return Err(SiError::value("invalid Cartesian translation masses"));
    }
    let nat = d / axes;
    let mt: f64 = masses.iter().step_by(axes).sum();
    if !mt.is_finite() {
        return Err(SiError::value("nonfinite total mass"));
    }
    let mut v: Vec<f64> = masses
        .iter()
        .step_by(axes)
        .map(|m| (m / mt).sqrt())
        .collect();
    v[0] += 1.0;
    let tau = 2.0 / v.iter().map(|x| x * x).sum::<f64>();
    let kept = d - axes;
    let mut out = Vec::with_capacity(nq * kept * kept);
    let mut tmp = vec![Complex::new(0.0, 0.0); d * kept];
    for block in hat.chunks_exact(d * d) {
        // Right multiply the last `d - axes` columns of the reflector.
        for i in 0..d {
            for axis in 0..axes {
                let dot: Complex<f64> = (0..nat)
                    .map(|a| block[i * d + axes * a + axis] * v[a])
                    .sum();
                for a in 1..nat {
                    let j = (a - 1) * axes + axis;
                    tmp[i * kept + j] = block[i * d + axes * a + axis] - dot * (tau * v[a]);
                }
            }
        }
        // Left multiply the same columns, transposed.
        let offset = out.len();
        out.resize(offset + kept * kept, Complex::new(0.0, 0.0));
        for j in 0..kept {
            for axis in 0..axes {
                let dot: Complex<f64> = (0..nat)
                    .map(|a| tmp[(axes * a + axis) * kept + j] * v[a])
                    .sum();
                for a in 1..nat {
                    let i = (a - 1) * axes + axis;
                    out[offset + i * kept + j] =
                        tmp[(axes * a + axis) * kept + j] - dot * (tau * v[a]);
                }
            }
        }
    }
    Ok(out)
}

/// Signed first-variation perturbation diagnostic for the finite bordered Hill
/// core operator `A = Qᵀ K Q` under a known perturbation `D = Qᵀ E Q`.
///
/// With `X = |A|^{-1/2} D |A|^{-1/2}` and `ρ = ‖X‖_F < 1`, homotopy preserves
/// inertia and exact arithmetic obeys
/// `|Δ(-½ log|det A|) + ½ tr(A⁻¹ D)| ≤ ‖X‖_F² / (4 (1 - ρ))`.
#[derive(Debug, Clone)]
pub struct SignedCorePerturbationBound {
    pub modes: usize,
    pub finite_first_order: f64,
    pub finite_observed: f64,
    pub finite_remainder_bound: f64,
    pub finite_norm_upper: f64,
    pub negative_modes: usize,
}

fn signed_sector_perturbation(
    k_sub: &[f64],
    e_sub: &[f64],
    g_sub: &[f64],
    dim: usize,
    nr: usize,
) -> Result<(f64, f64, f64, f64, usize), SiError> {
    let m = dim
        .checked_sub(nr)
        .ok_or_else(|| SiError::value("border rank exceeds sector dimension"))?;
    if m == 0 {
        return Err(SiError::value("empty projected Hill sector"));
    }
    let q = linalg::orthonormal_complement(g_sub, dim, nr)?;
    let q_view = ndarray::ArrayView2::from_shape((dim, m), &q)
        .map_err(|_| SiError::value("sector projection shape"))?;
    let k_view = ndarray::ArrayView2::from_shape((dim, dim), k_sub)
        .map_err(|_| SiError::value("sector base matrix shape"))?;
    let e_view = ndarray::ArrayView2::from_shape((dim, dim), e_sub)
        .map_err(|_| SiError::value("sector perturbation matrix shape"))?;

    let mut kq = ndarray::Array2::<f64>::zeros((dim, m));
    ndarray::linalg::general_mat_mul(1.0, &k_view, &q_view, 0.0, &mut kq);
    let mut a_mat = ndarray::Array2::<f64>::zeros((m, m));
    ndarray::linalg::general_mat_mul(1.0, &q_view.t(), &kq, 0.0, &mut a_mat);

    let mut eq = ndarray::Array2::<f64>::zeros((dim, m));
    ndarray::linalg::general_mat_mul(1.0, &e_view, &q_view, 0.0, &mut eq);
    let mut d_mat = ndarray::Array2::<f64>::zeros((m, m));
    ndarray::linalg::general_mat_mul(1.0, &q_view.t(), &eq, 0.0, &mut d_mat);

    let mut a_sym = vec![0.0; m * m];
    let mut apd_sym = vec![0.0; m * m];
    let mut d_sym = ndarray::Array2::<f64>::zeros((m, m));
    for i in 0..m {
        for j in i..m {
            let a_ij = 0.5 * (a_mat[(i, j)] + a_mat[(j, i)]);
            let d_ij = 0.5 * (d_mat[(i, j)] + d_mat[(j, i)]);
            a_sym[i * m + j] = a_ij;
            a_sym[j * m + i] = a_ij;
            d_sym[(i, j)] = d_ij;
            d_sym[(j, i)] = d_ij;
            apd_sym[i * m + j] = a_ij + d_ij;
            apd_sym[j * m + i] = a_ij + d_ij;
        }
    }

    let (lam, u_vec) = linalg::eigh(&a_sym, m)?;
    let max_abs = lam.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !(max_abs > 0.0 && max_abs.is_finite()) {
        return Err(SiError::runtime("projected Hill sector is singular"));
    }
    let zero_bar = (m as f64) * EPS * max_abs;
    if lam.iter().any(|&v| !v.is_finite() || v.abs() <= zero_bar) {
        return Err(SiError::runtime(
            "projected Hill sector has a singular or unresolved eigenvalue",
        ));
    }
    let neg = lam.iter().filter(|&&v| v < 0.0).count();
    let u_view = ndarray::ArrayView2::from_shape((m, m), &u_vec)
        .map_err(|_| SiError::value("sector eigenvector shape"))?;
    let mut du = ndarray::Array2::<f64>::zeros((m, m));
    ndarray::linalg::general_mat_mul(1.0, &d_sym, &u_view, 0.0, &mut du);
    let mut b_mat = ndarray::Array2::<f64>::zeros((m, m));
    ndarray::linalg::general_mat_mul(1.0, &u_view.t(), &du, 0.0, &mut b_mat);

    let mut inv_sqrt = vec![0.0; m];
    for i in 0..m {
        inv_sqrt[i] = lam[i].abs().sqrt().recip();
    }
    let mut frob2 = 0.0;
    for i in 0..m {
        let si = inv_sqrt[i];
        for j in 0..m {
            let z = b_mat[(i, j)] * si * inv_sqrt[j];
            frob2 += z * z;
        }
    }
    let delta = frob2.sqrt();
    if !(delta.is_finite() && delta < 1.0) {
        return Err(SiError::runtime(
            "inertia not certified by measured perturbation norm",
        ));
    }
    let mut linear = 0.0;
    for i in 0..m {
        linear += b_mat[(i, i)] / lam[i];
    }
    linear *= -0.5;
    let remainder = delta * delta / (4.0 * (1.0 - delta));
    let logdet_a: f64 = lam
        .iter()
        .map(|v| rgsafemath_core::ln_certified(v.abs()))
        .sum();
    let (logdet_apd, neg_apd) = linalg::ldl_logabs_inertia_in_place(&mut apd_sym, m, zero_bar)?;
    if neg_apd != neg {
        return Err(SiError::runtime(
            "perturbed projected Hill sector changed inertia",
        ));
    }
    let observed = -0.5 * (logdet_apd - logdet_a);
    if !(linear.is_finite() && observed.is_finite() && remainder.is_finite()) {
        return Err(SiError::runtime(
            "nonfinite bordered core perturbation diagnostic",
        ));
    }
    Ok((linear, observed, remainder, delta, neg))
}

/// Signed first-variation bound on the finite bordered Hill core between two
/// sampled mass-weighted Hessian orbits `w_base` and `w_pert` at the same
/// analytic border `(coeff, k_count, masses, n_remove)` and cutoff `modes`.
///
/// Covers the finite projected core determinant only (not the exterior tail or
/// floating-point rounding). Refuses if `‖|A|^{-1/2} D |A|^{-1/2}‖_F ≥ 1`.
#[allow(clippy::too_many_arguments)]
pub fn hill_bordered_core_perturbation_bound(
    w_base: &[f64],
    w_pert: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    coeff: &[f64],
    k_count: usize,
    masses: &[f64],
    n_remove: usize,
    modes: usize,
) -> Result<SignedCorePerturbationBound, SiError> {
    if nq == 0 || d == 0 || w_base.len() != nq * d * d || w_pert.len() != nq * d * d {
        return Err(SiError::value(
            "bordered core perturbation sample dimensions",
        ));
    }
    if !(beta > 0.0 && beta.is_finite()) {
        return Err(SiError::value("bordered core perturbation beta"));
    }
    if modes < 2 || 4 * modes >= nq {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill section",
        ));
    }
    if d != masses.len() {
        return Err(SiError::value("analytic phase mode dimensions"));
    }
    let hat_base = fft_axis0(w_base, nq, d)?;
    let hat_pert = fft_axis0(w_pert, nq, d)?;
    let mut re_b = vec![0.0; hat_base.len()];
    let mut im_b = vec![0.0; hat_base.len()];
    let mut re_p = vec![0.0; hat_pert.len()];
    let mut im_p = vec![0.0; hat_pert.len()];
    let mut max_re = 0.0_f64;
    let mut max_im = 0.0_f64;
    for i in 0..hat_base.len() {
        re_b[i] = hat_base[i].re;
        im_b[i] = hat_base[i].im;
        re_p[i] = hat_pert[i].re;
        im_p[i] = hat_pert[i].im;
        max_re = max_re.max(re_b[i].abs()).max(re_p[i].abs());
        max_im = max_im.max(im_b[i].abs()).max(im_p[i].abs());
    }
    let band = 2 * modes;
    let k_mat = real_hill_matrix(&re_b, &im_b, nq, d, beta, modes, band);
    let kp_mat = real_hill_matrix(&re_p, &im_p, nq, d, beta, modes, band);
    let nmat = d * (2 * modes + 1);
    let e_mat: Vec<f64> = kp_mat.iter().zip(&k_mat).map(|(p, b)| p - b).collect();
    let (vectors, rank) =
        analytic_kernel_vectors(coeff, k_count, masses, beta, modes, n_remove, None)?;

    let even_decoupled = max_im <= 1.0e-14 * max_re.max(1.0);
    if even_decoupled {
        let mut cos_ix = Vec::with_capacity((modes + 1) * d);
        cos_ix.extend(0..d);
        let mut sin_ix = Vec::with_capacity(modes * d);
        for k in 1..=modes {
            let sc = slice_cos(d, k);
            cos_ix.extend(sc..sc + d);
            sin_ix.extend(sc + d..sc + 2 * d);
        }
        let extract = |mat: &[f64], ix: &[usize]| -> Vec<f64> {
            let m = ix.len();
            let mut sub = vec![0.0; m * m];
            for (r, &ri) in ix.iter().enumerate() {
                for (c, &ci) in ix.iter().enumerate() {
                    sub[r * m + c] = mat[ri * nmat + ci];
                }
            }
            sub
        };
        let extract_g = |ix: &[usize], cols: std::ops::Range<usize>| -> Vec<f64> {
            let m = ix.len();
            let nc = cols.len();
            let mut sub = vec![0.0; m * nc];
            for (r, &ri) in ix.iter().enumerate() {
                for (c, col) in cols.clone().enumerate() {
                    sub[r * nc + c] = vectors[ri * rank + col];
                }
            }
            sub
        };
        let k_cos = extract(&k_mat, &cos_ix);
        let e_cos = extract(&e_mat, &cos_ix);
        let g_cos = extract_g(&cos_ix, 1..rank);
        let (lin_c, obs_c, rem_c, rho_c, neg_c) =
            signed_sector_perturbation(&k_cos, &e_cos, &g_cos, cos_ix.len(), rank - 1)?;

        let k_sin = extract(&k_mat, &sin_ix);
        let e_sin = extract(&e_mat, &sin_ix);
        let g_sin = extract_g(&sin_ix, 0..1);
        let (lin_s, obs_s, rem_s, rho_s, neg_s) =
            signed_sector_perturbation(&k_sin, &e_sin, &g_sin, sin_ix.len(), 1)?;

        Ok(SignedCorePerturbationBound {
            modes,
            finite_first_order: lin_c + lin_s,
            finite_observed: obs_c + obs_s,
            finite_remainder_bound: rem_c + rem_s,
            finite_norm_upper: rho_c.max(rho_s),
            negative_modes: neg_c + neg_s,
        })
    } else {
        let (lin, obs, rem, rho, neg) =
            signed_sector_perturbation(&k_mat, &e_mat, &vectors, nmat, rank)?;
        Ok(SignedCorePerturbationBound {
            modes,
            finite_first_order: lin,
            finite_observed: obs,
            finite_remainder_bound: rem,
            finite_norm_upper: rho,
            negative_modes: neg,
        })
    }
}

/// `hill_log_ratio` with the log-determinant tolerance `eta` that selects
/// the Matsubara modes and the tail cut. On a surface whose Hessians carry
/// noise, `eta` at that noise keeps the grid from doubling without end.
pub fn hill_log_ratio_tol(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
    eta: f64,
) -> Result<HillRatio, SiError> {
    hill_log_ratio_tol_impl::<1>(
        w_samples,
        nq,
        d,
        beta,
        n_remove,
        modes,
        coupling_tail,
        eta,
        None,
        None,
    )
}

fn hill_log_ratio_tol_impl<const EXPECTED_INDEX: usize>(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    modes: Option<usize>,
    coupling_tail: bool,
    eta: f64,
    border: Option<(&HillOrbit<'_>, f64)>,
    declared_translations: Option<usize>,
) -> Result<HillRatio, SiError> {
    let phase = border.map(|(orbit, _)| (orbit.coeff, orbit.k_count, orbit.masses));
    if phase.is_some() && (d == 0 || n_remove == 0) {
        return Err(SiError::value(
            "the Hill border does not match the coordinate count",
        ));
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    if phase.is_some_and(|(_, _, masses)| masses.len() != d) {
        return Err(SiError::value("analytic phase mode dimensions"));
    }
    if let Some(spatial) = declared_translations {
        declared_translation_border(spatial, n_remove, d)?;
    }
    let reduced_hat = match border {
        Some((orbit, leak)) if n_remove > 1 => {
            let axes = match declared_translations {
                Some(spatial) => spatial,
                None => {
                    hill_border_motion(d, n_remove)?;
                    3
                }
            };
            let reduced = translation_free_harmonics(&hat, orbit.masses, d, nq, axes)?;
            refuse_translation_leak(w_samples, nq, d, orbit.masses, axes, leak)?;
            Some((reduced, axes))
        }
        _ => None,
    };
    let tail_hat = reduced_hat
        .as_ref()
        .map_or(hat.as_slice(), |(reduced, _)| reduced.as_slice());
    let dt = reduced_hat.as_ref().map_or(d, |(_, axes)| d - axes);
    let mean: Vec<f64> = blk_c(tail_hat, 0, dt).iter().map(|z| z.re).collect();
    let mean = sym_real(&mean, dt);
    let (omega, rot) = linalg::eigh(&mean, dt)?;
    let suffix = if modes.is_none() || coupling_tail {
        fourier_tail_suffix(tail_hat, nq, &omega, &rot, beta)
    } else {
        Vec::new()
    };
    let selection = if modes.is_none() {
        Some(select_modes(
            tail_hat, nq, &omega, &rot, beta, eta, &suffix,
        )?)
    } else {
        None
    };
    let modes = modes.unwrap_or_else(|| selection.as_ref().unwrap().modes);
    let section = hill_section(
        &hat,
        nq,
        d,
        beta,
        n_remove,
        modes,
        phase,
        declared_translations,
        eta,
    )?;
    let mut logdet_inst = section.core.log_abs_det;
    let n_neg = section.core.negative;
    let free = section.free;
    let mut tail = 0.0;
    for &om in &omega {
        tail += sinh_tail(om, beta, modes);
    }
    let mut coupling = 0.0;
    let mut third = 0.0;
    if coupling_tail {
        let mut power_sum = 0.0;
        let nmax_pow = nq / 2 - 1;
        for n in 1..=nmax_pow {
            power_sum += frobenius_sq_c(blk_c(tail_hat, n, dt));
        }
        let j_cut = matsubara_j_cut(beta, power_sum, eta);
        coupling = coupling_logdet_tail(
            tail_hat,
            nq,
            &omega,
            &rot,
            beta,
            modes,
            Some(fourier_vertex_nmax(&suffix, nq, beta, eta)?),
            Some(j_cut),
            eta,
        )?;
        if let Some(sel) = &selection {
            // This cutoff is accepted with the power tail and both remainders under
            // tolerance.
            // Callers charge `|third_order|`, so the stored magnitude is that whole
            // budget.
            // The log determinant adds the diagram.
            // The stored sign follows the diagram.
            let diagram = sel.third_order;
            let magnitude =
                sel.bound + diagram.abs() + sel.vertex_remainder + sel.matsubara_remainder;
            coupling += diagram;
            third = magnitude.copysign(diagram);
        } else {
            // The diagram enters the log determinant. The stored magnitude
            // also holds the power tail and both remainders this cutoff leaves
            // out, which an automatic cutoff already charges.
            let (_, v_nmax, _) = vertex_shell(tail_hat, nq, dt);
            let diagram = third_order(tail_hat, nq, &omega, &rot, beta, modes, v_nmax);
            coupling += diagram;
            third = explicit_cutoff_charge(
                tail_hat, nq, &omega, &rot, beta, modes, diagram, v_nmax, &suffix,
            )
            .copysign(diagram);
        }
    }
    // Callers charge the magnitude, so the error of the section adds to it.
    third = (third.abs() + section.core.error()).copysign(third);
    logdet_inst += coupling;
    let log_ratio = logdet_inst - free + tail;
    let raw = -0.5 * log_ratio - (d as f64 - n_remove as f64) * rgsafemath_core::ln_certified(beta);
    if !(log_ratio.is_finite() && raw.is_finite() && third.is_finite()) {
        return Err(SiError::runtime("the Hill ratio is not finite"));
    }
    if n_neg != EXPECTED_INDEX {
        return Err(SiError::index(EXPECTED_INDEX, n_neg));
    }
    let mut omega = omega;
    if let Some((_, axes)) = reduced_hat {
        omega.extend(std::iter::repeat_n(0.0, axes));
        omega.sort_by(f64::total_cmp);
    }
    Ok(HillRatio {
        log_ratio,
        raw,
        modes,
        n_negative_kept: n_neg,
        dropped_abs: section.removed,
        mean_eigenvalues: omega,
        logdet_inst,
        tail,
        coupling,
        third_order: third,
        rounding: section.core.rounding,
        sectors: section.core.sectors,
    })
}

#[derive(Debug, Clone)]
pub struct HillAudit {
    pub modes: usize,
    pub matrix_dim: usize,
    pub matrix_bytes: u64,
    pub bordered_peak_bytes: u64,
    pub max_abs_w: f64,
    pub diag_max: f64,
    pub third_order: f64,
    pub smallest_abs_eigenvalues: Option<Vec<f64>>,
    pub negative_eigenvalues: Option<usize>,
    pub most_negative_eigenvalue: Option<f64>,
}

/// Measure the spatial rank of `W(tau) - mean(W)` and derive a
/// low-frequency skeleton from the spectral-cluster bound.
///
/// This diagnostic is opt-in and does not alter [`hill_log_ratio`]. The
/// singular-value envelope lets callers evaluate numerical rank at their
/// own absolute or relative tolerance without another PES evaluation.
pub fn hill_low_rank_audit(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    explicit_modes: Option<usize>,
) -> Result<HillLowRankAudit, SiError> {
    if nq == 0 || d == 0 || w_samples.len() != nq * d * d {
        return Err(SiError::value("Hill low-rank audit sample dimensions"));
    }
    if !(beta > 0.0 && beta.is_finite()) {
        return Err(SiError::value("Hill low-rank audit beta"));
    }
    if w_samples.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime(
            "Hill low-rank audit sample was not finite",
        ));
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    let mean_real: Vec<f64> = hat[..d * d].iter().map(|value| value.re).collect();
    let mean = sym_real(&mean_real, d);
    let (mean_eigenvalues, rot) = linalg::eigh(&mean, d)?;
    let modes = match explicit_modes {
        Some(modes) => modes,
        None => {
            let suffix = fourier_tail_suffix(&hat, nq, &mean_eigenvalues, &rot, beta);
            let tol = logdet_tolerance();
            select_modes(&hat, nq, &mean_eigenvalues, &rot, beta, tol, &suffix)?.modes
        }
    };
    if modes < 2 || 4 * modes >= nq {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill section",
        ));
    }

    let mut max_singular_values = vec![0.0_f64; d];
    for node in 0..nq {
        let mut deviation = vec![0.0; d * d];
        for row in 0..d {
            for column in 0..d {
                let forward = w_samples[(node * d + row) * d + column];
                let reverse = w_samples[(node * d + column) * d + row];
                deviation[row * d + column] = 0.5 * (forward + reverse) - mean[row * d + column];
            }
        }
        let singular = linalg::svd_values(&deviation, d, d)?;
        for (largest, value) in max_singular_values.iter_mut().zip(singular) {
            *largest = largest.max(value);
        }
    }
    max_singular_values.sort_by(|left, right| right.total_cmp(left));
    let max_deviation = max_singular_values.first().copied().unwrap_or(0.0);
    let sigma_min = mean_eigenvalues
        .iter()
        .fold(f64::INFINITY, |smallest, value| smallest.min(value.abs()));
    let min_eigenvalue = mean_eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let negative_reflection = if min_eigenvalue < 0.0 {
        -2.0 * min_eigenvalue
    } else {
        0.0
    };
    let numerator = max_deviation + negative_reflection;
    if !numerator.is_finite() {
        return Err(SiError::runtime(
            "Hill low-rank spectral bound was not finite",
        ));
    }
    let frequency = 2.0 * PI / beta;
    let mut skeleton_modes = 1usize;
    while skeleton_modes <= modes
        && numerator / ((skeleton_modes as f64 * frequency).powi(2) + sigma_min) > 0.5
    {
        skeleton_modes += 1;
    }
    let window_width = 2 * modes + 1;
    let skeleton_fills_window = skeleton_modes > modes;
    let skeleton_width = if skeleton_fills_window {
        window_width
    } else {
        2 * skeleton_modes - 1
    };
    Ok(HillLowRankAudit {
        modes,
        window_width,
        skeleton_modes,
        skeleton_width,
        skeleton_fills_window,
        max_deviation,
        max_singular_values,
        mean_eigenvalues,
    })
}

/// Inspect the Hill cutoff, matrix footprint, and (optionally) the dense
/// spectrum. No dense matrix is formed when `compute_spectrum` is false.
///
/// The byte counts are those of the whole matrix with its border. The bordered
/// determinant itself eliminates the high modes in a band and needs less.
pub fn hill_matrix_audit(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    explicit_modes: Option<usize>,
    compute_spectrum: bool,
) -> Result<HillAudit, SiError> {
    if nq == 0 || d == 0 || w_samples.len() != nq * d * d {
        return Err(SiError::value("Hill audit sample dimensions"));
    }
    let mut max_abs_w = 0.0_f64;
    for &entry in w_samples {
        max_abs_w = max_abs_w.max(entry.abs());
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    let mut re = vec![0.0; nq * d * d];
    let mut im = vec![0.0; nq * d * d];
    for i in 0..hat.len() {
        re[i] = hat[i].re;
        im[i] = hat[i].im;
    }
    let mean = sym_real(blk(&re, 0, d), d);
    let (omega, rot) = linalg::eigh(&mean, d)?;
    let (modes, third) = match explicit_modes {
        Some(m) => {
            let (_, v_nmax, _) = vertex_shell(&hat, nq, d);
            let t = third_order(&hat, nq, &omega, &rot, beta, m, v_nmax);
            (m, t)
        }
        None => {
            let suffix = fourier_tail_suffix(&hat, nq, &omega, &rot, beta);
            let sel = select_modes(&hat, nq, &omega, &rot, beta, logdet_tolerance(), &suffix)?;
            (sel.modes, sel.third_order)
        }
    };
    if modes < 2 || 4 * modes >= nq {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill section",
        ));
    }
    let matrix_dim = d
        .checked_mul(2 * modes + 1)
        .ok_or_else(|| SiError::runtime("Hill matrix dimension overflowed"))?;
    let elem = std::mem::size_of::<f64>() as u64;
    let mat_entries = (matrix_dim as u64)
        .checked_mul(matrix_dim as u64)
        .ok_or_else(|| SiError::runtime("Hill matrix byte count overflowed"))?;
    let matrix_bytes = mat_entries
        .checked_mul(elem)
        .ok_or_else(|| SiError::runtime("Hill matrix byte count overflowed"))?;
    let bordered_dim = (matrix_dim as u64)
        .checked_add(n_remove as u64)
        .ok_or_else(|| SiError::runtime("bordered matrix dimension overflowed"))?;
    let bordered_bytes = bordered_dim
        .checked_mul(bordered_dim)
        .and_then(|entries| entries.checked_mul(elem))
        .ok_or_else(|| SiError::runtime("bordered matrix byte count overflowed"))?;
    // The matrix, its bordered copy, and the column-major copy LAPACK factors.
    let bordered_peak_bytes = matrix_bytes
        .checked_add(bordered_bytes)
        .and_then(|total| total.checked_add(bordered_bytes))
        .ok_or_else(|| SiError::runtime("peak Hill byte count overflowed"))?;
    let diag_max = (2.0 * PI * modes as f64 / beta).powi(2);

    let (smallest_abs_eigenvalues, negative_eigenvalues, most_negative_eigenvalue) =
        if compute_spectrum {
            let real = real_hill_matrix(&re, &im, nq, d, beta, modes, 2 * modes);
            let evals = linalg::eigvalsh(&real, matrix_dim)?;
            let neg_count = evals.iter().filter(|&&v| v < 0.0).count();
            let mut min_neg: Option<f64> = None;
            for &v in &evals {
                if v < 0.0 {
                    min_neg = Some(match min_neg {
                        Some(cur) => cur.min(v),
                        None => v,
                    });
                }
            }
            let mut sorted = evals;
            sorted.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
            sorted.truncate(5);
            (Some(sorted), Some(neg_count), min_neg)
        } else {
            (None, None, None)
        };

    Ok(HillAudit {
        modes,
        matrix_dim,
        matrix_bytes,
        bordered_peak_bytes,
        max_abs_w,
        diag_max,
        third_order: third,
        smallest_abs_eigenvalues,
        negative_eigenvalues,
        most_negative_eigenvalue,
    })
}

/// Eigenvalues of the unbordered Hill matrix at `modes` in the window
/// `[-limit, limit]`, from [`hill_eigenvalues`].
#[derive(Clone, Debug, PartialEq)]
pub struct HillWindow {
    /// Values in the window, ascending.
    pub values: Vec<f64>,
    /// Each eigenvalue of the Hill matrix in the window lies within `radius`
    /// of its own entry of `values`.
    pub radius: f64,
    /// Round-off floor from [`hill_round_off_floor`].
    pub floor: f64,
    /// Half width of the window.
    pub limit: f64,
    /// Eigenvalues below `-limit`.
    pub below: usize,
    /// Eigenvalues above `limit`.
    pub above: usize,
    /// Order of the Hill matrix.
    pub dim: usize,
}

/// The round-off floor `dim ε (diag_max + max|W|)` of the unbordered Hill
/// matrix at `modes`, below which an eigenvalue's sign is unresolved.
///
/// A non-finite curvature sample is refused. `f64::max` would drop a NaN
/// and return the remaining samples as a finite floor. A floor that underflows
/// to zero is refused, since every kept eigenvalue would then clear it.
pub fn hill_round_off_floor(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    modes: usize,
) -> Result<f64, SiError> {
    if nq == 0 || d == 0 || w_samples.len() != nq * d * d {
        return Err(SiError::value("Hill spectrum sample dimensions"));
    }
    if !(beta.is_finite() && beta > 0.0) {
        return Err(SiError::value("Hill spectrum beta"));
    }
    if modes < 2 || 4 * modes >= nq {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill section",
        ));
    }
    if w_samples.iter().any(|value| !value.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("a Hill curvature sample"),
        });
    }
    let max_abs_w = w_samples.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let matrix_dim = d
        .checked_mul(2 * modes + 1)
        .ok_or_else(|| SiError::runtime("Hill matrix dimension overflowed"))?;
    let diag_max = (2.0 * PI * modes as f64 / beta).powi(2);
    let floor = matrix_dim as f64 * f64::EPSILON * (diag_max + max_abs_w);
    if !floor.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("the Hill round-off floor"),
        });
    }
    if floor <= 0.0 {
        return Err(SiError::runtime(format!(
            "the Hill round-off floor {floor:e} is not strictly positive"
        )));
    }
    Ok(floor)
}

/// The unbordered Hill matrix at `modes`, its round-off floor from
/// [`hill_round_off_floor`] and a bound past which it has no eigenvalue.
pub(crate) struct HillMatrix {
    matrix: ndarray::Array2<f64>,
    floor: f64,
    reach: f64,
}

impl HillMatrix {
    /// Builds the matrix. `reach` is twice the sum of its largest absolute
    /// row sum and the floor, so every eigenvalue is within half of it.
    pub(crate) fn new(
        w_samples: &[f64],
        nq: usize,
        d: usize,
        beta: f64,
        modes: usize,
    ) -> Result<Self, SiError> {
        use crate::outward::{add_up, mul_up};
        let floor = hill_round_off_floor(w_samples, nq, d, beta, modes)?;
        let hat = fft_axis0(w_samples, nq, d)?;
        let re: Vec<f64> = hat.iter().map(|c| c.re).collect();
        let im: Vec<f64> = hat.iter().map(|c| c.im).collect();
        let dim = d * (2 * modes + 1);
        let real = real_hill_matrix(&re, &im, nq, d, beta, modes, 2 * modes);
        let matrix = ndarray::Array2::from_shape_vec((dim, dim), real)
            .map_err(|_| SiError::runtime("Hill matrix shape"))?;
        let reach = matrix
            .rows()
            .into_iter()
            .map(|row| row.iter().fold(0.0, |sum, value| add_up(sum, value.abs())))
            .fold(0.0_f64, f64::max);
        let reach = mul_up(2.0, add_up(reach, floor));
        if !reach.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("the Hill row sum bound"),
            });
        }
        Ok(Self {
            matrix,
            floor,
            reach,
        })
    }

    pub(crate) fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    pub(crate) fn floor(&self) -> f64 {
        self.floor
    }

    pub(crate) fn reach(&self) -> f64 {
        self.reach
    }

    /// Half width that holds every negative eigenvalue and at least `n_keep`
    /// eigenvalues, from the Gershgorin disks of the stored matrix.
    ///
    /// A negative eigenvalue is at least the lowest disk edge, so one half
    /// width covers every negative eigenvalue. Disks that overlap form a
    /// component, and a component that lies inside the half width contributes
    /// its disks to the count. The half width grows only to the next component
    /// that brings the count to `n_keep`, and it stops at [`Self::reach`].
    /// No inertia factorization is required.
    pub(crate) fn cover_limit(&self, n_keep: usize) -> f64 {
        use crate::outward::{add_up, sub_down};
        let n = self.matrix.nrows();
        if n == 0 {
            return self.reach;
        }
        let mut left = vec![0.0_f64; n];
        let mut right = vec![0.0_f64; n];
        for i in 0..n {
            let mut off = 0.0_f64;
            for j in 0..n {
                if i != j {
                    off = add_up(off, self.matrix[(i, j)].abs());
                }
            }
            left[i] = sub_down(self.matrix[(i, i)], off);
            right[i] = add_up(self.matrix[(i, i)], off);
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| left[a].total_cmp(&left[b]));
        let mut components: Vec<(f64, f64, usize)> = Vec::new();
        for idx in order {
            if let Some(last) = components.last_mut() {
                if left[idx] <= last.1 {
                    last.1 = last.1.max(right[idx]);
                    last.2 += 1;
                    continue;
                }
            }
            components.push((left[idx], right[idx], 1));
        }
        let mut negative = 0.0_f64;
        for &edge in &left {
            if edge < 0.0 {
                negative = negative.max(-edge);
            }
        }
        let mut contained = 0_usize;
        let mut need = negative;
        let mut ranked = components;
        ranked.sort_by(|left_disk, right_disk| {
            disk_need(left_disk.0, left_disk.1).total_cmp(&disk_need(right_disk.0, right_disk.1))
        });
        for (lo, hi, count) in ranked {
            need = need.max(disk_need(lo, hi));
            contained += count;
            if contained >= n_keep.max(1) {
                break;
            }
        }
        need.min(self.reach)
    }

    pub(crate) fn view(&self) -> ndarray::ArrayView2<'_, f64> {
        self.matrix.view()
    }

    pub(crate) fn inertia(&self, shift: f64) -> Result<rgsaddle::eigensolve::Inertia, SiError> {
        Ok(self.inertia_gap(shift)?.0)
    }

    /// Certified inertia and a lower bound on the distance from `shift` to
    /// every eigenvalue of the stored matrix. A zero bound means the
    /// elimination certified the signs without returning that distance.
    pub(crate) fn inertia_gap(
        &self,
        shift: f64,
    ) -> Result<(rgsaddle::eigensolve::Inertia, f64), SiError> {
        rgsaddle::eigensolve::pencil_inertia_gap(self.matrix.view(), None, shift)
            .map_err(|err| SiError::runtime(format!("Hill inertia: {err}")))
    }

    /// Eigenvalues in `[-limit, limit]` from the dense symmetric eigensolver.
    ///
    /// [`crate::linalg::eigvalsh`] returns every eigenvalue of the stored
    /// matrix. The radius is the round-off floor. No contour factorization
    /// and no inertia count run on this route.
    pub(crate) fn dense_window(&self, limit: Option<f64>) -> Result<HillWindow, SiError> {
        let (floor, dim) = (self.floor, self.dim());
        if let Some(limit) = limit {
            if !(limit.is_finite() && limit > 2.0 * floor) {
                return Err(SiError::value(format!(
                    "the Hill window {limit:e} is not finite and above twice the floor {floor:e}"
                )));
            }
        }
        let limit = limit.map_or(self.reach, |limit| limit.min(self.reach));
        let mut cells = Vec::with_capacity(dim * dim);
        for row in self.matrix.rows() {
            cells.extend(row.iter().copied());
        }
        let mut evals = crate::linalg::eigvalsh(&cells, dim)?;
        if evals.iter().any(|value| !value.is_finite()) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a Hill eigenvalue"),
            });
        }
        evals.sort_by(f64::total_cmp);
        let mut values = Vec::with_capacity(evals.len());
        let (mut below, mut above) = (0_usize, 0_usize);
        for value in evals {
            if value < -limit {
                below += 1;
            } else if value > limit {
                above += 1;
            } else {
                values.push(value);
            }
        }
        Ok(HillWindow {
            values,
            radius: floor,
            floor,
            limit,
            below,
            above,
            dim,
        })
    }

    /// Certified eigenvalues in `[-limit, limit]`, as in [`hill_eigenvalues_feast`].
    pub(crate) fn window(&self, limit: Option<f64>) -> Result<HillWindow, SiError> {
        use crate::outward::{add_up, div_up, mul_up, sqrt_down, sqrt_up, sub_down};
        let (floor, dim) = (self.floor, self.dim());
        if let Some(limit) = limit {
            if !(limit.is_finite() && limit > 2.0 * floor) {
                return Err(SiError::value(format!(
                    "the Hill window {limit:e} is not finite and above twice the floor {floor:e}"
                )));
            }
        }
        let limit = limit.map_or(self.reach, |limit| limit.min(self.reach));
        let lower_outer_shift = sub_down(-limit, floor);
        let lower_inner_shift = add_up(-limit, floor);
        let lower_span = add_up(lower_inner_shift, -lower_outer_shift);
        let (lower_out, lower_gap) = self.inertia_gap(lower_outer_shift)?;
        let lower_in = if lower_gap > lower_span {
            lower_out
        } else {
            self.inertia(lower_inner_shift)?
        };
        let upper_inner_shift = sub_down(limit, floor);
        let upper_outer_shift = add_up(limit, floor);
        let upper_span = add_up(upper_outer_shift, -upper_inner_shift);
        let (upper_out, upper_gap) = self.inertia_gap(upper_outer_shift)?;
        let upper_in = if upper_gap > upper_span {
            upper_out
        } else {
            self.inertia(upper_inner_shift)?
        };
        if lower_out.negative != lower_in.negative + lower_in.zero
            || upper_in.positive != upper_out.positive + upper_out.zero
        {
            return Err(SiError::runtime(format!(
                "a Hill eigenvalue is within the round-off floor {floor:e} of the window edge {limit:e}"
            )));
        }
        let (below, above) = (lower_out.negative, upper_in.positive);
        let spectrum =
            rgsaddle::eigensolve::feast_symmetric(self.matrix.view(), None, (-limit, limit))
                .map_err(|err| SiError::runtime(format!("Hill FEAST: {err}")))?;
        let count = spectrum.values.len();
        if below + count + above != dim {
            return Err(SiError::runtime(format!(
                "the Hill inertia counts {below} below, {count} in and {above} above the window, for order {dim}"
            )));
        }
        if !spectrum.converged {
            return Err(SiError::runtime(format!(
                "Hill FEAST did not converge in {} loops",
                spectrum.loops
            )));
        }
        let mut weyl = 0.0_f64;
        for radius in &spectrum.radii {
            if *radius > weyl {
                weyl = *radius;
            }
        }
        let mut squares = 0.0_f64;
        for residual in &spectrum.residuals {
            squares = add_up(squares, mul_up(*residual, *residual));
        }
        let overlap = feast_overlap(spectrum.vectors.view());
        let separation = sub_down(1.0, overlap);
        let kahan = if count == 0 {
            0.0
        } else if overlap < 1.0 && separation > 0.0 {
            let defect = div_up(mul_up(count as f64, overlap), separation);
            if defect < 1.0 {
                div_up(sqrt_up(squares), sqrt_down(sub_down(1.0, defect)))
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };
        let values = spectrum.values.to_vec();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a Hill eigenvalue"),
            });
        }
        let Some(matched) = matched_radius(&values, weyl, kahan) else {
            return Err(SiError::runtime(format!(
                "the {count} FEAST vectors of the Hill matrix have overlap error {overlap:e}"
            )));
        };
        let radius = add_up(matched, floor);
        if !radius.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a Hill eigenvalue"),
            });
        }
        if let Some(edge) = values
            .iter()
            .find(|value| add_up(value.abs(), radius) >= limit)
        {
            return Err(SiError::runtime(format!(
                "the Hill eigenvalue {edge:e} is within its radius {radius:e} of the window edge {limit:e}"
            )));
        }
        Ok(HillWindow {
            values,
            radius,
            floor,
            limit,
            below,
            above,
            dim,
        })
    }
}

/// Radius within which each of the ascending `values` has its own
/// eigenvalue, or `None`.
///
/// A Weyl radius puts some eigenvalue within `weyl` of each value, and two
/// values can lean on the same one. Only when the enclosures of radius `weyl`
/// are pairwise disjoint does the inertia count of the window give each its
/// own. Otherwise the matching is Kahan's bound `kahan`, which is infinite
/// for vectors far from orthonormal.
fn matched_radius(values: &[f64], weyl: f64, kahan: f64) -> Option<f64> {
    use crate::outward::{add_up, sub_down};
    let disjoint = weyl.is_finite()
        && values
            .windows(2)
            .all(|pair| sub_down(pair[1], weyl) > add_up(pair[0], weyl));
    let matched = if disjoint { weyl.min(kahan) } else { kahan };
    matched.is_finite().then_some(matched)
}

fn disk_need(lo: f64, hi: f64) -> f64 {
    let below = if lo < 0.0 { -lo } else { 0.0 };
    below.max(hi)
}

/// Largest `|x_p^T x_q - delta_pq|` of the FEAST vectors, enclosed by
/// [`rgsafemath_core::Interval`].
fn feast_overlap(vectors: ndarray::ArrayView2<f64>) -> f64 {
    use rgsafemath_core::Interval;
    let (dim, count) = vectors.dim();
    let mut overlap = 0.0_f64;
    for p in 0..count {
        for q in p..count {
            let mut gram = Interval::point(0.0);
            for i in 0..dim {
                gram = gram.add_interval(
                    Interval::point(vectors[(i, p)]).mul_interval(Interval::point(vectors[(i, q)])),
                );
            }
            let target = if p == q { 1.0 } else { 0.0 };
            let gap = gram.sub_interval(Interval::point(target));
            let size = gap.lo.abs().max(gap.hi.abs());
            if !size.is_finite() {
                return f64::INFINITY;
            }
            overlap = overlap.max(size);
        }
    }
    overlap
}

/// Eigenvalues of the unbordered Hill matrix at `modes` in `[-limit, limit]`,
/// from the dense symmetric eigensolver [`crate::linalg::eigvalsh`].
///
/// This is the default Hill spectrum. `None` returns every eigenvalue.
/// The radius is the round-off floor from [`hill_round_off_floor`].
/// [`hill_eigenvalues_feast`] is the opt-in certified FEAST window.
pub fn hill_eigenvalues(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    modes: usize,
    limit: Option<f64>,
) -> Result<HillWindow, SiError> {
    HillMatrix::new(w_samples, nq, d, beta, modes)?.dense_window(limit)
}

/// Certified eigenvalues of the unbordered Hill matrix at `modes` in
/// `[-limit, limit]`, from [`rgsaddle::eigensolve::feast_symmetric`].
///
/// `None`, or a `limit` past twice the sum of the largest absolute row sum of
/// the matrix and the floor, takes that bound, so the window holds the whole
/// spectrum with a margin of half its width.
/// [`rgsaddle::eigensolve::pencil_inertia`] counts the eigenvalues below and
/// above the window at shifts one floor on either side of each edge. A count
/// that differs across an edge is refused, so no eigenvalue of the stored
/// matrix is within the floor of it.
///
/// `feast_symmetric` proposes the pairs on `(-limit, limit)` and
/// `rgsafemath-core` certifies them. Kahan's theorem matches the values to
/// eigenvalues of the stored matrix within the Frobenius norm of the
/// residuals over the smallest singular value of the Ritz vectors. That
/// singular value is at least `sqrt(1 - k δ / (1 - δ))` for `k` vectors whose
/// overlaps are within `δ` of the identity. The largest Weyl radius matches
/// them only when the values are farther apart than twice that radius, since
/// two values may otherwise sit beside one eigenvalue. `radius` is the
/// smaller valid bound, plus the floor.
/// The floor stands in for the rounding of the Hill matrix. A value within
/// `radius` of an edge is refused, so each matched eigenvalue is in the
/// window and the matching covers it.
pub fn hill_eigenvalues_feast(
    w_samples: &[f64],
    nq: usize,
    d: usize,
    beta: f64,
    modes: usize,
    limit: Option<f64>,
) -> Result<HillWindow, SiError> {
    HillMatrix::new(w_samples, nq, d, beta, modes)?.window(limit)
}

fn sym_real(a: &[f64], n: usize) -> Vec<f64> {
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            s[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    s
}

/// `sum_{k > cut} k^-s` for `s` = 2, 4, 6 and 8 by the Euler--Maclaurin formula
/// at the midpoint `u = cut + 1/2`. The sums for `s` = 2, 4 and 6 leave out
/// the terms of order `u^-7`. The sum for `s` = 8 runs through `u^-11`, so a
/// logarithm can include its `a^8` term, and leaves out `u^-13`.
fn inverse_power_tails(cut: usize) -> [f64; 4] {
    let inv_u = 1.0 / (cut as f64 + 0.5);
    let inv_u2 = inv_u * inv_u;
    let inv_u3 = inv_u2 * inv_u;
    let inv_u5 = inv_u3 * inv_u2;
    let inv_u7 = inv_u5 * inv_u2;
    let inv_u9 = inv_u7 * inv_u2;
    let inv_u11 = inv_u9 * inv_u2;
    [
        inv_u - inv_u3 / 12.0 + 7.0 * inv_u5 / 240.0,
        inv_u3 / 3.0 - inv_u5 / 6.0,
        inv_u5 / 5.0,
        inv_u7 / 7.0 - inv_u9 / 3.0 + 7.0 * inv_u11 / 8.0,
    ]
}

/// Overflow-free `2 * [ln(sinh(a)/a) - sum_{k=1}^M ln|(nu_k^2 + omega2)/nu_k^2|]`.
///
/// Unlike `sinh_tail`, this uses `log_two_sinh` so arbitrarily large
/// `a = beta * sqrt(omega2) / 2` (deep-T / stiff modes) never overflows `f64`.
pub(crate) fn sinh_tail_stable(omega2: f64, beta: f64, modes: usize) -> Result<f64, SiError> {
    if !(omega2.is_finite() && beta.is_finite() && beta > 0.0) {
        return Err(prefactor_invalid("non-finite argument in sinh_tail_stable"));
    }
    if modes == 0 {
        return Err(prefactor_invalid(
            "modes must be positive in sinh_tail_stable",
        ));
    }
    if omega2 == 0.0 {
        return Ok(0.0);
    }
    let a2 = (beta / (2.0 * PI)).powi(2) * omega2;
    let mp1 = (modes + 1) as f64;
    // When `|omega2| < 0.25 * nu_{M+1}^2`, evaluate `2 * sum_{k=M+1}^inf ln(1 + a2 / k^2)`
    // directly with Euler--Maclaurin closure: completely free of `sinh` overflow and
    // of `sin(a)/a` poles for negative curvature at deep T.
    if a2.abs() < 0.25 * mp1 * mp1 {
        let asymptotic_extension =
            rgsafemath_core::pow_certified(f64::EPSILON, -1.0 / 6.0).ceil() as usize;
        let k_cut = modes
            .checked_mul(8)
            .and_then(|scaled| scaled.checked_add(asymptotic_extension))
            .ok_or_else(|| prefactor_numerical("Matsubara cutoff overflowed"))?;
        let mut sum = 0.0;
        for k in (modes + 1)..=k_cut {
            let kf = k as f64;
            sum += rgsafemath_core::ln1p_certified(a2 / (kf * kf));
        }
        let [s2, s4, s6, s8] = inverse_power_tails(k_cut);
        let a4 = a2 * a2;
        let a6 = a4 * a2;
        // `ln(1 + a2/k^2)` through `a^8`. The next power is `a^10`.
        let asym = a2 * s2 - 0.5 * a4 * s4 + (a6 / 3.0) * s6 - 0.25 * a4 * a4 * s8;
        let tail = 2.0 * (sum + asym);
        if !tail.is_finite() {
            return Err(prefactor_numerical("sinh_tail_stable was not finite"));
        }
        return Ok(tail);
    }
    let mut partial = 0.0;
    for k in 1..=modes {
        let nu = 2.0 * PI * k as f64 / beta;
        let nu2 = nu * nu;
        let ratio = omega2 / nu2;
        if omega2 > 0.0 {
            partial += rgsafemath_core::ln1p_certified(ratio);
        } else {
            let shifted = (nu2 + omega2).abs();
            if !shifted.is_finite() || shifted <= 0.0 {
                return Err(prefactor_numerical(
                    "negative curvature hit a Matsubara resonance in sinh_tail_stable",
                ));
            }
            partial += rgsafemath_core::ln_certified(shifted) - rgsafemath_core::ln_certified(nu2);
        }
    }
    let full = if omega2 > 0.0 {
        let arg = 0.5 * beta * omega2.sqrt();
        if arg < 1.0e-4 {
            let a2 = arg * arg;
            a2 * (1.0 / 6.0 + a2 * (-1.0 / 180.0 + a2 / 2835.0))
        } else {
            crate::spectral::log_two_sinh(arg)? - rgsafemath_core::ln_certified(2.0 * arg)
        }
    } else {
        let arg = 0.5 * beta * (-omega2).sqrt();
        let ratio = if arg < 1.0e-4 {
            let a2 = arg * arg;
            1.0 - a2 / 6.0 + a2 * a2 / 120.0
        } else {
            rgsafemath_core::sin_certified(arg) / arg
        };
        let mag = ratio.abs();
        if !mag.is_finite() || mag <= 0.0 {
            return Err(prefactor_numerical(
                "negative curvature hit a sin(a)/a zero in sinh_tail_stable",
            ));
        }
        rgsafemath_core::ln_certified(mag)
    };
    let tail = 2.0 * (full - partial);
    if !tail.is_finite() {
        return Err(prefactor_numerical("sinh_tail_stable was not finite"));
    }
    Ok(tail)
}

/// Exterior Green's trace `2 * sum_{k=M+1}^inf 1 / (nu_k^2 + omega2)`.
///
/// A negative curvature uses the same sum. The power series covers a small
/// `|a|`, and the closed form is `coth` for a positive curvature and `cot`
/// for a negative one. A denominator on a Matsubara frequency is a pole.
pub(crate) fn exterior_green_sum(omega2: f64, beta: f64, modes: usize) -> Result<f64, SiError> {
    if !(omega2.is_finite() && beta.is_finite() && beta > 0.0) {
        return Err(prefactor_invalid(
            "exterior_green_sum requires finite curvature and positive beta",
        ));
    }
    let magnitude = omega2.abs().sqrt();
    let fac = (beta / (2.0 * PI)).powi(2);
    let a = beta * magnitude / (2.0 * PI);
    // Signed: `1/(nu_k^2 + omega2) = fac / (k^2 + omega2 * fac)`.
    let a2 = omega2 * fac;
    let pole = || prefactor_invalid("the exterior Green function has a pole");
    if omega2 == 0.0 || a < 0.25 * modes as f64 {
        let asymptotic_extension =
            rgsafemath_core::pow_certified(f64::EPSILON, -1.0 / 6.0).ceil() as usize;
        let k_cut = modes
            .checked_mul(8)
            .and_then(|scaled| scaled.checked_add(asymptotic_extension))
            .ok_or_else(|| prefactor_numerical("Matsubara cutoff overflowed"))?;
        let mut sum = 0.0;
        for k in (modes + 1)..=k_cut {
            let kf = k as f64;
            let den = kf * kf + a2;
            if den.abs() <= EPS * (kf * kf + a2.abs()) {
                return Err(pole());
            }
            sum += 1.0 / den;
        }
        let [s2, s4, s6, s8] = inverse_power_tails(k_cut);
        let a4 = a2 * a2;
        // `1/(k^2 + a2)` through `a^6`, with `a2` carrying the sign. The next
        // power is `a^8`.
        let asym = s2 - a2 * s4 + a4 * s6 - a4 * a2 * s8;
        let value = 2.0 * fac * (sum + asym);
        if !value.is_finite() {
            return Err(prefactor_numerical("exterior Green sum was not finite"));
        }
        return Ok(value);
    }
    let full = if omega2 > 0.0 {
        let arg = 0.5 * beta * magnitude;
        let coth = if arg > 20.0 {
            1.0 + 2.0 * rgsafemath_core::exp_certified(-2.0 * arg)
        } else {
            rgsafemath_core::cosh_certified(arg) / rgsafemath_core::sinh_certified(arg)
        };
        0.5 * beta * coth / magnitude - 1.0 / omega2
    } else {
        // `coth(i phi) = -i cot(phi)` continues the positive sum to `-w^2`.
        let phi = 0.5 * beta * magnitude;
        let sine = rgsafemath_core::sin_certified(phi);
        if !(sine.is_finite() && sine.abs() > 1.0e-10) {
            return Err(pole());
        }
        -0.5 * beta * (rgsafemath_core::cos_certified(phi) / sine) / magnitude - 1.0 / omega2
    };
    let mut partial = 0.0;
    for k in 1..=modes {
        let nu = 2.0 * PI * k as f64 / beta;
        let den = nu * nu + omega2;
        if den.abs() <= EPS * (nu * nu + omega2.abs()) {
            return Err(pole());
        }
        partial += 2.0 / den;
    }
    let value = full - partial;
    if !value.is_finite() {
        return Err(prefactor_numerical("exterior Green sum was not finite"));
    }
    Ok(value)
}

/// Output of the harmonic-limit or local-harmonic asymptotic tail Hill ratio.
#[derive(Debug, Clone)]
pub struct HarmonicTailHillRatio {
    pub log_ratio: f64,
    pub raw: f64,
    pub core_raw: f64,
    pub modes: usize,
    pub n_negative_kept: usize,
    pub reference_eigenvalues: Vec<f64>,
    pub logdet_inst: f64,
    pub free: f64,
    /// Exact harmonic-limit diagonal Matsubara tail (`sinh_tail` on `W_ref`), in log_ratio units.
    pub harmonic_tail: f64,
    /// First-order exterior trace correction for `mean(W) - W_ref`, in log_ratio units.
    pub first_order_tail: f64,
    /// Second-order exterior coupling tail in `W - W_ref`, in log_ratio units.
    pub coupling_tail: f64,
    /// Total shift in `raw` (`ln kappa`) contributed by the tail: `-0.5 * (harmonic + first + coupling)`.
    pub total_tail_shift: f64,
    /// Perturbative (non-exact-harmonic) shift in `raw`: `-0.5 * (first + coupling)`.
    pub perturbative_tail_shift: f64,
    /// Estimated magnitude of the leading omitted tail term in `raw`, plus
    /// the bounds on the couplings the bordered core drops and on the rounding
    /// of the section.
    pub tail_remainder_estimate: f64,
}

fn exterior_zero_mode_matrix(
    omega: &[f64],
    beta: f64,
    modes: usize,
    j_cut: usize,
) -> Result<Vec<f64>, SiError> {
    let d = omega.len();
    let nu = (2.0 * PI / beta).powi(2);
    let mut ext = vec![0.0; d * d];
    if j_cut <= modes {
        return Err(prefactor_numerical(
            "exterior zero-mode cutoff did not exceed retained modes",
        ));
    }
    let limit = j_cut;
    for k in (modes + 1)..=limit {
        let k2 = (k as f64) * (k as f64);
        for a in 0..d {
            let ga = 1.0 / (nu * k2 + omega[a]);
            for b in 0..d {
                ext[a * d + b] += 2.0 * ga / (nu * k2 + omega[b]);
            }
        }
    }
    let fac = (beta / (2.0 * PI)).powi(2);
    let scale = fac * fac;
    let jf = limit as f64;
    for a in 0..d {
        let a2 = fac * omega[a];
        for b in 0..d {
            let b2 = fac * omega[b];
            let rem = scale * (2.0 / (3.0 * jf.powi(3)) - 2.0 * (a2 + b2) / (5.0 * jf.powi(5)));
            ext[a * d + b] += rem;
        }
    }
    Ok(ext)
}

/// The section of the Hill operator below the mode cutoff.
struct HillSection {
    core: HillCoreDeterminant,
    /// Logarithm of the free Matsubara product over the same modes.
    free: f64,
    /// Eigenvalues removed from the unbordered matrix.
    removed: Vec<f64>,
}

/// Log-determinant and inertia of the section from its Fourier blocks `hat`.
///
/// `hat` has length `nq * d * d` (periodic DFT convention: index `n` holds
/// `1/beta * integral_0^beta W(tau) exp(-2 pi i n tau / beta) dtau`). With
/// `phase` the kernel is bordered by its analytic vectors and the core is
/// eliminated in a band, with an error of at most a tenth of `eta` from the
/// couplings that drops. Without it the `n_remove` eigenvalues nearest zero
/// are removed, which takes the whole spectrum. Both bound the rounding and
/// refuse an eigenvalue whose sign it decides.
#[allow(clippy::too_many_arguments)]
fn hill_section(
    hat: &[Complex<f64>],
    nq: usize,
    d: usize,
    beta: f64,
    n_remove: usize,
    modes: usize,
    phase: Option<(&[f64], usize, &[f64])>,
    declared_translations: Option<usize>,
    eta: f64,
) -> Result<HillSection, SiError> {
    if nq == 0 || d == 0 || hat.len() != nq * d * d {
        return Err(prefactor_invalid("Hill Fourier block dimensions"));
    }
    if modes < 2 || 4 * modes >= nq {
        return Err(SiError::coarse(
            "quadrature grid is too coarse for a Hill section",
        ));
    }
    let frequency_sq = |k: usize| (2.0 * PI * k as f64 / beta).powi(2);
    let (mut core, removed) = if let Some((coeff, k_count, masses)) = phase {
        if d != masses.len() {
            return Err(prefactor_invalid("analytic phase mode dimensions"));
        }
        let (kernel, rank) = analytic_kernel_vectors(
            coeff,
            k_count,
            masses,
            beta,
            modes,
            n_remove,
            declared_translations,
        )?;
        let core = HillCore {
            hat,
            d,
            beta,
            modes,
            kernel: &kernel,
            rank,
        };
        (hill_core_determinant(&core, eta)?, Vec::new())
    } else {
        let re: Vec<f64> = hat.iter().map(|z| z.re).collect();
        let im: Vec<f64> = hat.iter().map(|z| z.im).collect();
        let real = real_hill_matrix(&re, &im, nq, d, beta, modes, 2 * modes);
        let input = harmonic_error(hat, d * d) + FREQUENCY * frequency_sq(modes);
        let primed = linalg::primed_determinant(&real, d * (2 * modes + 1), n_remove, input)?;
        let core = HillCoreDeterminant {
            log_abs_det: primed.log_abs,
            negative: primed.negative,
            dropped: 0.0,
            rounding: primed.rounding,
            sectors: Vec::new(),
        };
        (core, primed.removed)
    };
    let (mut free, mut size) = (Acc::new(), 0.0);
    for k in 1..=modes {
        let term = 2.0 * rgsafemath_core::ln_certified(frequency_sq(k));
        free.add(term);
        size += term.abs();
    }
    let free = free.value() * d as f64;
    // The squares and their logarithms, then the few sums that lead from the
    // two determinants to the rate.
    core.rounding += d as f64 * (2.0 * modes as f64 * FREQUENCY + 3.0 * UNIT * size)
        + 4.0 * UNIT * (free.abs() + core.log_abs_det.abs());
    Ok(HillSection {
        core,
        free,
        removed,
    })
}

/// Orbit context for bordered Hill determinant evaluations.
#[derive(Debug, Clone, Copy)]
pub struct HillOrbit<'a> {
    pub coeff: &'a [f64],
    pub k_count: usize,
    pub masses: &'a [f64],
    pub beta: f64,
    pub n_remove: usize,
}

/// Evaluate the Hill determinant using the turning-point harmonic limit
/// `W_ref = 0.5 * (W(0) + W(beta/2))` as the asymptotic reference operator.
///
/// At deep `T`, the orbit dwells exponentially near its turning points where
/// `W_ref` is positive definite, eliminating negative-mean-curvature Matsubara
/// resonances and keeping `Delta W(tau) = W(tau) - W_ref` localized on the kink.
/// A negative turning-point eigenvalue is [`PrefactorRefusal::NegativeTurningCurvature`].
/// An exact zero stays the free-particle reference.
///
/// `expected_index` is the count of negative eigenvalues the caller requires.
/// `Some` refuses any other `n_negative_kept`. `None` returns the ratio for
/// whatever count was found, and the caller compares `n_negative_kept` before
/// using `raw`.
pub fn hill_log_ratio_harmonic_tail(
    w_samples: &[f64],
    nq: usize,
    orbit: &HillOrbit<'_>,
    modes: usize,
    expected_index: Option<usize>,
) -> Result<HarmonicTailHillRatio, SiError> {
    let d = orbit.masses.len();
    if nq < 4 || !nq.is_multiple_of(2) || d == 0 || w_samples.len() != nq * d * d {
        return Err(prefactor_invalid(
            "harmonic-tail Hill requires even nq >= 4 and matching sample buffer",
        ));
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    let w0 = blk(w_samples, 0, d);
    let whalf = blk(w_samples, nq / 2, d);
    let mut w_ref = vec![0.0; d * d];
    for i in 0..d * d {
        w_ref[i] = 0.5 * (w0[i] + whalf[i]);
    }
    let w_ref = sym_real(&w_ref, d);
    let ratio =
        hill_harmonic_tail_from_fourier(&hat, &w_ref, nq, orbit, modes, logdet_tolerance())?;
    require_kept_index(expected_index, ratio.n_negative_kept)?;
    Ok(ratio)
}

fn require_kept_index(expected: Option<usize>, found: usize) -> Result<(), SiError> {
    match expected {
        Some(expected) if expected != found => Err(SiError::index(expected, found)),
        _ => Ok(()),
    }
}

pub(crate) fn hill_harmonic_tail_from_fourier(
    hat: &[Complex<f64>],
    w_ref: &[f64],
    nq: usize,
    orbit: &HillOrbit<'_>,
    modes: usize,
    eta: f64,
) -> Result<HarmonicTailHillRatio, SiError> {
    let d = orbit.masses.len();
    let beta = orbit.beta;
    let n_remove = orbit.n_remove;
    let phase = if n_remove > 0 {
        Some((orbit.coeff, orbit.k_count, orbit.masses))
    } else {
        None
    };
    let section = hill_section(hat, nq, d, beta, n_remove, modes, phase, None, eta)?;
    let (logdet_inst, free) = (section.core.log_abs_det, section.free);
    let (raw_omega, rot) = linalg::eigh(w_ref, d)?;
    let mut ref_omega = vec![0.0; d];
    for a in 0..d {
        if !(raw_omega[a].is_finite()) {
            return Err(SiError::NonFiniteCurvature);
        }
        // A negative reference is not the free-particle tail. Storing it as
        // zero hides a Matsubara kernel that `sinh_tail_stable` would refuse.
        if raw_omega[a] < 0.0 {
            return Err(SiError::prefactor(
                PrefactorRefusal::NegativeTurningCurvature {
                    eigenvalue: raw_omega[a],
                },
            ));
        }
        ref_omega[a] = raw_omega[a];
    }
    let mut w_ref_used = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            let mut sum = 0.0;
            for k in 0..d {
                sum += rot[a * d + k] * ref_omega[k] * rot[b * d + k];
            }
            w_ref_used[a * d + b] = sum;
        }
    }
    let mut w_mean = vec![0.0; d * d];
    for i in 0..d * d {
        w_mean[i] = hat[i].re;
    }
    let w_mean = sym_real(&w_mean, d);
    let mut delta_mean_c = vec![Complex::new(0.0, 0.0); d * d];
    for i in 0..d * d {
        delta_mean_c[i] = Complex::new(w_mean[i] - w_ref_used[i], 0.0);
    }
    let delta_mean_rot = rotate(&delta_mean_c, &rot, d);

    let mut harmonic_tail = 0.0;
    let mut first_order_tail = 0.0;
    for a in 0..d {
        harmonic_tail += sinh_tail_stable(ref_omega[a], beta, modes)?;
        let g_ext = exterior_green_sum(ref_omega[a], beta, modes)?;
        first_order_tail += delta_mean_rot[a * d + a].re * g_ext;
    }

    let mut power_sum = frobenius_sq_c(&delta_mean_c);
    let nmax_pow = nq / 2 - 1;
    for n in 1..=nmax_pow {
        power_sum += frobenius_sq_c(blk_c(hat, n, d));
    }
    let j_cut = matsubara_j_cut(beta, power_sum, eta);
    let ext0 = exterior_zero_mode_matrix(&ref_omega, beta, modes, j_cut)?;
    let mut acc0 = 0.0;
    for i in 0..d * d {
        acc0 += delta_mean_rot[i].norm_sqr() * ext0[i];
    }
    let coupling_nonzero = coupling_logdet_tail(
        hat,
        nq,
        &ref_omega,
        &rot,
        beta,
        modes,
        None,
        Some(j_cut),
        eta,
    )?;
    let coupling_tail = -0.5 * acc0 + coupling_nonzero;

    let (_, v_nmax, _) = vertex_shell(hat, nq, d);
    let third = third_order(hat, nq, &ref_omega, &rot, beta, modes, v_nmax);
    let log_ratio = logdet_inst - free + harmonic_tail + first_order_tail + coupling_tail;
    let beta_term = (d as f64 - n_remove as f64) * rgsafemath_core::ln_certified(beta);
    let core_raw = -0.5 * (logdet_inst - free) - beta_term;
    let raw = -0.5 * log_ratio - beta_term;
    let total_tail_shift = -0.5 * (harmonic_tail + first_order_tail + coupling_tail);
    let perturbative_tail_shift = -0.5 * (first_order_tail + coupling_tail);
    let tail_remainder_estimate = 0.5 * (third.abs() + section.core.error());
    if !(raw.is_finite() && core_raw.is_finite() && tail_remainder_estimate.is_finite()) {
        return Err(prefactor_numerical(
            "harmonic-tail Hill ratio was not finite",
        ));
    }
    Ok(HarmonicTailHillRatio {
        log_ratio,
        raw,
        core_raw,
        modes,
        n_negative_kept: section.core.negative,
        reference_eigenvalues: ref_omega,
        logdet_inst,
        free,
        harmonic_tail,
        first_order_tail,
        coupling_tail,
        total_tail_shift,
        perturbative_tail_shift,
        tail_remainder_estimate,
    })
}

/// Evaluate the Hill determinant using the local-harmonic (Seeley-DeWitt / WKB)
/// asymptotic Matsubara tail averaged along the orbit:
/// `T_local(M) = (1/beta) integral_0^beta sum_a sinh_tail(omega_a^2(tau), beta, M) dtau`,
/// plus the exact cross-boundary exterior coupling correction.
///
/// `expected_index` is the count of negative eigenvalues the caller requires.
/// `Some` refuses any other `n_negative_kept`. `None` returns the ratio for
/// whatever count was found, and the caller compares `n_negative_kept` before
/// using `raw`.
pub fn hill_log_ratio_local_harmonic(
    w_samples: &[f64],
    nq: usize,
    orbit: &HillOrbit<'_>,
    modes: usize,
    expected_index: Option<usize>,
) -> Result<HarmonicTailHillRatio, SiError> {
    let d = orbit.masses.len();
    let beta = orbit.beta;
    let n_remove = orbit.n_remove;
    if nq < 4 || d == 0 || w_samples.len() != nq * d * d {
        return Err(prefactor_invalid(
            "local-harmonic Hill requires nq >= 4 and matching sample buffer",
        ));
    }
    let hat = fft_axis0(w_samples, nq, d)?;
    let phase = (n_remove > 0).then_some((orbit.coeff, orbit.k_count, orbit.masses));
    let section = hill_section(
        &hat,
        nq,
        d,
        beta,
        n_remove,
        modes,
        phase,
        None,
        logdet_tolerance(),
    )?;
    let (logdet_inst, free) = (section.core.log_abs_det, section.free);

    let mut local_tail = 0.0;
    for t in 0..nq {
        let block = sym_real(blk(w_samples, t, d), d);
        let (evals, _) = linalg::eigh(&block, d)?;
        for &om in &evals {
            local_tail += sinh_tail_stable(om, beta, modes)?;
        }
    }
    local_tail /= nq as f64;

    // Cross-boundary second-order correction: exact exterior sum minus the
    // diagonal-frequency `1/nu_k^4` piece already resummed inside `local_tail`.
    let mut w_mean = vec![0.0; d * d];
    for i in 0..d * d {
        w_mean[i] = hat[i].re;
    }
    let w_mean = sym_real(&w_mean, d);
    let (mean_omega, mean_rot) = linalg::eigh(&w_mean, d)?;
    let mut power_sum = 0.0;
    let nmax_pow = nq / 2 - 1;
    for n in 1..=nmax_pow {
        power_sum += frobenius_sq_c(blk_c(&hat, n, d));
    }
    let j_cut = matsubara_j_cut(beta, power_sum, logdet_tolerance());
    let full_coupling = coupling_logdet_tail(
        &hat,
        nq,
        &mean_omega,
        &mean_rot,
        beta,
        modes,
        None,
        Some(j_cut),
        logdet_tolerance(),
    )?;
    // Subtract `-0.5 * sum_{n!=0} ||W_hat_n||_F^2 * 2 sum_{k>M} 1/nu_k^4` already inside `local_tail`.
    if j_cut <= modes {
        return Err(prefactor_numerical(
            "local-harmonic exterior cutoff did not exceed retained modes",
        ));
    }
    let mut sum_nu4 = 0.0;
    let limit = j_cut;
    let fac = (beta / (2.0 * PI)).powi(4);
    for k in (modes + 1)..=limit {
        let kf = k as f64;
        sum_nu4 += 2.0 * fac / (kf * kf * kf * kf);
    }
    let jf = limit as f64;
    sum_nu4 += 2.0 * fac / (3.0 * jf * jf * jf);
    // `power_sum` sums `n = 1..=nmax_pow`; both `+n` and `-n` appear in Parseval's identity.
    let local_o4 = -0.5 * (2.0 * power_sum) * sum_nu4;
    let residual_coupling = full_coupling - local_o4;

    // Leading omitted commutator scale: `O(mean(Tr(W'^2)) * sum_{k>M} 1/nu_k^6)`.
    let mut deriv_power = 0.0;
    let omega1_sq = (2.0 * PI / beta).powi(2);
    for n in 1..=nmax_pow {
        let nf = n as f64;
        deriv_power += 2.0 * omega1_sq * nf * nf * frobenius_sq_c(blk_c(&hat, n, d));
    }
    let nu_m = 2.0 * PI * (modes as f64 + 0.5) / beta;
    let sum_nu6 = 2.0 / (5.0 * nu_m.powi(5) * (2.0 * PI / beta));
    let tail_remainder_estimate =
        0.5 * ((0.25 * deriv_power * sum_nu6).abs() + section.core.error());

    let log_ratio = logdet_inst - free + local_tail + residual_coupling;
    let beta_term = (d as f64 - n_remove as f64) * rgsafemath_core::ln_certified(beta);
    let core_raw = -0.5 * (logdet_inst - free) - beta_term;
    let raw = -0.5 * log_ratio - beta_term;
    let total_tail_shift = -0.5 * (local_tail + residual_coupling);
    let perturbative_tail_shift = -0.5 * residual_coupling;
    if !(raw.is_finite() && core_raw.is_finite() && tail_remainder_estimate.is_finite()) {
        return Err(prefactor_numerical(
            "local-harmonic Hill ratio was not finite",
        ));
    }
    require_kept_index(expected_index, section.core.negative)?;
    Ok(HarmonicTailHillRatio {
        log_ratio,
        raw,
        core_raw,
        modes,
        n_negative_kept: section.core.negative,
        reference_eigenvalues: mean_omega,
        logdet_inst,
        free,
        harmonic_tail: local_tail,
        first_order_tail: 0.0,
        coupling_tail: residual_coupling,
        total_tail_shift,
        perturbative_tail_shift,
        tail_remainder_estimate,
    })
}

#[cfg(test)]
mod sinh_tail_tests {
    use super::sinh_tail;
    use std::f64::consts::PI;

    #[test]
    fn a_stiff_mode_at_low_temperature_keeps_a_finite_tail() {
        // beta * omega / 2 = 1000: sinh overflows, ln(sinh(x) / x) does not.
        let (omega2, beta, modes) = (1.0, 2000.0, 8);
        let tail = sinh_tail(omega2, beta, modes);
        assert!(tail.is_finite(), "{tail}");
        let mut partial = 0.0;
        for k in 1..=modes {
            let nu2 = (2.0 * PI * k as f64 / beta).powi(2);
            partial += (nu2 + omega2).ln() - nu2.ln();
        }
        let x: f64 = 1000.0;
        let closed = 2.0 * (x - std::f64::consts::LN_2 - x.ln() - partial);
        assert!(
            (tail - closed).abs() <= 1.0e-12 * closed.abs(),
            "{tail} {closed}"
        );
    }

    /// Remainder of the Matsubara product over |k| > modes, each sign counted,
    /// summed by brute force to a large cutoff. The closed form must match it
    /// to the truncation error of the brute-force sum.
    fn brute_remainder(omega2: f64, beta: f64, modes: usize, cutoff: usize) -> f64 {
        let mut s = 0.0;
        for k in (modes + 1)..cutoff {
            let nu2 = (2.0 * PI * k as f64 / beta).powi(2);
            s += ((nu2 + omega2).abs()).ln() - nu2.ln();
        }
        2.0 * s
    }

    #[test]
    fn tail_matches_brute_force_remainder_for_both_curvature_signs() {
        let beta = 10.0;
        let cutoff = 400_000;
        for &omega2 in &[4.0, 0.25, -0.25] {
            for &modes in &[1usize, 4, 16, 64] {
                let tail = sinh_tail(omega2, beta, modes);
                let brute = brute_remainder(omega2, beta, modes, cutoff);
                // Brute-force truncation error: 2 * omega2 * beta^2 / (2 pi^2 cutoff),
                // plus summation roundoff over `cutoff` terms.
                let trunc = (omega2.abs() * beta * beta / (PI * PI * cutoff as f64)) * 2.0;
                let roundoff = (cutoff as f64) * f64::EPSILON * (1.0 + brute.abs());
                assert!(
                    (tail - brute).abs() < trunc + roundoff,
                    "omega2 {omega2} modes {modes}: tail {tail} brute {brute} trunc {trunc}"
                );
            }
        }
    }

    #[test]
    fn cached_fft_matches_a_direct_sum_and_a_second_call() {
        let nq = 32usize;
        let d = 6usize;
        let mut w = vec![0.0; nq * d * d];
        for t in 0..nq {
            let s = (2.0 * PI * t as f64 / nq as f64).sin();
            for a in 0..d {
                w[(t * d + a) * d + a] = s + 0.1 * a as f64;
            }
        }
        let hat = super::fft_axis0(&w, nq, d).expect("fft");
        let again = super::fft_axis0(&w, nq, d).expect("fft");
        for (a, b) in hat.iter().zip(&again) {
            assert_eq!(a.re, b.re);
            assert_eq!(a.im, b.im);
        }
        let max_x = w.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let tol = (nq as f64) * (nq as f64) * f64::EPSILON * max_x;
        for k in 0..nq {
            for a in 0..d {
                let mut re = 0.0;
                let mut im = 0.0;
                for t in 0..nq {
                    let ang = -2.0 * PI * (k * t) as f64 / nq as f64;
                    let x = w[(t * d + a) * d + a];
                    re += x * ang.cos();
                    im += x * ang.sin();
                }
                let got = hat[(k * d + a) * d + a];
                assert!((got.re - re / nq as f64).abs() < tol);
                assert!((got.im - im / nq as f64).abs() < tol);
            }
        }
    }

    #[test]
    fn tail_decays_as_curvature_over_modes() {
        let beta = 10.0;
        let omega2 = 0.25;
        for &modes in &[64usize, 256] {
            // Both signs of k: 2 * sum_{k > modes} omega2 beta^2 / (2 pi k)^2.
            let tail = sinh_tail(omega2, beta, modes);
            let asym = omega2 * beta * beta / (2.0 * PI * PI * modes as f64);
            assert!(
                (tail / asym - 1.0).abs() < 2.0 / modes as f64,
                "modes {modes}: {tail} vs {asym}"
            );
        }
    }

    #[test]
    fn sinh_tail_stable_handles_deep_t_overflow_and_negative_poles() {
        // Agreement with sinh_tail in the moderate regime.
        let beta = 10.0;
        for &omega2 in &[4.0, 0.25, -0.25] {
            for &modes in &[4usize, 16, 64] {
                let old = sinh_tail(omega2, beta, modes);
                let stable = super::sinh_tail_stable(omega2, beta, modes).expect("stable");
                assert!(
                    (old - stable).abs() < 1.0e-12 * (1.0 + old.abs()),
                    "omega2={omega2} modes={modes}: old={old} stable={stable}"
                );
            }
        }
        // Deep-T proton 5 K scale: 0.5 * beta * omega = 931.5 > 709.78 overflows `f64::sinh`.
        let beta_5k = 63_155.0;
        let omega_5k = 0.0295;
        let omega2_5k = omega_5k * omega_5k;
        let stable_5k = super::sinh_tail_stable(omega2_5k, beta_5k, 512).expect("5 K stable");
        // `sinh_tail` used to overflow here; it now takes the log-domain form
        // once `sinh` overflows and agrees with the stable tail.
        let legacy_5k = sinh_tail(omega2_5k, beta_5k, 512);
        assert!(legacy_5k.is_finite(), "sinh_tail overflows at 5 K scale");
        assert!(
            (legacy_5k - stable_5k).abs() <= 1.0e-10 * (1.0 + stable_5k.abs()),
            "5 K sinh_tail {legacy_5k} vs stable {stable_5k}"
        );
        let expected_asym = omega2_5k * beta_5k * beta_5k / (2.0 * PI * PI * 512.0);
        assert!(stable_5k.is_finite());
        assert!(
            (stable_5k / expected_asym - 1.0).abs() < 0.2,
            "5 K stable tail {stable_5k} vs leading asymptotic {expected_asym}"
        );
        // Negative curvature sitting right on top of a `sin(a) = 0` pole (`arg = 10 * pi`).
        let beta_pole = 20.0 * PI;
        let omega2_pole = -1.0;
        let cutoff = 500_000usize;
        let stable_pole =
            super::sinh_tail_stable(omega2_pole, beta_pole, 64).expect("pole-free negative");
        let brute_pole = brute_remainder(omega2_pole, beta_pole, 64, cutoff);
        let trunc = 2.0 * omega2_pole.abs() * (beta_pole / (2.0 * PI)).powi(2) / cutoff as f64;
        let roundoff = (cutoff as f64) * f64::EPSILON * (1.0 + brute_pole.abs());
        assert!(
            (stable_pole - brute_pole).abs() < trunc + roundoff,
            "negative pole stable={stable_pole} brute={brute_pole} trunc={trunc}"
        );
    }

    #[test]
    fn the_exterior_green_sum_matches_its_closed_form() {
        // With beta = 2 pi the sum over all modes is pi coth(pi w) / w - 1 / w^2.
        let beta = 2.0 * PI;
        for omega2 in [0.0_f64, 0.3, 2.0, 5.0] {
            let root = omega2.sqrt();
            let full = if omega2 == 0.0 {
                PI * PI / 3.0
            } else {
                PI / (root * (PI * root).tanh()) - 1.0 / omega2
            };
            for modes in [12_usize, 40, 200] {
                let kept: f64 = (1..=modes)
                    .rev()
                    .map(|k| 2.0 / ((k * k) as f64 + omega2))
                    .sum();
                let got = super::exterior_green_sum(omega2, beta, modes).expect("sum");
                // `full` and `kept` cancel to a remainder of order 1 / modes.
                assert!(
                    (got - (full - kept)).abs() < 1.0e-13,
                    "omega2={omega2} modes={modes}: {got} against {}",
                    full - kept
                );
            }
        }
    }
}

#[cfg(test)]
mod double_frequency_nyquist {
    #[test]
    fn a_double_frequency_on_the_nyquist_bin_is_refused() {
        let beta = 20.0;
        let omega2 = 0.25;
        let modes = 8usize;
        // 2 * modes sits below nq, so the old guard accepted this section.
        // 4 * modes does not, and the weight at 2k would be read from the aliased bin.
        let nq = 24usize;
        assert!(2 * modes < nq && 4 * modes >= nq);
        let w = vec![omega2; nq];
        // A section that asks for this mode count must not keep it: 4k is on
        // or past Nyquist. Callers may refuse, or they may shrink the section.
        match super::hill_log_ratio_with_index::<0>(&w, nq, 1, beta, 0, Some(modes), false) {
            Err(_) => {}
            Ok(got) => assert!(
                4 * got.modes < nq,
                "section {} still reaches the aliased bin",
                got.modes
            ),
        }
        let mut nq_ok = 16usize;
        while 4 * modes >= nq_ok {
            nq_ok = nq_ok.saturating_mul(2);
        }
        let resolved = vec![omega2; nq_ok];
        let got =
            super::hill_log_ratio_with_index::<0>(&resolved, nq_ok, 1, beta, 0, Some(modes), false)
                .unwrap();
        let arg = 0.5 * beta * omega2.sqrt();
        let analytic = omega2.ln() + 2.0 * (arg.sinh() / arg).ln();
        let nu_max = 2.0 * std::f64::consts::PI * modes as f64 / beta;
        let tol = (4.0 * modes as f64) * f64::EPSILON * (nu_max * nu_max + omega2) / omega2;
        assert!(
            (got.log_ratio - analytic).abs() < tol,
            "log {} analytic {analytic} tol {tol}",
            got.log_ratio
        );
    }

    #[test]
    fn audit_reports_matching_modes_and_footprint() {
        let beta = 20.0;
        let omega2 = 0.25;
        let nq = 64usize;
        let d = 2usize;
        let mut w = vec![0.0; nq * d * d];
        for t in 0..nq {
            w[(t * d) * d] = omega2;
            w[(t * d + 1) * d + 1] = 2.0 * omega2;
        }
        let audit = super::hill_matrix_audit(&w, nq, d, beta, 1, Some(8), true).unwrap();
        assert_eq!(audit.modes, 8);
        assert_eq!(audit.matrix_dim, 34);
        assert_eq!(audit.matrix_bytes, 34 * 34 * 8);
        assert_eq!(audit.bordered_peak_bytes, 34 * 34 * 8 + 2 * 35 * 35 * 8);
        let smallest = audit.smallest_abs_eigenvalues.unwrap();
        let tol = (audit.matrix_dim as f64) * f64::EPSILON * (audit.diag_max + audit.max_abs_w);
        assert!((smallest[0] - omega2).abs() < tol);
        assert_eq!(audit.negative_eigenvalues, Some(0));

        let low_rank = super::hill_low_rank_audit(&w, nq, d, beta, Some(8)).unwrap();
        assert_eq!(low_rank.modes, 8);
        assert_eq!(low_rank.window_width, 17);
        assert_eq!(low_rank.skeleton_modes, 1);
        assert_eq!(low_rank.skeleton_width, 1);
        assert!(!low_rank.skeleton_fills_window);
        assert!(low_rank.max_deviation <= 8.0 * f64::EPSILON);
        assert_eq!(low_rank.max_singular_values.len(), d);
    }

    #[test]
    fn hill_spectrum_of_constant_curvature_is_shifted_matsubara(
    ) -> Result<(), crate::error::SiError> {
        let (beta, nq, d, modes) = (20.0, 64usize, 2usize, 8usize);
        let omega2 = [0.25, -0.01];
        let mut w = vec![0.0; nq * d * d];
        for t in 0..nq {
            w[t * d * d] = omega2[0];
            w[t * d * d + 3] = omega2[1];
        }
        let mut expected: Vec<f64> = (-(modes as i64)..=modes as i64)
            .flat_map(|n| {
                let nu2 = (2.0 * std::f64::consts::PI * n as f64 / beta).powi(2);
                omega2.map(|o| o + nu2)
            })
            .collect();
        expected.sort_by(f64::total_cmp);
        let whole = super::hill_eigenvalues_feast(&w, nq, d, beta, modes, None)?;
        assert_eq!((whole.below, whole.above), (0, 0));
        assert_eq!(whole.values.len(), expected.len());
        for (got, want) in whole.values.iter().zip(&expected) {
            assert!((got - want).abs() <= whole.radius, "{got} vs {want}");
        }
        let window = super::hill_eigenvalues_feast(&w, nq, d, beta, modes, Some(1.0))?;
        let inside: Vec<f64> = expected
            .iter()
            .copied()
            .filter(|v| v.abs() <= 1.0)
            .collect();
        assert_eq!((window.limit, window.below), (1.0, 0));
        assert_eq!(window.above, expected.len() - inside.len());
        assert_eq!(window.values.len(), inside.len());
        for (got, want) in window.values.iter().zip(&inside) {
            assert!((got - want).abs() <= window.radius, "{got} vs {want}");
        }
        // `feast_symmetric` stops at a relative residual of `1e-12`.
        // The matching radius of this window is a small multiple of that
        // scale. The measured value is above `1e-13`.
        assert!(window.radius < 1.0e-11, "radius {}", window.radius);
        assert!(window.radius >= window.floor, "radius {}", window.radius);
        Ok(())
    }

    /// The default Hill spectrum is the dense eigensolver, whose radius is
    /// the round-off floor. The FEAST window adds a certified radius.
    #[test]
    fn the_default_hill_spectrum_is_dense() -> Result<(), crate::error::SiError> {
        let (beta, nq, d, modes) = (20.0, 64usize, 2usize, 8usize);
        let omega2 = [0.25, -0.01];
        let mut w = vec![0.0; nq * d * d];
        for t in 0..nq {
            w[t * d * d] = omega2[0];
            w[t * d * d + 3] = omega2[1];
        }
        let whole = super::hill_eigenvalues(&w, nq, d, beta, modes, None)?;
        assert_eq!(
            whole.radius, whole.floor,
            "the default Hill spectrum is not the dense eigensolver"
        );
        assert_eq!((whole.below, whole.above), (0, 0));
        assert_eq!(whole.values.len(), whole.dim);
        Ok(())
    }

    #[test]
    fn the_feast_hill_window_adds_a_certified_radius() -> Result<(), crate::error::SiError> {
        let (beta, nq, d, modes) = (20.0, 64usize, 2usize, 8usize);
        let omega2 = [0.25, -0.01];
        let mut w = vec![0.0; nq * d * d];
        for t in 0..nq {
            w[t * d * d] = omega2[0];
            w[t * d * d + 3] = omega2[1];
        }
        let certified = super::hill_eigenvalues_feast(&w, nq, d, beta, modes, Some(1.0))?;
        assert!(
            certified.radius > certified.floor,
            "the FEAST Hill window did not add a certified radius"
        );
        Ok(())
    }

    /// Two values closer than twice the Weyl radius may both sit beside one
    /// eigenvalue, so their matching radius is Kahan's.
    #[test]
    fn clustered_feast_values_take_the_kahan_radius() {
        let (weyl, kahan) = (1.0e-13, 3.0e-13);
        assert_eq!(
            super::matched_radius(&[1.0, 2.0], weyl, kahan),
            Some(weyl),
            "separated FEAST values lost the Weyl radius"
        );
        assert_eq!(
            super::matched_radius(&[1.0, 1.0 + 1.0e-14], weyl, kahan),
            Some(kahan),
            "clustered FEAST values were matched within the Weyl radius"
        );
        assert_eq!(
            super::matched_radius(&[1.0, 1.0], weyl, f64::INFINITY),
            None,
            "clustered FEAST values without Kahan's bound were matched"
        );
    }

    /// The constant curvature `0.25` is the eigenvalue of the zero frequency,
    /// so a window edge there is refused.
    #[test]
    fn a_hill_window_edge_on_an_eigenvalue_is_refused() -> Result<(), crate::error::SiError> {
        let (beta, nq, d, modes) = (20.0, 64usize, 2usize, 8usize);
        let mut w = vec![0.0; nq * d * d];
        for t in 0..nq {
            w[t * d * d] = 0.25;
            w[t * d * d + 3] = -0.01;
        }
        let floor = super::hill_round_off_floor(&w, nq, d, beta, modes)?;
        match super::hill_eigenvalues_feast(&w, nq, d, beta, modes, Some(0.25)) {
            Err(crate::error::SiError::Runtime(message)) => assert_eq!(
                message,
                format!(
                    "a Hill eigenvalue is within the round-off floor {floor:e} of the window edge {:e}",
                    0.25
                )
            ),
            other => panic!("a window edge on an eigenvalue returned {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn hill_spectrum_refuses_a_non_finite_sample() {
        let mut w = vec![0.25; 64 * 4];
        w[3] = f64::NAN;
        assert!(matches!(
            super::hill_eigenvalues(&w, 64, 2, 20.0, 8, None),
            Err(crate::error::SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a Hill curvature sample"),
            })
        ));
        w[3] = f64::INFINITY;
        assert!(matches!(
            super::hill_eigenvalues(&w, 64, 2, 20.0, 8, None),
            Err(crate::error::SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("a Hill curvature sample"),
            })
        ));
    }

    /// Zero curvature at `beta = 1e160` puts `diag_max` near `2.5e-317`, and
    /// the floor `dim ε (diag_max + max|W|)` underflows to `+0`.
    #[test]
    fn hill_spectrum_refuses_a_floor_that_underflows_to_zero() {
        let w = vec![0.0; 64];
        match super::hill_eigenvalues(&w, 64, 1, 1.0e160, 8, None) {
            Err(crate::error::SiError::Runtime(message)) => assert_eq!(
                message,
                "the Hill round-off floor 0e0 is not strictly positive"
            ),
            other => panic!("an underflowed Hill floor returned {other:?}"),
        }
    }
}

#[cfg(test)]
mod exterior_pair {
    use super::*;

    fn direct_exterior(n: i32, omega: &[f64], beta: f64, modes: usize, j_max: i32) -> Vec<f64> {
        let d = omega.len();
        let nu = (2.0 * PI / beta).powi(2);
        let modes_i = modes as i32;
        let lo = (-modes_i).max(-modes_i + n);
        let hi = modes_i.min(modes_i + n);
        let mut ext = vec![0.0; d * d];
        let mut j = -j_max;
        while j <= j_max {
            if j < lo || j > hi {
                for a in 0..d {
                    let ga = g_scalar(j, omega[a], nu).expect("the direct sum has no pole");
                    for b in 0..d {
                        ext[a * d + b] +=
                            ga * g_scalar(j - n, omega[b], nu).expect("the direct sum has no pole");
                    }
                }
            }
            j += 1;
        }
        ext
    }

    fn assert_closed(n: i32, omega: &[f64], beta: f64, modes: usize, j_max: i32) {
        let closed = exterior_matrix_closed(n, omega, beta, modes, &mut ZetaTable::default())
            .expect("closed pair sum");
        let direct = direct_exterior(n, omega, beta, modes, j_max);
        let nu = (2.0 * PI / beta).powi(2);
        let scale = 1.0 / (nu * nu);
        // The omitted |j| > j_max tail of 1/j^4 is at most 2/(3 j_max^3), times the
        // physical scale, and a curvature shift of size |ω|/ν adds a relative O((|u|+n²)/j_max²).
        let mut u_max = 0.0_f64;
        for &value in omega {
            u_max = u_max.max(value.abs() / nu);
        }
        let n2 = (n as f64) * (n as f64);
        let jf = j_max as f64;
        let tail = scale * (2.0 / (3.0 * jf.powi(3))) * (1.0 + 4.0 * (u_max + n2) / jf.powi(2));
        for (got, reference) in closed.iter().zip(&direct) {
            let gap = (got - reference).abs();
            assert!(
                gap <= tail + 32.0 * f64::EPSILON * (got.abs() + reference.abs() + scale),
                "n {n} beta {beta} gap {gap} tail {tail} got {got} direct {reference}"
            );
        }
    }

    #[test]
    fn closed_exterior_matches_a_long_direct_sum() {
        assert_closed(1, &[0.25], 20.0, 8, 8_000);
        assert_closed(-3, &[0.25, 1.5], 20.0, 12, 8_000);
        assert_closed(2, &[-0.2, 0.4], 20.0, 8, 8_000);
        assert_closed(1, &[0.0, 0.5], 30.0, 6, 8_000);
        assert_closed(4, &[0.8, 0.0], 30.0, 6, 8_000);
        assert_closed(1, &[0.0], 20.0, 8, 8_000);
        assert_closed(0, &[0.0, 0.3], 20.0, 8, 8_000);
        assert_closed(1, &[0.05, 0.2], 200.0, 16, 20_000);
        assert_closed(2, &[-0.05, 0.2], 400.0, 10, 20_000);
    }

    #[test]
    fn a_matsubara_pole_keeps_the_integral_tail() {
        // The pole sits inside the Hill window, so the exterior sum is the
        // integral of the frequencies outside that window.
        let beta = 20.0;
        let nu = (2.0 * PI / beta).powi(2);
        let omega = [-nu * 9.0];
        let modes = 4usize;
        let n = 1i32;
        assert!(
            exterior_matrix_closed(n, &omega, beta, modes, &mut ZetaTable::default()).is_none()
        );
        let kept = exterior_matrix(n, &omega, beta, modes, Some(64), &mut ZetaTable::default())
            .expect("exterior");
        let integral =
            exterior_matrix_integral(n, &omega, beta, modes, Some(64)).expect("integral");
        assert_eq!(kept, integral);
    }

    /// A denominator in the summed range is a pole, not a zero term.
    #[test]
    fn a_green_function_pole_is_not_finite() {
        let beta = 20.0;
        let nu = (2.0 * PI / beta).powi(2);
        let omega = -nu * 9.0;
        assert!(
            g_scalar(3, omega, nu).is_none(),
            "a pole was replaced by a finite Green function"
        );
        let err = exterior_matrix(1, &[omega], beta, 1, Some(64), &mut ZetaTable::default())
            .expect_err("pole");
        assert!(
            err.to_string().contains("pole"),
            "a pole was replaced by a finite Green function: {err}"
        );
    }

    /// A negative curvature keeps its exterior sum. Replacing it by zero
    /// makes that sum the free-particle sum.
    #[test]
    fn a_negative_curvature_keeps_its_exterior_green_sum() {
        let beta = 1.0;
        let modes = 8usize;
        let zero = exterior_green_sum(0.0, beta, modes).expect("free particle");
        let negative = exterior_green_sum(-0.01, beta, modes).expect("negative curvature");
        assert_ne!(negative.to_bits(), zero.to_bits());
        let last = 200_000usize;
        let mut direct = 0.0;
        for k in (modes + 1)..=last {
            let nu = 2.0 * PI * k as f64 / beta;
            direct += 2.0 / (nu * nu - 0.01);
        }
        // The loop stops at `last`. The tail is the integral from there minus
        // half the endpoint, which is the infinite sum through `O(1/last^3)`.
        let fac = (beta / (2.0 * PI)).powi(2);
        let a2 = 0.01 * fac;
        let n = last as f64;
        let s = a2.sqrt();
        let endpoint = 1.0 / (n * n - a2);
        let integral = (1.0 / (2.0 * s)) * ((n + s) / (n - s)).ln();
        direct += 2.0 * fac * (integral - 0.5 * endpoint);
        let gap = (negative - direct).abs();
        eprintln!("negative exterior {negative:.16e} direct {direct:.16e} gap {gap:.3e}");
        assert!(
            gap <= 1.0e-10 * direct.abs(),
            "exterior sum {negative:.16e} against the tail {direct:.16e}"
        );
    }

    #[test]
    fn a_matsubara_pole_outside_the_hill_window_is_refused() {
        let beta = 20.0;
        let nu = (2.0 * PI / beta).powi(2);
        let seed = [0.0];
        let modes = seed.len();
        let n = modes as i32;
        let pole = n + modes as i32;
        let omega = [-nu * (pole as f64).powi(2)];
        let j_cut = pole.unsigned_abs() as usize + modes;
        assert!(pole.unsigned_abs() as usize > modes);
        assert!(
            exterior_matrix_closed(n, &omega, beta, modes, &mut ZetaTable::default()).is_none()
        );
        let err = exterior_matrix(
            n,
            &omega,
            beta,
            modes,
            Some(j_cut),
            &mut ZetaTable::default(),
        )
        .expect_err("pole");
        assert!(err.to_string().contains("pole"), "{err}");
    }

    #[test]
    fn integral_tail_bias_exceeds_its_j_to_the_minus_seven_term() {
        let beta = 20.0;
        let omega = [0.25, 1.5];
        let modes = 4usize;
        let n = 2i32;
        let j_cut = 32usize;
        let closed = exterior_matrix_closed(n, &omega, beta, modes, &mut ZetaTable::default())
            .expect("closed");
        let integral =
            exterior_matrix_integral(n, &omega, beta, modes, Some(j_cut)).expect("integral");
        let mut worst = 0.0_f64;
        for (left, right) in closed.iter().zip(&integral) {
            worst = worst.max((left - right).abs());
        }
        let nu = (2.0 * PI / beta).powi(2);
        let scale = 1.0 / (nu * nu);
        let endpoint = scale / (j_cut as f64).powi(4);
        let seventh = scale / (j_cut as f64).powi(7);
        eprintln!("integral bias {worst:.6e} endpoint scale {endpoint:.6e} seventh {seventh:.6e}");
        // The measured endpoint gap sits just under one J^{-4} and far above J^{-7}.
        assert!(worst > 0.2 * endpoint, "bias {worst} endpoint {endpoint}");
        assert!(worst > 1.0e3 * seventh, "bias {worst} seventh {seventh}");
    }
}

#[cfg(test)]
mod linear_frame_tests {
    use super::analytic_kernel_vectors;

    fn geometry(atoms: usize, bond: [f64; 3]) -> (Vec<f64>, Vec<f64>) {
        let d = atoms * 3;
        let shift = [2.5, -1.7, 0.9];
        let mut coeff = vec![0.0; 2 * d];
        for c in 0..3 {
            coeff[c] = shift[c];
            coeff[3 + c] = shift[c] + bond[c];
            if atoms == 3 {
                coeff[6 + c] = shift[c] + 2.0 * bond[c];
            }
            coeff[d + 3 + c] = 0.01 * bond[c];
        }
        let masses = if atoms == 2 {
            vec![2.0, 2.0, 2.0, 5.0, 5.0, 5.0]
        } else {
            vec![2.0, 2.0, 2.0, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0]
        };
        (coeff, masses)
    }

    #[test]
    fn a_linear_kernel_keeps_two_rotations_off_the_laboratory_axes() {
        let bonds = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.3, -0.7, 0.4]];
        for atoms in [2usize, 3] {
            let d = atoms * 3;
            let nmat = d * 5;
            for bond in bonds {
                let (coeff, masses) = geometry(atoms, bond);
                let n_remove = 1 + 5;
                let (vectors, rank) =
                    analytic_kernel_vectors(&coeff, 2, &masses, 1.0, 2, n_remove, None)
                        .expect("kernel");
                assert_eq!(rank, n_remove, "atoms {atoms} bond {bond:?}");
                let msum: f64 = (0..atoms).map(|a| masses[3 * a]).sum();
                let root_two = 2.0_f64.sqrt();
                let omega = [0.6, -1.1, 0.8];
                let mut rot_vec = vec![0.0; nmat];
                for k in 0..=1 {
                    let mut center = [0.0; 3];
                    for a in 0..atoms {
                        for c in 0..3 {
                            center[c] += masses[3 * a] * coeff[k * d + 3 * a + c] / msum;
                        }
                    }
                    let scale = if k == 0 { 1.0 } else { root_two.recip() };
                    let cos_offset = if k == 0 { 0 } else { d * (2 * k - 1) };
                    for a in 0..atoms {
                        let pos = [
                            coeff[k * d + 3 * a] - center[0],
                            coeff[k * d + 3 * a + 1] - center[1],
                            coeff[k * d + 3 * a + 2] - center[2],
                        ];
                        let cx = [
                            omega[1] * pos[2] - omega[2] * pos[1],
                            omega[2] * pos[0] - omega[0] * pos[2],
                            omega[0] * pos[1] - omega[1] * pos[0],
                        ];
                        for c in 0..3 {
                            rot_vec[cos_offset + 3 * a + c] =
                                scale * masses[3 * a + c].sqrt() * cx[c];
                        }
                    }
                }
                let mut proj = vec![0.0; nmat];
                for col in 0..rank {
                    let mut dot = 0.0;
                    for row in 0..nmat {
                        dot += vectors[row * rank + col] * rot_vec[row];
                    }
                    for row in 0..nmat {
                        proj[row] += dot * vectors[row * rank + col];
                    }
                }
                let err: f64 = rot_vec
                    .iter()
                    .zip(&proj)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    err < 1e-13,
                    "atoms {atoms} bond {bond:?}: rigid rotation not in kernel span (err={err})"
                );
            }
        }
    }
}

#[cfg(test)]
mod index_gate_tests {
    use crate::error::SiError;

    #[test]
    fn public_unbordered_hill_paths_refuse_zero_index() {
        let beta = 4.0;
        let nq = 64;
        let samples = vec![0.25; nq];
        for result in [
            super::hill_log_ratio(&samples, nq, 1, beta, 0, Some(8), false),
            super::hill_log_ratio_tol(
                &samples,
                nq,
                1,
                beta,
                0,
                Some(8),
                false,
                super::logdet_tolerance(),
            ),
        ] {
            match result {
                Err(SiError::Index {
                    expected: 1,
                    found: 0,
                    ..
                }) => {}
                Err(error) => panic!("zero-index Hill path returned {error}"),
                Ok(_) => panic!("zero-index Hill path was accepted"),
            }
        }
    }

    #[test]
    fn public_hill_paths_refuse_an_index_above_one() {
        let beta = 4.0;
        let nq = 64;
        let d = 3;
        let mut samples = vec![0.0; nq * d * d];
        for geometry in 0..nq {
            for axis in 0..d {
                samples[(geometry * d + axis) * d + axis] = -1.0;
            }
        }
        for result in [
            super::hill_log_ratio(&samples, nq, d, beta, 0, Some(8), false),
            super::hill_log_ratio_tol(
                &samples,
                nq,
                d,
                beta,
                0,
                Some(8),
                false,
                super::logdet_tolerance(),
            ),
        ] {
            match result {
                Err(SiError::Index {
                    expected: 1,
                    found: 3,
                    ..
                }) => {}
                Err(error) => panic!("index-three Hill path returned {error}"),
                Ok(_) => panic!("index-three Hill path was accepted"),
            }
        }
    }

    #[test]
    fn third_order_and_diagram_bound_match_naive_reference_real_and_complex() {
        let beta = 6.5;
        let nq = 64;
        for (d, asymmetric) in [(3usize, false), (3, true), (8, false), (8, true)] {
            let mut samples = vec![0.0; nq * d * d];
            for t in 0..nq {
                let theta = 2.0 * std::f64::consts::PI * (t as f64) / (nq as f64);
                let c1 = theta.cos();
                let c2 = (2.0 * theta).cos();
                let s1 = if asymmetric { theta.sin() } else { 0.0 };
                let s2 = if asymmetric { (2.0 * theta).sin() } else { 0.0 };
                for a in 0..d {
                    for b in a..d {
                        let base = if a == b {
                            1.2 + 0.35 * a as f64 + 0.4 * c1 + 0.15 * c2 + 0.25 * s1
                        } else {
                            let scale = 0.08 / (1.0 + (a + b) as f64);
                            scale * (c1 + 0.5 * c2 + 0.7 * s1 - 0.3 * s2)
                        };
                        samples[(t * d + a) * d + b] = base;
                        samples[(t * d + b) * d + a] = base;
                    }
                }
            }
            let hat = super::fft_axis0(&samples, nq, d).expect("fft");
            let mean_re: Vec<f64> = hat[..d * d].iter().map(|z| z.re).collect();
            let mean = super::sym_real(&mean_re, d);
            let (omega, rot) = crate::linalg::eigh(&mean, d).expect("eigh");
            let modes = 4usize;
            let nmax = 4usize;

            // Naive reference `third_order` directly from the definition.
            let nmax_i = nmax as i32;
            let jmax = (modes + modes).max(2 * nmax + 2) as i32;
            let span = (2 * nmax) as i32;
            let mut ut =
                vec![vec![rustfft::num_complex::Complex::new(0.0, 0.0); d * d]; 4 * nmax + 1];
            for n in -span..=span {
                if n == 0 {
                    continue;
                }
                let blk = super::blk_c(&hat, super::mod_index(n, nq), d);
                // Direct scalar R^T W R reference.
                let mut tmp = vec![rustfft::num_complex::Complex::new(0.0, 0.0); d * d];
                for k in 0..d {
                    for b in 0..d {
                        let mut s = rustfft::num_complex::Complex::new(0.0, 0.0);
                        for j in 0..d {
                            s += blk[k * d + j] * rot[j * d + b];
                        }
                        tmp[k * d + b] = s;
                    }
                }
                let mut out = vec![rustfft::num_complex::Complex::new(0.0, 0.0); d * d];
                for a in 0..d {
                    for b in 0..d {
                        let mut s = rustfft::num_complex::Complex::new(0.0, 0.0);
                        for k in 0..d {
                            s += rot[k * d + a] * tmp[k * d + b];
                        }
                        out[a * d + b] = s;
                    }
                }
                ut[(n + span) as usize] = out;
            }
            let nu = (2.0 * std::f64::consts::PI / beta).powi(2);
            let green = |j: i32, a: usize| -> f64 {
                let j2 = (j as f64) * (j as f64);
                let den = nu * j2 + omega[a];
                if den.abs() > crate::linalg::EPS * (nu * j2 + omega[a].abs()) {
                    1.0 / den
                } else {
                    0.0
                }
            };
            let mut naive_third = 0.0;
            for n in -nmax_i..=nmax_i {
                if n == 0 {
                    continue;
                }
                for m in -nmax_i..=nmax_i {
                    if m == 0 {
                        continue;
                    }
                    let p = -(n + m);
                    if p == 0 || p < -span || p > span {
                        continue;
                    }
                    let un = &ut[(n + span) as usize];
                    let um = &ut[(m + span) as usize];
                    let up = &ut[(p + span) as usize];
                    for j in -jmax..=jmax {
                        let jn = j - n;
                        let jp = jn - m;
                        if j.abs() > jmax
                            || jn.abs() > jmax
                            || jp.abs() > jmax
                            || j.abs().max(jn.abs()).max(jp.abs()) <= modes as i32
                        {
                            continue;
                        }
                        for a in 0..d {
                            for b in 0..d {
                                for c in 0..d {
                                    let prod = un[a * d + b] * um[b * d + c] * up[c * d + a];
                                    naive_third +=
                                        green(j, a) * green(jn, b) * green(jp, c) * prod.re;
                                }
                            }
                        }
                    }
                }
            }
            naive_third /= 3.0;

            let got_third = super::third_order(&hat, nq, &omega, &rot, beta, modes, nmax);
            let rel_third = (got_third - naive_third).abs() / naive_third.abs().max(1e-15);
            assert!(
                rel_third < 1e-12,
                "third_order mismatch (d={d}, asym={asymmetric}): got={got_third:.16e}, ref={naive_third:.16e}, rel={rel_third:.3e}"
            );

            // Naive reference `diagram_matsubara_bound`.
            let j_lo = 2 * modes as i32 + 1;
            let j_hi = 4 * modes as i32;
            let mut naive_bound = 0.0;
            for jabs in j_lo..=j_hi {
                for sign in [1i32, -1] {
                    let j = sign * jabs;
                    for n in -nmax_i..=nmax_i {
                        if n == 0 {
                            continue;
                        }
                        let jn = j - n;
                        for m in -nmax_i..=nmax_i {
                            if m == 0 {
                                continue;
                            }
                            let p = -(n + m);
                            if p == 0 || p < -span || p > span {
                                continue;
                            }
                            let jp = jn - m;
                            let un = &ut[(n + span) as usize];
                            let um = &ut[(m + span) as usize];
                            let up = &ut[(p + span) as usize];
                            let mut s_a = 0.0;
                            let mut s_b = 0.0;
                            for b in 0..d {
                                let gb2 = green(jn, b).powi(2);
                                for a in 0..d {
                                    s_a += green(j, a).powi(2) * un[a * d + b].norm_sqr() * gb2;
                                    s_b += um[b * d + a].norm_sqr();
                                }
                            }
                            let mut s_c = 0.0;
                            for c in 0..d {
                                let gc2 = green(jp, c).powi(2);
                                for a in 0..d {
                                    s_c += gc2 * up[a * d + c].norm_sqr();
                                }
                            }
                            naive_bound += s_a.sqrt() * s_b.sqrt() * s_c.sqrt();
                        }
                    }
                }
            }
            let got_bound =
                super::diagram_matsubara_bound(&hat, nq, &omega, &rot, beta, modes, nmax);
            let rel_bound = (got_bound - naive_bound).abs() / naive_bound.abs().max(1e-15);
            assert!(
                rel_bound < 1e-12,
                "diagram_matsubara_bound mismatch (d={d}, asym={asymmetric}): got={got_bound:.16e}, ref={naive_bound:.16e}, rel={rel_bound:.3e}"
            );
        }
    }
}

#[cfg(test)]
mod accepted_tail_charge {
    use super::*;

    /// One cosine at harmonic 12 sits on a positive curvature.
    /// `select_modes` accepts that cosine.
    /// The power tail sits under `1e-7` and the diagram is zero.
    /// The published ratio charges that tail and the rounding of the section.
    #[test]
    fn an_accepted_power_tail_is_charged_on_the_hill_ratio() {
        let nq = 128usize;
        let beta = 80.0;
        let mean = 4.0;
        let amp = 1.0e-4;
        let harmonic = 12usize;
        let mut samples = vec![mean; nq];
        for (t, sample) in samples.iter_mut().enumerate() {
            let angle = 2.0 * PI * (t as f64) / (nq as f64);
            *sample += amp * (harmonic as f64 * angle).cos();
        }
        let hat = fft_axis0(&samples, nq, 1).expect("fft");
        let omega = [hat[0].re];
        let rot = [1.0];
        let suffix = fourier_tail_suffix(&hat, nq, &omega, &rot, beta);
        let sel = select_modes(&hat, nq, &omega, &rot, beta, logdet_tolerance(), &suffix)
            .expect("cutoff");
        let diagram = sel.third_order.abs();
        let tails = sel.bound + sel.vertex_remainder + sel.matsubara_remainder;
        let budget = diagram + tails;
        assert!(
            sel.bound > 1.0e-8 && sel.bound < logdet_tolerance(),
            "power tail {} must sit under the cutoff tolerance",
            sel.bound
        );
        assert!(
            diagram + sel.vertex_remainder + sel.matsubara_remainder < 1.0e-12,
            "diagram {} vertex {} matsubara {}",
            sel.third_order,
            sel.vertex_remainder,
            sel.matsubara_remainder
        );
        let limit = LN_KAPPA_CERTIFICATION_BAR;
        let published = (limit - diagram) + diagram;
        let with_tail = (limit - diagram) + budget;
        assert!(
            published <= limit && with_tail > limit,
            "published {published} tail {with_tail} limit {limit}"
        );
        let ratio = hill_log_ratio_with_index::<0>(&samples, nq, 1, beta, 0, None, true)
            .expect("hill ratio");
        assert_eq!(ratio.modes, sel.modes);
        let explicit =
            hill_log_ratio_with_index::<0>(&samples, nq, 1, beta, 0, Some(sel.modes), true)
                .expect("explicit modes");
        // An explicit cutoff stores the power tail in `third_order`.
        // The log determinant adds the diagram, which is the coupling.
        let expected_gap = -0.5 * (ratio.coupling - explicit.coupling);
        let raw_gap = ratio.raw - explicit.raw;
        let scale = 1.0 + ratio.raw.abs() + explicit.raw.abs();
        assert!(
            (raw_gap - expected_gap).abs() <= 4.0 * f64::EPSILON * scale,
            "the log determinant must keep the diagram, raw gap {raw_gap} expected {expected_gap}"
        );
        let charged = (budget + ratio.rounding).copysign(sel.third_order);
        assert!(
            ratio.third_order.to_bits() == charged.to_bits(),
            "an accepted power tail must be charged, got Ok({})",
            ratio.third_order
        );
    }
}

#[cfg(test)]
mod soft_omitted_harmonic {
    use super::*;

    /// Harmonic 17 on a soft positive curvature.
    /// The massless tail sits under the cutoff tolerance.
    /// The soft `j = 0` bubble moves `raw` by more than `2.0004e-4`.
    #[test]
    fn a_soft_omitted_harmonic_is_not_a_certificate_under_the_bar() {
        let nq = 64usize;
        let beta = 1.0;
        let mean = 1.0e-4;
        let amp = 3.0211478628385816e-2;
        let harmonic = 17usize;
        let mut samples = vec![mean; nq];
        for (t, sample) in samples.iter_mut().enumerate() {
            let angle = 2.0 * PI * (t as f64) / (nq as f64);
            *sample += amp * (harmonic as f64 * angle).cos();
        }
        match hill_log_ratio_with_index::<0>(&samples, nq, 1, beta, 0, None, true) {
            Ok(ratio) => {
                let bar = ratio.third_order.abs();
                assert!(
                    bar >= 2.0004e-4,
                    "accepted m={} certified bar {} is under 2.0004e-4",
                    ratio.modes,
                    bar
                );
            }
            Err(err) => {
                let text = err.to_string();
                assert!(
                    text.contains("no Hill cutoff"),
                    "a soft omitted harmonic must refuse or charge the bubble, got {text}"
                );
            }
        }
    }
}

#[cfg(test)]
mod accepted_diagram_charge {
    use super::*;

    fn cosine_sum(nq: usize, mean: f64, terms: &[(usize, f64)]) -> Vec<f64> {
        let mut samples = vec![mean; nq];
        for (t, sample) in samples.iter_mut().enumerate() {
            let angle = 2.0 * PI * (t as f64) / (nq as f64);
            for &(harmonic, amp) in terms {
                *sample += amp * (harmonic as f64 * angle).cos();
            }
        }
        samples
    }

    /// Harmonic 1 and harmonic 2 on curvature 4.
    /// The diagram is negative and the Matsubara remainder is positive.
    /// `|third_order|` is the absolute sum with the rounding of the section,
    /// and that sum covers the raw move.
    #[test]
    fn a_negative_diagram_charges_the_absolute_sum() {
        let nq = 128usize;
        let beta = 80.0;
        let samples = cosine_sum(nq, 4.0, &[(1, 1.0e-3), (2, -1.0e-3)]);
        let hat = fft_axis0(&samples, nq, 1).expect("fft");
        let omega = [hat[0].re];
        let rot = [1.0];
        let suffix = fourier_tail_suffix(&hat, nq, &omega, &rot, beta);
        let sel = select_modes(&hat, nq, &omega, &rot, beta, logdet_tolerance(), &suffix)
            .expect("cutoff");
        let extended = third_order(&hat, nq, &omega, &rot, beta, sel.modes, nq / 2 - 2);
        let raw_move = 0.5 * (extended - sel.third_order).abs();
        let abs_sum =
            sel.bound + sel.third_order.abs() + sel.vertex_remainder + sel.matsubara_remainder;
        let signed =
            (sel.bound + sel.third_order + sel.vertex_remainder + sel.matsubara_remainder).abs();
        assert_eq!(sel.modes, 2, "accepted modes {}", sel.modes);
        assert!(
            sel.third_order < 0.0 && sel.matsubara_remainder > 0.0 && signed < raw_move,
            "diagram {} matsubara {} signed {} raw move {}",
            sel.third_order,
            sel.matsubara_remainder,
            signed,
            raw_move
        );
        let ratio = hill_log_ratio_with_index::<0>(&samples, nq, 1, beta, 0, None, true)
            .expect("hill ratio");
        let bar = ratio.third_order.abs();
        let abs_sum = abs_sum + ratio.rounding;
        assert!(
            bar.to_bits() == abs_sum.to_bits() && bar >= raw_move,
            "stored |third_order| {bar:.16e} must equal absolute sum {abs_sum:.16e} and cover raw move {raw_move:.16e}"
        );
    }

    /// Alternating `1/k^2` harmonics on curvature 1.
    /// The accepted cutoff has a nonzero diagram and both remainders.
    /// `|third_order|` equals the absolute sum of those four terms and the
    /// rounding of the section.
    #[test]
    fn an_accepted_cutoff_charges_the_diagram_and_both_remainders() {
        let nq = 128usize;
        let beta = 4.0;
        let scale = 1.0e-2;
        let terms: Vec<(usize, f64)> = (1..=8)
            .map(|k| {
                let amp = scale / (k as f64).powi(2);
                let signed = if k % 2 == 0 { -amp } else { amp };
                (k, signed)
            })
            .collect();
        let samples = cosine_sum(nq, 1.0, &terms);
        let hat = fft_axis0(&samples, nq, 1).expect("fft");
        let omega = [hat[0].re];
        let rot = [1.0];
        let suffix = fourier_tail_suffix(&hat, nq, &omega, &rot, beta);
        let sel = select_modes(&hat, nq, &omega, &rot, beta, logdet_tolerance(), &suffix)
            .expect("cutoff");
        let diagram = sel.third_order;
        let vertex = sel.vertex_remainder;
        let matsubara = sel.matsubara_remainder;
        assert!(
            diagram != 0.0 && vertex > 0.0 && matsubara > 0.0,
            "diagram {diagram:.16e} vertex {vertex:.16e} matsubara {matsubara:.16e}"
        );
        let abs_sum = sel.bound + diagram.abs() + vertex + matsubara;
        let ratio = hill_log_ratio_with_index::<0>(&samples, nq, 1, beta, 0, None, true)
            .expect("hill ratio");
        let bar = ratio.third_order.abs();
        let abs_sum = abs_sum + ratio.rounding;
        assert!(
            bar.to_bits() == abs_sum.to_bits(),
            "stored |third_order| {bar:.16e} must equal absolute sum {abs_sum:.16e} with diagram {diagram:.16e} vertex {vertex:.16e} matsubara {matsubara:.16e}"
        );
    }
}

#[cfg(test)]
fn axis_cosine(
    nq: usize,
    d: usize,
    diag: &[f64],
    harmonic: usize,
    axis: usize,
    amp: f64,
) -> Vec<f64> {
    let mut samples = vec![0.0; nq * d * d];
    for t in 0..nq {
        let block = t * d * d;
        for a in 0..d {
            samples[block + a * d + a] = diag[a];
        }
        let angle = 2.0 * PI * (t as f64) / (nq as f64);
        samples[block + axis * d + axis] += amp * (harmonic as f64 * angle).cos();
    }
    samples
}

#[cfg(test)]
mod negative_omitted_harmonic {
    use super::*;

    fn covers_or_refuses(samples: &[f64], nq: usize, d: usize, beta: f64, move_floor: f64) {
        match hill_log_ratio(samples, nq, d, beta, 0, None, true) {
            Ok(ratio) => {
                let bar = ratio.third_order.abs();
                assert!(
                    bar >= move_floor,
                    "accepted m={} certified bar {:.16e} is under the raw move {:.16e}",
                    ratio.modes,
                    bar,
                    move_floor
                );
            }
            Err(err) => {
                let text = err.to_string();
                assert!(
                    text.contains("no Hill cutoff"),
                    "a negative omitted harmonic must refuse or charge the move, got {text}"
                );
            }
        }
    }

    /// Harmonic 17 on curvature `-1e-4`.
    /// The massless tail sits under the cutoff tolerance.
    /// The absolute pair sum moves `raw` by more than `1.999566876209613e-4`.
    #[test]
    fn a_negative_omitted_harmonic_is_not_a_certificate_under_the_bar() {
        let nq = 64usize;
        let beta = 1.0;
        let amp = 3.0211478628385816e-2;
        let samples = super::axis_cosine(nq, 1, &[-1.0e-4], 17, 0, amp);
        covers_or_refuses(&samples, nq, 1, beta, 1.999566876209613e-4);
    }

    /// The same cosine on the negative axis beside eigenvalue `4`.
    /// The absolute pair sum prices that axis.
    /// The converged move stays above `1.9995669117633952e-4`.
    #[test]
    fn a_negative_axis_beside_a_positive_eigenvalue_is_not_a_certificate() {
        let nq = 64usize;
        let beta = 1.0;
        let amp = 3.0211478628385816e-2;
        let samples = super::axis_cosine(nq, 2, &[4.0, -1.0e-4], 17, 1, amp);
        covers_or_refuses(&samples, nq, 2, beta, 1.9995669117633952e-4);
    }
}

#[cfg(test)]
mod omitted_lag_and_soft_curvature {
    use super::*;

    fn certified_move_is_covered(
        samples: &[f64],
        nq: usize,
        d: usize,
        beta: f64,
        converged_modes: usize,
    ) {
        let limit = LN_KAPPA_CERTIFICATION_BAR;
        let converged = hill_log_ratio(samples, nq, d, beta, 0, Some(converged_modes), true)
            .expect("converged hill ratio");
        match hill_log_ratio(samples, nq, d, beta, 0, None, true) {
            Ok(ratio) => {
                let bar = ratio.third_order.abs();
                let raw_move = (ratio.raw - converged.raw).abs();
                assert!(
                    bar > limit || raw_move <= limit,
                    "accepted m={} bar {:.16e} certifies raw move {:.16e}",
                    ratio.modes,
                    bar,
                    raw_move
                );
            }
            Err(err) => {
                let text = err.to_string();
                assert!(
                    text.contains("no Hill cutoff"),
                    "a soft omitted harmonic must refuse or cover the raw move, got {text}"
                );
            }
        }
    }

    /// Harmonic 3 on the soft positive entry, beside a negative eigenvalue.
    /// The first omitted lag keeps the certified move under `1e-4`.
    #[test]
    fn the_first_omitted_lag_covers_the_certified_move() {
        let nq = 256usize;
        let beta = 1.0;
        let amp = 0.004918963253276957;
        let samples = super::axis_cosine(nq, 2, &[-0.5, 1.0e-4], 3, 1, amp);
        certified_move_is_covered(&samples, nq, 2, beta, 63);
    }

    /// Eigenvalues `-0.5`, `1e-4`, and `100`, cosine on the soft entry.
    /// The softest positive curvature keeps the certified move under `1e-4`.
    #[test]
    fn the_softest_positive_curvature_covers_the_certified_move() {
        let nq = 64usize;
        let beta = 1.0;
        let amp = 0.05496315783870798;
        let samples = super::axis_cosine(nq, 3, &[-0.5, 1.0e-4, 100.0], 3, 1, amp);
        certified_move_is_covered(&samples, nq, 3, beta, 15);
    }
}

#[cfg(test)]
mod fourier_tail_public {
    use super::*;

    /// Harmonic 17 on a soft positive curvature, with the cutoff passed in.
    /// `modes = 2` and `modes = 31` keep one raw move.
    /// The Fourier tail carries the harmonic at `modes = 2`.
    #[test]
    fn the_public_ratio_keeps_a_soft_harmonic_in_raw() {
        let nq = 128usize;
        let beta = 1.0;
        let mean = 1.0e-4;
        let amp = 3.0211478628385816e-2;
        let harmonic = 17usize;
        let mut samples = vec![mean; nq];
        for (t, sample) in samples.iter_mut().enumerate() {
            let angle = 2.0 * PI * (t as f64) / (nq as f64);
            *sample += amp * (harmonic as f64 * angle).cos();
        }
        let low = hill_log_ratio_with_index::<0>(&samples, nq, 1, beta, 0, Some(2), true)
            .expect("modes 2");
        let high = hill_log_ratio_with_index::<0>(&samples, nq, 1, beta, 0, Some(31), true)
            .expect("modes 31");
        let gap = (low.raw - high.raw).abs();
        assert!(
            gap < 1.0e-5,
            "modes 2 and modes 31 raw differ by {gap:.16e}"
        );
    }

    /// An explicit cutoff still has to charge the power tail it does not sum.
    #[test]
    fn an_explicit_cutoff_charges_the_omitted_tail() {
        let nq = 128usize;
        let beta = 1.0;
        let mean = 1.0e-4;
        let amp = 3.0211478628385816e-2;
        let harmonic = 17usize;
        let mut samples = vec![mean; nq];
        for (t, sample) in samples.iter_mut().enumerate() {
            let angle = 2.0 * PI * (t as f64) / (nq as f64);
            *sample += amp * (harmonic as f64 * angle).cos();
        }
        let modes = 2usize;
        let ratio = hill_log_ratio_with_index::<0>(&samples, nq, 1, beta, 0, Some(modes), true)
            .expect("modes 2");
        let hat = fft_axis0(&samples, nq, 1).expect("harmonics");
        let omega = [hat[0].re];
        let rot = [1.0];
        let suffix = fourier_tail_suffix(&hat, nq, &omega, &rot, beta);
        let scale = (beta / (2.0 * PI)).powi(4);
        let tail = suffix[modes];
        let massless = 0.5 * tail.power * scale * (2.0 / (3.0 * (modes as f64).powi(3)));
        let bound = massless.max(tail.bubble);
        assert!(bound > 0.0, "the harmonic has to leave a power tail");
        assert!(
            ratio.third_order.abs() >= bound,
            "bar {:.6e} leaves out the power tail {bound:.6e}",
            ratio.third_order.abs()
        );
    }

    /// Harmonic 17 on curvature `-1e-4`, with the cutoff passed in.
    /// The absolute pair charge keeps the Fourier tail past that harmonic.
    /// `modes = 2` and `modes = 31` keep one raw move.
    #[test]
    fn the_public_ratio_keeps_a_negative_harmonic_in_raw() {
        let nq = 128usize;
        let beta = 1.0;
        let amp = 3.0211478628385816e-2;
        for (d, diag, axis) in [
            (1usize, &[-1.0e-4][..], 0usize),
            (2, &[4.0, -1.0e-4][..], 1),
        ] {
            let samples = super::axis_cosine(nq, d, diag, 17, axis, amp);
            let low = hill_log_ratio(&samples, nq, d, beta, 0, Some(2), true).expect("modes 2");
            let high = hill_log_ratio(&samples, nq, d, beta, 0, Some(31), true).expect("modes 31");
            let gap = (low.raw - high.raw).abs();
            assert!(
                gap < 1.0e-5,
                "d {d}: modes 2 and modes 31 raw differ by {gap:.16e}"
            );
        }
    }
}

#[cfg(test)]
fn off_diagonal_cosine(nq: usize, diag: &[f64], harmonic: usize, amp: f64) -> Vec<f64> {
    let d = diag.len();
    let mut samples = vec![0.0; nq * d * d];
    for t in 0..nq {
        let block = t * d * d;
        for a in 0..d {
            samples[block + a * d + a] = diag[a];
        }
        let angle = 2.0 * PI * (t as f64) / (nq as f64);
        let wave = amp * (harmonic as f64 * angle).cos();
        samples[block + 1] += wave;
        samples[block + d] += wave;
    }
    samples
}

#[cfg(test)]
mod near_pole_shell {
    use super::*;

    /// Off diagonal harmonic 17 sits just outside the sine gate.
    /// The period is `0.2` and the converged move is `8.03137648888533e-8`.
    #[test]
    fn a_near_pole_shell_covers_the_converged_move() {
        let nq = 64usize;
        let beta = 0.2;
        let amp = 5.857903431155302e-11;
        let curvature = f64::from_bits(0xc11168be44cd9060);
        let samples = super::off_diagonal_cosine(nq, &[curvature, 1.0e-8], 17, amp);
        let move_floor = 8.03137648888533e-8;
        match hill_log_ratio_with_index::<5>(&samples, nq, 2, beta, 0, None, true) {
            Ok(ratio) => {
                let bar = ratio.third_order.abs();
                assert!(
                    bar >= move_floor,
                    "accepted m={} certified bar {:.16e} is under the raw move {:.16e}",
                    ratio.modes,
                    bar,
                    move_floor
                );
            }
            Err(err) => {
                let text = err.to_string();
                assert!(
                    text.contains(
                        "no Hill cutoff below the sample Nyquist index meets the tolerance"
                    ),
                    "a near pole shell must refuse or cover the move, got {text}"
                );
            }
        }
    }

    /// The window grows in place. It has to give the sum that a window of the
    /// final size gives in one pass, for either sign of the lag and either
    /// order of the curvatures.
    #[test]
    fn a_grown_window_is_the_pair_sum_of_its_final_size() {
        // The negative mean curvature of H + CH4 at 300 K, in units of `nu`.
        let nu = (2.0 * PI / 1052.58_f64).powi(2);
        let soft = -0.5069 * nu;
        for partner in [soft, 0.0015 * nu, 0.63 * nu, 5.8814 * nu] {
            for lag in [2i32, 17, 63] {
                let got = absolute_pair_direct(lag, soft, partner, nu).expect("pair sum");
                let term = |j: i64| {
                    let (a, b) = (j as f64, (j - i64::from(lag)) as f64);
                    1.0 / ((nu * a * a + soft) * (nu * b * b + partner)).abs()
                };
                let partial: f64 = (-20_000..=20_000).map(term).sum();
                assert!(
                    got >= partial * (1.0 - 1.0e-12) && got <= partial * (1.0 + 2.0e-9),
                    "lag {lag} partner {partner:e}: {got:.16e} against {partial:.16e}"
                );
                for mirrored in [
                    absolute_pair_direct(-lag, soft, partner, nu),
                    absolute_pair_direct(lag, partner, soft, nu),
                ] {
                    let mirrored = mirrored.expect("mirrored pair sum");
                    assert!(
                        (mirrored - got).abs() <= 1.0e-12 * got,
                        "lag {lag} partner {partner:e}: {mirrored:.16e} against {got:.16e}"
                    );
                }
            }
        }
    }

    /// One pair sum prices both orders of an off diagonal harmonic. The two
    /// orders carry different powers when the bin is not Hermitian.
    #[test]
    fn a_bin_charges_the_power_of_both_orders() {
        let nu = (2.0 * PI).powi(2);
        let omega = [-0.5069 * nu, 0.63 * nu];
        let bin = [0.0, 3.0, 2.0, 0.0].map(|re| Complex::new(re, 0.0));
        let got = harmonic_abs_charge(&bin, 2, &omega, &[true, false], 5, nu);
        let sum = |lag, a: usize, b: usize| {
            absolute_pair_sum(lag, omega[a], omega[b], nu).expect("pair sum")
        };
        let want =
            0.25 * (9.0 * (sum(5, 0, 1) + sum(-5, 0, 1)) + 4.0 * (sum(5, 1, 0) + sum(-5, 1, 0)));
        assert!(
            (got - want).abs() <= 1.0e-12 * want,
            "charge {got:.16e} against {want:.16e}"
        );
    }

    /// Lag 17 on `w = -1.1409262687706278e4` mixed with `-0.5`.
    /// The partial through `|j| <= 4000` is `4.2572643906374566e7`.
    #[test]
    fn a_mixed_near_pole_pair_sum_covers_its_partial() {
        let nu = (2.0 * PI).powi(2);
        let curvature = -1.1409262687706278e4;
        let got = absolute_pair_sum(17, curvature, -0.5, nu).expect("pair sum");
        let partial = 4.2572643906374566e7;
        assert!(
            got >= partial,
            "absolute pair sum {got:.16e} is under the partial {partial:.16e}"
        );
    }

    /// Exact square `w = -(2 π)^2 * 64` at `beta = 1`.
    /// A mutant maps the pole to zero.
    /// That mutant prices harmonic 17 by the massless integral.
    #[test]
    fn an_exact_matsubara_pole_refuses_the_cutoff() {
        let nq = 64usize;
        let beta = 1.0;
        let amp = 3.0211478628385816e-2;
        let curvature = -(2.0 * PI).powi(2) * 64.0;
        let samples = super::axis_cosine(nq, 1, &[curvature], 17, 0, amp);
        match hill_log_ratio_with_index::<5>(&samples, nq, 1, beta, 0, None, true) {
            Ok(ratio) => {
                let stored = ratio.third_order.abs();
                assert!(
                    stored > LN_KAPPA_CERTIFICATION_BAR,
                    "accepted m={} stores {:.16e}",
                    ratio.modes,
                    stored
                );
            }
            Err(err) => {
                let text = err.to_string();
                assert!(
                    text.contains(
                        "no Hill cutoff below the sample Nyquist index meets the tolerance"
                    ),
                    "a Matsubara pole must refuse the cutoff, got {text}"
                );
            }
        }
    }

    /// The literal is the exact product `(A/2)^2` times the mixed pair
    /// sum, with the stored `nu` taken as an exact real.
    /// The matrix rounds `(2 pi k / beta)^2` in f64.
    /// At `k = 17` that puts the LDL target `1.0066e-12` under the
    /// literal.
    /// Modes `24` and `31` on `nq = 128` land `9.49e-13` from it.
    /// Modes `48` and `63` on `nq = 256` land `1.063e-12` from it.
    /// Each cutoff pair is bit-identical.
    /// The two grids differ by one `2^-43` step of the raw move.
    /// So `1e-12` holds on `nq = 128` by half a step, and `nq = 256`
    /// uses `2e-12`.
    #[test]
    fn the_shell_literal_matches_two_raw_evaluations() {
        let beta = 0.2;
        let amp = 5.857903431155302e-11;
        let curvature = f64::from_bits(0xc11168be44cd9060);
        let literal = 8.03137648888533e-8_f64;
        let raw_of = |nq: usize, modes: usize, samples: &[f64]| -> f64 {
            let hat = super::fft_axis0(samples, nq, 2).expect("fft");
            let mut re = vec![0.0; hat.len()];
            let mut im = vec![0.0; hat.len()];
            for (i, z) in hat.iter().enumerate() {
                re[i] = z.re;
                im[i] = z.im;
            }
            let matrix = super::real_hill_matrix(&re, &im, nq, 2, beta, modes, 2 * modes);
            let nmat = 2 * (2 * modes + 1);
            let logdet = crate::linalg::ldl_logabs_inertia(&matrix, nmat, 0.0)
                .expect("logdet")
                .0;
            let mut free = 0.0;
            for k in 1..=modes {
                let nu2 = (2.0 * PI * k as f64 / beta).powi(2);
                free += 2.0 * nu2.ln();
            }
            free *= 2.0;
            -0.5 * (logdet - free) - 2.0 * beta.ln()
        };
        // Exact reals of the stored f64 constants, evaluated outside this crate:
        // (A/2)^2 * |sum_j g_neg(j) g_pos(j-17)| = 8.031375843855282e-8.
        // f64 rounds nu*17^2 before it cancels w.
        // That moves the product to 8.031275833236211e-8.
        // The LDL route targets that value.
        let exact = 8.031375843855282e-8_f64;
        let literal_gap = (literal - exact).abs();
        assert!(
            literal_gap <= 1.0e-14_f64,
            "literal {literal:.16e} misses exact P·|Σ| {exact:.16e}"
        );
        let cases: [(usize, usize, f64); 4] = [
            (128usize, 24usize, 1.0e-12_f64),
            (128usize, 31usize, 1.0e-12_f64),
            (256usize, 48usize, 2.0e-12_f64),
            (256usize, 63usize, 2.0e-12_f64),
        ];
        for (nq, modes, tol) in cases {
            let with = super::off_diagonal_cosine(nq, &[curvature, 1.0e-8], 17, amp);
            let flat = super::off_diagonal_cosine(nq, &[curvature, 1.0e-8], 17, 0.0);
            let raw_move = (raw_of(nq, modes, &with) - raw_of(nq, modes, &flat)).abs();
            let gap = (raw_move - literal).abs();
            assert!(
                gap <= tol,
                "modes {modes}: computed {raw_move:.16e} misses literal {literal:.16e} by {gap:.16e}"
            );
        }
    }
}

#[cfg(test)]
mod negative_product_restoration {
    use super::*;

    /// Harmonic 3 on curvature `-9` beside eigenvalue `4`.
    /// `√(9/ν)` sits below `0.5`, so the closed sum runs.
    /// The stored bar covers `|raw|` at modes 2 against modes 31.
    #[test]
    fn the_closed_restoration_covers_the_raw_move() {
        let nq = 128usize;
        let beta = 1.0;
        let amp = 0.02;
        let samples = super::axis_cosine(nq, 2, &[-9.0, 4.0], 3, 0, amp);
        let accepted = hill_log_ratio(&samples, nq, 2, beta, 0, None, true).expect("cutoff");
        let fine = hill_log_ratio(&samples, nq, 2, beta, 0, Some(31), true).expect("modes 31");
        assert_eq!(accepted.modes, 2, "accepted modes {}", accepted.modes);
        let raw_move = (accepted.raw - fine.raw).abs();
        let bar = accepted.third_order.abs();
        assert!(
            bar >= raw_move,
            "accepted m={} certified bar {:.16e} is under the raw move {:.16e}",
            accepted.modes,
            bar,
            raw_move
        );
    }
}

#[cfg(test)]
#[test]
fn fourier_vertex_soft_positive_survives_large_stiff_bin() {
    let nq = 128;
    let d = 2;
    let beta = 2.0 * PI;
    let omega = [16.0, 2.0_f64.powi(-45)];
    let rot = [1.0, 0.0, 0.0, 1.0];
    let mut hat = vec![Complex::new(0.0, 0.0); nq * d * d];
    for n in [1, nq - 1] {
        hat[n * d * d].re = 1.0;
    }
    for n in [17, nq - 17] {
        hat[n * d * d + 3].re = 2.0_f64.powi(-28);
    }
    let suffix = fourier_tail_suffix(&hat, nq, &omega, &rot, beta);
    let n = fourier_vertex_nmax(&suffix, nq, beta, LN_KAPPA_TARGET).expect("valid Fourier inputs");
    let omitted =
        coupling_logdet_tail(&hat, nq, &omega, &rot, beta, 2, None, None, LN_KAPPA_TARGET)
            .expect("valid auto coupling");
    let forced = coupling_logdet_tail(
        &hat,
        nq,
        &omega,
        &rot,
        beta,
        2,
        Some(17),
        None,
        LN_KAPPA_TARGET,
    )
    .expect("valid reference coupling");
    let raw_gap = (omitted - forced).abs() * 0.5;
    eprintln!("vertex cutoff = {n}; raw coupling error = {raw_gap:.17e}");
    assert!(n >= 17 && raw_gap <= LN_KAPPA_TARGET);
}

#[cfg(test)]
#[test]
fn fourier_vertex_does_not_price_lag_17_as_lag_2() {
    let nq = 128;
    let beta = 2.0 * PI;
    let omega = [16.0, 2.0_f64.powi(-45)];
    let rot = [1.0, 0.0, 0.0, 1.0];
    let mut hat = vec![Complex::new(0.0, 0.0); nq * 4];
    for n in [1, nq - 1] {
        hat[n * 4].re = 2.0_f64.powi(-10);
    }
    for n in [17, nq - 17] {
        hat[n * 4 + 3].re = 2.0_f64.powi(-31);
    }
    let power = 2.0_f64.powi(-62);
    assert!(omitted_bubble_bound(power, 2, beta, omega[1]) > LN_KAPPA_TARGET);
    assert!(omitted_bubble_bound(power, 17, beta, omega[1]) < LN_KAPPA_TARGET);
    let suffix = fourier_tail_suffix(&hat, nq, &omega, &rot, beta);
    let n = fourier_vertex_nmax(&suffix, nq, beta, LN_KAPPA_TARGET).expect("valid Fourier inputs");
    let short = coupling_logdet_tail(
        &hat,
        nq,
        &omega,
        &rot,
        beta,
        2,
        Some(n),
        None,
        LN_KAPPA_TARGET,
    )
    .expect("valid short coupling");
    let long = coupling_logdet_tail(
        &hat,
        nq,
        &omega,
        &rot,
        beta,
        2,
        Some(17),
        None,
        LN_KAPPA_TARGET,
    )
    .expect("valid long coupling");
    let raw_gap = (short - long).abs() * 0.5;
    eprintln!("lag-weighted vertex cutoff = {n}; raw coupling error = {raw_gap:.17e}");
    assert!(n == 1 && raw_gap > 0.0 && raw_gap <= LN_KAPPA_TARGET);
}

#[cfg(test)]
mod coalescing_and_translation_tail_tests {
    use super::*;

    #[test]
    fn coalescing_neg_neg_pair_sum_matches_high_precision_reference() {
        // Stressed coalescing fixture: n=1, u=-0.0625 (a=0.25), v=-0.5624999999999999 (b≈0.75).
        let u = -0.0625_f64;
        let v = -0.5624999999999999_f64;
        let reference = -37.48905228233532_f64;
        for n in [1, -1] {
            let got = dimensionless_pair(n, u, v).expect("removable coincidence is finite");
            let rel = (got - reference).abs() / reference.abs();
            assert!(rel < 1.0e-12, "n={n}: got {got:.17e}, rel {rel:.3e}");
        }
        // Exact removable coincidences: a + b = n and a - b = n (neither integer).
        let exact_sum = dimensionless_pair(1, -0.0625, -0.5625).expect("a+b=1");
        assert!((exact_sum - reference).abs() / reference.abs() < 1.0e-12);
        let equal_half = dimensionless_pair(1, -0.25, -0.25).expect("a=b=0.5, n=1");
        // For a=b=0.5, n=1: S = (-1)^1 * pi^2 / (2*0.25*1*1) * [1*1/(1+1) + 0] = -pi^2.
        assert!(
            (equal_half - (-PI * PI)).abs() < 1.0e-13,
            "equal_half={equal_half:.17e}"
        );
        // True integer Matsubara pole still returns None.
        assert!(dimensionless_pair(1, -1.0, -0.25).is_none());
        assert!(dimensionless_pair(2, -0.25, -4.0).is_none());
    }

    #[test]
    fn subtraction_free_laurent_exterior_avoids_large_m_cancellation() {
        let beta = 2.0 * PI; // nu = 1
        let omega = [-0.0625_f64, -0.5624999999999999_f64];
        // At M = 131072, exact exterior is ~2.9597149e-16 (not ~8.66e-15 from full - interior).
        let ext = exterior_matrix_closed(1, &omega, beta, 131_072, &mut ZetaTable::default())
            .expect("exterior");
        let got = ext[1]; // (a=0, b=1)
        let j = 131_073.0_f64;
        // Leading term 2 * zeta(4, J) ≈ 2 / (3 * J^3) = 2.9597e-16.
        let leading = 2.0 / (3.0 * j.powi(3));
        let rel = (got - leading).abs() / leading;
        assert!(
            rel < 1.0e-4,
            "M=131072 exterior {got:.16e} drifted from leading {leading:.16e}"
        );
        // Direct verification at M = 8 against long sum.
        let ext8 = exterior_matrix_closed(1, &omega, beta, 8, &mut ZetaTable::default())
            .expect("M=8 exterior");
        let mut direct = 0.0;
        for jj in 9..=100_000 {
            let jf = jj as f64;
            direct += 1.0 / ((jf * jf + omega[0]) * ((jf - 1.0).powi(2) + omega[1]))
                + 1.0 / ((jf * jf + omega[1]) * ((jf - 1.0).powi(2) + omega[0]));
        }
        let rel8 = (ext8[1] - direct).abs() / direct;
        assert!(
            rel8 < 1.0e-11,
            "M=8 exterior {got:.16e} vs direct {direct:.16e} rel {rel8:.3e}",
            got = ext8[1]
        );
    }

    /// A pair that needs fewer terms than an earlier one at the same start
    /// takes a prefix of the table, not all of it.
    #[test]
    fn a_shared_zeta_table_gives_the_sums_of_a_fresh_one() {
        let beta = 2.0 * PI;
        let omega = [-0.5069, 0.0015, 0.63, 5.8814, 54.0];
        let mut shared = ZetaTable::default();
        for n in (1..=17).rev() {
            let fresh = exterior_matrix_closed(n, &omega, beta, 8, &mut ZetaTable::default());
            let fresh = fresh.expect("exterior");
            let reused = exterior_matrix_closed(n, &omega, beta, 8, &mut shared).expect("exterior");
            assert_eq!(reused, fresh, "lag {n}");
            let mirrored =
                exterior_matrix_closed(-n, &omega, beta, 8, &mut shared).expect("exterior");
            for (left, right) in mirrored.iter().zip(&fresh) {
                assert!(
                    (left - right).abs() <= 1.0e-12 * right.abs(),
                    "lag {n}: {left:.16e} against {right:.16e}"
                );
            }
        }
        assert_eq!(shared.first(9, 40).len(), 40);
        assert_eq!(shared.first(9, 3).len(), 3);
    }

    #[test]
    fn scaled_hurwitz_zeta_matches_direct_sum() {
        for &(s, j) in &[(4u32, 9.0_f64), (7, 15.0), (16, 12.0), (4, 131_073.0)] {
            let got = scaled_hurwitz_zeta(s, j);
            if j < 100.0 {
                let mut direct = 0.0;
                for m in 0..50_000 {
                    direct += (j / (j + m as f64)).powi(s as i32);
                }
                let tail = (j / (j + 50_000.0)).powi(s as i32) * (j + 50_000.0) / ((s - 1) as f64);
                let ref_val = direct + tail;
                let rel = (got - ref_val).abs() / ref_val;
                assert!(
                    rel < 1.0e-13,
                    "s={s} j={j}: got {got:.16e} ref {ref_val:.16e} rel {rel:.3e}"
                );
            } else {
                // Asymptotic check: J^4 zeta(4, J) = J/3 + 1/2 + 1/(3 J) - ...
                let asym = j / 3.0 + 0.5 + 1.0 / (3.0 * j);
                let rel = (got - asym).abs() / asym;
                assert!(
                    rel < 1.0e-12,
                    "s={s} j={j}: got {got:.16e} asym {asym:.16e}"
                );
            }
        }
    }

    /// Build a 3-atom nonlinear translation-invariant mass-weighted Hessian
    /// orbit with one unstable internal vibrational mode strictly orthogonal to
    /// all six rigid modes (3 translations + 3 rotations), positive rotational
    /// curvatures (as off-stationary Ward identities produce), exact zero
    /// translation channels, plus optional translation-channel perturbation.
    fn triatomic_orbit_fixture(
        nq: usize,
        trans_noise: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, usize, f64) {
        let masses = vec![12.0, 12.0, 12.0, 1.0, 1.0, 1.0, 16.0, 16.0, 16.0];
        let d = 9usize;
        let k_count = 3usize;
        let beta = 6.0;
        // Nonlinear 3-atom cosine orbit coeff (k_count x d) in Cartesian coordinates.
        let coeff = vec![
            // k = 0 (mean geometry)
            0.0, 0.0, 0.0, 1.1, 0.8, 0.0, -1.2, 0.3, 0.5,
            // k = 1 (internal motion, zero COM drift)
            0.01, -0.005, 0.0, -0.12, 0.06, 0.0, 0.0, 0.0, 0.0, // k = 2
            -0.002, 0.001, 0.0, 0.024, -0.012, 0.0, 0.0, 0.0, 0.0,
        ];
        // Orthonormal mass-weighted translation basis T (3 vectors in R^9).
        let nat = 3usize;
        let mt: f64 = masses.iter().step_by(3).sum();
        let mut t_vecs = [[0.0; 9]; 3];
        for axis in 0..3 {
            for a in 0..nat {
                t_vecs[axis][3 * a + axis] = (masses[3 * a] / mt).sqrt();
            }
        }
        // Orthonormal 6D rigid basis U (translations + rotations) and 3D internal
        // vibrational complement Q at the mean geometry.
        let zero_grad = vec![0.0; d];
        let basis = crate::ward::ward_rigid_basis(&coeff[..d], &zero_grad, &masses, true)
            .expect("triatomic rigid basis");
        assert_eq!(basis.rank, 6);
        let n_int = d - basis.rank;
        // Orthogonal projector onto the 3D rotational subspace U U^T - T T^T.
        let mut rot_proj = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut uu = 0.0;
                for c in 0..basis.rank {
                    uu += basis.u[i * basis.rank + c] * basis.u[j * basis.rank + c];
                }
                let mut tt = 0.0;
                for axis in 0..3 {
                    tt += t_vecs[axis][i] * t_vecs[axis][j];
                }
                rot_proj[i * d + j] = uu - tt;
            }
        }
        let (r_vals, r_vecs) = linalg::eigh(&rot_proj, d).expect("rot_proj eigh");
        let rot_cols: Vec<usize> = r_vals
            .iter()
            .enumerate()
            .filter(|(_, &v)| v > 0.5)
            .map(|(idx, _)| idx)
            .collect();
        assert_eq!(rot_cols.len(), 3);

        // One genuinely unstable internal vibrational mode (-0.35), two stable
        // internal vibrations (1.8, 3.1), and three positive off-stationary
        // rotational curvatures (0.5, 0.9, 1.3); translations stay identically 0.
        let int_eigs = [-0.35_f64, 1.8, 3.1];
        let rot_eigs = [0.5_f64, 0.9, 1.3];
        let mut w_samples = vec![0.0; nq * d * d];
        for node in 0..nq {
            let theta = 2.0 * PI * (node as f64) / (nq as f64);
            let mut w = vec![0.0; d * d];
            for (m_idx, &base_lam) in int_eigs.iter().enumerate().take(n_int) {
                let lam = base_lam + 0.08 * ((m_idx as f64 + 1.0) * theta).cos();
                for r in 0..d {
                    let qr = basis.q[r * n_int + m_idx];
                    for c in 0..d {
                        w[r * d + c] += lam * qr * basis.q[c * n_int + m_idx];
                    }
                }
            }
            for (r_idx, &col) in rot_cols.iter().enumerate() {
                let lam = rot_eigs[r_idx] + 0.05 * ((r_idx as f64 + 1.0) * theta).cos();
                for r in 0..d {
                    let ur = r_vecs[r * d + col];
                    for c in 0..d {
                        w[r * d + c] += lam * ur * r_vecs[c * d + col];
                    }
                }
            }
            if trans_noise != 0.0 {
                for axis in 0..3 {
                    let shift = trans_noise * (1.0 + 0.3 * theta.cos()) * (axis as f64 + 1.0);
                    for r in 0..d {
                        for c in 0..d {
                            w[r * d + c] += shift * t_vecs[axis][r] * t_vecs[axis][c];
                        }
                    }
                }
            }
            w_samples[node * d * d..(node + 1) * d * d].copy_from_slice(&w);
        }
        (w_samples, coeff, masses, k_count, beta)
    }

    /// The translations of a free molecule are null vectors of every sampled
    /// Hessian. Their measured curvature is rounding noise of either sign, and
    /// a curvature at zero puts an infinite price on every omitted harmonic
    /// that couples to it. The cutoff and the sums past it have to be those of
    /// the six other channels on their own, in any orthonormal basis, and the
    /// charge of that cutoff has to cover the longest section of the grid. The
    /// section itself keeps the translations, so its rounding is its own.
    #[test]
    fn the_cutoff_of_a_free_molecule_does_not_see_its_translations() {
        let (nq, d, inner) = (128, 9, 6);
        let (clean, _, masses, _, beta) = triatomic_orbit_fixture(nq, 0.0);
        let total: f64 = masses.iter().step_by(3).sum();
        let mut complement = vec![0.0; d * d];
        for i in 0..d {
            complement[i * d + i] = 1.0;
            for j in (i % 3..d).step_by(3) {
                complement[i * d + j] -= (masses[i] * masses[j]).sqrt() / total;
            }
        }
        let (values, vectors) = linalg::eigh(&complement, d).expect("projector");
        let kept: Vec<usize> = (0..d).filter(|&c| values[c] > 0.5).collect();
        assert_eq!(kept.len(), inner);
        let mut samples = vec![0.0; nq * inner * inner];
        for (node, w) in clean.chunks_exact(d * d).enumerate() {
            for (a, &column_a) in kept.iter().enumerate() {
                for (b, &column_b) in kept.iter().enumerate() {
                    samples[(node * inner + a) * inner + b] = (0..d * d)
                        .map(|at| {
                            let (i, j) = (at / d, at % d);
                            vectors[i * d + column_a] * w[at] * vectors[j * d + column_b]
                        })
                        .sum();
                }
            }
        }
        let alone = |modes: Option<usize>| {
            hill_log_ratio(&samples, nq, inner, beta, 0, modes, true).expect("six channels")
        };
        let (short, long) = (alone(None), alone(Some(nq / 4 - 1)));
        assert!(short.modes < long.modes, "{}", short.modes);
        let moved = (short.log_ratio - long.log_ratio).abs();
        let charged = short.third_order.abs() + long.third_order.abs();
        assert!(
            moved <= charged + 1.0e-12,
            "{} modes moved by {moved:e} against {charged:e}",
            short.modes
        );

        // Each channel carries one harmonic `h`. Three of `±h` never add up to
        // zero, so the third-order diagram of the channels vanishes. What is
        // computed is rounding of either sign, which is also the sign of the
        // charge: only its magnitude can be compared.
        let hat = fft_axis0(&samples, nq, inner).expect("harmonics");
        let mean: Vec<f64> = blk_c(&hat, 0, inner).iter().map(|z| z.re).collect();
        let (omega, rot) = linalg::eigh(&sym_real(&mean, inner), inner).expect("mean curvatures");
        let (_, shell, _) = vertex_shell(&hat, nq, inner);
        let diagram = third_order(&hat, nq, &omega, &rot, beta, short.modes, shell);
        assert!(
            diagram.abs() <= f64::EPSILON * short.coupling.abs(),
            "diagram {diagram:e} beside the pair sum {:e}",
            short.coupling
        );

        for noise in [0.0, 1.0e-17, -1.0e-17] {
            let (w, coeff, masses, k_count, beta) = triatomic_orbit_fixture(nq, noise);
            let free =
                hill_log_ratio_bordered(&w, nq, d, beta, &coeff, k_count, &masses, 7, None, true)
                    .expect("a cutoff below the Nyquist index");
            assert_eq!(free.modes, short.modes, "noise {noise}");
            for (name, got, want) in [
                ("tail", free.tail, short.tail),
                ("coupling", free.coupling, short.coupling),
                (
                    "charge of the cutoff",
                    free.third_order.abs() - free.rounding,
                    short.third_order.abs() - short.rounding,
                ),
            ] {
                assert!(
                    (got - want).abs() <= 1.0e-12,
                    "{name} at noise {noise}: {got:e} against {want:e}"
                );
            }
        }
    }

    /// A curvature at a Matsubara pole prices every omitted harmonic at
    /// infinity. A finer grid only adds harmonics that carry rounding noise,
    /// so the refusal must not ask for one.
    #[test]
    fn a_pole_is_not_reported_as_a_coarse_grid() {
        let beta = 1.0;
        let curvature = -(2.0 * PI).powi(2) * 64.0;
        for nq in [64usize, 256, 1024] {
            let samples = super::axis_cosine(nq, 1, &[curvature], 17, 0, 3.0e-2);
            let refusal = hill_log_ratio_with_index::<5>(&samples, nq, 1, beta, 0, None, true)
                .expect_err("an exact pole has no finite price");
            assert!(matches!(refusal, SiError::Runtime(_)), "{nq}: {refusal:?}");
        }
        // A smooth curvature that the grid does not resolve still asks for more
        // nodes.
        let samples = super::axis_cosine(64, 1, &[30.0], 17, 0, 10.0);
        let refusal = hill_log_ratio_with_index::<0>(&samples, 64, 1, beta, 0, None, true)
            .expect_err("harmonic 17 lies past the longest section of 64 nodes");
        assert!(matches!(refusal, SiError::Coarse(_)), "{refusal:?}");
    }

    /// A curvature at a Matsubara pole has no finite ratio.
    #[test]
    fn a_matsubara_pole_does_not_return_an_infinite_ratio() {
        let beta = 2.0 * PI;
        let d = 3usize;
        let nq = 32usize;
        let curvatures = [-1.0, 0.8, 5.0];
        let mut samples = vec![0.0; nq * d * d];
        for node in 0..nq {
            for (axis, curvature) in curvatures.iter().enumerate() {
                samples[node * d * d + axis * d + axis] = *curvature;
            }
        }
        // Both parities of mode 1 are exact zeros of the section. Removing
        // them leaves a finite determinant, and `sinh_tail` still prices the
        // mean curvature -1 at infinity.
        let ratio = hill_log_ratio_with_index::<1>(&samples, nq, d, beta, 2, Some(4), false);
        let text = ratio
            .expect_err("a pole must not come back as a ratio")
            .to_string();
        assert!(
            text.contains("not finite"),
            "the refusal must name the non-finite ratio: {text}"
        );
        // A phase border removes only one parity. The other zero stays in
        // the section, inside its own backward error.
        let mut coeff = vec![0.0; 2 * d];
        coeff[d] = 1.0;
        let masses = [1.0; 3];
        match hill_log_ratio_bordered(&samples, nq, d, beta, &coeff, 2, &masses, 1, Some(4), false)
        {
            Err(SiError::UnresolvedMorse { smallest_abs, .. }) => {
                assert_eq!(smallest_abs, 0.0);
            }
            other => panic!("the remaining zero must be refused, got {other:?}"),
        }
    }

    /// A harmonic tail whose index is not the one asked for is a refusal.
    #[test]
    fn a_harmonic_tail_refuses_an_unexpected_index() {
        let nq = 64usize;
        let beta = 2.0 * PI;
        let mut samples = vec![0.0; nq];
        for (node, sample) in samples.iter_mut().enumerate() {
            let theta = 2.0 * PI * node as f64 / nq as f64;
            *sample = 1.0 + 0.2 * theta.cos();
        }
        let coeff = [0.0];
        let masses = [1.0];
        let orbit = HillOrbit {
            coeff: &coeff,
            k_count: 1,
            masses: &masses,
            beta,
            n_remove: 0,
        };
        // Two modes sit under the exterior cutoff of this oscillation, and
        // every curvature is positive, so the kept count is zero.
        let found = hill_log_ratio_harmonic_tail(&samples, nq, &orbit, 2, None)
            .expect("positive curvature")
            .n_negative_kept;
        assert_eq!(found, 0);
        let ratio = hill_log_ratio_harmonic_tail(&samples, nq, &orbit, 2, Some(1));
        match ratio {
            Err(SiError::Index {
                expected: 1,
                found: 0,
                ..
            }) => {}
            other => panic!("index 0 must be refused, got {other:?}"),
        }
    }

    /// The log tail through `a^6` leaves an `a^8` term. The allowance is the
    /// next power, computed here, not a fixed tolerance.
    #[test]
    fn the_log_tail_keeps_the_eighth_power() {
        let beta = 2.0 * PI;
        for (modes, a) in [(1000usize, 490.0), (100usize, 49.0)] {
            let omega2 = a * a;
            let got = sinh_tail_stable(omega2, beta, modes).expect("tail");
            let arg = 0.5 * beta * a;
            let full = crate::spectral::log_two_sinh(arg).expect("log sinh")
                - std::f64::consts::LN_2
                - arg.ln();
            let mut partial = 0.0;
            for k in 1..=modes {
                let nu = 2.0 * PI * k as f64 / beta;
                let nu2 = nu * nu;
                partial += (nu2 + omega2).ln() - nu2.ln();
            }
            let closed = 2.0 * (full - partial);
            let err = (got - closed).abs();
            let extension = f64::EPSILON.powf(-1.0 / 6.0).ceil() as usize;
            let k_cut = modes * 8 + extension;
            let u = k_cut as f64 + 0.5;
            let s10 = 1.0 / (9.0 * u.powi(9));
            let next = 2.0 * (a.powi(10) / 5.0) * s10;
            assert!(
                err <= next,
                "M={modes} a={a}: err {err:e} above the next term {next:e}"
            );
        }
    }

    /// An audit that keeps a translation says so, and names the explicit cutoff.
    #[test]
    fn an_audit_of_a_free_molecule_names_the_explicit_cutoff() {
        let nq = 64usize;
        let d = 9usize;
        let (samples, _, _, _, beta) = triatomic_orbit_fixture(nq, 0.0);
        let low = hill_low_rank_audit(&samples, nq, d, beta, None);
        let matrix = hill_matrix_audit(&samples, nq, d, beta, 0, None, false);
        for refusal in [low.err(), matrix.err()] {
            let text = refusal.expect("translations stay in the audit").to_string();
            assert!(
                text.contains("explicit cutoff"),
                "the refusal must name the cutoff: {text}"
            );
        }
    }

    #[test]
    fn translation_tail_matches_clean_bordered_and_eliminates_translation_noise() {
        let nq = 64;
        let d = 9;
        let (w_clean, coeff, masses, k_count, beta) = triatomic_orbit_fixture(nq, 0.0);
        let (w_noisy, _, _, _, _) = triatomic_orbit_fixture(nq, 1.0e-17);
        let red_clean = hill_log_ratio_bordered_translation_tail(
            &w_clean,
            nq,
            d,
            beta,
            &coeff,
            k_count,
            &masses,
            7,
            Some(8),
            true,
        )
        .expect("clean reduced");
        // The same sums over all nine channels, translations included.
        let hat = fft_axis0(&w_clean, nq, d).expect("harmonics");
        let mean: Vec<f64> = blk_c(&hat, 0, d).iter().map(|z| z.re).collect();
        let (omega, rot) = linalg::eigh(&sym_real(&mean, d), d).expect("mean curvatures");
        let tail: f64 = omega.iter().map(|&om| sinh_tail(om, beta, 8)).sum();
        let (_, shell, _) = vertex_shell(&hat, nq, d);
        let every_lag = Some(nq / 2 - 1);
        let coupling = coupling_logdet_tail(
            &hat,
            nq,
            &omega,
            &rot,
            beta,
            8,
            every_lag,
            None,
            logdet_tolerance(),
        )
        .expect("pair sums")
            + third_order(&hat, nq, &omega, &rot, beta, 8, shell);
        assert!(
            (red_clean.tail - tail).abs() < 1.0e-12,
            "tail {} against {tail}",
            red_clean.tail
        );
        assert!(
            (red_clean.coupling - coupling).abs() < 1.0e-12,
            "coupling {} against {coupling}",
            red_clean.coupling
        );
        // Check 3 exact zeros sorted back into mean_eigenvalues.
        assert_eq!(red_clean.mean_eigenvalues.len(), d);
        let zero_count = red_clean
            .mean_eigenvalues
            .iter()
            .filter(|&&v| v == 0.0)
            .count();
        assert_eq!(zero_count, 3);
        assert!(red_clean.mean_eigenvalues.windows(2).all(|w| w[0] <= w[1]));

        let red_noisy = hill_log_ratio_bordered_translation_tail(
            &w_noisy,
            nq,
            d,
            beta,
            &coeff,
            k_count,
            &masses,
            7,
            Some(8),
            true,
        )
        .expect("noisy reduced");
        // A shift inside the rounding level leaves the tail and the coupling.
        assert!((red_clean.tail - red_noisy.tail).abs() < 1.0e-14);
        assert!((red_clean.coupling - red_noisy.coupling).abs() < 1.0e-14);
        // A translation that the Hessian actually feels is a physical channel.
        for noise in [1.0e-8, 0.01, 0.5, 5.0] {
            let (w_broken, _, _, _, _) = triatomic_orbit_fixture(nq, noise);
            let refused = hill_log_ratio_bordered_translation_tail(
                &w_broken,
                nq,
                d,
                beta,
                &coeff,
                k_count,
                &masses,
                7,
                Some(8),
                true,
            );
            assert!(
                refused.is_err(),
                "translation noise {noise} was accepted: {refused:?}"
            );
        }

        // Refusals: n_remove <= 1 or invalid masses.
        assert!(hill_log_ratio_bordered_translation_tail(
            &w_clean,
            nq,
            d,
            beta,
            &coeff,
            k_count,
            &masses,
            1,
            Some(8),
            true
        )
        .is_err());
        let mut bad_masses = masses.clone();
        bad_masses[1] = 2.0;
        assert!(hill_log_ratio_bordered_translation_tail(
            &w_clean,
            nq,
            d,
            beta,
            &coeff,
            k_count,
            &bad_masses,
            7,
            Some(8),
            true
        )
        .is_err());
    }

    #[test]
    fn signed_bordered_core_perturbation_bounds_observed_variation() {
        let nq = 64;
        let d = 9;
        let (w_base, coeff, masses, k_count, beta) = triatomic_orbit_fixture(nq, 0.0);
        let mut w_pert = w_base.clone();
        // Small symmetric perturbation inside the projected space.
        for node in 0..nq {
            let theta = 2.0 * PI * (node as f64) / (nq as f64);
            let eps = 1.0e-4 * (1.0 + 0.5 * (2.0 * theta).cos());
            for i in 0..d {
                w_pert[node * d * d + i * d + i] += eps;
            }
        }
        let bnd = hill_bordered_core_perturbation_bound(
            &w_base, &w_pert, nq, d, beta, &coeff, k_count, &masses, 7, 8,
        )
        .expect("certified perturbation");
        assert_eq!(bnd.negative_modes, 1);
        assert!(bnd.finite_norm_upper < 1.0);
        let gap = (bnd.finite_observed - bnd.finite_first_order).abs();
        assert!(
            gap <= bnd.finite_remainder_bound + 1.0e-13,
            "gap {gap:.3e} exceeded bound {:.3e}",
            bnd.finite_remainder_bound
        );

        // A massive perturbation breaks the rho < 1 inertia certificate and must refuse.
        let w_huge: Vec<f64> = w_base.iter().map(|v| v + 100.0).collect();
        assert!(hill_bordered_core_perturbation_bound(
            &w_base, &w_huge, nq, d, beta, &coeff, k_count, &masses, 7, 8
        )
        .is_err());
    }

    /// Three atoms joined by springs. `field` couples the first atom to a
    /// fixed point. With a `step`, products are differences of the forces.
    struct Springs {
        field: f64,
        step: Option<f64>,
    }

    impl Springs {
        const PAIRS: [(usize, usize, f64, f64); 3] =
            [(0, 1, 1.4, 1.3), (0, 2, 2.1, 1.2), (1, 2, 0.8, 2.3)];

        fn forces(&self, x: &[f64]) -> (f64, Vec<f64>) {
            let mut energy = 0.5 * self.field * x[0] * x[0];
            let mut gradient = vec![0.0; 9];
            gradient[0] = self.field * x[0];
            for (a, b, stiffness, length) in Self::PAIRS {
                let r: Vec<f64> = (0..3).map(|c| x[3 * a + c] - x[3 * b + c]).collect();
                let distance = r.iter().map(|v| v * v).sum::<f64>().sqrt();
                let stretch = distance - length;
                energy += 0.5 * stiffness * stretch * stretch;
                for c in 0..3 {
                    let pull = stiffness * stretch * r[c] / distance;
                    gradient[3 * a + c] += pull;
                    gradient[3 * b + c] -= pull;
                }
            }
            (energy, gradient)
        }
    }

    impl crate::pes::Pes for Springs {
        fn evaluate(
            &mut self,
            xs: &[f64],
            _n_geom: usize,
            n_dof: usize,
            deriv: u8,
        ) -> crate::pes::PesDeriv {
            let rows: Vec<_> = xs.chunks_exact(n_dof).map(|x| self.forces(x)).collect();
            crate::pes::PesDeriv {
                energy: rows.iter().map(|row| row.0).collect(),
                gradient: (deriv >= 1).then(|| rows.iter().flat_map(|row| row.1.clone()).collect()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            if let Some(step) = self.step {
                let at = |sign: f64| {
                    let point: Vec<f64> =
                        x.iter().zip(v).map(|(a, b)| a + sign * step * b).collect();
                    self.forces(&point).1
                };
                let (plus, minus) = (at(1.0), at(-1.0));
                return Ok(plus
                    .iter()
                    .zip(&minus)
                    .map(|(p, m)| (p - m) / (2.0 * step))
                    .collect());
            }
            let mut out = vec![0.0; 9];
            out[0] = self.field * v[0];
            for (a, b, stiffness, length) in Self::PAIRS {
                let r: Vec<f64> = (0..3).map(|c| x[3 * a + c] - x[3 * b + c]).collect();
                let u: Vec<f64> = (0..3).map(|c| v[3 * a + c] - v[3 * b + c]).collect();
                let distance = r.iter().map(|w| w * w).sum::<f64>().sqrt();
                let along = r.iter().zip(&u).map(|(p, q)| p * q).sum::<f64>() / distance;
                let bend = 1.0 - length / distance;
                for c in 0..3 {
                    let unit = r[c] / distance;
                    let pull = stiffness * (along * unit + bend * (u[c] - along * unit));
                    out[3 * a + c] += pull;
                    out[3 * b + c] -= pull;
                }
            }
            Ok(out)
        }
    }

    /// The level for `pes` on the fixture orbit, the measured ratio, and the
    /// gradients that the check spent.
    fn level_on_springs(mut pes: Springs) -> (Result<f64, SiError>, f64, u64) {
        let nq = 32;
        let (_, coeff, masses, k_count, beta) = triatomic_orbit_fixture(nq, 0.0);
        let mut counter = crate::counter::CallCounter::default();
        let (w, _) = crate::spectral::fluctuation_samples(
            &coeff,
            k_count,
            beta,
            &masses,
            &mut pes,
            &mut counter,
            nq,
        )
        .expect("samples");
        let orbit = HillOrbit {
            coeff: &coeff,
            k_count,
            masses: &masses,
            beta,
            n_remove: 7,
        };
        let spent = counter.gradient;
        let level = translation_level(&mut pes, &orbit, &w, nq, 1.0e-7, &mut counter, &mut false);
        let (ratio, _) = translation_leak(&w, nq, 9, &masses);
        (level, ratio, counter.gradient - spent)
    }

    #[test]
    fn exact_products_keep_the_rounding_level_and_spend_no_forces() {
        let (level, ratio, spent) = level_on_springs(Springs {
            field: 0.0,
            step: None,
        });
        assert_eq!(level.expect("exact products"), translation_rounding(9));
        assert!(ratio <= translation_rounding(9), "{ratio:e}");
        assert_eq!(spent, 0);
    }

    #[test]
    fn differenced_products_of_a_free_molecule_are_accepted() {
        for step in [1.0e-3, 1.0e-4, 1.0e-5] {
            let (level, ratio, spent) = level_on_springs(Springs {
                field: 0.0,
                step: Some(step),
            });
            assert!(ratio > translation_rounding(9), "{step:e}: {ratio:e}");
            assert!(
                ratio <= level.expect("free molecule"),
                "{step:e}: {ratio:e}"
            );
            assert_eq!(spent, 7 * TRANSLATION_POINTS as u64);
        }
    }

    #[test]
    fn each_grid_gets_its_own_level_and_the_forces_are_compared_once() {
        let nq = 32;
        let (_, coeff, masses, k_count, beta) = triatomic_orbit_fixture(nq, 0.0);
        let orbit = HillOrbit {
            coeff: &coeff,
            k_count,
            masses: &masses,
            beta,
            n_remove: 7,
        };
        let mut pes = Springs {
            field: 0.0,
            step: None,
        };
        let mut counter = crate::counter::CallCounter::default();
        let samples = |pes: &mut Springs| {
            let unused = &mut crate::counter::CallCounter::default();
            crate::spectral::fluctuation_samples(&coeff, k_count, beta, &masses, pes, unused, nq)
                .expect("samples")
                .0
        };
        let exact = samples(&mut pes);
        pes.step = Some(1.0e-4);
        let differenced = samples(&mut pes);
        let stiffer: Vec<f64> = differenced.iter().map(|value| 2.0 * value).collect();
        let mut checked = false;
        let mut level = |w: &[f64]| {
            let level =
                translation_level(&mut pes, &orbit, w, nq, 1.0e-7, &mut counter, &mut checked)
                    .expect("free molecule");
            (level, counter.gradient)
        };
        assert_eq!(level(&exact), (translation_rounding(9), 0));
        let probe = 7 * TRANSLATION_POINTS as u64;
        let (first, spent) = level(&differenced);
        assert_eq!(spent, probe);
        let (second, spent) = level(&stiffer);
        assert_eq!(spent, probe);
        assert!((2.0 * second - first).abs() <= 1.0e-12 * first);
    }

    #[test]
    fn a_field_is_refused_however_the_products_are_formed() {
        for field in [1.0, 1.0e-4, 1.0e-8, 1.0e-12] {
            for step in [None, Some(1.0e-4)] {
                let (level, ratio, _) = level_on_springs(Springs { field, step });
                let refusal = level.expect_err("the forces feel the translation");
                assert!(
                    refusal.to_string().contains("not translation invariant"),
                    "field {field:e} step {step:?} ratio {ratio:e}: {refusal}"
                );
            }
        }
    }

    #[test]
    fn products_too_inaccurate_for_the_tolerance_are_refused() {
        let (level, ratio, _) = level_on_springs(Springs {
            field: 0.0,
            step: Some(1.0e-12),
        });
        let refusal = level.expect_err("the difference is mostly rounding");
        assert!(
            refusal.to_string().contains("not accurate enough"),
            "ratio {ratio:e}: {refusal}"
        );
    }

    #[test]
    fn the_error_of_differenced_products_enters_the_error_budget() {
        let nq = 64;
        let (clean, coeff, masses, k_count, beta) = triatomic_orbit_fixture(nq, 0.0);
        let (noisy, _, _, _, _) = triatomic_orbit_fixture(nq, 1.0e-8);
        let orbit = HillOrbit {
            coeff: &coeff,
            k_count,
            masses: &masses,
            beta,
            n_remove: 7,
        };
        let solve = |w: &[f64], leak: f64| {
            hill_log_ratio_on_orbit(&orbit, w, nq, Some(8), true, 1.0e-7, leak)
        };
        let exact = solve(&clean, translation_rounding(9)).expect("clean");
        assert!(solve(&noisy, translation_rounding(9)).is_err());
        let charged = solve(&noisy, 1.0e-6).expect("within the level");
        let (ratio, norm) = translation_leak(&noisy, nq, 9, &masses);
        let charge = 2.0 * translation_charge(ratio, norm, beta);
        let growth = charged.third_order.abs() - exact.third_order.abs();
        assert!(
            (growth - charge).abs() <= 1.0e-3 * charge,
            "{growth:e} against {charge:e}"
        );
        assert!(
            2.0 * (charged.raw - exact.raw).abs() <= charge,
            "ln kappa moved by {:e}, charged {charge:e}",
            charged.raw - exact.raw
        );
    }
}

#[cfg(test)]
mod declared_border_tests {
    use super::hill_log_ratio_bordered;
    use crate::SiError;

    /// A three-coordinate sample whose border count is two is outside every
    /// Cartesian frame and refuses. The sample has `(1, 1, 1)` as an exact
    /// zero mode, and the same border with one declared translation is a
    /// finite ratio.
    #[test]
    fn a_three_mass_border_of_two_is_refused() {
        let masses = [1.0, 1.0, 1.0];
        let n_remove = 2;
        let beta = 1.0;
        let nq = 16;
        let modes = Some(2);
        let k_count = 2;
        let coeff = [0.0, 0.0, 0.0, 0.4, -0.2, 0.1];
        let mut samples = vec![0.0; nq * 3 * 3];
        let w = [[0.4, 0.6, -1.0], [0.6, 0.4, -1.0], [-1.0, -1.0, 2.0]];
        for geometry in 0..nq {
            for row in 0..3 {
                for column in 0..3 {
                    samples[(geometry * 3 + row) * 3 + column] = w[row][column];
                }
            }
        }
        let result = hill_log_ratio_bordered(
            &samples, nq, 3, beta, &coeff, k_count, &masses, n_remove, modes, false,
        );
        match result {
            Err(SiError::Value(message)) => {
                assert!(
                    message.contains("Cartesian frame"),
                    "border refusal was {message}"
                );
            }
            Err(error) => panic!("three-mass border of two returned {error}"),
            Ok(ratio) => panic!("three-mass border of two returned Ok raw {}", ratio.raw),
        }
        let (vectors, rank) =
            super::analytic_kernel_vectors(&coeff, k_count, &masses, beta, 2, n_remove, Some(1))
                .expect("declared translation kernel");
        assert_eq!(rank, 2);
        let residual = translation_gap(&vectors, rank, &[0, 1, 2]);
        assert!(
            residual < 1.0e-7,
            "one-dimensional translation residual {residual}"
        );
        let border = super::DeclaredHillBorder {
            coeff: &coeff,
            k_count,
            masses: &masses,
            n_remove,
            translations: Some(1),
        };
        let declared =
            super::hill_log_ratio_bordered_declared(&samples, nq, 3, beta, border, modes, false);
        match declared {
            Ok(ratio) => {
                assert_eq!(ratio.modes, 2, "declared translation modes {}", ratio.modes);
                assert_eq!(ratio.raw.to_bits(), 4611584434123670403);
            }
            Err(error) => panic!("a declared translation of one was refused: {error}"),
        }
    }

    /// Two atoms in six dimensions have `n_remove = 7`. That count is also a
    /// nonlinear molecule in three dimensions. The declared six translations
    /// keep axis 3 (coordinates 3 and 9) in the kernel. The undeclared
    /// molecule frame leaves a fixed residual on that axis.
    #[test]
    fn a_declared_six_translation_border_keeps_axis_three() {
        let d = 12usize;
        let masses = [1.0; 12];
        let mut coeff = vec![0.0; 2 * d];
        let constant = [1.0, 0.0, 0.0, 0.2, -0.3, 0.4, 0.0, 1.0, 0.0, -0.4, 0.5, 0.1];
        coeff[..d].copy_from_slice(&constant);
        coeff[12] = 0.25;
        coeff[18] = -0.15;
        let modes = 2usize;
        let (declared, rank) =
            super::analytic_kernel_vectors(&coeff, 2, &masses, 1.0, modes, 7, Some(6))
                .expect("six translations");
        assert_eq!(rank, 7);
        let residual = translation_gap(&declared, rank, &[3, 9]);
        assert!(residual < 1.0e-7, "axis-3 translation residual {residual}");
        let (cartesian, cartesian_rank) =
            super::analytic_kernel_vectors(&coeff, 2, &masses, 1.0, modes, 7, None)
                .expect("undeclared molecule frame");
        assert_eq!(cartesian_rank, 7);
        let cartesian_gap = translation_gap(&cartesian, cartesian_rank, &[3, 9]);
        let unnormalised = cartesian_gap * 2.0_f64.sqrt();
        assert!(
            (unnormalised - 0.934_993_546_580_853_4).abs() < 1.0e-12,
            "undeclared axis-3 residual {unnormalised}"
        );
    }

    /// Five translations plus the phase mode is the same count as a linear
    /// molecule. The declared count keeps the five-dimensional translations.
    /// The linear molecule frame leaves axis 3 outside its kernel.
    #[test]
    fn a_declared_five_translation_border_keeps_five_dimensional_translations() {
        let d = 15usize;
        let spatial = 5usize;
        let masses = [1.0; 15];
        let mut coeff = vec![0.0; 2 * d];
        // Five atoms on a line, so the same count is also a linear molecule.
        for atom in 0..5 {
            coeff[3 * atom] = atom as f64;
        }
        coeff[d + 1] = 0.3;
        coeff[d + 4] = -0.2;
        let modes = 2usize;
        let coords: Vec<usize> = (0..d / spatial).map(|atom| spatial * atom + 3).collect();
        let (vectors, rank) =
            super::analytic_kernel_vectors(&coeff, 2, &masses, 1.0, modes, 6, Some(5))
                .expect("five translations");
        assert_eq!(rank, 6);
        let residual = translation_gap(&vectors, rank, &coords);
        assert!(
            residual < 1.0e-7,
            "five-dimensional axis-3 residual {residual}"
        );
        let cartesian = super::analytic_kernel_vectors(&coeff, 2, &masses, 1.0, modes, 6, None)
            .expect("linear molecule");
        let cartesian_gap = translation_gap(&cartesian.0, cartesian.1, &coords);
        assert!(
            cartesian_gap > 0.5,
            "linear-molecule axis-3 residual {cartesian_gap}"
        );
    }

    /// The same twelve coordinates carry curvature `3` along every
    /// translation. A declared count measures that leak on its six axes and
    /// the undeclared molecule frame measures it on three, so the two
    /// refusals print different ratios.
    #[test]
    fn a_declared_six_translation_border_measures_the_leak_on_six_axes() {
        let d = 12usize;
        let nq = 16usize;
        let beta = 1.0;
        let modes = Some(2);
        let k_count = 2usize;
        let masses = [1.0; 12];
        let mut coeff = vec![0.0; k_count * d];
        let constant = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 1.0, 0.0, 0.1, 0.2, 1.0];
        coeff[..d].copy_from_slice(&constant);
        coeff[12] = 0.2;
        coeff[13] = -0.1;
        let v = [
            0.791_489, 0.106_375, 0.075_268, -0.471_952, -0.205_954, -0.174_302, -0.159_622,
            0.043_910, 0.044_828, -0.159_916, 0.055_669, 0.054_206,
        ];
        let mut block = vec![0.0; d * d];
        for i in 0..d {
            block[i * d + i] = 3.0;
            for j in 0..d {
                block[i * d + j] -= 4.0 * v[i] * v[j];
            }
        }
        let mut samples = vec![0.0; nq * d * d];
        for geometry in 0..nq {
            samples[geometry * d * d..(geometry + 1) * d * d].copy_from_slice(&block);
        }
        let border = |translations| super::DeclaredHillBorder {
            coeff: &coeff,
            k_count,
            masses: &masses,
            n_remove: 7,
            translations,
        };
        for (translations, ratio) in [(Some(6), "7.107030e-1"), (None, "5.196152e-1")] {
            let refused = super::hill_log_ratio_bordered_declared(
                &samples,
                nq,
                d,
                beta,
                border(translations),
                modes,
                false,
            );
            let expected = format!(
                "the Hessian is not translation invariant: ||W t||/||W|| is {ratio}, above the rounding level 2.664535e-15"
            );
            match refused {
                Err(SiError::Runtime(message)) => assert_eq!(message, expected, "{translations:?}"),
                other => panic!("{translations:?} border returned {other:?}"),
            }
        }
    }

    /// At `d = 6` with `M ||W||^2 = 1`, the nearest square root of this
    /// `||W t||^2` is the nearest `gamma_6`. The real root is larger by
    /// about `6.57e-32`, so the upward root is above the rounding level.
    #[test]
    fn a_leak_root_on_the_nearest_rounding_level_is_refused() {
        let wt2 = f64::from_bits(0x39c2_0000_0000_000e);
        let nearest_gamma = 6.0 * f64::EPSILON / (1.0 - 6.0 * f64::EPSILON);
        assert_eq!(wt2.sqrt().to_bits(), nearest_gamma.to_bits());
        let gamma = super::rounding_level(6);
        let ratio = super::leak_ratio_upper(wt2, 1.0, 1.0);
        assert!(
            ratio > gamma,
            "ratio {ratio:e} is not above the rounding level {gamma:e}"
        );
    }

    /// At `d = 3` the nearest `3 u / (1 - 3 u)` is above the real `gamma_3`.
    /// The sign of `g (1 - 3 u) - 3 u` is exact through one rounding of an
    /// exact dot product, and a lower bound leaves it at or under zero.
    #[test]
    fn the_rounding_level_at_three_is_under_gamma_3() {
        let width = 3.0 * f64::EPSILON;
        let gamma = super::rounding_level(3);
        let excess = rgsafemath_core::exact_dot_f64(&[gamma, gamma, -1.0], &[1.0, -width, width]);
        assert!(
            excess <= 0.0,
            "rounding level {gamma:e} at d = 3 is above gamma_3 by a scaled {excess:e}"
        );
    }

    /// Two atoms on three axes with every mass `0.5`. Row 1 of `W` moves
    /// with the translation, and row 0 leaves `||W t||/||W||` at about
    /// `1.344660444555593e-15`, above `gamma_6`. The nearest products of
    /// row 0 cancel to a ratio at or under `gamma_6`.
    #[test]
    fn a_leak_whose_nearest_ratio_is_under_gamma_is_refused() {
        let d = 6;
        let mut w = vec![0.0; d * d];
        w[0] = -0.25526638224220277;
        w[3] = 0.2552663822422;
        w[d] = 1.0;
        w[d + 3] = -1.0;
        let masses = [0.5; 6];
        match super::refuse_translation_leak(&w, 1, d, &masses, 3, super::translation_rounding(d)) {
            Err(SiError::Runtime(message)) => assert_eq!(
                message,
                "the Hessian is not translation invariant: ||W t||/||W|| is 1.344660e-15, above the rounding level 1.332268e-15"
            ),
            other => panic!("the 6 by 6 leak sample returned {other:?}"),
        }
    }

    /// Two atoms in a periodic six-dimensional cell have the same border
    /// count as a nonlinear molecule. The six cell translations are exact
    /// zero modes of the sample. The declared border removes all six and
    /// returns a raw. The molecule frame keeps one of them as an unresolved
    /// zero mode and refuses with [`SiError::UnresolvedMorse`].
    #[test]
    fn a_periodic_six_translation_border_has_a_raw_the_molecule_frame_refuses() {
        let d = 12usize;
        let nq = 16usize;
        let beta = 1.0;
        let modes = Some(2);
        let k_count = 2usize;
        let masses = [1.0; 12];
        let mut coeff = vec![0.0; k_count * d];
        coeff[3] = 1.0;
        coeff[7] = 1.0;
        coeff[11] = 1.0;
        coeff[12] = 0.3;
        coeff[18] = -0.3;
        let v = [
            -0.506_724_981_487_322_5,
            -7.097_743_228_692_188e-17,
            0.111_506_016_013_367_74,
            -0.097_206_131_682_498_49,
            0.460_323_948_384_340_26,
            -0.097_206_131_682_498_48,
            0.506_724_981_487_322_6,
            -7.097_743_228_692_188e-17,
            -0.111_506_016_013_367_75,
            0.097_206_131_682_498_46,
            -0.460_323_948_384_340_1,
            0.097_206_131_682_498_49,
        ];
        let u = [
            0.414_514_393_461_219_8,
            2.705_179_945_908_861_6e-17,
            0.409_389_546_715_407_4,
            -0.210_518_578_088_706_72,
            0.268_219_822_557_260_73,
            -0.210_518_578_088_706_64,
            -0.414_514_393_461_219_65,
            2.705_179_945_908_861_6e-17,
            -0.409_389_546_715_407_5,
            0.210_518_578_088_706_58,
            -0.268_219_822_557_260_8,
            0.210_518_578_088_706_64,
        ];
        let samples = periodic_six_curvature(nq, &v, &u);
        let border = |translations| super::DeclaredHillBorder {
            coeff: &coeff,
            k_count,
            masses: &masses,
            n_remove: 7,
            translations,
        };
        let declared = match super::hill_log_ratio_bordered_declared(
            &samples,
            nq,
            d,
            beta,
            border(Some(6)),
            modes,
            true,
        ) {
            Ok(ratio) => ratio,
            Err(error) => panic!("six translations returned {error:?}"),
        };
        // The bordered log-absolute moves in the sixth digit across BLAS.
        assert!(
            (declared.raw - 9.215_836_846_827_129).abs() < 1.0e-5,
            "translation raw {:.16}",
            declared.raw
        );
        assert_eq!(declared.n_negative_kept, 1);
        assert_eq!(declared.modes, 2);
        let molecule = super::hill_log_ratio_bordered_declared(
            &samples,
            nq,
            d,
            beta,
            border(None),
            modes,
            true,
        );
        match molecule {
            Err(SiError::UnresolvedMorse {
                certified_negative: 1,
                unresolved: 1,
                ..
            }) => {}
            other => panic!("molecule border returned {other:?}"),
        }
        let (cartesian, rank) =
            super::analytic_kernel_vectors(&coeff, k_count, &masses, beta, 2, 7, None)
                .expect("molecule kernel");
        assert_eq!(rank, 7);
        let residual = unnormalised_residual(&cartesian, rank, &[3, 9]);
        let leftover = residual * residual;
        assert!(
            (leftover - 0.715_370_018_975_331_8).abs() < 1.0e-12,
            "molecule axis-3 leftover {leftover}"
        );
        let (translations, translation_rank) =
            super::analytic_kernel_vectors(&coeff, k_count, &masses, beta, 2, 7, Some(6))
                .expect("translation kernel");
        assert_eq!(translation_rank, 7);
        let translation_residual = unnormalised_residual(&translations, translation_rank, &[3, 9]);
        assert!(
            translation_residual < 1.0e-7,
            "translation axis-3 residual {translation_residual}"
        );
    }

    /// An empty bordered call refuses with the coordinate count sentence.
    #[test]
    fn an_empty_bordered_hill_call_is_refused() {
        let result = hill_log_ratio_bordered(&[], 16, 0, 1.0, &[], 2, &[], 0, Some(2), false);
        match result {
            Err(SiError::Value(message)) => {
                assert!(
                    message.contains("coordinate count"),
                    "empty border was {message}"
                );
            }
            Err(error) => panic!("empty bordered Hill call returned {error}"),
            Ok(_) => panic!("empty bordered Hill call returned Ok"),
        }
    }

    /// The `d = 1` curved sample, `nq = 32`, `beta = 1`, `coeff =
    /// [0.0, 1.0, 0.05]`, `n_remove = 1`, and `modes = Some(4)`. The phase
    /// border alone is raw `1.350167206240195`. Three declared translations
    /// on that border refuse before the phase return.
    #[test]
    fn a_phase_border_declared_as_three_translations_is_refused() {
        let nq = 32usize;
        let mut samples = vec![0.0; nq];
        for (t, sample) in samples.iter_mut().enumerate() {
            let cosine = (2.0 * super::PI * t as f64 / nq as f64).cos();
            *sample = -(2.0 * super::PI).powi(2) * (1.0 + 0.8 * cosine) / (1.0 + 0.2 * cosine);
        }
        let coeff = [0.0, 1.0, 0.05];
        let border = |translations| super::DeclaredHillBorder {
            coeff: &coeff,
            k_count: 3,
            masses: &[1.0],
            n_remove: 1,
            translations,
        };
        let open = super::hill_log_ratio_bordered_declared(
            &samples,
            nq,
            1,
            1.0,
            border(None),
            Some(4),
            false,
        )
        .expect("undeclared phase border");
        assert_eq!(open.n_negative_kept, 1);
        assert_eq!(
            open.raw.to_bits(),
            1.350_167_206_240_195_f64.to_bits(),
            "open raw {:.16}",
            open.raw
        );
        let result = super::hill_log_ratio_bordered_declared(
            &samples,
            nq,
            1,
            1.0,
            border(Some(3)),
            Some(4),
            false,
        );
        match result {
            Err(SiError::Value(message)) => {
                assert!(
                    message.contains("does not match the Hill border"),
                    "phase border was {message}"
                );
            }
            Err(error) => panic!("phase border with three translations returned {error}"),
            Ok(ratio) => panic!(
                "phase border with three translations returned Ok raw {}",
                ratio.raw
            ),
        }
    }

    /// A declared count other than the phase mode plus those translations
    /// refuses, also when a Cartesian frame has the same `n_remove`.
    #[test]
    fn a_mismatched_translation_count_is_refused() {
        let masses = [1.0; 12];
        let mut coeff = vec![0.0; 24];
        coeff[12] = 0.2;
        let result = super::analytic_kernel_vectors(&coeff, 2, &masses, 1.0, 2, 7, Some(3));
        match result {
            Err(SiError::Value(message)) => {
                assert!(
                    message.contains("does not match the Hill border"),
                    "mismatch was {message}"
                );
            }
            Err(error) => panic!("mismatched translation count returned {error}"),
            Ok(_) => panic!("mismatched translation count returned Ok"),
        }
    }

    fn periodic_six_curvature(nq: usize, v: &[f64; 12], u: &[f64; 12]) -> Vec<f64> {
        let d = 12usize;
        let scale = 2.0_f64.sqrt().recip();
        let mut translations = [[0.0; 12]; 6];
        for (axis, translation) in translations.iter_mut().enumerate() {
            translation[axis] = scale;
            translation[6 + axis] = scale;
        }
        let near = 4.0 - 1.0e-10;
        let mut block = vec![0.0; d * d];
        for row in 0..d {
            block[row * d + row] = 4.0;
            for column in 0..d {
                let mut projector = 0.0;
                for translation in &translations {
                    projector += translation[row] * translation[column];
                }
                block[row * d + column] -=
                    4.0 * projector + near * v[row] * v[column] + 12.0 * u[row] * u[column];
            }
        }
        let mut samples = vec![0.0; nq * d * d];
        for geometry in 0..nq {
            samples[geometry * d * d..(geometry + 1) * d * d].copy_from_slice(&block);
        }
        samples
    }

    fn unnormalised_residual(vectors: &[f64], rank: usize, coordinates: &[usize]) -> f64 {
        let mut proj2 = 0.0;
        for column in 0..rank {
            let mut overlap = 0.0;
            for &coordinate in coordinates {
                overlap += vectors[coordinate * rank + column];
            }
            proj2 += overlap * overlap;
        }
        let gap = coordinates.len() as f64 - proj2;
        if gap <= 0.0 {
            assert!(
                gap > -1.0e-12,
                "kernel projection {proj2} exceeded the probe"
            );
            0.0
        } else {
            gap.sqrt()
        }
    }

    fn translation_gap(vectors: &[f64], rank: usize, coordinates: &[usize]) -> f64 {
        let scale = (coordinates.len() as f64).sqrt().recip();
        let mut proj2 = 0.0;
        for column in 0..rank {
            let mut overlap = 0.0;
            for &coordinate in coordinates {
                overlap += scale * vectors[coordinate * rank + column];
            }
            proj2 += overlap * overlap;
        }
        let gap = 1.0 - proj2;
        if gap <= 0.0 {
            assert!(
                gap > -1.0e-12,
                "translation projection {proj2} exceeded one"
            );
            0.0
        } else {
            gap.sqrt()
        }
    }
}
