//! Odd exact-WKB periods of a line through a barrier, built from line jets.
//!
//! With `Q = 2m (V - E)` and `ħ = 1`, the Riccati equation `S² + ∂S = Q`
//! has the series `S = Σ_{k≥-1} S_k` (Sueishi, Kamata, Misumi and Ünsal,
//! arXiv:2008.00379, eqs. (31)–(38)):
//!
//! ```text
//! S_{-1}² = Q,
//! S_n = -(Σ_{j=0}^{n-1} S_j S_{n-1-j} + ∂S_{n-1}) / (2 S_{-1})   (n ≥ 0).
//! ```
//!
//! That form gives their eq. (38) for `S_1`. The odd terms are
//! `S_odd = Σ S_{2n-1}` (their eq. (48)), and the periods are
//!
//! ```text
//! Φ_{2n}(E) = ∮ S_{2n-1} dz,   Φ_0 = 2 ∫ √Q ds,
//! ```
//!
//! on a closed contour around the two turning points. Robnik and Salasnich
//! (arXiv:quant-ph/9610027, eqs. (17)–(18)) print `Φ_2` and `Φ_4` for a well
//! as energy derivatives of `∫ V'² / √(E-V)`, `∫ V''² / √(E-V)` and
//! `∫ V'² V'' / √(E-V)`; their `σ_{2k}` is `S_{2k-1}` here.
//!
//! The contour stays off the turning points. Every node value comes from
//! [`Pes::taylor_jet`] at the real point `Re z` along the unit tangent of
//! the line, continued to `z` by its Taylor series. With `R` the jet's
//! root-test radius and `N` its order, the continuation to `|Im z| = y` is
//! cut after a term of relative size `(y/R)^{N+1}`, so the contour leaves
//! the line by `y = R ε^{1/(N+1)}`, where that term reaches the `f64`
//! resolution. Below the top it is also kept inside Rouché discs from the
//! jets of `V - E` at the turning points: discs holding only their own
//! turning point, or, where they are larger, discs holding exactly both,
//! which together cover the whole stadium. The argument principle must
//! count exactly the two turning points inside it. Nothing is differenced.
//!
//! The quadrature and jet-truncation figures returned beside each period
//! are observed differences between two rules or two truncations. They are
//! estimates, not enclosures.
//!
//! Two connections turn a summed phase `W = Σ Φ_{2n}` into a transmission.
//! [`Connection::Weber`] is the parabolic-cylinder (barrier-top) connection
//! `P = 1/(1 + e^W)`. With `W = 2πε` it is
//! `|Γ(½ + iε)|² e^{-πε} / (2π)`: the `ε ln|ε|` terms are in `arg Γ` and do
//! not reach `P`. [`Connection::ExponentialTails`] is the Eckart-class
//! connection `(cosh T - cosh D) / (cosh T + cosh(W + T))`, with
//! `T, D = 2π (a_r k_r ± a_p k_p)` from the decay lengths of the two
//! asymptotic tails. It is the exact Eckart transmission when `W` is the
//! exact Eckart phase, so on an Eckart barrier it tests the periods and the
//! quadrature, not the connection. On the symmetric barrier it is the
//! uniform map of [`crate::net_saddle`]. The tail factor is not a
//! turning-point period.
//!
//! [`weber_ground_shift`] solves the Dunne–Ünsal global condition
//! (arXiv:1401.5202, eq. (42)) for a double well,
//! `(1/Γ(-ν)) (e^{±iπ} 2/g²)^{-ν} = -ξ H_0`, without truncating the
//! `ln(2/g²)` tower of its eqs. (49)–(52).
//!
//! Every iteration here ends on a criterion of the problem: a residual at
//! its rounding estimate, a bracket at `f64` resolution, or a refinement
//! that stops converging, which refuses.

use std::fmt;

use maryada::{EnclosureOps, Interval, IntervalOps};
use rgsafemath_core::{log_add_exp_certified, log_sinh_positive};
use rustfft::num_complex::Complex;

use crate::error::SiError;
use crate::log_domain::{log_cosh, softplus};
use crate::pes::{Pes, PesDeriv, TaylorRefusal};
use crate::resurgence::{gk15, median_borel_pade, MedianSum, Refusal};

type C = Complex<f64>;

const PI: f64 = std::f64::consts::PI;
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// Why no period, phase or rate is returned.
#[derive(Debug, Clone)]
pub enum OddRefusal {
    /// The surface refused its jet at a node.
    Jet(TaylorRefusal),
    /// The surface or an input failed.
    Surface(SiError),
    /// The line, the options or a jet do not have the required shape.
    Shape(&'static str),
    /// No turning point on one side before the search left the `f64` range.
    TurningPoint { energy: f64, side: i8 },
    /// The energy is the barrier top; the two turning points coincide.
    Coalesced { energy: f64 },
    /// The contour would leave the region where the line jets converge.
    Reach {
        energy: f64,
        needed: f64,
        radius: f64,
    },
    /// Every jet coefficient in the root test is zero, so the jets give the
    /// contour no scale.
    Unbounded { energy: f64 },
    /// The contour encloses a number of zeros of `Q` other than two.
    Winding { energy: f64, zeros: f64 },
    /// Doubling the contour nodes no longer halves the change in `Φ_0`, and
    /// the change is above its jet-truncation and rounding estimate.
    Quadrature {
        energy: f64,
        term: usize,
        change: f64,
        floor: f64,
    },
    /// A Newton iteration stopped shrinking its step with the residual above
    /// its rounding estimate.
    Iteration(&'static str),
    /// A bisection or an integration panel reached `f64` resolution first.
    Resolution(&'static str),
    /// No energy above the top is inside the contour's reach.
    Cutoff { energy: f64 },
    /// A tail does not decay exponentially to the given asymptote.
    Tail { side: i8, reason: &'static str },
    /// The resummation of the phase series refused.
    Resummation(Refusal),
    /// A quantity is not finite.
    NotFinite(&'static str),
}

impl fmt::Display for OddRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OddRefusal::Jet(refusal) => write!(f, "jet: {refusal}"),
            OddRefusal::Surface(error) => write!(f, "surface: {error}"),
            OddRefusal::Shape(what) => write!(f, "shape: {what}"),
            OddRefusal::TurningPoint { energy, side } => {
                write!(f, "no turning point on side {side} at E = {energy:e}")
            }
            OddRefusal::Coalesced { energy } => {
                write!(f, "the turning points coalesce at E = {energy:e}")
            }
            OddRefusal::Reach {
                energy,
                needed,
                radius,
            } => write!(
                f,
                "at E = {energy:e} the contour needs {needed:e} off the line, the jets reach {radius:e}"
            ),
            OddRefusal::Unbounded { energy } => {
                write!(f, "at E = {energy:e} the jets give no convergence radius")
            }
            OddRefusal::Winding { energy, zeros } => {
                write!(f, "at E = {energy:e} the contour encloses {zeros} zeros of Q")
            }
            OddRefusal::Quadrature {
                energy,
                term,
                change,
                floor,
            } => write!(
                f,
                "at E = {energy:e} refining the contour stopped converging: Φ_{} changed by {change:e} above {floor:e}",
                2 * term
            ),
            OddRefusal::Iteration(what) => {
                write!(f, "{what}: Newton stalled above its rounding estimate")
            }
            OddRefusal::Resolution(what) => write!(f, "{what} reached f64 resolution"),
            OddRefusal::Cutoff { energy } => write!(
                f,
                "no energy above the top is inside the contour's reach (refused at E = {energy:e})"
            ),
            OddRefusal::Tail { side, reason } => write!(f, "tail on side {side}: {reason}"),
            OddRefusal::Resummation(refusal) => write!(f, "resummation: {refusal}"),
            OddRefusal::NotFinite(what) => write!(f, "{what} is not finite"),
        }
    }
}

impl std::error::Error for OddRefusal {}

impl From<TaylorRefusal> for OddRefusal {
    fn from(refusal: TaylorRefusal) -> Self {
        OddRefusal::Jet(refusal)
    }
}

impl From<SiError> for OddRefusal {
    fn from(error: SiError) -> Self {
        OddRefusal::Surface(error)
    }
}

impl From<Refusal> for OddRefusal {
    fn from(refusal: Refusal) -> Self {
        OddRefusal::Resummation(refusal)
    }
}

/// A straight line `x(s) = origin + s · tangent` through the barrier top.
///
/// `tangent` is a unit vector in the metric whose kinetic mass is `mass`:
/// a Cartesian unit vector with the particle mass, or a mass-weighted unit
/// vector with `mass = 1`. `s = 0` is the top.
#[derive(Debug, Clone, Copy)]
pub struct Line<'a> {
    pub origin: &'a [f64],
    pub tangent: &'a [f64],
    pub mass: f64,
}

/// Jet settings for [`odd_periods`]. The contour itself is derived from the
/// jets: see the module documentation.
#[derive(Debug, Clone, Copy)]
pub struct ContourOptions {
    /// Jet order requested at each node.
    pub order: usize,
    /// Periods `Φ_0, …, Φ_{2 terms}`; the jet must reach order `2 terms + 3`.
    pub terms: usize,
    /// Largest relative Taylor truncation the contour above the top may
    /// take on to enclose the complex turning points; past it the energy is
    /// refused on reach. Below the top the contour keeps `ε`.
    pub tolerance: f64,
}

impl Default for ContourOptions {
    fn default() -> Self {
        Self {
            order: 40,
            terms: 4,
            tolerance: f64::EPSILON,
        }
    }
}

/// `Φ_0, Φ_2, …` at one energy, with observed spreads.
#[derive(Debug, Clone)]
pub struct Periods {
    pub energy: f64,
    /// `values[n]` is `Φ_{2n}`, for the longest prefix `n ≤ terms` whose
    /// refinement converged.
    pub values: Vec<f64>,
    /// Change from the previous refinement, plus the change from dropping two jet
    /// orders, plus a rounding estimate, plus `|Im|`. Observed, not a bound.
    pub spread: Vec<f64>,
    /// `τ = -∂Φ_0/∂E = ∮ m / √Q dz`, the imaginary-time period.
    pub period: f64,
    /// Turning points `z_1, z_2` (real below the top, a conjugate pair above).
    pub turning: (C, C),
    /// Distance of the contour from the line: the stadium half-width below
    /// the top, the circle radius above it.
    pub offset: f64,
    /// Contour nodes and jet calls.
    pub nodes: usize,
    pub jets: u64,
}

fn finite(value: f64, what: &'static str) -> Result<f64, OddRefusal> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(OddRefusal::NotFinite(what))
    }
}

fn point(line: &Line<'_>, s: f64) -> Vec<f64> {
    line.origin
        .iter()
        .zip(line.tangent)
        .map(|(origin, tangent)| origin + s * tangent)
        .collect()
}

/// Midpoints of the Taylor enclosures of `V(x(s) + t · tangent)`.
fn line_jet<P: Pes>(
    pes: &mut P,
    line: &Line<'_>,
    s: f64,
    order: usize,
    jets: &mut u64,
) -> Result<Vec<f64>, OddRefusal> {
    let x = point(line, s);
    let jet = pes.taylor_jet(&x, line.tangent, order)?;
    *jets += 1;
    if jet.len() != order + 1 {
        return Err(OddRefusal::Shape(
            "the surface returned a jet of the wrong length",
        ));
    }
    jet.iter()
        .map(|c| {
            if c.is_empty() || !c.inf().is_finite() || !c.sup().is_finite() {
                Err(OddRefusal::NotFinite("a jet coefficient"))
            } else {
                Ok(c.mid())
            }
        })
        .collect()
}

/// Bisects `[low, high]`, `holds(low)` and not `holds(high)`, to `f64`
/// resolution and returns the last point that holds.
fn bisect_holds(mut low: f64, mut high: f64, holds: impl Fn(f64) -> bool) -> f64 {
    loop {
        let mid = 0.5 * (low + high);
        if !(mid > low && mid < high) {
            return low;
        }
        if holds(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
}

/// `Σ_{k ≥ from} |c_k| ρ^{k-1}` and its `ρ` derivative.
fn jet_tail(c: &[f64], from: usize, rho: f64) -> (f64, f64) {
    let (mut value, mut slope) = (0.0, 0.0);
    for (k, coefficient) in c.iter().enumerate().skip(from).rev() {
        slope = slope * rho + (k - 1) as f64 * coefficient.abs();
        value = value * rho + coefficient.abs();
    }
    (
        value * rho.powi(from as i32 - 1),
        slope * rho.powi(from as i32 - 2),
    )
}

/// Rouché discs about a turning point from its jet `c` (`c_0 = 0`), within
/// `upper`: the largest `ρ` where the linear term dominates the rest
/// (that turning point is the only zero of `Q` inside), and the largest `ρ`
/// where `c_1 z + c_2 z²` dominates the rest (exactly two zeros inside), if
/// any.
fn rouche_discs(c: &[f64], upper: f64) -> (f64, Option<f64>) {
    let (linear, quadratic) = (c[1].abs(), c[2].abs());
    let one = |rho: f64| linear > jet_tail(c, 2, rho).0;
    let single = if one(upper) {
        upper
    } else {
        bisect_holds(0.0, upper, one)
    };
    let two = |rho: f64| quadratic * rho - linear > jet_tail(c, 3, rho).0;
    let peak = if jet_tail(c, 3, upper).1 <= quadratic {
        upper
    } else {
        bisect_holds(0.0, upper, |rho| jet_tail(c, 3, rho).1 < quadratic)
    };
    let double = if !two(peak) {
        None
    } else if two(upper) {
        Some(upper)
    } else {
        Some(bisect_holds(peak, upper, two))
    };
    (single, double)
}

/// Root-test radius `min_k |c_k|^{-1/k}` over the upper half of the jet;
/// infinite when every coefficient there is zero.
fn root_radius(c: &[f64]) -> f64 {
    let order = c.len() - 1;
    let mut radius = f64::INFINITY;
    for (k, value) in c.iter().enumerate().skip(order / 2) {
        if *value != 0.0 {
            radius = radius.min(value.abs().powf(-1.0 / k as f64));
        }
    }
    radius
}

/// Taylor coefficients at `s + i y` from the coefficients `c` at `s`.
fn shifted(c: &[f64], y: f64, upto: usize, keep: usize) -> Vec<C> {
    let iy = C::new(0.0, y);
    let mut powers = vec![C::new(1.0, 0.0); keep + 1];
    for k in 1..=keep {
        powers[k] = powers[k - 1] * iy;
    }
    let mut out = vec![C::new(0.0, 0.0); upto + 1];
    for (m, slot) in out.iter_mut().enumerate() {
        let mut binomial = 1.0;
        let mut sum = C::new(0.0, 0.0);
        for k in m..=keep.min(c.len() - 1) {
            if k > m {
                binomial *= k as f64 / (k - m) as f64;
            }
            sum += powers[k - m] * (c[k] * binomial);
        }
        *slot = sum;
    }
    out
}

fn series_mul(a: &[C], b: &[C], len: usize) -> Vec<C> {
    let len = len.min(a.len()).min(b.len());
    let mut out = vec![C::new(0.0, 0.0); len];
    for i in 0..len {
        for j in 0..=i {
            out[i] += a[j] * b[i - j];
        }
    }
    out
}

fn series_div(a: &[C], d: &[C], len: usize) -> Vec<C> {
    let len = len.min(a.len()).min(d.len());
    let mut out = vec![C::new(0.0, 0.0); len];
    let inverse = d[0].inv();
    for i in 0..len {
        let mut sum = a[i];
        for j in 1..=i {
            sum -= d[j] * out[i - j];
        }
        out[i] = sum * inverse;
    }
    out
}

fn series_sqrt(a: &[C]) -> Vec<C> {
    let mut out = vec![C::new(0.0, 0.0); a.len()];
    out[0] = a[0].sqrt();
    let twice = (out[0] * 2.0).inv();
    for i in 1..a.len() {
        let mut sum = a[i];
        for j in 1..i {
            sum -= out[j] * out[i - j];
        }
        out[i] = sum * twice;
    }
    out
}

fn series_derivative(a: &[C]) -> Vec<C> {
    (1..a.len()).map(|k| a[k] * k as f64).collect()
}

/// `S_{-1}, S_1, …, S_{2N-1}` at the expansion point, from the Taylor
/// coefficients `q` of `Q` there (`q.len() ≥ 2N + 1`), on the principal
/// branch of `√Q`.
pub fn odd_riccati(q: &[C], terms: usize) -> Vec<C> {
    let s_minus = series_sqrt(&q[..(2 * terms + 1).min(q.len())]);
    if s_minus.is_empty() {
        return Vec::new();
    }
    let twice: Vec<C> = s_minus.iter().map(|value| *value * 2.0).collect();
    let mut even_odd: Vec<Vec<C>> = Vec::new();
    let first = series_derivative(&s_minus);
    let s0: Vec<C> = series_div(&first, &twice, first.len())
        .into_iter()
        .map(|value| -value)
        .collect();
    even_odd.push(s0);
    let mut out = vec![s_minus[0]];
    for n in 1..2 * terms {
        let previous = &even_odd[n - 1];
        let len = previous.len().saturating_sub(1);
        if len == 0 {
            break;
        }
        let mut numerator = series_derivative(previous);
        for j in 0..n {
            let product = series_mul(&even_odd[j], &even_odd[n - 1 - j], len);
            for (slot, value) in numerator.iter_mut().zip(product) {
                *slot += value;
            }
        }
        let next: Vec<C> = series_div(&numerator, &twice, len)
            .into_iter()
            .map(|value| -value)
            .collect();
        if n % 2 == 1 {
            out.push(next[0]);
        }
        even_odd.push(next);
    }
    out
}

/// A contour node and its quadrature line element.
struct Node {
    z: C,
    dz: C,
}

/// Contour shapes, counterclockwise.
#[derive(Debug, Clone, Copy)]
enum Shape {
    /// A stadium of half-width `b` around `[s1, s2]`, in GK15 panels no wider
    /// than `b`, the distance from the contour to the turning points.
    Stadium { s1: f64, s2: f64, b: f64 },
    /// A circle of radius `r` about `centre`, by the trapezoid rule from
    /// `nodes` nodes at level zero.
    Circle { centre: f64, r: f64, nodes: usize },
}

fn scaled_count(count: usize, level: u32) -> Result<usize, OddRefusal> {
    1usize
        .checked_shl(level)
        .and_then(|scale| count.checked_mul(scale))
        .ok_or(OddRefusal::Resolution("the contour node count"))
}

/// Nodes at refinement `level`; each level doubles every panel count.
fn contour_nodes(shape: &Shape, level: u32) -> Result<Vec<Node>, OddRefusal> {
    match *shape {
        Shape::Stadium { s1, s2, b } => {
            let rule = gk15();
            let straight = scaled_count(panel_count(s2 - s1, b)?, level)?;
            let arc = scaled_count(panel_count(PI * b, b)?, level)?;
            let mut nodes = Vec::with_capacity(15 * (2 * straight + 2 * arc));
            let h = (s2 - s1) / straight as f64;
            let abscissae: Vec<(f64, f64)> = (0..straight)
                .flat_map(|p| {
                    rule.iter()
                        .map(move |(x, w, _)| (s1 + h * (p as f64 + 0.5 * (x + 1.0)), 0.5 * h * w))
                })
                .collect();
            let segment = |nodes: &mut Vec<Node>, y: f64| {
                let forward = y < 0.0;
                let mut push = |(s, weight): (f64, f64)| {
                    nodes.push(Node {
                        z: C::new(s, y),
                        dz: C::new(if forward { weight } else { -weight }, 0.0),
                    });
                };
                if forward {
                    abscissae.iter().copied().for_each(&mut push);
                } else {
                    abscissae.iter().rev().copied().for_each(&mut push);
                }
            };
            let arcs = |nodes: &mut Vec<Node>, centre: f64, from: f64| {
                let h = PI / arc as f64;
                for p in 0..arc {
                    for (x, w, _) in rule.iter() {
                        let angle = from + h * (p as f64 + 0.5 * (x + 1.0));
                        let e = C::new(angle.cos(), angle.sin());
                        nodes.push(Node {
                            z: C::new(centre, 0.0) + e * b,
                            dz: C::new(0.0, 1.0) * e * (b * 0.5 * h * w),
                        });
                    }
                }
            };
            segment(&mut nodes, -b);
            arcs(&mut nodes, s2, -0.5 * PI);
            segment(&mut nodes, b);
            arcs(&mut nodes, s1, 0.5 * PI);
            Ok(nodes)
        }
        Shape::Circle { centre, r, nodes } => {
            let n = scaled_count(nodes, level)?;
            Ok((0..n)
                .map(|k| {
                    let angle = 2.0 * PI * k as f64 / n as f64;
                    let e = C::new(angle.cos(), angle.sin());
                    Node {
                        z: C::new(centre, 0.0) + e * r,
                        dz: C::new(0.0, 1.0) * e * (r * 2.0 * PI / n as f64),
                    }
                })
                .collect())
        }
    }
}

/// Panels of width at most `width` over `length`, refused when the count is
/// not an exact positive integer in `f64`.
fn panel_count(length: f64, width: f64) -> Result<usize, OddRefusal> {
    let count = (length / width).ceil();
    let exact = (1u64 << f64::MANTISSA_DIGITS) as f64;
    if !(count >= 1.0 && count < exact) {
        return Err(OddRefusal::Resolution("the contour panel count"));
    }
    Ok(count as usize)
}

/// The real turning point on side `side` (`±1`) of the top at `s = 0`:
/// doubling out from `step` until `V < E`, then bisection to `f64`
/// resolution.
fn real_turning<P: Pes>(
    source: &mut JetSource<'_, P>,
    line: &Line<'_>,
    energy: f64,
    side: f64,
    step: f64,
) -> Result<f64, OddRefusal> {
    let mut value = |s: f64| -> Result<f64, OddRefusal> { Ok(source.jet(line, s, 0)?[0] - energy) };
    let mut inner = 0.0;
    let mut outer = step;
    loop {
        if !outer.is_finite() {
            return Err(OddRefusal::TurningPoint {
                energy,
                side: side as i8,
            });
        }
        if value(side * outer)? < 0.0 {
            break;
        }
        inner = outer;
        outer *= 2.0;
    }
    loop {
        let middle = 0.5 * (inner + outer);
        if !(middle > inner && middle < outer) {
            break;
        }
        if value(side * middle)? < 0.0 {
            outer = middle;
        } else {
            inner = middle;
        }
    }
    Ok(side * 0.5 * (inner + outer))
}

/// The upper complex turning point near the top, by Newton on the top jet
/// from the harmonic estimate. It stops when the residual is inside the
/// Horner rounding bound `n ε Σ |c_k| |z|^k` plus one ulp of `z` times the
/// slope, and refuses if a step fails to shrink before then.
fn complex_turning(c: &[f64], energy: f64) -> Result<C, OddRefusal> {
    if c.len() < 3 || c[2] >= 0.0 {
        return Err(OddRefusal::Shape("the top jet has no negative curvature"));
    }
    let mut z = C::new(0.0, ((energy - c[0]) / (-c[2])).sqrt());
    let mut previous = f64::INFINITY;
    loop {
        let mut value = C::new(0.0, 0.0);
        let mut slope = C::new(0.0, 0.0);
        let mut magnitude = 0.0;
        for coefficient in c.iter().rev() {
            slope = slope * z + value;
            value = value * z + *coefficient;
            magnitude = magnitude * z.norm() + coefficient.abs();
        }
        value -= energy;
        let noise =
            f64::EPSILON * (c.len() as f64 * (magnitude + energy.abs()) + slope.norm() * z.norm());
        if !(value.norm().is_finite() && slope.norm().is_finite()) {
            return Err(OddRefusal::NotFinite("the complex turning point"));
        }
        if value.norm() <= noise {
            break;
        }
        if slope.norm() == 0.0 {
            return Err(OddRefusal::NotFinite("the top-jet Newton slope"));
        }
        let step = value / slope;
        if step.norm().is_nan() || step.norm() >= previous {
            return Err(OddRefusal::Iteration("the complex turning point"));
        }
        previous = step.norm();
        z -= step;
    }
    if !(z.re.is_finite() && z.im.is_finite()) || z.im <= 0.0 {
        return Err(OddRefusal::NotFinite("the complex turning point"));
    }
    Ok(z)
}

type JetCache = std::collections::HashMap<(u64, usize), Vec<f64>>;

/// Line jets with a memo by position and order, and a call count.
struct JetSource<'p, P> {
    pes: &'p mut P,
    cache: JetCache,
    calls: u64,
}

impl<P: Pes> JetSource<'_, P> {
    fn jet(&mut self, line: &Line<'_>, s: f64, order: usize) -> Result<Vec<f64>, OddRefusal> {
        let key = (s.to_bits(), order);
        if let Some(jet) = self.cache.get(&key) {
            return Ok(jet.clone());
        }
        let jet = line_jet(self.pes, line, s, order, &mut self.calls)?;
        self.cache.insert(key, jet.clone());
        Ok(jet)
    }
}

/// What one contour integral needs besides the jets.
struct Contour<'a, 'b> {
    line: &'a Line<'b>,
    energy: f64,
    options: &'a ContourOptions,
    shape: Shape,
    below: bool,
}

/// `Φ_0, …, Φ_{2N}` and the period `τ` at `energy` on `line`.
pub fn odd_periods<P: Pes>(
    pes: &mut P,
    line: &Line<'_>,
    energy: f64,
    options: &ContourOptions,
) -> Result<Periods, OddRefusal> {
    if line.origin.len() != line.tangent.len() || line.origin.is_empty() {
        return Err(OddRefusal::Shape("line origin and tangent lengths"));
    }
    if !(line.mass > 0.0 && line.mass.is_finite()) {
        return Err(OddRefusal::Shape("line mass"));
    }
    if options.terms == 0 || options.order < 2 * options.terms + 3 {
        return Err(OddRefusal::Shape("the jet order must exceed 2 terms + 2"));
    }
    if !(options.tolerance >= f64::EPSILON && options.tolerance < 1.0) {
        return Err(OddRefusal::Shape(
            "the contour tolerance must lie in [ε, 1)",
        ));
    }
    finite(energy, "the energy")?;
    let mut source = JetSource {
        pes,
        cache: JetCache::new(),
        calls: 0,
    };
    let top = source.jet(line, 0.0, options.order)?;
    let height = top[0];
    if top[2] >= 0.0 {
        return Err(OddRefusal::Shape("the line origin is not a barrier top"));
    }
    let below = energy < height;
    let step = ((height - energy).abs() / (-top[2])).sqrt();
    if !(step > 0.0 && step.is_finite()) {
        return Err(OddRefusal::Coalesced { energy });
    }
    let (turning, centre) = if below {
        let s1 = real_turning(&mut source, line, energy, -1.0, step)?;
        let s2 = real_turning(&mut source, line, energy, 1.0, step)?;
        ((C::new(s1, 0.0), C::new(s2, 0.0)), 0.5 * (s1 + s2))
    } else {
        let z = complex_turning(&top, energy)?;
        ((z.conj(), z), z.re)
    };
    let mut radius = root_radius(&top);
    let samples = if below {
        vec![turning.0.re, turning.1.re, centre]
    } else {
        vec![centre]
    };
    for s in samples {
        radius = radius.min(root_radius(&source.jet(line, s, options.order)?));
    }
    if !radius.is_finite() {
        return Err(OddRefusal::Unbounded { energy });
    }
    let reach = radius * f64::EPSILON.powf(1.0 / (options.order + 1) as f64);
    let shape = if below {
        // Each one-root disc certifies its own end; two two-root discs that
        // each hold the other turning point cover the stadium of half-width
        // `√(ρ² - d²)` and certify all of it.
        let half = 0.5 * (turning.1.re - turning.0.re);
        let mut single = reach;
        let mut double = Some(reach);
        for s in [turning.0.re, turning.1.re] {
            let jet = source.jet(line, s, options.order)?;
            let (one, two) = rouche_discs(&jet, reach);
            single = single.min(one);
            double = match (double, two) {
                (Some(a), Some(b)) if b > 2.0 * half => Some(a.min(b)),
                _ => None,
            };
        }
        let covered = double.map_or(0.0, |rho| (rho * rho - half * half).sqrt());
        let b = single.max(covered);
        if !(b > 0.0 && b.is_finite()) {
            return Err(OddRefusal::Resolution("the Rouché disc"));
        }
        Shape::Stadium {
            s1: turning.0.re,
            s2: turning.1.re,
            b,
        }
    } else {
        // About `centre` the integrand has the turning points at `η` and the
        // jets' singularities at `R`; the circle `r = √(η R)` aliases both
        // like `ρ^n`, `ρ = √(η/R)`, and cuts its Taylor continuation after
        // `ρ^{N+1}`. Past `ρ^{N+1} = tolerance` the contour is refused.
        let inner = turning.1.im;
        let limit = radius * options.tolerance.powf(2.0 / (options.order + 1) as f64);
        if inner > limit {
            return Err(OddRefusal::Reach {
                energy,
                needed: inner,
                radius: limit,
            });
        }
        let ratio = (inner / radius).sqrt();
        let count = (f64::EPSILON.ln() / ratio.ln()).ceil();
        if !(count >= 1.0 && count < (1u64 << f64::MANTISSA_DIGITS) as f64) {
            return Err(OddRefusal::Resolution("the circle node count"));
        }
        Shape::Circle {
            centre,
            r: (inner * radius).sqrt(),
            nodes: count as usize,
        }
    };
    let contour = Contour {
        line,
        energy,
        options,
        shape,
        below,
    };
    let (values, spread, period, nodes) = adaptive_contour(&contour, &mut source)?;
    Ok(Periods {
        energy,
        values,
        spread,
        period,
        turning,
        offset: match contour.shape {
            Shape::Stadium { b, .. } => b,
            Shape::Circle { r, .. } => r,
        },
        nodes,
        jets: source.calls,
    })
}

type ContourResult = (Vec<f64>, Vec<f64>, f64, usize);

/// One contour pass: `Σ S_{2n-1} dz`, `Σ m/S_{-1} dz`, the jet-truncation
/// and rounding sums, and the zero count of `Q` inside.
struct Pass {
    sums: Vec<C>,
    period: C,
    truncation: Vec<f64>,
    rounding: Vec<f64>,
    zeros: f64,
}

/// Doubles the nodes until every `Φ_{2k}` still refined changes by no more
/// than its jet-truncation and rounding estimate. A doubling that does not
/// halve an unsettled change, slower than any first-order rule, drops that
/// period and every higher one; the periods returned are the longest prefix
/// that converged. A stalled `Φ_0` refuses.
fn adaptive_contour<P: Pes>(
    contour: &Contour<'_, '_>,
    source: &mut JetSource<'_, P>,
) -> Result<ContourResult, OddRefusal> {
    let mut kept = contour.options.terms + 1;
    let mut level = 0u32;
    let mut coarse = contour_pass(contour, source, level)?;
    let mut previous: Option<Vec<f64>> = None;
    loop {
        level += 1;
        let fine = contour_pass(contour, source, level)?;
        let change: Vec<f64> = (0..kept)
            .map(|k| (fine.sums[k] - coarse.sums[k]).norm())
            .collect();
        let floor: Vec<f64> = (0..kept)
            .map(|k| fine.truncation[k] + fine.rounding[k] + coarse.rounding[k])
            .collect();
        if let Some(previous) = &previous {
            let stalled = (0..kept).find(|&k| {
                change[k] > floor[k] && (change[k].is_nan() || change[k] > 0.5 * previous[k])
            });
            if let Some(k) = stalled {
                if k == 0 {
                    return Err(OddRefusal::Quadrature {
                        energy: contour.energy,
                        term: k,
                        change: change[k],
                        floor: floor[k],
                    });
                }
                kept = k;
            }
        }
        if (0..kept).all(|k| change[k] <= floor[k]) {
            let distance = (fine.zeros - 2.0).abs();
            if distance.is_nan() || distance >= 0.5 {
                return Err(OddRefusal::Winding {
                    energy: contour.energy,
                    zeros: fine.zeros,
                });
            }
            let orientation = if (fine.sums[0].re > 0.0) == contour.below {
                1.0
            } else {
                -1.0
            };
            let mut values = Vec::with_capacity(kept);
            let mut spread = Vec::with_capacity(kept);
            for k in 0..kept {
                values.push(finite(fine.sums[k].re * orientation, "a period")?);
                spread.push(finite(
                    change[k] + floor[k] + fine.sums[k].im.abs(),
                    "a period spread",
                )?);
            }
            let period = finite(fine.period.re * orientation, "the period")?;
            let nodes = contour_nodes(&contour.shape, level)?.len();
            return Ok((values, spread, period, nodes));
        }
        previous = Some(change[..kept].to_vec());
        coarse = fine;
    }
}

fn contour_pass<P: Pes>(
    contour: &Contour<'_, '_>,
    source: &mut JetSource<'_, P>,
    level: u32,
) -> Result<Pass, OddRefusal> {
    let Contour {
        line,
        energy,
        options,
        shape,
        ..
    } = *contour;
    let terms = options.terms;
    let upto = 2 * terms + 1;
    // Two orders fewer: one coefficient of each parity, so a jet with
    // vanishing odd or even terms still shows its truncation.
    let probe = options.order - 2;
    let scale = 2.0 * line.mass;
    let mut pass = Pass {
        sums: vec![C::new(0.0, 0.0); terms + 1],
        period: C::new(0.0, 0.0),
        truncation: vec![0.0; terms + 1],
        rounding: vec![0.0; terms + 1],
        zeros: 0.0,
    };
    let mut winding = C::new(0.0, 0.0);
    let mut previous: Option<C> = None;
    let mut first: Option<C> = None;
    for node in contour_nodes(&shape, level)? {
        let jet = source.jet(line, node.z.re, options.order)?;
        let radius = root_radius(&jet);
        if node.z.im.abs() >= radius {
            return Err(OddRefusal::Reach {
                energy,
                needed: node.z.im.abs(),
                radius,
            });
        }
        let evaluate = |keep: usize, nudge: f64| -> (Vec<C>, C, C) {
            let b = shifted(&jet, node.z.im, upto, keep);
            let mut q: Vec<C> = b.iter().map(|value| *value * scale).collect();
            q[0] -= energy * scale;
            q[0] += nudge;
            let value = q[0];
            let slope = q[1];
            (odd_riccati(&q, terms), value, slope)
        };
        // `Q(z) = 2m (V - E)` cancels; its rounding is that of the order-`N`
        // Taylor shift of `V` and of `E`.
        let shift_magnitude = jet
            .iter()
            .rev()
            .fold(0.0, |sum, value| sum * node.z.im.abs() + value.abs());
        let nudge =
            scale * f64::EPSILON * ((options.order + 1) as f64 * shift_magnitude + energy.abs());
        let (mut odd, q0, q1) = evaluate(options.order, 0.0);
        let (mut odd_probe, _, _) = evaluate(probe, 0.0);
        let (mut odd_nudged, _, _) = evaluate(options.order, nudge);
        if odd.len() != terms + 1 || odd_probe.len() != terms + 1 || odd_nudged.len() != terms + 1 {
            return Err(OddRefusal::Shape("the Riccati series is too short"));
        }
        if q0.norm() == 0.0 {
            return Err(OddRefusal::NotFinite("Q vanished on the contour"));
        }
        let flip = match previous {
            Some(prev) => (odd[0] - prev).norm() > (odd[0] + prev).norm(),
            None => false,
        };
        if flip {
            for value in odd.iter_mut().chain(odd_probe.iter_mut()) {
                *value = -*value;
            }
        }
        if (odd_nudged[0] - odd[0]).norm() > (odd_nudged[0] + odd[0]).norm() {
            for value in odd_nudged.iter_mut() {
                *value = -*value;
            }
        }
        if first.is_none() {
            first = Some(odd[0]);
        }
        previous = Some(odd[0]);
        for k in 0..=terms {
            pass.sums[k] += odd[k] * node.dz;
            pass.truncation[k] += ((odd[k] - odd_probe[k]) * node.dz).norm();
            pass.rounding[k] += ((odd_nudged[k] - odd[k]) * node.dz).norm()
                + (options.order + 1) as f64 * f64::EPSILON * (odd[k] * node.dz).norm();
        }
        pass.period += node.dz * line.mass / odd[0];
        winding += node.dz * q1 / q0;
    }
    if let (Some(start), Some(end)) = (first, previous) {
        if (end - start).norm() > (end + start).norm() {
            return Err(OddRefusal::Shape("the branch of √Q did not close"));
        }
    }
    let finite_sums = pass
        .sums
        .iter()
        .chain([&pass.period, &winding])
        .all(|value| value.re.is_finite() && value.im.is_finite());
    if !finite_sums {
        return Err(OddRefusal::NotFinite("a contour sum"));
    }
    pass.zeros = (winding / C::new(0.0, 2.0 * PI)).re;
    Ok(pass)
}

/// How the phase series `Σ Φ_{2n}` is summed.
#[derive(Debug, Clone, Copy)]
pub enum PhaseSum {
    /// `Φ_0 + … + Φ_{2(terms-1)}`. The spread is numerical; the first
    /// omitted term, when computed, is reported apart as the truncation.
    Truncated { terms: usize },
    /// The median of the two lateral Borel–Padé sums of the series in `ħ²`
    /// ([`median_borel_pade`] with stride 2 and the period spreads as the
    /// coefficient errors), over the leading `Φ_{2n}` whose spread is below
    /// their size. An estimate, never a bound.
    MedianBorelPade,
}

/// A summed phase at one energy.
#[derive(Debug, Clone, Copy)]
pub struct Phase {
    pub value: f64,
    /// Observed spread: period spreads plus, for the median sum, the change
    /// from one coefficient fewer, the ray quadrature and the lateral
    /// imaginary part.
    pub spread: f64,
    /// `Im` of the upper lateral sum (zero for a truncation).
    pub lateral: f64,
    /// `|Φ_{2 terms}|`, the first omitted term of a truncation. `None` when
    /// it was not computed, and for the median sum, which omits no term.
    pub truncation: Option<f64>,
}

/// Sum the periods.
pub fn sum_phase(periods: &Periods, sum: PhaseSum) -> Result<Phase, OddRefusal> {
    match sum {
        PhaseSum::Truncated { terms } => {
            if terms == 0 {
                return Err(OddRefusal::Shape("truncation order"));
            }
            if terms > periods.values.len() {
                return Err(OddRefusal::Shape(
                    "the truncation needs more periods than converged",
                ));
            }
            let value: f64 = periods.values[..terms].iter().sum();
            let spread: f64 = periods.spread[..terms].iter().sum();
            Ok(Phase {
                value,
                spread,
                lateral: 0.0,
                truncation: periods.values.get(terms).map(|next| next.abs()),
            })
        }
        PhaseSum::MedianBorelPade => {
            let used = periods
                .values
                .iter()
                .zip(&periods.spread)
                .take_while(|(value, spread)| **spread < value.abs())
                .count();
            let median: MedianSum =
                median_borel_pade(&periods.values[..used], &periods.spread[..used], 2)?;
            let mut spread: f64 = periods.spread[..used].iter().sum();
            if let Some(previous) = median.previous {
                spread += (median.median - previous).abs();
            }
            spread += median.quadrature + median.lateral.abs();
            Ok(Phase {
                value: median.median,
                spread,
                lateral: median.lateral,
                truncation: None,
            })
        }
    }
}

/// How a summed phase becomes a transmission probability.
#[derive(Debug, Clone, Copy)]
pub enum Connection {
    /// `P = 1/(1 + e^W)`.
    Weber,
    /// `P = (cosh T - cosh D)/(cosh T + cosh(W + T))`, `T, D = 2π(a_r k_r ± a_p k_p)`,
    /// `k = √(2m (E - V_∞))`, with the two tail decay lengths. Exact for
    /// the Eckart class given the exact phase.
    ExponentialTails { reactant: f64, product: f64 },
}

/// The reactant and product asymptotes of `V` along the line.
#[derive(Debug, Clone, Copy)]
pub struct Asymptotes {
    /// `V` as `s → -∞`.
    pub reactant: f64,
    /// `V` as `s → +∞`.
    pub product: f64,
}

/// `ln P` and `∂ ln P / ∂W`.
fn log_transmission(
    connection: Connection,
    phase: f64,
    energy: f64,
    asymptotes: Asymptotes,
    mass: f64,
) -> Result<(f64, f64), OddRefusal> {
    match connection {
        Connection::Weber => {
            let log = -softplus(phase);
            let complement = if phase > 0.0 {
                1.0 / (1.0 + (-phase).exp())
            } else {
                phase.exp() / (1.0 + phase.exp())
            };
            Ok((finite(log, "ln P")?, -complement))
        }
        Connection::ExponentialTails { reactant, product } => {
            let kr = (2.0 * mass * (energy - asymptotes.reactant)).sqrt();
            let kp = (2.0 * mass * (energy - asymptotes.product)).sqrt();
            let ar = 2.0 * PI * reactant * kr;
            let ap = 2.0 * PI * product * kp;
            if !(ar > 0.0 && ap > 0.0) {
                return Err(OddRefusal::Shape("the energy is below an asymptote"));
            }
            let t = ar + ap;
            let numerator =
                std::f64::consts::LN_2 + log_sinh_positive(ar) + log_sinh_positive(ap);
            let shape = phase + t;
            let denominator = log_add_exp_certified(log_cosh(t), log_cosh(shape));
            let derivative = if shape == 0.0 {
                0.0
            } else {
                -shape.signum() * (log_sinh_positive(shape.abs()) - denominator).exp()
            };
            Ok((
                finite(numerator - denominator, "ln P")?,
                finite(derivative, "∂ ln P")?,
            ))
        }
    }
}

/// Decay length `a` of `V - V_∞ ∝ exp(-|s|/a)` on side `side` (`±1`).
///
/// `a(σ) = -(V - V_∞)/∂_σ V` is formed at `σ = σ_0, σ_0 + a, …` (each step
/// at most doubling `σ`); its error falls like `e^{-σ/a}`, so the sequence is
/// Aitken-extrapolated and returned once two extrapolates agree to
/// `tolerance`, with their difference. A sequence whose differences stop
/// contracting is accepted only if they are already below `tolerance`. A
/// tail whose `V - V_∞` falls to where the subtraction's rounding
/// `ε (|V| + |V_∞|)` exceeds `tolerance` of it first is refused.
pub fn tail_length<P: Pes>(
    pes: &mut P,
    line: &Line<'_>,
    side: f64,
    asymptote: f64,
    start: f64,
    tolerance: f64,
) -> Result<(f64, f64), OddRefusal> {
    if side.abs() != 1.0 {
        return Err(OddRefusal::Shape("the tail side must be ±1"));
    }
    if !(start > 0.0 && start.is_finite()) {
        return Err(OddRefusal::Shape("the tail start must be positive"));
    }
    if !(tolerance > 0.0 && tolerance < 1.0) {
        return Err(OddRefusal::Shape("the tail tolerance must lie in (0, 1)"));
    }
    finite(asymptote, "the asymptote")?;
    let mut jets = 0u64;
    let mut sigma = start;
    let mut lengths: Vec<f64> = Vec::new();
    let mut extrapolates: Vec<f64> = Vec::new();
    loop {
        if !sigma.is_finite() {
            return Err(OddRefusal::Tail {
                side: side as i8,
                reason: "the tail left the f64 range before its decay length settled",
            });
        }
        let jet = line_jet(pes, line, side * sigma, 1, &mut jets)?;
        let gap = jet[0] - asymptote;
        let slope = side * jet[1];
        if f64::EPSILON * (jet[0].abs() + asymptote.abs()) > tolerance * gap.abs() {
            return Err(OddRefusal::Tail {
                side: side as i8,
                reason: "the tail reached roundoff before its decay length settled",
            });
        }
        if slope == 0.0 || gap / slope >= 0.0 {
            return Err(OddRefusal::Tail {
                side: side as i8,
                reason: "the potential does not approach its asymptote monotonically",
            });
        }
        let length = -gap / slope;
        lengths.push(length);
        let n = lengths.len();
        if n >= 3 {
            let (l0, l1, l2) = (lengths[n - 3], lengths[n - 2], lengths[n - 1]);
            let (d1, d2) = (l1 - l0, l2 - l1);
            if d2 != 0.0 && d1 != 0.0 {
                let ratio = d2 / d1;
                if !(ratio > 0.0 && ratio < 1.0) {
                    let settled = tolerance * l2.abs();
                    if d1.abs() <= settled && d2.abs() <= settled {
                        return Ok((finite(l2, "the decay length")?, d1.abs() + d2.abs()));
                    }
                    return Err(OddRefusal::Tail {
                        side: side as i8,
                        reason: "the decay length does not converge geometrically",
                    });
                }
            }
            let denominator = d2 - d1;
            let extrapolate = if denominator == 0.0 {
                l2
            } else {
                l2 - d2 * d2 / denominator
            };
            if let Some(previous) = extrapolates.last() {
                let change = (extrapolate - previous).abs();
                if change <= tolerance * extrapolate.abs() {
                    return Ok((finite(extrapolate, "the decay length")?, change));
                }
            }
            extrapolates.push(extrapolate);
        }
        sigma += length.min(sigma);
    }
}

/// Settings of [`odd_ln_kappa`].
#[derive(Debug, Clone, Copy)]
pub struct ThermalOptions {
    pub contour: ContourOptions,
    pub sum: PhaseSum,
    pub connection: Connection,
    /// Relative Kronrod-minus-Gauss target of the energy integral. Panels
    /// are not split below the integrand's own propagated phase spread, which
    /// is reported in [`OddRate::phase_spread`]. The integral stops at
    /// `E = V‡ + ln(1/tolerance)/β`, where the Boltzmann factor has fallen
    /// to `tolerance`, or lower where the contour first refuses on reach
    /// above the top (`E_cut`).
    pub tolerance: f64,
}

impl Default for ThermalOptions {
    fn default() -> Self {
        Self {
            contour: ContourOptions::default(),
            sum: PhaseSum::MedianBorelPade,
            connection: Connection::Weber,
            tolerance: 1.0e-10,
        }
    }
}

/// `ln κ` of the summed phase and its observed spreads. An estimate.
#[derive(Debug, Clone, Copy)]
pub struct OddRate {
    pub log_kappa: f64,
    /// Boltzmann mean of `|∂ ln P/∂W| × phase spread`.
    pub phase_spread: f64,
    /// Boltzmann mean of `|∂ ln P/∂W| × |first omitted Φ|` for a truncation;
    /// `None` when that term was not computed and for the median sum. A
    /// linear indicator of the truncation, not a bound.
    pub truncation_spread: Option<f64>,
    /// `|K15 - G7|` of the energy integral, relative.
    pub quadrature_spread: f64,
    /// Above `E_cut`, `P` is frozen at `P(E_cut)`; since `0 ≤ P ≤ 1` the
    /// relative error of that piece is at most this.
    pub cutoff_spread: f64,
    /// `E_cut - V‡`.
    pub cutoff: f64,
    /// Largest `|Im|` of a lateral sum at a node.
    pub lateral: f64,
    pub energies: usize,
    pub jets: u64,
}

/// One integrand value: `ln`, the propagated phase spread and the
/// truncation indicator, the latter `None` when not computed.
type Sample = (f64, f64, Option<f64>);

struct PanelSum {
    log_scale: f64,
    kronrod: f64,
    gauss: f64,
    spread: f64,
    truncation: Option<f64>,
}

fn panel_sum<F>(left: f64, right: f64, integrand: &mut F) -> Result<PanelSum, OddRefusal>
where
    F: FnMut(f64) -> Result<Sample, OddRefusal>,
{
    let half = 0.5 * (right - left);
    let centre = 0.5 * (right + left);
    let mut samples = Vec::with_capacity(15);
    for (x, wk, wg) in gk15() {
        let (log, spread, truncation) = integrand(centre + half * x)?;
        samples.push((log, wk * half, wg * half, spread, truncation));
    }
    let log_scale = samples
        .iter()
        .map(|sample| sample.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut kronrod = 0.0;
    let mut gauss = 0.0;
    let mut spread = 0.0;
    let mut truncation = Some(0.0);
    for (log, wk, wg, s, t) in samples {
        let value = (log - log_scale).exp();
        kronrod += wk * value;
        gauss += wg * value;
        spread += wk * value * s;
        truncation = truncation.zip(t).map(|(sum, t)| sum + wk * value * t);
    }
    Ok(PanelSum {
        log_scale,
        kronrod,
        gauss,
        spread,
        truncation,
    })
}

/// Thermal `ln κ = ln β + ln ∫ e^{-β(E - V‡)} P(E) dE` from the summed odd
/// phase on a line, normalised by classical TST as in
/// [`crate::quantum_rate::exact_eckart_rate`].
///
/// The integral runs from the higher asymptote, in `w = √(E - E_th)`, by
/// adaptive Gauss–Kronrod 7/15 from one panel. Every node calls
/// [`odd_periods`]. A panel too narrow to split refuses.
pub fn odd_ln_kappa<P: Pes>(
    pes: &mut P,
    line: &Line<'_>,
    asymptotes: Asymptotes,
    beta: f64,
    options: &ThermalOptions,
) -> Result<OddRate, OddRefusal> {
    if !(beta > 0.0 && beta.is_finite()) {
        return Err(OddRefusal::Shape("β must be positive"));
    }
    if !(options.tolerance > 0.0 && options.tolerance < 1.0) {
        return Err(OddRefusal::Shape("the tolerance must lie in (0, 1)"));
    }
    finite(asymptotes.reactant, "the reactant asymptote")?;
    finite(asymptotes.product, "the product asymptote")?;
    let mut jets = 0u64;
    let height = line_jet(pes, line, 0.0, 2, &mut jets)?[0];
    let threshold = asymptotes.reactant.max(asymptotes.product);
    if height <= threshold {
        return Err(OddRefusal::Shape("the top is not above the asymptotes"));
    }
    let mut energies = 0usize;
    let mut lateral = 0.0f64;
    let log_p_at = |pes: &mut P,
                    energy: f64,
                    jets: &mut u64,
                    energies: &mut usize,
                    lateral: &mut f64|
     -> Result<Sample, OddRefusal> {
        let periods = odd_periods(pes, line, energy, &options.contour)?;
        *jets += periods.jets;
        *energies += 1;
        let phase = sum_phase(&periods, options.sum)?;
        *lateral = lateral.max(phase.lateral.abs());
        let (log_p, slope) = log_transmission(
            options.connection,
            phase.value,
            energy,
            asymptotes,
            line.mass,
        )?;
        Ok((
            log_p,
            slope.abs() * phase.spread,
            phase.truncation.map(|term| slope.abs() * term),
        ))
    };
    let mut top = height - options.tolerance.ln() / beta;
    match log_p_at(pes, top, &mut jets, &mut energies, &mut lateral) {
        Ok(_) => {}
        Err(OddRefusal::Reach { .. }) => {
            // Moving `E_cut` by `δ` moves the frozen tail by `β δ` of itself.
            let mut good = height;
            let mut bad = top;
            while beta * (bad - good) > options.tolerance {
                let middle = 0.5 * (good + bad);
                if !(middle > good && middle < bad) {
                    break;
                }
                match log_p_at(pes, middle, &mut jets, &mut energies, &mut lateral) {
                    Ok(_) => good = middle,
                    Err(OddRefusal::Reach { .. }) => bad = middle,
                    Err(other) => return Err(other),
                }
            }
            if good <= height {
                return Err(OddRefusal::Cutoff { energy: bad });
            }
            top = good;
        }
        Err(other) => return Err(other),
    }
    let (log_p_cut, _, _) = log_p_at(pes, top, &mut jets, &mut energies, &mut lateral)?;
    let w_max = (top - threshold).sqrt();
    let mut integrand = |w: f64| -> Result<Sample, OddRefusal> {
        let energy = threshold + w * w;
        let (log_p, spread, truncation) =
            log_p_at(pes, energy, &mut jets, &mut energies, &mut lateral)?;
        let log = (2.0 * w).ln() - beta * (energy - height) + log_p;
        Ok((finite(log, "the thermal integrand")?, spread, truncation))
    };
    let mut panels: Vec<(f64, f64, PanelSum)> =
        vec![(0.0, w_max, panel_sum(0.0, w_max, &mut integrand)?)];
    loop {
        let log_scale = panels
            .iter()
            .map(|panel| panel.2.log_scale)
            .fold(f64::NEG_INFINITY, f64::max);
        let weight = |panel: &(f64, f64, PanelSum)| (panel.2.log_scale - log_scale).exp();
        let mut total = 0.0;
        let mut error = 0.0;
        let mut noise = 0.0;
        let mut worst = (0usize, f64::NEG_INFINITY);
        for (index, panel) in panels.iter().enumerate() {
            let factor = weight(panel);
            total += panel.2.kronrod * factor;
            let panel_error = (panel.2.kronrod - panel.2.gauss).abs() * factor;
            error += panel_error;
            noise += panel.2.spread * factor;
            if panel_error > worst.1 {
                worst = (index, panel_error);
            }
        }
        let floor = (options.tolerance * total).max(noise);
        if error <= floor {
            let phase_spread = noise / total;
            let truncation_spread = panels
                .iter()
                .map(|panel| panel.2.truncation.map(|t| t * weight(panel)))
                .sum::<Option<f64>>()
                .map(|sum| sum / total);
            let tail = (-beta * (top - height) - beta.ln() - log_scale).exp();
            let p_cut = log_p_cut.exp();
            let integral = total + p_cut * tail;
            let log_kappa = beta.ln() + log_scale + integral.ln();
            return Ok(OddRate {
                log_kappa: finite(log_kappa, "ln κ")?,
                phase_spread: phase_spread * total / integral,
                truncation_spread: truncation_spread.map(|t| t * total / integral),
                quadrature_spread: error / integral,
                cutoff_spread: p_cut.max(1.0 - p_cut) * tail / integral,
                cutoff: top - height,
                lateral,
                energies,
                jets,
            });
        }
        let (left, right, _) = panels.swap_remove(worst.0);
        let middle = 0.5 * (left + right);
        if !(middle > left && middle < right) {
            return Err(OddRefusal::Resolution("an energy-integral panel"));
        }
        let first = panel_sum(left, middle, &mut integrand)?;
        let second = panel_sum(middle, right, &mut integrand)?;
        panels.push((left, middle, first));
        panels.push((middle, right, second));
    }
}

/// The thermal energy `E*` where `τ(E*) = β`, by bisection between `low`
/// and the top to `f64` resolution, and the periods at the last midpoint.
pub fn instanton_periods<P: Pes>(
    pes: &mut P,
    line: &Line<'_>,
    beta: f64,
    low: f64,
    options: &ContourOptions,
) -> Result<Periods, OddRefusal> {
    if !(beta > 0.0 && beta.is_finite()) {
        return Err(OddRefusal::Shape("β must be positive"));
    }
    let mut jets = 0u64;
    let height = line_jet(pes, line, 0.0, 2, &mut jets)?[0];
    if low.is_nan() || low >= height {
        return Err(OddRefusal::Shape(
            "the lowest energy must lie below the top",
        ));
    }
    let mut lower = low;
    let mut upper = height;
    let at_low = odd_periods(pes, line, lower, options)?;
    if at_low.period < beta {
        return Err(OddRefusal::Shape("τ at the lowest energy is below β"));
    }
    let mut best = at_low;
    loop {
        let middle = 0.5 * (lower + upper);
        if !(middle > lower && middle < upper) {
            return Ok(best);
        }
        let periods = odd_periods(pes, line, middle, options)?;
        if periods.period > beta {
            lower = middle;
        } else {
            upper = middle;
        }
        best = periods;
    }
}

/// `ln Γ(1 + z)` for `|z| < 1` from `-γ z + Σ_{k≥2} ζ(k) (-z)^k / k`,
/// summed until a term no longer changes the sum, and `Σ |term|`.
fn ln_gamma_one_plus(z: C) -> Result<(C, f64), OddRefusal> {
    if z.norm().is_nan() || z.norm() >= 1.0 {
        return Err(OddRefusal::Shape("the ln Γ series needs |z| < 1"));
    }
    let mut sum = C::new(-EULER_GAMMA, 0.0) * z;
    let mut magnitude = sum.norm();
    let mut power = -z;
    let mut k = 2;
    loop {
        power *= -z;
        let term = power * (zeta(k) / k as f64);
        let next = sum + term;
        magnitude += term.norm();
        if next == sum {
            return Ok((sum, magnitude));
        }
        sum = next;
        k += 1;
    }
}

/// `ψ(1 + z) = -γ + Σ_{k≥2} (-1)^k ζ(k) z^{k-1}` for `|z| < 1`, summed
/// until a term no longer changes the sum.
fn digamma_one_plus(z: C) -> Result<C, OddRefusal> {
    if z.norm().is_nan() || z.norm() >= 1.0 {
        return Err(OddRefusal::Shape("the ψ series needs |z| < 1"));
    }
    let mut sum = C::new(-EULER_GAMMA, 0.0);
    let mut power = C::new(1.0, 0.0);
    let mut k = 2;
    loop {
        power *= -z;
        let next = sum - power * zeta(k);
        if next == sum {
            return Ok(sum);
        }
        sum = next;
        k += 1;
    }
}

/// `ζ(k)`, `k ≥ 2`, by Euler–Maclaurin at `N = 12` through `B_12`. The first
/// omitted term, `B_14 (k)_{13} / (14! N^{k+13})`, is below `10^{-16} ζ(k)`
/// at `k = 2` and falls with `k`.
fn zeta(k: usize) -> f64 {
    let s = k as f64;
    let n = 12.0f64;
    let mut sum = 0.0;
    for m in 1..12 {
        sum += (m as f64).powf(-s);
    }
    sum += n.powf(1.0 - s) / (s - 1.0) + 0.5 * n.powf(-s);
    let bernoulli = [
        1.0 / 6.0,
        -1.0 / 30.0,
        1.0 / 42.0,
        -1.0 / 30.0,
        5.0 / 66.0,
        -691.0 / 2730.0,
    ];
    let mut rising = s;
    let mut factorial = 2.0;
    let mut power = n.powf(-s - 1.0);
    for (j, b) in bernoulli.iter().enumerate() {
        sum += b / factorial * rising * power;
        let next = 2 * j + 2;
        rising *= (s + next as f64 - 1.0) * (s + next as f64);
        factorial *= (next + 1) as f64 * (next + 2) as f64;
        power /= n * n;
    }
    sum
}

/// Ground-pair root of the Dunne–Ünsal condition (arXiv:1401.5202, eq. (42)),
///
/// ```text
/// (1/Γ(-ν)) (e^{±iπ} 2/g²)^{-ν} = -ξ H_0,   ν = δν,
/// ```
///
/// for `N = 0` with `H_0` held at its `ν = 0` value. `sign = ±1` picks the
/// continuation of `g²`, `σ_± = ln(2/g²) ± iπ` (their eq. (49)). The left
/// side is `-δν e^{-σ δν} / Γ(1 - δν)`; Newton uses
/// `∂ = -e^{-σ δν}/Γ(1-δν) (1 - σ δν + δν ψ(1 - δν))`. Nothing in the
/// `ln(2/g²)` tower is truncated. The root is the trans-series of their
/// eq. (52) summed, and `Im δν = ±π (Re δν)² + O(ξ³)` (eq. (47)).
///
/// Newton stops when the residual is inside the rounding the exponent
/// `σ δν + ln Γ(1 - δν)` passes to `e^{…}`, and refuses if a step fails to
/// shrink first or an iterate leaves `|δν| < 1`, where the series hold.
pub fn weber_ground_shift(
    xi: f64,
    h0: f64,
    coupling_squared: f64,
    sign: f64,
) -> Result<C, OddRefusal> {
    if !(xi > 0.0
        && xi.is_finite()
        && coupling_squared > 0.0
        && coupling_squared.is_finite()
        && h0.is_finite()
        && sign.abs() == 1.0)
    {
        return Err(OddRefusal::Shape("Weber condition inputs"));
    }
    let sigma = C::new((2.0 / coupling_squared).ln(), sign * PI);
    let target = C::new(xi * h0, 0.0);
    let mut x = target;
    let mut previous = f64::INFINITY;
    loop {
        let (log_gamma, log_gamma_magnitude) = ln_gamma_one_plus(-x)?;
        let base = (-sigma * x - log_gamma).exp();
        let value = x * base - target;
        let noise = f64::EPSILON
            * (((sigma * x).norm() + log_gamma_magnitude + 2.0) * (x * base).norm()
                + target.norm());
        if !(value.re.is_finite() && value.im.is_finite()) {
            return Err(OddRefusal::NotFinite("the Weber root"));
        }
        if value.norm() <= noise {
            return Ok(x);
        }
        let slope = base * (C::new(1.0, 0.0) - sigma * x + x * digamma_one_plus(-x)?);
        let step = value / slope;
        if step.norm().is_nan() || step.norm() >= previous {
            return Err(OddRefusal::Iteration("the Weber root"));
        }
        previous = step.norm();
        x -= step;
    }
}

/// Asymmetric Eckart barrier `V = A σ + B σ (1 - σ)`, `σ = 1/(1 + e^{-x/a})`.
///
/// A one-dimensional toy with exact interval Taylor jets; `1 - σ` is formed
/// as `1/(1 + e^{x/a})` so both tails keep their relative precision. The symmetric
/// barrier `V_0 sech²(x/w)` is `A = 0`, `B = 4 V_0`, `a = w/2`.
#[derive(Debug, Clone, Copy)]
pub struct LogisticEckart {
    pub asymptote: f64,
    pub shape: f64,
    pub length: f64,
}

impl LogisticEckart {
    /// The top `x*`, `σ* = (A + B)/(2B)`.
    pub fn top(&self) -> f64 {
        let sigma = (self.asymptote + self.shape) / (2.0 * self.shape);
        self.length * (sigma / (1.0 - sigma)).ln()
    }

    pub fn height(&self) -> f64 {
        (self.asymptote + self.shape).powi(2) / (4.0 * self.shape)
    }

    fn sigma(&self, x: f64) -> f64 {
        1.0 / (1.0 + (-x / self.length).exp())
    }
}

fn interval_mul(a: &[Interval], b: &[Interval]) -> Vec<Interval> {
    let mut out = vec![Interval::ZERO; a.len()];
    for i in 0..a.len() {
        for j in 0..=i {
            out[i] += a[j] * b[i - j];
        }
    }
    out
}

fn interval_reciprocal(d: &[Interval]) -> Vec<Interval> {
    let mut out = vec![Interval::ZERO; d.len()];
    let inverse = Interval::ONE / d[0];
    for i in 0..d.len() {
        let mut sum = if i == 0 {
            Interval::ONE
        } else {
            Interval::ZERO
        };
        for j in 1..=i {
            sum -= d[j] * out[i - j];
        }
        out[i] = sum * inverse;
    }
    out
}

fn interval_exp(u: &[Interval]) -> Vec<Interval> {
    let mut out = vec![Interval::ZERO; u.len()];
    out[0] = u[0].exp();
    for k in 1..u.len() {
        let mut sum = Interval::ZERO;
        for j in 1..=k {
            sum += Interval::new(j as f64, j as f64) * u[j] * out[k - j];
        }
        out[k] = sum / Interval::new(k as f64, k as f64);
    }
    out
}

fn exact(value: f64) -> Interval {
    Interval::new(value, value)
}

fn one_dimensional<'a>(x: &'a [f64], v: &'a [f64]) -> Result<(f64, f64), TaylorRefusal> {
    if x.len() != 1 || v.len() != 1 {
        return Err(TaylorRefusal::Shape("the toy barrier is one-dimensional"));
    }
    Ok((x[0], v[0]))
}

impl Pes for LogisticEckart {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, 1, "the toy barrier is one-dimensional");
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = Vec::with_capacity(n_geom);
        let mut hessian = Vec::with_capacity(n_geom);
        let (a, b) = (self.asymptote, self.shape);
        for x in &xs[..n_geom] {
            let s = self.sigma(*x);
            let r = self.sigma(-*x);
            let ds = s * r / self.length;
            let dds = ds * (r - s) / self.length;
            energy.push(a * s + b * s * r);
            gradient.push((a + b * (r - s)) * ds);
            hessian.push((a + b * (r - s)) * dds - 2.0 * b * ds * ds);
        }
        PesDeriv {
            energy,
            gradient: (deriv >= 1).then_some(gradient),
            hessian: (deriv >= 2).then_some(hessian),
        }
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<Interval>, TaylorRefusal> {
        let (x, v) = one_dimensional(x, v)?;
        let length = exact(self.length);
        let mut u = vec![Interval::ZERO; order + 1];
        u[0] = -exact(x) / length;
        if order >= 1 {
            u[1] = -exact(v) / length;
        }
        let logistic = |u: &[Interval]| {
            let mut denominator = interval_exp(u);
            denominator[0] += Interval::ONE;
            interval_reciprocal(&denominator)
        };
        let sigma = logistic(&u);
        let flipped: Vec<Interval> = u.iter().map(|value| -*value).collect();
        let rest = logistic(&flipped);
        let product = interval_mul(&sigma, &rest);
        let (a, b) = (exact(self.asymptote), exact(self.shape));
        Ok(sigma
            .iter()
            .zip(&product)
            .map(|(s, sr)| a * *s + b * *sr)
            .collect())
    }
}

/// Gaussian barrier `V = h exp(-x²)`, a one-dimensional toy whose periods
/// depend on energy at every order.
#[derive(Debug, Clone, Copy)]
pub struct GaussianBarrier {
    pub height: f64,
}

impl Pes for GaussianBarrier {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, 1, "the toy barrier is one-dimensional");
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = Vec::with_capacity(n_geom);
        let mut hessian = Vec::with_capacity(n_geom);
        for x in &xs[..n_geom] {
            let value = self.height * (-x * x).exp();
            energy.push(value);
            gradient.push(-2.0 * x * value);
            hessian.push((4.0 * x * x - 2.0) * value);
        }
        PesDeriv {
            energy,
            gradient: (deriv >= 1).then_some(gradient),
            hessian: (deriv >= 2).then_some(hessian),
        }
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<Interval>, TaylorRefusal> {
        let (x, v) = one_dimensional(x, v)?;
        let (x, v) = (exact(x), exact(v));
        let mut u = vec![Interval::ZERO; order + 1];
        u[0] = -x * x;
        if order >= 1 {
            u[1] = -exact(2.0) * x * v;
        }
        if order >= 2 {
            u[2] = -v * v;
        }
        let height = exact(self.height);
        Ok(interval_exp(&u).into_iter().map(|c| height * c).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantum_rate::{exact_eckart_rate, Eckart};

    fn symmetric(opacity: f64) -> (LogisticEckart, f64, f64) {
        let barrier = Eckart::from_opacity(opacity, 300.0).expect("Eckart");
        (
            LogisticEckart {
                asymptote: 0.0,
                shape: 4.0 * barrier.barrier,
                length: 0.5 * barrier.width,
            },
            barrier.barrier,
            barrier.width,
        )
    }

    #[test]
    fn riccati_reproduces_the_printed_first_correction() {
        let q = [
            C::new(1.3, 0.2),
            C::new(-0.7, 0.1),
            C::new(0.4, -0.3),
            C::new(0.25, 0.0),
        ];
        let odd = odd_riccati(&q, 1);
        let root = q[0].sqrt();
        let d1 = q[1];
        let d2 = q[2] * 2.0;
        let printed = -d1 * d1 * 5.0 / (root.powi(5) * 32.0) + d2 / (root.powi(3) * 8.0);
        assert!((odd[1] - printed).norm() < 1.0e-14 * printed.norm());
    }

    #[test]
    fn symmetric_eckart_periods_are_the_langer_constants() {
        let (mut pes, height, width) = symmetric(12.0);
        let alpha = 12.0;
        let u = PI * PI / (4.0 * alpha * alpha);
        let constants = [
            -alpha * u,
            -alpha * u * u / 4.0,
            -alpha * u.powi(3) / 8.0,
            -5.0 * alpha * u.powi(4) / 64.0,
        ];
        let origin = [0.0];
        let tangent = [1.0];
        let line = Line {
            origin: &origin,
            tangent: &tangent,
            mass: 1.0,
        };
        let _ = width;
        // Above the top the circle may take on the stated Taylor truncation:
        // 1e-9 reaches E/V = 1.001 and refuses 1.5, 1e-6 reaches 1.5.
        let options = |tolerance: f64| ContourOptions {
            tolerance,
            ..ContourOptions::default()
        };
        match odd_periods(&mut pes, &line, 1.5 * height, &options(1.0e-9)) {
            Err(OddRefusal::Reach { .. }) => {}
            other => panic!("E/V 1.5 at 1e-9 should refuse on reach, got {other:?}"),
        }
        for (fraction, tolerance) in [
            (1.0e-4, 1.0e-9),
            (0.01, 1.0e-9),
            (0.2, 1.0e-9),
            (0.7, 1.0e-9),
            (0.999, 1.0e-9),
            (1.001, 1.0e-9),
            (1.5, 1.0e-6),
        ] {
            let energy = fraction * height;
            let periods = odd_periods(&mut pes, &line, energy, &options(tolerance))
                .unwrap_or_else(|refusal| panic!("E/V = {fraction}: {refusal}"));
            let w0 = 2.0 * alpha * (1.0 - fraction.sqrt());
            eprintln!(
                "sym E/V {fraction:<8} W0 {:+.15e} (closed {:+.15e}) Φ2..Φ8 {:+.6e} {:+.6e} {:+.6e} {:+.6e} spread {:.1e} {:.1e} {:.1e} {:.1e} {:.1e} nodes {} jets {}",
                periods.values[0], w0, periods.values[1], periods.values[2], periods.values[3], periods.values[4],
                periods.spread[0], periods.spread[1], periods.spread[2], periods.spread[3], periods.spread[4],
                periods.nodes, periods.jets
            );
            assert!((periods.values[0] - w0).abs() <= periods.spread[0].max(1.0e-9 * w0.abs()));
            for (n, constant) in constants.iter().enumerate() {
                let got = periods.values[n + 1];
                eprintln!(
                    "    Φ_{} error {:.2e} relative {:.2e} spread {:.2e}",
                    2 * (n + 1),
                    (got - constant).abs(),
                    (got - constant).abs() / constant.abs(),
                    periods.spread[n + 1]
                );
                assert!(
                    (got - constant).abs() <= periods.spread[n + 1],
                    "E/V {fraction} Φ_{} = {got:e}, closed {constant:e}",
                    2 * (n + 1)
                );
            }
            let relative =
                |n: usize| (periods.values[n] - constants[n - 1]).abs() / constants[n - 1].abs();
            if tolerance > 1.0e-9 {
                continue;
            }
            assert!(relative(1) < 1.0e-7, "E/V {fraction} Φ_2");
            if (0.01..=1.001).contains(&fraction) {
                assert!(relative(2) < 1.0e-6, "E/V {fraction} Φ_4");
            }
        }
        match odd_periods(&mut pes, &line, 2.5 * height, &options(1.0e-6)) {
            Err(OddRefusal::Reach { .. }) => {}
            other => panic!("E/V 2.5 should refuse on reach, got {other:?}"),
        }
    }

    /// Jet memo so the table configurations share contour work.
    struct Memo<P> {
        inner: P,
        jets: std::collections::HashMap<(Vec<u64>, usize), Vec<Interval>>,
    }

    impl<P: Pes> Pes for Memo<P> {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            self.inner.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn taylor_jet(
            &mut self,
            x: &[f64],
            v: &[f64],
            order: usize,
        ) -> Result<Vec<Interval>, TaylorRefusal> {
            let key = (
                x.iter().chain(v).map(|value| value.to_bits()).collect(),
                order,
            );
            if let Some(jet) = self.jets.get(&key) {
                return Ok(jet.clone());
            }
            let jet = self.inner.taylor_jet(x, v, order)?;
            self.jets.insert(key, jet.clone());
            Ok(jet)
        }

        fn spatial_dimension(&self) -> Option<usize> {
            self.inner.spatial_dimension()
        }

        fn periodic(&self) -> bool {
            self.inner.periodic()
        }

        fn rigid_symmetry(
            &self,
            x: &[f64],
            masses: &[f64],
        ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
            self.inner.rigid_symmetry(x, masses)
        }
    }

    fn memo<P>(inner: P) -> Memo<P> {
        Memo {
            inner,
            jets: std::collections::HashMap::new(),
        }
    }

    /// The asymmetric Eckart of `notes/net-saddle.md`: `V‡ = 1`, `m = 1`,
    /// product asymptote `A`, `2πδ = 2π √(γ²/π² - 1/4)`, `γ = 12`.
    fn asymmetric(a: f64) -> (LogisticEckart, f64) {
        let gamma: f64 = 12.0;
        let shape = 2.0 - a + 2.0 * (1.0 - a).sqrt();
        let l = gamma / (PI * shape.sqrt());
        let beta_c = PI * l * (1.0 + 1.0 / (1.0 - a).sqrt());
        (
            LogisticEckart {
                asymptote: a,
                shape,
                length: l / 2.0f64.sqrt(),
            },
            beta_c,
        )
    }

    const ASYMMETRIC_ROWS: [(f64, f64); 5] = [
        (4.0 / 3.0, 3.345874849710),
        (2.0, 8.001284446301),
        (3.0, 16.938122120740),
        (6.0, 46.732013755472),
        (15.0, 139.286398917899),
    ];

    fn thermal(sum: PhaseSum, connection: Connection, terms: usize) -> ThermalOptions {
        ThermalOptions {
            contour: ContourOptions {
                terms,
                tolerance: 1.0e-9,
                ..ContourOptions::default()
            },
            sum,
            connection,
            tolerance: 1.0e-9,
        }
    }

    fn measured_tails(pes: &mut LogisticEckart, line: &Line<'_>) -> (f64, f64) {
        let reactant = tail_length(pes, line, -1.0, 0.0, 1.0, 1.0e-9).expect("reactant tail");
        let product =
            tail_length(pes, line, 1.0, pes.asymptote, 1.0, 1.0e-9).expect("product tail");
        eprintln!(
            "tails reactant {:.15e} (Δ {:.1e}) product {:.15e} (Δ {:.1e}) exact {:.15e}",
            reactant.0, reactant.1, product.0, product.1, pes.length
        );
        (reactant.0, product.0)
    }

    fn row(
        label: &str,
        pes: &mut impl Pes,
        line: &Line<'_>,
        asymptotes: Asymptotes,
        beta: f64,
        exact: f64,
        options: &ThermalOptions,
    ) -> Result<f64, OddRefusal> {
        let start = std::time::Instant::now();
        let rate = odd_ln_kappa(pes, line, asymptotes, beta, options);
        let seconds = start.elapsed().as_secs_f64();
        match rate {
            Ok(rate) => {
                let gap = rate.log_kappa - exact;
                eprintln!(
                    "{label:<34} ln κ {:+.12e} exact {exact:+.12e} gap {:+.3e} ({:+.2} bars) phase spread {:.1e} truncation {} quad {:.1e} cutoff {:.1e} at E-V‡ {:.3} lateral {:.1e} energies {} jets {} {seconds:.2} s",
                    rate.log_kappa, gap, gap / 1.0e-4, rate.phase_spread, rate.truncation_spread.map_or("not computed".to_string(), |t| format!("{t:.1e}")), rate.quadrature_spread, rate.cutoff_spread, rate.cutoff, rate.lateral, rate.energies, rate.jets
                );
                Ok(gap)
            }
            Err(refusal) => {
                eprintln!("{label:<34} refused: {refusal} ({seconds:.2} s)");
                Err(refusal)
            }
        }
    }

    fn table_configurations() -> Vec<(String, PhaseSum, usize)> {
        vec![
            ("Φ0".into(), PhaseSum::Truncated { terms: 1 }, 4),
            ("Φ0+Φ2".into(), PhaseSum::Truncated { terms: 2 }, 4),
            ("Φ0..Φ4".into(), PhaseSum::Truncated { terms: 3 }, 4),
            ("Φ0..Φ6".into(), PhaseSum::Truncated { terms: 4 }, 4),
            (
                "median Borel–Padé Φ0..Φ8".into(),
                PhaseSum::MedianBorelPade,
                4,
            ),
        ]
    }

    #[test]
    fn asymmetric_eckart_rate_with_phi4_is_inside_the_bar() {
        let (toy, beta_c) = asymmetric(0.25);
        let origin = [toy.top()];
        let tangent = [1.0];
        let line = Line {
            origin: &origin,
            tangent: &tangent,
            mass: 1.0,
        };
        let asymptotes = Asymptotes {
            reactant: 0.0,
            product: 0.25,
        };
        let mut toy = toy;
        let (reactant, product) = measured_tails(&mut toy, &line);
        let connection = Connection::ExponentialTails { reactant, product };
        let mut pes = memo(toy);
        for (b, exact) in [ASYMMETRIC_ROWS[0], ASYMMETRIC_ROWS[2]] {
            let options = thermal(PhaseSum::Truncated { terms: 3 }, connection, 4);
            let gap = row(
                "tails Φ0..Φ4",
                &mut pes,
                &line,
                asymptotes,
                b * beta_c,
                exact,
                &options,
            )
            .expect("rate");
            assert!(gap.abs() < 1.0e-4, "b = {b}: gap {gap:e}");
        }
    }

    #[test]
    #[ignore = "measurement table for the kit; run explicitly"]
    fn odd_thermal_tables_asymmetric() {
        let configurations = table_configurations();
        let (toy, beta_c) = asymmetric(0.25);
        let origin = [toy.top()];
        let tangent = [1.0];
        let line = Line {
            origin: &origin,
            tangent: &tangent,
            mass: 1.0,
        };
        let asymptotes = Asymptotes {
            reactant: 0.0,
            product: 0.25,
        };
        let mut toy = toy;
        let (reactant, product) = measured_tails(&mut toy, &line);
        for (b, exact) in ASYMMETRIC_ROWS {
            let mut pes = memo(toy);
            eprintln!("asymmetric A = 0.25, β/β_c = {b}");
            for (name, sum, terms) in &configurations {
                for (cname, connection) in [
                    ("Weber", Connection::Weber),
                    ("tails", Connection::ExponentialTails { reactant, product }),
                ] {
                    let _ = row(
                        &format!("  {cname} {name}"),
                        &mut pes,
                        &line,
                        asymptotes,
                        b * beta_c,
                        exact,
                        &thermal(*sum, connection, *terms),
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "measurement table for the kit; run explicitly"]
    fn odd_thermal_tables_symmetric() {
        let configurations = table_configurations();
        let tangent = [1.0];
        let (mut toy, _, _) = symmetric(12.0);
        let origin = [0.0];
        let line = Line {
            origin: &origin,
            tangent: &tangent,
            mass: 1.0,
        };
        let asymptotes = Asymptotes {
            reactant: 0.0,
            product: 0.0,
        };
        let (reactant, product) = measured_tails(&mut toy, &line);
        let barrier = Eckart::from_opacity(12.0, 300.0).expect("Eckart");
        for temperature in [150.0, 100.0, 50.0, 20.0, 10.0, 5.0] {
            let mut pes = memo(toy);
            let exact = exact_eckart_rate(&barrier, temperature)
                .expect("exact")
                .log_kappa;
            let beta = 1.0 / (crate::spectral::KB_DEFAULT * temperature);
            eprintln!("symmetric opacity 12, T_c 300 K, T = {temperature} K");
            for (name, sum, terms) in &configurations {
                for (cname, connection) in [
                    ("Weber", Connection::Weber),
                    ("tails", Connection::ExponentialTails { reactant, product }),
                ] {
                    let _ = row(
                        &format!("  {cname} {name}"),
                        &mut pes,
                        &line,
                        asymptotes,
                        beta,
                        exact,
                        &thermal(*sum, connection, *terms),
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "measurement table for the kit; run explicitly"]
    fn odd_thermal_tables_gaussian() {
        let configurations = table_configurations();
        let tangent = [1.0];
        let mut pes = memo(GaussianBarrier { height: 4.0 });
        let origin = [0.0];
        let line = Line {
            origin: &origin,
            tangent: &tangent,
            mass: 1.0,
        };
        let asymptotes = Asymptotes {
            reactant: 0.0,
            product: 0.0,
        };
        match tail_length(&mut pes, &line, 1.0, 0.0, 1.0, 1.0e-9) {
            Ok(length) => eprintln!("gaussian tail unexpectedly settled: {length:?}"),
            Err(refusal) => eprintln!("gaussian tail refused: {refusal}"),
        }
        let beta_c = PI / 2.0f64.sqrt();
        for (b, exact) in [
            (4.0 / 3.0, 3.3054807277),
            (2.0, 7.5363982709),
            (3.0, 15.2918019086),
        ] {
            eprintln!("gaussian V = 4 exp(-q²), β/β_c = {b}");
            for (name, sum, terms) in &configurations {
                let _ = row(
                    &format!("  Weber {name}"),
                    &mut pes,
                    &line,
                    asymptotes,
                    b * beta_c,
                    exact,
                    &thermal(*sum, Connection::Weber, *terms),
                );
            }
        }
    }

    /// H+CH4 on `CbePes`: a straight cut along the mass-weighted imaginary
    /// mode at the saddle. The surface has no Taylor jet, so the opt-in path
    /// refuses at 300 K (leading-order referee 2.27340607912810677) and on the
    /// collinear 50/40 K sheet alike; no shift is reported.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn cbe_line_cut_refuses_without_a_taylor_jet() {
        let _serial = crate::cbe::cbe_test_guard();
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut pes = crate::cbe::CbePes::open_located().expect("libcbe");
        let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("saddle");
        let x_ts: Vec<f64> = bytes
            .chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("8 bytes")))
            .collect();
        let masses = crate::cbe::masses();
        let d = x_ts.len();
        let mut hessian = vec![0.0; d * d];
        for j in 0..d {
            let mut e = vec![0.0; d];
            e[j] = 1.0;
            let column = Pes::product(&mut pes, &x_ts, &e).expect("hvp");
            for i in 0..d {
                hessian[i * d + j] = column[i];
            }
        }
        let (mode, eigenvalue) = crate::spectral::imaginary_mode(&hessian, &masses).expect("mode");
        assert!(eigenvalue < 0.0, "the saddle has an imaginary mode");
        let mass: f64 = mode.iter().zip(&masses).map(|(v, m)| m * v * v).sum();
        let line = Line {
            origin: &x_ts,
            tangent: &mode,
            mass,
        };
        let height = pes.evaluate(&x_ts, 1, d, 0).energy[0];
        match odd_periods(&mut pes, &line, height - 1.0e-3, &ContourOptions::default()) {
            Err(OddRefusal::Jet(TaylorRefusal::NoJet)) => {}
            other => panic!("expected a NoJet refusal, got {other:?}"),
        }
        for temperature in [300.0, 50.0, 40.0] {
            let beta = 1.0 / (crate::spectral::KB_DEFAULT * temperature);
            let asymptotes = Asymptotes {
                reactant: height - 1.0,
                product: height - 1.0,
            };
            match odd_ln_kappa(
                &mut pes,
                &line,
                asymptotes,
                beta,
                &ThermalOptions::default(),
            ) {
                Err(OddRefusal::Jet(TaylorRefusal::NoJet)) => {
                    eprintln!("CbePes {temperature} K: opt-in odd path refused: jet: no Taylor jet")
                }
                other => panic!("{temperature} K: expected a NoJet refusal, got {other:?}"),
            }
        }
    }

    #[test]
    fn euler_maclaurin_zeta_is_at_rounding() {
        let exact = [
            (2, PI * PI / 6.0),
            (3, 1.202_056_903_159_594_3),
            (4, PI.powi(4) / 90.0),
            (6, PI.powi(6) / 945.0),
        ];
        for (k, value) in exact {
            let relative = (zeta(k) - value).abs() / value;
            eprintln!("ζ({k}) relative error {relative:.2e}");
            assert!(relative <= 4.0 * f64::EPSILON, "ζ({k}) {relative:e}");
        }
    }

    #[test]
    fn weber_root_is_the_printed_trans_series_summed() {
        // Dunne–Ünsal arXiv:1401.5202 eq. (52) at N = 0 with H₀' = 0:
        // δν = y + Q y² + (3/2 Q² + π²/12) y³ + O(y⁴), y = ξ H₀, Q = γ + σ_±.
        // Eq. (47): Im δν = ±π (Re δν)² + O(ξ³).
        let coupling_squared: f64 = 0.01;
        let h0 = 1.0;
        for sign in [1.0, -1.0] {
            let q = C::new(EULER_GAMMA + (2.0 / coupling_squared).ln(), sign * PI);
            let mut previous: Option<f64> = None;
            for xi in [4.0e-4, 2.0e-4, 1.0e-4] {
                let root = weber_ground_shift(xi, h0, coupling_squared, sign).expect("root");
                let y = C::new(xi * h0, 0.0);
                let series = y + q * y * y + (q * q * 1.5 + PI * PI / 12.0) * y * y * y;
                // Lagrange inversion of y = x e^{-Q x - ζ(2) x²/2 - ζ(3) x³/3 - …}
                // gives the y⁴ coefficient 8Q³/3 + 2ζ(2) Q + ζ(3)/3 and a y⁵ one near 125 Q⁴/24.
                let zeta3 = 1.202_056_903_159_594_3;
                let fourth = q * q * q * (8.0 / 3.0) + q * (PI * PI / 3.0) + zeta3 / 3.0;
                let residual = (root - series).norm();
                let scaled = residual / (xi * h0).powi(4);
                let beyond = (root - series - fourth * y * y * y * y).norm() / (xi * h0).powi(5);
                assert!(
                    beyond < 8.0 * q.norm().powi(4),
                    "ξ {xi}: residual {residual:e}, beyond y⁴ {beyond:e}"
                );
                if let Some(previous) = previous {
                    assert!(
                        (scaled / previous - 1.0).abs() < 0.05,
                        "ξ {xi}: residual is not O(ξ⁴)"
                    );
                }
                previous = Some(scaled);
                let confluence = root.im - sign * PI * root.re * root.re;
                assert!(
                    confluence.abs() < 4.0 * q.norm() * (xi * h0).powi(3),
                    "ξ {xi}: eq. (47)"
                );
                assert_eq!(root.im.signum(), sign);
                eprintln!(
                    "σ sign {sign:+}: ξ {xi:e} δν {:+.15e} {:+.15e}i residual/y⁴ {scaled:.4} (Im - ±π Re²)/y³ {:.4}",
                    root.re,
                    root.im,
                    confluence / (xi * h0).powi(3)
                );
            }
        }
    }
}
