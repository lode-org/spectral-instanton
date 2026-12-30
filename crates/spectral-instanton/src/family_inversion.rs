//! The orbit family inverted into a one-dimensional barrier.
//!
//! The thermal factor of [`crate::goswami_factor`] truncates the WKB phase of
//! the reaction coordinate at second order, `W₀(E) + W₂(E)`. The two functions
//! it reads off the orbit family hold more than that truncation uses. With
//! mass-weighted arc length `s` and `x₋(V) < x₊(V)` the two branches of a
//! barrier `V(s)`, the period and the curvature integral of the orbit at
//! energy `E` are Abel transforms of the branch slopes:
//!
//! ```text
//! τ(E) = √2 ∫_E^V‡ [−w'(V)] / √(V − E) dV,     w(V) = x₊(V) − x₋(V)
//! H(E) = √2 ∫_E^V‡   S'(V)  / √(V − E) dV,     S(V) = |V'(x₊)| + |V'(x₋)|
//! ```
//!
//! Both invert in closed form,
//!
//! ```text
//! w(V) =  (1 / √2 π) ∫_V^V‡ τ(E) / √(E − V) dE
//! S(V) = −(1 / √2 π) ∫_V^V‡ H(E) / √(E − V) dE
//! ```
//!
//! and the pair `(−w', S)` fixes the two slopes at every height, since
//! `g₊ + g₋ = −w'` and `1/g₊ + 1/g₋ = S` for `g± = |dx±/dV|`. The family
//! therefore determines, up to reflection, the one barrier whose zeroth- and
//! second-order phases equal its own at every energy it reaches. The
//! transmission through that barrier is then solved without a semiclassical
//! truncation.
//!
//! The family reaches down to the higher of the two asymptotes and no
//! further. Below it the lower side has no orbit, and its profile is a
//! continuation: an exponential approach to the asymptote that matches the
//! value, slope and curvature of the reconstructed branch at the join.

use crate::acc1x::{converged_1d_scattering, ScatteringRate};
use crate::error::SiError;
use crate::goswami_factor::DunhamFamily;
use crate::quad::gauss_legendre_rule;
use crate::spectral::PI;
use rgmin::aaa::{aaa, AaaParams, Barycentric};

/// Points of the height grid, uniform in `t = √(V‡ − V)`.
const HEIGHT_NODES: usize = 480;
/// Order of the quadrature of each Abel integral.
const ABEL_ORDER: usize = 64;
/// Decay lengths of a tail kept inside the scattering box.
const TAIL_DECAYS: f64 = 40.0;
/// Distance from the orbit energies, in units of their span, inside which a
/// pole of the rational fit disqualifies it.
const POLE_MARGIN: f64 = 0.02;
/// Points tabulating a supplied profile of the lower side.
const PROFILE_NODES: usize = 400;
/// Root-mean-square relative split of the two side slopes below which a
/// family is inverted as a symmetric barrier.
const SYMMETRY_THRESHOLD: f64 = 0.03;
/// Tolerances tried in turn for the rational fit of an orbit function,
/// relative to its largest value. The first sits near the energy spread of
/// well-converged orbits.
const RATIONAL_TOLERANCES: [f64; 5] = [1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5];
/// Largest residual on the orbits, relative to the largest value, at which
/// a rational fit is accepted in place of the spline.
const RATIONAL_ACCEPT: f64 = 1.0e-4;

/// One orbit of a family: the three numbers the inversion reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitDatum {
    /// `E − V‡`, zero for the collapsed orbit at the barrier top.
    pub energy: f64,
    /// Period `τ(E)`.
    pub period: f64,
    /// `∮ d²V/ds² dτ` in mass-weighted arc length.
    pub curvature: f64,
}

/// A family of periodic orbits under a barrier, as the inversion sees it.
pub trait OrbitFamily {
    /// Every orbit, the collapsed one at the top included, in any order.
    fn orbit_data(&self) -> Vec<OrbitDatum>;
    /// The higher asymptote below the top, `V_high − V‡ < 0`, when known.
    fn floor(&self) -> Option<f64> {
        None
    }
}

impl OrbitFamily for DunhamFamily {
    fn orbit_data(&self) -> Vec<OrbitDatum> {
        self.samples
            .iter()
            .map(|s| OrbitDatum {
                energy: s.energy,
                period: s.beta,
                curvature: s.h,
            })
            .collect()
    }
    fn floor(&self) -> Option<f64> {
        self.energy_floor
    }
}

/// A function of the orbit energy known at the orbits: the AAA rational
/// through them, or the cubic spline where the rational has a pole on the
/// interval.
#[derive(Debug, Clone)]
enum OrbitFunction {
    Rational(Barycentric),
    Cubic(Spline),
}

impl OrbitFunction {
    fn fit(x: &[f64], y: &[f64]) -> Result<Self, SiError> {
        // The orbits carry solver noise, and a rational pushed to interpolate
        // it grows poles between them. The support is therefore capped at
        // half the orbits and the tolerance is raised along a ladder until
        // the fit has no pole on the orbit energies; a doublet is judged at
        // the same tolerance as the fit.
        let cap = (x.len() / 2).max(3);
        let (lo, hi) = (x[0], x[x.len() - 1]);
        let margin = POLE_MARGIN * (hi - lo);
        for tol in RATIONAL_TOLERANCES {
            let params = AaaParams::new(tol, cap).with_cleanup_tol(tol);
            let Ok(r) = aaa(x, y, params) else { continue };
            let clean = r
                .poles_near_interval()
                .map(|poles| {
                    // A pole below the deepest orbit is kept without a margin:
                    // the period diverges logarithmically at the higher
                    // asymptote under the family, and the rational resolves
                    // that branch point by poles and zeros placed just below
                    // it. A margin on that side would reject every fit of a
                    // family that reaches near its floor.
                    poles.iter().all(|p| {
                        p.doublet || p.im.abs() > margin || p.re < lo || p.re > hi + margin
                    })
                })
                .unwrap_or(false);
            let peak = y.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let resolved = r.max_residual() <= RATIONAL_ACCEPT * peak;
            if clean && resolved && x.iter().all(|&v| r.eval(v).is_some_and(f64::is_finite)) {
                return Ok(Self::Rational(r));
            }
        }
        Ok(Self::Cubic(Spline::new(x.to_vec(), y.to_vec())?))
    }

    fn eval(&self, x: f64) -> f64 {
        match self {
            Self::Rational(r) => r.eval(x).unwrap_or(f64::NAN),
            Self::Cubic(s) => s.eval(x).0,
        }
    }

    fn is_rational(&self) -> bool {
        matches!(self, Self::Rational(_))
    }
}

/// A cubic spline with not-a-knot ends.
#[derive(Debug, Clone)]
struct Spline {
    x: Vec<f64>,
    y: Vec<f64>,
    m: Vec<f64>,
}

impl Spline {
    fn new(x: Vec<f64>, y: Vec<f64>) -> Result<Self, SiError> {
        let n = x.len();
        if n < 4 || y.len() != n {
            return Err(SiError::value("a spline needs four or more nodes"));
        }
        if x.windows(2).any(|p| !(p[1] > p[0])) || y.iter().any(|v| !v.is_finite()) {
            return Err(SiError::runtime(
                "the spline abscissae are not strictly increasing",
            ));
        }
        let h: Vec<f64> = x.windows(2).map(|p| p[1] - p[0]).collect();
        let d: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
        // Banded system with two extra entries from the not-a-knot rows.
        let mut a = vec![0.0; n * n];
        let mut rhs = vec![0.0; n];
        a[0] = h[1];
        a[1] = -(h[0] + h[1]);
        a[2] = h[0];
        for i in 1..n - 1 {
            a[i * n + i - 1] = h[i - 1];
            a[i * n + i] = 2.0 * (h[i - 1] + h[i]);
            a[i * n + i + 1] = h[i];
            rhs[i] = 6.0 * (d[i] - d[i - 1]);
        }
        let r = n - 1;
        a[r * n + n - 3] = h[n - 2];
        a[r * n + n - 2] = -(h[n - 3] + h[n - 2]);
        a[r * n + n - 1] = h[n - 3];
        // Gaussian elimination with partial pivoting inside the band.
        for col in 0..n {
            let last = (col + 3).min(n);
            let mut piv = col;
            for row in col + 1..last {
                if a[row * n + col].abs() > a[piv * n + col].abs() {
                    piv = row;
                }
            }
            if a[piv * n + col].abs() < 1.0e-300 {
                return Err(SiError::runtime("the spline system is singular"));
            }
            if piv != col {
                for k in 0..n {
                    a.swap(col * n + k, piv * n + k);
                }
                rhs.swap(col, piv);
            }
            for row in col + 1..last {
                let f = a[row * n + col] / a[col * n + col];
                if f != 0.0 {
                    for k in col..(col + 5).min(n) {
                        a[row * n + k] -= f * a[col * n + k];
                    }
                    rhs[row] -= f * rhs[col];
                }
            }
        }
        let mut m = vec![0.0; n];
        for row in (0..n).rev() {
            let mut acc = rhs[row];
            for k in row + 1..(row + 5).min(n) {
                acc -= a[row * n + k] * m[k];
            }
            m[row] = acc / a[row * n + row];
        }
        Ok(Self { x, y, m })
    }

    fn interval(&self, x: f64) -> usize {
        let n = self.x.len();
        match self.x.partition_point(|&v| v <= x) {
            0 => 0,
            p if p >= n => n - 2,
            p => p - 1,
        }
    }

    /// Value, first and second derivative; the end cubic extends past the ends.
    fn eval(&self, x: f64) -> (f64, f64, f64) {
        let i = self.interval(x);
        let h = self.x[i + 1] - self.x[i];
        let a = self.x[i + 1] - x;
        let b = x - self.x[i];
        let (m0, m1) = (self.m[i], self.m[i + 1]);
        let c0 = self.y[i] / h - m0 * h / 6.0;
        let c1 = self.y[i + 1] / h - m1 * h / 6.0;
        let value = m0 * a * a * a / (6.0 * h) + m1 * b * b * b / (6.0 * h) + c0 * a + c1 * b;
        let first = -m0 * a * a / (2.0 * h) + m1 * b * b / (2.0 * h) - c0 + c1;
        let second = (m0 * a + m1 * b) / h;
        (value, first, second)
    }
}

/// One side of the barrier: the reconstructed branch and its continuation.
#[derive(Debug, Clone)]
struct Side {
    /// `t = √(V‡ − V)` against the distance from the top.
    t_of_x: Spline,
    x_end: f64,
    v_end: f64,
    /// Asymptote the tail approaches.
    v_inf: f64,
    /// `V − V∞ = a p + b p²`, `p = exp[−k (x − x_end)]`.
    a: f64,
    b: f64,
    k: f64,
    /// A supplied profile past the join, against the distance from it, and
    /// its extent; it replaces the exponential continuation.
    profile: Option<(Spline, f64)>,
}

impl Side {
    fn new(
        t: &[f64],
        x: &[f64],
        v_top: f64,
        asymptote: Option<f64>,
        curved: bool,
    ) -> Result<Self, SiError> {
        let t_of_x = Spline::new(x.to_vec(), t.to_vec())?;
        let Some(&x_end) = x.last() else {
            return Err(SiError::value("empty branch coordinate slice"));
        };
        let (te, t1, t2) = t_of_x.eval(x_end);
        let v_end = v_top - te * te;
        let slope = -2.0 * te * t1;
        let curv = -2.0 * (t1 * t1 + te * t2);
        if !(slope < 0.0) {
            return Err(SiError::runtime(
                "the reconstructed branch does not descend at its last orbit",
            ));
        }
        let (v_inf, a, b, k) = match asymptote {
            Some(v_inf) if v_inf < v_end => {
                let u0 = v_end - v_inf;
                let disc = 9.0 * slope * slope - 8.0 * u0 * curv;
                if curved && disc > 0.0 {
                    // Value, slope and curvature matched by two exponentials.
                    let k = (-3.0 * slope + disc.sqrt()) / (4.0 * u0);
                    let b = -slope / k - u0;
                    (v_inf, u0 - b, b, k)
                } else {
                    (v_inf, u0, 0.0, -slope / u0)
                }
            }
            Some(_) => {
                return Err(SiError::value(
                    "an asymptote lies above the lowest orbit of the family",
                ));
            }
            None => {
                // No asymptote given: the single exponential through the
                // value, slope and curvature of the branch fixes its own.
                if !(curv > 0.0) {
                    return Err(SiError::runtime(
                        "the family ends above the inflection of the barrier; give the asymptotes",
                    ));
                }
                let k = -curv / slope;
                let u0 = -slope / k;
                (v_end - u0, u0, 0.0, k)
            }
        };
        if !(k > 0.0 && k.is_finite()) {
            return Err(SiError::runtime("the barrier tail does not decay"));
        }
        Ok(Self {
            t_of_x,
            x_end,
            v_end,
            v_inf,
            a,
            b,
            k,
            profile: None,
        })
    }

    /// Continues the side past its last orbit along `profile`, a descending
    /// barrier profile against mass-weighted distance from the top, known
    /// out to `extent`. The profile is entered at the height of the join.
    fn follow(&mut self, profile: &dyn Fn(f64) -> f64, extent: f64) -> Result<(), SiError> {
        if !(extent > 0.0) || !(profile(0.0) > self.v_end) || !(profile(extent) < self.v_end) {
            return Err(SiError::value(
                "the supplied profile does not cross the height of the last orbit",
            ));
        }
        let (mut lo, mut hi) = (0.0, extent);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if profile(mid) > self.v_end {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let start = 0.5 * (lo + hi);
        let length = extent - start;
        let d: Vec<f64> = (0..=PROFILE_NODES)
            .map(|i| length * i as f64 / PROFILE_NODES as f64)
            .collect();
        let v: Vec<f64> = d.iter().map(|&s| profile(start + s)).collect();
        if v.iter().any(|x| !x.is_finite()) {
            return Err(SiError::runtime("the supplied profile is not finite"));
        }
        let Some(&v_inf) = v.last() else {
            return Err(SiError::runtime("empty supplied profile"));
        };
        self.v_inf = v_inf;
        self.profile = Some((Spline::new(d, v)?, length));
        Ok(())
    }

    fn value(&self, x: f64, v_top: f64) -> f64 {
        if x < self.x_end {
            let t = self.t_of_x.eval(x).0;
            v_top - t * t
        } else if let Some((spline, length)) = &self.profile {
            let s = x - self.x_end;
            if s < *length {
                spline.eval(s).0
            } else {
                self.v_inf
            }
        } else {
            let p = (-self.k * (x - self.x_end)).exp();
            self.v_inf + self.a * p + self.b * p * p
        }
    }

    fn reach(&self) -> f64 {
        match &self.profile {
            Some((_, length)) => self.x_end + length,
            None => self.x_end + TAIL_DECAYS / self.k,
        }
    }
}

/// The barrier an orbit family determines.
#[derive(Debug, Clone)]
pub struct InvertedBarrier {
    /// Barrier top; the reactant asymptote is the zero of energy when the
    /// asymptotes were given, and the top is zero otherwise.
    pub v_top: f64,
    /// Asymptotes on the reactant (`x < 0`) and product (`x > 0`) sides.
    pub v_left: f64,
    pub v_right: f64,
    /// Root-mean-square relative split `|g₊ − g₋| / (g₊ + g₋)` over the
    /// height grid.
    pub asymmetry: f64,
    /// Lowest height the family reaches, below the top.
    pub depth: f64,
    /// Whether the period and the curvature integral were each continued
    /// by a rational fit; the cubic spline otherwise.
    pub rational: (bool, bool),
    /// For an inversion from orbit moments: the largest relative difference,
    /// over the height grid, between the slope sum the two branches imply
    /// and the one the curvature integral gives. The two are independent
    /// readings of the same barrier; a large value says the family is not
    /// one scalar barrier along the coordinate of the moments.
    pub curvature_residual: Option<f64>,
    low_is_right: bool,
    left: Side,
    right: Side,
}

impl InvertedBarrier {
    /// Inverts orbits given as `(E − V‡, τ, H)`, the collapsed orbit at the
    /// top included. `asymptotes` is `(barrier height above the reactant,
    /// reaction energy)`; without it each tail fixes its own asymptote and
    /// the shallower side at the last orbit is taken as the reactant side.
    pub fn from_orbits(
        orbits: &[(f64, f64, f64)],
        asymptotes: Option<(f64, f64)>,
    ) -> Result<Self, SiError> {
        let mut nodes: Vec<(f64, f64, f64)> = orbits.to_vec();
        nodes.sort_by(|p, q| p.0.total_cmp(&q.0));
        nodes.dedup_by(|p, q| (p.0 - q.0).abs() < 1.0e-14);
        if nodes.len() < 5 {
            return Err(SiError::value("the inversion needs five or more orbits"));
        }
        let Some(&top) = nodes.last() else {
            return Err(SiError::value("the inversion needs five or more orbits"));
        };
        if top.0.abs() > 1.0e-12 || !(top.1 > 0.0) {
            return Err(SiError::value(
                "the inversion needs the collapsed orbit at the barrier top",
            ));
        }
        if nodes.iter().any(|n| !(n.1 > 0.0) || !n.2.is_finite()) {
            return Err(SiError::value(
                "an orbit has no period or curvature integral",
            ));
        }
        let beta_c = top.1;
        let energy: Vec<f64> = nodes.iter().map(|n| n.0).collect();
        // (β_c/τ)² is linear in E on a sech² barrier and smooth elsewhere.
        let ratio_values: Vec<f64> = nodes.iter().map(|n| (beta_c / n.1).powi(2)).collect();
        let curvature_values: Vec<f64> = nodes.iter().map(|n| n.2).collect();
        let ratio = OrbitFunction::fit(&energy, &ratio_values)?;
        let curvature = OrbitFunction::fit(&energy, &curvature_values)?;
        let period = |e: f64| beta_c / ratio.eval(e).max(1.0e-12).sqrt();

        let quad = gauss_legendre_rule(ABEL_ORDER)?;
        let depth = -energy[0];
        let t_max = depth.sqrt();
        let scale = 1.0 / (std::f64::consts::SQRT_2 * PI);
        let mut t = Vec::with_capacity(HEIGHT_NODES + 1);
        let mut width = Vec::with_capacity(HEIGHT_NODES + 1);
        let mut slope_sum = Vec::with_capacity(HEIGHT_NODES + 1);
        t.push(0.0);
        width.push(0.0);
        slope_sum.push(0.0);
        for j in 1..=HEIGHT_NODES {
            let tj = t_max * j as f64 / HEIGHT_NODES as f64;
            let (mut wi, mut si) = (0.0, 0.0);
            for (phi, wq) in quad.nodes.iter().zip(&quad.weights) {
                // E = V + (V‡ − V) u² removes the endpoint singularity.
                let u = 0.5 * (phi + 1.0);
                let e = -tj * tj * (1.0 - u * u);
                wi += 0.5 * wq * period(e);
                si += 0.5 * wq * curvature.eval(e);
            }
            t.push(tj);
            width.push(scale * 2.0 * tj * wi);
            slope_sum.push(-scale * 2.0 * tj * si);
        }
        let width_of_t = Spline::new(t.clone(), width)?;
        // dx/dt of the shallow (a) and steep (b) side at each height.
        let mut ga = vec![0.0; HEIGHT_NODES + 1];
        let mut gb = vec![0.0; HEIGHT_NODES + 1];
        let mut wt = vec![0.0; HEIGHT_NODES + 1];
        let mut split = vec![0.0; HEIGHT_NODES + 1];
        let mut mean_square = 0.0;
        for j in 1..=HEIGHT_NODES {
            wt[j] = width_of_t.eval(t[j]).1;
            if !(wt[j] > 0.0) || !(slope_sum[j] > 0.0) || !wt[j].is_finite() {
                return Err(SiError::runtime(
                    "the family does not invert to a single barrier",
                ));
            }
            // (g₊ − g₋)² / (g₊ + g₋)², zero on a symmetric barrier.
            split[j] = (1.0 - 8.0 * t[j] / (wt[j] * slope_sum[j])).max(0.0);
            mean_square += split[j] / HEIGHT_NODES as f64;
        }
        // The split enters through its square root, which turns rounding in
        // a symmetric family into a spurious tilt. A family whose split
        // stays below the threshold is inverted as symmetric; the slope sum
        // it then implies differs from the measured one by the split itself.
        let asymmetry = mean_square.sqrt();
        let symmetric = asymmetry < SYMMETRY_THRESHOLD;
        for j in 1..=HEIGHT_NODES {
            let root = if symmetric {
                0.0
            } else {
                wt[j] * split[j].sqrt()
            };
            ga[j] = 0.5 * (wt[j] + root);
            gb[j] = 0.5 * (wt[j] - root);
        }
        ga[0] = ga[1];
        gb[0] = gb[1];
        let cumulative = |g: &[f64]| -> Vec<f64> {
            let mut x = vec![0.0; g.len()];
            for j in 1..g.len() {
                x[j] = x[j - 1] + 0.5 * (g[j] + g[j - 1]) * (t[j] - t[j - 1]);
            }
            x
        };
        let xa = cumulative(&ga);
        let xb = cumulative(&gb);

        // The family ends at the higher asymptote, where that side flattens.
        let (v_top, high, low) = match asymptotes {
            Some((barrier, reaction)) => {
                if !(barrier > 0.0) || !reaction.is_finite() {
                    return Err(SiError::value("the barrier height must be positive"));
                }
                (barrier, Some(reaction.max(0.0)), Some(reaction.min(0.0)))
            }
            None => (0.0, None, None),
        };
        let side_a = Side::new(&t, &xa, v_top, high, false)?;
        let side_b = Side::new(&t, &xb, v_top, low, true)?;
        let reactant_is_high = asymptotes.map_or(true, |(_, reaction)| reaction <= 0.0);
        let (left, right) = if reactant_is_high {
            (side_a, side_b)
        } else {
            (side_b, side_a)
        };
        Ok(Self {
            v_top,
            v_left: left.v_inf,
            v_right: right.v_inf,
            asymmetry,
            depth,
            rational: (ratio.is_rational(), curvature.is_rational()),
            curvature_residual: None,
            low_is_right: reactant_is_high,
            left,
            right,
        })
    }

    /// Inverts orbits given as `(E − V‡, τ, H, J₁)`, with
    /// `J₁(E) = ∮ s(τ) dτ` the first time moment of a signed mass-weighted
    /// coordinate `s` along the family, the collapsed orbit at the top
    /// included.
    ///
    /// Period and curvature fix only the unordered pair of branch slopes at
    /// each height, so they cannot tell which side is which where the slopes
    /// cross, and smooth barriers that are not reflections of each other
    /// share both transforms. The first moment removes that ambiguity. With
    /// `B_k(V) = ∫_{x₋}^{x₊} x^k dx`, `B₀ = w` and `B₁ = w m` for the
    /// midpoint `m = (x₊ + x₋)/2`, and both are Abel inverses of `τ` and
    /// `J₁`:
    ///
    /// ```text
    /// B_k(V) = (1 / √2 π) ∫_V^V‡ J_k(E) / √(E − V) dE,    J₀ = τ
    /// x± = m ± w/2,    m = B₁ / B₀
    /// ```
    ///
    /// No square root and no symmetry threshold enter. The branches must be
    /// monotone, `w_t / 2 > |m_t|` in `t = √(V‡ − V)`; a family that breaks
    /// this is refused. The curvature integral is kept as the independent
    /// check reported in [`InvertedBarrier::curvature_residual`].
    pub fn from_orbit_moments(
        orbits: &[(f64, f64, f64, f64)],
        asymptotes: Option<(f64, f64)>,
    ) -> Result<Self, SiError> {
        let mut nodes: Vec<(f64, f64, f64, f64)> = orbits.to_vec();
        nodes.sort_by(|p, q| p.0.total_cmp(&q.0));
        nodes.dedup_by(|p, q| (p.0 - q.0).abs() < 1.0e-14);
        if nodes.len() < 5 {
            return Err(SiError::value("the inversion needs five or more orbits"));
        }
        let Some(&top) = nodes.last() else {
            return Err(SiError::value("the inversion needs five or more orbits"));
        };
        if top.0.abs() > 1.0e-12 || !(top.1 > 0.0) {
            return Err(SiError::value(
                "the inversion needs the collapsed orbit at the barrier top",
            ));
        }
        if nodes
            .iter()
            .any(|n| !(n.1 > 0.0) || !n.2.is_finite() || !n.3.is_finite())
        {
            return Err(SiError::value(
                "an orbit has no period, curvature integral or moment",
            ));
        }
        let beta_c = top.1;
        let energy: Vec<f64> = nodes.iter().map(|n| n.0).collect();
        let ratio_values: Vec<f64> = nodes.iter().map(|n| (beta_c / n.1).powi(2)).collect();
        let curvature_values: Vec<f64> = nodes.iter().map(|n| n.2).collect();
        // The time-averaged position J₁/τ is smooth through the top, where
        // J₁ itself vanishes with the period held finite.
        let mean_values: Vec<f64> = nodes.iter().map(|n| n.3 / n.1).collect();
        let ratio = OrbitFunction::fit(&energy, &ratio_values)?;
        let curvature = OrbitFunction::fit(&energy, &curvature_values)?;
        let mean = OrbitFunction::fit(&energy, &mean_values)?;
        let period = |e: f64| beta_c / ratio.eval(e).max(1.0e-12).sqrt();

        let quad = gauss_legendre_rule(ABEL_ORDER)?;
        let depth = -energy[0];
        let t_max = depth.sqrt();
        let scale = 1.0 / (std::f64::consts::SQRT_2 * PI);
        let mut t = Vec::with_capacity(HEIGHT_NODES + 1);
        let mut width = Vec::with_capacity(HEIGHT_NODES + 1);
        let mut middle = Vec::with_capacity(HEIGHT_NODES + 1);
        let mut slope_sum = Vec::with_capacity(HEIGHT_NODES + 1);
        for j in 0..=HEIGHT_NODES {
            let tj = t_max * j as f64 / HEIGHT_NODES as f64;
            let (mut i0, mut i1, mut si) = (0.0, 0.0, 0.0);
            for (phi, wq) in quad.nodes.iter().zip(&quad.weights) {
                let u = 0.5 * (phi + 1.0);
                let e = -tj * tj * (1.0 - u * u);
                let tau = period(e);
                i0 += 0.5 * wq * tau;
                i1 += 0.5 * wq * tau * mean.eval(e);
                si += 0.5 * wq * curvature.eval(e);
            }
            t.push(tj);
            width.push(scale * 2.0 * tj * i0);
            // B₁/B₀ = I₁/I₀: the factor 2t/(√2 π) cancels, also at the top.
            middle.push(i1 / i0);
            slope_sum.push(-scale * 2.0 * tj * si);
        }
        let width_of_t = Spline::new(t.clone(), width.clone())?;
        let middle_of_t = Spline::new(t.clone(), middle.clone())?;
        let origin = middle[0];
        let mut xa = vec![0.0; HEIGHT_NODES + 1];
        let mut xb = vec![0.0; HEIGHT_NODES + 1];
        let (mut mean_square, mut residual) = (0.0_f64, 0.0_f64);
        for j in 1..=HEIGHT_NODES {
            let (_, wt, _) = width_of_t.eval(t[j]);
            let (_, mt, _) = middle_of_t.eval(t[j]);
            if !(0.5 * wt > mt.abs()) || !wt.is_finite() {
                return Err(SiError::runtime(
                    "the moments do not give two monotone branches of one barrier",
                ));
            }
            // Distances from the top on the positive (a) and negative (b) side.
            xa[j] = middle[j] + 0.5 * width[j] - origin;
            xb[j] = origin - (middle[j] - 0.5 * width[j]);
            mean_square += (2.0 * mt / wt).powi(2) / HEIGHT_NODES as f64;
            let implied = 8.0 * t[j] * wt / (wt * wt - 4.0 * mt * mt);
            residual = residual.max((implied / slope_sum[j] - 1.0).abs());
        }
        if !residual.is_finite() {
            return Err(SiError::runtime("the curvature integral does not invert"));
        }
        let (v_top, left_inf, right_inf) = match asymptotes {
            Some((barrier, reaction)) => {
                if !(barrier > 0.0) || !reaction.is_finite() {
                    return Err(SiError::value("the barrier height must be positive"));
                }
                (barrier, Some(0.0), Some(reaction))
            }
            None => (0.0, None, None),
        };
        // The reactant side is x < 0 by the sign of the coordinate; the side
        // with the lower asymptote is continued with matched curvature.
        let right_low = asymptotes.map_or(true, |(_, reaction)| reaction <= 0.0);
        let right = Side::new(&t, &xa, v_top, right_inf, right_low)?;
        let left = Side::new(&t, &xb, v_top, left_inf, !right_low)?;
        Ok(Self {
            v_top,
            v_left: left.v_inf,
            v_right: right.v_inf,
            asymmetry: mean_square.sqrt(),
            depth,
            rational: (ratio.is_rational(), curvature.is_rational()),
            curvature_residual: Some(residual),
            low_is_right: right_low,
            left,
            right,
        })
    }

    /// The barrier at mass-weighted position `x`, the top at `x = 0`.
    pub fn potential(&self, x: f64) -> f64 {
        if x < 0.0 {
            self.left.value(-x, self.v_top)
        } else {
            self.right.value(x, self.v_top)
        }
    }

    /// `ln κ` of the barrier at `beta` from converged scattering.
    pub fn ln_kappa(&self, beta: f64) -> Result<ScatteringRate, SiError> {
        if !(beta > 0.0 && beta.is_finite()) {
            return Err(SiError::value("the inversion needs a finite positive β"));
        }
        let xmax = self.left.reach().max(self.right.reach()) / 0.8;
        let pot = |x: f64| self.potential(x);
        converged_1d_scattering(&pot, 1.0, beta, self.v_left, self.v_right, self.v_top, xmax)
    }

    /// The same barrier with its lower side continued, below the last orbit,
    /// along `profile`: a descending profile of that side against
    /// mass-weighted distance from the top, known out to `extent`. No orbit
    /// exists on that side below the higher asymptote, and a path walked
    /// downhill from the saddle supplies what the family cannot.
    pub fn with_low_side_profile(
        mut self,
        profile: &dyn Fn(f64) -> f64,
        extent: f64,
    ) -> Result<Self, SiError> {
        if self.low_is_right {
            self.right.follow(profile, extent)?;
            self.v_right = self.right.v_inf;
        } else {
            self.left.follow(profile, extent)?;
            self.v_left = self.left.v_inf;
        }
        Ok(self)
    }

    /// Heights of the two ends of the reconstruction above their asymptotes.
    pub fn join_heights(&self) -> (f64, f64) {
        (
            self.left.v_end - self.left.v_inf,
            self.right.v_end - self.right.v_inf,
        )
    }
}

impl InvertedBarrier {
    /// The barrier any orbit family determines; see
    /// [`DunhamFamily::inverted_barrier`] for `reaction_energy`.
    pub fn from_family<F: OrbitFamily + ?Sized>(
        family: &F,
        reaction_energy: Option<f64>,
    ) -> Result<Self, SiError> {
        let orbits: Vec<(f64, f64, f64)> = family
            .orbit_data()
            .iter()
            .map(|o| (o.energy, o.period, o.curvature))
            .collect();
        let asymptotes = match (reaction_energy, family.floor()) {
            // The floor is the higher asymptote below the top.
            (Some(reaction), Some(floor)) => Some((-floor + reaction.max(0.0), reaction)),
            (Some(_), None) => {
                return Err(SiError::value(
                    "a reaction energy needs the energy floor of the family",
                ));
            }
            (None, _) => None,
        };
        Self::from_orbits(&orbits, asymptotes)
    }
}

impl DunhamFamily {
    /// The barrier this family determines. `reaction_energy` is the product
    /// asymptote above the reactant one; with it the energy floor of the
    /// family is read as the higher asymptote. Without it the tails fix
    /// their own asymptotes.
    pub fn inverted_barrier(
        &self,
        reaction_energy: Option<f64>,
    ) -> Result<InvertedBarrier, SiError> {
        InvertedBarrier::from_family(self, reaction_energy)
    }
}

#[cfg(test)]
mod tests {

    /// Period, curvature integral and first moment of the barrier whose
    /// branches are `x±(t)`, `t = √(V‡ − V)`, at `E = V‡ − T²`.
    fn moment_orbit(
        xp: &dyn Fn(f64) -> (f64, f64, f64),
        xm: &dyn Fn(f64) -> (f64, f64, f64),
        big_t: f64,
    ) -> (f64, f64, f64) {
        let q = gauss_legendre_rule(64).unwrap();
        let (mut tau, mut j1, mut h) = (0.0, 0.0, 0.0);
        for (phi, w) in q.nodes.iter().zip(&q.weights) {
            // t = T sin φ, φ ∈ [0, π/2], removes the endpoint singularity.
            let ang = 0.25 * std::f64::consts::PI * (phi + 1.0);
            let wq = 0.25 * std::f64::consts::PI * w;
            let tt = big_t * ang.sin();
            let (p, p1, p2) = xp(tt);
            let (m, m1, m2) = xm(tt);
            tau += wq * (p1 - m1);
            j1 += wq * (p * p1 - m * m1);
            // S = 2t/x₊' − 2t/x₋'; H = −√2 ∫ S_t dt / √(T² − t²).
            let st = 2.0 / p1 - 2.0 * tt * p2 / (p1 * p1) - 2.0 / m1 + 2.0 * tt * m2 / (m1 * m1);
            h -= wq * st;
        }
        let r2 = std::f64::consts::SQRT_2;
        (r2 * tau, r2 * h, r2 * j1)
    }

    #[test]
    fn the_first_moment_fixes_an_asymmetric_barrier() {
        // x± = ±t + c t²: the slopes differ at every height, and the
        // branches stay monotone for t < 1/(2c).
        let c = 0.3;
        let xp = |t: f64| (t + c * t * t, 1.0 + 2.0 * c * t, 2.0 * c);
        let xm = |t: f64| (-t + c * t * t, -1.0 + 2.0 * c * t, 2.0 * c);
        let barrier = 2.0;
        let mut orbits = Vec::new();
        for k in 0..=24 {
            let big_t = (std::f64::consts::FRAC_PI_2 * k as f64 / 24.0).sin();
            let (tau, h, j1) = moment_orbit(&xp, &xm, big_t);
            orbits.push((-big_t * big_t, tau, h, j1));
        }
        let inv = InvertedBarrier::from_orbit_moments(&orbits, Some((barrier, 0.0))).unwrap();
        assert!(
            inv.curvature_residual.unwrap() < 1e-6,
            "{:?}",
            inv.curvature_residual
        );
        assert!(inv.asymmetry > 0.1);
        let truth = |x: f64| {
            let t = if x >= 0.0 {
                (-1.0 + (1.0 + 4.0 * c * x).sqrt()) / (2.0 * c)
            } else {
                (1.0 - (1.0 + 4.0 * c * x).sqrt()) / (2.0 * c)
            };
            barrier - t * t
        };
        for x in [-0.6, -0.3, -0.1, 0.05, 0.4, 0.9, 1.2] {
            let got = inv.potential(x);
            assert!(
                (got - truth(x)).abs() < 1e-6,
                "x={x}: {got} vs {}",
                truth(x)
            );
        }
        // Flipping the sign of the coordinate reflects the barrier.
        let flipped: Vec<_> = orbits.iter().map(|o| (o.0, o.1, o.2, -o.3)).collect();
        let inv = InvertedBarrier::from_orbit_moments(&flipped, Some((barrier, 0.0))).unwrap();
        for x in [-0.9, -0.2, 0.3, 0.6] {
            assert!((inv.potential(x) - truth(-x)).abs() < 1e-6);
        }
        // A moment that breaks monotonicity is refused, not clamped.
        let bad: Vec<_> = orbits.iter().map(|o| (o.0, o.1, o.2, 5.0 * o.3)).collect();
        assert!(InvertedBarrier::from_orbit_moments(&bad, Some((barrier, 0.0))).is_err());
    }

    use super::*;

    /// Period and curvature integral of the orbit at `e` below the top of a
    /// unit-mass barrier, by Gauss-Chebyshev quadrature between the turning
    /// points.
    fn orbit(
        v: &dyn Fn(f64) -> f64,
        v2: &dyn Fn(f64) -> f64,
        x_top: f64,
        energy: f64,
        span: f64,
    ) -> (f64, f64) {
        let root = |mut lo: f64, mut hi: f64| {
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if (v(mid) > energy) == (v(lo) > energy) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        };
        let xl = root(x_top, x_top - span);
        let xr = root(x_top, x_top + span);
        let (c, h) = (0.5 * (xl + xr), 0.5 * (xr - xl));
        let n = 4000;
        let (mut tau, mut hh) = (0.0, 0.0);
        for i in 0..n {
            let s = PI * (i as f64 + 0.5) / n as f64 - 0.5 * PI;
            let x = c + h * s.sin();
            let w = h * s.cos() * PI / n as f64 / (v(x) - energy).abs().max(1.0e-300).sqrt();
            tau += w;
            hh += w * v2(x);
        }
        let k = std::f64::consts::SQRT_2;
        (k * tau, k * hh)
    }

    fn family(
        v: &dyn Fn(f64) -> f64,
        v2: &dyn Fn(f64) -> f64,
        x_top: f64,
        floor: f64,
        span: f64,
    ) -> Vec<(f64, f64, f64)> {
        let v_top = v(x_top);
        let omega = (-v2(x_top)).sqrt();
        let beta_c = 2.0 * PI / omega;
        let mut out = vec![(0.0, beta_c, v2(x_top) * beta_c)];
        for j in 0..28 {
            // Heights clustered at both ends of (floor, top).
            let s = (j as f64 + 0.5) / 28.0;
            let frac = 0.5 * (1.0 - (PI * s).cos());
            let e = floor + (v_top - floor) * (0.002 + 0.996 * frac);
            let (tau, h) = orbit(v, v2, x_top, e, span);
            out.push((e - v_top, tau, h));
        }
        out
    }

    #[test]
    fn a_symmetric_gaussian_family_inverts_to_its_barrier() {
        // V = exp(−x²/2c), unit mass, opacity 2π/ω = 2π √c.
        let c: f64 = 0.9;
        let v = move |x: f64| (-x * x / (2.0 * c)).exp();
        let v2 = move |x: f64| (x * x / (c * c) - 1.0 / c) * (-x * x / (2.0 * c)).exp();
        let orbits = family(&v, &v2, 0.0, 0.0, 12.0);
        let barrier = InvertedBarrier::from_orbits(&orbits, Some((1.0, 0.0))).unwrap();
        for x in [-2.0_f64, -1.0, -0.3, 0.4, 1.3, 2.2] {
            assert!(
                (barrier.potential(x) - v(x)).abs() < 2.0e-4,
                "x = {x}: {} against {}",
                barrier.potential(x),
                v(x)
            );
        }
        let beta_c = 2.0 * PI * c.sqrt();
        for rho in [0.8, 1.0, 1.5, 3.0] {
            let beta = rho * beta_c;
            let got = barrier.ln_kappa(beta).unwrap().ln_kappa;
            let want = converged_1d_scattering(&v, 1.0, beta, 0.0, 0.0, 1.0, 12.0)
                .unwrap()
                .ln_kappa;
            assert!(
                (got - want).abs() < 2.0e-3,
                "rho = {rho}: {got} against {want}"
            );
        }
    }

    #[test]
    fn an_exoergic_family_inverts_to_both_sides_above_threshold() {
        // A Gaussian bump on a smooth step; the product asymptote is −d.
        let d: f64 = 0.4;
        let c: f64 = 0.9;
        let step = move |x: f64| 0.5 * (1.0 + (x / 1.3).tanh());
        let v = move |x: f64| (-x * x / (2.0 * c)).exp() * (1.0 + d * step(x)) - d * step(x);
        let h = 1.0e-4;
        let v2 = move |x: f64| (v(x + h) - 2.0 * v(x) + v(x - h)) / (h * h);
        // Top by bisection on the slope.
        let (mut lo, mut hi) = (-1.0_f64, 1.0_f64);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if v(mid + 1.0e-6) - v(mid - 1.0e-6) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let x_top = 0.5 * (lo + hi);
        let v_top = v(x_top);
        let orbits = family(&v, &v2, x_top, 0.0, 14.0);
        let barrier = InvertedBarrier::from_orbits(&orbits, Some((v_top, -d))).unwrap();
        assert!(barrier.asymmetry > 0.05);
        // Above the reactant asymptote both sides are determined.
        for x in [-2.5_f64, -1.2, -0.4, 0.3, 0.8] {
            let want = v(x_top + x);
            if want > 0.02 {
                assert!(
                    (barrier.potential(x) - want).abs() < 5.0e-4,
                    "x = {x}: {} against {want}",
                    barrier.potential(x)
                );
            }
        }
    }

    #[test]
    fn an_endoergic_family_is_the_mirror_of_the_exoergic_one() {
        // Reflecting the exoergic barrier makes the product the higher
        // asymptote at +d; the orbits are unchanged and the floor stays at
        // the higher asymptote, −v_top below the top.
        struct Orbits(Vec<(f64, f64, f64)>, f64);
        impl OrbitFamily for Orbits {
            fn orbit_data(&self) -> Vec<OrbitDatum> {
                self.0
                    .iter()
                    .map(|&(energy, period, curvature)| OrbitDatum {
                        energy,
                        period,
                        curvature,
                    })
                    .collect()
            }
            fn floor(&self) -> Option<f64> {
                Some(self.1)
            }
        }
        let d: f64 = 0.4;
        let c: f64 = 0.9;
        let step = move |x: f64| 0.5 * (1.0 + (x / 1.3).tanh());
        let v = move |x: f64| (-x * x / (2.0 * c)).exp() * (1.0 + d * step(x)) - d * step(x);
        let h = 1.0e-4;
        let v2 = move |x: f64| (v(x + h) - 2.0 * v(x) + v(x - h)) / (h * h);
        let (mut lo, mut hi) = (-1.0_f64, 1.0_f64);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if v(mid + 1.0e-6) - v(mid - 1.0e-6) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let x_top = 0.5 * (lo + hi);
        let v_top = v(x_top);
        let orbits = family(&v, &v2, x_top, 0.0, 14.0);
        let barrier = InvertedBarrier::from_family(&Orbits(orbits, -v_top), Some(d)).unwrap();
        assert!((barrier.v_top - (v_top + d)).abs() < 1e-12);
        for x in [-0.8_f64, -0.3, 0.4, 1.2, 2.5] {
            let want = v(x_top - x) + d;
            if want > d + 0.02 {
                let got = barrier.potential(x);
                assert!((got - want).abs() < 5.0e-4, "x = {x}: {got} against {want}");
            }
        }
    }

    #[test]
    fn a_path_profile_below_threshold_recovers_the_exoergic_rate() {
        let d: f64 = 0.4;
        let c: f64 = 0.9;
        let step = move |x: f64| 0.5 * (1.0 + (x / 1.3).tanh());
        let v = move |x: f64| (-x * x / (2.0 * c)).exp() * (1.0 + d * step(x)) - d * step(x);
        let h = 1.0e-4;
        let v2 = move |x: f64| (v(x + h) - 2.0 * v(x) + v(x - h)) / (h * h);
        let (mut lo, mut hi) = (-1.0_f64, 1.0_f64);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if v(mid + 1.0e-6) - v(mid - 1.0e-6) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let x_top = 0.5 * (lo + hi);
        let v_top = v(x_top);
        let orbits = family(&v, &v2, x_top, 0.0, 14.0);
        let barrier = InvertedBarrier::from_orbits(&orbits, Some((v_top, -d)))
            .unwrap()
            .with_low_side_profile(&|s| v(x_top + s), 14.0)
            .unwrap();
        let beta_c = 2.0 * PI / (-v2(x_top)).sqrt();
        let shifted = move |x: f64| v(x_top + x);
        for rho in [1.0, 2.0, 3.0] {
            let beta = rho * beta_c;
            let got = barrier.ln_kappa(beta).unwrap().ln_kappa;
            let want = converged_1d_scattering(&shifted, 1.0, beta, 0.0, -d, v_top, 14.0)
                .unwrap()
                .ln_kappa;
            assert!(
                (got - want).abs() < 3.0e-3,
                "rho = {rho}: {got} against {want}"
            );
        }
    }

    #[test]
    #[ignore = "diagnostic: prints the rational fits of a dumped family"]
    fn diag_rational_fit() {
        let path = std::env::var("SI_ORBIT_DUMP").unwrap();
        let text = std::fs::read_to_string(path).unwrap();
        let mut families: std::collections::BTreeMap<String, Vec<(f64, f64, f64)>> =
            Default::default();
        for line in text.lines() {
            let Some((name, rest)) = line.split_once(".orbit ") else {
                continue;
            };
            let get = |key: &str| -> f64 {
                rest.split_whitespace()
                    .find_map(|kv| kv.strip_prefix(key))
                    .unwrap()
                    .parse()
                    .unwrap()
            };
            families.entry(name.to_string()).or_default().push((
                get("energy="),
                get("beta="),
                get("h="),
            ));
        }
        for (name, mut nodes) in families {
            nodes.sort_by(|p, q| p.0.total_cmp(&q.0));
            let bc = nodes.last().unwrap().1;
            let x: Vec<f64> = nodes.iter().map(|n| n.0).collect();
            let ratio: Vec<f64> = nodes.iter().map(|n| (bc / n.1).powi(2)).collect();
            let h: Vec<f64> = nodes.iter().map(|n| n.2).collect();
            for (label, y) in [("ratio", &ratio), ("h", &h)] {
                for (tol, cap, ctol) in [
                    (1.0e-9, x.len() - 2, 1.0e-13),
                    (1.0e-9, x.len() / 2, 1.0e-9),
                    (1.0e-7, x.len() / 2, 1.0e-7),
                    (1.0e-5, x.len() / 2, 1.0e-5),
                ] {
                    match aaa(&x, y, AaaParams::new(tol, cap).with_cleanup_tol(ctol)) {
                        Err(e) => println!("{name} {label} tol={tol:e} ERR {e}"),
                        Ok(r) => {
                            let poles = r.poles_near_interval();
                            println!(
                                "{name} {label} tol={tol:e} cap={cap} n={} support={} resid={:.2e} span=[{:.4},{:.4}]",
                                x.len(), r.len(), r.max_residual(), x[0], x[x.len() - 1]
                            );
                            match poles {
                                Err(e) => println!("    poles ERR {e}"),
                                Ok(ps) => {
                                    for p in ps {
                                        println!(
                                            "    pole re={:+.5} im={:+.5} res=({:+.2e},{:+.2e}) doublet={}",
                                            p.re, p.im, p.residue_re, p.residue_im, p.doublet
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_spline_reproduces_a_cubic() {
        let x: Vec<f64> = (0..9)
            .map(|i| 0.3 * i as f64 + 0.01 * (i * i) as f64)
            .collect();
        let f = |x: f64| 1.0 - 2.0 * x + 0.5 * x * x * x;
        let s = Spline::new(x.clone(), x.iter().map(|&v| f(v)).collect()).unwrap();
        for q in [0.05, 0.7, 1.9, 2.9] {
            let (v, d1, d2) = s.eval(q);
            assert!((v - f(q)).abs() < 1.0e-10);
            assert!((d1 - (-2.0 + 1.5 * q * q)).abs() < 1.0e-9);
            assert!((d2 - 3.0 * q).abs() < 1.0e-8);
        }
    }
}
