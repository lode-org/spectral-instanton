//! Beyond-leading-order fluctuation series and its S-fraction enclosure.
//!
//! A coordinate `q` with weight `exp(-J(q) / ε)`, `J(q) = Σ_k J_k q^k / k!`,
//! has the factor over its Gaussian
//!
//! ```text
//! F(ε) = ⟨exp(-(J(q) - J_2 q² / 2) / ε)⟩ ~ Σ_n Γ_n,   Γ_n ∝ ε^n.
//! ```
//!
//! [`Series`] holds `Γ_0, Γ_1, …` as enclosures. It ends at the first
//! coefficient whose enclosure contains zero, or that would need such a
//! jet entry, or that the jet is too short for; the reason is kept in
//! [`SeriesEnd`]. A bracket never depends on a coefficient past that end.
//!
//! When `F` is a Stieltjes function of `ε`, `F(ε) = ∫ dφ(u) / (1 + ε u)`
//! with `φ` positive, its series has the S-fraction
//!
//! ```text
//! F = Γ_0 / (1 + a_1 / (1 + a_2 / (1 + …))),   every a_k > 0,
//! ```
//!
//! with `ε` absorbed into the `a_k`. Its convergents alternate about `F`:
//! the one with an even number of `a_k` is the diagonal Padé approximant
//! `[j/j]` and bounds `F` above, the odd one is `[j/j+1]` and bounds it
//! below (Baker and Graves-Morris, *Padé Approximants*, 2nd ed., 1996,
//! §5.2). The last two convergents are the tightest pair, so no search over
//! approximants is made. A negative `a_k` disproves the hypothesis
//! ([`Refusal::NotStieltjes`]); an `a_k` whose enclosure contains zero
//! leaves it open ([`Refusal::Undetermined`]).
//!
//! Borel-Laplace enclosure. A Stieltjes `F` with `Γ_n = (-1)^n m_n` is the
//! Laplace transform `∫ e^{-ζ} B(ζ) dζ` of its Borel transform
//! `B(ζ) = Σ Γ_n ζ^n / n!`. When `B` is itself Stieltjes in `ζ`, the
//! convergents of its S-fraction bound `B` pointwise (even above, odd below),
//! `B` and every convergent are completely monotone, and so is
//! `e^{-ζ} × convergent`. For such an integrand the midpoint rule is a lower
//! bound and the trapezoid rule an upper bound on every panel, and the tail
//! past `ζ = T` is below its value at `T`. The result encloses `F` from the
//! same `Γ_n` as the direct S-fraction, 5 to 623 times tighter at equal
//! coefficient counts on the toy tops measured in
//! `docs/measurements/borel-laplace.md`
//! ([`Series::prove_borel`]). It is `Proven` only
//! with a witness whose Borel transform is a Stieltjes function by an
//! explicit positive measure; [`Series::borel_bracket`] is `Conditional`.
//!
//! Positive `a_k` are necessary, not sufficient: finitely many coefficients
//! never prove that `F` is Stieltjes. [`Series::bracket`] therefore returns
//! [`Bracket::Conditional`], which carries the hypothesis and cannot be
//! turned into a logarithm. [`Series::prove`] returns [`Bracket::Proven`]
//! only with a [`StieltjesWitness`]: a model whose `F` is a Stieltjes
//! function by an explicit positive measure, and whose coefficients meet
//! every coefficient of the series.

use std::fmt;

use maryada::{EnclosureOps, Interval, IntervalOps};

use crate::error::SiError;
use crate::pes::TaylorRefusal;

/// Why no series or enclosure is returned.
#[derive(Debug, Clone)]
pub enum Refusal {
    /// The surface or the input failed.
    Surface(SiError),
    /// The surface has no exact jet at a node, or the jet refused.
    Jet(TaylorRefusal),
    /// The curvature's enclosure contains zero; there is no Gaussian to expand about.
    Curvature { lambda: Interval },
    /// `Γ_0`, or the S-fraction coefficient `a_index`, is negative.
    NotStieltjes { index: usize, value: Interval },
    /// The enclosure of `Γ_0`, or of the S-fraction coefficient `a_index`,
    /// contains zero.
    Undetermined { index: usize, value: Interval },
    /// Too few coefficients for a convergent of each side.
    Order { coefficients: usize },
    /// `Γ_index` of the series misses the witness's coefficient.
    WitnessMismatch {
        index: usize,
        series: Interval,
        witness: Interval,
    },
    /// The enclosure rests on a hypothesis that was not proved.
    Conditional { hypothesis: Hypothesis },
    /// `Γ_index`, or a quantity built from the series, is empty or has an
    /// infinite or NaN endpoint.
    NotFinite { index: usize, value: Interval },
    /// A witness parameter (`z` or `c`) is empty, not finite, or not
    /// strictly positive.
    WitnessParameter { parameter: Interval },
    /// An adaptive quadrature reached a panel too narrow to split with its
    /// `|K15 - G7|` still above the rounding estimate.
    Quadrature {
        panels: usize,
        error: f64,
        noise: f64,
    },
}

fn bounds(value: &Interval) -> String {
    format!("[{:e}, {:e}]", value.inf(), value.sup())
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::Surface(error) => write!(f, "surface: {error}"),
            Refusal::Jet(refusal) => write!(f, "jet: {refusal}"),
            Refusal::Curvature { lambda } => {
                write!(f, "curvature {} contains zero", bounds(lambda))
            }
            Refusal::NotStieltjes { index, value } => write!(
                f,
                "S-fraction coefficient {index} = {} is negative",
                bounds(value)
            ),
            Refusal::Undetermined { index, value } => write!(
                f,
                "S-fraction coefficient {index} = {} contains zero",
                bounds(value)
            ),
            Refusal::Order { coefficients } => write!(
                f,
                "{coefficients} coefficients give no convergent below the sum"
            ),
            Refusal::WitnessMismatch {
                index,
                series,
                witness,
            } => write!(
                f,
                "coefficient {index}: series {} misses witness {}",
                bounds(series),
                bounds(witness)
            ),
            Refusal::Conditional { hypothesis } => {
                write!(f, "the enclosure assumes {hypothesis:?} and was not proved")
            }
            Refusal::NotFinite { index, value } => {
                write!(
                    f,
                    "quantity {index} = {} is empty or not finite",
                    bounds(value)
                )
            }
            Refusal::WitnessParameter { parameter } => write!(
                f,
                "witness parameter {} is not a finite positive interval",
                bounds(parameter)
            ),
            Refusal::Quadrature {
                panels,
                error,
                noise,
            } => write!(
                f,
                "quadrature unresolved at {panels} panels: |K - G| {error:e} above rounding {noise:e}"
            ),
        }
    }
}

impl std::error::Error for Refusal {}

impl From<SiError> for Refusal {
    fn from(error: SiError) -> Self {
        Refusal::Surface(error)
    }
}

impl From<TaylorRefusal> for Refusal {
    fn from(refusal: TaylorRefusal) -> Self {
        Refusal::Jet(refusal)
    }
}

fn exact(value: f64) -> Interval {
    Interval::new(value, value)
}

/// Whether `value` is a nonempty interval with two finite endpoints. The
/// empty interval has `inf = +∞`, so it fails.
fn finite(value: &Interval) -> bool {
    value.inf().is_finite() && value.sup().is_finite() && value.inf() <= value.sup()
}

/// Why a [`Series`] has no further coefficient.
#[derive(Debug, Clone)]
pub enum SeriesEnd {
    /// The coefficients were supplied; none after the last was given.
    Supplied,
    /// The next coefficient needs `J_order`, past the end of the jet.
    Jet { order: usize },
    /// The next coefficient needs `J_order`, whose enclosure contains zero
    /// without being zero.
    JetSign { order: usize, value: Interval },
    /// `Γ_index`'s enclosure contains zero; it and every later coefficient
    /// are dropped.
    GammaSign { index: usize, value: Interval },
    /// `Γ_index` is empty or has an infinite or NaN endpoint; it and every
    /// later coefficient are dropped.
    NotFinite { index: usize, value: Interval },
}

/// `Γ_0, …, Γ_N` at the physical `ε`, each an enclosure that excludes zero.
#[derive(Debug, Clone)]
pub struct Series {
    pub coefficients: Vec<Interval>,
    pub end: SeriesEnd,
}

impl Series {
    /// Coefficients from another producer, for example the all-mode `Γ_1`
    /// of a uniform `O(ħ)` correction. The series stops before the first
    /// coefficient whose enclosure contains zero.
    pub fn from_coefficients(coefficients: Vec<Interval>) -> Self {
        let mut kept = Vec::with_capacity(coefficients.len());
        for (index, value) in coefficients.into_iter().enumerate() {
            if !finite(&value) {
                return Series {
                    coefficients: kept,
                    end: SeriesEnd::NotFinite { index, value },
                };
            }
            if value.contains(0.0) {
                return Series {
                    coefficients: kept,
                    end: SeriesEnd::GammaSign { index, value },
                };
            }
            kept.push(value);
        }
        Series {
            coefficients: kept,
            end: SeriesEnd::Supplied,
        }
    }

    /// The S-fraction enclosure, conditional on `F` being Stieltjes.
    pub fn bracket(&self) -> Result<Bracket, Refusal> {
        Ok(Bracket::Conditional {
            hypothesis: Hypothesis::Stieltjes,
            enclosure: s_fraction(&self.coefficients)?,
        })
    }

    /// The S-fraction enclosure of a sum proved Stieltjes by `witness`.
    ///
    /// Every coefficient must meet the witness's. The enclosure is built on
    /// their intersection, which holds the exact coefficient when both do.
    pub fn prove(&self, witness: StieltjesWitness) -> Result<Bracket, Refusal> {
        let (witness, joint) = joint_coefficients(&self.coefficients, witness)?;
        Ok(Bracket::Proven {
            witness,
            enclosure: s_fraction(&joint)?,
        })
    }

    /// The Borel-Laplace enclosure, conditional on the Borel transform being
    /// Stieltjes.
    pub fn borel_bracket(&self) -> Result<BorelBracket, Refusal> {
        Ok(BorelBracket::Conditional {
            hypothesis: Hypothesis::BorelStieltjes,
            enclosure: borel_enclosure(&self.coefficients)?,
        })
    }

    /// The Borel-Laplace enclosure of a sum whose Borel transform `witness`
    /// proves Stieltjes. The witness parameter is narrowed jointly by every
    /// coefficient, as in [`Series::prove`], so the enclosure describes one
    /// function of the witness, not a different one per coefficient.
    pub fn prove_borel(&self, witness: StieltjesWitness) -> Result<BorelBracket, Refusal> {
        if !witness.parameter_valid() {
            return Err(Refusal::WitnessParameter {
                parameter: witness.parameter(),
            });
        }
        if !witness.borel_stieltjes() {
            return Err(Refusal::Conditional {
                hypothesis: Hypothesis::BorelStieltjes,
            });
        }
        let (witness, joint) = joint_coefficients(&self.coefficients, witness)?;
        Ok(BorelBracket::Proven {
            witness,
            enclosure: borel_enclosure(&joint)?,
        })
    }
}

/// Lateral Borel–Padé sums of a series and their median.
///
/// `B(t) = Σ Γ_n t^n / n!` is replaced by its diagonal (or one-above-diagonal)
/// Padé approximant `[L/M]`, and `S_± = ∫ e^{-t} [L/M](t) dt` along the rays
/// `arg t = ±θ`, with `θ` half the angle to the nearest Padé pole off the
/// positive axis, or `π/4` when no pole lies in the right half plane. The
/// median `(S_+ + S_-)/2` is the value Jentschura and Zinn-Justin take for a
/// non-Borel-summable series (arXiv:math-ph/0103010, eqs. (10)–(11)).
///
/// `M` drops until the smallest singular value of the Padé system exceeds
/// what the coefficient errors and the SVD itself can move it by (Weyl), so
/// the denominator is determined by the data and carries no Froissart
/// doublet.
///
/// This is an estimate. It carries no enclosure, it is not a [`Bracket`] or
/// [`BorelBracket`], and it has no `log_factor`. A real-axis Padé can hide a
/// Stokes singularity of the exact Borel transform; `lateral` and
/// `axis_poles` only report what the Padé shows.
#[derive(Debug, Clone)]
pub struct MedianSum {
    /// `Re (S_+ + S_-)/2`.
    pub median: f64,
    /// `Im S_+`; the lateral sums are `median ± i lateral` for real `Γ_n`.
    pub lateral: f64,
    /// Summed `|K15 - G7|` of the two ray integrals. Observed, not a bound.
    pub quadrature: f64,
    /// `(L, M)` of the Borel Padé approximant.
    pub degrees: (usize, usize),
    /// The median from one coefficient fewer, when at least three remain.
    pub previous: Option<f64>,
    /// Padé poles in the Borel plane.
    pub poles: Vec<(f64, f64)>,
    /// Padé poles on the positive real axis: real positive roots of the
    /// denominator, which `dgeev` returns with a zero imaginary part. The two
    /// rays straddle them and their residue shows in `lateral`.
    pub axis_poles: usize,
}

impl Series {
    /// The median of the two lateral Borel–Padé sums of the coefficient
    /// midpoints, with the enclosure half-widths as their errors. Needs at
    /// least three coefficients. Not a bound.
    pub fn median_borel_pade(&self) -> Result<MedianSum, Refusal> {
        let c: Vec<f64> = self.coefficients.iter().map(|value| value.mid()).collect();
        let error: Vec<f64> = self
            .coefficients
            .iter()
            .map(|value| (value.sup() - value.mid()).max(value.mid() - value.inf()))
            .collect();
        median_borel_pade(&c, &error, 1)
    }
}

/// The median lateral Borel–Padé sum of `Σ c_n x^{stride·n}` at `x = 1`, with
/// Borel transform `Σ c_n t^{stride·n} / (stride·n)!` and the Padé taken in
/// `s = t^stride`. `error[n]` is the absolute uncertainty of `c_n`. Needs at
/// least three coefficients. An estimate, not a bound.
pub fn median_borel_pade(c: &[f64], error: &[f64], stride: usize) -> Result<MedianSum, Refusal> {
    if c.len() < 3 || stride == 0 || error.len() != c.len() {
        return Err(Refusal::Order {
            coefficients: c.len(),
        });
    }
    for (index, (value, uncertainty)) in c.iter().zip(error).enumerate() {
        if !(value.is_finite() && uncertainty.is_finite() && *uncertainty >= 0.0) {
            return Err(Refusal::NotFinite {
                index,
                value: exact(*value),
            });
        }
    }
    let sum = lateral_borel_pade(c, error, stride)?;
    let n = c.len();
    let previous = if n > 3 {
        Some(lateral_borel_pade(&c[..n - 1], &error[..n - 1], stride)?.median)
    } else {
        None
    };
    Ok(MedianSum {
        median: sum.median,
        lateral: sum.lateral,
        quadrature: sum.quadrature,
        degrees: sum.degrees,
        previous,
        poles: sum.poles,
        axis_poles: sum.axis_poles,
    })
}

type Pole = (f64, f64);

fn cmul(a: Pole, b: Pole) -> Pole {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn cdiv(a: Pole, b: Pole) -> Pole {
    let norm = b.0 * b.0 + b.1 * b.1;
    (
        (a.0 * b.0 + a.1 * b.1) / norm,
        (a.1 * b.0 - a.0 * b.1) / norm,
    )
}

fn chorner(coefficients: &[f64], z: Pole) -> Pole {
    let mut value = (0.0, 0.0);
    for c in coefficients.iter().rev() {
        value = cmul(value, z);
        value.0 += c;
    }
    value
}

/// Roots of `Σ q_j s^j` with `q` ending in a nonzero coefficient, as the
/// eigenvalues of its companion matrix (LAPACK `dgeev`).
fn polynomial_roots(q: &[f64]) -> Result<Vec<Pole>, Refusal> {
    let degree = q.len() - 1;
    let lead = q[degree];
    let mut companion = vec![0.0; degree * degree];
    for row in 1..degree {
        companion[row * degree + row - 1] = 1.0;
    }
    for (j, value) in q[..degree].iter().enumerate() {
        companion[j * degree + degree - 1] = -value / lead;
    }
    let (re, im) = crate::linalg::eigvals(&companion, degree)?;
    let roots: Vec<Pole> = re.into_iter().zip(im).collect();
    if roots
        .iter()
        .any(|root| !(root.0.is_finite() && root.1.is_finite()))
    {
        return Err(Refusal::NotFinite {
            index: degree,
            value: exact(f64::NAN),
        });
    }
    Ok(roots)
}

struct Lateral {
    median: f64,
    lateral: f64,
    quadrature: f64,
    degrees: (usize, usize),
    poles: Vec<Pole>,
    axis_poles: usize,
}

fn lateral_borel_pade(c: &[f64], error: &[f64], stride: usize) -> Result<Lateral, Refusal> {
    let n = c.len();
    let mut b = Vec::with_capacity(n);
    let mut b_error = Vec::with_capacity(n);
    let mut factorial = 1.0f64;
    for (k, (value, uncertainty)) in c.iter().zip(error).enumerate() {
        if k > 0 {
            for factor in (stride * (k - 1) + 1)..=(stride * k) {
                factorial *= factor as f64;
            }
        }
        if !factorial.is_finite() {
            return Err(Refusal::NotFinite {
                index: k,
                value: exact(factorial),
            });
        }
        let borel = value / factorial;
        b.push(borel);
        // `(stride·k)!` takes `stride·k` roundings and the quotient one more.
        let roundings = (stride * k + 1) as f64;
        b_error.push(uncertainty / factorial + roundings * f64::EPSILON * borel.abs());
    }
    let at = |values: &[f64], index: isize| -> f64 {
        if index < 0 {
            0.0
        } else {
            values[index as usize]
        }
    };
    let mut m = (n - 1) / 2;
    let mut q = vec![1.0];
    while m > 0 {
        let l = n - 1 - m;
        let mut matrix = vec![0.0; m * m];
        let mut rhs = vec![0.0; m];
        let mut perturbation = 0.0;
        for r in 0..m {
            for j in 0..m {
                let index = l as isize + r as isize - j as isize;
                matrix[r * m + j] = at(&b, index);
                perturbation += at(&b_error, index).powi(2);
            }
            rhs[r] = -at(&b, l as isize + 1 + r as isize);
        }
        let singular = crate::linalg::svd_values(&matrix, m, m)?;
        let resolved = perturbation.sqrt() + m as f64 * f64::EPSILON * singular[0];
        if singular[m - 1] > resolved {
            q.extend(crate::linalg::solve(&matrix, m, &rhs)?);
            break;
        }
        m -= 1;
    }
    let l = n - 1 - m;
    while q.len() > 1 && q[q.len() - 1] == 0.0 {
        q.pop();
    }
    let p: Vec<f64> = (0..=l)
        .map(|k| (0..=k.min(q.len() - 1)).map(|j| q[j] * b[k - j]).sum())
        .collect();
    let roots = if q.len() > 1 {
        polynomial_roots(&q)?
    } else {
        Vec::new()
    };
    let mut poles = Vec::with_capacity(roots.len() * stride);
    let mut axis_poles = 0usize;
    let mut nearest = 0.5 * std::f64::consts::PI;
    for root in roots {
        let on_axis = root.1 == 0.0 && root.0 > 0.0;
        let radius = rgsafemath_core::pow_certified(
            rgsafemath_core::hypot_certified(root.0, root.1),
            1.0 / stride as f64,
        );
        let angle = rgsafemath_core::atan2_certified(root.1, root.0);
        for k in 0..stride {
            let turn = (angle + 2.0 * std::f64::consts::PI * k as f64) / stride as f64;
            let pole = (
                radius * rgsafemath_core::cos_certified(turn),
                radius * rgsafemath_core::sin_certified(turn),
            );
            poles.push(pole);
            if on_axis && k == 0 {
                axis_poles += 1;
            } else {
                nearest = nearest.min(rgsafemath_core::atan2_certified(pole.1, pole.0).abs());
            }
        }
    }
    let theta = 0.5 * nearest;
    let (upper, upper_error) = ray_laplace(&p, &q, stride, theta)?;
    let (lower, lower_error) = ray_laplace(&p, &q, stride, -theta)?;
    let median = 0.5 * (upper.0 + lower.0);
    let lateral = 0.5 * (upper.1 - lower.1);
    let quadrature = upper_error + lower_error;
    if !(median.is_finite() && lateral.is_finite() && quadrature.is_finite()) {
        return Err(Refusal::NotFinite {
            index: n,
            value: exact(f64::NAN),
        });
    }
    Ok(Lateral {
        median,
        lateral,
        quadrature,
        degrees: (l, q.len() - 1),
        poles,
        axis_poles,
    })
}

/// `ln |Σ c_k s^k|`, its unit phase, and `ln Σ |c_k| |s|^k`. Outside the
/// unit circle the reversed polynomial in `1/s` is used, so no power of `s`
/// overflows.
fn log_polynomial(c: &[f64], s: Pole) -> (f64, Pole, f64) {
    let norm = rgsafemath_core::hypot_certified(s.0, s.1);
    let (value, magnitude, shift, rotation) = if norm <= 1.0 {
        (
            chorner(c, s),
            polynomial_magnitude(c, norm),
            0.0,
            (1.0, 0.0),
        )
    } else {
        let reversed: Vec<f64> = c.iter().rev().copied().collect();
        let z = cdiv((1.0, 0.0), s);
        let degree = (c.len() - 1) as f64;
        let angle = degree * rgsafemath_core::atan2_certified(s.1, s.0);
        (
            chorner(&reversed, z),
            polynomial_magnitude(&reversed, 1.0 / norm),
            degree * rgsafemath_core::ln_certified(norm),
            (
                rgsafemath_core::cos_certified(angle),
                rgsafemath_core::sin_certified(angle),
            ),
        )
    };
    let modulus = rgsafemath_core::hypot_certified(value.0, value.1);
    let unit = if modulus > 0.0 {
        cmul((value.0 / modulus, value.1 / modulus), rotation)
    } else {
        rotation
    };
    (
        rgsafemath_core::ln_certified(modulus) + shift,
        unit,
        rgsafemath_core::ln_certified(magnitude) + shift,
    )
}

fn polynomial_magnitude(c: &[f64], radius: f64) -> f64 {
    c.iter()
        .rev()
        .fold(0.0, |sum, value| sum * radius + value.abs())
}

/// Gauss–Kronrod 7/15 abscissae and weights on `[-1, 1]` (QUADPACK `qk15`).
const XGK: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0,
];
const WGK: [f64; 8] = [
    0.022_935_322_010_529_22,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_2,
    0.140_653_259_715_525_9,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_8,
];
const WG: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_7,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

/// The fifteen `(x, Kronrod weight, Gauss weight)` triples on `[-1, 1]`.
pub(crate) fn gk15() -> [(f64, f64, f64); 15] {
    let mut out = [(0.0, 0.0, 0.0); 15];
    let mut index = 0;
    for k in 0..7 {
        let gauss = if k % 2 == 1 { WG[k / 2] } else { 0.0 };
        out[index] = (-XGK[k], WGK[k], gauss);
        out[index + 1] = (XGK[k], WGK[k], gauss);
        index += 2;
    }
    out[14] = (0.0, WGK[7], WG[3]);
    out
}

struct RayPanel {
    left: f64,
    right: f64,
    kronrod: Pole,
    error: f64,
    noise: f64,
}

/// `∫_0^∞ e^{-t} p(s)/q(s) dt`, `s = t^stride`, along `t = r e^{iθ}` with
/// `r = u/(1 - u)`, by adaptive Gauss–Kronrod 7/15 in `u ∈ [0, 1]`.
///
/// The worst panel is split until the summed `|K15 - G7|` is below the
/// rounding of the integrand and of the panel sums, estimated node by node
/// from `Σ |p_k| |s|^k` and `Σ |q_k| |s|^k`. A panel too narrow to split
/// refuses. Returns the integral and the summed `|K15 - G7|`.
fn ray_laplace(p: &[f64], q: &[f64], stride: usize, theta: f64) -> Result<(Pole, f64), Refusal> {
    let direction = (
        rgsafemath_core::cos_certified(theta),
        rgsafemath_core::sin_certified(theta),
    );
    let rule = gk15();
    let degrees = ((p.len() - 1) as f64, (q.len() - 1) as f64);
    let integrand = |u: f64| -> Result<(Pole, f64), Refusal> {
        let r = u / (1.0 - u);
        if !r.is_finite() {
            return Ok(((0.0, 0.0), 0.0));
        }
        let t = (r * direction.0, r * direction.1);
        let mut s = t;
        for _ in 1..stride {
            s = cmul(s, t);
        }
        let (log_p, unit_p, log_p_abs) = log_polynomial(p, s);
        let (log_q, unit_q, log_q_abs) = log_polynomial(q, s);
        let log_weight = -t.0 - 2.0 * rgsafemath_core::ln_certified(1.0 - u) - log_q;
        let magnitude = rgsafemath_core::exp_certified(log_p + log_weight);
        let numerator_noise = rgsafemath_core::exp_certified(log_p_abs + log_weight);
        let condition_q = rgsafemath_core::exp_certified(log_q_abs - log_q);
        if !(magnitude.is_finite() && numerator_noise.is_finite() && condition_q.is_finite()) {
            return Err(Refusal::NotFinite {
                index: q.len(),
                value: exact(u),
            });
        }
        let unit = cmul(
            cmul(unit_p, (unit_q.0, -unit_q.1)),
            (
                rgsafemath_core::cos_certified(t.1),
                -rgsafemath_core::sin_certified(t.1),
            ),
        );
        let value = cmul((magnitude * unit.0, magnitude * unit.1), direction);
        let noise = f64::EPSILON
            * (degrees.0 * numerator_noise + (degrees.1 * condition_q + 1.0) * magnitude);
        Ok((value, noise))
    };
    let panel = |left: f64, right: f64| -> Result<RayPanel, Refusal> {
        let half = 0.5 * (right - left);
        let centre = 0.5 * (right + left);
        let mut kronrod = (0.0, 0.0);
        let mut gauss = (0.0, 0.0);
        let mut noise = 0.0;
        let mut mass = 0.0;
        for (x, wk, wg) in rule {
            let (value, node_noise) = integrand(centre + half * x)?;
            kronrod.0 += wk * half * value.0;
            kronrod.1 += wk * half * value.1;
            gauss.0 += wg * half * value.0;
            gauss.1 += wg * half * value.1;
            noise += wk * half * node_noise;
            mass += wk * half * rgsafemath_core::hypot_certified(value.0, value.1);
        }
        noise += rule.len() as f64 * f64::EPSILON * mass;
        Ok(RayPanel {
            left,
            right,
            kronrod,
            error: rgsafemath_core::hypot_certified(kronrod.0 - gauss.0, kronrod.1 - gauss.1),
            noise,
        })
    };
    let mut panels = vec![panel(0.0, 1.0)?];
    loop {
        let error: f64 = panels.iter().map(|panel| panel.error).sum();
        let noise: f64 = panels.iter().map(|panel| panel.noise).sum();
        if error <= noise {
            let value = panels.iter().fold((0.0, 0.0), |sum, panel| {
                (sum.0 + panel.kronrod.0, sum.1 + panel.kronrod.1)
            });
            return Ok((value, error));
        }
        let worst = panels
            .iter()
            .enumerate()
            .fold((0usize, f64::NEG_INFINITY), |worst, (index, panel)| {
                if panel.error > worst.1 {
                    (index, panel.error)
                } else {
                    worst
                }
            })
            .0;
        let (left, right) = (panels[worst].left, panels[worst].right);
        let middle = 0.5 * (left + right);
        if !(middle > left && middle < right) {
            return Err(Refusal::Quadrature {
                panels: panels.len(),
                error,
                noise,
            });
        }
        panels.swap_remove(worst);
        panels.push(panel(left, middle)?);
        panels.push(panel(middle, right)?);
    }
}

/// The hypothesis a conditional enclosure rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hypothesis {
    /// `F` is a Stieltjes function of `ε`.
    Stieltjes,
    /// The Borel transform of `F`'s series is a Stieltjes function of its
    /// Borel variable, and its Laplace integral is `F`.
    BorelStieltjes,
}

/// A model whose `F` is a Stieltjes function by an explicit positive measure.
#[derive(Debug, Clone, Copy)]
pub enum StieltjesWitness {
    /// A pure quartic barrier top, `J_2 < 0`, `J_4 > 0` and no other `J_k`,
    /// with `z = J_4 ε / (24 J_2²)`. Then `F(z) = E exp(-z s⁴)` for a
    /// standard normal `s`, and `Γ_n = (-1)^n (4n - 1)!! z^n / n!`. The law
    /// of `s⁴` has density `∝ u^{-3/4} exp(-sqrt(u) / 2)`, a product of
    /// completely monotone functions, so `F` is the Laplace transform of a
    /// completely monotone density: a Stieltjes function. Its Borel
    /// transform is `Σ (-16 z ζ)^n E[(T_1 T_2)^n]` for independent
    /// `T_1 ~ Beta(1/4, 3/4)` and `T_2 ~ Beta(3/4, 1/4)`, because
    /// `(4n - 1)!! / n!² = 16^n π^{-1} 2^{-1/2} Γ(n + 1/4) Γ(n + 3/4) / n!²`
    /// by Legendre duplication, and each `Γ(n + a) / n!` is a Beta moment.
    /// So `B(ζ) = E [1 / (1 + 16 z ζ T_1 T_2)]` is Stieltjes in `ζ`.
    QuarticTop { z: Interval },
    /// A `sech²` barrier top `V_0 sech²(q / a)` with `c = V_0 / ε`. Then
    /// `F = E [1 / (1 + s² / (2c))]` for a standard normal `s`, a Stieltjes
    /// function whose measure is the law of `s²`, and
    /// `Γ_n = (-1)^n (2n - 1)!! / (2c)^n`. Its Borel transform is
    /// `(1 + ζ / c)^{-1/2} = E [1 / (1 + ζ t / c)]` for `t` on the arcsine
    /// law, because `(2n - 1)!! / n! = C(2n, n) / 2^n`.
    SechSquaredTop { c: Interval },
}

impl StieltjesWitness {
    /// Whether the model's Borel transform is a Stieltjes function by an
    /// explicit positive measure, as the variant documentation proves. The
    /// proof needs the parameter to be positive, so an invalid parameter
    /// gives `false`.
    pub fn borel_stieltjes(&self) -> bool {
        match self {
            StieltjesWitness::QuarticTop { .. } | StieltjesWitness::SechSquaredTop { .. } => {
                self.parameter_valid()
            }
        }
    }

    /// `z` or `c`.
    pub fn parameter(&self) -> Interval {
        match self {
            StieltjesWitness::QuarticTop { z } => *z,
            StieltjesWitness::SechSquaredTop { c } => *c,
        }
    }

    /// Whether the parameter is nonempty, finite and strictly positive.
    pub fn parameter_valid(&self) -> bool {
        let parameter = self.parameter();
        finite(&parameter) && parameter.inf() > 0.0
    }

    /// The same model at another parameter.
    fn with_parameter(&self, parameter: Interval) -> StieltjesWitness {
        match self {
            StieltjesWitness::QuarticTop { .. } => StieltjesWitness::QuarticTop { z: parameter },
            StieltjesWitness::SechSquaredTop { .. } => {
                StieltjesWitness::SechSquaredTop { c: parameter }
            }
        }
    }

    /// The parameters at which `Γ_index` (`index >= 1`) is `gamma`, as an
    /// enclosure, or `None` when no positive parameter gives that sign and
    /// size. `|Γ_k|` is `m_k z^k` for the quartic and `m_k c^-k` for the
    /// `sech²`, with `m_k` the magnitude at parameter one.
    fn parameter_for(&self, index: usize, gamma: Interval) -> Option<Interval> {
        let sign_ok = if index % 2 == 0 {
            gamma.inf() > 0.0
        } else {
            gamma.sup() < 0.0
        };
        if !sign_ok {
            return None;
        }
        let magnitude = if index % 2 == 0 { gamma } else { -gamma };
        let unit = self.with_parameter(Interval::ONE).coefficient(index);
        let unit = if index % 2 == 0 { unit } else { -unit };
        let ratio = match self {
            StieltjesWitness::QuarticTop { .. } => magnitude / unit,
            StieltjesWitness::SechSquaredTop { .. } => unit / magnitude,
        };
        if !(finite(&ratio) && ratio.inf() > 0.0) {
            return None;
        }
        let k = exact(index as f64);
        Some((ratio.log() / k).exp())
    }

    /// `Γ_index` of the model.
    pub fn coefficient(&self, index: usize) -> Interval {
        let mut value = if index % 2 == 0 {
            Interval::ONE
        } else {
            -Interval::ONE
        };
        match self {
            StieltjesWitness::QuarticTop { z } => {
                for k in 1..=index {
                    let k = k as f64;
                    value = value * exact(4.0 * k - 1.0) * exact(4.0 * k - 3.0) / exact(k);
                }
                value * z.pown(index as i32)
            }
            StieltjesWitness::SechSquaredTop { c } => {
                for k in 1..=index {
                    value *= exact(2.0 * k as f64 - 1.0);
                }
                value / (exact(2.0) * *c).pown(index as i32)
            }
        }
    }
}

/// One convergent of the S-fraction, the Padé approximant
/// `[numerator/denominator]` of the series at the physical `ε`.
#[derive(Debug, Clone, Copy)]
pub struct Convergent {
    pub numerator: usize,
    pub denominator: usize,
    pub value: Interval,
}

/// The two closing convergents of an S-fraction and the hull between them.
#[derive(Debug, Clone)]
pub struct Enclosure {
    /// From the lower end of `lower` to the upper end of `upper`.
    pub factor: Interval,
    pub lower: Convergent,
    pub upper: Convergent,
    /// `a_1, …, a_N`, every one positive.
    pub fraction: Vec<Interval>,
}

/// An enclosure of `F`, proved or conditional on a hypothesis.
#[derive(Debug, Clone)]
pub enum Bracket {
    Proven {
        witness: StieltjesWitness,
        enclosure: Enclosure,
    },
    Conditional {
        hypothesis: Hypothesis,
        enclosure: Enclosure,
    },
}

impl Bracket {
    pub fn enclosure(&self) -> &Enclosure {
        match self {
            Bracket::Proven { enclosure, .. } | Bracket::Conditional { enclosure, .. } => enclosure,
        }
    }

    /// `ln F`, rounded outward. A conditional enclosure is refused.
    pub fn log_factor(&self) -> Result<Interval, Refusal> {
        match self {
            Bracket::Proven { enclosure, .. } => Ok(enclosure.factor.log()),
            Bracket::Conditional { hypothesis, .. } => Err(Refusal::Conditional {
                hypothesis: *hypothesis,
            }),
        }
    }
}

/// Coefficient `index` of the fraction must be positive.
fn positive(index: usize, value: Interval) -> Result<Interval, Refusal> {
    if !finite(&value) {
        Err(Refusal::NotFinite { index, value })
    } else if value.inf() > 0.0 {
        Ok(value)
    } else if value.sup() < 0.0 {
        Err(Refusal::NotStieltjes { index, value })
    } else {
        Err(Refusal::Undetermined { index, value })
    }
}

/// The coefficients restricted to the witness at one shared parameter.
///
/// Each `Γ_k` narrows the parameter to the values that reproduce it; the
/// intersection of all of them, with the witness's own interval, is the
/// parameter the returned witness carries. A coefficient the model cannot
/// give at any common parameter is a [`Refusal::WitnessMismatch`]. The
/// coefficient enclosures are then the series' intersected with the model's
/// at that parameter.
fn joint_coefficients(
    coefficients: &[Interval],
    witness: StieltjesWitness,
) -> Result<(StieltjesWitness, Vec<Interval>), Refusal> {
    if !witness.parameter_valid() {
        return Err(Refusal::WitnessParameter {
            parameter: witness.parameter(),
        });
    }
    for (index, value) in coefficients.iter().enumerate() {
        if !finite(value) {
            return Err(Refusal::NotFinite {
                index,
                value: *value,
            });
        }
    }
    let mut parameter = witness.parameter();
    for (index, series) in coefficients.iter().enumerate().skip(1) {
        let allowed = witness.parameter_for(index, *series);
        match allowed {
            Some(allowed) if !parameter.disjoint(allowed) => {
                parameter = parameter.intersection(allowed);
            }
            _ => {
                return Err(Refusal::WitnessMismatch {
                    index,
                    series: *series,
                    witness: witness.with_parameter(parameter).coefficient(index),
                });
            }
        }
    }
    let narrowed = witness.with_parameter(parameter);
    let mut joint = Vec::with_capacity(coefficients.len());
    for (index, series) in coefficients.iter().enumerate() {
        let model = narrowed.coefficient(index);
        if series.disjoint(model) {
            return Err(Refusal::WitnessMismatch {
                index,
                series: *series,
                witness: model,
            });
        }
        joint.push(series.intersection(model));
    }
    Ok((narrowed, joint))
}

/// Series of `1 / s` for `s_0 = 1`.
fn reciprocal(s: &[Interval]) -> Vec<Interval> {
    let mut r = vec![Interval::ONE];
    for n in 1..s.len() {
        let mut sum = Interval::ZERO;
        for j in 1..=n {
            sum += s[j] * r[n - j];
        }
        r.push(-sum);
    }
    r
}

/// `Γ_0 / T_k`, `T_k = 1 + a_1 / (1 + … / (1 + a_k))`.
fn convergent(head: Interval, fraction: &[Interval]) -> Convergent {
    let mut tail = Interval::ONE;
    for a in fraction.iter().rev() {
        tail = Interval::ONE + *a / tail;
    }
    let k = fraction.len();
    Convergent {
        numerator: k / 2,
        denominator: k - k / 2,
        value: head / tail,
    }
}

/// S-fraction of `Σ c_n` at the physical `ε` and its closing convergents.
///
/// `1 / g = 1 + a z g_1(z)` with `g = Σ c_n z^n / c_0` and `g_1(0) = 1`
/// gives `a` and `g_1` from `g`; each step uses one more coefficient. The
/// leading coefficient of every `g_k` is one by construction, not by
/// dividing an enclosure by itself.
fn s_fraction(c: &[Interval]) -> Result<Enclosure, Refusal> {
    let head = match c.first() {
        Some(head) => positive(0, *head)?,
        None => return Err(Refusal::Order { coefficients: 0 }),
    };
    let mut g = vec![Interval::ONE];
    g.extend(c[1..].iter().map(|value| *value / head));
    let mut fraction = Vec::with_capacity(c.len() - 1);
    while g.len() > 1 {
        let r = reciprocal(&g);
        let a = positive(fraction.len() + 1, r[1])?;
        fraction.push(a);
        g = vec![Interval::ONE];
        g.extend(r[2..].iter().map(|value| *value / a));
    }
    let n = fraction.len();
    if n == 0 {
        return Err(Refusal::Order {
            coefficients: c.len(),
        });
    }
    let last = convergent(head, &fraction);
    let previous = convergent(head, &fraction[..n - 1]);
    let (lower, upper) = if n % 2 == 0 {
        (previous, last)
    } else {
        (last, previous)
    };
    Ok(Enclosure {
        factor: Interval::new(lower.value.inf(), upper.value.sup()),
        lower,
        upper,
        fraction,
    })
}

/// The Borel-Laplace enclosure of `F` and what it was built from.
#[derive(Debug, Clone)]
pub struct BorelEnclosure {
    /// From the lower end of `lower` to the upper end of `upper`.
    pub factor: Interval,
    /// Midpoint-rule enclosure of `∫ e^{-ζ} L(ζ) dζ` over `[0, T]` for the
    /// odd convergent `L` of the Borel S-fraction; the integral is above its
    /// lower end.
    pub lower: Interval,
    /// Trapezoid-rule enclosure of `∫ e^{-ζ} U(ζ) dζ` over `[0, T]` plus the
    /// tail bound `U(T) e^{-T}`, for the even convergent `U`; the integral
    /// is below its upper end.
    pub upper: Interval,
    /// Number of `a_k` in the odd and the even convergent.
    pub terms: (usize, usize),
    /// `a_1, …, a_N` of `B(ζ) = b_0 / (1 + a_1 ζ / (1 + a_2 ζ / …))`, every
    /// one positive.
    pub fraction: Vec<Interval>,
    /// Number of quadrature panels.
    pub panels: usize,
}

/// A Borel-Laplace enclosure of `F`, proved or conditional on a hypothesis.
#[derive(Debug, Clone)]
pub enum BorelBracket {
    Proven {
        witness: StieltjesWitness,
        enclosure: BorelEnclosure,
    },
    Conditional {
        hypothesis: Hypothesis,
        enclosure: BorelEnclosure,
    },
}

impl BorelBracket {
    pub fn enclosure(&self) -> &BorelEnclosure {
        match self {
            BorelBracket::Proven { enclosure, .. }
            | BorelBracket::Conditional { enclosure, .. } => enclosure,
        }
    }

    /// `ln F`, rounded outward. A conditional enclosure is refused.
    pub fn log_factor(&self) -> Result<Interval, Refusal> {
        match self {
            BorelBracket::Proven { enclosure, .. } => Ok(enclosure.factor.log()),
            BorelBracket::Conditional { hypothesis, .. } => Err(Refusal::Conditional {
                hypothesis: *hypothesis,
            }),
        }
    }
}

/// Quadrature panels `(start, end, count)` over `[0, BOREL_TAIL]`. Each
/// panel width, `2^-16`, `6 / 98304 = 2^-14` and `2^-11`, is a power of two,
/// so every node is an exact double; the counts themselves are not.
const BOREL_SEGMENTS: [(f64, f64, usize); 3] =
    [(0.0, 2.0, 131072), (2.0, 8.0, 98304), (8.0, 40.0, 65536)];

/// Where the integral is cut; the tail is bounded by its value here.
const BOREL_TAIL: f64 = 40.0;

/// `n!`, rounded outward.
fn factorial(n: usize) -> Interval {
    let mut value = Interval::ONE;
    for k in 2..=n {
        value *= exact(k as f64);
    }
    value
}

/// `b_0 / (1 + a_1 x / (1 + … / (1 + a_k x)))`.
fn borel_convergent(head: Interval, fraction: &[Interval], x: Interval) -> Interval {
    let mut tail = Interval::ONE;
    for a in fraction.iter().rev() {
        tail = Interval::ONE + *a * x / tail;
    }
    head / tail
}

/// Enclosure of `∫_0^∞ e^{-ζ} B(ζ) dζ` for `B(ζ) = Σ c_n ζ^n / n!` when `B`
/// is Stieltjes in `ζ`.
///
/// The S-fraction of the Borel series has the closing convergents `L` (odd)
/// and `U` (even), `L ≤ B ≤ U` on `ζ ≥ 0`. Both are completely monotone, so
/// `f = e^{-ζ} L` and `e^{-ζ} U` are convex and decreasing: the midpoint sum
/// of `f` is below its integral, the trapezoid sum of `e^{-ζ} U` is above
/// its integral, and `∫_T^∞ e^{-ζ} U ≤ U(T) e^{-T}`.
fn borel_enclosure(c: &[Interval]) -> Result<BorelEnclosure, Refusal> {
    let borel: Vec<Interval> = c
        .iter()
        .enumerate()
        .map(|(n, value)| *value / factorial(n))
        .collect();
    let fraction = s_fraction(&borel)?.fraction;
    let head = borel[0];
    let n = fraction.len();
    let (odd, even) = if n % 2 == 0 { (n - 1, n) } else { (n, n - 1) };
    let lower_fraction = &fraction[..odd];
    let upper_fraction = &fraction[..even];

    let (lower, mut upper, panels) = gauss_jacobi_quad::midpoint_trapezoid_enclosure(
        &BOREL_SEGMENTS,
        |middle| {
            borel_convergent(head, lower_fraction, middle) * rgsafemath_core::exp_certified(-middle)
        },
        |point| {
            borel_convergent(head, upper_fraction, point) * rgsafemath_core::exp_certified(-point)
        },
        exact,
    )
    .map_err(SiError::from)?;
    let tail = exact(BOREL_TAIL);
    upper += borel_convergent(head, upper_fraction, tail) * rgsafemath_core::exp_certified(-tail);
    let factor = Interval::new(lower.inf(), upper.sup());
    if !finite(&factor) {
        return Err(Refusal::NotFinite {
            index: n,
            value: factor,
        });
    }
    Ok(BorelEnclosure {
        factor,
        lower,
        upper,
        terms: (odd, even),
        fraction,
        panels,
    })
}

#[cfg(test)]
mod median_tests {
    use super::*;

    fn euler(sign: f64, x: f64, terms: usize) -> Series {
        let mut factorial = 1.0;
        let coefficients = (0..terms)
            .map(|n| {
                if n > 0 {
                    factorial *= n as f64;
                }
                let value = sign.powi(n as i32) * factorial * x.powi(n as i32);
                Interval::new(value, value)
            })
            .collect();
        Series::from_coefficients(coefficients)
    }

    #[test]
    fn median_borel_pade_reproduces_the_euler_series() {
        // Σ (-1)^n n! x^n is Stieltjes: (1/x) e^{1/x} E₁(1/x) = 0.91563333939788…
        let alternating = euler(-1.0, 0.1, 9).median_borel_pade().expect("median");
        assert!((alternating.median - 0.915_633_339_397_880_8).abs() < 1.0e-10);
        assert!(alternating.lateral.abs() < 1.0e-12);
        assert_eq!(alternating.axis_poles, 0);
        // Σ n! x^n has its Borel pole on the axis: the median is the principal
        // value (1/x) e^{-1/x} Ei(1/x), and Im S_+ = π e^{-1/x}/x in size.
        let forward = euler(1.0, 0.1, 9).median_borel_pade().expect("median");
        assert!((forward.median - 1.131_470_204_734_107_8).abs() < 1.0e-9);
        assert!((forward.lateral.abs() - 1.426_280_858_153_15e-3).abs() < 1.0e-9);
        assert_eq!(forward.axis_poles, 1);
        // Σ (2n)! x^{2n} in stride 2 has Borel poles at ±1/x: the median is the
        // mean of the two cases above and the lateral part is half the first.
        let even: Vec<f64> = (0..5)
            .map(|n| (1..=2 * n).map(|k| k as f64).product::<f64>() * 0.1f64.powi(2 * n))
            .collect();
        let stride = median_borel_pade(&even, &[0.0; 5], 2).expect("median");
        let mean = 0.5 * (1.131_470_204_734_107_8 + 0.915_633_339_397_880_8);
        assert!((stride.median - mean).abs() < 1.0e-9);
        assert!((stride.lateral.abs() - 0.5 * 1.426_280_858_153_15e-3).abs() < 1.0e-9);
        assert_eq!(stride.axis_poles, 1);
        eprintln!(
            "alternating {:.15} forward {:.15} lateral {:.6e} degrees {:?}",
            alternating.median, forward.median, forward.lateral, forward.degrees
        );
    }
}
