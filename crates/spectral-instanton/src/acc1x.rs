//! First-order anharmonic correction of the semiclassical instanton rate.
//!
//! The longitudinal coefficient is [`two_loop`]: the cosine-basis Wick sum on
//! the resolvent of the full periodic fluctuation operator. The negative
//! eigenvalue stays in that resolvent. A periodic discretisation of the same
//! orbit, with only the time-translation mode removed, is required to still
//! show that negative eigenvalue; a count of zero is refused.
//!
//! On the coupled Eckart–Morse surface the instanton lies on `y = 0`, the
//! Hessian is diagonal there, and every mixed third derivative vanishes. The
//! transverse cubic and quartic diagrams therefore use the harmonic Green
//! function at `V_yy = m ω²` with the same three weights, and the reactant
//! Morse series is subtracted. The cumulant is [`apply_first_order`].
//!
//! An action deficit `β(V‡ − E) − W` that is not above 1 means the omitted
//! barrier-top sector is not smaller than `e^{-1}`. That neighbourhood, and a
//! period that is not below crossover, is [`Acc1xRefusal::NearCrossover`].
//! The deficit field is `None` when it was not computed. A deficit that is not
//! finite is [`Acc1xRefusal::NonFiniteDeficit`] and is never stored as zero.
//! A diagram ladder that misses the certification bar is
//! [`Acc1xRefusal::JetNotConverged`]. A summed bar on a certified `ln κ`
//! above that line is [`Acc1xRefusal::UncertifiedRateBar`]. The scattering
//! oracle is [`ScatteringRate`], which is not a certified rate.
//!
//! [`rank_absolute_errors`] compares two absolute log-errors. The gap has to
//! exceed the sum of the two approximation bars and the exact bar. Otherwise
//! the result is [`Acc1xRanking::UnresolvedWithinBar`], and the smaller
//! central value is not chosen.
//!
//! The symmetric exact rate is the analytic transmission integral. The
//! asymmetric and coupled rates are a log-derivative scattering integral on
//! the same potentials, with the convergence bar equal to the sum of the
//! step, range, quadrature and channel gaps. The coupled bar also includes
//! `β` times the DVR ground-state miss. A wing step used for that bound stays
//! at most `1/√(2 m ω)`.
//!
//! A log-derivative step or outer bound that is not finite and strictly
//! positive is [`Acc1xRefusal::PropagatorStep`]. The march does not replace
//! that step or run on without a bound. A scattering energy that is not
//! finite is [`Acc1xRefusal::NonFiniteEnergy`]. A curvature or channel
//! eigenvalue that is not finite is [`Acc1xRefusal::NonFiniteCurvature`].
//! A Morse width that is not finite is [`Acc1xRefusal::NonFiniteSigma`].

use std::fmt;

use crate::counter::CallCounter;
use crate::error::{Acc1xRefusal, SiError, TwoLoopRefusal};
use crate::golden::gauss_legendre;
use crate::hill::{action_tolerance, LN_KAPPA_CERTIFICATION_BAR};
use crate::linalg;
use crate::log_domain::log_cosh;
use crate::next_order::{
    action_diagrams, apply_first_order, spectral_second_derivative, DiagramBoundary, DiagramPath,
};
use crate::orbit::{solve_orbit, OrbitFrame, OrbitSeed};
use crate::outward::{add_up, div_up, neg_ln_one_minus_up, sub_down};
use crate::pes::Pes;
use crate::quantum_rate::{AsymmetricEckart, Eckart};
use crate::spectral::{cosine_path, ExternalMotion, PI};
use crate::twoloop::{two_loop, AsymmetricEckart as TwoLoopAsymmetric};
use rgsafemath_core::{log_add_exp_certified, log_sinh_positive, log_sum_exp_certified};

/// Leading instanton, the linear order-ħ factor, and the cumulant, as
/// `ln κ`, with the bars on those logarithms summed from the pieces named
/// in the fields.
#[derive(Clone, Debug)]
pub struct Acc1xRate {
    pub ln_kappa_leading: f64,
    pub ln_kappa_linear: f64,
    pub ln_kappa_cumulant: f64,
    pub gamma1: f64,
    pub gamma1_longitudinal: f64,
    pub gamma1_transverse: f64,
    /// Numerical bound on `Γ₁`: the longitudinal ladder bar plus the
    /// transverse trapezoid gap.
    pub bar_gamma1: f64,
    pub bar_leading: f64,
    pub bar_linear: f64,
    pub bar_cumulant: f64,
    pub action_deficit: f64,
    pub reduced_beta: f64,
    /// Negative eigenvalues kept after the time-translation mode is removed.
    pub negative_modes: usize,
}

/// Dušek, Lawrence and Richardson, J. Chem. Phys. 164, 024104 (2026),
/// Eqs. (31) and (34)–(36), at `β = 2 β_c`.
#[derive(Clone, Copy, Debug)]
pub struct PaperEckart {
    pub gamma: f64,
    pub mass: f64,
    pub width: f64,
    pub omega: f64,
    pub chi_inf: f64,
    pub chi_0: f64,
    pub reduced_beta: f64,
}

/// The transverse diagrams and the trapezoid gap that bounds them.
#[derive(Clone, Copy, Debug)]
pub struct TransverseJet {
    pub gamma: f64,
    pub gap: f64,
    pub nodes: usize,
}

/// Uncertified thermal-transmission oracle.
///
/// This is not an [`Acc1xRate`]. `ln_kappa` is a comparison value, not a
/// certified rate, and `bar` is not capped by the certification bar.
#[derive(Clone, Copy, Debug)]
pub struct ScatteringRate {
    pub rate: f64,
    pub ln_kappa: f64,
    pub bar: f64,
}

/// Roundoff accepted on a transmission probability outside `[0, 1]`.
const TRANSMISSION_ROUNDOFF: f64 = 1.0e-6;

/// `β |E₀^{DVR} − E₀|` at or above this is refused. A smaller miss is an
/// oracle-bar term.
const DVR_LN_TOLERANCE: f64 = 1.0e-5;

/// Which instanton logarithm a resolved ranking named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acc1xTerm {
    Leading,
    Linear,
    Cumulant,
}

impl fmt::Display for Acc1xTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Acc1xTerm::Leading => "leading",
            Acc1xTerm::Linear => "linear",
            Acc1xTerm::Cumulant => "cumulant",
        })
    }
}

/// Absolute-log-error comparison of two instanton logarithms.
///
/// `UnresolvedWithinBar` is the result when the gap does not exceed the
/// summed bar. That arm does not name a closer term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Acc1xRanking {
    Closer { term: Acc1xTerm, gap: f64, bar: f64 },
    UnresolvedWithinBar { gap: f64, bar: f64 },
}

impl fmt::Display for Acc1xRanking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Acc1xRanking::UnresolvedWithinBar { gap, bar } => {
                write!(f, "unresolved within bar:gap={gap:.8e}:bar={bar:.8e}")
            }
            Acc1xRanking::Closer { term, gap, bar } => {
                write!(f, "closer:{term}:gap={gap:.8e}:bar={bar:.8e}")
            }
        }
    }
}

/// Sign of `ln κ_approx − ln κ_exact` after the summed bar.
///
/// `UnresolvedWithinBar` means the central error is not larger than the bar,
/// so the sign is not a result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Acc1xErrorSign {
    Negative { magnitude: f64, bar: f64 },
    Positive { magnitude: f64, bar: f64 },
    UnresolvedWithinBar { magnitude: f64, bar: f64 },
}

impl fmt::Display for Acc1xErrorSign {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Acc1xErrorSign::Negative { magnitude, bar } => {
                write!(f, "negative:magnitude={magnitude:.8e}:bar={bar:.8e}")
            }
            Acc1xErrorSign::Positive { magnitude, bar } => {
                write!(f, "positive:magnitude={magnitude:.8e}:bar={bar:.8e}")
            }
            Acc1xErrorSign::UnresolvedWithinBar { magnitude, bar } => {
                write!(
                    f,
                    "unresolved within bar:magnitude={magnitude:.8e}:bar={bar:.8e}"
                )
            }
        }
    }
}

/// Paper parameters. `γ = 12`, `m = 1836`, `a = 0.6604`, Morse
/// `ω_e = 0.0032`, `χ_∞ = 0.01`, `χ_0 = 0.1`.
pub fn paper_eckart() -> PaperEckart {
    PaperEckart {
        gamma: 12.0,
        mass: 1836.0,
        width: 0.6604,
        omega: 0.0032,
        chi_inf: 0.01,
        chi_0: 0.1,
        reduced_beta: 2.0,
    }
}

impl PaperEckart {
    pub fn barrier(self) -> f64 {
        let g = self.gamma;
        g * g / (2.0 * PI * PI * self.mass * self.width * self.width)
    }

    pub fn beta(self) -> f64 {
        self.reduced_beta * self.gamma / self.barrier()
    }
}

/// Classical one-dimensional TST rate `e^{-β V‡} / √(2 π β m)` for the
/// paper Eckart barrier. The coupled leading-order instanton rate uses this
/// normalisation because the transverse curvature does not depend on `χ`.
pub fn paper_tst_rate() -> Result<f64, SiError> {
    let paper = paper_eckart();
    let beta = paper.beta();
    let rate = rgsafemath_core::exp_certified(-beta * paper.barrier())
        / (2.0 * PI * beta * paper.mass).sqrt();
    if !(rate > 0.0) || !rate.is_finite() {
        return Err(SiError::value("the paper TST rate was not positive"));
    }
    Ok(rate)
}

/// Analytic continuum transmission of `V = V0 sech²(x/a)` at opacity `gamma`.
pub fn continuum_eckart_transmission(
    gamma: f64,
    energy: f64,
    barrier: f64,
) -> Result<f64, SiError> {
    if !(gamma > 0.5 * PI) || !(energy > 0.0) || !(barrier > 0.0) {
        return Err(SiError::value("Eckart transmission arguments"));
    }
    let wave = gamma * (energy / barrier).sqrt();
    let shape = (gamma * gamma - 0.25 * PI * PI).sqrt();
    let sh = rgsafemath_core::sinh_certified(wave);
    let ch = rgsafemath_core::cosh_certified(shape);
    let probability = (sh * sh) / (sh * sh + ch * ch);
    if !probability.is_finite() {
        return Err(SiError::value("Eckart transmission was not finite"));
    }
    Ok(probability)
}

/// Refuse a deficit that is not above 1, and refuse a non-finite deficit
/// without recording it as zero.
fn require_action_deficit(reduced_beta: f64, deficit: f64) -> Result<(), SiError> {
    if !deficit.is_finite() {
        return Err(SiError::acc1x(Acc1xRefusal::NonFiniteDeficit {
            reduced_beta,
        }));
    }
    if !(reduced_beta > 1.0) || !(deficit > 1.0) {
        return Err(SiError::acc1x(Acc1xRefusal::NearCrossover {
            reduced_beta,
            action_deficit: Some(deficit),
        }));
    }
    Ok(())
}

/// First-order and cumulant `ln κ` for the symmetric Eckart barrier of
/// opacity `gamma` at `β = reduced_beta * β_c`. `mass` scales the barrier
/// the way [`two_loop`]'s Eckart tests do; `ln κ` and `Γ₁` depend on
/// `gamma` and `reduced_beta`.
pub fn symmetric_eckart_rate(
    gamma: f64,
    mass: f64,
    reduced_beta: f64,
) -> Result<Acc1xRate, SiError> {
    if !(gamma > 0.5 * PI) || !(mass > 0.0) || !reduced_beta.is_finite() {
        return Err(SiError::value("symmetric Eckart arguments"));
    }
    let deficit = gamma * (reduced_beta - 1.0) * (reduced_beta - 1.0) / reduced_beta;
    require_action_deficit(reduced_beta, deficit)?;
    let barrier = gamma * gamma / (2.0 * PI * PI * mass);
    let beta = reduced_beta * 2.0 * PI * PI * mass / gamma;
    let mut pes = Eckart {
        barrier,
        width: 1.0,
        mass,
    };
    let mut rate = first_order(&mut pes, mass, 0.0, beta)?;
    let samples = eckart_instanton_samples(barrier, 1.0, mass, beta, 48)?;
    rate.negative_modes = negative_modes_along(&mut pes, mass, beta, &samples)?;
    if rate.negative_modes == 0 {
        return Err(SiError::value(
            "the periodic fluctuation operator kept no negative mode",
        ));
    }
    if (rate.action_deficit - deficit).abs() > 1.0e-8 * deficit {
        return Err(SiError::value(
            "the orbit action deficit disagreed with the Eckart closed form",
        ));
    }
    Ok(rate)
}

/// Paper asymmetric Eckart barrier at `β = 2 β_c = 4π`
/// (`V∞ = −18/π`, `V0 = 13.5/π`, `a = 8/√(3π)`, `m = 1`).
pub fn asymmetric_eckart_rate() -> Result<Acc1xRate, SiError> {
    let v0 = 13.5 / PI;
    let v_inf = -18.0 / PI;
    let width = 8.0 / (3.0 * PI).sqrt();
    let mut pes = TwoLoopAsymmetric {
        a: v_inf,
        b: 4.0 * v0,
        ell: width / 2.0,
        mass: 1.0,
    };
    let x_ts = pes.saddle();
    let beta = 4.0 * PI;
    let mut rate = first_order(&mut pes, 1.0, x_ts, beta)?;
    let energy = pes.evaluate(&[x_ts], 1, 1, 0).energy[0];
    let samples = orbit_samples(&mut pes, 1.0, x_ts, energy, beta, 48)?;
    rate.negative_modes = negative_modes_along(&mut pes, 1.0, beta, &samples)?;
    if rate.negative_modes == 0 {
        return Err(SiError::value(
            "the periodic fluctuation operator kept no negative mode",
        ));
    }
    Ok(rate)
}

/// Coupled Eckart–Morse rate at the paper temperature `β = 2 β_c`.
/// `sigma` is `σ_e`. The longitudinal piece is the symmetric Eckart
/// instanton; the transverse piece is [`transverse_jet`].
pub fn eckart_morse_rate(sigma: f64) -> Result<Acc1xRate, SiError> {
    require_sigma(sigma)?;
    let paper = paper_eckart();
    let longitudinal = symmetric_eckart_rate(paper.gamma, 1.0, paper.reduced_beta)?;
    let transverse = transverse_jet(sigma)?;
    assemble(longitudinal, transverse.gamma, transverse.gap)
}

/// Reactant Morse coefficient `β ω χ [1/4 + 1/(2 sinh²(β ω/2))]`.
pub fn morse_reactant_gamma(beta: f64, omega: f64, chi: f64) -> Result<f64, SiError> {
    if !(beta > 0.0) || !(omega > 0.0) || !(chi > 0.0) {
        return Err(SiError::value("Morse reactant arguments"));
    }
    let theta = 0.5 * beta * omega;
    let sh = rgsafemath_core::sinh_certified(theta);
    let gamma = beta * omega * chi * (0.25 + 1.0 / (2.0 * sh * sh));
    if !gamma.is_finite() {
        return Err(SiError::value("Morse reactant coefficient was not finite"));
    }
    Ok(gamma)
}

/// Transverse `Γ₁(χ(x(τ))) − Γ₁(χ_∞)`, refined until the trapezoid gap is
/// inside the certification bar. A non-finite `σ_e` is
/// [`Acc1xRefusal::NonFiniteSigma`].
pub fn transverse_jet(sigma: f64) -> Result<TransverseJet, SiError> {
    require_sigma(sigma)?;
    let mut nodes = 64usize;
    let mut value = transverse_value(sigma, nodes)?;
    loop {
        let doubled = match nodes.checked_mul(2) {
            Some(count) if count <= 4096 => count,
            _ => {
                return Err(SiError::acc1x(Acc1xRefusal::JetNotConverged {
                    stage: std::borrow::Cow::Borrowed("transverse"),
                    gap: value.abs(),
                    tolerance: LN_KAPPA_CERTIFICATION_BAR,
                }));
            }
        };
        let next = transverse_value(sigma, doubled)?;
        let gap = (next - value).abs();
        if !gap.is_finite() || !next.is_finite() {
            return Err(SiError::acc1x(Acc1xRefusal::JetNotConverged {
                stage: std::borrow::Cow::Borrowed("transverse"),
                gap,
                tolerance: LN_KAPPA_CERTIFICATION_BAR,
            }));
        }
        if gap <= LN_KAPPA_CERTIFICATION_BAR {
            return Ok(TransverseJet {
                gamma: next,
                gap,
                nodes: doubled,
            });
        }
        if doubled == 4096 {
            return Err(SiError::acc1x(Acc1xRefusal::JetNotConverged {
                stage: std::borrow::Cow::Borrowed("transverse"),
                gap,
                tolerance: LN_KAPPA_CERTIFICATION_BAR,
            }));
        }
        value = next;
        nodes = doubled;
    }
}

/// One transverse trapezoid and its gap to twice the node count. A gap
/// above the certification bar is [`Acc1xRefusal::JetNotConverged`].
pub fn transverse_jet_at_nodes(sigma: f64, nodes: usize) -> Result<TransverseJet, SiError> {
    require_sigma(sigma)?;
    if nodes < 4 {
        return Err(SiError::value("transverse node count"));
    }
    let coarse = transverse_value(sigma, nodes)?;
    let fine = transverse_value(sigma, nodes * 2)?;
    let gap = (fine - coarse).abs();
    if !gap.is_finite() || !fine.is_finite() || gap > LN_KAPPA_CERTIFICATION_BAR {
        return Err(SiError::acc1x(Acc1xRefusal::JetNotConverged {
            stage: std::borrow::Cow::Borrowed("transverse"),
            gap,
            tolerance: LN_KAPPA_CERTIFICATION_BAR,
        }));
    }
    Ok(TransverseJet {
        gamma: fine,
        gap,
        nodes: nodes * 2,
    })
}

fn assemble(
    longitudinal: Acc1xRate,
    transverse: f64,
    transverse_gap: f64,
) -> Result<Acc1xRate, SiError> {
    if !transverse.is_finite() || !(transverse_gap >= 0.0) || !transverse_gap.is_finite() {
        return Err(SiError::acc1x(Acc1xRefusal::JetNotConverged {
            stage: std::borrow::Cow::Borrowed("transverse"),
            gap: transverse_gap,
            tolerance: LN_KAPPA_CERTIFICATION_BAR,
        }));
    }
    let gamma1 = longitudinal.gamma1_longitudinal + transverse;
    let first = apply_first_order(longitudinal.ln_kappa_leading, gamma1, 1.0)?;
    let bar_gamma1 = longitudinal.bar_gamma1 + transverse_gap;
    let bar_cumulant = longitudinal.bar_leading + bar_gamma1;
    let bar_linear = linear_bound(longitudinal.bar_leading, bar_gamma1, gamma1)?;
    if longitudinal.negative_modes == 0 {
        return Err(SiError::value(
            "the periodic fluctuation operator kept no negative mode",
        ));
    }
    require_certified_bar(bar_cumulant)?;
    require_certified_bar(bar_linear)?;
    Ok(Acc1xRate {
        ln_kappa_leading: longitudinal.ln_kappa_leading,
        ln_kappa_linear: first.linear_ln_kappa,
        ln_kappa_cumulant: first.cumulant_ln_kappa,
        gamma1,
        gamma1_longitudinal: longitudinal.gamma1_longitudinal,
        gamma1_transverse: transverse,
        bar_gamma1,
        bar_leading: longitudinal.bar_leading,
        bar_linear,
        bar_cumulant,
        action_deficit: longitudinal.action_deficit,
        reduced_beta: longitudinal.reduced_beta,
        negative_modes: longitudinal.negative_modes,
    })
}

/// `bar_leading − ln(1 − δ/(1 + Γ₁))`, with every step rounded upward.
fn linear_bound(bar_leading: f64, delta_gamma: f64, gamma1: f64) -> Result<f64, SiError> {
    let denom = sub_down(1.0, -gamma1);
    let ratio = div_up(delta_gamma, denom);
    if denom <= 0.0 || !ratio.is_finite() || !(ratio < 1.0) {
        return Err(SiError::acc1x(Acc1xRefusal::JetNotConverged {
            stage: std::borrow::Cow::Borrowed("linear_bound"),
            gap: delta_gamma,
            tolerance: denom,
        }));
    }
    let bound = add_up(bar_leading, neg_ln_one_minus_up(ratio));
    if !bound.is_finite() || !(bound >= 0.0) {
        return Err(SiError::acc1x(Acc1xRefusal::JetNotConverged {
            stage: std::borrow::Cow::Borrowed("linear_bound"),
            gap: delta_gamma,
            tolerance: LN_KAPPA_CERTIFICATION_BAR,
        }));
    }
    Ok(bound)
}

/// A certified `ln κ` whose summed bar exceeds the certification line is
/// [`Acc1xRefusal::UncertifiedRateBar`]. The rate is not returned.
fn require_certified_bar(bar: f64) -> Result<(), SiError> {
    let tolerance = LN_KAPPA_CERTIFICATION_BAR;
    if !bar.is_finite() || !(bar >= 0.0) {
        return Err(SiError::acc1x(Acc1xRefusal::JetNotConverged {
            stage: std::borrow::Cow::Borrowed("ln_kappa"),
            gap: bar,
            tolerance,
        }));
    }
    if bar > tolerance {
        return Err(SiError::acc1x(Acc1xRefusal::UncertifiedRateBar {
            bar,
            tolerance,
        }));
    }
    Ok(())
}

fn first_order<P: Pes>(pes: &mut P, mass: f64, x_ts: f64, beta: f64) -> Result<Acc1xRate, SiError> {
    let directional = pes.directional(&[x_ts], &[1.0])?;
    let curvature = directional.value[0];
    if !(curvature < 0.0) || !curvature.is_finite() {
        return Err(SiError::value("the saddle has no negative curvature"));
    }
    let beta_c = 2.0 * PI * (mass / -curvature).sqrt();
    let reduced = beta / beta_c;
    if !reduced.is_finite() {
        return Err(SiError::acc1x(Acc1xRefusal::NonFiniteDeficit {
            reduced_beta: reduced,
        }));
    }
    if !(reduced > 1.0) {
        return Err(SiError::acc1x(Acc1xRefusal::NearCrossover {
            reduced_beta: reduced,
            action_deficit: None,
        }));
    }
    let mut counter = CallCounter::default();
    let solved = match two_loop(pes, 1, mass, x_ts, beta, &mut counter) {
        Ok(value) => value,
        Err(SiError::TwoLoop(TwoLoopRefusal::NoOrbit {
            beta,
            beta_crossover,
        })) => {
            let reduced_beta = beta / beta_crossover;
            if !reduced_beta.is_finite() {
                return Err(SiError::acc1x(Acc1xRefusal::NonFiniteDeficit {
                    reduced_beta,
                }));
            }
            return Err(SiError::acc1x(Acc1xRefusal::NearCrossover {
                reduced_beta,
                action_deficit: None,
            }));
        }
        Err(SiError::TwoLoop(TwoLoopRefusal::NotConverged {
            stage,
            bar,
            tolerance,
        })) => {
            return Err(SiError::acc1x(Acc1xRefusal::JetNotConverged {
                stage,
                gap: bar,
                tolerance,
            }));
        }
        Err(other) => return Err(other),
    };
    require_action_deficit(reduced, solved.action_deficit)?;
    let first = apply_first_order(solved.ln_kappa_instanton, solved.gamma1, 1.0)?;
    let bar_linear = linear_bound(solved.bar_instanton, solved.bar_numeric, solved.gamma1)?;
    let rate = Acc1xRate {
        ln_kappa_leading: solved.ln_kappa_instanton,
        ln_kappa_linear: first.linear_ln_kappa,
        ln_kappa_cumulant: first.cumulant_ln_kappa,
        gamma1: solved.gamma1,
        gamma1_longitudinal: solved.gamma1,
        gamma1_transverse: 0.0,
        bar_gamma1: solved.bar_numeric,
        bar_leading: solved.bar_instanton,
        bar_linear,
        bar_cumulant: solved.bar_instanton + solved.bar_numeric,
        action_deficit: solved.action_deficit,
        reduced_beta: reduced,
        negative_modes: 0,
    };
    if !rate.ln_kappa_leading.is_finite()
        || !rate.ln_kappa_linear.is_finite()
        || !rate.ln_kappa_cumulant.is_finite()
    {
        return Err(SiError::acc1x(Acc1xRefusal::JetNotConverged {
            stage: std::borrow::Cow::Borrowed("ln_kappa"),
            gap: rate.bar_cumulant,
            tolerance: LN_KAPPA_CERTIFICATION_BAR,
        }));
    }
    require_certified_bar(rate.bar_cumulant)?;
    require_certified_bar(rate.bar_linear)?;
    Ok(rate)
}

fn eckart_instanton_samples(
    barrier: f64,
    width: f64,
    mass: f64,
    beta: f64,
    nodes: usize,
) -> Result<Vec<f64>, SiError> {
    let curvature = -2.0 * barrier / (width * width);
    let beta_c = 2.0 * PI * (mass / -curvature).sqrt();
    let reduced = beta / beta_c;
    if !reduced.is_finite() {
        return Err(SiError::acc1x(Acc1xRefusal::NonFiniteDeficit {
            reduced_beta: reduced,
        }));
    }
    if !(reduced > 1.0) {
        return Err(SiError::acc1x(Acc1xRefusal::NearCrossover {
            reduced_beta: reduced,
            action_deficit: None,
        }));
    }
    let amplitude = (reduced * reduced - 1.0).sqrt();
    let mut samples = vec![0.0; nodes];
    for (index, sample) in samples.iter_mut().enumerate() {
        let phase = 2.0 * PI * (index as f64) / (nodes as f64);
        *sample = width
            * rgsafemath_core::asinh_certified(amplitude * rgsafemath_core::cos_certified(phase));
    }
    Ok(samples)
}

fn orbit_samples<P: Pes>(
    pes: &mut P,
    mass: f64,
    x_ts: f64,
    energy: f64,
    beta: f64,
    nodes: usize,
) -> Result<Vec<f64>, SiError> {
    let directional = pes.directional(&[x_ts], &[1.0])?;
    let mut counter = CallCounter::default();
    let instanton = solve_orbit(
        &OrbitSeed::Saddle {
            x_ts: &[x_ts],
            rayleigh: directional.value[0],
            mode: &[1.0],
        },
        &OrbitFrame {
            masses: &[mass],
            motion: ExternalMotion::None,
        },
        energy,
        beta,
        pes,
        &mut counter,
        action_tolerance(),
    )?;
    let tau: Vec<f64> = (0..nodes)
        .map(|index| beta * (index as f64) / (nodes as f64))
        .collect();
    Ok(cosine_path(
        &instanton.coeff,
        instanton.k_count,
        1,
        beta,
        &tau,
    ))
}

fn negative_modes_along<P: Pes>(
    pes: &mut P,
    mass: f64,
    beta: f64,
    samples: &[f64],
) -> Result<usize, SiError> {
    let nodes = samples.len();
    if nodes < 4 {
        return Err(SiError::value("fluctuation sample count"));
    }
    let mut curvature = vec![0.0; nodes];
    let mut third = vec![0.0; nodes];
    let mut fourth = vec![0.0; nodes];
    let mut velocity = vec![0.0; nodes];
    for (index, &x) in samples.iter().enumerate() {
        let jet = pes.directional(&[x], &[1.0])?;
        curvature[index] = jet.value[0];
        third[index] = jet.cubic[0];
        fourth[index] = jet.quartic[0];
    }
    let acceleration = spectral_second_derivative(samples, beta)?;
    // Velocity from the centred periodic difference of the same samples.
    // The overlap only has to pick out the translational mode.
    for index in 0..nodes {
        let ahead = samples[(index + 1) % nodes];
        let behind = samples[(index + nodes - 1) % nodes];
        velocity[index] = (ahead - behind) * (nodes as f64) / (2.0 * beta);
    }
    let diagrams = action_diagrams(&DiagramPath {
        mass,
        dt: beta / nodes as f64,
        curvature: &curvature,
        third: &third,
        fourth: &fourth,
        velocity: Some(&velocity),
        acceleration: Some(&acceleration),
        boundary: DiagramBoundary::Periodic,
    })?;
    Ok(diagrams.negative_count)
}

fn require_sigma(sigma: f64) -> Result<(), SiError> {
    if !sigma.is_finite() {
        return Err(SiError::acc1x(Acc1xRefusal::NonFiniteSigma { sigma }));
    }
    if !(sigma > 0.0) {
        return Err(SiError::value("Morse coupling width"));
    }
    Ok(())
}

fn transverse_value(sigma: f64, nodes: usize) -> Result<f64, SiError> {
    require_sigma(sigma)?;
    let paper = paper_eckart();
    let beta = paper.beta();
    let reduced = paper.reduced_beta;
    let amplitude = (reduced * reduced - 1.0).sqrt();
    let mut chi = vec![0.0; nodes];
    for (index, value) in chi.iter_mut().enumerate() {
        let phase = 2.0 * PI * (index as f64) / (nodes as f64);
        let position = paper.width
            * rgsafemath_core::asinh_certified(amplitude * rgsafemath_core::cos_certified(phase));
        let gaussian = rgsafemath_core::exp_certified(-position * position / (2.0 * sigma * sigma));
        *value = paper.chi_inf + (paper.chi_0 - paper.chi_inf) * gaussian;
    }
    let along = wick_morse(&chi, paper.mass, paper.omega, beta)?;
    let reactant = morse_reactant_gamma(beta, paper.omega, paper.chi_inf)?;
    let gamma = along - reactant;
    if !gamma.is_finite() {
        return Err(SiError::value("transverse coefficient was not finite"));
    }
    Ok(gamma)
}

/// Figure-eight, dumbbell and sunset on a harmonic oscillator whose cubic
/// and quartic vertices follow `χ(τ)`. `V'' = m ω²` does not.
fn wick_morse(chi: &[f64], mass: f64, omega: f64, beta: f64) -> Result<f64, SiError> {
    let nodes = chi.len();
    if nodes < 4 || !(mass > 0.0) || !(omega > 0.0) || !(beta > 0.0) {
        return Err(SiError::value("Morse diagram grid"));
    }
    let theta = 0.5 * beta * omega;
    let sinh_theta = rgsafemath_core::sinh_certified(theta);
    if !(sinh_theta > 0.0) || !sinh_theta.is_finite() {
        return Err(SiError::value("Morse thermal angle"));
    }
    let weight = beta / nodes as f64;
    let green0 = rgsafemath_core::cosh_certified(theta) / (2.0 * mass * omega * sinh_theta);
    let mut green = vec![0.0; nodes];
    let mut green3 = vec![0.0; nodes];
    for lag in 0..nodes {
        let time = weight * lag as f64;
        let value = rgsafemath_core::cosh_certified(omega * (0.5 * beta - time))
            / (2.0 * mass * omega * sinh_theta);
        green[lag] = value;
        green3[lag] = value * value * value;
    }
    let cubic_scale = -3.0 * mass * omega * omega;
    let mut figure = 0.0;
    let mut dumbbell = 0.0;
    let mut sunset = 0.0;
    let mut cubic = vec![0.0; nodes];
    for (index, &value) in chi.iter().enumerate() {
        if !(value > 0.0) || !value.is_finite() {
            return Err(SiError::value("Morse anharmonicity was not positive"));
        }
        let alpha = (2.0 * mass * omega * value).sqrt();
        cubic[index] = cubic_scale * alpha;
        let fourth = 14.0 * mass * mass * omega * omega * omega * value;
        figure += fourth;
    }
    figure *= weight * (-0.125) * green0 * green0;
    for i in 0..nodes {
        let mut image_linear = 0.0;
        let mut image_cubic = 0.0;
        for j in 0..nodes {
            let lag = if i >= j { i - j } else { nodes - (j - i) };
            image_linear += green[lag] * cubic[j];
            image_cubic += green3[lag] * cubic[j];
        }
        dumbbell += cubic[i] * image_linear;
        sunset += cubic[i] * image_cubic;
    }
    dumbbell *= weight * weight * 0.125 * green0 * green0;
    sunset *= weight * weight / 12.0;
    let sum = figure + dumbbell + sunset;
    if !sum.is_finite() {
        return Err(SiError::value("Morse diagrams were not finite"));
    }
    Ok(sum)
}

// --- log-derivative scattering ------------------------------------------------

#[derive(Clone, Copy)]
struct Cx {
    re: f64,
    im: f64,
}

impl Cx {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }
    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
    fn scale(self, factor: f64) -> Self {
        Self {
            re: self.re * factor,
            im: self.im * factor,
        }
    }
    fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

fn cx_div(num: Cx, den: Cx) -> Result<Cx, SiError> {
    let scale = den.norm2();
    if !(scale > 0.0) || !scale.is_finite() {
        return Err(SiError::value("a complex division had a zero denominator"));
    }
    Ok(Cx::new(
        (num.re * den.re + num.im * den.im) / scale,
        (num.im * den.re - num.re * den.im) / scale,
    ))
}

fn refused_step(h_fine: f64, h_wing: f64, xmax: f64) -> SiError {
    let h = if !h_fine.is_finite() || !(h_fine > 0.0) {
        h_fine
    } else {
        h_wing
    };
    SiError::acc1x(Acc1xRefusal::PropagatorStep { h, xmax })
}

/// Iterations that cover `[-xmax, xmax]` at the shorter step, plus slack for
/// the final partial step. A march that exceeds the budget is not advancing.
fn propagator_budget(h_fine: f64, h_wing: f64, xmax: f64) -> Result<u64, SiError> {
    if !h_fine.is_finite()
        || !(h_fine > 0.0)
        || !h_wing.is_finite()
        || !(h_wing > 0.0)
        || !xmax.is_finite()
        || !(xmax > 0.0)
    {
        return Err(refused_step(h_fine, h_wing, xmax));
    }
    let steps = (2.0 * xmax / h_fine.min(h_wing)).ceil();
    if !steps.is_finite() || !(steps >= 1.0) || steps > 1.0e8 {
        return Err(refused_step(h_fine, h_wing, xmax));
    }
    Ok((steps as u64).saturating_add(8))
}

fn leftward_step(
    x: f64,
    h_fine: f64,
    h_wing: f64,
    xmax: f64,
    fine_radius: f64,
) -> Result<(f64, f64), SiError> {
    let step = if x.abs() < fine_radius {
        h_fine
    } else {
        h_wing
    };
    if !step.is_finite() || !(step > 0.0) || !x.is_finite() || !xmax.is_finite() {
        return Err(SiError::acc1x(Acc1xRefusal::PropagatorStep {
            h: step,
            xmax,
        }));
    }
    let remaining = x + xmax;
    let h = if step < remaining { step } else { remaining };
    if !h.is_finite() || !(h > 0.0) {
        return Err(SiError::acc1x(Acc1xRefusal::PropagatorStep { h, xmax }));
    }
    let next = x - h;
    if !next.is_finite() || !(next < x) {
        return Err(SiError::acc1x(Acc1xRefusal::PropagatorStep { h, xmax }));
    }
    Ok((h, next))
}

fn riccati_step(y: Cx, curvature: f64, dh: f64) -> Result<Cx, SiError> {
    if !curvature.is_finite() || !dh.is_finite() || !y.re.is_finite() || !y.im.is_finite() {
        let value = if !curvature.is_finite() {
            curvature
        } else if !dh.is_finite() {
            dh
        } else if !y.re.is_finite() {
            y.re
        } else {
            y.im
        };
        return Err(SiError::acc1x(Acc1xRefusal::NonFiniteCurvature { value }));
    }
    if curvature > 0.0 {
        let p = curvature.sqrt();
        let z = p * dh;
        let magnitude = z.abs();
        let (cred, sred, lred) = if magnitude > 20.0 {
            let collapsed = rgsafemath_core::exp_certified(-2.0 * magnitude);
            (
                1.0 + collapsed,
                -(1.0 - collapsed) / p,
                -p * (1.0 - collapsed),
            )
        } else {
            let hyperbolic = rgsafemath_core::sinh_certified(z) / p;
            (
                rgsafemath_core::cosh_certified(z),
                hyperbolic,
                curvature * hyperbolic,
            )
        };
        let num = Cx::real(lred).add(y.scale(cred));
        let den = Cx::real(cred).add(y.scale(sred));
        return cx_div(num, den);
    }
    if curvature < 0.0 {
        let wave = (-curvature).sqrt();
        let cosine = rgsafemath_core::cos_certified(wave * dh);
        let sine = rgsafemath_core::sin_certified(wave * dh) / wave;
        let num = y.scale(cosine).add(Cx::real(curvature * sine));
        let den = Cx::real(cosine).add(y.scale(sine));
        return cx_div(num, den);
    }
    cx_div(y, Cx::real(1.0).add(y.scale(dh)))
}

#[derive(Clone, Copy)]
struct ScatterGrid {
    h_fine: f64,
    h_wing: f64,
    xmax: f64,
    energy_nodes: usize,
    energy_span: f64,
}

fn transmit_scalar<F>(
    energy: f64,
    potential: &F,
    mass: f64,
    v_left: f64,
    v_right: f64,
    h_fine: f64,
    h_wing: f64,
    xmax: f64,
) -> Result<f64, SiError>
where
    F: Fn(f64) -> f64,
{
    if !energy.is_finite() {
        return Err(SiError::acc1x(Acc1xRefusal::NonFiniteEnergy { energy }));
    }
    let budget = propagator_budget(h_fine, h_wing, xmax)?;
    if energy <= v_left {
        return Ok(0.0);
    }
    let k_left = (2.0 * mass * (energy - v_left)).sqrt();
    let mut y = if energy > v_right {
        Cx::new(0.0, (2.0 * mass * (energy - v_right)).sqrt())
    } else {
        Cx::real(-(2.0 * mass * (v_right - energy)).sqrt())
    };
    let mut x = xmax;
    let mut taken = 0u64;
    while x > -xmax {
        if taken >= budget {
            return Err(refused_step(h_fine, h_wing, xmax));
        }
        let (h, next) = leftward_step(x, h_fine, h_wing, xmax, 4.0)?;
        let mid = x - 0.5 * h;
        let q = 2.0 * mass * (potential(mid) - energy);
        y = riccati_step(y, q, -h)?;
        if !y.re.is_finite() || !y.im.is_finite() {
            return Err(SiError::value("the log derivative was not finite"));
        }
        x = next;
        taken += 1;
    }
    let k = k_left;
    let phase = Cx::new(
        rgsafemath_core::cos_certified(k * x),
        rgsafemath_core::sin_certified(k * x),
    );
    let incoming = phase.scale(1.0 / k.sqrt());
    let ik = Cx::new(0.0, k);
    let num = ik.sub(y).mul(incoming);
    let den = y.add(ik);
    let reflected_value = cx_div(num, den)?;
    let flux = reflected_value.mul(phase).scale(k.sqrt());
    accept_unit_transmission(1.0 - flux.norm2())
}

/// A finite probability outside `[0, 1]` by more than
/// [`TRANSMISSION_ROUNDOFF`] is [`Acc1xRefusal::TransmissionOutsideUnitInterval`].
fn accept_unit_transmission(probability: f64) -> Result<f64, SiError> {
    if !probability.is_finite() {
        return Err(SiError::value(
            "the transmission probability was not finite",
        ));
    }
    let tolerance = TRANSMISSION_ROUNDOFF;
    if probability < -tolerance || probability > 1.0 + tolerance {
        return Err(SiError::acc1x(
            Acc1xRefusal::TransmissionOutsideUnitInterval {
                probability,
                tolerance,
            },
        ));
    }
    Ok(probability)
}

fn thermal_scalar<F>(
    potential: &F,
    mass: f64,
    beta: f64,
    v_left: f64,
    v_right: f64,
    barrier: f64,
    grid: ScatterGrid,
) -> Result<ScatteringRate, SiError>
where
    F: Fn(f64) -> f64,
{
    if !(beta > 0.0) || !(mass > 0.0) || !(barrier > 0.0) || grid.energy_nodes < 2 {
        return Err(SiError::value("scattering thermal grid"));
    }
    let du = grid.energy_span / grid.energy_nodes as f64;
    let mut accumulator = 0.0;
    for index in 0..grid.energy_nodes {
        let u = (index as f64 + 0.5) * du;
        let energy = v_left + u / beta;
        let probability = transmit_scalar(
            energy,
            potential,
            mass,
            v_left,
            v_right,
            grid.h_fine,
            grid.h_wing,
            grid.xmax,
        )?;
        let weight = rgsafemath_core::exp_certified(-u) * probability;
        if !weight.is_finite() {
            return Err(SiError::value("a Boltzmann weight was not finite"));
        }
        accumulator += weight;
    }
    let integral = accumulator * du;
    if !(integral > 0.0) {
        return Err(SiError::value(
            "the thermal transmission integral was not positive",
        ));
    }
    let ln_kappa = beta * barrier + rgsafemath_core::ln_certified(integral);
    let rate = integral / (2.0 * PI * beta * mass).sqrt();
    if !ln_kappa.is_finite() || !(rate > 0.0) {
        return Err(SiError::value("the scattering rate was not finite"));
    }
    Ok(ScatteringRate {
        rate,
        ln_kappa,
        bar: 0.0,
    })
}

fn eckart_potential(barrier: f64, width: f64, x: f64) -> f64 {
    let sech = 1.0 / rgsafemath_core::cosh_certified(x / width);
    barrier * sech * sech
}

/// Log-derivative thermal rate of the symmetric Eckart barrier, with the
/// bar equal to the sum of the step, range and quadrature gaps on `ln κ`.
pub fn converged_symmetric_scattering(
    gamma: f64,
    mass: f64,
    width: f64,
    beta: f64,
) -> Result<ScatteringRate, SiError> {
    if !(gamma > 0.5 * PI) || !(mass > 0.0) || !(width > 0.0) || !(beta > 0.0) {
        return Err(SiError::value("symmetric scattering arguments"));
    }
    let barrier = gamma * gamma / (2.0 * PI * PI * mass * width * width);
    let potential = |x: f64| eckart_potential(barrier, width, x);
    let fine = ScatterGrid {
        h_fine: 0.02,
        h_wing: 0.02,
        xmax: 12.0,
        energy_nodes: 48,
        energy_span: 40.0,
    };
    let base = thermal_scalar(&potential, mass, beta, 0.0, 0.0, barrier, fine)?;
    let step = thermal_scalar(
        &potential,
        mass,
        beta,
        0.0,
        0.0,
        barrier,
        ScatterGrid {
            h_fine: 0.04,
            h_wing: 0.04,
            ..fine
        },
    )?;
    let range = thermal_scalar(
        &potential,
        mass,
        beta,
        0.0,
        0.0,
        barrier,
        ScatterGrid { xmax: 8.0, ..fine },
    )?;
    let quadrature = thermal_scalar(
        &potential,
        mass,
        beta,
        0.0,
        0.0,
        barrier,
        ScatterGrid {
            energy_nodes: 24,
            ..fine
        },
    )?;
    let bar = sum_abs(&[
        base.ln_kappa - step.ln_kappa,
        base.ln_kappa - range.ln_kappa,
        base.ln_kappa - quadrature.ln_kappa,
    ])?;
    Ok(ScatteringRate {
        rate: base.rate,
        ln_kappa: base.ln_kappa,
        bar,
    })
}

fn gl_thermal_ln_kappa<P>(
    transmission: &P,
    beta: f64,
    v_min: f64,
    v_ts: f64,
    panels_below: usize,
    panels_above: usize,
) -> Result<f64, SiError>
where
    P: Fn(f64) -> Result<f64, SiError>,
{
    let quad = gauss_legendre(12)?;
    let e_hi = v_ts + 32.0 / beta;
    let mut terms = Vec::with_capacity((panels_below + panels_above) * quad.phi.len());
    let mut integrate_span = |a: f64, b: f64, panels: usize| -> Result<(), SiError> {
        if !(b > a) || panels == 0 {
            return Ok(());
        }
        let step = (b - a) / panels as f64;
        for p in 0..panels {
            let lo = a + p as f64 * step;
            for (&xi, &wi) in quad.phi.iter().zip(quad.weight.iter()) {
                let e = lo + step * xi;
                let prob = transmission(e)?;
                if prob > 0.0 {
                    terms.push(
                        rgsafemath_core::ln_certified(step * wi) - beta * (e - v_ts)
                            + rgsafemath_core::ln_certified(prob),
                    );
                }
            }
        }
        Ok(())
    };
    integrate_span(v_min, v_ts, panels_below)?;
    integrate_span(v_ts, e_hi, panels_above)?;
    let log_integral = log_sum_exp_certified(&terms);
    if !log_integral.is_finite() {
        return Err(SiError::value(
            "the thermal transmission integral is empty or not finite",
        ));
    }
    Ok(rgsafemath_core::ln_certified(beta) + log_integral)
}

/// Converged 1D quantum scattering tunneling factor `ln κ` via the Riccati
/// log-derivative propagator and composite Gauss-Legendre energy quadrature in
/// log-space, returning step + range + quadrature error bar.
pub fn converged_1d_scattering<F>(
    potential: &F,
    mass: f64,
    beta: f64,
    v_left: f64,
    v_right: f64,
    v_ts: f64,
    xmax: f64,
) -> Result<ScatteringRate, SiError>
where
    F: Fn(f64) -> f64,
{
    let v_min = v_left.max(v_right);
    if !(beta > 0.0) || !(mass > 0.0) || !(v_ts > v_min) || !(xmax > 2.0) {
        return Err(SiError::value("converged_1d_scattering arguments"));
    }
    let k_typ = (2.0 * mass * (v_ts - v_left.min(v_right) + 8.0 / beta))
        .sqrt()
        .max(1.0);
    let h_base = (0.025 / k_typ).clamp(0.002, 0.012);
    let eval = |h_step: f64, xm: f64, pb: usize, pa: usize| -> Result<f64, SiError> {
        let tx = |e: f64| {
            transmit_scalar(
                e,
                potential,
                mass,
                v_left,
                v_right,
                h_step,
                h_step * 1.25,
                xm,
            )
        };
        gl_thermal_ln_kappa(&tx, beta, v_min, v_ts, pb, pa)
    };
    let fine = eval(h_base, xmax, 16, 12)?;
    let coarse_h = eval(2.0 * h_base, xmax, 16, 12)?;
    let coarse_x = eval(h_base, 0.80 * xmax, 16, 12)?;
    let coarse_q = eval(h_base, xmax, 8, 6)?;
    let bar = sum_abs(&[fine - coarse_h, fine - coarse_x, fine - coarse_q])?;
    let rate = rgsafemath_core::exp_certified(fine - beta * (v_ts - v_left))
        / (2.0 * PI * beta * mass).sqrt();
    Ok(ScatteringRate {
        rate,
        ln_kappa: fine,
        bar,
    })
}

/// Exact analytical asymmetric Eckart tunneling factor `ln κ` for
/// `V(x) = V0 sech²(x/a) + V∞ / (1 + e^{−2x/a})` using Eckart (1930) closed-form
/// quantum transmission integrated with composite Gauss-Legendre quadrature.
pub fn exact_asymmetric_eckart_ln_kappa(
    barrier: &AsymmetricEckart,
    beta: f64,
) -> Result<f64, SiError> {
    let (_, v_ts) = barrier.top()?;
    let v_left: f64 = 0.0;
    let v_right: f64 = barrier.asymptote;
    let v_min = v_left.max(v_right);
    if !(beta > 0.0) || !(v_ts > v_min) {
        return Err(SiError::value("exact_asymmetric_eckart_ln_kappa arguments"));
    }
    let c_val = 2.0 * barrier.mass * barrier.barrier * barrier.width * barrier.width - 0.25;
    let half_a = 0.5 * barrier.width;
    let tx = |e: f64| -> Result<f64, SiError> {
        if e <= v_min {
            return Ok(0.0);
        }
        let a1 = half_a * (2.0 * barrier.mass * (e - v_left)).sqrt();
        let a2 = half_a * (2.0 * barrier.mass * (e - v_right)).sqrt();
        // cosh 2π(a₁+a₂) − cosh 2π(a₁−a₂) = 2 sinh 2πa₁ sinh 2πa₂, which does
        // not cancel at the upper threshold a₂ → 0.
        let log_num = std::f64::consts::LN_2
            + log_sinh_positive(2.0 * PI * a1)
            + log_sinh_positive(2.0 * PI * a2);
        let lc_p = log_cosh(2.0 * PI * (a1 + a2));
        let log_den = if c_val >= 0.0 {
            log_add_exp_certified(lc_p, log_cosh(2.0 * PI * c_val.sqrt()))
        } else {
            let cos_d = rgsafemath_core::cos_certified(2.0 * PI * (-c_val).sqrt());
            lc_p + rgsafemath_core::ln1p_certified(cos_d * rgsafemath_core::exp_certified(-lc_p))
        };
        let p = rgsafemath_core::exp_certified(log_num - log_den).clamp(0.0, 1.0);
        Ok(p)
    };
    gl_thermal_ln_kappa(&tx, beta, v_min, v_ts, 32, 24)
}

fn asymmetric_potential(v0: f64, v_inf: f64, width: f64, x: f64) -> f64 {
    let u = x / width;
    let sech = 1.0 / rgsafemath_core::cosh_certified(u);
    let fermi = 1.0 / (1.0 + rgsafemath_core::exp_certified(-2.0 * u));
    v0 * sech * sech + v_inf * fermi
}

fn asymmetric_barrier(v0: f64, v_inf: f64, width: f64) -> Result<f64, SiError> {
    let mut x = 0.0;
    for _ in 0..40 {
        let h = 1.0e-6 * width;
        let slope = (asymmetric_potential(v0, v_inf, width, x + h)
            - asymmetric_potential(v0, v_inf, width, x - h))
            / (2.0 * h);
        let curve = (asymmetric_potential(v0, v_inf, width, x + h)
            - 2.0 * asymmetric_potential(v0, v_inf, width, x)
            + asymmetric_potential(v0, v_inf, width, x - h))
            / (h * h);
        if !slope.is_finite() || !curve.is_finite() || curve == 0.0 {
            return Err(SiError::value("the asymmetric barrier search failed"));
        }
        let step = slope / curve;
        x -= step;
        if step.abs() < 1.0e-12 * width {
            break;
        }
    }
    let height = asymmetric_potential(v0, v_inf, width, x);
    if !(height > 0.0) || !height.is_finite() {
        return Err(SiError::value("the asymmetric barrier was not positive"));
    }
    Ok(height)
}

/// Log-derivative rate of the paper asymmetric Eckart barrier at `β = 4π`.
pub fn converged_asymmetric_scattering() -> Result<ScatteringRate, SiError> {
    let v0 = 13.5 / PI;
    let v_inf = -18.0 / PI;
    let width = 8.0 / (3.0 * PI).sqrt();
    let barrier = asymmetric_barrier(v0, v_inf, width)?;
    let potential = |x: f64| asymmetric_potential(v0, v_inf, width, x);
    let beta = 4.0 * PI;
    let fine = ScatterGrid {
        h_fine: 0.02,
        h_wing: 0.05,
        xmax: 16.0,
        energy_nodes: 48,
        energy_span: 40.0,
    };
    let base = thermal_scalar(&potential, 1.0, beta, 0.0, v_inf, barrier, fine)?;
    let step = thermal_scalar(
        &potential,
        1.0,
        beta,
        0.0,
        v_inf,
        barrier,
        ScatterGrid {
            h_fine: 0.04,
            h_wing: 0.1,
            ..fine
        },
    )?;
    let range = thermal_scalar(
        &potential,
        1.0,
        beta,
        0.0,
        v_inf,
        barrier,
        ScatterGrid { xmax: 12.0, ..fine },
    )?;
    let quadrature = thermal_scalar(
        &potential,
        1.0,
        beta,
        0.0,
        v_inf,
        barrier,
        ScatterGrid {
            energy_nodes: 24,
            ..fine
        },
    )?;
    let bar = sum_abs(&[
        base.ln_kappa - step.ln_kappa,
        base.ln_kappa - range.ln_kappa,
        base.ln_kappa - quadrature.ln_kappa,
    ])?;
    Ok(ScatteringRate {
        rate: base.rate,
        ln_kappa: base.ln_kappa,
        bar,
    })
}

fn sum_abs(parts: &[f64]) -> Result<f64, SiError> {
    let mut sum = 0.0;
    for part in parts {
        if !part.is_finite() {
            return Err(SiError::value("a convergence gap was not finite"));
        }
        sum += part.abs();
    }
    if !sum.is_finite() {
        return Err(SiError::value("the summed convergence bar overflowed"));
    }
    Ok(sum)
}

fn summed_ranking_bar(parts: &[f64]) -> Result<f64, SiError> {
    let mut sum = 0.0;
    for part in parts {
        if !part.is_finite() || *part < 0.0 {
            return Err(SiError::value(
                "a ranking bar was not finite and non-negative",
            ));
        }
        sum += *part;
    }
    if !sum.is_finite() {
        return Err(SiError::value("the summed ranking bar overflowed"));
    }
    Ok(sum)
}

/// Rank `left_error` against `right_error`. The bar is the sum of
/// `left_bar`, `right_bar` and `exact_bar`. A gap that does not exceed that
/// sum is [`Acc1xRanking::UnresolvedWithinBar`].
pub fn rank_absolute_errors(
    left_error: f64,
    left_bar: f64,
    left: Acc1xTerm,
    right_error: f64,
    right_bar: f64,
    right: Acc1xTerm,
    exact_bar: f64,
) -> Result<Acc1xRanking, SiError> {
    if !left_error.is_finite() || !right_error.is_finite() {
        return Err(SiError::value("a log-error was not finite"));
    }
    let bar = summed_ranking_bar(&[left_bar, right_bar, exact_bar])?;
    let left_abs = left_error.abs();
    let right_abs = right_error.abs();
    let gap = (left_abs - right_abs).abs();
    if !gap.is_finite() {
        return Err(SiError::value("a log-error gap was not finite"));
    }
    if gap > bar {
        let term = if left_abs < right_abs { left } else { right };
        Ok(Acc1xRanking::Closer { term, gap, bar })
    } else {
        Ok(Acc1xRanking::UnresolvedWithinBar { gap, bar })
    }
}

/// Sign of one log-error. The bar is `error_bar + exact_bar`. The sign is
/// unresolved when the absolute error does not exceed that sum.
pub fn resolve_error_sign(
    error: f64,
    error_bar: f64,
    exact_bar: f64,
) -> Result<Acc1xErrorSign, SiError> {
    if !error.is_finite() {
        return Err(SiError::value("a log-error was not finite"));
    }
    let bar = summed_ranking_bar(&[error_bar, exact_bar])?;
    let magnitude = error.abs();
    if magnitude > bar {
        if error < 0.0 {
            Ok(Acc1xErrorSign::Negative { magnitude, bar })
        } else {
            Ok(Acc1xErrorSign::Positive { magnitude, bar })
        }
    } else {
        Ok(Acc1xErrorSign::UnresolvedWithinBar { magnitude, bar })
    }
}

struct MorseChannels {
    y: Vec<f64>,
    eps: Vec<f64>,
    /// Row-major `n_y` by `n_ch`, columns are the asymptotic eigenstates.
    coeff: Vec<f64>,
    n_y: usize,
    n_ch: usize,
    /// `|E₀^{DVR} − E₀|`. The oracle bar carries `β` times this miss.
    ground_miss: f64,
}

fn morse_potential(y: f64, omega: f64, chi: f64, mass: f64) -> f64 {
    let alpha = (2.0 * mass * omega * chi).sqrt();
    let z = rgsafemath_core::exp_certified(-alpha * y);
    (omega / (4.0 * chi)) * (1.0 - z) * (1.0 - z)
}

fn morse_channels(
    n_y: usize,
    y_min: f64,
    y_max: f64,
    n_ch: usize,
    mass: f64,
    omega: f64,
    chi: f64,
) -> Result<MorseChannels, SiError> {
    if n_y < n_ch + 2 || !(y_max > y_min) || n_ch == 0 {
        return Err(SiError::value("Morse channel grid"));
    }
    let dy = (y_max - y_min) / (n_y - 1) as f64;
    let coef = 1.0 / (2.0 * mass * dy * dy);
    let mut hamiltonian = vec![0.0; n_y * n_y];
    let mut y = vec![0.0; n_y];
    for row in 0..n_y {
        y[row] = y_min + dy * row as f64;
        for col in 0..n_y {
            let cell = if row == col {
                coef * (PI * PI / 3.0) + morse_potential(y[row], omega, chi, mass)
            } else {
                let gap = row as f64 - col as f64;
                let sign = if ((row as isize) - (col as isize)).abs() % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                coef * 2.0 * sign / (gap * gap)
            };
            hamiltonian[row * n_y + col] = cell;
        }
    }
    let (values, vectors) = linalg::eigh(&hamiltonian, n_y)?;
    let mut coeff = vec![0.0; n_y * n_ch];
    let mut eps = vec![0.0; n_ch];
    for state in 0..n_ch {
        eps[state] = values[state];
        for row in 0..n_y {
            coeff[row * n_ch + state] = vectors[row * n_y + state];
        }
    }
    let analytic = omega * (0.5 - chi * 0.25);
    let ground_miss = (eps[0] - analytic).abs();
    if !ground_miss.is_finite() {
        return Err(SiError::value("the DVR Morse ground energy was not finite"));
    }
    Ok(MorseChannels {
        y,
        eps,
        coeff,
        n_y,
        n_ch,
        ground_miss,
    })
}

/// `β |E₀^{DVR} − E₀|`. The Boltzmann weight uses the DVR eigenvalue and the
/// reactant partition uses the analytic levels, so this is the leading
/// shift of `ln κ`. A term that is not below [`DVR_LN_TOLERANCE`] is
/// [`Acc1xRefusal::DvrGroundMiss`].
fn dvr_ln_bar(beta: f64, miss: f64) -> Result<f64, SiError> {
    if !(beta > 0.0) || !beta.is_finite() || !miss.is_finite() || miss < 0.0 {
        return Err(SiError::value("DVR ground-state miss"));
    }
    let ln_bar = beta * miss;
    if !ln_bar.is_finite() || !(ln_bar < DVR_LN_TOLERANCE) {
        return Err(SiError::acc1x(Acc1xRefusal::DvrGroundMiss {
            miss,
            ln_bar,
            tolerance: DVR_LN_TOLERANCE,
        }));
    }
    Ok(ln_bar)
}

fn morse_partition(beta: f64, omega: f64, chi: f64) -> Result<f64, SiError> {
    let mut partition = 0.0;
    let mut level = 0usize;
    loop {
        let x = level as f64 + 0.5;
        if x >= 0.5 / chi {
            break;
        }
        let energy = omega * (x - chi * x * x);
        partition += rgsafemath_core::exp_certified(-beta * energy);
        level += 1;
        if level > 10_000 {
            return Err(SiError::value("Morse partition did not terminate"));
        }
    }
    if !(partition > 0.0) || !partition.is_finite() {
        return Err(SiError::value("Morse partition was not positive"));
    }
    Ok(partition)
}

fn channel_potential(
    x: f64,
    channels: &MorseChannels,
    sigma: Option<f64>,
    mass: f64,
    omega: f64,
    chi_inf: f64,
    chi_0: f64,
    barrier: f64,
    width: f64,
) -> Vec<f64> {
    let chi = match sigma {
        Some(sigma) => {
            chi_inf
                + (chi_0 - chi_inf) * rgsafemath_core::exp_certified(-x * x / (2.0 * sigma * sigma))
        }
        None => chi_inf,
    };
    let n = channels.n_ch;
    let mut coupling = vec![0.0; n * n];
    for row in 0..channels.n_y {
        let delta = morse_potential(channels.y[row], omega, chi, mass)
            - morse_potential(channels.y[row], omega, chi_inf, mass);
        for a in 0..n {
            let left = channels.coeff[row * n + a];
            for b in 0..n {
                coupling[a * n + b] += left * delta * channels.coeff[row * n + b];
            }
        }
    }
    let shift = eckart_potential(barrier, width, x);
    let mut potential = coupling;
    for state in 0..n {
        potential[state * n + state] += channels.eps[state] + shift;
    }
    potential
}

fn cx_matmul(left: &[Cx], right: &[Cx], n: usize) -> Vec<Cx> {
    let mut out = vec![Cx::real(0.0); n * n];
    for row in 0..n {
        for col in 0..n {
            let mut acc = Cx::real(0.0);
            for mid in 0..n {
                acc = acc.add(left[row * n + mid].mul(right[mid * n + col]));
            }
            out[row * n + col] = acc;
        }
    }
    out
}

/// `Uᵀ Y U` when `into` is set, otherwise `U Y Uᵀ`. `vectors` holds the
/// eigenvectors as columns.
fn sandwich(y: &[Cx], vectors: &[f64], n: usize, into: bool) -> Vec<Cx> {
    let mut tmp = vec![Cx::real(0.0); n * n];
    let mut out = vec![Cx::real(0.0); n * n];
    if into {
        for row in 0..n {
            for col in 0..n {
                let mut acc = Cx::real(0.0);
                for src in 0..n {
                    acc = acc.add(y[src * n + col].scale(vectors[src * n + row]));
                }
                tmp[row * n + col] = acc;
            }
        }
        for row in 0..n {
            for col in 0..n {
                let mut acc = Cx::real(0.0);
                for src in 0..n {
                    acc = acc.add(tmp[row * n + src].scale(vectors[src * n + col]));
                }
                out[row * n + col] = acc;
            }
        }
    } else {
        for row in 0..n {
            for col in 0..n {
                let mut acc = Cx::real(0.0);
                for src in 0..n {
                    acc = acc.add(y[src * n + col].scale(vectors[row * n + src]));
                }
                tmp[row * n + col] = acc;
            }
        }
        for row in 0..n {
            for col in 0..n {
                let mut acc = Cx::real(0.0);
                for src in 0..n {
                    acc = acc.add(tmp[row * n + src].scale(vectors[col * n + src]));
                }
                out[row * n + col] = acc;
            }
        }
    }
    out
}

fn transfer_diag(lam: f64, dh: f64) -> Result<(f64, f64, f64), SiError> {
    if !lam.is_finite() || !dh.is_finite() {
        let value = if !lam.is_finite() { lam } else { dh };
        return Err(SiError::acc1x(Acc1xRefusal::NonFiniteCurvature { value }));
    }
    let (cosine, sine, lam_sine) = if lam > 1.0e-18 {
        let p = lam.sqrt();
        let z = p * dh;
        let hyperbolic = rgsafemath_core::sinh_certified(z) / p;
        (
            rgsafemath_core::cosh_certified(z),
            hyperbolic,
            lam * hyperbolic,
        )
    } else if lam < -1.0e-18 {
        let wave = (-lam).sqrt();
        let sine = rgsafemath_core::sin_certified(wave * dh) / wave;
        (rgsafemath_core::cos_certified(wave * dh), sine, lam * sine)
    } else {
        (1.0, dh, 0.0)
    };
    if !cosine.is_finite() || !sine.is_finite() || !lam_sine.is_finite() {
        return Err(SiError::value("a channel transfer weight was not finite"));
    }
    Ok((cosine, sine, lam_sine))
}

/// Exact constant-curvature map `Y ↦ (L + C Y)(C + S Y)⁻¹` in the
/// eigenbasis. `C`, `S` and `L` are diagonal. The caller keeps
/// `|√|λ| Δx| ≤ 1`, so the weights stay finite.
fn map_log_derivative(y: &[Cx], lambda: &[f64], dh: f64, n: usize) -> Result<Vec<Cx>, SiError> {
    let mut num = vec![Cx::real(0.0); n * n];
    let mut den = vec![Cx::real(0.0); n * n];
    for row in 0..n {
        let (cosine, sine, lam_sine) = transfer_diag(lambda[row], dh)?;
        for col in 0..n {
            num[row * n + col] = y[row * n + col].scale(cosine);
            den[row * n + col] = y[row * n + col].scale(sine);
        }
        num[row * n + row] = num[row * n + row].add(Cx::real(lam_sine));
        den[row * n + row] = den[row * n + row].add(Cx::real(cosine));
    }
    let mut identity = vec![Cx::real(0.0); n * n];
    for row in 0..n {
        identity[row * n + row] = Cx::real(1.0);
    }
    let inverse = solve_complex(&den, &identity, n, n)?;
    let mapped = cx_matmul(&num, &inverse, n);
    if mapped
        .iter()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return Err(SiError::value("a channel log derivative was not finite"));
    }
    Ok(mapped)
}

fn propagate_log_derivative(
    energy: f64,
    channels: &MorseChannels,
    sigma: Option<f64>,
    mass: f64,
    omega: f64,
    chi_inf: f64,
    chi_0: f64,
    barrier: f64,
    width: f64,
    h_fine: f64,
    h_wing: f64,
    xmax: f64,
) -> Result<(Vec<Cx>, f64), SiError> {
    let n = channels.n_ch;
    let mut log_derivative = vec![Cx::real(0.0); n * n];
    for state in 0..n {
        let eps = channels.eps[state];
        log_derivative[state * n + state] = if energy > eps {
            Cx::new(0.0, (2.0 * mass * (energy - eps)).sqrt())
        } else {
            Cx::real(-(2.0 * mass * (eps - energy)).sqrt())
        };
    }
    let budget = propagator_budget(h_fine, h_wing, xmax)?;
    let mut x = xmax;
    let mut taken = 0u64;
    while x > -xmax {
        if taken >= budget {
            return Err(refused_step(h_fine, h_wing, xmax));
        }
        let (h, next) = leftward_step(x, h_fine, h_wing, xmax, 3.0)?;
        let mid = x - 0.5 * h;
        let potential = channel_potential(
            mid, channels, sigma, mass, omega, chi_inf, chi_0, barrier, width,
        );
        let mut qmat = vec![0.0; n * n];
        for row in 0..n {
            for col in 0..n {
                qmat[row * n + col] = 2.0 * mass * potential[row * n + col];
            }
            qmat[row * n + row] -= 2.0 * mass * energy;
        }
        let (lambda, vectors) = linalg::eigh(&qmat, n)?;
        let mut curvature = 0.0;
        for value in &lambda {
            if !value.is_finite() {
                return Err(SiError::acc1x(Acc1xRefusal::NonFiniteCurvature {
                    value: *value,
                }));
            }
            let magnitude = value.abs().sqrt();
            if !magnitude.is_finite() {
                return Err(SiError::acc1x(Acc1xRefusal::NonFiniteCurvature {
                    value: *value,
                }));
            }
            if magnitude > curvature {
                curvature = magnitude;
            }
        }
        let span = curvature * h;
        if !span.is_finite() {
            return Err(SiError::acc1x(Acc1xRefusal::NonFiniteCurvature {
                value: curvature,
            }));
        }
        let pieces = if span > 1.0 { span.ceil() } else { 1.0 };
        if !(pieces >= 1.0) || pieces > 100_000.0 {
            return Err(SiError::value("the channel step could not be subdivided"));
        }
        let dh = -h / pieces;
        let mut rotated = sandwich(&log_derivative, &vectors, n, true);
        for _piece in 0..pieces as usize {
            rotated = map_log_derivative(&rotated, &lambda, dh, n)?;
        }
        log_derivative = sandwich(&rotated, &vectors, n, false);
        x = next;
        taken += 1;
    }
    Ok((log_derivative, x))
}

fn transmission_from_log(
    energy: f64,
    channels: &MorseChannels,
    log_derivative: &[Cx],
    x: f64,
    mass: f64,
) -> Result<f64, SiError> {
    if !energy.is_finite() {
        return Err(SiError::acc1x(Acc1xRefusal::NonFiniteEnergy { energy }));
    }
    let n = channels.n_ch;
    let mut open = Vec::new();
    let mut closed = Vec::new();
    for (index, &eps) in channels.eps.iter().enumerate() {
        if !eps.is_finite() {
            return Err(SiError::acc1x(Acc1xRefusal::NonFiniteEnergy {
                energy: eps,
            }));
        }
        if energy > eps {
            open.push(index);
        } else {
            closed.push(index);
        }
    }
    let n_open = open.len();
    let n_closed = closed.len();
    if n_open == 0 {
        return Ok(0.0);
    }
    let mut order = open.clone();
    order.extend_from_slice(&closed);
    let mut y = vec![Cx::real(0.0); n * n];
    for row in 0..n {
        for col in 0..n {
            y[row * n + col] = log_derivative[order[row] * n + order[col]];
        }
    }
    let mut k = vec![0.0; n_open];
    let mut incoming = vec![Cx::real(0.0); n_open * n_open];
    for (column, &state) in open.iter().enumerate() {
        k[column] = (2.0 * mass * (energy - channels.eps[state])).sqrt();
        let phase = Cx::new(
            rgsafemath_core::cos_certified(k[column] * x),
            rgsafemath_core::sin_certified(k[column] * x),
        );
        incoming[column * n_open + column] = phase.scale(1.0 / k[column].sqrt());
    }
    let unknowns = n_open + n_closed;
    let mut matrix = vec![Cx::real(0.0); unknowns * unknowns];
    let mut rhs = vec![Cx::real(0.0); unknowns * n_open];
    for row in 0..n_open {
        for col in 0..n_open {
            matrix[row * unknowns + col] = y[row * n + col];
        }
        matrix[row * unknowns + row] = matrix[row * unknowns + row].add(Cx::new(0.0, k[row]));
        for col in 0..n_closed {
            matrix[row * unknowns + n_open + col] = y[row * n + n_open + col];
        }
        for column in 0..n_open {
            let mut acc = incoming[row * n_open + column].mul(Cx::new(0.0, k[row]));
            for source in 0..n_open {
                acc = acc.sub(y[row * n + source].mul(incoming[source * n_open + column]));
            }
            rhs[row * n_open + column] = acc;
        }
    }
    for row in 0..n_closed {
        for col in 0..n_open {
            matrix[(n_open + row) * unknowns + col] =
                Cx::real(0.0).sub(y[(n_open + row) * n + col]);
        }
        let p = (2.0 * mass * (channels.eps[closed[row]] - energy)).sqrt();
        for col in 0..n_closed {
            matrix[(n_open + row) * unknowns + n_open + col] =
                Cx::real(0.0).sub(y[(n_open + row) * n + n_open + col]);
        }
        matrix[(n_open + row) * unknowns + n_open + row] =
            matrix[(n_open + row) * unknowns + n_open + row].add(Cx::real(p));
        for column in 0..n_open {
            let mut acc = Cx::real(0.0);
            for source in 0..n_open {
                acc =
                    acc.add(y[(n_open + row) * n + source].mul(incoming[source * n_open + column]));
            }
            rhs[(n_open + row) * n_open + column] = acc;
        }
    }
    let solution = solve_complex(&matrix, &rhs, unknowns, n_open)?;
    let mut total = 0.0;
    for column in 0..n_open {
        let mut reflected = 0.0;
        for row in 0..n_open {
            let phase = Cx::new(
                rgsafemath_core::cos_certified(k[row] * x),
                rgsafemath_core::sin_certified(k[row] * x),
            );
            let flux = solution[row * n_open + column]
                .mul(phase)
                .scale(k[row].sqrt());
            reflected += flux.norm2();
        }
        let transmitted = accept_unit_transmission(1.0 - reflected)?;
        total += transmitted;
    }
    if !total.is_finite() {
        return Err(SiError::value("the transmission sum was not finite"));
    }
    Ok(total)
}

fn solve_complex(matrix: &[Cx], rhs: &[Cx], n: usize, nrhs: usize) -> Result<Vec<Cx>, SiError> {
    let mut a = matrix.to_vec();
    let mut b = rhs.to_vec();
    for col in 0..n {
        let mut pivot = col;
        let mut best = a[col * n + col].norm2();
        for row in (col + 1)..n {
            let value = a[row * n + col].norm2();
            if value > best {
                best = value;
                pivot = row;
            }
        }
        if !(best > 0.0) || !best.is_finite() {
            return Err(SiError::value("the channel matching matrix was singular"));
        }
        if pivot != col {
            for index in col..n {
                a.swap(col * n + index, pivot * n + index);
            }
            for index in 0..nrhs {
                b.swap(col * nrhs + index, pivot * nrhs + index);
            }
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = cx_div(a[row * n + col], diag)?;
            for index in col..n {
                let product = factor.mul(a[col * n + index]);
                a[row * n + index] = a[row * n + index].sub(product);
            }
            for index in 0..nrhs {
                let product = factor.mul(b[col * nrhs + index]);
                b[row * nrhs + index] = b[row * nrhs + index].sub(product);
            }
        }
    }
    let mut x = vec![Cx::real(0.0); n * nrhs];
    for column in 0..nrhs {
        for row in (0..n).rev() {
            let mut acc = b[row * nrhs + column];
            for index in (row + 1)..n {
                acc = acc.sub(a[row * n + index].mul(x[index * nrhs + column]));
            }
            x[row * nrhs + column] = cx_div(acc, a[row * n + row])?;
        }
    }
    Ok(x)
}

#[derive(Clone, Copy)]
struct MorseGrid {
    h_fine: f64,
    h_wing: f64,
    xmax: f64,
    energy_nodes: usize,
    energy_span: f64,
    channels: usize,
    y_points: usize,
    y_min: f64,
    y_max: f64,
}

/// Nodes and weights on `u ∈ (0, energy_span)` for the thermal integral.
///
/// Each excited channel opens with a square-root kink at
/// `u = β (ε_n − ε_0)`, so the interval is cut there and every piece gets
/// Gauss–Legendre panels of [`MORSE_PANEL_ORDER`] points, as many as
/// `energy_nodes` spread in proportion to the piece's length.
fn threshold_panels(
    grid: &MorseGrid,
    channels: &MorseChannels,
    beta: f64,
) -> Result<Vec<(f64, f64)>, SiError> {
    let span = grid.energy_span;
    let mut cuts = vec![0.0];
    for &eps in &channels.eps[1..] {
        let u = beta * (eps - channels.eps[0]);
        if u > 0.0 && u < span {
            cuts.push(u);
        }
    }
    cuts.push(span);
    cuts.sort_by(f64::total_cmp);
    let panels = (grid.energy_nodes / MORSE_PANEL_ORDER).max(1);
    let rule = crate::golden::gauss_legendre(MORSE_PANEL_ORDER)?;
    let mut nodes = Vec::with_capacity(grid.energy_nodes + cuts.len() * MORSE_PANEL_ORDER);
    for pair in cuts.windows(2) {
        let (lo, hi) = (pair[0], pair[1]);
        let count = ((panels as f64 * (hi - lo) / span).ceil() as usize).max(1);
        let width = (hi - lo) / count as f64;
        for panel in 0..count {
            let left = lo + width * panel as f64;
            for (phi, w) in rule.phi.iter().zip(&rule.weight) {
                nodes.push((left + width * phi, width * w));
            }
        }
    }
    Ok(nodes)
}

/// Points per Gauss–Legendre panel of the Eckart–Morse thermal integral.
const MORSE_PANEL_ORDER: usize = 8;

fn morse_rate(sigma: Option<f64>, grid: &MorseGrid) -> Result<ScatteringRate, SiError> {
    let paper = paper_eckart();
    let beta = paper.beta();
    let barrier = paper.barrier();
    let channels = morse_channels(
        grid.y_points,
        grid.y_min,
        grid.y_max,
        grid.channels,
        paper.mass,
        paper.omega,
        paper.chi_inf,
    )?;
    let dvr_bar = dvr_ln_bar(beta, channels.ground_miss)?;
    // Each energy propagates on its own. The terms are summed afterwards in
    // panel order, and the first refusal in that order is the one reported,
    // so neither depends on the number of threads.
    use rayon::prelude::*;
    let panels = threshold_panels(grid, &channels, beta)?;
    let terms: Vec<Result<f64, SiError>> = panels
        .par_iter()
        .map(|&(u, weight_u)| {
            let energy = channels.eps[0] + u / beta;
            let (log_derivative, x) = propagate_log_derivative(
                energy,
                &channels,
                sigma,
                paper.mass,
                paper.omega,
                paper.chi_inf,
                paper.chi_0,
                barrier,
                paper.width,
                grid.h_fine,
                grid.h_wing,
                grid.xmax,
            )?;
            let probability =
                transmission_from_log(energy, &channels, &log_derivative, x, paper.mass).map_err(
                    |error| match error {
                        refusal @ SiError::Acc1x(_) => refusal,
                        other => SiError::value(format!("{other} at translational u={u}")),
                    },
                )?;
            let weight = rgsafemath_core::exp_certified(-beta * channels.eps[0] - u) * probability;
            if !weight.is_finite() {
                return Err(SiError::value("a coupled Boltzmann weight was not finite"));
            }
            Ok(weight_u * weight)
        })
        .collect();
    let mut accumulator = 0.0;
    for term in terms {
        accumulator += term?;
    }
    let integral = accumulator / beta;
    let partition = morse_partition(beta, paper.omega, paper.chi_inf)?;
    let reactant = (paper.mass / (2.0 * PI * beta)).sqrt() * partition;
    let rate = integral / (2.0 * PI * reactant);
    let tst = paper_tst_rate()?;
    let ln_kappa = rgsafemath_core::ln_certified(rate) - rgsafemath_core::ln_certified(tst);
    if !(rate > 0.0) || !ln_kappa.is_finite() {
        return Err(SiError::value("the coupled rate was not positive"));
    }
    Ok(ScatteringRate {
        rate,
        ln_kappa,
        bar: dvr_bar,
    })
}

/// `1/√(2 m ω)`. A longer constant-curvature wing step is a different
/// propagator, so it cannot bound the oracle.
fn closed_channel_wing_limit(mass: f64, omega: f64) -> Result<f64, SiError> {
    let decay = (2.0 * mass * omega).sqrt();
    if !(decay > 0.0) || !decay.is_finite() {
        return Err(SiError::value("the closed-channel decay was not positive"));
    }
    let limit = 1.0 / decay;
    if !(limit > 0.0) || !limit.is_finite() {
        return Err(SiError::value("the wing-step limit was not positive"));
    }
    Ok(limit)
}

/// Asymptotic Morse channels kept by the oracle. The `χ₀` ground level in
/// the first `n` `χ_∞` eigenstates misses the exact level by `β` times
/// 6.2e−4 at `n = 6`, 9.4e−5 at 8 and 3.6e−6 at 12 in `ln κ`, so the
/// oracle keeps 16 and bounds the truncation by the gap to 12.
const MORSE_CHANNELS: usize = 16;
const MORSE_COMPARED_CHANNELS: usize = 12;
/// Sinc-DVR points on `y`; the bar carries the gap to [`MORSE_COARSE_Y_POINTS`].
const MORSE_Y_POINTS: usize = 240;
const MORSE_COARSE_Y_POINTS: usize = 180;

fn paper_morse_grid(sigma: Option<f64>) -> MorseGrid {
    let paper = paper_eckart();
    let sigma_abs = sigma.unwrap_or(1.0);
    let mut xmax = 12.0;
    if 6.0 * sigma_abs > xmax {
        xmax = 6.0 * sigma_abs;
    }
    // Wing steps sample one potential. A step longer than 1/√(2 m ω) is a
    // different propagator. The reported step stays at or under that limit.
    let mut h_wing = if sigma_abs > 1.6 {
        sigma_abs / 40.0
    } else {
        0.08
    };
    let resolved = 1.0 / (2.0 * paper.mass * paper.omega).sqrt();
    if resolved.is_finite() && resolved < h_wing {
        h_wing = resolved;
    }
    MorseGrid {
        h_fine: 0.025,
        h_wing,
        xmax,
        energy_nodes: 96,
        energy_span: 36.0,
        channels: MORSE_CHANNELS,
        y_points: MORSE_Y_POINTS,
        y_min: -8.0,
        y_max: 28.0,
    }
}

/// `ln κ(σ_e → ∞) − ln κ(uncoupled)`, exact.
///
/// A wide Gaussian makes the channels adiabatic: channel `n` sees the
/// Eckart barrier on a plateau `ε_n(χ₀) − ε_n(χ_∞)` that extends over
/// `|x| ≲ σ_e`, so its transmission is the Eckart one at `E − ε_n(χ₀)`.
/// Since `χ₀ > χ_∞` lowers every level, the plateau is a well, and a
/// channel whose asymptotic threshold `ε_n(χ_∞)` lies above `E` carries no
/// flux from the reactant:
///
/// ```text
/// κ(∞)/κ(0) = Σ_n e^{−βε_n(χ₀)} ∫_{Δ_n}^∞ P(E′) e^{−βE′} dE′
///             / [Q(χ_∞) ∫_0^∞ P(E′) e^{−βE′} dE′],
/// Δ_n = ε_n(χ_∞) − ε_n(χ₀).
/// ```
///
/// Without the closed strip `0 < E′ < Δ_n` the ratio would be
/// `Q(χ₀)/Q(χ_∞)`, which at `β = 2β_c` overstates `ln κ` by `1.7 × 10⁻⁴`:
/// deep tunnelling weights the lowest energies, where the strip sits. The
/// coupled rate approaches the exact ratio as `1/σ_e²`. Both integrals use
/// the closed Eckart transmission on 400 Gauss–Legendre panels of 64 points
/// over `βE′ ∈ (βΔ_n, βΔ_n + 60)`.
pub fn eckart_morse_adiabatic_ln_ratio() -> Result<f64, SiError> {
    let paper = paper_eckart();
    let beta = paper.beta();
    let (m, a, v0) = (paper.mass, paper.width, paper.barrier());
    let delta = (2.0 * m * v0 * a * a - 0.25).sqrt();
    let closed = rgsafemath_core::cosh_certified(PI * delta).powi(2);
    let transmission = |e: f64| {
        let s = rgsafemath_core::sinh_certified(PI * (2.0 * m * e).sqrt() * a).powi(2);
        s / (s + closed)
    };
    let rule = crate::golden::gauss_legendre(64)?;
    let thermal = |lower: f64| {
        let (panels, span) = (400usize, 60.0);
        let width = span / panels as f64;
        let mut sum = 0.0;
        for p in 0..panels {
            for (phi, w) in rule.phi.iter().zip(&rule.weight) {
                let u = lower + (p as f64 + phi) * width;
                sum += width * w * rgsafemath_core::exp_certified(-u) * transmission(u / beta);
            }
        }
        sum
    };
    let levels = |chi: f64| -> Vec<f64> {
        (0..)
            .map(|n| n as f64 + 0.5)
            .take_while(|x| *x < 0.5 / chi)
            .map(|x| paper.omega * (x - chi * x * x))
            .collect()
    };
    let (inner, outer) = (levels(paper.chi_0), levels(paper.chi_inf));
    let reactant: f64 = outer
        .iter()
        .map(|e| rgsafemath_core::exp_certified(-beta * e))
        .sum();
    let mut numerator = 0.0;
    for (n, e0) in inner.iter().enumerate() {
        let Some(e_inf) = outer.get(n) else { break };
        let gap = (e_inf - e0).max(0.0);
        // The strip lower limit shifts the Boltzmann factor by e^{−βΔ_n}.
        numerator += rgsafemath_core::exp_certified(-beta * e0) * thermal(beta * gap);
    }
    let ratio = numerator / (reactant * thermal(0.0));
    if !(ratio > 0.0 && ratio.is_finite()) {
        return Err(SiError::value("the adiabatic ratio was not positive"));
    }
    Ok(rgsafemath_core::ln_certified(ratio))
}

/// Coupled-channel log-derivative rate at one `σ_e` (`None` is the uncoupled
/// Eckart–Morse product). The bar is the sum of the step, range, quadrature,
/// channel-count and DVR-grid gaps on `ln κ`, plus `β` times the DVR
/// ground-state miss.
/// The oracle is uncertified: `bar` is not a certified instanton rate.
pub fn converged_eckart_morse(sigma: Option<f64>) -> Result<ScatteringRate, SiError> {
    if let Some(value) = sigma {
        require_sigma(value)?;
    }
    let paper = paper_eckart();
    let limit = closed_channel_wing_limit(paper.mass, paper.omega)?;
    let fine = paper_morse_grid(sigma);
    if fine.h_wing > limit {
        return Err(SiError::acc1x(Acc1xRefusal::WingStepNotABound {
            step: fine.h_wing,
            limit,
        }));
    }
    // The propagator holds the potential constant over each step, so
    // `ln κ(h) = ln κ + c h² + O(h⁴)`. Richardson on `(h/2, h/4)` is the
    // reported value; its change from Richardson on `(h, h/2)` is the step
    // bar, which carries the `h⁴` term the single extrapolation leaves.
    let base = morse_rate(sigma, &fine)?;
    let half = halved_grid(&fine);
    let halved = morse_rate(sigma, &half)?;
    let quartered = morse_rate(sigma, &halved_grid(&half))?;
    let coarse_extrapolant = halved.ln_kappa + (halved.ln_kappa - base.ln_kappa) / 3.0;
    let ln_kappa = quartered.ln_kappa + (quartered.ln_kappa - halved.ln_kappa) / 3.0;
    let correction = ln_kappa - coarse_extrapolant;
    let mut shorter = fine.clone();
    shorter.xmax *= 0.75;
    let range = morse_rate(sigma, &shorter)?;
    let mut fewer = fine.clone();
    fewer.energy_nodes /= 2;
    let quadrature = morse_rate(sigma, &fewer)?;
    let mut dropped = fine.clone();
    dropped.channels = MORSE_COMPARED_CHANNELS;
    let channels = morse_rate(sigma, &dropped)?;
    let mut coarse = fine.clone();
    coarse.y_points = MORSE_COARSE_Y_POINTS;
    let dvr = morse_rate(sigma, &coarse)?;
    let bar = sum_abs(&[
        correction,
        base.ln_kappa - range.ln_kappa,
        base.ln_kappa - quadrature.ln_kappa,
        base.ln_kappa - channels.ln_kappa,
        base.ln_kappa - dvr.ln_kappa,
        base.bar,
    ])?;
    let rate = paper_tst_rate()? * rgsafemath_core::exp_certified(ln_kappa);
    if !(rate > 0.0) || !rate.is_finite() {
        return Err(SiError::value(
            "the extrapolated coupled rate was not positive",
        ));
    }
    Ok(ScatteringRate {
        rate,
        ln_kappa,
        bar,
    })
}

/// Both steps halved; a shorter step is always inside the wing limit.
fn halved_grid(fine: &MorseGrid) -> MorseGrid {
    let mut grid = *fine;
    grid.h_fine *= 0.5;
    grid.h_wing *= 0.5;
    grid
}

/// One-energy transmission of the uncoupled coupled-channel propagator, for
/// the test that it reproduces the analytic Eckart probability.
pub fn uncoupled_transmission(
    translational_energy: f64,
    h: f64,
    xmax: f64,
) -> Result<f64, SiError> {
    if !translational_energy.is_finite() {
        return Err(SiError::acc1x(Acc1xRefusal::NonFiniteEnergy {
            energy: translational_energy,
        }));
    }
    propagator_budget(h, h, xmax)?;
    let paper = paper_eckart();
    let channels = morse_channels(64, -6.0, 16.0, 3, paper.mass, paper.omega, paper.chi_inf)?;
    let energy = channels.eps[0] + translational_energy;
    let (log_derivative, x) = propagate_log_derivative(
        energy,
        &channels,
        None,
        paper.mass,
        paper.omega,
        paper.chi_inf,
        paper.chi_0,
        paper.barrier(),
        paper.width,
        h,
        h,
        xmax,
    )?;
    transmission_from_log(energy, &channels, &log_derivative, x, paper.mass)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantum_rate::exact_eckart_rate;
    use crate::spectral::KB_DEFAULT;

    #[test]
    fn linear_bound_stays_above_a_ratio_too_small_to_change_one() {
        // `−ln(1 − x) > x`, also where `1 − x` rounds to one.
        assert!(linear_bound(0.0, 1e-17, 0.0).unwrap() > 1e-17);
        assert!(linear_bound(1e-6, 1e-24, 0.25).unwrap() > 1e-6);
        assert_eq!(linear_bound(1e-6, 0.0, 0.25).unwrap(), 1e-6);
        let wide = linear_bound(0.125, 0.5, 0.25).unwrap();
        assert!((wide - (0.125 - 0.6_f64.ln())).abs() <= 1e-15);
        assert!(linear_bound(0.0, 1.0, 0.0).is_err());
        // `1 + Γ₁` is negative, so `ln(1 + Γ₁)` has no value to bound.
        assert!(linear_bound(1.0, 0.0, -2.0).is_err());
        assert!(linear_bound(1.0, 0.5, -2.0).is_err());
    }

    fn assert_near_crossover(reduced: f64, recorded: f64) {
        const TOLERANCE: f64 = 1.0e-12;
        match symmetric_eckart_rate(12.0, 1.0, reduced) {
            Err(SiError::Acc1x(Acc1xRefusal::NearCrossover {
                reduced_beta,
                action_deficit: Some(action_deficit),
            })) => {
                assert!((reduced_beta - reduced).abs() <= TOLERANCE);
                assert!(action_deficit.is_finite());
                let closed = 12.0 * (reduced - 1.0) * (reduced - 1.0) / reduced;
                assert!(
                    (action_deficit - closed).abs() <= TOLERANCE,
                    "deficit {action_deficit} closed {closed}"
                );
                assert!(
                    (action_deficit - recorded).abs() <= TOLERANCE,
                    "deficit {action_deficit} recorded {recorded}"
                );
            }
            other => panic!("expected NearCrossover, got {other:?}"),
        }
    }

    #[test]
    fn near_crossover_is_the_named_variant() {
        assert_near_crossover(4.0 / 3.0, 1.0);
        assert_near_crossover(1.2, 0.4);
        assert_near_crossover(1.0, 0.0);
    }

    #[test]
    fn a_non_finite_deficit_is_the_named_variant() {
        match require_action_deficit(2.0, f64::NAN) {
            Err(SiError::Acc1x(Acc1xRefusal::NonFiniteDeficit { reduced_beta })) => {
                assert_eq!(reduced_beta.to_bits(), 2.0f64.to_bits());
            }
            other => panic!("expected NonFiniteDeficit, got {other:?}"),
        }
        match require_action_deficit(2.0, f64::INFINITY) {
            Err(SiError::Acc1x(Acc1xRefusal::NonFiniteDeficit { reduced_beta })) => {
                assert_eq!(reduced_beta.to_bits(), 2.0f64.to_bits());
            }
            other => panic!("expected NonFiniteDeficit, got {other:?}"),
        }
        match symmetric_eckart_rate(f64::INFINITY, 1.0, 2.0) {
            Err(SiError::Acc1x(Acc1xRefusal::NonFiniteDeficit { reduced_beta })) => {
                assert_eq!(reduced_beta.to_bits(), 2.0f64.to_bits());
            }
            other => panic!("expected NonFiniteDeficit, got {other:?}"),
        }
    }

    #[test]
    fn a_coarse_transverse_jet_is_the_named_variant() {
        match transverse_jet_at_nodes(1.0e-3, 8) {
            Err(SiError::Acc1x(Acc1xRefusal::JetNotConverged {
                stage: std::borrow::Cow::Borrowed("transverse"),
                gap,
                tolerance,
            })) => {
                assert!(gap > tolerance);
                assert_eq!(tolerance, LN_KAPPA_CERTIFICATION_BAR);
            }
            other => panic!("expected JetNotConverged, got {other:?}"),
        }
    }

    #[test]
    fn constant_morse_diagrams_match_the_closed_form() {
        let paper = paper_eckart();
        let beta = paper.beta();
        let chi = vec![paper.chi_inf; 1024];
        let diagrams = wick_morse(&chi, paper.mass, paper.omega, beta).unwrap();
        let closed = morse_reactant_gamma(beta, paper.omega, paper.chi_inf).unwrap();
        assert!(
            (diagrams - closed).abs() < 1.0e-6,
            "diagrams {diagrams} closed {closed}"
        );
        let flat = transverse_jet(1.0e6).unwrap();
        let shift = morse_reactant_gamma(beta, paper.omega, paper.chi_0).unwrap() - closed;
        assert!((flat.gamma - shift).abs() <= flat.gap);
    }

    #[test]
    fn deep_tunneling_corrections_beat_the_leading_order() {
        let gamma = 12.0;
        let mass = 1.0;
        // Closer term, then whether the linear and cumulant errors are negative.
        let rows = [
            (1.5, Acc1xTerm::Linear, false, false),
            (2.0, Acc1xTerm::Cumulant, true, false),
            (3.0, Acc1xTerm::Cumulant, true, false),
            (6.0, Acc1xTerm::Linear, false, false),
        ];
        for (reduced, closer, linear_negative, cumulant_negative) in rows {
            let rate = symmetric_eckart_rate(gamma, mass, reduced).unwrap();
            assert_eq!(rate.negative_modes, 1);
            let exact_gamma = PI * PI / (4.0 * gamma);
            assert!((rate.gamma1 - exact_gamma).abs() <= rate.bar_gamma1);
            assert_eq!(rate.bar_cumulant, rate.bar_leading + rate.bar_gamma1);
            let root = reduced.sqrt();
            let analytic =
                (2.0 * (PI * gamma / reduced).sqrt()).ln() + gamma * (root - 1.0 / root).powi(2);
            assert!((rate.ln_kappa_leading - analytic).abs() <= rate.bar_leading);
            assert!(
                (rate.ln_kappa_linear - (analytic + (1.0 + exact_gamma).ln())).abs()
                    <= rate.bar_linear
            );
            assert!((rate.ln_kappa_cumulant - (analytic + exact_gamma)).abs() <= rate.bar_cumulant);
            let beta = reduced * 2.0 * PI * PI * mass / gamma;
            let temperature = 1.0 / (KB_DEFAULT * beta);
            let exact = exact_eckart_rate(
                &Eckart {
                    barrier: gamma * gamma / (2.0 * PI * PI * mass),
                    width: 1.0,
                    mass,
                },
                temperature,
            )
            .unwrap();
            let lo_err = rate.ln_kappa_leading - exact.log_kappa;
            let lin_err = rate.ln_kappa_linear - exact.log_kappa;
            let cum_err = rate.ln_kappa_cumulant - exact.log_kappa;
            assert_resolved_sign(reduced, lo_err, rate.bar_leading, exact.bar, true);
            assert_resolved_sign(
                reduced,
                lin_err,
                rate.bar_linear,
                exact.bar,
                linear_negative,
            );
            assert_resolved_sign(
                reduced,
                cum_err,
                rate.bar_cumulant,
                exact.bar,
                cumulant_negative,
            );
            assert_closer(
                reduced,
                lo_err,
                rate.bar_leading,
                Acc1xTerm::Leading,
                lin_err,
                rate.bar_linear,
                Acc1xTerm::Linear,
                exact.bar,
                Acc1xTerm::Linear,
            );
            assert_closer(
                reduced,
                lo_err,
                rate.bar_leading,
                Acc1xTerm::Leading,
                cum_err,
                rate.bar_cumulant,
                Acc1xTerm::Cumulant,
                exact.bar,
                Acc1xTerm::Cumulant,
            );
            assert_closer(
                reduced,
                lin_err,
                rate.bar_linear,
                Acc1xTerm::Linear,
                cum_err,
                rate.bar_cumulant,
                Acc1xTerm::Cumulant,
                exact.bar,
                closer,
            );
        }
    }

    fn assert_resolved_sign(
        reduced: f64,
        error: f64,
        error_bar: f64,
        exact_bar: f64,
        negative: bool,
    ) {
        match resolve_error_sign(error, error_bar, exact_bar).unwrap() {
            Acc1xErrorSign::Negative { magnitude, bar } if negative && magnitude > bar => {}
            Acc1xErrorSign::Positive { magnitude, bar } if !negative && magnitude > bar => {}
            other => panic!("{reduced} sign {other:?} expected negative={negative}"),
        }
    }

    fn assert_closer(
        reduced: f64,
        left_error: f64,
        left_bar: f64,
        left: Acc1xTerm,
        right_error: f64,
        right_bar: f64,
        right: Acc1xTerm,
        exact_bar: f64,
        expected: Acc1xTerm,
    ) {
        match rank_absolute_errors(
            left_error,
            left_bar,
            left,
            right_error,
            right_bar,
            right,
            exact_bar,
        )
        .unwrap()
        {
            Acc1xRanking::Closer { term, gap, bar } => {
                assert_eq!(term, expected, "{reduced}");
                assert!(gap > bar, "{reduced} gap {gap} bar {bar}");
            }
            other => panic!("{reduced} ranking was not resolved: {other:?}"),
        }
    }

    #[test]
    fn asymmetric_eckart_row_is_unresolved_within_the_oracle_bar() {
        let rate = asymmetric_eckart_rate().unwrap();
        assert_eq!(rate.negative_modes, 1);
        let exact = converged_asymmetric_scattering().unwrap();
        assert!(exact.bar > 0.0);
        let lo_err = rate.ln_kappa_leading - exact.ln_kappa;
        let lin_err = rate.ln_kappa_linear - exact.ln_kappa;
        let cum_err = rate.ln_kappa_cumulant - exact.ln_kappa;
        match rank_absolute_errors(
            lin_err,
            rate.bar_linear,
            Acc1xTerm::Linear,
            cum_err,
            rate.bar_cumulant,
            Acc1xTerm::Cumulant,
            exact.bar,
        )
        .unwrap()
        {
            Acc1xRanking::UnresolvedWithinBar { gap, bar } => {
                assert!(gap <= bar, "gap {gap} bar {bar}");
            }
            other => panic!("linear vs cumulant was resolved: {other:?}"),
        }
        match resolve_error_sign(cum_err, rate.bar_cumulant, exact.bar).unwrap() {
            Acc1xErrorSign::UnresolvedWithinBar { magnitude, bar } => {
                assert!(magnitude <= bar, "magnitude {magnitude} bar {bar}");
            }
            other => panic!("cumulant sign was resolved: {other:?}"),
        }
        assert_resolved_sign(2.0, lo_err, rate.bar_leading, exact.bar, true);
        assert_resolved_sign(2.0, lin_err, rate.bar_linear, exact.bar, true);
        assert_closer(
            2.0,
            lo_err,
            rate.bar_leading,
            Acc1xTerm::Leading,
            lin_err,
            rate.bar_linear,
            Acc1xTerm::Linear,
            exact.bar,
            Acc1xTerm::Linear,
        );
        assert_closer(
            2.0,
            lo_err,
            rate.bar_leading,
            Acc1xTerm::Leading,
            cum_err,
            rate.bar_cumulant,
            Acc1xTerm::Cumulant,
            exact.bar,
            Acc1xTerm::Cumulant,
        );
    }

    #[test]
    fn a_gap_inside_the_summed_bar_is_unresolved() {
        match rank_absolute_errors(
            -0.010,
            0.003,
            Acc1xTerm::Linear,
            -0.002,
            0.003,
            Acc1xTerm::Cumulant,
            0.003,
        )
        .unwrap()
        {
            Acc1xRanking::UnresolvedWithinBar { gap, bar } => {
                assert!((gap - 0.008).abs() <= 1.0e-12);
                assert!((bar - 0.009).abs() <= 1.0e-12);
            }
            other => panic!("expected unresolved, got {other:?}"),
        }
        match rank_absolute_errors(
            -0.020,
            0.003,
            Acc1xTerm::Linear,
            -0.002,
            0.003,
            Acc1xTerm::Cumulant,
            0.003,
        )
        .unwrap()
        {
            Acc1xRanking::Closer { term, gap, bar } => {
                assert_eq!(term, Acc1xTerm::Cumulant);
                assert!(gap > bar);
            }
            other => panic!("expected a resolved cumulant, got {other:?}"),
        }
        assert!(matches!(
            rank_absolute_errors(
                f64::NAN,
                0.0,
                Acc1xTerm::Linear,
                0.0,
                0.0,
                Acc1xTerm::Cumulant,
                0.0,
            ),
            Err(SiError::Value(message)) if message == "a log-error was not finite"
        ));
        assert!(matches!(
            resolve_error_sign(f64::INFINITY, 0.0, 0.0),
            Err(SiError::Value(message)) if message == "a log-error was not finite"
        ));
        assert!(matches!(
            rank_absolute_errors(
                0.1,
                -1.0,
                Acc1xTerm::Linear,
                0.0,
                0.0,
                Acc1xTerm::Cumulant,
                0.0,
            ),
            Err(SiError::Value(message)) if message == "a ranking bar was not finite and non-negative"
        ));
    }

    #[test]
    fn uncoupled_propagator_matches_the_eckart_transmission() {
        let paper = paper_eckart();
        // Only the ground channel is open at this translational energy.
        for &energy in &[0.002_f64] {
            let coarse = uncoupled_transmission(energy, 0.04, 10.0).unwrap();
            let fine = uncoupled_transmission(energy, 0.02, 10.0).unwrap();
            let exact =
                continuum_eckart_transmission(paper.gamma, energy, paper.barrier()).unwrap();
            let gap = (fine - coarse).abs();
            assert!(
                (fine - exact).abs() <= gap,
                "P {fine} exact {exact} gap {gap}"
            );
        }
    }

    #[test]
    fn symmetric_scattering_matches_the_analytic_rate_inside_its_bar() {
        let gamma = 12.0;
        let mass = 1.0;
        let beta = 2.0 * 2.0 * PI * PI * mass / gamma;
        let scattering = converged_symmetric_scattering(gamma, mass, 1.0, beta).unwrap();
        let temperature = 1.0 / (KB_DEFAULT * beta);
        let exact = exact_eckart_rate(
            &Eckart {
                barrier: gamma * gamma / (2.0 * PI * PI * mass),
                width: 1.0,
                mass,
            },
            temperature,
        )
        .unwrap();
        let gap = (scattering.ln_kappa - exact.log_kappa).abs();
        assert!(gap < 1.0e-3, "gap {gap} against exact_eckart_rate");
        assert!(scattering.bar > LN_KAPPA_CERTIFICATION_BAR);
    }

    #[test]
    fn a_summed_bar_above_the_certification_bar_is_the_named_variant() {
        let longitudinal = Acc1xRate {
            ln_kappa_leading: 1.0,
            ln_kappa_linear: 1.0,
            ln_kappa_cumulant: 1.2,
            gamma1: 0.2,
            gamma1_longitudinal: 0.2,
            gamma1_transverse: 0.0,
            bar_gamma1: 0.0,
            bar_leading: 6.0e-5,
            bar_linear: 6.0e-5,
            bar_cumulant: 6.0e-5,
            action_deficit: 2.0,
            reduced_beta: 2.0,
            negative_modes: 1,
        };
        match assemble(longitudinal.clone(), 0.0, 6.0e-5) {
            Err(SiError::Acc1x(Acc1xRefusal::UncertifiedRateBar { bar, tolerance })) => {
                assert_eq!(tolerance, LN_KAPPA_CERTIFICATION_BAR);
                assert!(bar > tolerance, "bar {bar}");
                assert!((bar - 1.2e-4).abs() <= 1.0e-15, "bar {bar}");
            }
            other => panic!("expected UncertifiedRateBar, got {other:?}"),
        }
        match assemble(longitudinal, 0.0, LN_KAPPA_CERTIFICATION_BAR) {
            Err(SiError::Acc1x(Acc1xRefusal::UncertifiedRateBar { bar, tolerance })) => {
                assert_eq!(tolerance, LN_KAPPA_CERTIFICATION_BAR);
                assert!(bar > tolerance);
            }
            other => panic!("expected UncertifiedRateBar, got {other:?}"),
        }
    }

    #[test]
    fn an_uncomputed_action_deficit_is_absent() {
        let mut eckart = Eckart {
            barrier: 1.0,
            width: 1.0,
            mass: 1.0,
        };
        match first_order(&mut eckart, 1.0, 0.0, 1.0) {
            Err(SiError::Acc1x(Acc1xRefusal::NearCrossover {
                reduced_beta,
                action_deficit: None,
            })) => {
                assert!(reduced_beta < 1.0, "reduced {reduced_beta}");
                assert!(reduced_beta.is_finite());
            }
            other => panic!("expected NearCrossover with no deficit, got {other:?}"),
        }
        match eckart_instanton_samples(1.0, 1.0, 1.0, 1.0, 8) {
            Err(SiError::Acc1x(Acc1xRefusal::NearCrossover {
                action_deficit: None,
                ..
            })) => {}
            other => panic!("expected NearCrossover with no deficit, got {other:?}"),
        }

        struct ShrinkingCurvature {
            hits: u32,
        }
        impl crate::pes::Pes for ShrinkingCurvature {
            fn evaluate(
                &mut self,
                xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                let _ = xs;
                crate::pes::PesDeriv {
                    energy: vec![1.0; n_geom],
                    gradient: Some(vec![0.0; n_geom * n_dof]),
                    hessian: Some(vec![0.0; n_geom * n_dof * n_dof]),
                }
            }

            fn directional(
                &mut self,
                _x: &[f64],
                v: &[f64],
            ) -> Result<crate::pes::DirectionalProduct, SiError> {
                self.hits += 1;
                let curvature = if self.hits == 1 { -4.0 } else { -1.0e-4 };
                Ok(crate::pes::DirectionalProduct::quadratic(
                    vec![curvature; v.len()],
                    1,
                    1.0,
                ))
            }
        }
        let mut shrinking = ShrinkingCurvature { hits: 0 };
        match first_order(&mut shrinking, 1.0, 0.0, 10.0) {
            Err(SiError::Acc1x(Acc1xRefusal::NearCrossover {
                reduced_beta,
                action_deficit: None,
            })) => {
                assert!(shrinking.hits >= 2, "hits {}", shrinking.hits);
                assert!(reduced_beta.is_finite());
                let text = SiError::acc1x(Acc1xRefusal::NearCrossover {
                    reduced_beta,
                    action_deficit: None,
                })
                .to_string();
                assert!(text.contains("action_deficit=not_computed"), "{text}");
            }
            other => panic!("expected NearCrossover with no deficit, got {other:?}"),
        }
    }

    #[test]
    fn a_dvr_ground_miss_that_is_not_below_1e_5_is_the_named_variant() {
        let paper = paper_eckart();
        let loose =
            morse_channels(100, -8.0, 28.0, 4, paper.mass, paper.omega, paper.chi_inf).unwrap();
        assert!(
            loose.ground_miss < 1.0e-6,
            "miss {} would already have failed the old absolute gate",
            loose.ground_miss
        );
        match dvr_ln_bar(paper.beta(), loose.ground_miss) {
            Err(SiError::Acc1x(Acc1xRefusal::DvrGroundMiss {
                miss,
                ln_bar,
                tolerance,
            })) => {
                assert_eq!(tolerance, DVR_LN_TOLERANCE);
                assert_eq!(miss, loose.ground_miss);
                assert!(ln_bar >= tolerance, "ln_bar {ln_bar}");
                assert!((ln_bar - paper.beta() * miss).abs() <= 1.0e-18);
            }
            other => panic!("expected DvrGroundMiss, got {other:?}"),
        }
        let fine =
            morse_channels(120, -8.0, 28.0, 6, paper.mass, paper.omega, paper.chi_inf).unwrap();
        let term = dvr_ln_bar(paper.beta(), fine.ground_miss).unwrap();
        assert!(term > 9.0e-7, "term {term}");
        assert!(term < 1.2e-6, "term {term}");
        assert!(term < DVR_LN_TOLERANCE, "term {term}");
    }

    #[test]
    fn every_oracle_step_stays_inside_the_closed_channel_limit() {
        let paper = paper_eckart();
        let limit = closed_channel_wing_limit(paper.mass, paper.omega).unwrap();
        for sigma in [
            None,
            Some(0.25),
            Some(1.0),
            Some(8.0),
            Some(16.0),
            Some(256.0),
        ] {
            let grid = paper_morse_grid(sigma);
            assert!(grid.h_wing <= limit, "{sigma:?} reported {}", grid.h_wing);
            let halved = halved_grid(&grid);
            assert!((halved.h_wing - 0.5 * grid.h_wing).abs() <= 1.0e-15);
            assert!((halved.h_fine - 0.5 * grid.h_fine).abs() <= 1.0e-15);
        }
    }

    #[test]
    fn a_transmission_outside_the_unit_interval_is_the_named_variant() {
        match accept_unit_transmission(1.5) {
            Err(SiError::Acc1x(Acc1xRefusal::TransmissionOutsideUnitInterval {
                probability,
                tolerance,
            })) => {
                assert_eq!(probability, 1.5);
                assert_eq!(tolerance, TRANSMISSION_ROUNDOFF);
            }
            other => panic!("expected TransmissionOutsideUnitInterval, got {other:?}"),
        }
        match accept_unit_transmission(-0.1) {
            Err(SiError::Acc1x(Acc1xRefusal::TransmissionOutsideUnitInterval {
                probability,
                tolerance,
            })) => {
                assert_eq!(probability, -0.1);
                assert_eq!(tolerance, TRANSMISSION_ROUNDOFF);
            }
            other => panic!("expected TransmissionOutsideUnitInterval, got {other:?}"),
        }
        match accept_unit_transmission(1.0 + 2.0 * TRANSMISSION_ROUNDOFF) {
            Err(SiError::Acc1x(Acc1xRefusal::TransmissionOutsideUnitInterval {
                probability,
                ..
            })) => {
                assert!(probability > 1.0 + TRANSMISSION_ROUNDOFF);
            }
            other => panic!("expected TransmissionOutsideUnitInterval, got {other:?}"),
        }
        let inside = accept_unit_transmission(1.0 + 0.5 * TRANSMISSION_ROUNDOFF).unwrap();
        assert_eq!(inside, 1.0 + 0.5 * TRANSMISSION_ROUNDOFF);
        let below = accept_unit_transmission(-0.5 * TRANSMISSION_ROUNDOFF).unwrap();
        assert_eq!(below, -0.5 * TRANSMISSION_ROUNDOFF);
        match accept_unit_transmission(f64::NAN) {
            Err(SiError::Value(message)) => {
                assert_eq!(message, "the transmission probability was not finite");
            }
            other => panic!("expected a non-finite refusal, got {other:?}"),
        }
        let flat = transmit_scalar(1.0, &|_: f64| 0.0, 1.0, 0.0, 0.0, 0.05, 0.05, 4.0).unwrap();
        assert!(flat >= -TRANSMISSION_ROUNDOFF && flat <= 1.0 + TRANSMISSION_ROUNDOFF);
    }

    #[test]
    fn a_bad_propagator_step_is_the_named_variant() {
        match uncoupled_transmission(1.0e-3, 0.0, 10.0) {
            Err(SiError::Acc1x(Acc1xRefusal::PropagatorStep { h, xmax })) => {
                assert_eq!(h, 0.0);
                assert_eq!(xmax, 10.0);
            }
            other => panic!("expected PropagatorStep, got {other:?}"),
        }
        match uncoupled_transmission(1.0e-3, -0.05, 10.0) {
            Err(SiError::Acc1x(Acc1xRefusal::PropagatorStep { h, xmax })) => {
                assert_eq!(h, -0.05);
                assert_eq!(xmax, 10.0);
            }
            other => panic!("expected PropagatorStep, got {other:?}"),
        }
        match uncoupled_transmission(1.0e-3, f64::NAN, 10.0) {
            Err(SiError::Acc1x(Acc1xRefusal::PropagatorStep { h, xmax })) => {
                assert!(h.is_nan());
                assert_eq!(xmax, 10.0);
            }
            other => panic!("expected PropagatorStep, got {other:?}"),
        }
        match uncoupled_transmission(1.0e-3, f64::INFINITY, 10.0) {
            Err(SiError::Acc1x(Acc1xRefusal::PropagatorStep { h, xmax })) => {
                assert!(h.is_infinite() && h.is_sign_positive());
                assert_eq!(xmax, 10.0);
            }
            other => panic!("expected PropagatorStep, got {other:?}"),
        }
        match uncoupled_transmission(0.002, 0.02, f64::INFINITY) {
            Err(SiError::Acc1x(Acc1xRefusal::PropagatorStep { h, xmax })) => {
                assert_eq!(h, 0.02);
                assert!(xmax.is_infinite() && xmax.is_sign_positive());
            }
            other => panic!("expected PropagatorStep, got {other:?}"),
        }
    }

    #[test]
    fn a_non_finite_energy_is_the_named_variant() {
        match uncoupled_transmission(f64::NAN, 0.02, 0.0) {
            Err(SiError::Acc1x(Acc1xRefusal::NonFiniteEnergy { energy })) => {
                assert!(energy.is_nan());
            }
            other => panic!("expected NonFiniteEnergy, got {other:?}"),
        }
        match uncoupled_transmission(f64::INFINITY, 0.02, 10.0) {
            Err(SiError::Acc1x(Acc1xRefusal::NonFiniteEnergy { energy })) => {
                assert!(energy.is_infinite() && energy.is_sign_positive());
            }
            other => panic!("expected NonFiniteEnergy, got {other:?}"),
        }
    }

    #[test]
    fn a_non_finite_curvature_is_the_named_variant() {
        match transmit_scalar(1.0, &|_: f64| f64::NAN, 1.0, 0.0, 0.0, 0.05, 0.05, 4.0) {
            Err(SiError::Acc1x(Acc1xRefusal::NonFiniteCurvature { value })) => {
                assert!(value.is_nan());
            }
            other => panic!("expected NonFiniteCurvature, got {other:?}"),
        }
        match transfer_diag(f64::NAN, -0.01) {
            Err(SiError::Acc1x(Acc1xRefusal::NonFiniteCurvature { value })) => {
                assert!(value.is_nan());
            }
            other => panic!("expected NonFiniteCurvature, got {other:?}"),
        }
    }

    #[test]
    fn a_non_finite_sigma_is_the_named_variant() {
        match transverse_jet(f64::INFINITY) {
            Err(SiError::Acc1x(Acc1xRefusal::NonFiniteSigma { sigma })) => {
                assert!(sigma.is_infinite() && sigma.is_sign_positive());
            }
            other => panic!("expected NonFiniteSigma, got {other:?}"),
        }
        match transverse_jet(f64::NAN) {
            Err(SiError::Acc1x(Acc1xRefusal::NonFiniteSigma { sigma })) => {
                assert!(sigma.is_nan());
            }
            other => panic!("expected NonFiniteSigma, got {other:?}"),
        }
    }

    /// Exact transmission of a square barrier of height `height` and width
    /// `width` at energy `energy` < `height`, with `ħ = 1`.
    fn square_barrier_transmission(mass: f64, energy: f64, height: f64, width: f64) -> f64 {
        let kappa = (2.0 * mass * (height - energy)).sqrt();
        let sinh = libm::sinh(kappa * width);
        let addition = height * height * sinh * sinh / (4.0 * energy * (height - energy));
        1.0 / (1.0 + addition)
    }

    #[test]
    fn scalar_and_log_derivative_match_a_square_barrier() {
        let mass = 1.0;
        let energy = 0.25;
        let height = 1.0;
        let width = 1.0;
        let exact = square_barrier_transmission(mass, energy, height, width);
        assert!(exact > 0.1 && exact < 0.5, "exact {exact}");
        let numerical = transmit_scalar(
            energy,
            &|_: f64| height,
            mass,
            0.0,
            0.0,
            width,
            width,
            0.5 * width,
        )
        .unwrap();
        assert!(
            (numerical - exact).abs() < 1.0e-12,
            "scalar {numerical} exact {exact}"
        );

        let wave = (2.0 * mass * energy).sqrt();
        let curvature = 2.0 * mass * (height - energy);
        let decay = curvature.sqrt();
        let delta = -width;
        let cosine = libm::cosh(decay * delta);
        let sine = libm::sinh(decay * delta) / decay;
        let y_right = Cx::new(0.0, wave);
        let num = Cx::real(curvature * sine).add(y_right.scale(cosine));
        let den = Cx::real(cosine).add(y_right.scale(sine));
        let y_left = cx_div(num, den).unwrap();
        let channels = MorseChannels {
            y: vec![0.0],
            eps: vec![0.0],
            coeff: vec![1.0],
            n_y: 1,
            n_ch: 1,
            ground_miss: 0.0,
        };
        let from_log =
            transmission_from_log(energy, &channels, &[y_left], -0.5 * width, mass).unwrap();
        assert!(
            (from_log - exact).abs() < 1.0e-12,
            "log {from_log} exact {exact}"
        );
    }

    #[test]
    fn the_eckart_morse_oracle_bar_includes_the_dvr_miss() {
        let paper = paper_eckart();
        let fine = paper_morse_grid(None);
        let sampled = morse_channels(
            fine.y_points,
            fine.y_min,
            fine.y_max,
            fine.channels,
            paper.mass,
            paper.omega,
            paper.chi_inf,
        )
        .unwrap();
        let dvr = dvr_ln_bar(paper.beta(), sampled.ground_miss).unwrap();
        let base = morse_rate(None, &fine).unwrap();
        assert!(
            (base.bar - dvr).abs() <= 1.0e-18,
            "base.bar {} dvr {}",
            base.bar,
            dvr
        );
        let half = halved_grid(&fine);
        let halved = morse_rate(None, &half).unwrap();
        let quartered = morse_rate(None, &halved_grid(&half)).unwrap();
        let extrapolated = quartered.ln_kappa + (quartered.ln_kappa - halved.ln_kappa) / 3.0;
        let correction = extrapolated - (halved.ln_kappa + (halved.ln_kappa - base.ln_kappa) / 3.0);
        let mut shorter = fine;
        shorter.xmax *= 0.75;
        let range = morse_rate(None, &shorter).unwrap();
        let mut fewer = fine;
        fewer.energy_nodes /= 2;
        let quadrature = morse_rate(None, &fewer).unwrap();
        let mut dropped = fine;
        dropped.channels = MORSE_COMPARED_CHANNELS;
        let channels = morse_rate(None, &dropped).unwrap();
        let mut coarse = fine;
        coarse.y_points = MORSE_COARSE_Y_POINTS;
        let grid = morse_rate(None, &coarse).unwrap();
        let gaps = [
            correction,
            base.ln_kappa - range.ln_kappa,
            base.ln_kappa - quadrature.ln_kappa,
            base.ln_kappa - channels.ln_kappa,
            base.ln_kappa - grid.ln_kappa,
        ];
        let with_miss = sum_abs(&[gaps[0], gaps[1], gaps[2], gaps[3], gaps[4], base.bar]).unwrap();
        let reported = converged_eckart_morse(None).unwrap();
        assert!(
            (reported.bar - with_miss).abs() <= 1.0e-12,
            "reported {} with the miss {} dvr {}",
            reported.bar,
            with_miss,
            dvr
        );
        assert!(
            (reported.ln_kappa - extrapolated).abs() <= 1.0e-12,
            "reported {} extrapolated {}",
            reported.ln_kappa,
            extrapolated
        );
    }

    #[test]
    fn the_oracle_step_error_is_second_order() {
        let fine = paper_morse_grid(None);
        let first = morse_rate(None, &fine).unwrap().ln_kappa;
        let half = halved_grid(&fine);
        let second = morse_rate(None, &half).unwrap().ln_kappa;
        let third = morse_rate(None, &halved_grid(&half)).unwrap().ln_kappa;
        let ratio = (second - first) / (third - second);
        assert!(ratio > 3.5 && ratio < 4.5, "ratio {ratio}");
    }

    #[test]
    fn a_wide_coupling_reaches_the_adiabatic_limit() {
        let limit = eckart_morse_adiabatic_ln_ratio().unwrap();
        let uncoupled = converged_eckart_morse(None).unwrap();
        let wide = converged_eckart_morse(Some(256.0)).unwrap();
        let shift = wide.ln_kappa - uncoupled.ln_kappa;
        let bar = wide.bar + uncoupled.bar;
        assert!(
            (shift - limit).abs() <= bar,
            "shift {shift:.8} limit {limit:.8} bar {bar:.2e}"
        );
    }

    #[test]
    fn the_uncoupled_oracle_is_the_exact_eckart_factor() {
        // The uncoupled row is separable: ln κ is the one-dimensional Eckart
        // factor, here from its closed transmission on 240 Gauss–Legendre
        // panels of 64 points on u ∈ (0, 60).
        let paper = paper_eckart();
        let (m, a, v0) = (paper.mass, paper.width, paper.barrier());
        let beta = paper.beta();
        let delta = (2.0 * m * v0 * a * a - 0.25).sqrt();
        let transmission = |e: f64| {
            let s = (PI * (2.0 * m * e).sqrt() * a).sinh().powi(2);
            s / (s + (PI * delta).cosh().powi(2))
        };
        let rule = crate::golden::gauss_legendre(64).unwrap();
        let mut integral = 0.0;
        for panel in 0..240 {
            let lo = 0.25 * panel as f64;
            for (phi, w) in rule.phi.iter().zip(&rule.weight) {
                let u = lo + 0.25 * phi;
                integral += 0.25 * w * (-u).exp() * transmission(u / beta);
            }
        }
        let rate = integral / beta / (2.0 * PI * (m / (2.0 * PI * beta)).sqrt());
        let exact = (rate / paper_tst_rate().unwrap()).ln();
        let oracle = converged_eckart_morse(None).unwrap();
        assert!(
            (oracle.ln_kappa - exact).abs() <= oracle.bar,
            "oracle {} exact {exact} bar {:.2e}",
            oracle.ln_kappa,
            oracle.bar
        );
    }
}
