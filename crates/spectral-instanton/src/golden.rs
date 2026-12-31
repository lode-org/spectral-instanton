//! Golden-rule instanton in the spectral basis.
//!
//! The rate is the weak-coupling expression of Richardson, Bauer and Thoss,
//! J. Chem. Phys. 143, 134115 (2015), Eqs. (50) and (51):
//!
//! ```text
//! k Z_0 = sqrt(2 π ℏ) (Δ² / ℏ²) sqrt(C_0 C_1 / −Σ) exp(−S / ℏ)
//!       = sqrt(2 π ℏ) (Δ² / ℏ²) sqrt(C_0 C_1 / C) (−d²S/dτ²)^{−1/2} exp(−S / ℏ).
//! ```
//!
//! `τ` here is the imaginary time spent on the reactant surface. The 2015
//! paper's `τ` is the time spent on the product, which is `βℏ − τ`. The
//! action and the rate are unchanged by that swap; only the reported split
//! is. A negative segment duration is the inverted regime of Heller and
//! Richardson, J. Chem. Phys. 152, 034106 (2020): the same quadrature with
//! the signed duration, and a prefactor that is refused when it is not real.
//! The prefactor uses `Δ(x‡)` at the single hopping point after Eq. (34).
//! This is the leading semiclassical value for a smooth nonzero coupling.
//! A field passed to [`DiabaticPair::with_coupling_field`] is read at each
//! mode sample's hop and is not put into the action. Shifting the saddle
//! with the gradient of `log Δ` moves the path by `O(ℏ)` and the action by
//! `O(ℏ²)`, an `O(ℏ)` correction of the exponent and of the relative rate.
//! That order also contains the curvature of `Δ` and the higher derivatives
//! of the action. The formula does not cover a zero at the hop, a singular
//! field, a conical intersection, a branch point, or a coupling that varies
//! across the saddle width. A zero is [`GoldenRefusal::VanishingCoupling`].
//! The mode-tail bar assumes `Δ` is smooth across the hop displacement of
//! the mode ladder. The derivation is in `docs/golden-rule.md`.

use maryada::{EnclosureOps, IntervalOps};
use rgsafemath_core::{exact_dot_f64, exact_sum_f64};

use crate::error::{Gamma2Refusal, GoldenRefusal, SiError};
use crate::nonadiabatic_lobatto::{
    lobatto_rate_of_one_mesh, path_error, LobattoGoldenOptions, LobattoGoldenSeed, PanelSamples,
    ReactantCheck, StoredPath, SurfaceCalls,
};
use crate::pes::{DirectionalProduct, Pes, PesDeriv};
use crate::quad::gauss_legendre_rule;
use crate::sector_det::{segment_monodromy, signed_log_abs_det, SegmentMonodromy};

const PI: f64 = std::f64::consts::PI;
const HILL_GRID: usize = 128;
const HILL_MODES_LO: usize = 4;
const HILL_MODES_HI: usize = 6;
const LINE_SEARCH: usize = 16;

/// Time basis on one bounce, from the hop to the turning point.
#[derive(Debug, Clone, Copy)]
pub enum SegmentBasis {
    /// `sin((k+1/2) π φ)` on the folded half-orbit.
    Cosine,
    /// The same polynomials on `φ`, pulled back by the chirp `s(φ)`.
    Chirped { sigma: f64 },
    /// Elements with a hierarchical Lobatto basis: a hat function per vertex and
    /// integrated Legendre polynomials inside. Each surface has one panel of
    /// `elements` elements of polynomial `degree`, and the hop is their common
    /// vertex. The path, its determinant from Dirichlet-to-Neumann sweeps and the
    /// rate come from [`crate::nonadiabatic_lobatto`].
    Lobatto { elements: usize, degree: usize },
}

/// Numerical policy for one golden-rule solve.
///
/// `new` sets the quadrature and the tolerances. There is no second policy
/// hiding behind a failed iteration.
#[derive(Debug, Clone)]
pub struct GoldenOptions {
    /// Sines on a segment. [`SegmentBasis::Lobatto`] ignores it, because its
    /// elements and their degree set the size of the basis.
    pub modes: usize,
    pub basis: SegmentBasis,
    /// Gauss--Legendre nodes of a segment. With [`SegmentBasis::Lobatto`] they are
    /// those of one element at `degree`, and the solve at `degree + 2` has two more.
    pub quadrature: usize,
    pub newton_tolerance: f64,
    pub max_iterations: usize,
    /// Accepted error of the monodromy of a segment. [`SegmentBasis::Lobatto`]
    /// ignores it, because its determinant has no monodromy.
    pub monodromy_tolerance: f64,
}

impl GoldenOptions {
    pub fn new(modes: usize, basis: SegmentBasis) -> Result<Self, SiError> {
        let (quadrature, newton_tolerance, max_iterations) = match basis {
            SegmentBasis::Cosine => {
                if modes < 2 {
                    return Err(SiError::value(
                        "the golden-rule basis needs at least two modes",
                    ));
                }
                let tail = modes
                    .checked_add(8)
                    .ok_or_else(|| SiError::value("golden-rule mode count overflow"))?;
                // The rate solves `n` through `n+8` on one grid. The stored order
                // meets the finest of those bases.
                (aliasing_order(tail)?, crate::hill::action_tolerance(), 24)
            }
            SegmentBasis::Chirped { sigma } => {
                if modes < 2 {
                    return Err(SiError::value(
                        "the golden-rule basis needs at least two modes",
                    ));
                }
                let tail = modes
                    .checked_add(8)
                    .ok_or_else(|| SiError::value("golden-rule mode count overflow"))?;
                let quadrature = aliasing_order(tail)?;
                if !(sigma > 0.0 && sigma.is_finite()) {
                    return Err(SiError::value("the chirp width must be positive"));
                }
                (quadrature, crate::hill::action_tolerance(), 24)
            }
            SegmentBasis::Lobatto { elements, degree } => {
                if elements < 1 {
                    return Err(SiError::value(
                        "the Lobatto basis needs at least one element per panel",
                    ));
                }
                if degree < 2 {
                    return Err(SiError::value(
                        "the Lobatto basis needs polynomial degree at least 2",
                    ));
                }
                // `golden_rule_rate` solves at `degree` and `degree + 2`, using
                // `degree + 1 + extra_quad_nodes` Gauss--Legendre nodes per element
                // (`extra_quad_nodes = 3` by default), without imposing the cosine
                // Nyquist floor.
                let _ = degree
                    .checked_add(2)
                    .ok_or_else(|| SiError::value("Lobatto polynomial degree overflow"))?;
                let quadrature = degree
                    .checked_add(4)
                    .ok_or_else(|| SiError::value("Lobatto quadrature order overflow"))?;
                (quadrature, crate::hill::action_tolerance().min(1.0e-11), 60)
            }
        };
        Ok(Self {
            modes,
            basis,
            quadrature,
            newton_tolerance,
            max_iterations,
            monodromy_tolerance: crate::hill::action_tolerance(),
        })
    }
}

type CouplingField = Box<dyn FnMut(&[f64]) -> Result<f64, SiError> + Send>;

/// Reactant surface, product surface, and the diabatic coupling.
///
/// `delta` is the constant coupling. [`DiabaticPair::with_coupling_field`]
/// replaces it in the rate by `Δ(x‡)` for a smooth nonzero field. The field
/// is not part of the action. A zero at the hop is refused. `period` is `βℏ`,
/// the sum of the two segment durations. Both surfaces are `Pes` values;
/// an rgpot evaluator enters through [`DiabaticPair::from_rgpot`] and,
/// with a third scalar, through [`DiabaticPair::from_rgpot_with_coupling`].
pub struct DiabaticPair<R, P> {
    pub reactant: R,
    pub product: P,
    pub delta: f64,
    pub hbar: f64,
    pub masses: Vec<f64>,
    pub period: f64,
    coupling_field: Option<CouplingField>,
}

impl<R: std::fmt::Debug, P: std::fmt::Debug> std::fmt::Debug for DiabaticPair<R, P> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DiabaticPair")
            .field("reactant", &self.reactant)
            .field("product", &self.product)
            .field("delta", &self.delta)
            .field("hbar", &self.hbar)
            .field("masses", &self.masses)
            .field("period", &self.period)
            .field("coupling_field", &self.coupling_field.is_some())
            .finish()
    }
}

/// Hop, time split, spectral coefficients, and a reactant-well seed.
///
/// Coefficient `coefficients[surface][k * dim + a]` multiplies
/// `sin((k+1/2) π φ)` on that surface. The solver does not replace a failed
/// seed with another guess.
#[derive(Debug, Clone)]
pub struct GoldenSeed {
    pub hop: Vec<f64>,
    pub tau: f64,
    pub coefficients: [Vec<f64>; 2],
    pub reactant: Vec<f64>,
}

/// Golden-rule rate and the absolute error bar on that rate.
#[derive(Debug, Clone)]
pub struct GoldenRuleRate {
    pub rate: f64,
    pub bar: f64,
    pub log_rate: f64,
    pub action: f64,
    pub tau: f64,
    pub hop: Vec<f64>,
    /// `ln Z_R`, with the energy of the reactant minimum.
    pub log_partition: f64,
    pub tau_curvature: f64,
    /// `C_0 C_1 / C`, the square of the fluctuation factor of the rate. It comes
    /// from the monodromies of the segments with a sine basis and from the
    /// Dirichlet-to-Neumann operators at the hop with [`SegmentBasis::Lobatto`].
    pub van_vleck: f64,
    /// With a sine basis the Hill log ratio of the reactant well, which is `ln Z_R`
    /// without the energy of the minimum. With [`SegmentBasis::Lobatto`] the same
    /// value as `log_partition`.
    pub reactant_hill: f64,
    /// With a sine basis the Hill log ratio of each segment, which only the bar
    /// uses. With [`SegmentBasis::Lobatto`] `ln|det(-Delta)|` of each panel, where
    /// `Delta` is the Dirichlet-to-Neumann operator at the hop with the turning
    /// point free minus the one with it held, in mass-weighted coordinates.
    pub segment_hill: [f64; 2],
    pub iterations: usize,
    /// Evaluations of the two surfaces with [`SegmentBasis::Lobatto`], including the
    /// search for the reactant minimum. A sine basis does not count its own.
    pub calls: Option<SurfaceCalls>,
    pub(crate) contributions: BarParts,
}

/// Absolute pieces of the golden-rule bar. `rate_bar` is their sum.
///
/// The first seven multiply `|k|` because they are contributions to
/// `δ ln k`. `mode_gap` is the certified cubic remainder of the computed
/// rate, already in the units of `k`, and it is added once. A single rung has the
/// estimate of [`golden_rule_rate_single_rung`] there.
/// Nothing else is folded in. A refusal residual is not one of these fields.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BarParts {
    pub action: f64,
    pub curvature: f64,
    pub monodromy: f64,
    pub reactant_hill: f64,
    pub segment_hill_0: f64,
    pub segment_hill_1: f64,
    pub newton: f64,
    pub mode_gap: f64,
}

impl BarParts {
    pub(crate) fn rate_bar(self, rate: f64) -> Result<f64, SiError> {
        let ln = [
            self.action,
            self.curvature,
            self.monodromy,
            self.reactant_hill,
            self.segment_hill_0,
            self.segment_hill_1,
            self.newton,
        ];
        for value in ln {
            if !(value.is_finite() && value >= 0.0) {
                return Err(SiError::runtime(
                    "a golden-rule error contribution is not finite",
                ));
            }
        }
        if !(self.mode_gap.is_finite() && self.mode_gap >= 0.0 && rate.is_finite()) {
            return Err(SiError::runtime(
                "a golden-rule error contribution is not finite",
            ));
        }
        let delta_ln = exact_sum_f64(&ln);
        let bar = rate.abs() * delta_ln + self.mode_gap;
        if !bar.is_finite() {
            return Err(SiError::runtime("the golden-rule error bar is not finite"));
        }
        Ok(bar)
    }
}

#[cfg(feature = "rgpot")]
impl<E, F> DiabaticPair<crate::pes::RgpotPes<E>, crate::pes::RgpotPes<F>>
where
    E: FnMut(&[f64], usize, usize, u8) -> PesDeriv,
    F: FnMut(&[f64], usize, usize, u8) -> PesDeriv,
{
    /// Pair two rgpot batch evaluators. The surfaces stay `RgpotPes` values.
    pub fn from_rgpot(
        reactant: crate::pes::RgpotPes<E>,
        product: crate::pes::RgpotPes<F>,
        delta: f64,
        hbar: f64,
        masses: Vec<f64>,
        period: f64,
    ) -> Result<Self, SiError> {
        Self::new(reactant, product, delta, hbar, masses, period)
    }

    /// Pair two rgpot surfaces with a third rgpot scalar whose energy is `Δ(x)`.
    ///
    /// The stored `delta` is kept for the caller and is not used in the rate.
    /// The scalar is read at the hop of each mode sample. It does not enter
    /// the action. A zero scalar is [`GoldenRefusal::VanishingCoupling`].
    pub fn from_rgpot_with_coupling<G>(
        reactant: crate::pes::RgpotPes<E>,
        product: crate::pes::RgpotPes<F>,
        delta: f64,
        coupling: crate::pes::RgpotPes<G>,
        hbar: f64,
        masses: Vec<f64>,
        period: f64,
    ) -> Result<Self, SiError>
    where
        G: FnMut(&[f64], usize, usize, u8) -> PesDeriv + Send + 'static,
    {
        let mut pair = Self::new(reactant, product, delta, hbar, masses, period)?;
        pair.coupling_field = Some(coupling_energy(coupling));
        Ok(pair)
    }
}

#[cfg(feature = "rgpot")]
fn coupling_energy<G>(mut coupling: crate::pes::RgpotPes<G>) -> CouplingField
where
    G: FnMut(&[f64], usize, usize, u8) -> PesDeriv + Send + 'static,
{
    Box::new(move |hop: &[f64]| field_energy(&mut coupling, hop))
}

#[cfg(feature = "rgpot")]
fn field_energy<C: Pes>(field: &mut C, hop: &[f64]) -> Result<f64, SiError> {
    let got = field.evaluate(hop, 1, hop.len(), 0);
    match got.energy.as_slice() {
        [value] if value.is_finite() => Ok(*value),
        [_] => Err(SiError::value(
            "the diabatic coupling at the hop is not finite",
        )),
        _ => Err(SiError::value(
            "the diabatic coupling at the hop is not one scalar",
        )),
    }
}

impl<R, P> DiabaticPair<R, P> {
    pub fn new(
        reactant: R,
        product: P,
        delta: f64,
        hbar: f64,
        masses: Vec<f64>,
        period: f64,
    ) -> Result<Self, SiError> {
        if !delta.is_finite() {
            return Err(SiError::value("the diabatic coupling is not finite"));
        }
        if !(hbar > 0.0 && hbar.is_finite()) {
            return Err(SiError::value("hbar must be positive"));
        }
        if !(period > 0.0 && period.is_finite()) {
            return Err(SiError::value("the golden-rule period βℏ must be positive"));
        }
        if masses.is_empty() || masses.iter().any(|m| !(*m > 0.0 && m.is_finite())) {
            return Err(SiError::value("golden-rule masses must be positive"));
        }
        Ok(Self {
            reactant,
            product,
            delta,
            hbar,
            masses,
            period,
            coupling_field: None,
        })
    }

    /// Use `field(x‡)` as `Δ` in the leading semiclassical rate.
    ///
    /// The action, the hop and `tau` stay those of the constant-coupling
    /// stationary point. That is the leading-order claim: the saddle shift
    /// from a smooth `∇Δ` is `O(ℏ)`. `delta` remains stored and is not read.
    /// A zero at the hop, a singular field, a conical intersection, a branch
    /// point, and variation of `Δ` across the saddle width are outside this
    /// call. A zero is [`GoldenRefusal::VanishingCoupling`]. The mode-tail
    /// bar assumes the field is smooth across the hop displacement of the
    /// mode ladder. A negative finite value is kept and squared.
    pub fn with_coupling_field<F>(mut self, mut field: F) -> Self
    where
        F: FnMut(&[f64]) -> Result<f64, SiError> + Send + 'static,
    {
        self.coupling_field = Some(Box::new(move |hop| {
            let value = field(hop)?;
            if !value.is_finite() {
                return Err(SiError::value(
                    "the diabatic coupling at the hop is not finite",
                ));
            }
            Ok(value)
        }));
        self
    }
    /// Resolve the diabatic coupling at a converged hop geometry: invokes the
    /// coordinate-dependent `coupling_field` when supplied, otherwise returns
    /// the constant Condon `delta`.
    pub(crate) fn resolve_coupling(&mut self, hop: &[f64]) -> Result<f64, SiError> {
        let value = match self.coupling_field.as_mut() {
            Some(field) => field(hop)?,
            None => self.delta,
        };
        if !value.is_finite() {
            return Err(SiError::value(
                "the diabatic coupling at the hop is not finite",
            ));
        }
        if value == 0.0 {
            return Err(SiError::golden(GoldenRefusal::VanishingCoupling));
        }
        Ok(value)
    }
}

fn resolved_delta<R, P>(pair: &mut DiabaticPair<R, P>, hop: &[f64]) -> Result<f64, SiError> {
    pair.resolve_coupling(hop)
}

/// A many-atom diabatic golden-rule rate is not part of this crate.
///
/// [`DiabaticPair::from_rgpot`] accepts two evaluators the caller supplies.
/// Nothing in the tree is a diabatic many-atom surface with a seed and a
/// referee, and a molecule name would not supply either. The refusal is that
/// fact, not a special case of one system.
pub fn certified_many_atom_diabatic() -> Result<GoldenRuleRate, SiError> {
    Err(SiError::golden(GoldenRefusal::ManyAtomUncertified))
}

/// Single-rung golden-rule rate without 5-rung mode-tail extrapolation.
///
/// Solves the folded half-range trigonometric orbit at the exact mode count
/// `options.modes` and returns the unextrapolated rate and diagnostics.
///
/// The mode term of the bar is an estimate and not the certified one of
/// [`golden_rule_rate`]. The path is solved again on Lobatto elements, with an expansion
/// of the surfaces about it that comes from their values at the quadrature nodes. This
/// takes no evaluation of a surface. Too few modes for such an estimate are refused with
/// [`GoldenRefusal::CoarsePath`].
pub fn golden_rule_rate_single_rung<R, P>(
    pair: &mut DiabaticPair<R, P>,
    seed: &GoldenSeed,
    options: &GoldenOptions,
) -> Result<GoldenRuleRate, SiError>
where
    R: Pes + Send,
    P: Pes + Send,
{
    let solved = solve_golden(pair, seed, options)?;
    let error = mode_error(pair, options, &solved)?;
    let mut rate = solved.rate;
    // An error of `ln k` that is not small changes the rate by more than its first order.
    rate.contributions.mode_gap = rate.rate.abs() * rgsafemath_core::expm1_certified(error);
    rate.bar = rate.contributions.rate_bar(rate.rate)?;
    Ok(rate)
}

/// Estimated error of `ln k` from the number of modes of a path.
fn mode_error<R, P>(
    pair: &mut DiabaticPair<R, P>,
    options: &GoldenOptions,
    solved: &Solved,
) -> Result<f64, SiError> {
    let map = time_map(options.basis)?;
    let rule = gauss_legendre(options.quadrature)?;
    // A segment is one element, with -1 at the hop and 1 at the turning point.
    let nodes: Vec<f64> = rule.phi.iter().map(|phi| 2.0 * phi - 1.0).collect();
    let clock = |time: f64| -> Result<(f64, f64), SiError> {
        let phi = inverse(&map, 0.5 * (time + 1.0))?;
        let (_, ds_dphi) = forward(&map, phi)?;
        Ok((2.0 * phi - 1.0, ds_dphi.recip()))
    };
    let samples = [0, 1].map(|segment| {
        let Segment { xs, slopes, values } = &solved.segments[segment];
        PanelSamples {
            x: xs.clone(),
            dx: slopes.iter().map(|slope| 0.5 * slope).collect(),
            energy: values.energy.clone(),
            gradient: values.gradient.clone(),
        }
    });
    let masses = pair.masses.clone();
    let size = masses.len() * masses.len();
    let hessians = [0, 1].map(|segment| {
        let all = &solved.segments[segment].values.hessian;
        all.chunks_exact(size).map(<[f64]>::to_vec).collect()
    });
    let path = StoredPath {
        masses: &masses,
        period: pair.period,
        hbar: pair.hbar,
        free: false,
        hop: &solved.rate.hop,
        tau: solved.rate.tau,
        action: solved.rate.action,
        time: solved.rate.tau_curvature.into(),
        beside_stop: false,
        nodes: &nodes,
        shares: &[vec![1.0], vec![1.0]],
        samples: &samples,
        hessians: &hessians,
        clock: &clock,
    };
    path_error(&path, &mut |hop| pair.resolve_coupling(hop))
}

/// Golden-rule instanton rate.
///
/// Without a coupling field the prefactor uses the constant `delta`. With
/// one, it uses the field at each converged hop. Both are the leading
/// semiclassical factor `Δ(x‡)²` for a smooth nonzero coupling. A zero is
/// [`GoldenRefusal::VanishingCoupling`] rather than a rate of zero. The
/// mode-tail bar assumes that coupling is smooth across the mode ladder.
///
/// The returned `bar` is the sum of the absolute contributions to `k`:
/// quadrature, τ curvature, Jacobi monodromy, Hill truncation of the
/// reactant and of each segment, the Newton residual, and the mode term.
/// The mode term is the step a margin can hide, not the cubic remainder of
/// an extrapolation. A hop, a time split, a missing panel or a tolerance
/// that is not positive and finite is [`SiError::Golden`], not a rate.
///
/// [`SegmentBasis::Lobatto`] solves at its degree and at two more. The bar is
/// the difference of the two solves in the same parts. A bar as large as the
/// rate is refused with [`Gamma2Refusal::InsufficientRefinement`]. A rate below
/// the smallest number is zero and keeps its `log_rate`.
pub fn golden_rule_rate<R, P>(
    pair: &mut DiabaticPair<R, P>,
    seed: &GoldenSeed,
    options: &GoldenOptions,
) -> Result<GoldenRuleRate, SiError>
where
    R: Pes + Send,
    P: Pes + Send,
{
    if let SegmentBasis::Lobatto { elements, degree } = options.basis {
        return solve_lobatto_golden(pair, seed, options, elements, degree);
    }
    for offset in [0usize, 2, 4, 6, 8] {
        let modes = options
            .modes
            .checked_add(offset)
            .ok_or_else(|| SiError::value("golden-rule mode count overflow"))?;
        require_aliasing(modes, options.quadrature)?;
    }
    let mut solved: Vec<Solved> = Vec::with_capacity(5);
    for offset in [0usize, 2, 4, 6, 8] {
        let modes = options
            .modes
            .checked_add(offset)
            .ok_or_else(|| SiError::value("golden-rule mode count overflow"))?;
        let got = if offset == 0 {
            solve_golden(pair, seed, options)?
        } else {
            let prev = match solved.last() {
                Some(prev) => prev,
                None => {
                    return Err(SiError::runtime("the coarser golden-rule solve is missing"));
                }
            };
            let dim = pair.masses.len();
            solve_golden(
                pair,
                &raise_seed(seed, prev, modes - 2, modes, dim),
                &with_modes(options, modes),
            )?
        };
        solved.push(got);
    }
    let samples = [
        solved[0].rate.rate,
        solved[1].rate.rate,
        solved[2].rate.rate,
        solved[3].rate.rate,
        solved[4].rate.rate,
    ];
    let noise = [
        sample_noise(&solved[0].rate),
        sample_noise(&solved[1].rate),
        sample_noise(&solved[2].rate),
        sample_noise(&solved[3].rate),
        sample_noise(&solved[4].rate),
    ];
    let (rate, gap) = certify_mode_tail(options.modes, &samples, &noise)?;
    let mut out = solved[1].rate.clone();
    out.rate = rate;
    out.log_rate = if rate > 0.0 {
        rgsafemath_core::ln_certified(rate)
    } else {
        return Err(SiError::runtime("the golden-rule rate is not positive"));
    };
    out.contributions.mode_gap = gap;
    out.bar = out.contributions.rate_bar(out.rate)?;
    Ok(out)
}

fn turning_point_from_coefficients(hop: &[f64], coeff: &[f64], dim: usize) -> Option<Vec<f64>> {
    if coeff.is_empty() || dim == 0 || !coeff.len().is_multiple_of(dim) {
        return None;
    }
    if coeff.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let modes = coeff.len() / dim;
    let mut tp = vec![0.0; dim];
    let mut terms = Vec::with_capacity(modes + 1);
    for axis in 0..dim {
        terms.clear();
        terms.push(hop[axis]);
        for mode in 0..modes {
            let sign = if mode % 2 == 0 { 1.0 } else { -1.0 };
            terms.push(sign * coeff[mode * dim + axis]);
        }
        tp[axis] = exact_sum_f64(&terms);
    }
    Some(tp)
}

fn solve_lobatto_golden<R, P>(
    pair: &mut DiabaticPair<R, P>,
    seed: &GoldenSeed,
    options: &GoldenOptions,
    elements: usize,
    degree: usize,
) -> Result<GoldenRuleRate, SiError>
where
    R: Pes + Send,
    P: Pes + Send,
{
    validate_options(options)?;
    let degree_hi = degree
        .checked_add(2)
        .ok_or_else(|| SiError::value("Lobatto polynomial degree overflow"))?;
    let dim = pair.masses.len();
    if seed.hop.len() != dim {
        return Err(SiError::golden(GoldenRefusal::SeedLength {
            expected: dim,
            found: seed.hop.len(),
        }));
    }
    if seed.reactant.len() != dim {
        return Err(SiError::golden(GoldenRefusal::SeedLength {
            expected: dim,
            found: seed.reactant.len(),
        }));
    }
    if !seed.tau.is_finite() {
        return Err(SiError::value("the golden-rule time split is not finite"));
    }
    if !durations_usable(seed.tau, pair.period) {
        return Err(refuse_split(seed.tau, pair.period));
    }
    if pair.coupling_field.is_none() && pair.delta == 0.0 {
        return Err(SiError::golden(GoldenRefusal::VanishingCoupling));
    }

    let mut calls = SurfaceCalls::default();
    let (reactant, well) = reactant_minimum(
        pair,
        &seed.reactant,
        crate::hill::action_tolerance(),
        &mut calls,
    )?;
    // The elements of the determinant have degree 8 or more on their own mesh.
    // Without a step of their own the two solves share them below that degree,
    // and the bar does not contain their error.
    let determinant = degree.max(8);
    let coarse = LobattoGoldenOptions {
        elements_reactant: elements,
        elements_product: elements,
        degree,
        extra_quad_nodes: options.quadrature.saturating_sub(degree + 1),
        newton_tolerance: options.newton_tolerance,
        max_iterations: options.max_iterations,
        reactant_hessian_override: Some(well.hessian),
        reactant_check: ReactantCheck::Gradient(well.gradient),
        dtn_degree: Some(determinant),
        ..Default::default()
    };
    let fine = LobattoGoldenOptions {
        degree: degree_hi,
        dtn_degree: Some(determinant + 2),
        ..coarse.clone()
    };
    let mut start = LobattoGoldenSeed {
        hop: seed.hop.clone(),
        tau: seed.tau,
        reactant,
        reactant_energy_override: Some(well.energy[0]),
        turning_reactant: turning_point_from_coefficients(&seed.hop, &seed.coefficients[0], dim),
        turning_product: turning_point_from_coefficients(&seed.hop, &seed.coefficients[1], dim),
    };
    let low = lobatto_rate_of_one_mesh(pair, &start, &coarse)?;
    start.hop = low.orbit.hop().to_vec();
    start.tau = low.orbit.tau();
    start.turning_reactant = Some(low.orbit.turning_reactant().to_vec());
    start.turning_product = Some(low.orbit.turning_product().to_vec());
    let high = lobatto_rate_of_one_mesh(pair, &start, &fine)?;
    calls += low.calls;
    calls += high.calls;
    if !(high.log_rate.is_finite() && high.rate.is_finite()) {
        return Err(SiError::runtime("the golden-rule rate overflowed"));
    }

    let action_gap = (high.orbit.action() - low.orbit.action()).abs() / pair.hbar;
    let curvature_gap =
        0.5 * (high.tau_curvature - low.tau_curvature).abs() / high.tau_curvature.abs();
    let segment_gap = |alpha: usize| {
        0.5 * (high.dtn.log_det_neg_delta[alpha] - low.dtn.log_det_neg_delta[alpha]).abs()
    };
    let coordinates = (1usize)
        .saturating_add(elements.saturating_mul(2).saturating_mul(degree_hi))
        .saturating_mul(dim);
    // The two degrees are compared through `ln k`, which exists where `k` is
    // below the smallest number.
    let step = rgsafemath_core::expm1_certified(low.log_rate - high.log_rate).abs()
        + coordinates as f64 * 64.0 * f64::EPSILON;
    let mut contributions = BarParts {
        action: action_gap,
        curvature: curvature_gap,
        monodromy: (high.dtn.log_prefactor_ratio - low.dtn.log_prefactor_ratio).abs()
            + high.error.rounding,
        reactant_hill: (high.log_partition - low.log_partition).abs(),
        segment_hill_0: segment_gap(0),
        segment_hill_1: segment_gap(1),
        newton: high.orbit.residual(),
        mode_gap: step,
    };
    if contributions.rate_bar(1.0)? >= 1.0 {
        return Err(SiError::gamma2(Gamma2Refusal::InsufficientRefinement {
            stage: "golden-rule Lobatto degree".into(),
        }));
    }
    contributions.mode_gap = step * high.rate;
    let bar = contributions.rate_bar(high.rate)?.max(f64::MIN_POSITIVE);

    Ok(GoldenRuleRate {
        rate: high.rate,
        bar,
        log_rate: high.log_rate,
        action: high.orbit.action(),
        tau: high.orbit.tau(),
        hop: high.orbit.hop().to_vec(),
        log_partition: high.log_partition,
        tau_curvature: high.tau_curvature,
        van_vleck: rgsafemath_core::exp_certified(2.0 * high.dtn.log_prefactor_ratio),
        reactant_hill: high.log_partition,
        segment_hill: high.dtn.log_det_neg_delta,
        iterations: low
            .orbit
            .iterations()
            .saturating_add(high.orbit.iterations()),
        calls: Some(calls),
        contributions,
    })
}

fn sample_noise(rate: &GoldenRuleRate) -> f64 {
    rate.rate.abs() * rate.contributions.monodromy
}

fn with_modes(options: &GoldenOptions, modes: usize) -> GoldenOptions {
    let mut raised = options.clone();
    raised.modes = modes;
    raised
}

fn raise_seed(
    seed: &GoldenSeed,
    solved: &Solved,
    from_modes: usize,
    to_modes: usize,
    dim: usize,
) -> GoldenSeed {
    GoldenSeed {
        hop: solved.rate.hop.clone(),
        tau: solved.rate.tau,
        coefficients: [
            pad_coefficients(&solved.coefficients[0], from_modes, to_modes, dim),
            pad_coefficients(&solved.coefficients[1], from_modes, to_modes, dim),
        ],
        reactant: seed.reactant.clone(),
    }
}

/// Leading tail power of the half-range sine action: coefficients \(k^{-3}\),
/// on-shell action \(k^{-4}\), omitted sum \(n^{-3}\).
const CUBIC_TAIL_POWER: i32 = 3;

/// Endpoint weight \(p/2\) in \(n^{-p}(1+\beta/n)\). A slower observed step
/// is not this family.
const CUBIC_ENDPOINT_WEIGHT: f64 = 1.5;

/// Absolute remainder of the returned `n+2` rate inside the certified cubic family.
///
/// `low`, `mid` and `high` are the computed rates at `n`, `n+2` and `n+4`.
/// The operator's leading tail is \(n^{-3}\). The samples have to shrink at
/// least as fast as \(n^{-3}(1-\tfrac{3}{2n})\), and both steps have to clear
/// the roundoff of the rates. The bar is that family's remainder scaled to
/// the observed first step. A slower contaminant, a flat step, or a gap on
/// the roundoff floor is [`GoldenRefusal::ModeTail`]. The returned number is
/// not an extrapolated rate and it is not an Euler–Maclaurin bound on an
/// arbitrary function of `n`.
fn algebraic_tail(modes: usize, low: f64, mid: f64, high: f64) -> Result<f64, SiError> {
    if !(low.is_finite() && mid.is_finite() && high.is_finite()) {
        return Err(SiError::runtime(
            "the golden-rule mode comparison is not finite",
        ));
    }
    let d1 = low - mid;
    let d2 = mid - high;
    let floor_1 = 16.0 * f64::EPSILON * (low.abs() + mid.abs());
    let floor_2 = 16.0 * f64::EPSILON * (mid.abs() + high.abs());
    let shrinking = matches!(
        d2.abs().partial_cmp(&d1.abs()),
        Some(std::cmp::Ordering::Less)
    );
    if !(d1.abs() > floor_1 && d2.abs() > floor_2) || d1.signum() != d2.signum() || !shrinking {
        return Err(SiError::golden(GoldenRefusal::ModeTail));
    }
    let ratio = d1.abs() / d2.abs();
    let Some(threshold) = cubic_family_ratio(modes, -CUBIC_ENDPOINT_WEIGHT) else {
        return Err(SiError::golden(GoldenRefusal::ModeTail));
    };
    if !(ratio.is_finite() && ratio + 32.0 * f64::EPSILON * ratio >= threshold) {
        return Err(SiError::golden(GoldenRefusal::ModeTail));
    }
    let Some(tail) = cubic_family_remainder(modes, d1.abs()) else {
        return Err(SiError::golden(GoldenRefusal::ModeTail));
    };
    Ok(tail)
}

fn cubic_shape(q: f64, beta: f64) -> f64 {
    q.powi(-CUBIC_TAIL_POWER) * (1.0 + beta / q)
}

/// Step ratio of \(n^{-3}(1+\beta/n)\) at `n`, `n+2`, `n+4`.
fn cubic_family_ratio(modes: usize, beta: f64) -> Option<f64> {
    let n = modes as f64;
    if !(n > CUBIC_ENDPOINT_WEIGHT) {
        return None;
    }
    let e0 = cubic_shape(n, beta);
    let e1 = cubic_shape(n + 2.0, beta);
    let e2 = cubic_shape(n + 4.0, beta);
    let d1 = e0 - e1;
    let d2 = e1 - e2;
    if !(d1 > 0.0 && d2 > 0.0 && d2 < d1) {
        return None;
    }
    let ratio = d1 / d2;
    if ratio.is_finite() {
        Some(ratio)
    } else {
        None
    }
}

/// Remainder at `n+2` of \(n^{-3}(1-\tfrac{3}{2n})\), scaled to an observed gap.
fn cubic_family_remainder(modes: usize, gap: f64) -> Option<f64> {
    let n = modes as f64;
    let e0 = cubic_shape(n, -CUBIC_ENDPOINT_WEIGHT);
    let e1 = cubic_shape(n + 2.0, -CUBIC_ENDPOINT_WEIGHT);
    let model_gap = e0 - e1;
    if !(model_gap > 0.0 && e1 > 0.0 && gap >= 0.0) {
        return None;
    }
    let tail = e1 / model_gap * gap;
    if tail.is_finite() && tail >= 0.0 {
        Some(tail)
    } else {
        None
    }
}

/// The rate returned for five samples, and the absolute mode term on it.
///
/// A mode step is the difference of two absolute rate estimates, each with
/// its own monodromy noise. A step no larger than `noise[0] + noise[1]` is
/// not a measured tail, because the two endpoint errors alone can produce it.
/// The returned number is then the computed `n+2` sample, and the mode term
/// is `amplify(n+2) · (step + noise[0] + noise[1]) · (1 + ratio)`: the tail a
/// step of that size can still hide. `ratio` is the endpoint remainder of
/// `n^{-3}(1+β/n)` on `|β| ≤ 3/2`.
///
/// A resolved step is the cubic extrapolation `finer − (coarser − finer)·a`,
/// with `a = 1/((1+2/n)^3−1)`. The same expression is the centre of the
/// rounding enclosure. Three windows have to stay in the family and agree
/// within the cubic remainder. The returned mode term is the hidden-step
/// bound plus the slower-pole gap, which is larger than that remainder.
/// A window outside the family is [`GoldenRefusal::ModeTail`]. Windows that
/// do not agree are [`GoldenRefusal::TailUnverified`].
pub(crate) fn certify_mode_tail(
    modes: usize,
    samples: &[f64; 5],
    noise: &[f64; 5],
) -> Result<(f64, f64), SiError> {
    let step = (samples[0] - samples[1]).abs();
    let margin = step_cover(noise[0], noise[1])?;
    if !(margin.is_finite() && margin >= 0.0 && step.is_finite()) {
        return Err(SiError::runtime("the mode margin is not finite"));
    }
    let resolved = matches!(step.partial_cmp(&margin), Some(std::cmp::Ordering::Greater));
    if !resolved {
        if !matches!(margin.partial_cmp(&0.0), Some(std::cmp::Ordering::Greater)) {
            return Err(SiError::golden(GoldenRefusal::ModeTail));
        }
        return Ok((samples[1], hidden_step_bound(modes, step, margin)?));
    }
    confirm_samples(modes, samples, noise)
}

/// Largest error a mode step can carry from its two endpoint estimates.
///
/// The step is `samples[at] - samples[at+1]`, so each endpoint's absolute
/// noise enters once and the cover is their sum, rounded outward. A larger
/// bound would need the endpoint errors to be correlated and larger than
/// their own monodromy margins, which nothing here measures.
fn step_cover(coarse: f64, fine: f64) -> Result<f64, SiError> {
    use maryada::Interval;
    if !(coarse.is_finite() && coarse >= 0.0 && fine.is_finite() && fine >= 0.0) {
        return Err(SiError::runtime("the mode margin is not finite"));
    }
    let cover = (Interval::from(coarse) + Interval::from(fine)).sup();
    if !cover.is_finite() {
        return Err(SiError::runtime("the mode margin is not finite"));
    }
    Ok(cover)
}

fn confirm_samples(
    modes: usize,
    samples: &[f64; 5],
    noise: &[f64; 5],
) -> Result<(f64, f64), SiError> {
    let specs = [(modes, 0usize), (modes + 2, 1), (modes + 4, 2)];
    let mut windows = Vec::with_capacity(specs.len());
    for (count, at) in specs {
        let cert = family_window(
            count,
            samples[at],
            samples[at + 1],
            samples[at + 2],
            noise[at + 1],
            step_cover(noise[at], noise[at + 1])?,
        )?;
        windows.push(cert);
    }
    agree_anchor(&windows)
}

/// `(corrected, agreement room, returned gap)`.
fn family_window(
    modes: usize,
    low: f64,
    mid: f64,
    high: f64,
    noise: f64,
    cover: f64,
) -> Result<(f64, f64, f64), SiError> {
    let (corrected, cubic) = sine_mode_tail(modes, low, mid, high)?;
    reject_slower_pole(modes, low, mid, high, corrected, cubic, noise)?;
    let limit = fourier_pole_limit(modes, low, mid, high)?;
    let pole_gap = (corrected - limit).abs();
    let room = summed_mode_gap(cubic, pole_gap);
    let hidden = hidden_step_bound(modes, (low - mid).abs(), cover)?;
    let mut returned = summed_mode_gap(hidden, pole_gap);
    if let Ok(legacy) = algebraic_tail(modes, low, mid, high) {
        if matches!(
            legacy.partial_cmp(&returned),
            Some(std::cmp::Ordering::Greater)
        ) {
            returned = summed_mode_gap(legacy, pole_gap);
        }
    }
    if !corrected.is_finite() || !returned.is_finite() {
        return Err(SiError::runtime("a mode remainder was not finite"));
    }
    Ok((corrected, room, returned))
}

fn agree_anchor(windows: &[(f64, f64, f64)]) -> Result<(f64, f64), SiError> {
    let mut anchor: Option<(f64, f64, f64)> = None;
    for &(corrected, room, returned) in windows {
        match anchor {
            None => anchor = Some((corrected, room, returned)),
            Some((kept, kept_room, _)) => {
                let apart = (corrected - kept).abs();
                let allow = agreement_room(room, kept_room);
                if !windows_agree(apart, allow) {
                    return Err(SiError::golden(GoldenRefusal::TailUnverified));
                }
            }
        }
    }
    match anchor {
        Some((corrected, _, returned)) => Ok((corrected, returned)),
        None => Err(SiError::runtime("the endpoint family had no window")),
    }
}

fn agreement_room(gap: f64, kept_gap: f64) -> f64 {
    gap + kept_gap
}

fn windows_agree(apart: f64, room: f64) -> bool {
    matches!(
        apart.partial_cmp(&room),
        Some(std::cmp::Ordering::Less) | Some(std::cmp::Ordering::Equal)
    )
}

/// Cubic remainder plus the slower-pole gap. The two are summed.
fn summed_mode_gap(truncation: f64, pole_gap: f64) -> f64 {
    let mode_gap = truncation + pole_gap;
    f64::from_bits(mode_gap.to_bits())
}

/// `amplify(n+2) · (step + cover) · (1 + ratio)`, outward rounded.
///
/// `cover` is [`step_cover`] of the two endpoints of the step, so the true
/// step is at most `step + cover`.
///
/// `amplify` is enclosed from `n`, not taken as an exact float. `ratio` is
/// the largest relative extrapolation error of `n^{-3}(1+β/n)` on `|β|≤3/2`.
fn hidden_step_bound(modes: usize, step: f64, cover: f64) -> Result<f64, SiError> {
    use maryada::Interval;
    if modes == 0 || !step.is_finite() || !(cover.is_finite() && cover >= 0.0) {
        return Err(SiError::value("the hidden-step bound needs a mode count"));
    }
    let n = Interval::from((modes + 2) as f64);
    let grown = (n + Interval::from(2.0)) / n;
    let grown = grown * grown * grown;
    let amplify = (grown - Interval::from(1.0)).recip();
    let ratio = endpoint_remainder_ratio(modes + 2, 2, SINE_ACTION_TAIL)?;
    let exposed = amplify * (Interval::from(step) + Interval::from(cover));
    let truncation = exposed * (Interval::from(1.0) + Interval::from(ratio))
        + Interval::from(16.0 * f64::EPSILON * (step + cover).abs());
    if !truncation.is_bounded() {
        return Err(SiError::runtime("the hidden-step bound was not finite"));
    }
    let gap = truncation.sup();
    if !(gap.is_finite() && gap >= 0.0) {
        return Err(SiError::runtime("the hidden-step bound was not finite"));
    }
    Ok(gap)
}

const SINE_ACTION_TAIL: u32 = 3;

fn endpoint_remainder_ratio(modes: usize, step: usize, power: u32) -> Result<f64, SiError> {
    if modes <= power as usize {
        return Ok(1.0);
    }
    let p = power as i32;
    let kappa = power as f64 / 2.0;
    let n = modes as f64;
    let m = (modes + step) as f64;
    let rho = (m / n).powi(p);
    if !(rho.is_finite() && rho > 1.0) {
        return Err(SiError::value("the mode step does not raise the cutoff"));
    }
    let mut worst = 0.0_f64;
    for sign in [-1.0, 1.0] {
        let beta = sign * kappa;
        let shape = |q: f64| q.powi(-p) * (1.0 + beta / q);
        let cover = (shape(n) - shape(m)) / (rho - 1.0);
        if !(cover.is_finite() && cover > 0.0) {
            return Ok(1.0);
        }
        let rel = (shape(m) - cover).abs() / cover;
        if rel > worst {
            worst = rel;
        }
    }
    if !worst.is_finite() {
        return Err(SiError::runtime(
            "the endpoint remainder ratio was not finite",
        ));
    }
    Ok(worst)
}

fn sine_mode_tail(modes: usize, low: f64, mid: f64, high: f64) -> Result<(f64, f64), SiError> {
    if !(low.is_finite() && mid.is_finite() && high.is_finite()) {
        return Err(SiError::runtime(
            "the golden-rule mode comparison is not finite",
        ));
    }
    let d1 = low - mid;
    let d2 = mid - high;
    let floor_1 = 16.0 * f64::EPSILON * (low.abs() + mid.abs());
    let floor_2 = 16.0 * f64::EPSILON * (mid.abs() + high.abs());
    let shrinking = matches!(
        d2.abs().partial_cmp(&d1.abs()),
        Some(std::cmp::Ordering::Less)
    );
    if !(d1.abs() > floor_1 && d2.abs() > floor_2) || d1.signum() != d2.signum() || !shrinking {
        return Err(SiError::golden(GoldenRefusal::ModeTail));
    }
    let ratio = d1.abs() / d2.abs();
    let Some(threshold) = cubic_family_ratio(modes, -CUBIC_ENDPOINT_WEIGHT) else {
        return Err(SiError::golden(GoldenRefusal::ModeTail));
    };
    if !(ratio.is_finite() && ratio + 32.0 * f64::EPSILON * ratio >= threshold) {
        return Err(SiError::golden(GoldenRefusal::ModeTail));
    }
    subtract_power_tail(mid, low, modes, 2, SINE_ACTION_TAIL)
}

fn reject_slower_pole(
    modes: usize,
    low: f64,
    mid: f64,
    high: f64,
    corrected: f64,
    remainder: f64,
    noise: f64,
) -> Result<(), SiError> {
    let limit = fourier_pole_limit(modes, low, mid, high)?;
    let distance = (corrected - limit).abs();
    let outside = matches!(
        distance.partial_cmp(&remainder),
        Some(std::cmp::Ordering::Greater)
    );
    let inside_margin = matches!(
        distance.partial_cmp(&noise),
        Some(std::cmp::Ordering::Less) | Some(std::cmp::Ordering::Equal)
    );
    if outside && !inside_margin {
        return Err(SiError::golden(GoldenRefusal::ModeTail));
    }
    Ok(())
}

fn fourier_pole_limit(modes: usize, low: f64, mid: f64, high: f64) -> Result<f64, SiError> {
    let n = modes as f64;
    let m = (modes + 2) as f64;
    let h = (modes + 4) as f64;
    let p3 = |q: f64| q.powi(-3);
    let p1 = |q: f64| q.recip();
    let a11 = p3(m) - p3(n);
    let a12 = p1(m) - p1(n);
    let a21 = p3(h) - p3(m);
    let a22 = p1(h) - p1(m);
    let det = a11 * a22 - a12 * a21;
    if !det.is_finite() || det == 0.0 {
        return Err(SiError::golden(GoldenRefusal::ModeTail));
    }
    let u1 = low - mid;
    let u2 = mid - high;
    let c_coeff = (u1 * a22 - a12 * u2) / det;
    let d_coeff = (a11 * u2 - u1 * a21) / det;
    let limit = mid + c_coeff * p3(m) + d_coeff * p1(m);
    if !limit.is_finite() {
        return Err(SiError::runtime("the slower-pole limit was not finite"));
    }
    Ok(limit)
}

fn subtract_power_tail(
    finer: f64,
    coarser: f64,
    modes: usize,
    step: usize,
    power: u32,
) -> Result<(f64, f64), SiError> {
    if !finer.is_finite() || !coarser.is_finite() {
        return Err(SiError::value("a tail subtraction needs finite samples"));
    }
    let gap = (finer - coarser).abs();
    let grown = (1.0 + (step as f64) / (modes as f64)).powi(power as i32);
    let denom = grown - 1.0;
    if !(denom.is_finite() && denom > 0.0) {
        return Err(SiError::value(
            "an algebraic cover denominator is not positive",
        ));
    }
    let amplify = 1.0 / denom;
    let corrected = finer - (coarser - finer) * amplify;
    let cover = gap * amplify;
    let ratio = endpoint_remainder_ratio(modes, step, power)?;
    let rounding = extrapolation_rounding(finer, coarser, modes, step, power)?;
    let remainder = cover * ratio + rounding;
    if !corrected.is_finite() || !remainder.is_finite() || remainder < 0.0 {
        return Err(SiError::runtime("a subtracted tail was not finite"));
    }
    Ok((corrected, remainder))
}

/// Distance from the returned extrapolation to the far end of its enclosure.
///
/// The returned value is `finer - (coarser - finer) * amplify`. The enclosure
/// is the same product in interval arithmetic. The radius is measured from
/// that returned value, not from the algebraically equal division.
fn extrapolation_rounding(
    finer: f64,
    coarser: f64,
    modes: usize,
    step: usize,
    power: u32,
) -> Result<f64, SiError> {
    let exact = extrapolation_interval(finer, coarser, modes, step, power)?;
    let point = finer
        - (coarser - finer)
            * (1.0 / ((1.0 + (step as f64) / (modes as f64)).powi(power as i32) - 1.0));
    let (lo, hi) = exact.bounds();
    let left = (point - lo).abs();
    let right = (hi - point).abs();
    let rounding = if left >= right { left } else { right };
    if !rounding.is_finite() {
        return Err(SiError::runtime("a tail extrapolation was not finite"));
    }
    Ok(rounding)
}

fn extrapolation_interval(
    finer: f64,
    coarser: f64,
    modes: usize,
    step: usize,
    power: u32,
) -> Result<maryada::Interval, SiError> {
    use maryada::Interval;
    if modes == 0 || step == 0 || power == 0 || !finer.is_finite() || !coarser.is_finite() {
        return Err(SiError::value(
            "an extrapolation enclosure needs a positive mode step",
        ));
    }
    let step_over_n = Interval::from(step as f64) / Interval::from(modes as f64);
    let denom = binomial_pow_minus_one(step_over_n, power as i32)?;
    let amplify = denom.recip();
    let corrected =
        (Interval::from(1.0) + amplify) * Interval::from(finer) - amplify * Interval::from(coarser);
    if !corrected.is_bounded() {
        return Err(SiError::runtime("a tail extrapolation was not finite"));
    }
    Ok(corrected)
}

fn binomial_pow_minus_one(
    step_over_n: maryada::Interval,
    power: i32,
) -> Result<maryada::Interval, SiError> {
    use maryada::Interval;
    let mut power_term = step_over_n;
    let mut acc = Interval::from(0.0);
    let mut binom = Interval::from(1.0);
    for k in 1..=power {
        binom = binom * Interval::from((power - k + 1) as f64) / Interval::from(k as f64);
        acc = acc + binom * power_term;
        power_term = power_term * step_over_n;
    }
    if !acc.is_bounded() || acc.contains(0.0) {
        return Err(SiError::value(
            "an algebraic cover denominator is not positive",
        ));
    }
    Ok(acc)
}

/// Smallest multiple of four on which a basis of `modes` is not aliased.
///
/// Mode `k` is read through the Fourier weight at index `2k`. That bin is at
/// or past the Nyquist index `q/2` once `4k >= q`, which is the Hill
/// section's refusal. The highest stored label in a basis of `n` modes is
/// `n`, so the grid is legal only for `4n < q`. The coarse action uses `q/2`
/// nodes, and `q = 4n + 4` is the smallest multiple of four that satisfies
/// the inequality.
pub(crate) fn aliasing_order(modes: usize) -> Result<usize, SiError> {
    modes
        .checked_mul(4)
        .and_then(|n| n.checked_add(4))
        .ok_or_else(|| SiError::value("golden-rule quadrature order overflow"))
}

fn require_aliasing(modes: usize, quadrature: usize) -> Result<(), SiError> {
    let need = aliasing_order(modes)?;
    if quadrature < need {
        return Err(SiError::golden(GoldenRefusal::QuadratureBelowNyquist {
            required: need,
            found: quadrature,
        }));
    }
    Ok(())
}

struct Solved {
    rate: GoldenRuleRate,
    coefficients: [Vec<f64>; 2],
    /// Both segments at the nodes of the finer rule.
    segments: Vec<Segment>,
}

fn pad_coefficients(coeff: &[f64], from: usize, to: usize, dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; to * dim];
    let keep = from.min(to);
    for mode in 0..keep {
        for axis in 0..dim {
            out[mode * dim + axis] = coeff[mode * dim + axis];
        }
    }
    out
}

fn solve_golden<R, P>(
    pair: &mut DiabaticPair<R, P>,
    seed: &GoldenSeed,
    options: &GoldenOptions,
) -> Result<Solved, SiError>
where
    R: Pes + Send,
    P: Pes + Send,
{
    validate_options(options)?;
    let dim = pair.masses.len();
    if seed.hop.len() != dim {
        return Err(SiError::golden(GoldenRefusal::SeedLength {
            expected: dim,
            found: seed.hop.len(),
        }));
    }
    if seed.reactant.len() != dim {
        return Err(SiError::golden(GoldenRefusal::SeedLength {
            expected: dim,
            found: seed.reactant.len(),
        }));
    }
    if !seed.tau.is_finite() {
        return Err(SiError::value("the golden-rule time split is not finite"));
    }
    if !durations_usable(seed.tau, pair.period) {
        return Err(refuse_split(seed.tau, pair.period));
    }
    let map = time_map(options.basis)?;
    let fine = gauss_legendre(options.quadrature)?;
    let coarse_n = options.quadrature / 2;
    if coarse_n < 2 {
        return Err(SiError::value(
            "the golden-rule quadrature has no coarser comparison",
        ));
    }
    let coarse = gauss_legendre(coarse_n)?;
    let nvar = variable_count(dim, options.modes);
    let mut z = pack_seed(seed, options.modes, dim)?;
    let mut assembly = assemble(pair, &z, options, &map, &fine)?;
    let mut last_change = 0.0_f64;
    let mut iterations = 0usize;
    let tol_scale = options.newton_tolerance;
    loop {
        let tol = tol_scale * (1.0 + assembly.action.abs());
        let gnorm = inf_norm(&assembly.gradient);
        if gnorm <= tol && last_change.abs() <= tol {
            let partition = reactant_partition(pair, seed, tol_scale)?;
            let fluctuations = fluctuations(pair, &z, options, &map)?;
            let coarse_assembly = assemble(pair, &z, options, &map, &coarse)?;
            let d2_coarse = schur_tau(&coarse_assembly.hessian)?;
            return finish(
                pair,
                assembly,
                &fluctuations,
                &partition,
                &z,
                options,
                &OnShell {
                    coarse_action: coarse_assembly.action,
                    coarse_curvature: d2_coarse,
                    iterations,
                },
            );
        }
        if iterations >= options.max_iterations {
            return Err(stop_refused(
                &assembly.gradient,
                dim,
                nvar,
                tol,
                iterations,
                last_change,
            ));
        }
        let step = newton_step(&assembly.hessian, &assembly.gradient).map_err(|_| {
            stop_refused(&assembly.gradient, dim, nvar, tol, iterations, last_change)
        })?;
        let mut accepted = None;
        let mut scale = 1.0;
        for _ in 0..LINE_SEARCH {
            let trial_z = axpy(&z, &step, scale);
            if durations_usable(trial_z[nvar - 1], pair.period) {
                let trial = assemble(pair, &trial_z, options, &map, &fine)?;
                let trial_norm = inf_norm(&trial.gradient);
                let trial_change = (trial.action - assembly.action).abs();
                let improved = if gnorm <= tol {
                    trial_norm <= tol && trial_change < last_change.abs()
                } else {
                    trial_norm < gnorm
                };
                if assembly_finite(&trial) && improved {
                    accepted = Some((trial_z, trial));
                    break;
                }
            }
            scale *= 0.5;
        }
        let Some((trial_z, trial)) = accepted else {
            return Err(stop_refused(
                &assembly.gradient,
                dim,
                nvar,
                tol,
                iterations,
                last_change,
            ));
        };
        last_change = trial.action - assembly.action;
        z = trial_z;
        assembly = trial;
        iterations += 1;
    }
}

struct Partition {
    log_z: f64,
    hill_gap: f64,
    hill_raw: f64,
}

/// A surface with a count of its evaluations.
struct Counted<'a, P> {
    pes: &'a mut P,
    calls: &'a mut SurfaceCalls,
}

impl<P: Pes> Pes for Counted<'_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.calls.count(self.pes, n_geom, deriv >= 2);
        self.pes.evaluate(xs, n_geom, n_dof, deriv)
    }
}

/// Minimum of the reactant surface near `start`, and the surface there.
fn reactant_minimum<R, P>(
    pair: &mut DiabaticPair<R, P>,
    start: &[f64],
    tolerance: f64,
    calls: &mut SurfaceCalls,
) -> Result<(Vec<f64>, SurfaceBatch), SiError>
where
    R: Pes + Send,
    P: Pes,
{
    let mut surface = Counted {
        pes: &mut pair.reactant,
        calls,
    };
    let report = crate::cartesian::canonical_minimum(&mut surface, start, tolerance)?;
    if out_of_bound(report.grad_norm, tolerance) {
        return Err(SiError::gamma2(Gamma2Refusal::ReactantOptimization {
            gradient: report.grad_norm,
            tolerance,
        }));
    }
    let coords = report.coords.to_vec();
    let dim = pair.masses.len();
    let got = surface_batch(&mut surface, &coords, 1, dim)?;
    let norm = exact_dot_f64(&got.gradient, &got.gradient).sqrt();
    if out_of_bound(norm, tolerance) {
        return Err(SiError::gamma2(Gamma2Refusal::ReactantOptimization {
            gradient: norm,
            tolerance,
        }));
    }
    Ok((coords, got))
}

fn reactant_partition<R, P>(
    pair: &mut DiabaticPair<R, P>,
    seed: &GoldenSeed,
    tolerance: f64,
) -> Result<Partition, SiError>
where
    R: Pes + Send,
    P: Pes,
{
    let dim = pair.masses.len();
    let mut calls = SurfaceCalls::default();
    let (_, got) = reactant_minimum(pair, &seed.reactant, tolerance, &mut calls)?;
    let hess = &got.hessian;
    let mut weight = vec![0.0; dim * dim];
    for a in 0..dim {
        for b in 0..dim {
            weight[a * dim + b] =
                hess[a * dim + b] / (pair.masses[a].sqrt() * pair.masses[b].sqrt());
        }
    }
    let (evals, _) = crate::linalg::eigh(&weight, dim)?;
    let lowest = evals.first().copied().ok_or_else(|| {
        SiError::gamma2(Gamma2Refusal::ReactantNotMinimum {
            curvature_upper: 0.0,
        })
    })?;
    if lowest.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(SiError::gamma2(Gamma2Refusal::ReactantNotMinimum {
            curvature_upper: lowest,
        }));
    }
    let mut samples = vec![0.0; HILL_GRID * dim * dim];
    for point in 0..HILL_GRID {
        samples[point * dim * dim..(point + 1) * dim * dim].copy_from_slice(&weight);
    }
    let (raw, gap) = hill_pair(&samples, dim, pair.period)?;
    let v_min = got.energy[0];
    if !v_min.is_finite() {
        return Err(SiError::runtime("the reactant minimum is not finite"));
    }
    Ok(Partition {
        log_z: -pair.period * v_min / pair.hbar + raw,
        hill_gap: gap,
        hill_raw: raw,
    })
}

struct Fluctuations {
    log_c0: f64,
    sign_c0: f64,
    log_c1: f64,
    sign_c1: f64,
    log_endpoint: f64,
    sign_endpoint: f64,
    mono_bar: [f64; 2],
    segment_hill: [f64; 2],
    hill_gap: [f64; 2],
}

fn fluctuations<R, P>(
    pair: &mut DiabaticPair<R, P>,
    z: &[f64],
    options: &GoldenOptions,
    map: &TimeMap,
) -> Result<Fluctuations, SiError>
where
    R: Pes,
    P: Pes,
{
    let dim = pair.masses.len();
    let tau0 = z[variable_count(dim, options.modes) - 1];
    let tau1 = pair.period - tau0;
    let c0 = segment_coefficients(z, 0, dim, options.modes);
    let c1 = segment_coefficients(z, 1, dim, options.modes);
    let hop = &z[..dim];
    let (blocks0, hill0, gap0) = one_segment(
        &mut pair.reactant,
        hop,
        c0,
        tau0,
        &pair.masses,
        options,
        map,
    )?;
    let (blocks1, hill1, gap1) =
        one_segment(&mut pair.product, hop, c1, tau1, &pair.masses, options, map)?;
    let (log_endpoint, sign_endpoint) = endpoint_det(&blocks0, &blocks1, dim)?;
    Ok(Fluctuations {
        log_c0: blocks0.log_c,
        sign_c0: blocks0.sign_c,
        log_c1: blocks1.log_c,
        sign_c1: blocks1.sign_c,
        log_endpoint,
        sign_endpoint,
        mono_bar: [blocks0.bar, blocks1.bar],
        segment_hill: [hill0, hill1],
        hill_gap: [gap0, gap1],
    })
}

struct ActionBlocks {
    h_ii: Vec<f64>,
    h_if: Vec<f64>,
    h_ff: Vec<f64>,
    log_c: f64,
    sign_c: f64,
    bar: f64,
}

fn one_segment<P: Pes>(
    pes: &mut P,
    hop: &[f64],
    coeff: &[f64],
    duration: f64,
    masses: &[f64],
    options: &GoldenOptions,
    map: &TimeMap,
) -> Result<(ActionBlocks, f64, f64), SiError> {
    let dim = masses.len();
    let modes = options.modes;
    let orbit = |u: f64| bounce_point(hop, coeff, u, duration, modes, map);
    let omega_max = peak_frequency(pes, &orbit, masses, duration)?;
    let mut wrapped = HessianProduct { pes };
    let mono = segment_monodromy(
        &orbit,
        masses,
        duration,
        omega_max,
        &mut wrapped,
        options.monodromy_tolerance,
    )?;
    let blocks = action_blocks(&mono, masses)?;
    let samples = curvature_samples(wrapped.pes, &orbit, masses, duration)?;
    let (raw, gap) = hill_pair(&samples, dim, duration.abs())?;
    Ok((blocks, raw, gap))
}

struct OnShell {
    coarse_action: f64,
    coarse_curvature: f64,
    iterations: usize,
}

fn finish<R, P>(
    pair: &mut DiabaticPair<R, P>,
    assembly: Assembly,
    fluctuations: &Fluctuations,
    partition: &Partition,
    z: &[f64],
    options: &GoldenOptions,
    on_shell: &OnShell,
) -> Result<Solved, SiError> {
    let delta = resolved_delta(pair, &z[..pair.masses.len()])?;
    if delta == 0.0 {
        return Err(SiError::golden(GoldenRefusal::VanishingCoupling));
    }
    let d2 = schur_tau(&assembly.hessian)?;
    let d2_coarse = on_shell.coarse_curvature;
    if !(d2 < 0.0 && d2_coarse < 0.0 && d2.is_finite() && d2_coarse.is_finite()) {
        return Err(SiError::golden(GoldenRefusal::NonMaximumCurvature {
            curvature: d2,
        }));
    }
    let log_van = exact_sum_f64(&[
        fluctuations.log_c0,
        fluctuations.log_c1,
        -fluctuations.log_endpoint,
    ]);
    let sign_van = fluctuations.sign_c0 * fluctuations.sign_c1 * fluctuations.sign_endpoint;
    if !(log_van.is_finite() && sign_van > 0.0) {
        return Err(SiError::runtime("the golden-rule prefactor is not real"));
    }
    let log_argument = log_van - rgsafemath_core::ln_certified(-d2);
    let hbar = pair.hbar;
    let log_rate = exact_sum_f64(&[
        0.5 * rgsafemath_core::ln_certified(2.0 * PI * hbar),
        2.0 * rgsafemath_core::ln_certified(delta.abs() / hbar),
        0.5 * log_argument,
        -assembly.action / hbar,
        -partition.log_z,
    ]);
    let rate = rgsafemath_core::exp_certified(log_rate);
    if !(log_rate.is_finite() && rate.is_finite()) {
        return Err(SiError::runtime("the golden-rule rate overflowed"));
    }
    let van = sign_van * rgsafemath_core::exp_certified(log_van);
    let curvature_gap = 0.5 * (d2 - d2_coarse).abs() / d2.abs();
    // Each monodromy bar is already half a Neville gap of ln|det B|.
    // C_n and the endpoint determinant both move with those blocks, so the
    // two half-gaps are added twice and the factor in front of the sum is 1/2.
    let mono = 0.5
        * (fluctuations.mono_bar[0]
            + fluctuations.mono_bar[1]
            + fluctuations.mono_bar[0]
            + fluctuations.mono_bar[1]);
    let newton = newton_action(&assembly.hessian, &assembly.gradient)? / hbar;
    let contributions = BarParts {
        action: (assembly.action - on_shell.coarse_action).abs() / hbar,
        curvature: curvature_gap,
        monodromy: mono,
        reactant_hill: partition.hill_gap,
        segment_hill_0: fluctuations.hill_gap[0],
        segment_hill_1: fluctuations.hill_gap[1],
        newton,
        mode_gap: 0.0,
    };
    let bar = contributions.rate_bar(rate)?;
    let dim = pair.masses.len();
    let ncoeff = options.modes * dim;
    let start0 = dim;
    let start1 = dim + ncoeff;
    Ok(Solved {
        rate: GoldenRuleRate {
            rate,
            bar,
            log_rate,
            action: assembly.action,
            tau: z[z.len() - 1],
            hop: z[..dim].to_vec(),
            log_partition: partition.log_z,
            tau_curvature: d2,
            van_vleck: van,
            reactant_hill: partition.hill_raw,
            segment_hill: fluctuations.segment_hill,
            iterations: on_shell.iterations,
            calls: None,
            contributions,
        },
        coefficients: [
            z[start0..start0 + ncoeff].to_vec(),
            z[start1..start1 + ncoeff].to_vec(),
        ],
        segments: assembly.segments,
    })
}

fn newton_action(hessian: &[f64], gradient: &[f64]) -> Result<f64, SiError> {
    let step = newton_step(hessian, gradient)?;
    let quad = exact_dot_f64(gradient, &step);
    if !quad.is_finite() {
        return Err(SiError::runtime(
            "the golden-rule Newton residual is not finite",
        ));
    }
    Ok(quad.abs())
}

fn newton_step(hessian: &[f64], gradient: &[f64]) -> Result<Vec<f64>, SiError> {
    let n = gradient.len();
    let mut matrix = hessian.to_vec();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (matrix[i * n + j] + matrix[j * n + i]);
            matrix[i * n + j] = avg;
            matrix[j * n + i] = avg;
        }
    }
    let rhs: Vec<f64> = gradient.iter().map(|v| -v).collect();
    crate::linalg::solve(&matrix, n, &rhs)
}

fn schur_tau(hessian: &[f64]) -> Result<f64, SiError> {
    let nvar = (hessian.len() as f64).sqrt() as usize;
    if nvar < 2 || nvar * nvar != hessian.len() {
        return Err(SiError::value("golden-rule Hessian shape"));
    }
    let n = nvar - 1;
    let mut block = vec![0.0; n * n];
    let mut column = vec![0.0; n];
    for i in 0..n {
        column[i] = hessian[i * nvar + n];
        for j in 0..n {
            block[i * n + j] = hessian[i * nvar + j];
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (block[i * n + j] + block[j * n + i]);
            block[i * n + j] = avg;
            block[j * n + i] = avg;
        }
    }
    let solved = crate::linalg::solve(&block, n, &column)
        .map_err(|_| SiError::runtime("the golden-rule spectral Hessian is singular"))?;
    let quad = exact_dot_f64(&column, &solved);
    let reduced = hessian[n * nvar + n] - quad;
    if !reduced.is_finite() {
        return Err(SiError::runtime(
            "the golden-rule time curvature is not finite",
        ));
    }
    Ok(reduced)
}

struct Assembly {
    action: f64,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
    /// The reactant and the product segment.
    segments: Vec<Segment>,
}

/// Path of a segment and its surface at the nodes of a rule, one row per node.
struct Segment {
    xs: Vec<f64>,
    /// Derivative of the path by `φ`.
    slopes: Vec<f64>,
    values: SurfaceBatch,
}

fn assembly_finite(assembly: &Assembly) -> bool {
    assembly.action.is_finite()
        && assembly.gradient.iter().all(|v| v.is_finite())
        && assembly.hessian.iter().all(|v| v.is_finite())
}

struct QuadAccum {
    action: Vec<f64>,
    grad_tau: Vec<f64>,
    hess_tau_tau: Vec<f64>,
    grad_hop: Vec<Vec<f64>>,
    hess_hop_tau: Vec<Vec<f64>>,
    hess_hop_hop: Vec<Vec<f64>>,
}

impl QuadAccum {
    fn new(dim: usize, cap: usize) -> Self {
        Self {
            action: Vec::with_capacity(cap),
            grad_tau: Vec::with_capacity(cap),
            hess_tau_tau: Vec::with_capacity(cap),
            grad_hop: (0..dim).map(|_| Vec::with_capacity(cap)).collect(),
            hess_hop_tau: (0..dim).map(|_| Vec::with_capacity(cap)).collect(),
            hess_hop_hop: (0..dim * dim).map(|_| Vec::with_capacity(cap)).collect(),
        }
    }
}

fn assemble<R, P>(
    pair: &mut DiabaticPair<R, P>,
    z: &[f64],
    options: &GoldenOptions,
    map: &TimeMap,
    quad: &Quad,
) -> Result<Assembly, SiError>
where
    R: Pes,
    P: Pes,
{
    let dim = pair.masses.len();
    let nvar = variable_count(dim, options.modes);
    let tau = z[nvar - 1];
    let tau1 = pair.period - tau;
    if !durations_usable(tau, pair.period) {
        return Err(refuse_split(tau, pair.period));
    }
    let mut assembly = Assembly {
        action: 0.0,
        gradient: vec![0.0; nvar],
        hessian: vec![0.0; nvar * nvar],
        segments: Vec::with_capacity(2),
    };
    let mut accum = QuadAccum::new(dim, 2 * quad.phi.len());
    add_segment(
        &mut pair.reactant,
        &SegmentSpec {
            hop: &z[..dim],
            coeff: segment_coefficients(z, 0, dim, options.modes),
            duration: tau,
            tau_sign: 1.0,
            segment: 0,
            masses: &pair.masses,
            modes: options.modes,
            map,
            quad,
        },
        &mut assembly,
        &mut accum,
    )?;
    add_segment(
        &mut pair.product,
        &SegmentSpec {
            hop: &z[..dim],
            coeff: segment_coefficients(z, 1, dim, options.modes),
            duration: tau1,
            tau_sign: -1.0,
            segment: 1,
            masses: &pair.masses,
            modes: options.modes,
            map,
            quad,
        },
        &mut assembly,
        &mut accum,
    )?;
    let tau_at = nvar - 1;
    assembly.action = exact_sum_f64(&accum.action);
    assembly.gradient[tau_at] = exact_sum_f64(&accum.grad_tau);
    assembly.hessian[tau_at * nvar + tau_at] = exact_sum_f64(&accum.hess_tau_tau);
    for axis in 0..dim {
        assembly.gradient[axis] = exact_sum_f64(&accum.grad_hop[axis]);
        let ht = exact_sum_f64(&accum.hess_hop_tau[axis]);
        assembly.hessian[axis * nvar + tau_at] = ht;
        assembly.hessian[tau_at * nvar + axis] = ht;
        for other in 0..dim {
            assembly.hessian[axis * nvar + other] =
                exact_sum_f64(&accum.hess_hop_hop[axis * dim + other]);
        }
    }
    if !assembly_finite(&assembly) {
        return Err(SiError::runtime(
            "the golden-rule action left the finite range",
        ));
    }
    Ok(assembly)
}

struct SegmentSpec<'a> {
    hop: &'a [f64],
    coeff: &'a [f64],
    duration: f64,
    tau_sign: f64,
    segment: usize,
    masses: &'a [f64],
    modes: usize,
    map: &'a TimeMap,
    quad: &'a Quad,
}

fn add_segment<P: Pes>(
    pes: &mut P,
    spec: &SegmentSpec<'_>,
    assembly: &mut Assembly,
    accum: &mut QuadAccum,
) -> Result<(), SiError> {
    let hop = spec.hop;
    let coeff = spec.coeff;
    let duration = spec.duration;
    let tau_sign = spec.tau_sign;
    let segment = spec.segment;
    let masses = spec.masses;
    let modes = spec.modes;
    let map = spec.map;
    let quad = spec.quad;
    let dim = masses.len();
    let nvar = assembly.gradient.len();
    let n_node = quad.phi.len();
    let mut xs = vec![0.0; n_node * dim];
    let mut slopes = vec![0.0; n_node * dim];
    let mut psi = vec![0.0; n_node * modes];
    let mut dpsi = vec![0.0; n_node * modes];
    let mut ds = vec![0.0; n_node];
    let mut coeff_by_axis = vec![vec![0.0; modes]; dim];
    for mode in 0..modes {
        for axis in 0..dim {
            coeff_by_axis[axis][mode] = coeff[mode * dim + axis];
        }
    }
    for node in 0..n_node {
        let (_, ds_dphi) = forward(map, quad.phi[node])?;
        ds[node] = ds_dphi;
        let row_start = node * modes;
        for mode in 0..modes {
            let angle = (mode as f64 + 0.5) * PI * quad.phi[node];
            psi[row_start + mode] = rgsafemath_core::sin_certified(angle);
            dpsi[row_start + mode] =
                (mode as f64 + 0.5) * PI * rgsafemath_core::cos_certified(angle);
        }
        let psi_row = &psi[row_start..row_start + modes];
        let dpsi_row = &dpsi[row_start..row_start + modes];
        for axis in 0..dim {
            xs[node * dim + axis] = hop[axis] + exact_dot_f64(&coeff_by_axis[axis], psi_row);
            slopes[node * dim + axis] = exact_dot_f64(&coeff_by_axis[axis], dpsi_row);
        }
    }
    let got = surface_batch(pes, &xs, n_node, dim)?;
    let grad = &got.gradient;
    let hess = &got.hessian;
    let tau_at = nvar - 1;
    let mut grad_coeff_terms: Vec<Vec<f64>> = (0..modes * dim)
        .map(|_| Vec::with_capacity(n_node))
        .collect();
    let mut hess_coeff_tau_terms: Vec<Vec<f64>> = (0..modes * dim)
        .map(|_| Vec::with_capacity(n_node))
        .collect();
    let mut slope_sq = vec![0.0; dim];
    for node in 0..n_node {
        let weight = quad.weight[node];
        let ds_dphi = ds[node];
        let energy = got.energy[node];
        for axis in 0..dim {
            let slope = slopes[node * dim + axis];
            slope_sq[axis] = slope * slope;
        }
        let m_slope2 = exact_dot_f64(masses, &slope_sq);
        let kinetic = 2.0 * m_slope2 / (duration * ds_dphi);
        let kinetic_tau = -2.0 * m_slope2 / (duration * duration * ds_dphi);
        let kinetic_tau2 = 4.0 * m_slope2 / (duration * duration * duration * ds_dphi);
        accum
            .action
            .push(weight * (kinetic + duration * energy * ds_dphi));
        accum
            .grad_tau
            .push(weight * (kinetic_tau + energy * ds_dphi) * tau_sign);
        accum.hess_tau_tau.push(weight * kinetic_tau2);
        for axis in 0..dim {
            let force = grad[node * dim + axis];
            accum.grad_hop[axis].push(weight * duration * force * ds_dphi);
            accum.hess_hop_tau[axis].push(weight * force * ds_dphi * tau_sign);
            for other in 0..dim {
                let curvature = hess[(node * dim + axis) * dim + other];
                accum.hess_hop_hop[axis * dim + other]
                    .push(weight * duration * curvature * ds_dphi);
            }
            for mode in 0..modes {
                let slot = mode * dim + axis;
                let ic = coeff_index(segment, mode, axis, dim, modes);
                let basis = psi[node * modes + mode];
                let derivative = dpsi[node * modes + mode];
                let slope = slopes[node * dim + axis];
                let mass = masses[axis];
                grad_coeff_terms[slot].push(
                    weight
                        * (4.0 * mass * slope * derivative / (duration * ds_dphi)
                            + duration * force * basis * ds_dphi),
                );
                hess_coeff_tau_terms[slot].push(
                    weight
                        * (-4.0 * mass * slope * derivative / (duration * duration * ds_dphi)
                            + force * basis * ds_dphi)
                        * tau_sign,
                );
                for other in 0..dim {
                    let cross = weight
                        * duration
                        * hess[(node * dim + axis) * dim + other]
                        * basis
                        * ds_dphi;
                    let io = other;
                    assembly.hessian[ic * nvar + io] += cross;
                    if io != ic {
                        assembly.hessian[io * nvar + ic] += cross;
                    }
                }
                for other_mode in 0..modes {
                    for other in 0..dim {
                        let jc = coeff_index(segment, other_mode, other, dim, modes);
                        let mut second = weight
                            * duration
                            * hess[(node * dim + axis) * dim + other]
                            * basis
                            * psi[node * modes + other_mode]
                            * ds_dphi;
                        if axis == other {
                            second +=
                                weight * 4.0 * mass * derivative * dpsi[node * modes + other_mode]
                                    / (duration * ds_dphi);
                        }
                        assembly.hessian[ic * nvar + jc] += second;
                    }
                }
            }
        }
    }
    for mode in 0..modes {
        for axis in 0..dim {
            let slot = mode * dim + axis;
            let ic = coeff_index(segment, mode, axis, dim, modes);
            assembly.gradient[ic] = exact_sum_f64(&grad_coeff_terms[slot]);
            let mixed = exact_sum_f64(&hess_coeff_tau_terms[slot]);
            assembly.hessian[ic * nvar + tau_at] = mixed;
            assembly.hessian[tau_at * nvar + ic] = mixed;
        }
    }
    assembly.segments.push(Segment {
        xs,
        slopes,
        values: got,
    });
    Ok(())
}

struct SurfaceBatch {
    energy: Vec<f64>,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
}

fn surface_batch<P: Pes>(
    pes: &mut P,
    xs: &[f64],
    n_geom: usize,
    dim: usize,
) -> Result<SurfaceBatch, SiError> {
    let got = pes.evaluate(xs, n_geom, dim, 2);
    let gradient = match got.gradient {
        Some(gradient) if gradient.len() == n_geom * dim => gradient,
        _ => {
            return Err(SiError::runtime(
                "a diabatic surface did not return a gradient",
            ))
        }
    };
    let hessian = match got.hessian {
        Some(hessian) if hessian.len() == n_geom * dim * dim => hessian,
        _ => {
            return Err(SiError::runtime(
                "a diabatic surface did not return a hessian",
            ))
        }
    };
    if got.energy.len() != n_geom || got.energy.iter().any(|v| !v.is_finite()) {
        return Err(SiError::runtime("a diabatic energy is not finite"));
    }
    Ok(SurfaceBatch {
        energy: got.energy,
        gradient,
        hessian,
    })
}

struct HessianProduct<'a, P> {
    pes: &'a mut P,
}

impl<P: Pes> Pes for HessianProduct<'_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.pes.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let dim = x.len();
        if v.len() != dim {
            return Err(SiError::value("directional product length"));
        }
        let got = surface_batch(self.pes, x, 1, dim)?;
        let hess = &got.hessian;
        let mut hv = vec![0.0; dim];
        for row in 0..dim {
            hv[row] = exact_dot_f64(&hess[row * dim..(row + 1) * dim], v);
        }
        let mut scale = 0.0_f64;
        for value in hess {
            if !value.is_finite() {
                scale = value.abs();
                break;
            }
            let magnitude = value.abs();
            if magnitude > scale {
                scale = magnitude;
            }
        }
        Ok(DirectionalProduct::quadratic(hv, (dim * dim) as u64, scale))
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.pes.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.pes.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
        self.pes.rigid_symmetry(x, masses)
    }
}

fn action_blocks(mono: &SegmentMonodromy, masses: &[f64]) -> Result<ActionBlocks, SiError> {
    let n = masses.len();
    let binv = mat_inv(&mono.b, n)?;
    let binv_a = mat_mul(&binv, &mono.a, n);
    let d_binv = mat_mul(&mono.d, &binv, n);
    let h_ii = mass_scale(&binv_a, masses);
    let mut neg = binv;
    for value in &mut neg {
        *value = -*value;
    }
    let h_if = mass_scale(&neg, masses);
    let h_ff = mass_scale(&d_binv, masses);
    let mut van = h_if.clone();
    for value in &mut van {
        *value = -*value;
    }
    let (log_c, sign_c) = signed_log_abs_det(&van, n)?;
    if !(log_c.is_finite() && sign_c != 0.0) {
        return Err(SiError::runtime("a van Vleck determinant is not finite"));
    }
    Ok(ActionBlocks {
        h_ii,
        h_if,
        h_ff,
        log_c,
        sign_c,
        bar: mono.bar,
    })
}

fn endpoint_det(
    left: &ActionBlocks,
    right: &ActionBlocks,
    n: usize,
) -> Result<(f64, f64), SiError> {
    let m = 2 * n;
    let mut matrix = vec![0.0; m * m];
    add_block(&mut matrix, m, &left.h_ii, n, 0, 0);
    add_block(&mut matrix, m, &right.h_ff, n, 0, 0);
    add_block(&mut matrix, m, &left.h_ff, n, n, n);
    add_block(&mut matrix, m, &right.h_ii, n, n, n);
    add_block(&mut matrix, m, &left.h_if, n, 0, n);
    add_block_transpose(&mut matrix, m, &right.h_if, n, 0, n);
    add_block_transpose(&mut matrix, m, &left.h_if, n, n, 0);
    add_block(&mut matrix, m, &right.h_if, n, n, 0);
    for i in 0..m {
        for j in (i + 1)..m {
            let avg = 0.5 * (matrix[i * m + j] + matrix[j * m + i]);
            matrix[i * m + j] = avg;
            matrix[j * m + i] = avg;
        }
    }
    let (ln_abs, sign) = signed_log_abs_det(&matrix, m)?;
    if !(ln_abs.is_finite() && sign != 0.0) {
        return Err(SiError::runtime(
            "the golden-rule endpoint determinant is not finite",
        ));
    }
    Ok((ln_abs, sign))
}

fn add_block(dest: &mut [f64], m: usize, src: &[f64], n: usize, row: usize, col: usize) {
    for i in 0..n {
        for j in 0..n {
            dest[(row + i) * m + col + j] += src[i * n + j];
        }
    }
}

fn add_block_transpose(dest: &mut [f64], m: usize, src: &[f64], n: usize, row: usize, col: usize) {
    for i in 0..n {
        for j in 0..n {
            dest[(row + i) * m + col + j] += src[j * n + i];
        }
    }
}

fn mat_mul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    let mut b_col = vec![0.0; n];
    for j in 0..n {
        for k in 0..n {
            b_col[k] = b[k * n + j];
        }
        for i in 0..n {
            c[i * n + j] = exact_dot_f64(&a[i * n..(i + 1) * n], &b_col);
        }
    }
    c
}

fn mat_inv(a: &[f64], n: usize) -> Result<Vec<f64>, SiError> {
    let mut inv = vec![0.0; n * n];
    for col in 0..n {
        let mut rhs = vec![0.0; n];
        rhs[col] = 1.0;
        let solved = crate::linalg::solve(a, n, &rhs)
            .map_err(|_| SiError::runtime("a segment monodromy block is singular"))?;
        for row in 0..n {
            inv[row * n + col] = solved[row];
        }
    }
    Ok(inv)
}

fn mass_scale(q: &[f64], masses: &[f64]) -> Vec<f64> {
    let n = masses.len();
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = masses[i].sqrt() * q[i * n + j] * masses[j].sqrt();
        }
    }
    out
}

fn peak_frequency<P: Pes>(
    pes: &mut P,
    orbit: &impl Fn(f64) -> Vec<f64>,
    masses: &[f64],
    duration: f64,
) -> Result<f64, SiError> {
    let dim = masses.len();
    let samples = 8usize;
    let mut peak = 0.0_f64;
    for i in 0..=samples {
        let u = duration * i as f64 / samples as f64;
        let x = orbit(u);
        if x.len() != dim || x.iter().any(|v| !v.is_finite()) {
            return Err(SiError::runtime("a segment orbit is not finite"));
        }
        let got = surface_batch(pes, &x, 1, dim)?;
        let hess = &got.hessian;
        let mut weight = vec![0.0; dim * dim];
        for a in 0..dim {
            for b in 0..dim {
                weight[a * dim + b] = hess[a * dim + b] / (masses[a].sqrt() * masses[b].sqrt());
            }
        }
        let (evals, _) = crate::linalg::eigh(&weight, dim)?;
        for value in evals {
            if !value.is_finite() {
                peak = value.abs();
                break;
            }
            let magnitude = value.abs();
            if magnitude > peak {
                peak = magnitude;
            }
        }
    }
    if !peak.is_finite() {
        return Err(SiError::runtime("a segment curvature is not finite"));
    }
    Ok(peak.sqrt())
}

fn curvature_samples<P: Pes>(
    pes: &mut P,
    orbit: &impl Fn(f64) -> Vec<f64>,
    masses: &[f64],
    duration: f64,
) -> Result<Vec<f64>, SiError> {
    let dim = masses.len();
    let mut samples = vec![0.0; HILL_GRID * dim * dim];
    for point in 0..HILL_GRID {
        let u = duration * point as f64 / HILL_GRID as f64;
        let x = orbit(u);
        if x.len() != dim || x.iter().any(|v| !v.is_finite()) {
            return Err(SiError::runtime("a segment orbit is not finite"));
        }
        let got = surface_batch(pes, &x, 1, dim)?;
        let hess = &got.hessian;
        for a in 0..dim {
            for b in 0..dim {
                samples[(point * dim + a) * dim + b] =
                    hess[a * dim + b] / (masses[a].sqrt() * masses[b].sqrt());
            }
        }
    }
    Ok(samples)
}

fn hill_pair(samples: &[f64], dim: usize, beta: f64) -> Result<(f64, f64), SiError> {
    if !(beta > 0.0 && beta.is_finite()) {
        return Err(SiError::value("a Hill period must be positive"));
    }
    let low = crate::hill::hill_log_ratio_with_index::<0>(
        samples,
        HILL_GRID,
        dim,
        beta,
        0,
        Some(HILL_MODES_LO),
        false,
    )?;
    let high = crate::hill::hill_log_ratio_with_index::<0>(
        samples,
        HILL_GRID,
        dim,
        beta,
        0,
        Some(HILL_MODES_HI),
        false,
    )?;
    let gap = (low.raw - high.raw).abs();
    if !high.raw.is_finite() || !gap.is_finite() {
        return Err(SiError::runtime("a Hill determinant is not finite"));
    }
    Ok((high.raw, gap))
}

fn bounce_point(
    hop: &[f64],
    coeff: &[f64],
    u: f64,
    duration: f64,
    modes: usize,
    map: &TimeMap,
) -> Vec<f64> {
    let dim = hop.len();
    let sigma = u / duration;
    let folded = 1.0 - (2.0 * sigma - 1.0).abs();
    let phi = match inverse(map, folded) {
        Ok(phi) => phi,
        Err(_) => return vec![f64::NAN; dim],
    };
    let basis: Vec<f64> = (0..modes)
        .map(|mode| rgsafemath_core::sin_certified((mode as f64 + 0.5) * PI * phi))
        .collect();
    let mut x = hop.to_vec();
    let mut axis_coeff = vec![0.0; modes];
    for axis in 0..dim {
        for mode in 0..modes {
            axis_coeff[mode] = coeff[mode * dim + axis];
        }
        x[axis] += exact_dot_f64(&axis_coeff, &basis);
    }
    x
}

#[derive(Clone, Copy)]
enum TimeMap {
    Cosine,
    Chirp { h: f64, sinh_h: f64 },
}

fn time_map(basis: SegmentBasis) -> Result<TimeMap, SiError> {
    match basis {
        SegmentBasis::Cosine => Ok(TimeMap::Cosine),
        SegmentBasis::Chirped { sigma } => {
            if !(sigma > 0.0 && sigma.is_finite()) {
                return Err(SiError::value("the chirp width must be positive"));
            }
            let h = 1.0 / sigma;
            let sinh_h = rgsafemath_core::sinh_certified(h);
            if !(sinh_h > 0.0 && sinh_h.is_finite()) {
                return Err(SiError::value("the chirp width overflows the spectral map"));
            }
            Ok(TimeMap::Chirp { h, sinh_h })
        }
        SegmentBasis::Lobatto { .. } => Err(SiError::value(
            "the Lobatto basis does not use a folded sine time map",
        )),
    }
}

fn forward(map: &TimeMap, phi: f64) -> Result<(f64, f64), SiError> {
    match *map {
        TimeMap::Cosine => Ok((phi, 1.0)),
        TimeMap::Chirp { h, sinh_h } => {
            let arg = phi * sinh_h;
            let s = rgsafemath_core::asinh_certified(arg) / h;
            let ds = sinh_h / (h * (1.0 + arg * arg).sqrt());
            if !(s.is_finite() && ds.is_finite() && ds > 0.0) {
                return Err(SiError::value("the chirp map is not finite"));
            }
            Ok((s, ds))
        }
    }
}

fn inverse(map: &TimeMap, s: f64) -> Result<f64, SiError> {
    match *map {
        TimeMap::Cosine => Ok(s),
        TimeMap::Chirp { h, sinh_h } => {
            let phi = rgsafemath_core::sinh_certified(h * s) / sinh_h;
            if !phi.is_finite() {
                return Err(SiError::value("the chirp inverse is not finite"));
            }
            Ok(phi)
        }
    }
}

pub(crate) struct Quad {
    pub(crate) phi: Vec<f64>,
    pub(crate) weight: Vec<f64>,
}

pub(crate) fn gauss_legendre(n: usize) -> Result<Quad, SiError> {
    if n < 2 {
        return Err(SiError::value("golden-rule quadrature order"));
    }
    let rule = gauss_legendre_rule(n)?;
    let mut phi = Vec::with_capacity(n);
    let mut weight = Vec::with_capacity(n);
    for (x, w) in rule.nodes.into_iter().zip(rule.weights) {
        phi.push(0.5 * (x + 1.0));
        weight.push(0.5 * w);
    }
    Ok(Quad { phi, weight })
}

fn pack_seed(seed: &GoldenSeed, modes: usize, dim: usize) -> Result<Vec<f64>, SiError> {
    let nvar = variable_count(dim, modes);
    let mut z = vec![0.0; nvar];
    z[..dim].copy_from_slice(&seed.hop);
    for (segment, coeff) in seed.coefficients.iter().enumerate() {
        if coeff.len() != modes * dim {
            return Err(SiError::golden(GoldenRefusal::SeedLength {
                expected: modes * dim,
                found: coeff.len(),
            }));
        }
        let start = dim + segment * modes * dim;
        z[start..start + modes * dim].copy_from_slice(coeff);
    }
    z[nvar - 1] = seed.tau;
    Ok(z)
}

fn segment_coefficients(z: &[f64], segment: usize, dim: usize, modes: usize) -> &[f64] {
    let start = dim + segment * modes * dim;
    &z[start..start + modes * dim]
}

fn variable_count(dim: usize, modes: usize) -> usize {
    dim + 2 * modes * dim + 1
}

fn coeff_index(segment: usize, mode: usize, axis: usize, dim: usize, modes: usize) -> usize {
    dim + (segment * modes + mode) * dim + axis
}

fn durations_usable(tau: f64, period: f64) -> bool {
    let other = period - tau;
    tau.is_finite() && other.is_finite() && tau != 0.0 && other != 0.0
}

fn axpy(z: &[f64], step: &[f64], scale: f64) -> Vec<f64> {
    z.iter()
        .zip(step)
        .map(|(value, direction)| value + scale * direction)
        .collect()
}

fn out_of_bound(value: f64, limit: f64) -> bool {
    !matches!(
        value.partial_cmp(&limit),
        Some(std::cmp::Ordering::Less) | Some(std::cmp::Ordering::Equal)
    )
}

fn inf_norm(values: &[f64]) -> f64 {
    let mut peak = 0.0;
    for value in values {
        if !value.is_finite() {
            return *value;
        }
        let magnitude = value.abs();
        if magnitude > peak {
            peak = magnitude;
        }
    }
    peak
}

fn stop_refused(
    gradient: &[f64],
    dim: usize,
    nvar: usize,
    tol: f64,
    iterations: usize,
    last_change: f64,
) -> SiError {
    let hop = inf_norm(&gradient[..dim]);
    let coeff = inf_norm(&gradient[dim..nvar - 1]);
    let tau = gradient[nvar - 1].abs();
    if !hop.is_finite() || !coeff.is_finite() {
        let residual = if !hop.is_finite() { hop } else { coeff };
        return SiError::golden(GoldenRefusal::HoppingPoint {
            residual,
            tolerance: tol,
            iterations,
        });
    }
    if hop > tol || coeff > tol {
        let residual = if hop >= coeff { hop } else { coeff };
        SiError::golden(GoldenRefusal::HoppingPoint {
            residual,
            tolerance: tol,
            iterations,
        })
    } else if !tau.is_finite() || tau > tol {
        SiError::golden(GoldenRefusal::StationaryTau {
            residual: tau,
            tolerance: tol,
            iterations,
        })
    } else {
        SiError::golden(GoldenRefusal::ActionChange {
            change: last_change.abs(),
            tolerance: tol,
            iterations,
        })
    }
}

fn refuse_split(tau: f64, period: f64) -> SiError {
    SiError::golden(GoldenRefusal::DegenerateSplit { tau, period })
}

fn validate_options(options: &GoldenOptions) -> Result<(), SiError> {
    match options.basis {
        SegmentBasis::Lobatto { elements, degree } => {
            if elements < 1 {
                return Err(SiError::value(
                    "the Lobatto basis needs at least one element per panel",
                ));
            }
            if degree < 2 {
                return Err(SiError::value(
                    "the Lobatto basis needs polynomial degree at least 2",
                ));
            }
            let min_quad = degree
                .checked_add(1)
                .ok_or_else(|| SiError::value("Lobatto quadrature order overflow"))?;
            let _ = degree
                .checked_add(2)
                .ok_or_else(|| SiError::value("Lobatto polynomial degree overflow"))?;
            if options.quadrature < min_quad {
                return Err(SiError::value(
                    "golden-rule Lobatto quadrature order is too small for the degree",
                ));
            }
        }
        SegmentBasis::Cosine | SegmentBasis::Chirped { .. } => {
            if options.modes < 2 || options.quadrature < 4 {
                return Err(SiError::value("golden-rule discretisation is too small"));
            }
        }
    }
    if !(options.newton_tolerance.is_finite() && options.newton_tolerance > 0.0) {
        return Err(SiError::golden(GoldenRefusal::NewtonTolerance));
    }
    if !(options.monodromy_tolerance.is_finite() && options.monodromy_tolerance > 0.0) {
        return Err(SiError::value(
            "golden-rule monodromy tolerance must be positive",
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::error::GoldenRefusal;

    struct Well {
        mass: f64,
        omega: f64,
        centre: f64,
        shift: f64,
    }

    impl Pes for Well {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let curvature = self.mass * self.omega * self.omega;
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom * n_dof];
            let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
            for geom in 0..n_geom {
                let x = xs[geom * n_dof];
                let displacement = x - self.centre;
                energy[geom] = 0.5 * curvature * displacement * displacement + self.shift;
                if deriv >= 1 {
                    gradient[geom * n_dof] = curvature * displacement;
                }
                if deriv >= 2 {
                    hessian[geom * n_dof * n_dof] = curvature;
                }
            }
            PesDeriv {
                energy,
                gradient: if deriv >= 1 { Some(gradient) } else { None },
                hessian: if deriv >= 2 { Some(hessian) } else { None },
            }
        }
    }

    struct SpinExact {
        rate: f64,
        bar: f64,
        action: f64,
        tau0: f64,
        hop: f64,
        curvature: f64,
        log_z: f64,
    }

    fn stationary_phase(
        beta: f64,
        epsilon: f64,
        xi: f64,
        omega: f64,
        mass: f64,
        delta: f64,
        hbar: f64,
    ) -> SpinExact {
        let period = beta * hbar;
        let gamma = 2.0 * mass * omega * xi * xi;
        let u = 0.5 * period * omega;
        let target = epsilon / (gamma * omega);
        let mut z = if epsilon == 0.0 {
            u
        } else {
            u - epsilon / gamma
        };
        for _ in 0..40 {
            let residual = rgsafemath_core::cosh_certified(z)
                - rgsafemath_core::sinh_certified(z) / rgsafemath_core::tanh_certified(u)
                - target;
            let slope = rgsafemath_core::sinh_certified(z)
                - rgsafemath_core::cosh_certified(z) / rgsafemath_core::tanh_certified(u);
            assert!(slope.abs() > 1e-14, "stationary-phase slope vanished");
            let next = z - residual / slope;
            if (next - z).abs() <= 1e-14 * (1.0 + z.abs()) {
                z = next;
                break;
            }
            z = next;
        }
        let tau1 = z / omega;
        let action = -epsilon * tau1
            + gamma
                * ((1.0 - rgsafemath_core::cosh_certified(z)) / rgsafemath_core::tanh_certified(u)
                    + rgsafemath_core::sinh_certified(z));
        let curvature = gamma
            * omega
            * omega
            * (rgsafemath_core::sinh_certified(z)
                - rgsafemath_core::cosh_certified(z) / rgsafemath_core::tanh_certified(u));
        assert!(curvature < 0.0, "spin-boson curvature {curvature}");
        let rate = delta * delta / (hbar * hbar)
            * (2.0 * PI * hbar / -curvature).sqrt()
            * rgsafemath_core::exp_certified(-action / hbar);
        let hop = -xi * rgsafemath_core::sinh_certified(0.5 * omega * (period - 2.0 * tau1))
            / rgsafemath_core::sinh_certified(u);
        let log_z = -rgsafemath_core::ln_certified(2.0 * rgsafemath_core::sinh_certified(u));
        SpinExact {
            rate,
            bar: 32.0 * f64::EPSILON * rate.abs(),
            action,
            tau0: period - tau1,
            hop,
            curvature,
            log_z,
        }
    }

    fn project(modes: usize, path: impl Fn(f64) -> f64) -> Vec<f64> {
        let n = 2000usize;
        let mut coeff = vec![0.0; modes];
        for i in 0..n {
            let s = (i as f64 + 0.5) / n as f64;
            let y = path(s);
            for (mode, slot) in coeff.iter_mut().enumerate() {
                *slot += y * rgsafemath_core::sin_certified((mode as f64 + 0.5) * PI * s);
            }
        }
        for value in &mut coeff {
            *value *= 2.0 / n as f64;
        }
        coeff
    }

    fn harmonic_seed(
        exact: &SpinExact,
        modes: usize,
        xi: f64,
        omega: f64,
        period: f64,
    ) -> GoldenSeed {
        let tau0 = exact.tau0;
        let tau1 = period - tau0;
        let hop = exact.hop;
        let alpha0 = 0.5 * omega * tau0;
        let alpha1 = 0.5 * omega * tau1;
        let c0 = project(modes, |s| {
            -xi + (hop + xi) * rgsafemath_core::cosh_certified(alpha0 * (1.0 - s))
                / rgsafemath_core::cosh_certified(alpha0)
                - hop
        });
        let c1 = project(modes, |s| {
            xi + (hop - xi) * rgsafemath_core::cosh_certified(alpha1 * (1.0 - s))
                / rgsafemath_core::cosh_certified(alpha1)
                - hop
        });
        GoldenSeed {
            hop: vec![hop],
            tau: tau0,
            coefficients: [c0, c1],
            reactant: vec![-xi],
        }
    }

    fn spin_pair(
        xi: f64,
        omega: f64,
        mass: f64,
        epsilon: f64,
        delta: f64,
        hbar: f64,
        beta: f64,
    ) -> DiabaticPair<Well, Well> {
        DiabaticPair::new(
            Well {
                mass,
                omega,
                centre: -xi,
                shift: 0.0,
            },
            Well {
                mass,
                omega,
                centre: xi,
                shift: -epsilon,
            },
            delta,
            hbar,
            vec![mass],
            beta * hbar,
        )
        .expect("pair")
    }

    fn assert_matches(got: &GoldenRuleRate, exact: &SpinExact) {
        let span = got.bar + exact.bar;
        assert!(
            (got.rate - exact.rate).abs() <= span,
            "rate {} exact {} bar {} action {} exact {} tau {} hop {:?}",
            got.rate,
            exact.rate,
            span,
            got.action,
            exact.action,
            got.tau,
            got.hop
        );
        assert!(
            got.bar < 1.0e-4 * got.rate.abs(),
            "bar {} is not small beside {}",
            got.bar,
            got.rate
        );
        assert!(
            (got.action - exact.action).abs() <= 1.0e-4,
            "action {} exact {}",
            got.action,
            exact.action
        );
        assert!(
            (got.tau - exact.tau0).abs() <= 1.0e-4,
            "{} vs {}",
            got.tau,
            exact.tau0
        );
        assert!((got.hop[0] - exact.hop).abs() <= 1.0e-4);
        assert!(
            (got.tau_curvature - exact.curvature).abs() <= 5.0e-3 * exact.curvature.abs(),
            "{} vs {}",
            got.tau_curvature,
            exact.curvature
        );
        let z = rgsafemath_core::exp_certified(exact.log_z);
        assert!(
            (got.van_vleck - z * z).abs() <= 1.0e-6 * z * z,
            "{}",
            got.van_vleck
        );
        let rebuilt = got.contributions.rate_bar(got.rate).expect("bar");
        assert_eq!(rebuilt, got.bar);
        let ln = got.bar - got.contributions.mode_gap;
        let pieces = got.rate.abs()
            * (got.contributions.action
                + got.contributions.curvature
                + got.contributions.monodromy
                + got.contributions.reactant_hill
                + got.contributions.segment_hill_0
                + got.contributions.segment_hill_1
                + got.contributions.newton);
        assert!((ln - pieces).abs() <= 1.0e-12 * (1.0 + pieces.abs()));
        let _ = got.log_partition;
    }

    #[test]
    fn gauss_legendre_integrates_a_cubic() {
        let quad = gauss_legendre(8).expect("quadrature");
        let mut sum = 0.0;
        let mut moment = 0.0;
        for (phi, weight) in quad.phi.iter().zip(&quad.weight) {
            sum += weight;
            moment += weight * phi * phi * phi;
        }
        assert!((sum - 1.0).abs() < 1e-12, "{sum}");
        assert!((moment - 0.25).abs() < 1e-12, "{moment}");
    }

    #[test]
    fn unbiased_and_biased_spin_boson_matches_stationary_phase() {
        let delta = 0.05;
        let xi = 1.0;
        let omega = 1.0;
        let mass = 1.0;
        let hbar = 1.0;
        let modes = 12usize;
        let mut options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        options.max_iterations = 12;
        for &(beta, epsilon) in &[(2.0, 0.0), (4.0, 0.0), (8.0, 0.0), (4.0, 0.5), (4.0, 4.0)] {
            let exact = stationary_phase(beta, epsilon, xi, omega, mass, delta, hbar);
            let seed = harmonic_seed(&exact, modes, xi, omega, beta * hbar);
            let mut pair = spin_pair(xi, omega, mass, epsilon, delta, hbar, beta);
            let got = golden_rule_rate(&mut pair, &seed, &options).expect("rate");
            assert_matches(&got, &exact);
        }
    }

    #[test]
    fn the_bar_of_a_single_rung_covers_its_number_of_modes() {
        let mut refused = Vec::new();
        for basis in [SegmentBasis::Cosine, SegmentBasis::Chirped { sigma: 0.5 }] {
            for (xi, epsilon, beta) in [(1.0, 0.0, 12.0), (2.0, 0.5, 8.0)] {
                let exact = stationary_phase(beta, epsilon, xi, 1.0, 1.0, 0.05, 1.0);
                for modes in [2, 4, 8] {
                    let what = format!("{basis:?}, xi {xi}, {modes} modes");
                    let options = GoldenOptions::new(modes, basis).expect("options");
                    let seed = harmonic_seed(&exact, modes, xi, 1.0, beta);
                    let mut pair = spin_pair(xi, 1.0, 1.0, epsilon, 0.05, 1.0, beta);
                    match golden_rule_rate_single_rung(&mut pair, &seed, &options) {
                        Ok(got) => {
                            let gap = (got.rate - exact.rate).abs();
                            assert!(
                                gap <= got.bar + exact.bar && got.bar < 2.0 * gap,
                                "{what}: {gap:.3e} and {:.3e}",
                                got.bar
                            );
                        }
                        Err(SiError::Golden(GoldenRefusal::CoarsePath { .. })) => {
                            refused.push(what);
                        }
                        Err(error) => panic!("{what}: {error}"),
                    }
                }
            }
        }
        // Without a bias and at this temperature `S''` changes by more than a quarter.
        let expected = [
            "Cosine, xi 1, 2 modes",
            "Chirped { sigma: 0.5 }, xi 1, 2 modes",
            "Chirped { sigma: 0.5 }, xi 1, 4 modes",
        ];
        assert_eq!(refused, expected);
    }

    #[test]
    fn high_temperature_spin_boson_approaches_marcus() {
        let delta = 0.05;
        let lambda = 2.0;
        let modes = 10usize;
        let options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        let mut previous = f64::MAX;
        for &beta in &[0.2_f64, 0.05] {
            let exact = stationary_phase(beta, 0.0, 1.0, 1.0, 1.0, delta, 1.0);
            let seed = harmonic_seed(&exact, modes, 1.0, 1.0, beta);
            let mut pair = spin_pair(1.0, 1.0, 1.0, 0.0, delta, 1.0, beta);
            let got = golden_rule_rate(&mut pair, &seed, &options).expect("rate");
            assert_matches(&got, &exact);
            let marcus = delta
                * delta
                * (PI * beta / lambda).sqrt()
                * rgsafemath_core::exp_certified(-beta * lambda / 4.0);
            let rel = (got.rate - marcus).abs() / marcus;
            assert!(rel < previous, "relative Marcus gap {rel} did not fall");
            previous = rel;
        }
        assert!(previous < 0.02, "high-T Marcus gap {previous}");
    }

    #[test]
    fn chirp_agrees_with_the_cosine_spin_boson() {
        let exact = stationary_phase(4.0, 0.0, 1.0, 1.0, 1.0, 0.05, 1.0);
        let modes = 12usize;
        let cosine = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("cosine");
        let chirp = GoldenOptions::new(modes, SegmentBasis::Chirped { sigma: 3.0 }).expect("chirp");
        let seed = harmonic_seed(&exact, modes, 1.0, 1.0, 4.0);
        let mut pair = spin_pair(1.0, 1.0, 1.0, 0.0, 0.05, 1.0, 4.0);
        let a = golden_rule_rate(&mut pair, &seed, &cosine).expect("cosine rate");
        let b = golden_rule_rate(&mut pair, &seed, &chirp).expect("chirp rate");
        assert!(
            (a.rate - b.rate).abs() <= a.bar + b.bar,
            "{} {}",
            a.rate,
            b.rate
        );
        assert_matches(&a, &exact);
    }

    #[test]
    fn coupling_field_at_the_hop_scales_the_rate_and_leaves_the_orbit() {
        let delta = 0.05;
        let beta = 4.0;
        let epsilon = 0.5;
        let alpha = 0.25;
        let modes = 12usize;
        let options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        let exact = stationary_phase(beta, epsilon, 1.0, 1.0, 1.0, delta, 1.0);
        let seed = harmonic_seed(&exact, modes, 1.0, 1.0, beta);
        let mut plain = spin_pair(1.0, 1.0, 1.0, epsilon, delta, 1.0, beta);
        let constant = golden_rule_rate(&mut plain, &seed, &options).expect("constant");
        assert_matches(&constant, &exact);

        let mut same = spin_pair(1.0, 1.0, 1.0, epsilon, delta, 1.0, beta)
            .with_coupling_field(move |_hop| Ok(delta));
        let held = golden_rule_rate(&mut same, &seed, &options).expect("held");
        assert_eq!(held.rate.to_bits(), constant.rate.to_bits());
        assert_eq!(held.action.to_bits(), constant.action.to_bits());
        assert_eq!(held.tau.to_bits(), constant.tau.to_bits());
        assert_eq!(held.hop[0].to_bits(), constant.hop[0].to_bits());

        let mut negative = spin_pair(1.0, 1.0, 1.0, epsilon, delta, 1.0, beta)
            .with_coupling_field(move |_| Ok(-delta));
        let flipped = golden_rule_rate(&mut negative, &seed, &options).expect("negative");
        assert_eq!(flipped.rate.to_bits(), constant.rate.to_bits());
        assert_eq!(flipped.action.to_bits(), constant.action.to_bits());
        assert_eq!(flipped.tau.to_bits(), constant.tau.to_bits());
        assert_eq!(flipped.hop[0].to_bits(), constant.hop[0].to_bits());

        let mut varied = spin_pair(1.0, 1.0, 1.0, epsilon, delta, 1.0, beta)
            .with_coupling_field(move |hop| Ok(delta * (1.0 + alpha * hop[0])));
        let got = golden_rule_rate(&mut varied, &seed, &options).expect("varied");
        assert_eq!(got.action.to_bits(), constant.action.to_bits());
        assert_eq!(got.tau.to_bits(), constant.tau.to_bits());
        assert_eq!(got.hop[0].to_bits(), constant.hop[0].to_bits());
        let scale = (1.0 + alpha * got.hop[0]).powi(2);
        assert!((scale - 1.0).abs() > 0.05, "{scale}");
        let scaled = constant.rate * scale;
        let tol = got.bar + constant.bar * scale;
        assert!(
            (got.rate - scaled).abs() <= tol,
            "field {} scaled {} tol {}",
            got.rate,
            scaled,
            tol
        );
        let hop_scale = (1.0 + alpha * exact.hop).powi(2);
        let referee = exact.rate * hop_scale;
        let referee_tol = got.bar + exact.bar * hop_scale;
        assert!(
            (got.rate - referee).abs() <= referee_tol,
            "field {} referee {} tol {} hop {} exact {}",
            got.rate,
            referee,
            referee_tol,
            got.hop[0],
            exact.hop
        );
    }

    #[test]
    fn a_non_finite_coupling_field_is_refused() {
        let exact = stationary_phase(4.0, 0.5, 1.0, 1.0, 1.0, 0.05, 1.0);
        let modes = 4usize;
        let options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        let seed = harmonic_seed(&exact, modes, 1.0, 1.0, 4.0);
        let mut pair =
            spin_pair(1.0, 1.0, 1.0, 0.5, 0.05, 1.0, 4.0).with_coupling_field(|_| Ok(f64::NAN));
        let err = golden_rule_rate(&mut pair, &seed, &options).expect_err("nan coupling");
        let message = err.to_string();
        assert!(message.contains("not finite"), "{message}");
    }

    #[test]
    fn a_zero_coupling_is_a_vanishing_coupling_refusal() {
        let modes = 4usize;
        let options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        let exact = stationary_phase(4.0, 0.5, 1.0, 1.0, 1.0, 0.05, 1.0);
        let seed = harmonic_seed(&exact, modes, 1.0, 1.0, 4.0);
        let mut constant = spin_pair(1.0, 1.0, 1.0, 0.5, 0.0, 1.0, 4.0);
        let stored = golden_rule_rate(&mut constant, &seed, &options).expect_err("stored zero");
        assert!(matches!(
            stored,
            SiError::Golden(GoldenRefusal::VanishingCoupling)
        ));
        assert_eq!(stored.to_string(), "golden_rule_refusal:vanishing_coupling");

        let mut field =
            spin_pair(1.0, 1.0, 1.0, 0.5, 0.05, 1.0, 4.0).with_coupling_field(|_| Ok(0.0));
        let at_hop = golden_rule_rate(&mut field, &seed, &options).expect_err("field zero");
        assert!(matches!(
            at_hop,
            SiError::Golden(GoldenRefusal::VanishingCoupling)
        ));

        let mut signed =
            spin_pair(1.0, 1.0, 1.0, 0.5, 0.05, 1.0, 4.0).with_coupling_field(|_| Ok(-0.0));
        let negative_zero =
            golden_rule_rate(&mut signed, &seed, &options).expect_err("negative zero");
        assert!(matches!(
            negative_zero,
            SiError::Golden(GoldenRefusal::VanishingCoupling)
        ));
    }

    #[cfg(feature = "rgpot")]
    #[test]
    fn rgpot_coupling_scalar_matches_the_closure_field() {
        use crate::pes::{PesDeriv, RgpotPes};

        let delta = 0.05;
        let beta = 4.0;
        let epsilon = 0.5;
        let alpha = 0.25;
        let modes = 12usize;
        let options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        let exact = stationary_phase(beta, epsilon, 1.0, 1.0, 1.0, delta, 1.0);
        let seed = harmonic_seed(&exact, modes, 1.0, 1.0, beta);
        let eval = |centre: f64, shift: f64| {
            let mut well = Well {
                mass: 1.0,
                omega: 1.0,
                centre,
                shift,
            };
            move |xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8| -> PesDeriv {
                well.evaluate(xs, n_geom, n_dof, deriv)
            }
        };
        let mut pair = DiabaticPair::from_rgpot_with_coupling(
            RgpotPes::new(eval(-1.0, 0.0)),
            RgpotPes::new(eval(1.0, -epsilon)),
            delta,
            RgpotPes::new(move |xs: &[f64], n_geom: usize, n_dof: usize, _deriv: u8| {
                let mut energy = Vec::with_capacity(n_geom);
                for geometry in xs.chunks(n_dof).take(n_geom) {
                    let coordinate = geometry.first().copied().unwrap_or(f64::NAN);
                    energy.push(delta * (1.0 + alpha * coordinate));
                }
                PesDeriv {
                    energy,
                    gradient: None,
                    hessian: None,
                }
            }),
            1.0,
            vec![1.0],
            beta,
        )
        .expect("rgpot pair");
        let got = golden_rule_rate(&mut pair, &seed, &options).expect("rgpot rate");
        let mut varied = spin_pair(1.0, 1.0, 1.0, epsilon, delta, 1.0, beta)
            .with_coupling_field(move |hop| Ok(delta * (1.0 + alpha * hop[0])));
        let closure = golden_rule_rate(&mut varied, &seed, &options).expect("closure");
        assert_eq!(got.rate.to_bits(), closure.rate.to_bits());
        assert_eq!(got.action.to_bits(), closure.action.to_bits());
        assert_eq!(got.hop[0].to_bits(), closure.hop[0].to_bits());
    }

    #[cfg(feature = "rgpot")]
    #[test]
    fn rgpot_zero_coupling_is_a_vanishing_coupling_refusal() {
        use crate::pes::RgpotPes;

        let modes = 4usize;
        let beta = 4.0;
        let epsilon = 0.5;
        let options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        let exact = stationary_phase(beta, epsilon, 1.0, 1.0, 1.0, 0.05, 1.0);
        let seed = harmonic_seed(&exact, modes, 1.0, 1.0, beta);
        let eval = |centre: f64, shift: f64| {
            let mut well = Well {
                mass: 1.0,
                omega: 1.0,
                centre,
                shift,
            };
            move |xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8| -> PesDeriv {
                well.evaluate(xs, n_geom, n_dof, deriv)
            }
        };
        let mut pair = DiabaticPair::from_rgpot_with_coupling(
            RgpotPes::new(eval(-1.0, 0.0)),
            RgpotPes::new(eval(1.0, -epsilon)),
            0.05,
            RgpotPes::new(
                |_xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8| PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: None,
                    hessian: None,
                },
            ),
            1.0,
            vec![1.0],
            beta,
        )
        .expect("rgpot pair");
        let err = golden_rule_rate(&mut pair, &seed, &options).expect_err("rgpot zero");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::VanishingCoupling)
        ));
    }

    #[cfg(feature = "rgpot")]
    #[test]
    fn rgpot_coupling_scalar_reads_the_hop_and_refuses_a_bad_sample() {
        struct Sample {
            energy: Vec<f64>,
            seen: Vec<f64>,
        }

        impl Pes for Sample {
            fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
                assert_eq!((n_geom, n_dof, deriv), (1, xs.len(), 0));
                self.seen = xs.to_vec();
                PesDeriv {
                    energy: self.energy.clone(),
                    gradient: None,
                    hessian: None,
                }
            }
        }

        let hop = [1.5, -0.25];
        let mut good = Sample {
            energy: vec![0.2],
            seen: Vec::new(),
        };
        assert_eq!(field_energy(&mut good, &hop).expect("scalar"), 0.2);
        assert_eq!(good.seen, hop);

        for energy in [
            Vec::new(),
            vec![0.1, 0.2],
            vec![f64::NAN],
            vec![f64::INFINITY],
        ] {
            let mut bad = Sample {
                energy,
                seen: Vec::new(),
            };
            let err = field_energy(&mut bad, &hop).expect_err("bad scalar");
            assert!(matches!(err, SiError::Value(_)), "{err}");
        }
    }

    #[test]
    fn hbar_stays_in_the_2015_normalisation() {
        let hbar = 0.7;
        let beta = 4.0;
        let exact = stationary_phase(beta, 0.0, 1.0, 1.0, 1.0, 0.05, hbar);
        let modes = 12usize;
        let options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        let seed = harmonic_seed(&exact, modes, 1.0, 1.0, beta * hbar);
        let mut pair = spin_pair(1.0, 1.0, 1.0, 0.0, 0.05, hbar, beta);
        let got = golden_rule_rate(&mut pair, &seed, &options).expect("rate");
        assert_matches(&got, &exact);
    }

    #[test]
    fn a_missed_hop_and_a_missed_split_are_refusals() {
        let modes = 4usize;
        let mut options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        options.max_iterations = 0;
        options.newton_tolerance = 1.0e-3;
        let mut pair = spin_pair(1.0, 1.0, 1.0, 0.0, 0.05, 1.0, 4.0);
        let bad_hop = GoldenSeed {
            hop: vec![3.0],
            tau: 2.0,
            coefficients: [vec![0.0; modes], vec![0.0; modes]],
            reactant: vec![-1.0],
        };
        let err = golden_rule_rate(&mut pair, &bad_hop, &options).expect_err("hop");
        assert!(
            matches!(err, SiError::Golden(GoldenRefusal::HoppingPoint { .. })),
            "{err}"
        );

        let exact = stationary_phase(4.0, 0.0, 1.0, 1.0, 1.0, 0.05, 1.0);
        let mut shifted = exact;
        let period = 4.0;
        shifted.tau0 = 1.2;
        shifted.hop =
            -rgsafemath_core::sinh_certified(0.5 * (period - 2.0 * (period - shifted.tau0)))
                / rgsafemath_core::sinh_certified(2.0_f64);
        let seed = harmonic_seed(&shifted, modes, 1.0, 1.0, period);
        let err = golden_rule_rate(&mut pair, &seed, &options).expect_err("tau");
        assert!(
            matches!(err, SiError::Golden(GoldenRefusal::StationaryTau { .. })),
            "{err}"
        );
    }

    fn refusal_gradient(hop: f64, coeff: f64, tau: f64) -> Vec<f64> {
        let mut gradient = vec![0.0; 6];
        gradient[0] = hop;
        gradient[1] = coeff;
        gradient[5] = tau;
        gradient
    }

    #[test]
    fn refusal_class_follows_the_block_that_missed() {
        let tol = 1.0e-3;
        match stop_refused(&refusal_gradient(1.0, 1.0e-6, 1.0e-6), 1, 6, tol, 3, 0.0) {
            SiError::Golden(GoldenRefusal::HoppingPoint { residual, .. }) => {
                assert!((residual - 1.0).abs() < 1.0e-15);
            }
            other => panic!("{other}"),
        }
        match stop_refused(&refusal_gradient(1.0e-6, 2.0, 1.0e-6), 1, 6, tol, 4, 0.0) {
            SiError::Golden(GoldenRefusal::HoppingPoint { residual, .. }) => {
                assert!(
                    (residual - 2.0).abs() < 1.0e-15,
                    "the coefficient residual was left out of the diagnostic"
                );
            }
            other => panic!("{other}"),
        }
        match stop_refused(&refusal_gradient(1.0e-6, 1.0e-6, 3.0), 1, 6, tol, 5, 0.0) {
            SiError::Golden(GoldenRefusal::StationaryTau { residual, .. }) => {
                assert!((residual - 3.0).abs() < 1.0e-15);
            }
            other => panic!("{other}"),
        }
        match stop_refused(&refusal_gradient(1.5, 4.0, 0.0), 1, 6, tol, 1, 0.0) {
            SiError::Golden(GoldenRefusal::HoppingPoint { residual, .. }) => {
                assert!(
                    (residual - 4.0).abs() < 1.0e-15,
                    "the diagnostic residual is the larger block, not their sum"
                );
            }
            other => panic!("{other}"),
        }
    }

    #[test]
    fn bar_parts_are_summed() {
        let parts = BarParts {
            action: 1.0e-4,
            curvature: 2.0e-4,
            monodromy: 4.0e-4,
            reactant_hill: 8.0e-4,
            segment_hill_0: 1.6e-3,
            segment_hill_1: 3.2e-3,
            newton: 6.4e-3,
            mode_gap: 1.0e-2,
        };
        let rate = 2.0;
        let got = parts.rate_bar(rate).expect("bar");
        let ln = 1.0e-4 + 2.0e-4 + 4.0e-4 + 8.0e-4 + 1.6e-3 + 3.2e-3 + 6.4e-3;
        let summed = rate * ln + parts.mode_gap;
        assert!(
            (got - summed).abs() <= 1.0e-15 * summed,
            "{got} vs {summed}"
        );
        let collapsed = rate * 6.4e-3;
        assert!(
            got > collapsed + parts.mode_gap,
            "a log piece was dropped, or the tail was left out, at {collapsed}"
        );
        let fields = [
            parts.action,
            parts.curvature,
            parts.monodromy,
            parts.reactant_hill,
            parts.segment_hill_0,
            parts.segment_hill_1,
            parts.newton,
        ];
        for (index, field) in fields.iter().enumerate() {
            let mut dropped = parts;
            match index {
                0 => dropped.action = 0.0,
                1 => dropped.curvature = 0.0,
                2 => dropped.monodromy = 0.0,
                3 => dropped.reactant_hill = 0.0,
                4 => dropped.segment_hill_0 = 0.0,
                5 => dropped.segment_hill_1 = 0.0,
                _ => dropped.newton = 0.0,
            }
            let without = dropped.rate_bar(rate).expect("dropped");
            assert!(
                got - without > 0.5 * rate * field,
                "part {index} does not enter the sum"
            );
        }
        let mut negative = parts;
        negative.newton = -1.0;
        assert!(negative.rate_bar(rate).is_err());
    }

    struct Flat;

    impl Pes for Flat {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: if deriv >= 1 {
                    Some(vec![0.0; n_geom * n_dof])
                } else {
                    None
                },
                hessian: if deriv >= 2 {
                    Some(vec![0.0; n_geom * n_dof * n_dof])
                } else {
                    None
                },
            }
        }
    }

    #[test]
    fn a_flat_segment_does_not_invent_a_frequency() {
        let options = GoldenOptions::new(4, SegmentBasis::Cosine).expect("options");
        let map = time_map(options.basis).expect("map");
        let err = match one_segment(&mut Flat, &[0.0], &[0.0; 4], 2.0, &[1.0], &options, &map) {
            Err(err) => err,
            Ok(_) => panic!("a flat segment invented a panel count"),
        };
        assert!(matches!(err, SiError::Golden(GoldenRefusal::MissingPanel)));
    }

    struct Boom;

    impl Pes for Boom {
        fn evaluate(&mut self, _xs: &[f64], _n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            panic!("an aliased quadrature was replaced and the solve continued");
        }
    }

    #[test]
    fn an_aliased_quadrature_is_a_nyquist_refusal() {
        let stored = aliasing_order(4).expect("order");
        assert_eq!(stored, 20);
        assert_eq!(aliasing_order(6).expect("tail"), 28);
        assert_eq!(aliasing_order(8).expect("witness"), 36);
        assert_eq!(aliasing_order(12).expect("confirm"), 52);
        let mut options = GoldenOptions::new(4, SegmentBasis::Cosine).expect("options");
        assert_eq!(options.quadrature, 52);
        let mut pair = DiabaticPair::new(Boom, Boom, 0.05, 1.0, vec![1.0], 4.0).expect("pair");
        let seed = GoldenSeed {
            hop: vec![0.0],
            tau: 2.0,
            coefficients: [vec![0.0; 4], vec![0.0; 4]],
            reactant: vec![0.0],
        };
        options.quadrature = stored;
        let err = golden_rule_rate(&mut pair, &seed, &options).expect_err("alias");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::QuadratureBelowNyquist {
                required: 28,
                found: 20
            })
        ));
        options.quadrature = 28;
        let err = golden_rule_rate(&mut pair, &seed, &options).expect_err("witness");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::QuadratureBelowNyquist {
                required: 36,
                found: 28
            })
        ));
    }

    #[test]
    fn algebraic_tail_recovers_the_power_that_was_observed() {
        for &modes in &[14usize, 24, 32, 40] {
            let rate = |n: usize| 1.0 + (n as f64).powi(-CUBIC_TAIL_POWER);
            let tail = algebraic_tail(modes, rate(modes), rate(modes + 2), rate(modes + 4))
                .expect("cubic tail");
            let exact = (modes as f64 + 2.0).powi(-CUBIC_TAIL_POWER);
            assert!(
                exact <= tail && tail <= 1.25 * exact,
                "modes {modes}: tail {tail} exact {exact}"
            );
            let faster = |n: usize| 1.0 + (n as f64).powi(-4);
            let fast = algebraic_tail(modes, faster(modes), faster(modes + 2), faster(modes + 4))
                .expect("faster tail");
            let fast_exact = (modes as f64 + 2.0).powi(-4);
            assert!(
                fast_exact <= fast && fast < exact,
                "a faster pure power stays inside the cubic remainder"
            );
        }
        let err = algebraic_tail(14, 1.0, 2.0, 1.5).expect_err("not a power");
        assert!(matches!(err, SiError::Golden(GoldenRefusal::ModeTail)));
    }

    #[test]
    fn a_slower_hidden_term_and_a_flat_sample_are_refused() {
        let hidden = |n: usize| {
            let q = n as f64;
            1.0 + q.powi(-3) + 1.0e-3 / q
        };
        for &modes in &[14usize, 40, 100] {
            let err = algebraic_tail(modes, hidden(modes), hidden(modes + 2), hidden(modes + 4))
                .expect_err("slower term");
            assert!(
                matches!(err, SiError::Golden(GoldenRefusal::ModeTail)),
                "modes {modes}"
            );
        }
        let err = algebraic_tail(40, 1.0, 1.0, 1.0).expect_err("noise floor");
        assert!(matches!(err, SiError::Golden(GoldenRefusal::ModeTail)));
        let err = algebraic_tail(40, 1.0, 1.0 + 1.0e-18, 1.0).expect_err("roundoff gap");
        assert!(matches!(err, SiError::Golden(GoldenRefusal::ModeTail)));
    }

    #[test]
    fn the_mode_tail_covers_the_spin_boson_past_twelve_modes() {
        let delta = 0.05;
        for &(beta, epsilon) in &[(4.0, 0.0), (4.0, 4.0), (8.0, 0.0)] {
            for &modes in &[14usize, 24, 32] {
                if epsilon != 0.0 && modes != 32 {
                    continue;
                }
                if beta != 4.0 && modes != 32 {
                    continue;
                }
                let mut options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
                options.max_iterations = 16;
                let exact = stationary_phase(beta, epsilon, 1.0, 1.0, 1.0, delta, 1.0);
                let seed = harmonic_seed(&exact, modes, 1.0, 1.0, beta);
                let mut pair = spin_pair(1.0, 1.0, 1.0, epsilon, delta, 1.0, beta);
                let got = golden_rule_rate(&mut pair, &seed, &options).expect("rate");
                let err = (got.rate - exact.rate).abs();
                assert!(
                    err <= got.bar,
                    "beta {beta} eps {epsilon} modes {modes}: err {err:.3e} bar {:.3e}",
                    got.bar
                );
                let rebuilt = got.contributions.rate_bar(got.rate).expect("bar");
                assert_eq!(rebuilt, got.bar);
            }
        }
    }

    #[test]
    fn an_infinite_newton_tolerance_is_a_refusal() {
        let modes = 4usize;
        let mut pair = spin_pair(1.0, 1.0, 1.0, 0.0, 0.05, 1.0, 4.0);
        let seed = GoldenSeed {
            hop: vec![3.0],
            tau: 2.0,
            coefficients: [vec![0.0; modes], vec![0.0; modes]],
            reactant: vec![-1.0],
        };
        for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0, -1.0] {
            let mut options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
            options.max_iterations = 0;
            options.newton_tolerance = value;
            let err = golden_rule_rate(&mut pair, &seed, &options).expect_err("tolerance");
            assert!(
                matches!(err, SiError::Golden(GoldenRefusal::NewtonTolerance)),
                "{value}: {err}"
            );
        }
    }

    #[test]
    fn a_short_seed_is_not_a_morse_index() {
        let modes = 4usize;
        let options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        let mut pair = spin_pair(1.0, 1.0, 1.0, 0.0, 0.05, 1.0, 4.0);
        let seed = GoldenSeed {
            hop: vec![],
            tau: 2.0,
            coefficients: [vec![0.0; modes], vec![0.0; modes]],
            reactant: vec![-1.0],
        };
        let err = golden_rule_rate(&mut pair, &seed, &options).expect_err("seed");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::SeedLength {
                expected: 1,
                found: 0
            })
        ));
        assert!(!matches!(err, SiError::Index { .. }));
    }

    #[test]
    fn a_zero_split_is_not_a_stationary_tau() {
        let modes = 4usize;
        let options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        let mut pair = spin_pair(1.0, 1.0, 1.0, 0.0, 0.05, 1.0, 4.0);
        let seed = GoldenSeed {
            hop: vec![0.0],
            tau: 0.0,
            coefficients: [vec![0.0; modes], vec![0.0; modes]],
            reactant: vec![-1.0],
        };
        let err = golden_rule_rate(&mut pair, &seed, &options).expect_err("split");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::DegenerateSplit {
                tau: 0.0,
                period: 4.0
            })
        ));
    }

    #[test]
    fn a_positive_curvature_is_not_a_stationary_tau() {
        let modes = 4usize;
        let mut options = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("options");
        options.max_iterations = 0;
        options.newton_tolerance = 1.0e12;
        let mut pair = spin_pair(1.0, 1.0, 1.0, 0.0, 0.05, 1.0, 4.0);
        let mut coeff = vec![0.0; modes];
        coeff[0] = 4.0;
        let seed = GoldenSeed {
            hop: vec![0.0],
            tau: 2.0,
            coefficients: [coeff.clone(), coeff],
            reactant: vec![-1.0],
        };
        let err = golden_rule_rate(&mut pair, &seed, &options).expect_err("curvature");
        assert!(
            matches!(
                err,
                SiError::Golden(GoldenRefusal::NonMaximumCurvature { .. })
            ),
            "{err}"
        );
    }

    #[test]
    fn an_action_change_is_not_a_stationary_tau() {
        let tol = 1.0e-3;
        match stop_refused(
            &refusal_gradient(1.0e-6, 1.0e-6, 1.0e-6),
            1,
            6,
            tol,
            7,
            0.25,
        ) {
            SiError::Golden(GoldenRefusal::ActionChange { change, .. }) => {
                assert!((change - 0.25).abs() < 1.0e-15);
            }
            other => panic!("{other}"),
        }
    }

    pub(crate) struct HarnessRng(pub(crate) u64);

    impl HarnessRng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }

        pub(crate) fn uni(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }

        pub(crate) fn range(&mut self, a: f64, b: f64) -> f64 {
            a + (b - a) * self.uni()
        }

        fn logu(&mut self, a: f64, b: f64) -> f64 {
            rgsafemath_core::exp_certified(
                rgsafemath_core::ln_certified(a)
                    + (rgsafemath_core::ln_certified(b) - rgsafemath_core::ln_certified(a))
                        * self.uni(),
            )
        }

        fn int(&mut self, a: usize, b: usize) -> usize {
            a + (self.next() % ((b - a + 1) as u64)) as usize
        }
    }

    fn tail_samples(n: usize, f: impl Fn(f64) -> f64) -> [f64; 5] {
        [0, 2, 4, 6, 8].map(|k| f((n + k) as f64))
    }

    fn err_ratio(rate: f64, gap: f64) -> f64 {
        let err = (rate - 1.0).abs();
        if gap > 0.0 {
            err / gap
        } else if err > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    }

    #[test]
    fn the_confirmed_mixture_stays_inside_the_hidden_step_bound() {
        let draws = 400_000usize;
        let mut rng = HarnessRng(0xC0FFEE);
        let mut ok = 0usize;
        let mut over = 0usize;
        let mut worst = 0.0_f64;
        for _ in 0..draws {
            let n = rng.int(4, 48);
            let beta = rng.range(-1.5, 1.5);
            let sign = if rng.uni() < 0.5 { -1.0 } else { 1.0 };
            let amp = sign * rng.logu(1.0e-8, 10.0);
            let power = rng.range(0.5, 5.0);
            let samples = tail_samples(n, |q| {
                1.0 - (q.powi(-3) * (1.0 + beta / q)
                    + amp * rgsafemath_core::pow_certified(q, -power))
            });
            if let Ok((rate, gap)) = super::certify_mode_tail(n, &samples, &[0.0; 5]) {
                ok += 1;
                let ratio = err_ratio(rate, gap);
                if ratio > 1.0 {
                    over += 1;
                }
                if ratio > worst {
                    worst = ratio;
                }
            }
        }
        println!("HARNESS kind0 draws {draws} ok {ok} over {over} worst {worst:.6}");
        assert_eq!(over, 0);
        assert!(worst <= 1.0);
    }

    #[test]
    fn the_two_power_mixture_stays_inside_the_hidden_step_bound() {
        let draws = 400_000usize;
        let mut rng = HarnessRng(0xC0FFEE + 3);
        let mut ok = 0usize;
        let mut over = 0usize;
        let mut worst = 0.0_f64;
        for _ in 0..draws {
            let n = rng.int(4, 48);
            let beta = rng.range(-1.5, 1.5);
            let sign = |rng: &mut HarnessRng| if rng.uni() < 0.5 { -1.0 } else { 1.0 };
            let a1 = sign(&mut rng) * rng.logu(1.0e-8, 10.0);
            let p1 = rng.range(0.5, 6.0);
            let a2 = sign(&mut rng) * rng.logu(1.0e-8, 10.0);
            let p2 = rng.range(0.5, 6.0);
            let samples = tail_samples(n, |q| {
                1.0 - (q.powi(-3) * (1.0 + beta / q)
                    + a1 * rgsafemath_core::pow_certified(q, -p1)
                    + a2 * rgsafemath_core::pow_certified(q, -p2))
            });
            if let Ok((rate, gap)) = super::certify_mode_tail(n, &samples, &[0.0; 5]) {
                ok += 1;
                let ratio = err_ratio(rate, gap);
                if ratio > 1.0 {
                    over += 1;
                }
                if ratio > worst {
                    worst = ratio;
                }
            }
        }
        println!("HARNESS kind3 draws {draws} ok {ok} over {over} worst {worst:.6}");
        assert_eq!(over, 0);
        assert!(worst <= 1.0);
    }

    #[test]
    fn an_exact_inverse_pole_stays_inside_the_hidden_step_bound() {
        let mut ok = 0usize;
        let mut over = 0usize;
        let mut worst = 0.0_f64;
        for n in 4..=48usize {
            for ib in 0..=30 {
                let beta = -1.5 + 0.1 * ib as f64;
                for ic in 0..=200 {
                    for sign in [-1.0, 1.0] {
                        let coeff = sign
                            * 1.0e-7
                            * rgsafemath_core::pow_certified(10f64, ic as f64 * 4.0 / 200.0);
                        let samples =
                            tail_samples(n, |q| 1.0 - (q.powi(-3) * (1.0 + beta / q) + coeff / q));
                        if let Ok((rate, gap)) = super::certify_mode_tail(n, &samples, &[0.0; 5]) {
                            ok += 1;
                            let ratio = err_ratio(rate, gap);
                            if ratio > 1.0 {
                                over += 1;
                            }
                            if ratio > worst {
                                worst = ratio;
                            }
                        }
                    }
                }
            }
        }
        println!("HARNESS pole ok {ok} over {over} worst {worst:.6}");
        assert_eq!(over, 0);
    }

    #[test]
    fn the_review_plants_do_not_exceed_the_returned_bar() {
        let plants: [(usize, f64, f64, f64, f64, f64); 3] = [
            (44, 1.1722, 6.2749e-6, 0.5421, 0.0, 0.0),
            (48, 1.0528, 8.745e-6, 0.5, 0.4740, 3.168),
            (48, -1.5, -2.398833e-5, 1.0, 0.0, 0.0),
        ];
        for (n, beta, a1, p1, a2, p2) in plants {
            let samples = tail_samples(n, |q| {
                1.0 - (q.powi(-3) * (1.0 + beta / q)
                    + a1 * rgsafemath_core::pow_certified(q, -p1)
                    + a2 * rgsafemath_core::pow_certified(q, -p2))
            });
            match super::certify_mode_tail(n, &samples, &[0.0; 5]) {
                Ok((rate, gap)) => assert!(
                    err_ratio(rate, gap) <= 1.0,
                    "n {n} err/bar {}",
                    err_ratio(rate, gap)
                ),
                Err(SiError::Golden(GoldenRefusal::ModeTail | GoldenRefusal::TailUnverified)) => {}
                Err(err) => panic!("{err}"),
            }
        }
    }

    #[test]
    fn disagreeing_windows_are_not_a_rate() {
        let err = super::agree_anchor(&[(1.0, 0.01, 0.2), (1.05, 0.01, 0.2)]).expect_err("apart");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::TailUnverified)
        ));
    }

    #[test]
    fn the_agreement_room_is_the_sum_of_the_two_gaps() {
        let err =
            super::agree_anchor(&[(0.0, 0.01, 1.0), (0.03, 0.01, 1.0)]).expect_err("just outside");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::TailUnverified)
        ));
        let kept =
            super::agree_anchor(&[(0.0, 0.01, 1.0), (0.02, 0.01, 1.0)]).expect("on the room");
        assert_eq!(kept.0, 0.0);
    }

    #[test]
    fn a_refused_third_window_is_not_dropped() {
        let n = 12usize;
        let samples = tail_samples(n, |q| 1.0 - q.powi(-3));
        let mut broken = samples;
        broken[4] = broken[3];
        let err = super::confirm_samples(n, &broken, &[0.0; 5]).expect_err("third window");
        assert!(matches!(err, SiError::Golden(GoldenRefusal::ModeTail)));
    }

    #[test]
    fn the_returned_gap_keeps_the_pole() {
        let n = 16usize;
        let beta = 0.0;
        let samples = tail_samples(n, |q| 1.0 - q.powi(-3) * (1.0 + beta / q));
        let (corrected, _, gap) =
            super::family_window(n, samples[0], samples[1], samples[2], 0.0, 0.0).expect("window");
        let hidden =
            super::hidden_step_bound(n, (samples[0] - samples[1]).abs(), 0.0).expect("bound");
        let limit = super::fourier_pole_limit(n, samples[0], samples[1], samples[2]).expect("pole");
        let pole = (corrected - limit).abs();
        assert!(pole > 0.0);
        assert_eq!(gap.to_bits(), (hidden + pole).to_bits());
    }

    #[test]
    fn a_slower_pole_inside_the_band_is_not_a_rate() {
        let n = 48usize;
        let beta = -1.5;
        let coeff = -1.0e-8;
        let samples = tail_samples(n, |q| 1.0 - (q.powi(-3) * (1.0 + beta / q) + coeff / q));
        let err = super::family_window(n, samples[0], samples[1], samples[2], 0.0, 0.0)
            .expect_err("pole");
        assert!(matches!(err, SiError::Golden(GoldenRefusal::ModeTail)));
    }

    #[test]
    fn a_refused_window_is_not_replaced_by_the_sample() {
        let samples = [2.0, 1.0, 1.5, 1.2, 1.1];
        let err = super::confirm_samples(8, &samples, &[0.0; 5]).expect_err("window");
        assert!(matches!(err, SiError::Golden(GoldenRefusal::ModeTail)));
    }

    #[test]
    fn a_hidden_step_covers_a_shrinking_offset() {
        let big_n = 1.0e-8_f64;
        let corners = [-1.0, -0.5, 0.0, 0.5, 1.0];
        let mut ok = 0usize;
        let mut over = 0usize;
        let mut worst = 0.0_f64;
        for n in [4usize, 8, 12, 24, 48] {
            for &beta in &[-1.5, -0.75, 0.0, 0.75, 1.5] {
                let shape = |q: f64| q.powi(-3) * (1.0 + beta / q);
                let d1 = shape(n as f64) - shape((n + 2) as f64);
                let amplify = 1.0 / ((1.0 + 2.0 / n as f64).powi(3) - 1.0);
                for scale in 0..24 {
                    let target = 0.02 * 1.18_f64.powi(scale) * big_n;
                    let amplitude = target / (amplify * d1);
                    for trial in 0..125 {
                        let eps = [
                            corners[trial % 5],
                            corners[(trial / 5) % 5],
                            corners[(trial / 25) % 5],
                            corners[(trial / 5) % 5] * 0.5,
                            corners[trial % 5] * 0.25,
                        ];
                        let samples = tail_samples(n, |q| 1.0 - amplitude * shape(q));
                        let shifted = std::array::from_fn(|k| samples[k] + eps[k] * big_n);
                        let noise = [big_n; 5];
                        if let Ok((rate, gap)) = super::certify_mode_tail(n, &shifted, &noise) {
                            let truth = 1.0;
                            let err = (rate - truth).abs();
                            let mono = if shifted[1] == 0.0 {
                                0.0
                            } else {
                                big_n / shifted[1].abs()
                            };
                            let bar = rate.abs() * mono + gap;
                            ok += 1;
                            let ratio = if bar > 0.0 { err / bar } else { f64::INFINITY };
                            if ratio > 1.0 {
                                over += 1;
                            }
                            if ratio > worst {
                                worst = ratio;
                            }
                        }
                    }
                }
            }
        }
        println!("UNDERMARGIN ok {ok} over {over} worst {worst:.6}");
        assert_eq!(over, 0);
        assert!(ok > 0);
    }

    #[test]
    fn the_rounding_radius_is_centred_on_the_returned_product() {
        let finer = 0.5702626738650383_f64;
        let coarser = -0.7643234646256305_f64;
        let modes = 32usize;
        let (corrected, _) = super::subtract_power_tail(finer, coarser, modes, 2, 3).expect("tail");
        let grown = (1.0 + 2.0 / modes as f64).powi(3);
        let multiply = finer - (coarser - finer) * (1.0 / (grown - 1.0));
        let divide = finer - (coarser - finer) / (grown - 1.0);
        assert_eq!(corrected.to_bits(), multiply.to_bits());
        assert_ne!(multiply.to_bits(), divide.to_bits());
        let exact = super::extrapolation_interval(finer, coarser, modes, 2, 3).expect("interval");
        let (lo, hi) = exact.bounds();
        let rounding = super::extrapolation_rounding(finer, coarser, modes, 2, 3).expect("radius");
        let from_returned = (corrected - lo).abs().max((hi - corrected).abs());
        let from_divide = (divide - lo).abs().max((hi - divide).abs());
        assert_eq!(rounding.to_bits(), from_returned.to_bits());
        assert_ne!(rounding.to_bits(), from_divide.to_bits());
    }

    #[test]
    fn a_many_atom_diabatic_rate_is_not_certified() {
        let err = certified_many_atom_diabatic().expect_err("many atom");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::ManyAtomUncertified)
        ));
        assert_eq!(err.to_string(), "golden_rule_refusal:many_atom_uncertified");
    }

    fn amplify_lower(n: usize) -> f64 {
        let m = (n + 2) as f64;
        0.999_999 / ((1.0 + 2.0 / m).powi(3) - 1.0)
    }

    #[test]
    fn a_noisy_coarse_sample_is_not_a_resolved_step() {
        let n = 12usize;
        let (coarse, fine) = (1.0e-6_f64, 1.0e-9_f64);
        let noise = [coarse, fine, fine, fine, fine];
        let shape = |q: f64| q.powi(-3);
        let d1 = shape(n as f64) - shape((n + 2) as f64);
        let observed_step = 0.5 * coarse;
        let amplitude = (observed_step + coarse) / d1;
        let mut samples = tail_samples(n, |q| 1.0 - amplitude * shape(q));
        samples[0] += coarse;
        let step = (samples[0] - samples[1]).abs();
        let cover = coarse + fine;
        assert!(step > fine && step <= cover, "step {step}");
        let (rate, gap) = super::certify_mode_tail(n, &samples, &noise).expect("unresolved step");
        assert_eq!(rate.to_bits(), samples[1].to_bits());
        let hidden = amplify_lower(n) * (step + cover);
        assert!(
            gap >= hidden,
            "gap {gap} below the two-endpoint step {hidden}"
        );
        let err = (rate - 1.0).abs();
        assert!(err <= fine + gap, "err {err} bar {}", fine + gap);
    }

    #[test]
    fn a_resolved_step_is_bounded_with_both_endpoint_noises() {
        let n = 12usize;
        let (coarse, fine) = (1.0e-6_f64, 1.0e-9_f64);
        let noise = [coarse, fine, fine, fine, fine];
        let shape = |q: f64| q.powi(-3);
        let d1 = shape(n as f64) - shape((n + 2) as f64);
        let cover = coarse + fine;
        let amplitude = 2.0 * cover / d1;
        let samples = tail_samples(n, |q| 1.0 - amplitude * shape(q));
        let step = (samples[0] - samples[1]).abs();
        assert!(step > cover, "step {step}");
        let (rate, gap) = super::certify_mode_tail(n, &samples, &noise).expect("resolved step");
        assert_ne!(rate.to_bits(), samples[1].to_bits());
        let hidden = amplify_lower(n) * (step + cover);
        assert!(
            gap >= hidden,
            "gap {gap} below the two-endpoint step {hidden}"
        );
        let (_, flat) = super::certify_mode_tail(n, &samples, &[0.0; 5]).expect("noiseless");
        assert!(gap > flat, "noise did not widen the bound: {gap} vs {flat}");
    }

    #[test]
    fn equal_endpoint_noises_keep_the_two_noise_cover() {
        let n = 12usize;
        let noise = 1.0e-9_f64;
        let cover = super::step_cover(noise, noise).expect("cover");
        assert_eq!(cover.to_bits(), (2.0 * noise).to_bits());
        let step = 1.0e-4;
        let hidden = super::hidden_step_bound(n, step, cover).expect("bound");
        assert!(hidden >= amplify_lower(n) * (step + 2.0 * noise));
        assert!(super::step_cover(f64::NAN, noise).is_err());
        assert!(super::step_cover(-1.0, noise).is_err());
    }

    #[test]
    fn lobatto_agrees_with_cosine_on_1d_spin_boson() {
        assert!(GoldenOptions::new(
            2,
            SegmentBasis::Lobatto {
                elements: 0,
                degree: 8
            }
        )
        .is_err());
        assert!(GoldenOptions::new(
            2,
            SegmentBasis::Lobatto {
                elements: 2,
                degree: 1
            }
        )
        .is_err());

        let modes = 12usize;
        let cosine = GoldenOptions::new(modes, SegmentBasis::Cosine).expect("cosine");
        let lobatto = GoldenOptions::new(
            modes,
            SegmentBasis::Lobatto {
                elements: 2,
                degree: 8,
            },
        )
        .expect("lobatto");
        assert!(lobatto.quadrature < aliasing_order(modes + 8).expect("nyquist"));

        for &(beta, epsilon) in &[(4.0, 0.0), (4.0, 0.5)] {
            let exact = stationary_phase(beta, epsilon, 1.0, 1.0, 1.0, 0.05, 1.0);
            let seed = harmonic_seed(&exact, modes, 1.0, 1.0, beta);
            let mut pair = spin_pair(1.0, 1.0, 1.0, epsilon, 0.05, 1.0, beta);
            let a = golden_rule_rate(&mut pair, &seed, &cosine).expect("cosine rate");
            let b = golden_rule_rate(&mut pair, &seed, &lobatto).expect("lobatto rate");
            assert!(
                (a.rate - b.rate).abs() <= a.bar + b.bar,
                "beta {beta} eps {epsilon}: cosine {} (bar {}) vs lobatto {} (bar {})",
                a.rate,
                a.bar,
                b.rate,
                b.bar
            );
            assert_matches(&a, &exact);
            assert_matches(&b, &exact);

            let bare_seed = GoldenSeed {
                hop: vec![exact.hop + 0.1],
                tau: exact.tau0 + 0.1,
                coefficients: [Vec::new(), Vec::new()],
                reactant: vec![-1.0],
            };
            let bare = golden_rule_rate(&mut pair, &bare_seed, &lobatto).expect("bare lobatto");
            assert!(
                (bare.rate - a.rate).abs() <= bare.bar + a.bar,
                "beta {beta} eps {epsilon}: bare lobatto {} vs cosine {}",
                bare.rate,
                a.rate
            );
            assert_matches(&bare, &exact);
        }

        let exact = stationary_phase(4.0, 0.5, 1.0, 1.0, 1.0, 0.05, 1.0);
        let seed = harmonic_seed(&exact, modes, 1.0, 1.0, 4.0);
        let mut zero_pair = spin_pair(1.0, 1.0, 1.0, 0.5, 0.0, 1.0, 4.0);
        let err = golden_rule_rate(&mut zero_pair, &seed, &lobatto).expect_err("zero delta");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::VanishingCoupling)
        ));
    }
}
