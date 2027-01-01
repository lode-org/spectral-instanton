//! Primed fluctuation determinant from half-period block propagation.
//!
//! The orbit is even about `τ = 0` and `τ = T = β/2`, so the periodic
//! fluctuation operator `L = −∂²_τ + Ŵ(τ)` (mass-weighted) splits into an odd
//! sector with Dirichlet ends and an even sector with Neumann ends on
//! `[0, T]`. With `B = Y_D(T)` from `Y(0) = 0, Y'(0) = I` and `C = Y_N'(T)`
//! from `Y(0) = I, Y'(0) = 0`, the monodromy satisfies
//! `|det(M − I)| = 4^d |det B| |det C|`, and the Hill ratio of
//! [`crate::hill::hill_log_ratio`] is
//!
//! ```text
//! raw = −½ (d ln 4 + ln D_B + ln D_C) + r ln β,
//! ```
//!
//! with `r` the removed zero modes and `D` the primed determinants below.
//! A constant curvature gives `−Σ ln 2 sinh(βω/2)` and a free particle `0`.
//!
//! Each sector is propagated from both ends to the kink time `τ*` and the
//! two Lagrangian frames are matched by their Wronskian
//! `Ω = Y_fᵀ P_b − P_fᵀ Y_b`, which is constant in `τ` and equals `−B` or
//! `−Cᵀ` at `τ = T`. The frames are re-orthonormalised every step and the
//! discarded `ln |det R|` is accumulated, so neither the growing nor the
//! decaying solutions are lost. A sector with zero modes `Ψ` has `Ω`
//! singular on their frame coordinates `Q_f`, `Q_b`; with `U`, `V` the
//! orthonormal complements of those, to first order in the eigenvalue,
//!
//! ```text
//! ln D = ln|det R_f| + ln|det R_b| + ln|det Uᵀ Ω V| + ln det N − ln det G,
//! ```
//!
//! `N = ∫₀^T ΨᵀΨ dτ` and `G = ΨᵀΨ + Ψ'ᵀΨ'` at `τ*`, the Gram of the zero
//! modes in the frame metric.
//!
//! The only access to `Ŵ` is through directional products. A scalar sector
//! applies it separately to both words of the propagated column; this keeps
//! extrapolation roundoff below the Hill certificate at long periods.
//! Störmer's two-step rule `y_{n+1} = 2y_n − y_{n−1} + h² Ŵ y_n`, started
//! with `y_1 = y_0 + h y_0' + h²/2 Ŵ y_0`, has an error expansion in even
//! powers of `h` (Hairer, Nørsett and Wanner, Solving Ordinary Differential
//! Equations I (1993), doi:10.1007/978-3-540-78862-1, §III.10 and §II.14), and so
//! does the central difference for `y'`. On `y'' = ω² y` its growth per step
//! is `2 asinh(hω/2)/h`, whose series in `(hω)²` converges for `hω < 2` with
//! ratio `(hω/2)²`; the coarsest grid takes `hω_max ≤ 1`, a ratio of a
//! quarter per order. Levels `N_j = j N₀` are extrapolated to `h = 0` by
//! Neville's scheme (§II.9 of the same book). A diagonal gap is
//! a certificate only after three contractions, each strictly below one, and
//! only when the geometric tail of the newest extrapolant lies inside the
//! tolerance. The tail is `gap * r / (1 - r)`, with `r` the largest
//! successive ratio observed, unscaled. Half a gap is not
//! that tail: a constant ratio above one third makes the remainder larger
//! than half the gap, and a ratio-0.8 family clears the contraction floor
//! with a half-gap inside `5e-5` while the tail is still `3.4e-4`. Those
//! series are refused. The truncation piece is that tail, or half the certified
//! gap when the half is larger, so the quote never sits below the tail and
//! never undercuts the half-gap noise already charged for the previous
//! extrapolant. On that Neville path the stored bar is the truncation piece
//! plus the column term. The chirp log-domain path stores half the last gap
//! and does not add a column term.
//! A gap under the floor
//! is refined one more level and certified only when that next gap keeps a
//! ratio below one and the same tail fits. Gaps can be small by chance twice in
//! a row, and their ratios are then no measure of the next gap. The bar is
//! never below the gap that the largest of the last three coefficients of the
//! error series would give at the next level, and a table where that does not
//! fit goes on ([`DiagonalGaps::next_gap`]). A strict table allows for
//! coefficients that grow from level to level. An open segment may return a
//! level-2 or level-3 extrapolant once three later gaps are in hand. Its
//! bar is every gap observed after the held value plus the geometric tail
//! beyond the newest gap, not half the held gap plus one observed step.
//! The scan of that window does not stop at the first rise. A later
//! contraction is charged when the gap undercuts every earlier gap, and a
//! step that is not itself a contraction is not a rate.
//!
//! Rounding ends the contraction. An extrapolant is wrong by up to
//! `F = ε Λ (κ + |ln D_B + ln D_C|)`, `Λ` the Lebesgue constant of the
//! extrapolation and `κ` the amplification by the reduced blocks
//! ([`block_amplification`]), and a gap shows the step of the truncation only
//! to within `2F`. The stored truncation piece therefore charges the tail
//! `(gap + 2F) r / (1 - r)` and is never below `F`. Two gaps in a row inside
//! `2F`, an exactly zero one among them, are rounding and no ratio: the tail
//! then takes the contractions seen above `2F`. A bar that rounding sets may
//! exceed the tolerance up to [`crate::hill::LN_KAPPA_CERTIFICATION_BAR`]. A
//! gap that stops falling above `2F` is not rounding. It may follow a gap
//! that is small by chance, where the error of the diagonal changes sign, so
//! up to three more levels are taken per table. They certify by the same test
//! and are charged at least the whole newest gap. A table that they do not
//! certify is refused as [`SectorRefusal::Stalled`], and so is a table whose
//! `F` is more than a rate may carry.
//!
//! The error can change sign more than once in one table. No level is spent on
//! a rise far inside the tolerance: over two levels it still falls at least as
//! `h²` does, and the table is certified there when the small gap and the rise
//! fit the tolerance together, both charged at the contraction of the
//! second-order rule without extrapolation, `((k − 1)/k)²`. Any other gap
//! inside the tolerance that follows a small one and did not fall at least by
//! that contraction starts the three further levels again.
//!
//! A tight tolerance is reached only after several such gaps, and the further
//! levels are then spent outside of it. A strict table, and one in the expanded
//! form, in which a refused table is computed again, goes on past them while
//! its gaps still fall fast enough to come inside the tolerance soon
//! ([`DiagonalGaps::falls_inside`]). The tests that certify it stay the same.
//!
//! No level is taken past the 24th, whatever asks for it. The table is then
//! refused as [`SectorRefusal::LevelLimit`].
//!
//! A curvature with a jump or a cusp between the nodes has no series in `h²`,
//! and the first gaps of a small one still contract before they reach its
//! error. The trapezoidal sums of the curvature over the nodes show it: on the
//! periodic orbit they agree beyond every power of `h` where the curvature is
//! smooth. [`curvature_defect`] turns their spread into an error of the ratio
//! without another call of the surface, and the stored bar is never below it.
//! The error is weighed with the response of the determinant at the mean
//! curvature and that of its softest modes ([`Response`]). The sums do not show
//! a change of the curvature beside the end of a stretch. There the value at the
//! end is compared with what the nodes inside predict ([`misfit_at_the_ends`]).
//!
//! Where the defect is more than the tolerance, or the table certifies
//! nothing, the sampled curvature is searched for jumps
//! ([`Propagator::find_jumps`]). Two sides that predict different curvatures in
//! one interval enclose a jump, and bisection with the surface finds its place.
//! The half period is then divided there ([`Legs::split`]). Every stretch has
//! equal steps of its own and reads the curvature at its ends from inside, and
//! all steps shrink as one over the level. So the series in `h²` holds again
//! and the table certifies as on a smooth curvature. The node sums of a stretch
//! carry the terms of its two ends, which [`periodic_sums`] takes off.
//!
//! A cusp is continuous and is not searched for here. Its defect falls as `h²`,
//! and the table takes further levels as long as the defect falls. What stays
//! above the tolerance is taken once more with half the step, unless the noise
//! of the products explains it or it is too large for that to help. A weak kink,
//! as a jump of the force leaves in the curvature along the orbit, and a ripple
//! shorter than the step lose most of their defect there. What is still above
//! the tolerance, or has not fallen with the step, is refused as
//! [`SectorRefusal::CurvatureUnresolved`].
//! The caller then looks for a corner ([`curvature_corner`]) and lets the two
//! legs meet there, on a grid of two stretches ([`sector_ratio_at_corner`]).
//!
//! Products from differences of forces carry the noise of those forces, which
//! the extrapolation amplifies by the same `Λ`. Their gaps stop falling far
//! above `2F`. Such a table is measured before it is refused: the first levels
//! are propagated again with [`Pes::independent_product`]. What
//! `ln D_B + ln D_C` changes by at all of them is an offset, which no gap shows
//! and the extrapolation keeps. What the changes differ by is the scatter `σ`
//! of one level. Where `Λσ` explains the gaps, the level with the smallest bar
//! is returned, with the offset and `Λσ` in the place of `F` ([`noisy_level`]).
//! A strict determinant is refused instead. Two gaps in a row that rose start
//! the measurement early, because noise grows with every further level.
//!
//! A surface that stores its Hessians gives every level the same noise. The
//! gaps then hardly show it, also in a table that converges. The levels are
//! propagated again with noise of the measured size, several times, and the
//! bar gets [`NOISE_ROOM`] times what this changes the extrapolant by.
//!
//! The grid breaks the time translation of the kink, so the Dirichlet
//! zero mode `Ψ` has `S = Q_fᵀ Ω Q_b` of order `h²` instead of zero. The
//! even sector holds the instanton's negative mode, `Ψ` up to terms of the
//! order of its eigenvalue, which falls as `e^{−ωβ/2}` below the crossover;
//! the grid shifts it by the same `S`, which the even sector subtracts
//! along the coordinates of `Ψ` in its own frames. The difference has an
//! `h²` series whose radius does not shrink with the eigenvalue.

use crate::chirp::ChirpGrid;
use crate::error::{GoldenRefusal, SectorRefusal, SiError};
use crate::linalg;
use crate::pes::Pes;
use crate::two_word::{logarithm, quotient};
use ndarray::{Array2, ArrayView2};
use std::collections::{HashMap, VecDeque};
use twofloat::TwoFloat;

/// Time-reversible symplectic integrators for the variational Jacobi flow
/// `Y'' = Ŵ(τ) Y` on each sector leg.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SymplecticIntegrator {
    /// Two-step Störmer rule with central-difference end velocity (default).
    #[default]
    StormerTwoStep,
    /// One-step position Störmer–Verlet (`ABA` drift–kick–drift).
    StormerVerlet,
    /// Yoshida's 3-stage 4th-order symmetric composition of Störmer–Verlet.
    Yoshida4,
    /// Suzuki's 5-stage 4th-order fractal symmetric composition.
    Suzuki4,
    /// Yoshida's 7-stage 6th-order symmetric composition (Solution A).
    Yoshida6,
    /// Blanes–Casas–Ros processed kernel (`P3S4`).
    ///
    /// The autonomous processor is only second order for the non-autonomous
    /// Jacobi equation used here; measured convergence, not the method's
    /// autonomous label, determines [`Self::order`].
    ProcessedP3S4,
    /// Two-stage 4th-order Gauss–Legendre implicit Runge–Kutta.
    GaussLegendre4,
    /// Omelyan–Mryglod–Folk 4-stage 4th-order position-extended RKN (`PEFRL`).
    BlanesCasasMuruaOmf4,
    /// Blanes–Moan 6-stage 4th-order optimised RKN splitting (`SRKN_6^b`).
    BlanesCasasMuruaSrkn6b,
}

impl SymplecticIntegrator {
    /// Asymptotic convergence order `p` of the integrator (`O(h^p)`).
    pub fn order(self) -> u32 {
        match self {
            SymplecticIntegrator::StormerTwoStep | SymplecticIntegrator::StormerVerlet => 2,
            SymplecticIntegrator::ProcessedP3S4 => 2,
            SymplecticIntegrator::Yoshida4
            | SymplecticIntegrator::Suzuki4
            | SymplecticIntegrator::GaussLegendre4
            | SymplecticIntegrator::BlanesCasasMuruaOmf4
            | SymplecticIntegrator::BlanesCasasMuruaSrkn6b => 4,
            SymplecticIntegrator::Yoshida6 => 6,
        }
    }
}

/// Optional controls for [`sector_ratio_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SectorOptions {
    pub integrator: SymplecticIntegrator,
    /// Adapt the trivial unit-multiplier removal of Fairgrieve and Jepson,
    /// SIAM J. Numer. Anal. 28(5), 1446–1462 (1991), doi:10.1137/0728075.
    /// The Wronskian expansion and the kink Schur sign are derived on
    /// [`fj_grid_kink_schur`]; they are not that paper's determinant. The
    /// sign guard is a rounding enclosure of that nodal map. An enclosure
    /// that contains zero is refused rather than accepted.
    pub fairgrieve_jepson: bool,
    /// Doublings of the coarse Störmer count after a table that certified
    /// nothing, [`SectorRefusal::UnboundedGap`], [`SectorRefusal::Stalled`] or
    /// [`SectorRefusal::LevelLimit`].
    ///
    /// Zero, the default, returns that table's refusal. Each doubling
    /// discards the uncertified Neville table and rebuilds it on twice as
    /// many panels. The gap test, the contraction floor and the tolerance
    /// are unchanged. A refused gap is never accepted: only a later table
    /// that certifies is returned, and an exhausted budget returns the last
    /// refusal.
    pub unbounded_grid_doublings: u8,
    /// Restart cap and projected-column payload for this propagation.
    ///
    /// The default is [`crate::pes::CurvatureBudget::default`]: eight generation
    /// restarts inside one column build and one mebibyte of `f64` payload.
    /// Eight is a handful of refits inside one sweep.
    pub curvature: crate::pes::CurvatureBudget,
    /// The orbit was found on forces that carry noise, [`crate::ForceNoise`].
    ///
    /// Its Hessians then have more noise than a second measurement of them
    /// shows, so a table may scatter by more before it is refused, and the noise
    /// may take more of `ln κ`. The bar holds what it shows.
    pub noisy_forces: bool,
    /// Take an orbit with three negative modes as well as one with one. The caller
    /// checks that the two extra ones are a pair that it integrates over.
    pub unstable_pair: bool,
    /// The orbit is one of several behind a fit, such as
    /// [`crate::CrossoverFamily`]. Noise of the products may then take up to 0.1
    /// of `ln κ` and not 0.01, because the fit changes by more without the orbit.
    pub behind_a_fit: bool,
    /// Noise in the products may take as much of `ln κ` as with [`Self::noisy_forces`], since a
    /// bar that holds it is worth more than no rate. A strict rate has no such bar.
    pub noise_in_bar: bool,
    /// No other search follows when this determinant is refused, so even more noise is worth a
    /// rate.
    pub last_try: bool,
}

impl SectorOptions {
    /// Largest error of `ln κ` that the noise of the products may leave.
    pub(crate) fn noise_limit(&self) -> f64 {
        if self.last_try {
            LAST_TRY_LIMIT
        } else if self.noisy_forces || self.noise_in_bar {
            NOISY_FORCES_LIMIT
        } else if self.behind_a_fit {
            FITTED_NOISE_LIMIT
        } else {
            PRODUCT_NOISE_LIMIT
        }
    }

    /// Enable the in-repo adaptation of Fairgrieve and Jepson's trivial-multiplier removal.
    pub fn with_fairgrieve_jepson(mut self, enabled: bool) -> Self {
        self.fairgrieve_jepson = enabled;
        self
    }
}

/// Zero modes of one sector, in the propagated coordinates.
#[derive(Debug, Clone)]
pub struct SectorModes {
    /// `Ψ(τ*)`, `dim × r`, row-major.
    pub psi: Vec<f64>,
    /// `Ψ'(τ*)`, `dim × r`, row-major.
    pub psi_dot: Vec<f64>,
    /// `∫₀^T ΨᵀΨ dτ`, `r × r`.
    pub norm: Vec<f64>,
    pub count: usize,
}

impl SectorModes {
    pub fn none() -> Self {
        Self {
            psi: vec![],
            psi_dot: vec![],
            norm: vec![],
            count: 0,
        }
    }

    pub(crate) fn log_ratio(&self, dim: usize) -> Result<f64, SiError> {
        let r = self.count;
        if r == 0 {
            return Ok(0.0);
        }
        if self.psi.len() != dim * r || self.psi_dot.len() != dim * r || self.norm.len() != r * r {
            return Err(SiError::value(
                "zero-mode block shapes do not match the sector",
            ));
        }
        let mut gram = vec![0.0; r * r];
        for i in 0..r {
            for j in 0..r {
                let mut s = 0.0;
                for a in 0..dim {
                    s += self.psi[a * r + i] * self.psi[a * r + j]
                        + self.psi_dot[a * r + i] * self.psi_dot[a * r + j];
                }
                gram[i * r + j] = s;
            }
        }
        Ok(log_det_spd(&self.norm, r)? - log_det_spd(&gram, r)?)
    }
}

/// `ln det` of a symmetric positive definite matrix via `rgsaddle::eigensolve::spd_logdet`.
fn log_det_spd(a: &[f64], n: usize) -> Result<f64, SiError> {
    let view = ndarray::ArrayView2::from_shape((n, n), a)
        .map_err(|_| SiError::value("a zero-mode Gram matrix has the wrong length"))?;
    rgsaddle::eigensolve::spd_logdet(view).map_err(|err| match err {
        rgsaddle::SaddleError::Shape(_) | rgsaddle::SaddleError::NonFinite(_) => {
            SiError::value(err.to_string())
        }
        rgsaddle::SaddleError::Singular(_) | rgsaddle::SaddleError::Solver(_) => {
            SiError::runtime("a zero-mode Gram matrix is not positive definite")
        }
        other => SiError::runtime(other.to_string()),
    })
}

/// The fluctuation problem: orbit points, the propagated subspace and the
/// zero modes of both sectors.
pub struct SectorProblem<'a, X> {
    pub beta: f64,
    pub masses: &'a [f64],
    /// Orthonormal columns (`d × dim`, row-major) of the mass-weighted
    /// subspace that is propagated. Its complement must be invariant under
    /// `Ŵ` and free, like the translations of a molecule.
    pub basis: &'a [f64],
    pub dim: usize,
    /// Free directions outside `basis`; each adds `ln T` to both sectors.
    pub free: usize,
    /// The orbit at `τ`.
    pub orbit_at: X,
    /// Matching time, the kink centre.
    pub tau_star: f64,
    /// Largest mass-weighted frequency of the orbit's curvature.
    pub omega_max: f64,
    pub dirichlet: SectorModes,
    pub neumann: SectorModes,
    /// Zero modes the Hill ratio removes: the sector counts plus `free`.
    pub removed: usize,
    /// Retain both words through curvature reconstruction and determinants.
    pub precise: bool,
}

#[derive(Debug, Clone)]
pub struct SectorDet {
    pub raw: f64,
    /// Where the curvature jumps in the half period.
    pub(crate) jumps: Vec<Jump>,
    /// Error bar stored with [`SectorDet::raw`].
    ///
    /// On the Neville path this is the truncation piece of the certified
    /// extrapolant of `ln D_B + ln D_C`, or its rounding floor where that is
    /// larger, plus the projected-column log-determinant bound of that level.
    /// Those parts are added with upward rounding. It exceeds the requested
    /// tolerance where the floor does. On the chirp log-domain path
    /// ([`sector_ratio_logdomain`]) the stored bar is half the last accepted
    /// gap, and that path adds neither a floor nor a column term.
    pub bar: f64,
    /// Part of [`SectorDet::bar`] charged for the continuum remainder: what
    /// the finitely many time steps leave of the determinant at `h = 0`.
    ///
    /// It is an estimate and not a bound. It takes the later gaps of the
    /// Neville table to contract at least as fast as the slowest of the
    /// contractions already seen. The rest of the bar is the rounding floor
    /// above this part and the column term.
    pub continuum_estimate: f64,
    /// What the time steps surely leave, by the part of the newest gap that
    /// rounding cannot make. [`SectorDet::continuum_estimate`] widens that gap
    /// by the rounding instead, and is as large as the bar where the gap is
    /// nothing but rounding.
    pub step_estimate: f64,
    /// Part of [`SectorDet::bar`] that the noise of the products sets, at most
    /// [`PRODUCT_NOISE_LIMIT`] unless [`SectorOptions::behind_a_fit`] or
    /// [`SectorOptions::noisy_forces`]. Zero where the table converged without
    /// it and no stored Hessian carries it.
    pub noise: f64,
    /// What the orbit's own unstable mode adds to the error that the time steps leave
    /// between their nodes. It is no part of [`SectorDet::bar`]: on a cold path the
    /// mode can respond a hundred times as much as the others, and steps short enough
    /// to show that a smooth curvature does not need them cost more than they tell.
    pub unstable_mode: f64,
    pub products: u64,
    pub levels: usize,
    pub coarse_steps: usize,
    /// Spectral condition number `σ_max / σ_min` of the finest-level reduced
    /// Dirichlet Wronskian block at `τ*`.
    ///
    /// Absent on the chirp log-domain determinant, which does not form that
    /// Störmer block. An accepted determinant does not carry `NaN` here.
    pub dirichlet_cond: Option<f64>,
    /// Spectral condition number `σ_max / σ_min` of the finest-level reduced
    /// Neumann Wronskian block at `τ*` (`A_N` on the removal route, or the
    /// transverse block `M_00` on the Fairgrieve–Jepson route).
    ///
    /// Absent on the chirp log-domain determinant.
    pub neumann_cond: Option<f64>,
    /// Magnitude of the finest-level 1D deflated kink Schur complement at `τ*`
    /// (`|Σ_FJ|` on the Fairgrieve–Jepson route, or `σ_min(A_N)` on the removal
    /// route).
    ///
    /// Absent on the chirp log-domain determinant.
    pub kink_schur_abs: Option<f64>,
    /// What [`Pes::independent_product`] does to [`SectorDet::raw`]. `None`
    /// for a surface without it, on the chirp log-domain determinant, and
    /// where [`SectorDet::noise`] holds that change. The error says why the
    /// measurement failed.
    pub product_change: Option<Result<ProductChange, String>>,
    /// What the image of the first leg does to [`SectorDet::raw`] in the place
    /// of the second leg. Zero where both legs were propagated. It is no part
    /// of [`SectorDet::bar`].
    pub reflection_error: f64,
}

/// Change of a determinant when its products come from other evaluations, such
/// as differences of forces with half the step.
///
/// The first levels of the table are propagated again, with the same points
/// and the same extrapolation. The errors of the time steps nearly cancel in
/// the change, and every product counts along the column that it is taken for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProductChange {
    /// Change of [`SectorDet::raw`] with its sign.
    pub change: f64,
    /// How far `change` may still move at the levels that were not repeated.
    pub spread: f64,
}

/// Share of the tolerance below which the first level alone is enough.
const FIRST_LEVEL_SHARE: f64 = 0.01;
/// Spread of the change of the first level alone, over its size.
const FIRST_LEVEL_SPREAD: f64 = 10.0;
/// Levels at which the reflected determinant is compared with both legs
/// propagated. Two do not show an asymmetry of the path in cosines that the
/// first level does not resolve.
const REFLECTION_LEVELS: usize = 3;
/// Margin of [`ProductChange::size`]. With it the error was above the size in 5
/// of 927 separable models at tight tolerance, all below 4e-7 and by at most
/// 1.5 times.
const PRODUCT_CHANGE_MARGIN: f64 = 1.25;

impl ProductChange {
    /// `changes` are those of `ln D_B + ln D_C` on the first levels.
    fn of(changes: &[f64]) -> Option<Self> {
        let [first, rest @ ..] = changes else {
            return None;
        };
        let first = -0.5 * first;
        let (change, spread) = match rest {
            [] => (first, FIRST_LEVEL_SPREAD * first.abs()),
            // The extrapolation of the levels `h` and `h / 2`.
            [second, ..] => {
                let second = -0.5 * second;
                let change = second + (second - first) / 3.0;
                (change, 2.0 * (change - first).abs())
            }
        };
        Some(Self { change, spread })
    }

    /// Size of the change of `ln κ`, where `saddle` is that of the part of the
    /// saddle. The saddle often cancels most of the determinant, so the two are
    /// added before the size is taken.
    pub(crate) fn size(self, saddle: f64) -> f64 {
        PRODUCT_CHANGE_MARGIN * ((self.change + saddle).abs() + self.spread)
    }
}

#[derive(Clone)]
struct AnalyticStep {
    duration: f64,
    values: Vec<f64>,
    vectors: Vec<f64>,
}

struct PropagatedFrame {
    y: Vec<Vec<TwoFloat>>,
    p: Vec<Vec<TwoFloat>>,
    log_det: TwoFloat,
}

#[derive(Clone)]
struct CurvatureSample {
    matrix: Vec<f64>,
    symmetry_bar: f64,
}

struct CurvatureCell {
    start: f64,
    end: f64,
    bar: f64,
    steps: Vec<AnalyticStep>,
}

/// Forman derivatives of a primed determinant along one parameter.
///
/// If `L(s)` is the supplied symmetric operator, `K(s)` is its orthogonal
/// kernel projector, and `B = L + K`, these are the derivatives of
/// `log det B = log det' L`:
///
/// ```text
/// d  log det' L = Tr(B^-1 B')
/// d² log det' L = Tr(B^-1 B'' - B^-1 B' B^-1 B').
/// ```
///
/// This is an algebraic tangent trace, not a finite difference of
/// determinants. Derivatives of the moving kernel projector and of the
/// zero-mode Gram/Jacobian are explicit inputs.
#[derive(Debug, Clone)]
pub struct FormanTangentTrace {
    pub first: f64,
    pub second: f64,
    /// Absolute forward enclosure for `first`.
    pub first_bar: f64,
    /// Absolute forward enclosure for `second`.
    pub second_bar: f64,
    /// Upper bound on `κ∞(L + K)`.
    pub condition_upper: f64,
    /// Arithmetic enclosure used to certify that the supplied columns are
    /// in the kernel of `operator`.
    pub kernel_roundoff: f64,
}

pub struct FormanTangentProblem<'a> {
    pub operator: &'a [f64],
    pub first_tangent: &'a [f64],
    pub second_tangent: &'a [f64],
    /// Orthogonal projector onto `ker operator`.
    pub kernel_projector: &'a [f64],
    pub kernel_projector_first: &'a [f64],
    pub kernel_projector_second: &'a [f64],
    /// Derivatives of the logarithm of the zero-mode Gram/Jacobian factor.
    pub log_gram_first: f64,
    pub log_gram_second: f64,
    pub n: usize,
    pub rank: usize,
}

fn solve_columns(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, SiError> {
    linalg::solve_columns(a, n, b, n)
}

fn rounding_gamma(operations: usize) -> Result<f64, SiError> {
    let product = operations as f64 * f64::EPSILON;
    if product >= 1.0 {
        return Err(SiError::runtime(
            "Forman arithmetic enclosure could not be formed",
        ));
    }
    Ok(product / (1.0 - product))
}

fn matrix_inf_norm(a: &[f64], n: usize) -> f64 {
    let mut norm = 0.0;
    for i in 0..n {
        let mut row = 0.0;
        for j in 0..n {
            row += a[i * n + j].abs();
        }
        if row > norm {
            norm = row;
        }
    }
    norm
}

fn matrix_inf_upper(a: &[f64], n: usize) -> Result<f64, SiError> {
    Ok(matrix_inf_norm(a, n) * (1.0 + rounding_gamma(n)?))
}

fn certify_symmetric(a: &[f64], n: usize, name: &str) -> Result<(), SiError> {
    let gamma = rounding_gamma(1)?;
    let mut residual = 0.0;
    let mut bar = 0.0;
    for i in 0..n {
        let mut residual_row = 0.0;
        let mut bar_row = 0.0;
        for j in 0..n {
            residual_row += (a[i * n + j] - a[j * n + i]).abs();
            bar_row += gamma * (a[i * n + j].abs() + a[j * n + i].abs());
        }
        residual_row *= 1.0 + rounding_gamma(n)?;
        bar_row *= 1.0 + rounding_gamma(n)?;
        if residual_row > residual {
            residual = residual_row;
        }
        if bar_row > bar {
            bar = bar_row;
        }
    }
    if residual > bar {
        return Err(SiError::value(format!(
            "Forman {name} symmetry residual {residual:.6e} exceeds arithmetic enclosure {bar:.6e}"
        )));
    }
    Ok(())
}

fn certify_tangent_identities(problem: &FormanTangentProblem<'_>) -> Result<(), SiError> {
    let n = problem.n;
    let k = problem.kernel_projector;
    let k1 = problem.kernel_projector_first;
    let k2 = problem.kernel_projector_second;
    let l = problem.operator;
    let l1 = problem.first_tangent;
    let l2 = problem.second_tangent;
    let gamma_first = rounding_gamma(
        n.checked_mul(4)
            .and_then(|value| value.checked_add(2))
            .ok_or_else(|| SiError::runtime("Forman operation count overflowed"))?,
    )?;
    let gamma_second = rounding_gamma(
        n.checked_mul(7)
            .and_then(|value| value.checked_add(3))
            .ok_or_else(|| SiError::runtime("Forman operation count overflowed"))?,
    )?;
    let mut k1_residual = 0.0;
    let mut k1_bar = 0.0;
    let mut k2_residual = 0.0;
    let mut k2_bar = 0.0;
    let mut l1_residual = 0.0;
    let mut l1_bar = 0.0;
    let mut l2_residual = 0.0;
    let mut l2_bar = 0.0;
    for i in 0..n {
        let mut k1_residual_row = 0.0;
        let mut k1_bar_row = 0.0;
        let mut k2_residual_row = 0.0;
        let mut k2_bar_row = 0.0;
        let mut l1_residual_row = 0.0;
        let mut l1_bar_row = 0.0;
        let mut l2_residual_row = 0.0;
        let mut l2_bar_row = 0.0;
        for j in 0..n {
            let mut k1_value = k1[i * n + j];
            let mut k1_scale = k1_value.abs();
            let mut k2_value = k2[i * n + j];
            let mut k2_scale = k2_value.abs();
            let mut l1_value = 0.0;
            let mut l1_scale = 0.0;
            let mut l2_value = 0.0;
            let mut l2_scale = 0.0;
            for q in 0..n {
                let k1_left = k1[i * n + q] * k[q * n + j];
                let k1_right = k[i * n + q] * k1[q * n + j];
                k1_value -= k1_left + k1_right;
                k1_scale += k1_left.abs() + k1_right.abs();

                let k2_left = k2[i * n + q] * k[q * n + j];
                let k1_square = 2.0 * k1[i * n + q] * k1[q * n + j];
                let k2_right = k[i * n + q] * k2[q * n + j];
                k2_value -= k2_left + k1_square + k2_right;
                k2_scale += k2_left.abs() + k1_square.abs() + k2_right.abs();

                let l1_left = l1[i * n + q] * k[q * n + j];
                let l1_right = l[i * n + q] * k1[q * n + j];
                l1_value += l1_left + l1_right;
                l1_scale += l1_left.abs() + l1_right.abs();

                let l2_left = l2[i * n + q] * k[q * n + j];
                let l1_cross = 2.0 * l1[i * n + q] * k1[q * n + j];
                let l2_right = l[i * n + q] * k2[q * n + j];
                l2_value += l2_left + l1_cross + l2_right;
                l2_scale += l2_left.abs() + l1_cross.abs() + l2_right.abs();
            }
            k1_residual_row += k1_value.abs();
            k1_bar_row += gamma_first * k1_scale;
            k2_residual_row += k2_value.abs();
            k2_bar_row += gamma_second * k2_scale;
            l1_residual_row += l1_value.abs();
            l1_bar_row += gamma_first * l1_scale;
            l2_residual_row += l2_value.abs();
            l2_bar_row += gamma_second * l2_scale;
        }
        let row_rounding = 1.0 + rounding_gamma(n)?;
        k1_residual_row *= row_rounding;
        k1_bar_row *= row_rounding;
        k2_residual_row *= row_rounding;
        k2_bar_row *= row_rounding;
        l1_residual_row *= row_rounding;
        l1_bar_row *= row_rounding;
        l2_residual_row *= row_rounding;
        l2_bar_row *= row_rounding;
        for (row, total) in [
            (k1_residual_row, &mut k1_residual),
            (k1_bar_row, &mut k1_bar),
            (k2_residual_row, &mut k2_residual),
            (k2_bar_row, &mut k2_bar),
            (l1_residual_row, &mut l1_residual),
            (l1_bar_row, &mut l1_bar),
            (l2_residual_row, &mut l2_residual),
            (l2_bar_row, &mut l2_bar),
        ] {
            if row > *total {
                *total = row;
            }
        }
    }
    for (name, residual, bar) in [
        ("K' = K'K + KK'", k1_residual, k1_bar),
        ("K'' = K''K + 2(K')² + KK''", k2_residual, k2_bar),
        ("L'K + LK' = 0", l1_residual, l1_bar),
        ("L''K + 2L'K' + LK'' = 0", l2_residual, l2_bar),
    ] {
        if residual > bar {
            return Err(SiError::value(format!(
                "Forman identity {name} residual {residual:.6e} exceeds arithmetic enclosure {bar:.6e}"
            )));
        }
    }
    Ok(())
}

struct SolveEnclosure {
    inverse_upper: f64,
    condition_upper: f64,
}

fn inverse_enclosure(
    bordered: &[f64],
    bordered_addition_bar: f64,
    n: usize,
) -> Result<SolveEnclosure, SiError> {
    let identity = linalg::eye(n);
    let inverse = solve_columns(bordered, &identity, n)?;
    let inverse_norm = matrix_inf_upper(&inverse, n)?;
    let gamma = rounding_gamma(
        n.checked_mul(2)
            .and_then(|value| value.checked_add(2))
            .ok_or_else(|| SiError::runtime("Forman operation count overflowed"))?,
    )?;
    let mut residual_upper = 0.0;
    for i in 0..n {
        let mut row = 0.0;
        for j in 0..n {
            let mut value: f64 = if i == j { 1.0 } else { 0.0 };
            let mut scale = value.abs();
            for q in 0..n {
                let product = bordered[i * n + q] * inverse[q * n + j];
                value -= product;
                scale += product.abs();
            }
            row += value.abs() + gamma * scale;
        }
        let row_upper = row * (1.0 + rounding_gamma(n)?);
        if row_upper > residual_upper {
            residual_upper = row_upper;
        }
    }
    residual_upper =
        (residual_upper + bordered_addition_bar * inverse_norm) * (1.0 + rounding_gamma(2)?);
    if residual_upper >= 1.0 {
        return Err(SiError::runtime(format!(
            "Forman bordered inverse residual {residual_upper:.6e} does not certify invertibility"
        )));
    }
    let division_roundoff = 1.0 + rounding_gamma(2)?;
    let inverse_upper = inverse_norm / (1.0 - residual_upper) * division_roundoff;
    let bordered_upper =
        (matrix_inf_upper(bordered, n)? + bordered_addition_bar) * (1.0 + rounding_gamma(1)?);
    let condition_upper = bordered_upper * inverse_upper * division_roundoff;
    Ok(SolveEnclosure {
        inverse_upper,
        condition_upper,
    })
}

fn solved_matrix_enclosure(
    bordered: &[f64],
    rhs: &[f64],
    solved: &[f64],
    bordered_addition_bar: f64,
    rhs_addition_bar: f64,
    inverse_upper: f64,
    n: usize,
) -> Result<f64, SiError> {
    let gamma = rounding_gamma(
        n.checked_mul(2)
            .and_then(|value| value.checked_add(2))
            .ok_or_else(|| SiError::runtime("Forman operation count overflowed"))?,
    )?;
    let solved_norm = matrix_inf_upper(solved, n)?;
    let mut residual_upper = 0.0;
    for i in 0..n {
        let mut row = 0.0;
        for j in 0..n {
            let mut value = rhs[i * n + j];
            let mut scale = value.abs();
            for q in 0..n {
                let product = bordered[i * n + q] * solved[q * n + j];
                value -= product;
                scale += product.abs();
            }
            row += value.abs() + gamma * scale;
        }
        let row_upper = row * (1.0 + rounding_gamma(n)?);
        if row_upper > residual_upper {
            residual_upper = row_upper;
        }
    }
    residual_upper = (residual_upper + rhs_addition_bar + bordered_addition_bar * solved_norm)
        * (1.0 + rounding_gamma(3)?);
    let multiplication_roundoff = 1.0 + rounding_gamma(1)?;
    let error = inverse_upper * residual_upper * multiplication_roundoff;
    if !error.is_finite() {
        return Err(SiError::runtime(
            "Forman solve forward enclosure was not finite",
        ));
    }
    Ok(error)
}

fn matrix_addition_bar(a: &[f64], b: &[f64], n: usize) -> Result<f64, SiError> {
    let gamma = rounding_gamma(1)?;
    let mut bar = 0.0;
    for i in 0..n {
        let mut row = 0.0;
        for j in 0..n {
            row += gamma * (a[i * n + j].abs() + b[i * n + j].abs());
        }
        if row > bar {
            bar = row;
        }
    }
    Ok(bar)
}

fn trace_enclosure(matrix: &[f64], matrix_bar: f64, n: usize) -> Result<(f64, f64), SiError> {
    let mut trace = 0.0;
    let mut scale = 0.0;
    for i in 0..n {
        trace += matrix[i * n + i];
        scale += matrix[i * n + i].abs();
    }
    let bar = (n as f64 * matrix_bar + rounding_gamma(n)? * scale) * (1.0 + rounding_gamma(2)?);
    Ok((trace, bar))
}

fn quadratic_trace_enclosure(
    matrix: &[f64],
    matrix_bar: f64,
    n: usize,
) -> Result<(f64, f64), SiError> {
    let mut value = 0.0;
    let mut scale = 0.0;
    for i in 0..n {
        for j in 0..n {
            let product = matrix[i * n + j] * matrix[j * n + i];
            value += product;
            scale += product.abs();
        }
    }
    let operations = n
        .checked_mul(n)
        .and_then(|count| count.checked_mul(2))
        .ok_or_else(|| SiError::runtime("Forman operation count overflowed"))?;
    let matrix_norm = matrix_inf_upper(matrix, n)?;
    let propagated = n as f64 * (2.0 * matrix_norm * matrix_bar + matrix_bar * matrix_bar);
    let bar = (propagated + rounding_gamma(operations)? * scale) * (1.0 + rounding_gamma(2)?);
    Ok((value, bar))
}

/// Evaluate the first two Forman tangent traces with a moving kernel.
///
/// Projector idempotence and `L K = 0` are compared with forward-error
/// enclosures for length-`n` dot products. The Morse index is computed from
/// the inertia of the nonsingular border `L + K`; a non-unit index is a typed
/// [`SiError::Index`] refusal.
pub fn forman_tangent_trace(
    problem: FormanTangentProblem<'_>,
) -> Result<FormanTangentTrace, SiError> {
    let n = problem.n;
    let matrices = [
        problem.operator,
        problem.first_tangent,
        problem.second_tangent,
        problem.kernel_projector,
        problem.kernel_projector_first,
        problem.kernel_projector_second,
    ];
    if n == 0 || problem.rank >= n || matrices.iter().any(|matrix| matrix.len() != n * n) {
        return Err(SiError::value(
            "Forman operator, tangents, or kernel projector have incompatible shapes",
        ));
    }
    if matrices
        .iter()
        .flat_map(|matrix| matrix.iter())
        .chain([problem.log_gram_first, problem.log_gram_second].iter())
        .any(|x| !x.is_finite())
    {
        return Err(SiError::value("Forman inputs must be finite"));
    }
    certify_symmetric(problem.operator, n, "operator")?;
    certify_symmetric(problem.first_tangent, n, "first operator tangent")?;
    certify_symmetric(problem.second_tangent, n, "second operator tangent")?;
    certify_symmetric(problem.kernel_projector, n, "kernel projector")?;
    certify_symmetric(
        problem.kernel_projector_first,
        n,
        "first kernel-projector tangent",
    )?;
    certify_symmetric(
        problem.kernel_projector_second,
        n,
        "second kernel-projector tangent",
    )?;

    let neps = n as f64 * f64::EPSILON;
    if neps >= 1.0 {
        return Err(SiError::runtime(
            "Forman arithmetic enclosure could not be formed",
        ));
    }
    let gamma = neps / (1.0 - neps);
    let op_norm = problem.operator.iter().map(|x| x * x).sum::<f64>().sqrt();
    let projector_norm = problem
        .kernel_projector
        .iter()
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    let kernel_roundoff = gamma * op_norm * projector_norm;
    let projector_roundoff = gamma * (projector_norm * projector_norm + projector_norm);
    let projector_trace: f64 = (0..n).map(|i| problem.kernel_projector[i * n + i]).sum();
    let trace_roundoff = gamma
        * ((0..n)
            .map(|i| problem.kernel_projector[i * n + i].abs())
            .sum::<f64>()
            + problem.rank as f64);
    let trace_residual = (projector_trace - problem.rank as f64).abs();
    if trace_residual > trace_roundoff {
        return Err(SiError::runtime(format!(
            "Forman projector trace residual {trace_residual:.6e} exceeds arithmetic enclosure {trace_roundoff:.6e}"
        )));
    }
    let mut kernel_residual2 = 0.0;
    let mut projector_residual2 = 0.0;
    for i in 0..n {
        for j in 0..n {
            let mut value = 0.0;
            let mut idempotence = -problem.kernel_projector[i * n + j];
            for k in 0..n {
                value += problem.operator[i * n + k] * problem.kernel_projector[k * n + j];
                idempotence +=
                    problem.kernel_projector[i * n + k] * problem.kernel_projector[k * n + j];
            }
            kernel_residual2 += value * value;
            projector_residual2 += idempotence * idempotence;
        }
    }
    let kernel_residual = kernel_residual2.sqrt();
    if kernel_residual > kernel_roundoff {
        return Err(SiError::runtime(format!(
            "Forman kernel residual {kernel_residual:.6e} exceeds arithmetic enclosure {kernel_roundoff:.6e}"
        )));
    }
    let projector_residual = projector_residual2.sqrt();
    if projector_residual > projector_roundoff {
        return Err(SiError::runtime(format!(
            "Forman projector residual {projector_residual:.6e} exceeds arithmetic enclosure {projector_roundoff:.6e}"
        )));
    }
    certify_tangent_identities(&problem)?;

    let bordered: Vec<f64> = problem
        .operator
        .iter()
        .zip(problem.kernel_projector)
        .map(|(a, b)| a + b)
        .collect();
    let (_, morse_index) = linalg::ldl_logabs_inertia(&bordered, n, 0.0)?;
    if morse_index != 1 {
        return Err(SiError::index(1, morse_index));
    }
    let first_bordered: Vec<f64> = problem
        .first_tangent
        .iter()
        .zip(problem.kernel_projector_first)
        .map(|(a, b)| a + b)
        .collect();
    let second_bordered: Vec<f64> = problem
        .second_tangent
        .iter()
        .zip(problem.kernel_projector_second)
        .map(|(a, b)| a + b)
        .collect();
    let bordered_bar = matrix_addition_bar(problem.operator, problem.kernel_projector, n)?;
    let first_bordered_bar =
        matrix_addition_bar(problem.first_tangent, problem.kernel_projector_first, n)?;
    let second_bordered_bar =
        matrix_addition_bar(problem.second_tangent, problem.kernel_projector_second, n)?;
    let solve_enclosure = inverse_enclosure(&bordered, bordered_bar, n)?;
    let first_solved = solve_columns(&bordered, &first_bordered, n)?;
    let second_solved = solve_columns(&bordered, &second_bordered, n)?;
    let first_solved_bar = solved_matrix_enclosure(
        &bordered,
        &first_bordered,
        &first_solved,
        bordered_bar,
        first_bordered_bar,
        solve_enclosure.inverse_upper,
        n,
    )?;
    let second_solved_bar = solved_matrix_enclosure(
        &bordered,
        &second_bordered,
        &second_solved,
        bordered_bar,
        second_bordered_bar,
        solve_enclosure.inverse_upper,
        n,
    )?;
    let (first_trace, first_trace_bar) = trace_enclosure(&first_solved, first_solved_bar, n)?;
    let (linear_second, linear_second_bar) = trace_enclosure(&second_solved, second_solved_bar, n)?;
    let (quadratic, quadratic_bar) = quadratic_trace_enclosure(&first_solved, first_solved_bar, n)?;
    let first = first_trace + problem.log_gram_first;
    let second = linear_second - quadratic + problem.log_gram_second;
    let first_addition_bar =
        rounding_gamma(1)? * (first_trace.abs() + problem.log_gram_first.abs());
    let second_addition_bar = rounding_gamma(2)?
        * (linear_second.abs() + quadratic.abs() + problem.log_gram_second.abs());
    let first_bar =
        (kernel_roundoff + first_trace_bar + first_addition_bar) * (1.0 + rounding_gamma(3)?);
    let second_bar = (kernel_roundoff + linear_second_bar + quadratic_bar + second_addition_bar)
        * (1.0 + rounding_gamma(4)?);
    Ok(FormanTangentTrace {
        first,
        second,
        first_bar,
        second_bar,
        condition_upper: solve_enclosure.condition_upper,
        kernel_roundoff,
    })
}

struct PreciseBlock {
    prev: Vec<Vec<TwoFloat>>,
    cur: Vec<Vec<TwoFloat>>,
}

fn precise(value: TwoFloat) -> f64 {
    value.hi() + value.lo()
}

/// `ln |det A|` by partial-pivoted elimination without discarding low words.
pub(crate) fn log_abs_det_precise(mut a: Vec<TwoFloat>, n: usize) -> Result<TwoFloat, SiError> {
    if a.len() != n * n {
        return Err(SiError::value(
            "the precise determinant matrix has the wrong shape",
        ));
    }
    let mut log_abs = TwoFloat::from(0.0);
    for column in 0..n {
        let mut pivot = column;
        let mut pivot_abs = precise(a[column * n + column].abs());
        for row in (column + 1)..n {
            let candidate = precise(a[row * n + column].abs());
            if candidate > pivot_abs {
                pivot = row;
                pivot_abs = candidate;
            }
        }
        if pivot_abs.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
            || !pivot_abs.is_finite()
        {
            return Err(SiError::runtime(
                "the matched Wronskian lost a nonzero direction",
            ));
        }
        if pivot != column {
            for entry in 0..n {
                a.swap(column * n + entry, pivot * n + entry);
            }
        }
        let diagonal = a[column * n + column];
        log_abs += logarithm(diagonal.abs());
        for row in (column + 1)..n {
            let factor = quotient(a[row * n + column], diagonal);
            for entry in (column + 1)..n {
                a[row * n + entry] = a[row * n + entry] - factor * a[column * n + entry];
            }
        }
    }
    Ok(log_abs)
}

fn orthonormalise_precise(
    top: &mut [Vec<TwoFloat>],
    bottom: &mut [Vec<TwoFloat>],
) -> Result<TwoFloat, SiError> {
    let n = top.len();
    let mut log_det = TwoFloat::from(0.0);
    for j in 0..n {
        for _pass in 0..2 {
            for i in 0..j {
                let mut dot = TwoFloat::from(0.0);
                for a in 0..top[j].len() {
                    dot = dot + top[i][a] * top[j][a] + bottom[i][a] * bottom[j][a];
                }
                for a in 0..top[j].len() {
                    let (ti, bi) = (top[i][a], bottom[i][a]);
                    top[j][a] = top[j][a] - dot * ti;
                    bottom[j][a] = bottom[j][a] - dot * bi;
                }
            }
        }
        let mut norm2 = TwoFloat::from(0.0);
        for a in 0..top[j].len() {
            norm2 = norm2 + top[j][a] * top[j][a] + bottom[j][a] * bottom[j][a];
        }
        let norm = norm2.sqrt();
        let norm_f64 = precise(norm);
        if !(norm_f64 > 0.0) || !norm_f64.is_finite() {
            return Err(SiError::runtime(
                "a propagated fluctuation column collapsed",
            ));
        }
        log_det = log_det + logarithm(norm);
        for a in 0..top[j].len() {
            top[j][a] = quotient(top[j][a], norm);
            bottom[j][a] = quotient(bottom[j][a], norm);
        }
    }
    Ok(log_det)
}

struct Propagator<'p, 'a, X, P> {
    problem: &'p SectorProblem<'a, X>,
    pes: &'p mut P,
    products: u64,
    /// Take the products from [`Pes::independent_product`].
    independent: bool,
    /// How many of those failed and were replaced by the ordinary product.
    missing: usize,
    options: SectorOptions,
    quarter_reflection: Option<&'p [f64]>,
    /// [`Pes::generation`] the stored columns were built at.
    generation: u64,
    /// Restarts allowed after a generation change inside one column build.
    /// Copied from [`SectorOptions::curvature`].
    restart_limit: u32,
    /// Geometries retained at once. Derived from the column-byte budget.
    /// Zero means one entry does not fit, and products are evaluated fresh.
    column_slots: usize,
    /// Sum of the outward combination defects charged for cached products.
    /// An absolute error of the projected curvature image. It is not added
    /// to `ln D`. [`Self::ln_bar`] is that map.
    cache_bar: f64,
    /// Step length of the leg that is calling [`Self::curvature_shared`].
    step_h: f64,
    /// `|h|(|h|+1) δ` accumulated for the leg that is running.
    leg_sensitivity: f64,
    /// `|δ ln D|` from [`column_roundoff_ln_bound`], summed over matched sectors.
    ln_bar: f64,
    /// The curvature that the Neumann legs sampled. `None` where a frame did
    /// not give it back, and for the integrators that do not sample it at
    /// equal steps.
    record: Option<CurvatureRecord>,
    /// Insertion order of `projected`, oldest first. Eviction drops this end.
    order: VecDeque<Vec<u64>>,
    /// Projected curvature columns, keyed by the coordinate bits and the
    /// surface generation.
    projected: HashMap<Vec<u64>, Vec<Vec<f64>>>,
    /// First legs of the levels that [`Self::reflection_error`] takes again,
    /// by the surface generation, the panels and the sector.
    first_legs: HashMap<(u64, usize, bool), LegFrameWithInverse>,
}

/// Equal steps `h` from `start` on. A leg of the half period is one stretch,
/// or several that end where the curvature jumps.
#[derive(Debug, Clone, Copy)]
struct Stretch {
    start: f64,
    h: f64,
    steps: usize,
    /// Where the surface is read for the two end nodes: next to a jump on the
    /// side of this stretch, and at the node itself otherwise.
    ends: [f64; 2],
    /// Where products from differences of forces smear a jump or a corner at an
    /// end, the nodes behind the place in `ends` are continued from points in
    /// front of it, this far apart. Zero reads the nodes.
    clear: [f64; 2],
}

/// Points that a node in a smear is continued from.
const CONTINUED_FROM: usize = 4;

/// Differences of so many points and one more: the next order there.
const NEXT_ORDER: [f64; 5] = [1.0, -4.0, 6.0, -4.0, 1.0];

/// Times and weights of the readings at `from` and in steps of `back` from there
/// that give the value `beyond` steps on the other side of `from`.
fn continued(from: f64, back: f64, beyond: f64) -> Vec<(f64, f64)> {
    let points = || (0..CONTINUED_FROM).map(|at| at as f64);
    points()
        .map(|at| {
            let weight = points()
                .filter(|other| *other != at)
                .map(|other| (beyond + other) / (other - at))
                .product();
            (from + back * at, weight)
        })
        .collect()
}

impl Stretch {
    /// The same steps on the other leg of a path of the length `half` that is its own
    /// mirror image.
    fn mirrored(self, half: f64) -> Self {
        Self {
            start: half - self.start,
            h: -self.h,
            ends: self.ends.map(|end| half - end),
            ..self
        }
    }

    fn new(start: f64, h: f64, steps: usize) -> Self {
        Self {
            start,
            h,
            steps,
            ends: [start, start + h * steps as f64],
            clear: [0.0; 2],
        }
    }

    /// Times and weights of the readings that give the curvature at node `n`.
    fn readings(&self, n: usize) -> Vec<(f64, f64)> {
        let time = self.start + self.h * n as f64;
        for (end, way) in [-self.h.signum(), self.h.signum()].into_iter().enumerate() {
            let clear = self.clear[end];
            let beyond = (time - self.ends[end]) * way;
            if clear > 0.0 && beyond >= 0.0 {
                return continued(self.ends[end], -way * clear, beyond / clear);
            }
        }
        vec![(self.node(n), 1.0)]
    }

    /// Where the surface is read for node `n`.
    fn node(&self, n: usize) -> f64 {
        if n == 0 {
            self.ends[0]
        } else if n == self.steps {
            self.ends[1]
        } else {
            self.start + self.h * n as f64
        }
    }
}

/// The two legs of the half period, from its ends to the match at `τ*`.
#[derive(Clone)]
struct Legs {
    forward: Vec<Stretch>,
    backward: Vec<Stretch>,
}

impl Legs {
    /// The same legs with the steps of those of `other`, stretch by stretch from the
    /// start of the half period to its end.
    fn with_steps_of(mut self, other: &Self) -> Self {
        let count = |legs: &Self| legs.forward.len() + legs.backward.len();
        if count(&self) == count(other) {
            let like = other.forward.iter().chain(other.backward.iter().rev());
            let own = (self.forward.iter_mut()).chain(self.backward.iter_mut().rev());
            for (own, like) in own.zip(like) {
                own.h *= own.steps as f64 / like.steps as f64;
                own.steps = like.steps;
            }
        }
        self
    }

    fn uniform(half: f64, n_steps: usize, n_star: usize) -> Self {
        let h = half / n_steps as f64;
        Self {
            forward: vec![Stretch::new(0.0, h, n_star)],
            backward: vec![Stretch::new(half, -h, n_steps - n_star)],
        }
    }

    fn steps(&self) -> usize {
        let both = self.forward.iter().chain(&self.backward);
        both.map(|stretch| stretch.steps).sum()
    }

    /// The same legs with `finer` times as many panels.
    fn refined(&self, finer: usize) -> Self {
        let leg = |leg: &[Stretch]| {
            let finer = |stretch: &Stretch| Stretch {
                h: stretch.h / finer as f64,
                steps: stretch.steps * finer,
                ..*stretch
            };
            leg.iter().map(finer).collect()
        };
        Self {
            forward: leg(&self.forward),
            backward: leg(&self.backward),
        }
    }

    /// Whether the forward leg ends at `time`.
    fn meet_at(&self, time: f64) -> bool {
        self.forward.last().is_some_and(|last| {
            let end = last.start + last.h * last.steps as f64;
            (end - time).abs() <= 8.0 * f64::EPSILON * time
        })
    }

    /// Legs whose stretches end at the `jumps`, at `level` times the panels
    /// that `coarse` panels of the half period give each of them. All steps
    /// shrink as one over the level, so the table keeps its series in `h²`.
    fn split(half: f64, tau_star: f64, coarse: usize, level: usize, jumps: &[Jump]) -> Self {
        let leg = |from: f64, inside: Vec<&Jump>| {
            let ahead = tau_star > from;
            let sides = |jump: &Jump| {
                if ahead {
                    [jump.before, jump.after]
                } else {
                    [jump.after, jump.before]
                }
            };
            let (mut start, mut read, mut clear) = (from, from, 0.0);
            let mut stretches = Vec::with_capacity(inside.len() + 1);
            let meeting = jumps
                .iter()
                .find(|jump| jump.at == tau_star)
                .map_or(([tau_star; 2], 0.0), |jump| (sides(jump), jump.clear));
            let ends = inside
                .iter()
                .map(|jump| (jump.at, (sides(jump), jump.clear)))
                .chain(std::iter::once((tau_star, meeting)));
            for (end, ([near, far], next)) in ends {
                let panels = ((end - start).abs() / half * coarse as f64).ceil();
                let steps = (panels as usize).max(FEWEST_PANELS) * level;
                stretches.push(Stretch {
                    start,
                    h: (end - start) / steps as f64,
                    steps,
                    ends: [read, near],
                    clear: [clear, next],
                });
                (start, read, clear) = (end, far, next);
            }
            stretches
        };
        let mut backward: Vec<&Jump> = jumps.iter().filter(|jump| jump.at > tau_star).collect();
        backward.reverse();
        Self {
            forward: leg(
                0.0,
                jumps.iter().filter(|jump| jump.at < tau_star).collect(),
            ),
            backward: leg(half, backward),
        }
    }
}

/// `jumps` in the whole half period, where a `reflected` one has them in its
/// first half alone.
fn over_the_half(jumps: &[Jump], reflected: bool, half: f64) -> Vec<Jump> {
    let mut all = jumps.to_vec();
    if reflected {
        let image = |jump: &Jump| Jump {
            at: half - jump.at,
            before: half - jump.after,
            after: half - jump.before,
            ..jump.clone()
        };
        all.extend(jumps.iter().filter(|jump| 2.0 * jump.at != half).map(image));
        all.sort_by(|a, b| a.at.total_cmp(&b.at));
    }
    all
}

/// The times on both sides of `jump` on a path beside the one it was found on,
/// or `None` where there is none within `most`. `sides` are the curvatures before
/// and after it, and `curvature` is that of the other path.
fn jump_beside(
    jump: &Jump,
    sides: &[Vec<f64>; 2],
    curvature: &mut dyn FnMut(f64) -> Result<Vec<f64>, SiError>,
    most: f64,
    half: f64,
) -> Result<Option<[f64; 2]>, SiError> {
    /// First distance to look at, in distances between the two sides.
    const FIRST: f64 = 4.0;
    /// The next distance over the one before.
    const FURTHER: f64 = 8.0;
    /// Share of the distance down to which the place is halved.
    const CLOSE: f64 = 1e-3;
    let mut after = |tau: f64| -> Result<bool, SiError> {
        let value = curvature(tau)?;
        let [before, after] = [0, 1].map(|side| norm(&difference(&value, &sides[side])));
        Ok(after < before)
    };
    let mut reach = FIRST * (jump.after - jump.before);
    let (mut low, mut high) = loop {
        let (low, high) = ((jump.at - reach).max(0.0), (jump.at + reach).min(half));
        if !after(low)? && after(high)? {
            break (low, high);
        }
        reach *= FURTHER;
        if reach > most {
            return Ok(None);
        }
    };
    let least = CLOSE * (high - low);
    while high - low > least {
        let middle = 0.5 * (low + high);
        if after(middle)? {
            high = middle;
        } else {
            low = middle;
        }
    }
    Ok(Some([low, high]))
}

/// Panels of the coarsest level in the shortest stretch.
const FEWEST_PANELS: usize = 2;

/// A place in the half period where the curvature jumps.
#[derive(Debug, Clone)]
pub(crate) struct Jump {
    pub(crate) at: f64,
    /// The surface is read here for the side of the smaller times.
    before: f64,
    /// And here for the side of the larger times.
    after: f64,
    /// Spacing of the points outside a smear that continue the curvature to the
    /// nodes in it, or zero. See [`Stretch::clear`].
    clear: f64,
    /// Error of the ratio's logarithm from the distance between the two.
    error: f64,
    /// The most that the jump moves it with the node sum of the grid that showed
    /// the jump, if it stays between two nodes there.
    most: f64,
}

impl Jump {
    /// Whether the orbit between its turning points has both sides of the jump.
    fn is_inside(&self, half: f64) -> bool {
        self.before > 0.0 && self.after < half
    }
}

/// The curvature at the nodes of one stretch, in the order of its steps.
#[derive(Clone)]
struct StretchNodes {
    stretch: Stretch,
    values: Vec<Vec<f64>>,
}

/// The curvature that the legs of one level sampled.
struct CurvatureRecord {
    /// Trapezoidal sum over the nodes.
    sum: Vec<f64>,
    /// `None` where the samples do not fit [`RECORDED_BYTES`].
    nodes: Option<Vec<StretchNodes>>,
}

/// Payload of the samples kept for the search for jumps.
const RECORDED_BYTES: usize = 1 << 26;

impl CurvatureRecord {
    fn new(dim: usize) -> Self {
        Self {
            sum: vec![0.0; dim * dim],
            nodes: Some(Vec::new()),
        }
    }

    fn add(&mut self, weight: f64, omega: Vec<f64>) {
        for (total, value) in self.sum.iter_mut().zip(&omega) {
            *total += weight * value;
        }
        let bytes = std::mem::size_of_val(&omega[..]);
        let Some(nodes) = &mut self.nodes else { return };
        let kept: usize = nodes.iter().map(|stretch| stretch.values.len()).sum();
        if bytes.saturating_mul(kept + 1) > RECORDED_BYTES {
            self.nodes = None;
        } else if let Some(stretch) = nodes.last_mut() {
            stretch.values.push(omega);
        }
    }

    /// The nodes of the first leg and those of the second one, which `reflection` turns
    /// them into, over the half period `half`. Their sum is that of the first leg.
    fn with_the_mirrored_leg(&self, reflection: &[f64], half: f64) -> Result<Self, SiError> {
        let mut nodes = self.nodes.clone();
        if let Some(nodes) = &mut nodes {
            for at in 0..nodes.len() {
                let StretchNodes { stretch, values } = &nodes[at];
                let values: Vec<&[f64]> = values.iter().map(Vec::as_slice).collect();
                let turned = StretchNodes {
                    stretch: stretch.mirrored(half),
                    values: turned_nodes(&values, reflection)?,
                };
                nodes.push(turned);
            }
        }
        Ok(Self {
            sum: self.sum.clone(),
            nodes,
        })
    }

    /// Payload of the samples.
    fn bytes(&self) -> usize {
        let stretches = self.nodes.iter().flatten();
        let values = stretches.flat_map(|stretch| &stretch.values);
        values.map(|value| std::mem::size_of_val(&value[..])).sum()
    }

    /// What the ends of the stretches add to the node sum in the orders
    /// `h², h⁴, …` of their steps.
    ///
    /// A stretch does not end at turning points of a periodic curvature, so
    /// its node sum differs from the integral by the Euler–Maclaurin series of
    /// the odd derivatives at its ends. They are taken from the nodes there.
    fn end_terms(&self) -> Option<Vec<Vec<f64>>> {
        let mut terms = vec![vec![0.0; self.sum.len()]; EULER_MACLAURIN.len()];
        for StretchNodes { stretch, values } in self.nodes.as_ref()? {
            let count = values.len().min(MOST_END_NODES);
            let derivatives = derivative_weights(count);
            for (order, (term, series)) in terms.iter_mut().zip(EULER_MACLAURIN).enumerate() {
                let Some(weights) = derivatives.get(2 * order + 1) else {
                    continue;
                };
                for (at, weight) in weights.iter().enumerate() {
                    // The odd derivatives change sign with the direction.
                    let share = -series * weight * stretch.h.abs();
                    for end in [&values[at], &values[values.len() - 1 - at]] {
                        for (sum, value) in term.iter_mut().zip(end) {
                            *sum += share * value;
                        }
                    }
                }
            }
        }
        Some(terms)
    }
}

/// The records of all levels of one grid.
#[derive(Default)]
struct LevelRecords {
    /// Without their samples where those of all levels do not fit [`RECORDED_BYTES`].
    earlier: Vec<CurvatureRecord>,
    newest: Option<CurvatureRecord>,
}

impl LevelRecords {
    fn push(&mut self, record: Option<CurvatureRecord>) {
        let Some(mut before) = std::mem::replace(&mut self.newest, record) else {
            return;
        };
        let kept: usize = self.earlier.iter().map(CurvatureRecord::bytes).sum();
        if kept + before.bytes() > RECORDED_BYTES {
            before.nodes = None;
        }
        self.earlier.push(before);
    }
}

/// `B_{2m} / (2m)!`.
const EULER_MACLAURIN: [f64; 4] = [1.0 / 12.0, -1.0 / 720.0, 1.0 / 30_240.0, -1.0 / 1_209_600.0];

/// Nodes at the end of a stretch that give the derivatives there.
const MOST_END_NODES: usize = 11;

/// Weights of the values at `0, 1, …, count − 1` in the derivatives at zero,
/// one row for each order, of the polynomial through them.
fn derivative_weights(count: usize) -> Vec<Vec<f64>> {
    let mut rows = vec![vec![0.0; count]; count];
    for i in 0..count {
        // The Lagrange polynomial of node `i` by its powers.
        let mut powers = vec![1.0];
        for j in (0..count).filter(|j| *j != i) {
            let (root, scale) = (j as f64, i as f64 - j as f64);
            let mut next = vec![0.0; powers.len() + 1];
            for (k, power) in powers.iter().enumerate() {
                next[k + 1] += power / scale;
                next[k] -= power * root / scale;
            }
            powers = next;
        }
        let mut factorial = 1.0;
        for (order, power) in powers.iter().enumerate() {
            factorial *= order.max(1) as f64;
            rows[order][i] = factorial * power;
        }
    }
    rows
}

type LegFrameWithInverse = (
    Vec<Vec<TwoFloat>>,
    Vec<Vec<TwoFloat>>,
    TwoFloat,
    Vec<Vec<TwoFloat>>,
    Vec<f64>,
);
type StretchFrame = (Vec<Vec<TwoFloat>>, Vec<Vec<TwoFloat>>, TwoFloat);
type GridLeg = (
    Vec<Vec<TwoFloat>>,
    Vec<Vec<TwoFloat>>,
    Vec<Vec<TwoFloat>>,
    Vec<f64>,
);

fn orthonormalise_triple(
    top: &mut [Vec<TwoFloat>],
    bottom: &mut [Vec<TwoFloat>],
    aux: &mut [Vec<TwoFloat>],
    aux_log: &mut [f64],
) -> Result<TwoFloat, SiError> {
    let n = top.len();
    if aux_log.len() != n {
        return Err(SiError::value(
            "the inverse-growth scale does not match the frame",
        ));
    }
    let mut log_det = TwoFloat::from(0.0);
    for j in 0..n {
        for _pass in 0..2 {
            for i in 0..j {
                let mut dot = TwoFloat::from(0.0);
                for a in 0..top[j].len() {
                    dot = dot + top[i][a] * top[j][a] + bottom[i][a] * bottom[j][a];
                }
                for a in 0..top[j].len() {
                    let (ti, bi) = (top[i][a], bottom[i][a]);
                    top[j][a] -= dot * ti;
                    bottom[j][a] -= dot * bi;
                }
                absorb_inverse_axpy(aux, aux_log, j, i, dot)?;
            }
        }
        let mut norm2 = TwoFloat::from(0.0);
        for a in 0..top[j].len() {
            norm2 = norm2 + top[j][a] * top[j][a] + bottom[j][a] * bottom[j][a];
        }
        let norm = norm2.sqrt();
        let norm_f64 = precise(norm);
        if norm_f64.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !norm_f64.is_finite()
        {
            return Err(SiError::runtime(
                "a propagated fluctuation column collapsed",
            ));
        }
        log_det += logarithm(norm);
        for a in 0..top[j].len() {
            top[j][a] = quotient(top[j][a], norm);
            bottom[j][a] = quotient(bottom[j][a], norm);
        }
        absorb_inverse_norm(aux, aux_log, j, norm)?;
    }
    Ok(log_det)
}

/// `aux[j] -= coefficient * aux[i]`, with each column stored as
/// `mantissa * exp(log_scale)`. A zero coefficient is a no-op, including when
/// the source scale would otherwise replace the destination column. A zero
/// scale keeps the mantissa equal to the true column, so the unscaled update
/// is the plain product.
fn absorb_inverse_axpy(
    aux: &mut [Vec<TwoFloat>],
    aux_log: &mut [f64],
    j: usize,
    i: usize,
    coefficient: TwoFloat,
) -> Result<(), SiError> {
    if coefficient.hi() == 0.0 && coefficient.lo() == 0.0 {
        return Ok(());
    }
    let source = aux[i].clone();
    if aux_log[i] == 0.0 && aux_log[j] == 0.0 {
        for (slot, term) in aux[j].iter_mut().zip(&source) {
            *slot -= coefficient * *term;
        }
        return Ok(());
    }
    let delta = aux_log[i] - aux_log[j];
    if !delta.is_finite() {
        return Err(SiError::runtime("the inverse-growth scale overflowed"));
    }
    // TwoFloat carries about 106 bits. A scale gap past that leaves one term.
    if delta > 80.0 {
        for (slot, term) in aux[j].iter_mut().zip(&source) {
            *slot = -coefficient * *term;
            if !precise(*slot).is_finite() {
                return Err(SiError::runtime("the inverse-growth column was not finite"));
            }
        }
        aux_log[j] = aux_log[i];
        return Ok(());
    }
    if delta < -80.0 {
        return Ok(());
    }
    let factor = TwoFloat::from(delta.exp());
    if !precise(factor).is_finite() {
        return Err(SiError::runtime("the inverse-growth scale overflowed"));
    }
    for (slot, term) in aux[j].iter_mut().zip(&source) {
        *slot -= coefficient * *term * factor;
        if !precise(*slot).is_finite() {
            return Err(SiError::runtime("the inverse-growth column was not finite"));
        }
    }
    Ok(())
}

/// Divide inverse column `j` by `norm`. Ordinary division when the result
/// stays inside `(1e-200, 1e200]` and the column is still unscaled. Otherwise
/// the power of the norm moves into `aux_log`, leaving a mantissa of order one.
fn absorb_inverse_norm(
    aux: &mut [Vec<TwoFloat>],
    aux_log: &mut [f64],
    j: usize,
    norm: TwoFloat,
) -> Result<(), SiError> {
    let norm_f = precise(norm);
    if norm_f.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !norm_f.is_finite() {
        return Err(SiError::runtime(
            "a propagated fluctuation column collapsed",
        ));
    }
    let mut max_abs = 0.0_f64;
    for value in &aux[j] {
        let magnitude = precise(*value).abs();
        if !magnitude.is_finite() {
            return Err(SiError::runtime("the inverse-growth column was not finite"));
        }
        if magnitude > max_abs {
            max_abs = magnitude;
        }
    }
    if max_abs == 0.0 {
        return Ok(());
    }
    let predicted = max_abs / norm_f;
    if aux_log[j] == 0.0 && (1.0e-200..=1.0e200).contains(&predicted) {
        for value in &mut aux[j] {
            *value = quotient(*value, norm);
        }
        return Ok(());
    }
    let shift = if aux_log[j] == 0.0 {
        max_abs.ln() - norm_f.ln()
    } else {
        -norm_f.ln()
    };
    if !shift.is_finite() {
        return Err(SiError::runtime("the inverse-growth scale overflowed"));
    }
    if aux_log[j] == 0.0 {
        for value in &mut aux[j] {
            *value /= max_abs;
            if !precise(*value).is_finite() {
                return Err(SiError::runtime("the inverse-growth column was not finite"));
            }
        }
    }
    aux_log[j] += shift;
    if !aux_log[j].is_finite() {
        return Err(SiError::runtime("the inverse-growth scale overflowed"));
    }
    Ok(())
}

fn materialize_inverse(mantissa: TwoFloat, log_scale: f64) -> Result<TwoFloat, SiError> {
    if log_scale == 0.0 {
        return Ok(mantissa);
    }
    inverse_pair(mantissa, log_scale, TwoFloat::from(1.0), 0.0, 1.0)
}

/// `sign * left * right * exp(left_log + right_log)`. A zero pair of scales
/// is the plain product, so callers that still have unscaled columns should
/// keep their original fused update. A nonzero scale multiplies in the log
/// domain: the mantissa product can underflow to zero, or overflow, while
/// `exp(left_log + right_log)` brings the value back inside a finite `f64`.
fn inverse_pair(
    left: TwoFloat,
    left_log: f64,
    right: TwoFloat,
    right_log: f64,
    sign: f64,
) -> Result<TwoFloat, SiError> {
    if left_log == 0.0 && right_log == 0.0 {
        let product = left * right;
        let product_f = precise(product);
        if !product_f.is_finite() {
            return Err(SiError::runtime(
                "the inverse-growth product overflowed before cancellation",
            ));
        }
        return Ok(if sign < 0.0 { -product } else { product });
    }
    let left_f = precise(left);
    let right_f = precise(right);
    if !left_f.is_finite() || !right_f.is_finite() {
        return Err(SiError::runtime(
            "the inverse-growth product overflowed before cancellation",
        ));
    }
    if left_f == 0.0 || right_f == 0.0 {
        return Ok(TwoFloat::from(0.0));
    }
    // `f64::MAX.ln()` is the overflow boundary of a finite exponential.
    // A fixed 700 cutoff refuses products that an `f64` can still represent.
    let log_abs = left_log + right_log + left_f.abs().ln() + right_f.abs().ln();
    if !log_abs.is_finite() || log_abs > f64::MAX.ln() {
        return Err(SiError::runtime(
            "the inverse-growth product overflowed before cancellation",
        ));
    }
    let signed = sign * left_f.signum() * right_f.signum() * log_abs.exp();
    if !signed.is_finite() {
        return Err(SiError::runtime(
            "the inverse-growth product overflowed before cancellation",
        ));
    }
    Ok(TwoFloat::from(signed))
}

fn orthonormalise_quad(
    top: &mut [Vec<TwoFloat>],
    bottom: &mut [Vec<TwoFloat>],
    aux1: &mut [Vec<TwoFloat>],
    aux2: &mut [Vec<TwoFloat>],
    aux2_log: &mut [f64],
) -> Result<TwoFloat, SiError> {
    let n = top.len();
    if aux2_log.len() != n {
        return Err(SiError::value(
            "the inverse-growth scale does not match the frame",
        ));
    }
    let mut log_det = TwoFloat::from(0.0);
    for j in 0..n {
        for _pass in 0..2 {
            for i in 0..j {
                let mut dot = TwoFloat::from(0.0);
                for a in 0..top[j].len() {
                    dot += top[i][a] * top[j][a] + bottom[i][a] * bottom[j][a];
                }
                for a in 0..top[j].len() {
                    let (ti, bi, f1) = (top[i][a], bottom[i][a], aux1[i][a]);
                    top[j][a] -= dot * ti;
                    bottom[j][a] -= dot * bi;
                    aux1[j][a] -= dot * f1;
                }
                absorb_inverse_axpy(aux2, aux2_log, j, i, dot)?;
            }
        }
        let mut norm2 = TwoFloat::from(0.0);
        for a in 0..top[j].len() {
            norm2 += top[j][a] * top[j][a] + bottom[j][a] * bottom[j][a];
        }
        let norm = norm2.sqrt();
        let norm_f64 = precise(norm);
        if norm_f64.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !norm_f64.is_finite()
        {
            return Err(SiError::runtime(
                "a propagated fluctuation column collapsed",
            ));
        }
        log_det += logarithm(norm);
        for a in 0..top[j].len() {
            top[j][a] = quotient(top[j][a], norm);
            bottom[j][a] = quotient(bottom[j][a], norm);
            aux1[j][a] = quotient(aux1[j][a], norm);
        }
        absorb_inverse_norm(aux2, aux2_log, j, norm)?;
    }
    Ok(log_det)
}

fn aba_coefficients(kind: SymplecticIntegrator) -> (Vec<f64>, Vec<f64>) {
    match kind {
        SymplecticIntegrator::StormerTwoStep | SymplecticIntegrator::StormerVerlet => {
            (vec![0.5, 0.5], vec![1.0])
        }
        SymplecticIntegrator::Yoshida4 => {
            let w1 = 1.0 / (2.0 - 2.0_f64.cbrt());
            let w0 = 1.0 - 2.0 * w1;
            (
                vec![0.5 * w1, 0.5 * (w1 + w0), 0.5 * (w0 + w1), 0.5 * w1],
                vec![w1, w0, w1],
            )
        }
        SymplecticIntegrator::Suzuki4 => {
            let s1 = 1.0 / (4.0 - 4.0_f64.cbrt());
            let s0 = 1.0 - 4.0 * s1;
            (
                vec![0.5 * s1, s1, 0.5 * (s1 + s0), 0.5 * (s0 + s1), s1, 0.5 * s1],
                vec![s1, s1, s0, s1, s1],
            )
        }
        SymplecticIntegrator::Yoshida6 => {
            let w1 = -1.177_679_984_178_87;
            let w2 = 0.235_573_213_359_357;
            let w3 = 0.784_513_610_477_560;
            let w0 = 1.0 - 2.0 * (w1 + w2 + w3);
            (
                vec![
                    0.5 * w3,
                    0.5 * (w3 + w2),
                    0.5 * (w2 + w1),
                    0.5 * (w1 + w0),
                    0.5 * (w0 + w1),
                    0.5 * (w1 + w2),
                    0.5 * (w2 + w3),
                    0.5 * w3,
                ],
                vec![w3, w2, w1, w0, w1, w2, w3],
            )
        }
        SymplecticIntegrator::BlanesCasasMuruaOmf4 => {
            let a1 = 0.178_617_895_844_809_1;
            let a2 = -0.066_264_582_669_818_15;
            let a3 = 1.0 - 2.0 * (a1 + a2);
            let b1 = 0.712_341_831_062_606_3;
            let b2 = 0.5 - b1;
            (vec![a1, a2, a3, a2, a1], vec![b1, b2, b2, b1])
        }
        SymplecticIntegrator::ProcessedP3S4 => {
            let (_, a, b) = p3s4_parameters();
            (a.to_vec(), b.to_vec())
        }
        SymplecticIntegrator::GaussLegendre4 | SymplecticIntegrator::BlanesCasasMuruaSrkn6b => {
            (vec![], vec![])
        }
    }
}

fn p3s4_parameters() -> (f64, [f64; 4], [f64; 3]) {
    let mut u = 1.899_741_519_205_882_f64;
    for _ in 0..4 {
        let f = 24.0 * u * u * u - 60.0 * u * u + 30.0 * u - 5.0;
        let df = 72.0 * u * u - 120.0 * u + 30.0;
        u -= f / df;
    }
    let s = 1.0 - u;
    let p = 1.0 / (24.0 * u);
    let disc = (s * s - 4.0 * p).sqrt();
    let b1 = 0.5 * (s + disc);
    let a2 = 0.5 * (s - disc);
    let a1 = 0.5 - a2;
    let b2 = 1.0 - 2.0 * b1;
    let c_py = 2.0 * b1 * (1.0 - b1) * a2;
    let alpha = 0.5 * (c_py - 1.0 / 6.0);
    (alpha, [a1, a2, a2, a1], [b1, b2, b1])
}

/// How many geometries of `dim` columns fit in `budget` bytes of `f64` payload.
///
/// `dim == 0` has no payload and stores nothing. A positive dimension whose
/// `dim² · size_of::<f64>()` exceeds `budget`, or overflows `usize`, is
/// [`crate::BudgetRefusal::ColumnPayload`].
fn column_slots(dim: usize, budget: usize) -> Result<usize, SiError> {
    if dim == 0 {
        return Ok(0);
    }
    let Some(bytes) = dim
        .checked_mul(dim)
        .and_then(|cells| cells.checked_mul(std::mem::size_of::<f64>()))
    else {
        return Err(SiError::budget(crate::BudgetRefusal::ColumnPayload {
            bytes: None,
            budget,
        }));
    };
    if bytes > budget {
        return Err(SiError::budget(crate::BudgetRefusal::ColumnPayload {
            bytes: Some(bytes),
            budget,
        }));
    }
    Ok(budget / bytes)
}

fn combine_columns(columns: &[Vec<f64>], y: &[f64]) -> Result<Vec<f64>, SiError> {
    if columns.len() != y.len() || columns.iter().any(|column| column.len() != y.len()) {
        return Err(SiError::value("directional product length"));
    }
    let mut mixed = vec![0.0; y.len()];
    for (column, coeff) in columns.iter().zip(y) {
        for (slot, value) in mixed.iter_mut().zip(column) {
            *slot += *coeff * *value;
        }
    }
    for value in &mixed {
        if !value.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("projected curvature column"),
            });
        }
    }
    Ok(mixed)
}

fn vector_gap(left: &[f64], right: &[f64]) -> Result<f64, SiError> {
    if left.len() != right.len() {
        return Err(SiError::value("directional product length"));
    }
    let mut gap = 0.0_f64;
    for (left, right) in left.iter().zip(right) {
        gap = gap.hypot(*left - *right);
    }
    // A NaN gap is returned to the linearity probe. `partial_cmp` is `None`
    // there, and that arm refuses the columns. An overflowed gap is not a
    // finite defect the probe can price.
    if gap.is_nan() {
        return Ok(gap);
    }
    if !gap.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("projected curvature column gap"),
        });
    }
    Ok(gap)
}

fn vector_norm(values: &[f64]) -> Result<f64, SiError> {
    let mut norm = 0.0_f64;
    for value in values {
        if !value.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("projected curvature column"),
            });
        }
        norm = norm.hypot(*value);
    }
    if !norm.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("projected curvature column"),
        });
    }
    Ok(norm)
}

/// Outward defect of forming `columns · y`.
///
/// `γ_dim ‖|C| |y|‖` encloses the combination. `γ_{d²+d} ‖Cy‖`, counted
/// twice, encloses a dense Cartesian product in the stored columns and in
/// the combination. A computed gap of zero still pays the model. The model
/// is an absolute error of the projected vector, not a map onto `ln det`.
fn column_allowance(
    cartesian: usize,
    columns: &[Vec<f64>],
    y: &[f64],
    mixed: &[f64],
) -> Result<f64, SiError> {
    let dim = y.len();
    if columns.len() != dim || columns.iter().any(|column| column.len() != dim) {
        return Err(SiError::value("directional product length"));
    }
    let dot = crate::pes::gamma_n(dim)?;
    let terms = cartesian
        .saturating_mul(cartesian)
        .saturating_add(cartesian);
    let product = crate::pes::gamma_n(terms)?;
    let mut abs_row = 0.0_f64;
    for i in 0..dim {
        let mut row = 0.0_f64;
        for (column, coeff) in columns.iter().zip(y) {
            row += coeff.abs() * column[i].abs();
        }
        abs_row = abs_row.hypot(row);
    }
    let mixed_norm = vector_norm(mixed)?;
    let allowance = dot * abs_row + (2.0 * product) * mixed_norm;
    if allowance.is_finite() {
        Ok(allowance)
    } else {
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("projected curvature allowance"),
        })
    }
}

/// `|h|(|h| + 1)`, the factor from a force defect into the `(q, p)` frame.
///
/// Störmer adds `h² δ` to the position and reads the momentum from a
/// difference over `2h`, which contributes `|h| δ`. The sum is at most
/// `|h|(|h| + 1) δ`. A backward step uses the same absolute factor.
fn step_frame_scale(h: f64) -> Result<f64, SiError> {
    if !h.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("projected-column step"),
        });
    }
    let span = h.abs();
    let scale = span * (span + 1.0);
    if scale.is_finite() {
        Ok(scale)
    } else {
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("projected-column step scale"),
        })
    }
}

fn smallest_singular(values: &[f64]) -> Result<f64, SiError> {
    let mut sigma = f64::INFINITY;
    for value in values {
        if !(value.is_finite() && *value > 0.0) {
            return Err(SiError::runtime(
                "the matched Wronskian lost a nonzero direction",
            ));
        }
        if *value < sigma {
            sigma = *value;
        }
    }
    if sigma.is_finite() {
        Ok(sigma)
    } else {
        Err(SiError::runtime(
            "the matched Wronskian lost a nonzero direction",
        ))
    }
}

/// `|δ ln|det||` from a frame defect `injected` and the matched singular values.
///
/// `injected` is a 2-norm bound on the perturbation `E` of the reduced
/// Wronskian `A`: the sum of `|h|(|h|+1) δ` over the cached images of the
/// leg. Orthogonal compression does not increase that norm. An empty reduced
/// matrix (`kept == 0`) has `ln det = 0`, and the bound is the frame defect
/// itself. Otherwise `σ_min` is the smallest singular value of `A`.
/// `‖E‖₂ ≥ σ_min` can delete a singular direction, so the matched determinant
/// is refused. When `‖E‖₂ < σ_min`, every eigenvalue `λ` of `A^{-1} E`
/// satisfies `|λ| ≤ ρ < 1` with `ρ = ‖E‖₂/σ_min`, and
/// `|ln(1+λ)| ≤ −ln(1−ρ) ≤ ρ/(1−ρ)`. The reduced matrix has `kept`
/// eigenvalues, so `|δ ln|det A|| ≤ kept · ρ/(1−ρ)`. `ρ` and that quotient
/// are rounded upward and `1−ρ` downward, so the returned value is at least
/// the real bound. A ratio that rounding cannot show to be below one is the
/// singular refusal.
fn column_roundoff_ln_bound(injected: f64, sigma_min: f64, kept: usize) -> Result<f64, SiError> {
    if injected == 0.0 {
        return Ok(0.0);
    }
    if !(injected.is_finite() && injected > 0.0) {
        return Err(SiError::runtime(
            "the projected-column roundoff was not a positive finite defect",
        ));
    }
    if kept == 0 {
        return Ok(injected);
    }
    if !(sigma_min.is_finite() && sigma_min > injected) {
        return Err(SiError::runtime(
            "the matched determinant is singular at the projected-column roundoff",
        ));
    }
    let ratio = outward_div(injected, sigma_min);
    if !(ratio.is_finite() && ratio < 1.0) {
        return Err(SiError::runtime(
            "the matched determinant is singular at the projected-column roundoff",
        ));
    }
    let gap = outward_sub_down(1.0, ratio);
    if !(gap.is_finite() && gap > 0.0) {
        return Err(SiError::runtime(
            "the matched determinant is singular at the projected-column roundoff",
        ));
    }
    let slope = outward_div(ratio, gap);
    let count = kept as f64;
    if count as usize != kept {
        return Err(SiError::runtime(
            "the projected-column log-determinant bound overflowed",
        ));
    }
    let bound = outward_mul(count, slope);
    if bound.is_finite() && bound > 0.0 {
        Ok(bound)
    } else {
        Err(SiError::runtime(
            "the projected-column log-determinant bound overflowed",
        ))
    }
}

fn charge_removal_roundoff<X, P>(
    prop: &mut Propagator<'_, '_, X, P>,
    reduced: Option<&[TwoFloat]>,
    kept: usize,
) -> Result<(), SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let mut injected = prop.leg_sensitivity;
    if injected == 0.0 {
        return Ok(());
    }
    if !(injected.is_finite() && injected > 0.0) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("projected-column frame defect"),
        });
    }
    if prop.quarter_reflection.is_some() {
        injected *= 2.0;
        if !injected.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("reflected projected-column frame defect"),
            });
        }
    }
    let sigma_min = if kept == 0 {
        f64::INFINITY
    } else {
        let reduced = reduced.ok_or_else(|| {
            SiError::runtime("the projected-column roundoff lost the reduced Wronskian")
        })?;
        if kept == 1 {
            let sigma = precise(reduced[0].abs());
            if !(sigma.is_finite() && sigma > 0.0) {
                return Err(SiError::runtime(
                    "the matched Wronskian lost a nonzero direction",
                ));
            }
            sigma
        } else {
            let rounded: Vec<f64> = reduced.iter().copied().map(precise).collect();
            if rounded.iter().any(|value| !value.is_finite()) {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("reduced Wronskian"),
                });
            }
            let singular = linalg::svd_values(&rounded, kept, kept)?;
            certified_dgesdd_sigma_min(injected, &singular, kept)?
        }
    };
    let piece = column_roundoff_ln_bound(injected, sigma_min, kept)?;
    prop.ln_bar += piece;
    if prop.ln_bar.is_finite() {
        Ok(())
    } else {
        Err(SiError::runtime(
            "the projected-column log-determinant bound overflowed",
        ))
    }
}

/// Sum of the certified gap tail and the projected-column bound.
///
/// A negative part, a non-finite part, and a sum that overflows are refused.
/// The parts are nonnegative, and [`outward_add`] rounds the sum upward, so
/// a column piece below half an ulp of the tail still raises the stored bar.
fn summed_sector_bar(tail: f64, roundoff: f64) -> Result<f64, SiError> {
    if !tail.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("sector gap bar"),
        });
    }
    if !roundoff.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("projected-column roundoff"),
        });
    }
    if tail < 0.0 || roundoff < 0.0 {
        return Err(SiError::value("a sector bar part was negative"));
    }
    let sum = outward_add(tail, roundoff);
    if sum.is_finite() {
        Ok(sum)
    } else {
        Err(SiError::runtime("the sector determinant bar overflowed"))
    }
}

/// Leading factor in the `dgesdd` allowance `c · n · ε · σ_max`.
///
/// `linalg::svd_values` calls `dgesdd` with `jobz = 'N'`. Those singular
/// values belong to `A + E` with `‖E‖₂ ≤ p(n) ε ‖A‖₂`, and `p` grows with
/// `n` (Anderson, Bai, Bischof, Blackford, Demmel, Dongarra, Du Croz,
/// Greenbaum, Hammarling, McKenney and Sorensen, *LAPACK Users' Guide*,
/// third edition, §4.9). The guide's code fragment takes `p(n) = 1`, which
/// does not grow. This factor is the explicit linear coefficient: `p(n) = 16 n`.
/// Weyl's inequality then moves every singular value by at most that
/// allowance. The product uses an upper bound on the computed `σ_max` and
/// the subtraction is rounded down.
const SVD_DGESDD_BACKWARD_C: u32 = 16;

/// Lower bound on the smallest `dgesdd` singular value, priced only with a margin.
///
/// `values` come from [`linalg::svd_values`] on a `kept × kept` matrix. The
/// returned value is strictly above `injected`, and `injected / lower`
/// rounded upward is strictly below one. The column bound then uses this
/// value as `σ_min`. When that margin is absent the result is
/// [`SectorRefusal::Uncertified`].
fn certified_dgesdd_sigma_min(injected: f64, values: &[f64], kept: usize) -> Result<f64, SiError> {
    let sigma_min = smallest_singular(values)?;
    let mut sigma_max = 0.0_f64;
    for value in values {
        if *value > sigma_max {
            sigma_max = *value;
        }
    }
    let width = kept as f64;
    if width as usize != kept {
        return Err(SiError::sector(SectorRefusal::Uncertified {
            injected,
            lower: f64::NEG_INFINITY,
        }));
    }
    let scale = outward_mul(
        outward_mul(f64::from(SVD_DGESDD_BACKWARD_C), width),
        linalg::EPS,
    );
    let room = outward_sub_down(1.0, scale);
    if !(room.is_finite() && room > 0.0) {
        return Err(SiError::sector(SectorRefusal::Uncertified {
            injected,
            lower: f64::NEG_INFINITY,
        }));
    }
    let sigma_max_upper = outward_div(sigma_max, room);
    let allowance = outward_mul(scale, sigma_max_upper);
    let lower = outward_sub_down(sigma_min, allowance);
    let ratio = if lower.is_finite() && lower > 0.0 {
        outward_div(injected, lower)
    } else {
        f64::INFINITY
    };
    if lower.is_finite() && injected < lower && ratio.is_finite() && ratio < 1.0 {
        Ok(lower)
    } else {
        Err(SiError::sector(SectorRefusal::Uncertified {
            injected,
            lower,
        }))
    }
}

fn open_propagator<'p, 'a, X, P>(
    problem: &'p SectorProblem<'a, X>,
    pes: &'p mut P,
    options: SectorOptions,
    quarter_reflection: Option<&'p [f64]>,
) -> Result<Propagator<'p, 'a, X, P>, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let generation = pes.generation();
    // Columns are stored only for a surface that claims a linear product.
    // Charging the payload budget before that test refuses a determinant
    // that would never allocate the cache.
    let slots = if pes.linear_product() {
        column_slots(problem.dim, options.curvature.column_bytes)?
    } else {
        0
    };
    Ok(Propagator {
        problem,
        pes,
        products: 0,
        independent: false,
        missing: 0,
        options,
        quarter_reflection,
        generation,
        restart_limit: options.curvature.generation_restarts,
        column_slots: slots,
        cache_bar: 0.0,
        step_h: 0.0,
        leg_sensitivity: 0.0,
        ln_bar: 0.0,
        record: None,
        order: VecDeque::new(),
        projected: HashMap::new(),
        first_legs: HashMap::new(),
    })
}

impl<'p, 'a, X, P> Propagator<'p, 'a, X, P>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    /// Announce the next products along `directions`.
    fn expect<'v>(&mut self, x: &[f64], directions: impl Iterator<Item = &'v Vec<f64>>) {
        let mut pairs = directions.map(|v| (x.to_vec(), v.clone()));
        if self.independent {
            self.pes.expect_independent_products(&mut pairs);
        } else {
            self.pes.expect_products(&mut pairs);
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.products += 1;
        let product = if self.independent {
            match self.pes.independent_product(x, v) {
                Ok(product) => product.ok_or_else(|| {
                    SiError::runtime("the surface returned no independent Hessian product")
                })?,
                // The ordinary product passed here before. It hides the noise
                // of one sample among thousands.
                Err(_) if self.missing < MISSING_PRODUCTS => {
                    self.missing += 1;
                    self.pes.product(x, v)?
                }
                Err(error) => return Err(error),
            }
        } else {
            self.pes.product(x, v)?
        };
        if product.len() != self.problem.masses.len() {
            return Err(SiError::value("directional product length"));
        }
        Ok(product)
    }

    /// The displacement `M^{-1/2} E y` of every column of `ys`.
    fn directions(&self, ys: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let (dim, e) = (self.problem.dim, self.problem.basis);
        let along = |y: &Vec<f64>| -> Vec<f64> {
            let rows = self.problem.masses.iter().enumerate();
            rows.map(|(a, mass)| {
                let mut s = 0.0;
                for i in 0..dim {
                    s += e[a * dim + i] * y[i];
                }
                s / mass.sqrt()
            })
            .collect()
        };
        ys.iter().map(along).collect()
    }

    /// `Eᵀ M^{-1/2} H(x) M^{-1/2} E y` for every column of `ys`.
    fn curvature(&mut self, x: &[f64], ys: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, SiError> {
        let d = self.problem.masses.len();
        let dim = self.problem.dim;
        let e = self.problem.basis;
        let mut out = Vec::with_capacity(ys.len());
        let directions = self.directions(ys);
        self.expect(x, directions.iter());
        for v in &directions {
            let hv = self.product(x, v)?;
            let mut w = vec![0.0; dim];
            for i in 0..dim {
                let mut s = 0.0;
                for a in 0..d {
                    s += e[a * dim + i] * hv[a] / self.problem.masses[a].sqrt();
                }
                w[i] = s;
            }
            out.push(w);
        }
        Ok(out)
    }

    fn drop_columns(&mut self, generation: u64) {
        self.projected.clear();
        self.order.clear();
        self.generation = generation;
    }

    /// Columns of the projected curvature, one directional product per
    /// coordinate. A geometry is stored only when [`Pes::linear_product`] is
    /// true and a mixed direction reproduces the linear combination inside
    /// [`column_allowance`]. The generation token is part of the key.
    fn projected_columns(&mut self, x: &[f64]) -> Result<Vec<Vec<f64>>, SiError> {
        let mut restarts = 0u64;
        loop {
            let generation = self.pes.generation();
            if generation != self.generation {
                self.drop_columns(generation);
            }
            let mut key = Vec::with_capacity(x.len() + 1);
            key.push(generation);
            key.extend(x.iter().map(|value| value.to_bits()));
            if let Some(columns) = self.projected.get(&key) {
                return Ok(columns.clone());
            }
            let dim = self.problem.dim;
            let eyes = identity_columns(dim, 1.0);
            let columns = self.curvature(x, &eyes)?;
            let probe = vec![1.0; dim];
            let fresh = self.curvature(x, std::slice::from_ref(&probe))?;
            let after = self.pes.generation();
            if after != generation {
                // The columns mix two fits. Drop them and read the settled surface.
                // A static surface never reaches this branch, so a cap of zero
                // still builds its columns. Only a real restart is counted.
                self.drop_columns(after);
                restarts = restarts.checked_add(1).ok_or_else(|| {
                    SiError::budget(crate::BudgetRefusal::GenerationRestarts {
                        restarts: u64::MAX,
                        limit: self.restart_limit,
                    })
                })?;
                if restarts > u64::from(self.restart_limit) {
                    return Err(SiError::budget(crate::BudgetRefusal::GenerationRestarts {
                        restarts,
                        limit: self.restart_limit,
                    }));
                }
                continue;
            }
            let mixed = combine_columns(&columns, &probe)?;
            let fresh_row = fresh
                .first()
                .ok_or_else(|| SiError::runtime("a projected curvature probe was empty"))?;
            let gap = vector_gap(fresh_row, &mixed)?;
            let allowance = column_allowance(self.problem.masses.len(), &columns, &probe, &mixed)?;
            // `None` is a NaN comparison. Dropping it would store the columns.
            if matches!(
                gap.partial_cmp(&allowance),
                None | Some(std::cmp::Ordering::Greater)
            ) {
                return Err(SiError::InconsistentCurvature { gap, allowance });
            }
            self.remember(key, columns.clone());
            return Ok(columns);
        }
    }

    fn remember(&mut self, key: Vec<u64>, columns: Vec<Vec<f64>>) {
        if self.column_slots == 0 {
            return;
        }
        if self.order.len() >= self.column_slots {
            if let Some(oldest) = self.order.pop_front() {
                self.projected.remove(&oldest);
            }
        }
        self.order.push_back(key.clone());
        self.projected.insert(key, columns);
    }

    /// `Eᵀ M^{-1/2} H M^{-1/2} E y` for every column.
    ///
    /// A surface that does not claim a linear product is evaluated afresh.
    /// Zero slots means the caller disabled storage. A linear surface whose
    /// payload does not fit is refused when the propagator is built, so this
    /// function does not see that case as an empty cache. A surface that
    /// claims a linear product and fails the probe returns
    /// [`SiError::InconsistentCurvature`] and does not serve the columns.
    /// Each cached combination adds its outward defect to `cache_bar` and
    /// `|h|(|h|+1)` times that defect to `leg_sensitivity`.
    fn curvature_shared(&mut self, x: &[f64], ys: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, SiError> {
        if !self.pes.linear_product() || self.column_slots == 0 {
            return self.curvature(x, ys);
        }
        let operator = self.projected_columns(x)?;
        let mut out = Vec::with_capacity(ys.len());
        for y in ys {
            if y.len() != operator.len() {
                return Err(SiError::value("directional product length"));
            }
            let mixed = combine_columns(&operator, y)?;
            let allowance = column_allowance(self.problem.masses.len(), &operator, y, &mixed)?;
            self.cache_bar += allowance;
            if !self.cache_bar.is_finite() {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("projected curvature bar"),
                });
            }
            let scale = step_frame_scale(self.step_h)?;
            let injected = scale * allowance;
            if !injected.is_finite() {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("projected-column frame defect"),
                });
            }
            self.leg_sensitivity += injected;
            if !self.leg_sensitivity.is_finite() {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("projected-column frame defect"),
                });
            }
            out.push(mixed);
        }
        Ok(out)
    }

    /// Add `Ω` at the next node to [`Self::record`], from its images `Ω y` of
    /// a frame. The surface is not called again.
    fn record_curvature(&mut self, weight: f64, ys: &[Vec<TwoFloat>], images: &[Vec<TwoFloat>]) {
        let Some(mut record) = self.record.take() else {
            return;
        };
        // One frame vector and its image a row: `Yᵀ Ωᵀ = (Ω Y)ᵀ`.
        let rows = |columns: &[Vec<TwoFloat>]| -> Vec<f64> {
            columns.iter().flatten().copied().map(precise).collect()
        };
        if let Ok(omega) = solve_columns(&rows(ys), &rows(images), self.problem.dim) {
            record.add(weight, omega);
            self.record = Some(record);
        }
    }

    fn curvature_words(
        &mut self,
        x: &[f64],
        ys: &[Vec<TwoFloat>],
    ) -> Result<Vec<Vec<TwoFloat>>, SiError> {
        let d = self.problem.masses.len();
        let dim = self.problem.dim;
        let basis = self.problem.basis;
        let split = |y: &Vec<TwoFloat>| {
            let mut high = vec![0.0; d];
            let mut low = vec![0.0; d];
            for a in 0..d {
                let projected = (0..dim).fold(TwoFloat::from(0.0), |sum, i| {
                    sum + TwoFloat::from(basis[a * dim + i]) * y[i]
                }) / self.problem.masses[a].sqrt();
                high[a] = precise(projected);
                low[a] = precise(projected - TwoFloat::from(high[a]));
            }
            [high, low]
        };
        let words: Vec<[Vec<f64>; 2]> = ys.iter().map(split).collect();
        self.expect(x, words.iter().flatten());
        let mut out = Vec::with_capacity(ys.len());
        for [high, low] in &words {
            let hv_high = self.product(x, high)?;
            let hv_low = self.product(x, low)?;
            let mut image = vec![TwoFloat::from(0.0); dim];
            for (i, image_i) in image.iter_mut().enumerate() {
                for a in 0..d {
                    *image_i += TwoFloat::from(basis[a * dim + i])
                        * (TwoFloat::from(hv_high[a]) + TwoFloat::from(hv_low[a]))
                        / self.problem.masses[a].sqrt();
                }
            }
            out.push(image);
        }
        Ok(out)
    }

    /// Reconstruct the reduced symmetric curvature at one point.
    ///
    /// The analytic propagator needs the eigenspaces of a frozen curvature.
    /// It therefore applies the same matrix-free product used by the Störmer
    /// path to the reduced coordinate frame. The discarded skew part is
    /// retained as a forward perturbation bar instead of silently treating a
    /// noisy force-difference product as an exact Hessian.
    fn curvature_matrix(&mut self, x: &[f64]) -> Result<CurvatureSample, SiError> {
        let dim = self.problem.dim;
        let columns = self.curvature(x, &identity_columns(dim, 1.0))?;
        let mut matrix = vec![0.0; dim * dim];
        for column in 0..dim {
            for row in 0..dim {
                matrix[row * dim + column] = columns[column][row];
            }
        }
        let mut skew2 = 0.0;
        for row in 0..dim {
            for column in (row + 1)..dim {
                let left = matrix[row * dim + column];
                let right = matrix[column * dim + row];
                let skew = 0.5 * (left - right);
                skew2 += 2.0 * skew * skew;
                let mean = 0.5 * (left + right);
                matrix[row * dim + column] = mean;
                matrix[column * dim + row] = mean;
            }
        }
        let symmetry_bar = skew2.sqrt();
        if matrix.iter().any(|value| !value.is_finite()) || !symmetry_bar.is_finite() {
            return Err(SiError::runtime(
                "the reconstructed sector curvature was not finite",
            ));
        }
        Ok(CurvatureSample {
            matrix,
            symmetry_bar,
        })
    }

    /// Propagate a frame through frozen-curvature steps.
    ///
    /// A long positive-curvature step is split only for arithmetic
    /// reorthogonalisation. It does not resample the surface. Each internal
    /// transfer factors out its largest hyperbolic exponent and adds that
    /// volume to `log_det`, so no `cosh` or `sinh` is formed outside the
    /// finite range.
    fn run_analytic(
        &mut self,
        steps: impl Iterator<Item = (AnalyticStep, f64)>,
        y0: Vec<Vec<f64>>,
        p0: Vec<Vec<f64>>,
    ) -> Result<PropagatedFrame, SiError> {
        let mut y: Vec<Vec<TwoFloat>> = y0
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect();
        let mut p: Vec<Vec<TwoFloat>> = p0
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect();
        let mut log_det = TwoFloat::from(0.0);
        for (step, sign) in steps {
            analytic_transfer(
                &mut y,
                &mut p,
                &step.values,
                &step.vectors,
                sign * step.duration,
                &mut log_det,
            )?;
        }
        Ok(PropagatedFrame { y, p, log_det })
    }

    fn curvature_frame(
        &mut self,
        tau: f64,
        ys: &[Vec<TwoFloat>],
    ) -> Result<Vec<Vec<TwoFloat>>, SiError> {
        let dim = self.problem.dim;
        let x = (self.problem.orbit_at)(tau)?;
        if dim == 1 {
            self.curvature_words(&x, ys)
        } else {
            let current: Vec<Vec<f64>> = ys
                .iter()
                .map(|column| column.iter().copied().map(precise).collect())
                .collect();
            Ok(self
                .curvature_shared(&x, &current)?
                .into_iter()
                .map(|column| column.into_iter().map(TwoFloat::from).collect())
                .collect())
        }
    }

    fn run_aba(
        &mut self,
        start: f64,
        h: f64,
        steps: usize,
        y0: Vec<Vec<f64>>,
        p0: Vec<Vec<f64>>,
        coeffs: (&[f64], &[f64]),
    ) -> Result<LegFrameWithInverse, SiError> {
        let (a_coeffs, b_coeffs) = coeffs;
        if steps == 0 {
            return Err(SiError::value("a sector leg needs at least one step"));
        }
        let dim = self.problem.dim;
        let mut y: Vec<Vec<TwoFloat>> = y0
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect();
        let mut p: Vec<Vec<TwoFloat>> = p0
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect();
        let (mut r_inv, mut r_log) = inverse_frame(dim);
        let mut log_det = TwoFloat::from(0.0);
        for step in 0..steps {
            let mut tau = start + h * step as f64;
            for (a_coeff, b_coeff) in a_coeffs.iter().zip(b_coeffs) {
                let da = TwoFloat::from(*a_coeff * h);
                for (y_col, p_col) in y.iter_mut().zip(&p) {
                    for i in 0..dim {
                        y_col[i] += da * p_col[i];
                    }
                }
                tau += *a_coeff * h;
                let f = self.curvature_frame(tau, &y)?;
                let db = TwoFloat::from(*b_coeff * h);
                for (p_col, f_col) in p.iter_mut().zip(&f) {
                    for i in 0..dim {
                        p_col[i] += db * f_col[i];
                    }
                }
            }
            let da_last = TwoFloat::from(a_coeffs[b_coeffs.len()] * h);
            for (y_col, p_col) in y.iter_mut().zip(&p) {
                for i in 0..dim {
                    y_col[i] += da_last * p_col[i];
                }
            }
            log_det += orthonormalise_triple(&mut y, &mut p, &mut r_inv, &mut r_log)?;
        }
        Ok((y, p, log_det, r_inv, r_log))
    }

    fn run_processed_p3s4(
        &mut self,
        start: f64,
        h: f64,
        steps: usize,
        y0: Vec<Vec<f64>>,
        p0: Vec<Vec<f64>>,
        dirichlet: bool,
    ) -> Result<LegFrameWithInverse, SiError> {
        if steps == 0 {
            return Err(SiError::value("a sector leg needs at least one step"));
        }
        let dim = self.problem.dim;
        let (alpha, a_coeffs, b_coeffs) = p3s4_parameters();
        let mut y: Vec<Vec<TwoFloat>> = y0
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect();
        let mut p: Vec<Vec<TwoFloat>> = p0
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect();
        let (mut r_inv, mut r_log) = inverse_frame(dim);
        let scale = TwoFloat::from(alpha * h * h);
        if dirichlet {
            let wp = self.curvature_frame(start, &p)?;
            for (p_col, wp_col) in p.iter_mut().zip(&wp) {
                for i in 0..dim {
                    p_col[i] += scale * wp_col[i];
                }
            }
        } else {
            let wy = self.curvature_frame(start, &y)?;
            for (y_col, wy_col) in y.iter_mut().zip(&wy) {
                for i in 0..dim {
                    y_col[i] -= scale * wy_col[i];
                }
            }
        }
        let mut log_det = orthonormalise_triple(&mut y, &mut p, &mut r_inv, &mut r_log)?;
        for step in 0..steps {
            let mut tau = start + h * step as f64;
            for stage in 0..3 {
                let da = TwoFloat::from(a_coeffs[stage] * h);
                for (y_col, p_col) in y.iter_mut().zip(&p) {
                    for i in 0..dim {
                        y_col[i] += da * p_col[i];
                    }
                }
                tau += a_coeffs[stage] * h;
                let f = self.curvature_frame(tau, &y)?;
                let db = TwoFloat::from(b_coeffs[stage] * h);
                for (p_col, f_col) in p.iter_mut().zip(&f) {
                    for i in 0..dim {
                        p_col[i] += db * f_col[i];
                    }
                }
            }
            let da_last = TwoFloat::from(a_coeffs[3] * h);
            for (y_col, p_col) in y.iter_mut().zip(&p) {
                for i in 0..dim {
                    y_col[i] += da_last * p_col[i];
                }
            }
            log_det += orthonormalise_triple(&mut y, &mut p, &mut r_inv, &mut r_log)?;
        }
        let end_tau = start + h * steps as f64;
        let wy_end = self.curvature_frame(end_tau, &y)?;
        let wp_end = self.curvature_frame(end_tau, &p)?;
        for ((y_col, p_col), (wy_col, wp_col)) in
            y.iter_mut().zip(&mut p).zip(wy_end.iter().zip(&wp_end))
        {
            for i in 0..dim {
                y_col[i] += scale * wy_col[i];
                p_col[i] -= scale * wp_col[i];
            }
        }
        log_det += orthonormalise_triple(&mut y, &mut p, &mut r_inv, &mut r_log)?;
        Ok((y, p, log_det, r_inv, r_log))
    }

    fn run_srkn6b(
        &mut self,
        start: f64,
        h: f64,
        steps: usize,
        y0: Vec<Vec<f64>>,
        p0: Vec<Vec<f64>>,
        dirichlet: bool,
    ) -> Result<LegFrameWithInverse, SiError> {
        if steps == 0 {
            return Err(SiError::value("a sector leg needs at least one step"));
        }
        let dim = self.problem.dim;
        let b1 = 0.082_984_406_417_405_2;
        let b2 = 0.396_309_801_498_368;
        let b3 = -0.039_056_304_922_345_8;
        let b4 = 1.0 - 2.0 * (b1 + b2 + b3);
        let a1 = 0.245_298_957_184_271;
        let a2 = 0.604_872_665_711_094_6;
        let a3 = 0.5 - (a1 + a2);
        let b_coeffs = [b1, b2, b3, b4, b3, b2, b1];
        let a_coeffs = [a1, a2, a3, a3, a2, a1];
        let mut y: Vec<Vec<TwoFloat>> = y0
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect();
        let mut p: Vec<Vec<TwoFloat>> = p0
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect();
        let (mut r_inv, mut r_log) = inverse_frame(dim);
        let mut f = if dirichlet {
            vec![vec![TwoFloat::from(0.0); dim]; y.len()]
        } else {
            self.curvature_frame(start, &y)?
        };
        let mut log_det = TwoFloat::from(0.0);
        for step in 0..steps {
            let mut tau = start + h * step as f64;
            let db0 = TwoFloat::from(b_coeffs[0] * h);
            for (p_col, f_col) in p.iter_mut().zip(&f) {
                for i in 0..dim {
                    p_col[i] += db0 * f_col[i];
                }
            }
            for stage in 0..a_coeffs.len() {
                let da = TwoFloat::from(a_coeffs[stage] * h);
                for (y_col, p_col) in y.iter_mut().zip(&p) {
                    for i in 0..dim {
                        y_col[i] += da * p_col[i];
                    }
                }
                tau += a_coeffs[stage] * h;
                f = self.curvature_frame(tau, &y)?;
                if stage + 1 < a_coeffs.len() {
                    let db = TwoFloat::from(b_coeffs[stage + 1] * h);
                    for (p_col, f_col) in p.iter_mut().zip(&f) {
                        for i in 0..dim {
                            p_col[i] += db * f_col[i];
                        }
                    }
                }
            }
            let db_last = TwoFloat::from(b_coeffs[6] * h);
            for (p_col, f_col) in p.iter_mut().zip(&f) {
                for i in 0..dim {
                    p_col[i] += db_last * f_col[i];
                }
            }
            log_det += orthonormalise_quad(&mut y, &mut p, &mut f, &mut r_inv, &mut r_log)?;
        }
        Ok((y, p, log_det, r_inv, r_log))
    }

    fn run_gauss_legendre4(
        &mut self,
        start: f64,
        h: f64,
        steps: usize,
        y0: Vec<Vec<f64>>,
        p0: Vec<Vec<f64>>,
    ) -> Result<LegFrameWithInverse, SiError> {
        if steps == 0 {
            return Err(SiError::value("a sector leg needs at least one step"));
        }
        let dim = self.problem.dim;
        let root3 = 3.0_f64.sqrt();
        let c1 = 0.5 - root3 / 6.0;
        let c2 = 0.5 + root3 / 6.0;
        let a11 = TwoFloat::from(h * h / 12.0);
        let a12 = TwoFloat::from(h * h * (1.0 - root3) / 12.0);
        let a21 = TwoFloat::from(h * h * (1.0 + root3) / 12.0);
        let a22 = a11;
        let b1_y = TwoFloat::from(0.5 * (1.0 - c1) * h * h);
        let b2_y = TwoFloat::from(0.5 * (1.0 - c2) * h * h);
        let half_h = TwoFloat::from(0.5 * h);
        let h_tf = TwoFloat::from(h);
        let c1_h = TwoFloat::from(c1 * h);
        let c2_h = TwoFloat::from(c2 * h);
        let mut y: Vec<Vec<TwoFloat>> = y0
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect();
        let mut p: Vec<Vec<TwoFloat>> = p0
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect();
        let (mut r_inv, mut r_log) = inverse_frame(dim);
        let mut log_det = TwoFloat::from(0.0);
        for step in 0..steps {
            let tau0 = start + h * step as f64;
            let tau1 = tau0 + c1 * h;
            let tau2 = tau0 + c2 * h;
            let mut y1_0 = vec![vec![TwoFloat::from(0.0); dim]; y.len()];
            let mut y2_0 = vec![vec![TwoFloat::from(0.0); dim]; y.len()];
            for ((col1, col2), (y_col, p_col)) in
                y1_0.iter_mut().zip(&mut y2_0).zip(y.iter().zip(&p))
            {
                for i in 0..dim {
                    col1[i] = y_col[i] + c1_h * p_col[i];
                    col2[i] = y_col[i] + c2_h * p_col[i];
                }
            }
            let mut y1 = y1_0.clone();
            let mut y2 = y2_0.clone();
            let mut prev_diff = f64::INFINITY;
            let mut converged = false;
            for _ in 0..32 {
                let f1 = self.curvature_frame(tau1, &y1)?;
                let f2 = self.curvature_frame(tau2, &y2)?;
                let mut max_diff = 0.0_f64;
                let mut max_scale = 0.0_f64;
                for j in 0..y.len() {
                    for i in 0..dim {
                        let next1 = y1_0[j][i] + a11 * f1[j][i] + a12 * f2[j][i];
                        let next2 = y2_0[j][i] + a21 * f1[j][i] + a22 * f2[j][i];
                        let d1 = precise((next1 - y1[j][i]).abs());
                        let d2 = precise((next2 - y2[j][i]).abs());
                        let s1 = precise(next1.abs());
                        let s2 = precise(next2.abs());
                        if [d1, d2, s1, s2].iter().any(|value| !value.is_finite()) {
                            return Err(SiError::runtime(
                                "Gauss-Legendre stage iteration produced a non-finite value",
                            ));
                        }
                        if d1 > max_diff {
                            max_diff = d1;
                        }
                        if d2 > max_diff {
                            max_diff = d2;
                        }
                        if s1 > max_scale {
                            max_scale = s1;
                        }
                        if s2 > max_scale {
                            max_scale = s2;
                        }
                        y1[j][i] = next1;
                        y2[j][i] = next2;
                    }
                }
                if !max_diff.is_finite() || !max_scale.is_finite() {
                    return Err(SiError::runtime(
                        "Gauss-Legendre stage iteration produced a non-finite residual",
                    ));
                }
                if max_diff <= 4.0 * f64::EPSILON * max_scale {
                    converged = true;
                    break;
                }
                if max_diff >= prev_diff {
                    return Err(SiError::runtime(
                        "Gauss-Legendre stage iteration stalled before convergence",
                    ));
                }
                prev_diff = max_diff;
            }
            if !converged {
                return Err(SiError::runtime(
                    "Gauss-Legendre stage iteration did not converge in 32 iterations",
                ));
            }
            let f1 = self.curvature_frame(tau1, &y1)?;
            let f2 = self.curvature_frame(tau2, &y2)?;
            for ((y_col, p_col), (f1_col, f2_col)) in
                y.iter_mut().zip(&mut p).zip(f1.iter().zip(&f2))
            {
                for i in 0..dim {
                    y_col[i] = y_col[i] + h_tf * p_col[i] + b1_y * f1_col[i] + b2_y * f2_col[i];
                    p_col[i] += half_h * (f1_col[i] + f2_col[i]);
                }
            }
            log_det += orthonormalise_triple(&mut y, &mut p, &mut r_inv, &mut r_log)?;
        }
        Ok((y, p, log_det, r_inv, r_log))
    }

    /// Announces the geometries of both `legs` of [`sector_log_det`], as
    /// [`Self::run_stormer`] reads them.
    fn expect_level(&mut self, legs: &Legs) -> Result<(), SiError> {
        if self.options.integrator != SymplecticIntegrator::StormerTwoStep {
            return Ok(());
        }
        let half = 0.5 * self.problem.beta;
        let backward = match self.quarter_reflection {
            Some(_) => &[][..],
            None => &legs.backward[..],
        };
        let times = (legs.forward.iter().chain(backward))
            .flat_map(|stretch| (0..=stretch.steps).flat_map(|n| stretch.readings(n)))
            .map(|(tau, _)| tau);
        let mut points = times.map(|tau| (tau, (self.problem.orbit_at)(tau)));
        self.pes.expect_hessians(&mut points, half)
    }

    /// Propagate `(Y, P)` over the stretches of a leg and return the
    /// orthonormal frame `(Y, P)`, `ln |det R|`, and the inverse-growth
    /// columns. Only the Störmer rule takes more than one stretch. `dirichlet`
    /// marks `Y(start) = 0`, whose first curvature product is zero without a
    /// call. Each inverse column is `mantissa * exp(log_scale)`.
    fn run_leg(
        &mut self,
        leg: &[Stretch],
        y0: Vec<Vec<f64>>,
        p0: Vec<Vec<f64>>,
        dirichlet: bool,
    ) -> Result<LegFrameWithInverse, SiError> {
        let &[Stretch {
            start, h, steps, ..
        }, ref more @ ..] = leg
        else {
            return Err(SiError::value("a sector leg needs at least one step"));
        };
        self.step_h = h;
        if self.options.integrator != SymplecticIntegrator::StormerTwoStep && !more.is_empty() {
            return Err(SiError::value(
                "only the Störmer rule steps through more than one stretch",
            ));
        }
        match self.options.integrator {
            SymplecticIntegrator::StormerTwoStep => {}
            SymplecticIntegrator::StormerVerlet
            | SymplecticIntegrator::Yoshida4
            | SymplecticIntegrator::Suzuki4
            | SymplecticIntegrator::Yoshida6
            | SymplecticIntegrator::BlanesCasasMuruaOmf4 => {
                let (a, b) = aba_coefficients(self.options.integrator);
                return self.run_aba(start, h, steps, y0, p0, (&a, &b));
            }
            SymplecticIntegrator::ProcessedP3S4 => {
                return self.run_processed_p3s4(start, h, steps, y0, p0, dirichlet);
            }
            SymplecticIntegrator::BlanesCasasMuruaSrkn6b => {
                return self.run_srkn6b(start, h, steps, y0, p0, dirichlet);
            }
            SymplecticIntegrator::GaussLegendre4 => {
                return self.run_gauss_legendre4(start, h, steps, y0, p0);
            }
        }
        let (mut r_inv, mut r_log) = inverse_frame(self.problem.dim);
        let words = |columns: Vec<Vec<f64>>| -> Vec<Vec<TwoFloat>> {
            columns
                .into_iter()
                .map(|column| column.into_iter().map(TwoFloat::from).collect())
                .collect()
        };
        let (mut y, mut p) = (words(y0), words(p0));
        let mut log_det = TwoFloat::from(0.0);
        for (index, stretch) in leg.iter().enumerate() {
            let zero = dirichlet && index == 0;
            let grown;
            (y, p, grown) =
                self.run_stormer(*stretch, y, p, [zero, dirichlet], (&mut r_inv, &mut r_log))?;
            log_det += grown;
        }
        Ok((y, p, log_det, r_inv, r_log))
    }

    /// The images of the propagated columns `cur` under the curvature at `x`.
    fn frame_images(
        &mut self,
        x: &[f64],
        cur: &[Vec<TwoFloat>],
    ) -> Result<Vec<Vec<TwoFloat>>, SiError> {
        let dim = self.problem.dim;
        // Keep the propagated state and final Wronskian in TwoFloat, but
        // make exactly one directional-product request per column. The
        // production force cache records that one-word request schedule;
        // probing the low word separately asks the surface for frames
        // that are absent from that schedule.
        if !self.problem.precise && dim == 1 {
            return self.curvature_words(x, cur);
        }
        let current: Vec<Vec<f64>> = cur
            .iter()
            .map(|column| column.iter().copied().map(precise).collect())
            .collect();
        let high = self.curvature_shared(x, &current)?;
        if !self.problem.precise {
            let words = |column: Vec<f64>| column.into_iter().map(TwoFloat::from).collect();
            return Ok(high.into_iter().map(words).collect());
        }
        // The propagated block has `dim` columns. Express each discarded
        // low word in that current column basis, then apply the same
        // combination to the already-computed curvature images. This
        // retains the low-word action without another surface request.
        let mut basis = vec![0.0; dim * dim];
        for row in 0..dim {
            for column in 0..dim {
                basis[row * dim + column] = current[column][row];
            }
        }
        let mut images = Vec::with_capacity(dim);
        for column in 0..dim {
            let low: Vec<f64> = (0..dim)
                .map(|row| precise(cur[column][row] - TwoFloat::from(current[column][row])))
                .collect();
            let coordinates = linalg::solve(&basis, dim, &low)?;
            let mut image = vec![TwoFloat::from(0.0); dim];
            for (row, image_row) in image.iter_mut().enumerate() {
                *image_row = TwoFloat::from(high[column][row]);
                for source in 0..dim {
                    *image_row +=
                        TwoFloat::from(coordinates[source]) * TwoFloat::from(high[source][row]);
                }
            }
            images.push(image);
        }
        Ok(images)
    }

    /// The two-step Störmer rule over one stretch. It starts and ends as the
    /// velocity form does, so the frame at the end of a stretch starts the
    /// next one. `zero` says that the frame vanishes at the start.
    fn run_stormer(
        &mut self,
        stretch: Stretch,
        y0: Vec<Vec<TwoFloat>>,
        p0: Vec<Vec<TwoFloat>>,
        [zero, dirichlet]: [bool; 2],
        (r_inv, r_log): (&mut [Vec<TwoFloat>], &mut [f64]),
    ) -> Result<StretchFrame, SiError> {
        let Stretch { h, steps, .. } = stretch;
        self.step_h = h;
        let dim = self.problem.dim;
        let f0 = if zero {
            vec![vec![0.0; dim]; y0.len()]
        } else {
            let x = (self.problem.orbit_at)(stretch.node(0))?;
            let y0: Vec<Vec<f64>> = y0
                .iter()
                .map(|column| column.iter().copied().map(precise).collect())
                .collect();
            if dim == 1 {
                self.curvature(&x, &y0)?
            } else {
                self.curvature_shared(&x, &y0)?
            }
        };
        let mut block = PreciseBlock {
            prev: y0.clone(),
            cur: y0,
        };
        if !dirichlet {
            let images: Vec<Vec<TwoFloat>> = f0
                .iter()
                .map(|image| image.iter().copied().map(TwoFloat::from).collect())
                .collect();
            if let Some(nodes) = self
                .record
                .as_mut()
                .and_then(|record| record.nodes.as_mut())
            {
                nodes.push(StretchNodes {
                    stretch,
                    values: Vec::with_capacity(steps + 1),
                });
            }
            self.record_curvature(0.5 * h.abs(), &block.cur, &images);
        }
        let hq = TwoFloat::from(h);
        for j in 0..block.cur.len() {
            for i in 0..dim {
                block.cur[j][i] =
                    block.cur[j][i] + hq * p0[j][i] + TwoFloat::from(0.5 * h * h * f0[j][i]);
            }
        }
        let mut log_det = orthonormalise_triple(&mut block.prev, &mut block.cur, r_inv, r_log)?;
        let mut next = Vec::new();
        for n in 1..=steps {
            let mut curvature: Vec<Vec<TwoFloat>> = Vec::new();
            for (tau, weight) in stretch.readings(n) {
                let x = (self.problem.orbit_at)(tau)?;
                let images = self.frame_images(&x, &block.cur)?;
                if curvature.is_empty() && weight == 1.0 {
                    curvature = images;
                    continue;
                }
                curvature.resize_with(images.len(), || vec![TwoFloat::from(0.0); dim]);
                for (total, image) in curvature.iter_mut().zip(&images) {
                    for (total, value) in total.iter_mut().zip(image) {
                        *total += TwoFloat::from(weight) * *value;
                    }
                }
            }
            if !dirichlet {
                let share = if n == steps { 0.5 } else { 1.0 };
                self.record_curvature(share * h.abs(), &block.cur, &curvature);
            }
            next = Vec::with_capacity(curvature.len());
            for (j, curvature_column) in curvature.iter().enumerate() {
                let mut col = vec![TwoFloat::from(0.0); dim];
                for i in 0..dim {
                    col[i] = TwoFloat::from(2.0) * block.cur[j][i] - block.prev[j][i]
                        + TwoFloat::from(h * h) * curvature_column[i];
                }
                next.push(col);
            }
            if n < steps {
                block.prev = std::mem::take(&mut block.cur);
                block.cur = std::mem::take(&mut next);
                log_det += orthonormalise_triple(&mut block.prev, &mut block.cur, r_inv, r_log)?;
            }
        }
        if steps == 0 {
            return Err(SiError::value("a sector leg needs at least one step"));
        }
        let mut y = block.cur;
        let mut p = Vec::with_capacity(y.len());
        for j in 0..y.len() {
            let mut col = vec![TwoFloat::from(0.0); dim];
            for i in 0..dim {
                col[i] = (next[j][i] - block.prev[j][i]) / (2.0 * h);
            }
            p.push(col);
        }
        log_det += orthonormalise_triple(&mut y, &mut p, r_inv, r_log)?;
        Ok((y, p, log_det))
    }
}

fn analytic_transfer(
    y: &mut [Vec<TwoFloat>],
    p: &mut [Vec<TwoFloat>],
    values: &[f64],
    vectors: &[f64],
    duration: f64,
    log_det: &mut TwoFloat,
) -> Result<(), SiError> {
    let dim = y.len();
    if dim == 0
        || p.len() != dim
        || y.iter().any(|column| column.len() != dim)
        || p.iter().any(|column| column.len() != dim)
        || values.len() != dim
        || vectors.len() != dim * dim
    {
        return Err(SiError::value(
            "the analytic sector transfer has incompatible dimensions",
        ));
    }
    let max_rate = values
        .iter()
        .filter(|value| **value > 0.0)
        .fold(0.0_f64, |rate, value| rate.max(value.sqrt()));
    // The transfer condition grows as exp(2 h omega). Reorthogonalise before
    // it reaches the resolution of an m-by-m frame, using the same derived
    // arithmetic limit as the multiple-shooting path.
    let m = y
        .len()
        .checked_add(p.len())
        .ok_or_else(|| SiError::runtime("the analytic sector frame width overflowed"))?;
    let retained = -(((m * m) as f64 * f64::EPSILON).sqrt()).ln();
    if !(retained > 0.0 && retained.is_finite()) {
        return Err(SiError::runtime(
            "the analytic sector orthogonality budget was not positive",
        ));
    }
    let required = 2.0 * duration.abs() * max_rate / retained;
    if !required.is_finite() || required > usize::MAX as f64 {
        return Err(SiError::coarse(
            "the analytic sector reorthogonalisation count overflowed",
        ));
    }
    let chunks = (required.ceil() as usize)
        .checked_add(usize::from(required == 0.0))
        .ok_or_else(|| SiError::coarse("the analytic sector chunk count overflowed"))?;
    let h = duration / chunks as f64;
    for _ in 0..chunks {
        let scale = values
            .iter()
            .filter(|value| **value > 0.0)
            .fold(0.0_f64, |current, value| {
                current.max(h.abs() * value.sqrt())
            });
        let decay = (-scale).exp();
        let mut next_y = vec![vec![TwoFloat::from(0.0); dim]; dim];
        let mut next_p = vec![vec![TwoFloat::from(0.0); dim]; dim];
        for column in 0..dim {
            let mut modal_y = vec![TwoFloat::from(0.0); dim];
            let mut modal_p = vec![TwoFloat::from(0.0); dim];
            for mode in 0..dim {
                for row in 0..dim {
                    let coefficient = TwoFloat::from(vectors[row * dim + mode]);
                    modal_y[mode] += coefficient * y[column][row];
                    modal_p[mode] += coefficient * p[column][row];
                }
            }
            for mode in 0..dim {
                let lambda = values[mode];
                let (c, s, lower) = if lambda > 0.0 {
                    let rate = lambda.sqrt();
                    let argument = h * rate;
                    let positive = (argument - scale).exp();
                    let negative = (-argument - scale).exp();
                    let cosine = 0.5 * (positive + negative);
                    let sine = 0.5 * (positive - negative);
                    (cosine, sine / rate, rate * sine)
                } else if lambda < 0.0 {
                    let rate = (-lambda).sqrt();
                    let argument = h * rate;
                    (
                        decay * argument.cos(),
                        decay * argument.sin() / rate,
                        -decay * rate * argument.sin(),
                    )
                } else {
                    (decay, decay * h, 0.0)
                };
                let transformed_y =
                    TwoFloat::from(c) * modal_y[mode] + TwoFloat::from(s) * modal_p[mode];
                let transformed_p =
                    TwoFloat::from(lower) * modal_y[mode] + TwoFloat::from(c) * modal_p[mode];
                for row in 0..dim {
                    let coefficient = TwoFloat::from(vectors[row * dim + mode]);
                    next_y[column][row] += coefficient * transformed_y;
                    next_p[column][row] += coefficient * transformed_p;
                }
            }
        }
        *log_det += TwoFloat::from(dim as f64 * scale);
        *log_det += orthonormalise_precise(&mut next_y, &mut next_p)?;
        y.clone_from_slice(&next_y);
        p.clone_from_slice(&next_p);
    }
    Ok(())
}

fn inverse_frame(dim: usize) -> (Vec<Vec<TwoFloat>>, Vec<f64>) {
    (
        identity_columns(dim, 1.0)
            .into_iter()
            .map(|column| column.into_iter().map(TwoFloat::from).collect())
            .collect(),
        vec![0.0; dim],
    )
}

fn identity_columns(dim: usize, sign: f64) -> Vec<Vec<f64>> {
    (0..dim)
        .map(|j| {
            let mut col = vec![0.0; dim];
            col[j] = sign;
            col
        })
        .collect()
}

fn frame_coordinates_precise(
    y: &[Vec<TwoFloat>],
    p: &[Vec<TwoFloat>],
    psi: &[f64],
    psi_dot: &[f64],
    r: usize,
) -> Result<Vec<Vec<TwoFloat>>, SiError> {
    let dim = y.len();
    let mut cols: Vec<Vec<TwoFloat>> = (0..r)
        .map(|m| {
            (0..dim)
                .map(|i| {
                    (0..dim).fold(TwoFloat::from(0.0), |sum, a| {
                        sum + y[i][a] * TwoFloat::from(psi[a * r + m])
                            + p[i][a] * TwoFloat::from(psi_dot[a * r + m])
                    })
                })
                .collect()
        })
        .collect();
    let mut zeros = vec![vec![TwoFloat::from(0.0); dim]; r];
    orthonormalise_precise(&mut cols, &mut zeros)?;
    Ok(cols)
}

fn complement_precise(q: &[Vec<TwoFloat>], dim: usize) -> Result<Vec<TwoFloat>, SiError> {
    let kept = dim
        .checked_sub(q.len())
        .ok_or_else(|| SiError::value("more zero modes than propagated directions"))?;
    let mut basis = q.to_vec();
    let mut columns = Vec::with_capacity(kept);
    while columns.len() < kept {
        let mut best: Option<(f64, TwoFloat, Vec<TwoFloat>)> = None;
        for axis in 0..dim {
            let mut candidate = vec![TwoFloat::from(0.0); dim];
            candidate[axis] = TwoFloat::from(1.0);
            for _pass in 0..2 {
                for vector in &basis {
                    let projection = vector
                        .iter()
                        .zip(&candidate)
                        .fold(TwoFloat::from(0.0), |sum, (a, b)| sum + *a * *b);
                    for i in 0..dim {
                        candidate[i] = candidate[i] - projection * vector[i];
                    }
                }
            }
            let norm2 = candidate
                .iter()
                .fold(TwoFloat::from(0.0), |sum, value| sum + *value * *value);
            let norm2_f64 = precise(norm2);
            let improves = match &best {
                Some((old, _, _)) => norm2_f64 > *old,
                None => true,
            };
            if improves {
                best = Some((norm2_f64, norm2, candidate));
            }
        }
        let (norm2_f64, norm2, mut column) =
            best.ok_or_else(|| SiError::runtime("the complement has no coordinate candidate"))?;
        if !(norm2_f64 > 0.0) {
            return Err(SiError::runtime(
                "the complement lost its independent direction",
            ));
        }
        let norm = norm2.sqrt();
        for value in &mut column {
            *value = quotient(*value, norm);
        }
        basis.push(column.clone());
        columns.push(column);
    }
    let mut out = vec![TwoFloat::from(0.0); dim * kept];
    for (j, column) in columns.iter().enumerate() {
        for i in 0..dim {
            out[i * kept + j] = column[i];
        }
    }
    Ok(out)
}

struct DirichletState {
    shift: Vec<TwoFloat>,
    s_fj: Vec<TwoFloat>,
    yf: Vec<Vec<TwoFloat>>,
    pf: Vec<Vec<TwoFloat>>,
    r_inv_f: Vec<Vec<TwoFloat>>,
    r_log_f: Vec<f64>,
    yb: Vec<Vec<TwoFloat>>,
    pb: Vec<Vec<TwoFloat>>,
    r_inv_b: Vec<Vec<TwoFloat>>,
    r_log_b: Vec<f64>,
    qf_orig: Vec<Vec<TwoFloat>>,
    qb_orig: Vec<Vec<TwoFloat>>,
    qf: Vec<Vec<TwoFloat>>,
    qb: Vec<Vec<TwoFloat>>,
    uc: Vec<TwoFloat>,
    vc: Vec<TwoFloat>,
    a_d: Vec<TwoFloat>,
}

fn block_condition_number(a: &[TwoFloat], n: usize) -> Result<(f64, f64), SiError> {
    if n == 0 {
        return Ok((1.0, 0.0));
    }
    let a_f64: Vec<f64> = a.iter().copied().map(precise).collect();
    if a_f64.iter().any(|v| !v.is_finite()) {
        return Err(SiError::ConditioningSvd);
    }
    if n == 1 {
        let s = a_f64[0].abs();
        if s.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(SiError::ConditioningSvd);
        }
        return Ok((1.0, s));
    }
    let sv = linalg::svd_values(&a_f64, n, n).map_err(|_| SiError::ConditioningSvd)?;
    let s_max = sv[0];
    let s_min = sv[n - 1];
    if !s_max.is_finite()
        || !s_min.is_finite()
        || s_min.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
    {
        return Err(SiError::ConditioningSvd);
    }
    Ok((s_max / s_min, s_min))
}

fn solve_precise(
    mut a: Vec<TwoFloat>,
    n: usize,
    mut b: Vec<TwoFloat>,
) -> Result<Vec<TwoFloat>, SiError> {
    if a.len() != n * n || b.len() != n {
        return Err(SiError::value("solve_precise shape mismatch"));
    }
    if a.iter().any(|value| !precise(*value).is_finite())
        || b.iter().any(|value| !precise(*value).is_finite())
    {
        return Err(SiError::runtime(
            "the Dirichlet-Neumann overlap matrix was not finite",
        ));
    }
    for column in 0..n {
        let mut pivot = column;
        let mut pivot_abs = precise(a[column * n + column].abs());
        for row in (column + 1)..n {
            let candidate = precise(a[row * n + column].abs());
            if candidate > pivot_abs {
                pivot = row;
                pivot_abs = candidate;
            }
        }
        if pivot_abs.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
            || !pivot_abs.is_finite()
        {
            return Err(SiError::runtime(
                "the Dirichlet-Neumann overlap matrix is singular",
            ));
        }
        if pivot != column {
            for entry in 0..n {
                a.swap(column * n + entry, pivot * n + entry);
            }
            b.swap(column, pivot);
        }
        let diagonal = a[column * n + column];
        for row in (column + 1)..n {
            let factor = quotient(a[row * n + column], diagonal);
            if !precise(factor).is_finite() {
                return Err(SiError::runtime(
                    "the Dirichlet-Neumann solve produced a non-finite value",
                ));
            }
            for entry in (column + 1)..n {
                let updated = a[row * n + entry] - factor * a[column * n + entry];
                if !precise(updated).is_finite() {
                    return Err(SiError::runtime(
                        "the Dirichlet-Neumann solve produced a non-finite value",
                    ));
                }
                a[row * n + entry] = updated;
            }
            let updated_b = b[row] - factor * b[column];
            if !precise(updated_b).is_finite() {
                return Err(SiError::runtime(
                    "the Dirichlet-Neumann solve produced a non-finite value",
                ));
            }
            b[row] = updated_b;
        }
    }
    let mut x = vec![TwoFloat::from(0.0); n];
    for row in (0..n).rev() {
        let mut s = b[row];
        for col in (row + 1)..n {
            s -= a[row * n + col] * x[col];
            if !precise(s).is_finite() {
                return Err(SiError::runtime(
                    "the Dirichlet-Neumann solve produced a non-finite value",
                ));
            }
        }
        x[row] = quotient(s, a[row * n + row]);
        if !precise(x[row]).is_finite() {
            return Err(SiError::runtime(
                "the Dirichlet-Neumann solve produced a non-finite value",
            ));
        }
    }
    Ok(x)
}

fn matmul_precise(
    left: &[TwoFloat],
    right: &[TwoFloat],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Vec<TwoFloat> {
    let mut out = vec![TwoFloat::from(0.0); rows * cols];
    for r in 0..rows {
        for k in 0..inner {
            let l = left[r * inner + k];
            for c in 0..cols {
                out[r * cols + c] += l * right[k * cols + c];
            }
        }
    }
    out
}

/// `ln D` of one sector on one grid.
struct SectorLogDet {
    value: TwoFloat,
    /// The kink frames and the grid shift `S`, from the Dirichlet call.
    state: Option<DirichletState>,
    /// Condition number of the reduced block.
    cond: f64,
    /// Magnitude of the kink's Schur complement.
    kink_schur_abs: f64,
    /// Error of `value` per unit roundoff, from [`block_amplification`].
    amplification: f64,
}

/// Error of `ln |det A|` per unit roundoff in the curvature products, for a
/// reduced block with condition number `cond` and smallest singular value
/// `smallest`.
///
/// The surface returns its products in one word. In a frame that is
/// orthonormal in `(y, y')` a component of frequency `ω` has
/// `|y| = 1/√(1 + ω²)`, and the rounding of `ω² y` over its decay length `1/ω`
/// moves `y'` by about `ε ω |y| ≤ ε min(ω, 1)`. The Wronskians move by as much,
/// and `δ ln |det A| = tr(A⁻¹ δA)`. The condition number stands for the block
/// that is rounded to one word before its singular values are taken. It
/// alone is not enough: a block of one row has the condition number one, also
/// where the kink has cancelled it down to `e^{−ωβ/2}`.
fn block_amplification(cond: f64, smallest: f64, omega_max: f64) -> f64 {
    cond.max(omega_max.min(1.0) / smallest)
}

/// `ln D` of one sector on the grid of the two `legs`.
///
/// The Dirichlet call returns the kink-frame state, including the grid shift
/// `S`. The Neumann call subtracts that shift.
fn sector_log_det<X, P>(
    prop: &mut Propagator<'_, '_, X, P>,
    legs: &Legs,
    dirichlet_state: Option<&DirichletState>,
) -> Result<SectorLogDet, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let problem = prop.problem;
    let dirichlet = dirichlet_state.is_none();
    let dim = problem.dim;
    let half = 0.5 * problem.beta;
    prop.leg_sensitivity = 0.0;
    let zero = vec![vec![0.0; dim]; dim];
    let (y0, p0, yb, pb) = if dirichlet {
        (
            zero.clone(),
            identity_columns(dim, 1.0),
            zero,
            identity_columns(dim, -1.0),
        )
    } else {
        (
            identity_columns(dim, 1.0),
            zero.clone(),
            identity_columns(dim, 1.0),
            zero,
        )
    };
    let key = (prop.pes.generation(), legs.steps(), dirichlet);
    let reflected = prop.quarter_reflection.is_some();
    let kept = (!reflected).then(|| prop.first_legs.remove(&key)).flatten();
    let first = match kept {
        Some(leg) => leg,
        None => prop.run_leg(&legs.forward, y0, p0, dirichlet)?,
    };
    // Both sectors of each level. The reflected table stores the forward leg so
    // the comparison with both legs propagated does not build it again.
    if reflected && !prop.independent && prop.first_legs.len() < 2 * REFLECTION_LEVELS {
        prop.first_legs.insert(key, first.clone());
    }
    let (yf, pf, ln_f, r_inv_f, r_log_f) = first;
    let (yb, pb, ln_b, r_inv_b, r_log_b) = match prop.quarter_reflection {
        Some(r_mat) => {
            if r_mat.len() != dim * dim || !legs.meet_at(0.5 * half) {
                return Err(SiError::value(
                    "quarter reflection requires a dim × dim matrix and the midpoint matching panel",
                ));
            }
            let sign_y = TwoFloat::from(if dirichlet { -1.0 } else { 1.0 });
            let sign_p = TwoFloat::from(if dirichlet { 1.0 } else { -1.0 });
            let mut yb_ref = vec![vec![TwoFloat::from(0.0); dim]; dim];
            let mut pb_ref = vec![vec![TwoFloat::from(0.0); dim]; dim];
            let mut r_inv_b_ref = vec![vec![TwoFloat::from(0.0); dim]; dim];
            for output_col in 0..dim {
                for row in 0..dim {
                    for input_col in 0..dim {
                        for component in 0..dim {
                            let left = TwoFloat::from(r_mat[row * dim + component]);
                            let right = TwoFloat::from(r_mat[input_col * dim + output_col]);
                            yb_ref[output_col][row] +=
                                sign_y * left * yf[input_col][component] * right;
                            pb_ref[output_col][row] +=
                                sign_p * left * pf[input_col][component] * right;
                            let grown = if r_log_f[input_col] == 0.0 {
                                r_inv_f[input_col][component]
                            } else {
                                materialize_inverse(
                                    r_inv_f[input_col][component],
                                    r_log_f[input_col],
                                )?
                            };
                            r_inv_b_ref[output_col][row] += sign_y * left * grown * right;
                        }
                    }
                }
            }
            (yb_ref, pb_ref, ln_f, r_inv_b_ref, vec![0.0; dim])
        }
        None => prop.run_leg(&legs.backward, yb, pb, dirichlet)?,
    };
    if prop.options.fairgrieve_jepson && prop.leg_sensitivity != 0.0 {
        if !(prop.leg_sensitivity.is_finite() && prop.leg_sensitivity > 0.0) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("projected-column frame defect"),
            });
        }
        return Err(SiError::UnpricedColumnRoundoff {
            route: "fairgrieve-jepson",
        });
    }
    let mut omega = vec![TwoFloat::from(0.0); dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let mut s = TwoFloat::from(0.0);
            for a in 0..dim {
                s += yf[i][a] * pb[j][a] - pf[i][a] * yb[j][a];
            }
            omega[i * dim + j] = s;
        }
    }
    let modes = if dirichlet {
        &problem.dirichlet
    } else {
        &problem.neumann
    };
    let r = modes.count;
    let kept = dim
        .checked_sub(r)
        .ok_or_else(|| SiError::value("more zero modes than propagated directions"))?;
    let qf = frame_coordinates_precise(&yf, &pf, &modes.psi, &modes.psi_dot, r)?;
    let qb = frame_coordinates_precise(&yb, &pb, &modes.psi, &modes.psi_dot, r)?;
    let uc = complement_precise(&qf, dim)?;
    let vc = complement_precise(&qb, dim)?;
    let mut a = vec![TwoFloat::from(0.0); kept * kept];
    for i in 0..kept {
        for j in 0..kept {
            let mut s = TwoFloat::from(0.0);
            for k in 0..dim {
                for l in 0..dim {
                    s += uc[k * kept + i] * omega[k * dim + l] * vc[l * kept + j];
                }
            }
            a[i * kept + j] = s;
        }
    }
    let kink = &problem.dirichlet;
    let rk = kink.count;
    let use_fj = prop.options.fairgrieve_jepson;
    let mut fj_ln_sigma: Option<TwoFloat> = None;
    // `smallest` belongs to the block whose condition number is recorded. The
    // Fairgrieve–Jepson Schur complement is a sum without cancellation.
    let (cond, kink_schur_abs, smallest);
    let state_out = match dirichlet_state {
        None => {
            let mut s = vec![TwoFloat::from(0.0); rk * rk];
            for i in 0..rk {
                for j in 0..rk {
                    for k in 0..dim {
                        for l in 0..dim {
                            s[i * rk + j] += qf[i][k] * omega[k * dim + l] * qb[j][l];
                        }
                    }
                }
            }
            let mut s_fj = s.clone();
            let mut u_tilde = uc.clone();
            let mut v_tilde = vc.clone();
            let mut vl = qf.clone();
            let mut vr = qb.clone();
            if use_fj && rk > 0 && kept > 0 {
                let mut a_t = vec![TwoFloat::from(0.0); kept * kept];
                for i in 0..kept {
                    for j in 0..kept {
                        a_t[i * kept + j] = a[j * kept + i];
                    }
                }
                let mut b10_rows = Vec::with_capacity(rk);
                let mut xr_cols = Vec::with_capacity(rk);
                for m in 0..rk {
                    let mut b01_m = vec![TwoFloat::from(0.0); kept];
                    let mut b10_m = vec![TwoFloat::from(0.0); kept];
                    for i in 0..kept {
                        let mut s01 = TwoFloat::from(0.0);
                        let mut s10 = TwoFloat::from(0.0);
                        for k in 0..dim {
                            for l in 0..dim {
                                s01 += uc[k * kept + i] * omega[k * dim + l] * qb[m][l];
                                s10 += qf[m][k] * omega[k * dim + l] * vc[l * kept + i];
                            }
                        }
                        b01_m[i] = s01;
                        b10_m[i] = s10;
                    }
                    let xr_m = solve_precise(a.clone(), kept, b01_m)?;
                    let xl_m = solve_precise(a_t.clone(), kept, b10_m.clone())?;
                    for k in 0..dim {
                        let mut corr_l = TwoFloat::from(0.0);
                        let mut corr_r = TwoFloat::from(0.0);
                        for i in 0..kept {
                            u_tilde[k * kept + i] += qf[m][k] * xl_m[i];
                            v_tilde[k * kept + i] += qb[m][k] * xr_m[i];
                            corr_l += uc[k * kept + i] * xl_m[i];
                            corr_r += vc[k * kept + i] * xr_m[i];
                        }
                        vl[m][k] -= corr_l;
                        vr[m][k] -= corr_r;
                    }
                    b10_rows.push(b10_m);
                    xr_cols.push(xr_m);
                }
                for m in 0..rk {
                    for n in 0..rk {
                        let mut corr = TwoFloat::from(0.0);
                        for i in 0..kept {
                            corr += b10_rows[m][i] * xr_cols[n][i];
                        }
                        s_fj[m * rk + n] -= corr;
                    }
                }
            }
            let (cond_d, smallest_d) = block_condition_number(&a, kept)?;
            let schur_d = if use_fj {
                s_fj.first().map(|v| precise(v.abs())).unwrap_or(0.0)
            } else {
                s.first().map(|v| precise(v.abs())).unwrap_or(0.0)
            };
            (cond, kink_schur_abs, smallest) = (cond_d, schur_d, smallest_d);
            Some(DirichletState {
                shift: s,
                s_fj,
                yf,
                pf,
                r_inv_f,
                r_log_f,
                yb,
                pb,
                r_inv_b,
                r_log_b,
                qf_orig: qf,
                qb_orig: qb,
                qf: vl,
                qb: vr,
                uc: u_tilde,
                vc: v_tilde,
                a_d: a.clone(),
            })
        }
        Some(d_state) => {
            let shift = &d_state.shift;
            if shift.len() != rk * rk {
                return Err(SiError::value(
                    "the kink shift does not match the Dirichlet zero modes",
                ));
            }
            let into = |cols: Vec<Vec<TwoFloat>>,
                        basis: &[TwoFloat]|
             -> Result<Vec<Vec<TwoFloat>>, SiError> {
                let mut out: Vec<Vec<TwoFloat>> = cols
                    .iter()
                    .map(|c| {
                        (0..kept)
                            .map(|i| {
                                (0..dim).fold(TwoFloat::from(0.0), |sum, k| {
                                    sum + basis[k * kept + i] * c[k]
                                })
                            })
                            .collect()
                    })
                    .collect();
                let mut zeros = vec![vec![TwoFloat::from(0.0); kept]; out.len()];
                orthonormalise_precise(&mut out, &mut zeros)?;
                Ok(out)
            };
            if use_fj && rk > 0 && kept >= rk {
                let kept_d = dim - rk;
                let mut c_f = vec![TwoFloat::from(0.0); dim * dim];
                let mut c_b = vec![TwoFloat::from(0.0); dim * dim];
                let mut g_d = vec![TwoFloat::from(0.0); dim * dim];
                for i in 0..dim {
                    for j in 0..dim {
                        let mut sf = TwoFloat::from(0.0);
                        let mut sb = TwoFloat::from(0.0);
                        let mut sg = TwoFloat::from(0.0);
                        for comp in 0..dim {
                            sf += d_state.yf[i][comp] * yf[j][comp]
                                + d_state.pf[i][comp] * pf[j][comp];
                            sb += d_state.yb[i][comp] * yb[j][comp]
                                + d_state.pb[i][comp] * pb[j][comp];
                            sg += d_state.yf[i][comp] * d_state.yb[j][comp]
                                + d_state.pf[i][comp] * d_state.pb[j][comp];
                        }
                        c_f[i * dim + j] = sf;
                        c_b[i * dim + j] = sb;
                        g_d[i * dim + j] = sg;
                    }
                }
                let e_f = inverse_growth_block(
                    &d_state.r_inv_f,
                    &d_state.r_log_f,
                    &r_inv_f,
                    &r_log_f,
                    -1.0,
                )?;
                let e_b = inverse_growth_block(
                    &d_state.r_inv_b,
                    &d_state.r_log_b,
                    &r_inv_b,
                    &r_log_b,
                    1.0,
                )?;
                let mut c_f_t = vec![TwoFloat::from(0.0); dim * dim];
                let mut e_f_t = vec![TwoFloat::from(0.0); dim * dim];
                let mut vc_d_t = vec![TwoFloat::from(0.0); kept_d * dim];
                let mut uc_n_t = vec![TwoFloat::from(0.0); kept * dim];
                for i in 0..dim {
                    for j in 0..dim {
                        c_f_t[i * dim + j] = c_f[j * dim + i];
                        e_f_t[i * dim + j] = e_f[j * dim + i];
                    }
                    for p in 0..kept_d {
                        vc_d_t[p * dim + i] = d_state.vc[i * kept_d + p];
                    }
                    for p in 0..kept {
                        uc_n_t[p * dim + i] = uc[i * kept + p];
                    }
                }
                let u_a_d = matmul_precise(&d_state.uc, &d_state.a_d, dim, kept_d, kept_d);
                let omega_d_fj = matmul_precise(&u_a_d, &vc_d_t, dim, kept_d, dim);
                let cf_gd = matmul_precise(&c_f_t, &g_d, dim, dim, dim);
                let term1 = matmul_precise(&cf_gd, &e_b, dim, dim, dim);
                let ef_gd = matmul_precise(&e_f_t, &g_d, dim, dim, dim);
                let term2 = matmul_precise(&ef_gd, &c_b, dim, dim, dim);
                let ef_om = matmul_precise(&e_f_t, &omega_d_fj, dim, dim, dim);
                let term3 = matmul_precise(&ef_om, &e_b, dim, dim, dim);
                let mut delta_symp = vec![TwoFloat::from(0.0); dim * dim];
                for idx in 0..(dim * dim) {
                    delta_symp[idx] = term1[idx] - term2[idx] + term3[idx];
                }
                let u_delta = matmul_precise(&uc_n_t, &delta_symp, kept, dim, dim);
                let delta_kept = matmul_precise(&u_delta, &vc, kept, dim, kept);

                let cf_om = matmul_precise(&c_f_t, &omega_d_fj, dim, dim, dim);
                let b0_full = matmul_precise(&cf_om, &c_b, dim, dim, dim);
                let u_b0 = matmul_precise(&uc_n_t, &b0_full, kept, dim, dim);
                let b0 = matmul_precise(&u_b0, &vc, kept, dim, kept);

                let mut wf_cols = Vec::with_capacity(rk);
                let mut wb_cols = Vec::with_capacity(rk);
                for m in 0..rk {
                    wf_cols.push(solve_precise(c_f.clone(), dim, d_state.qf[m].clone())?);
                    wb_cols.push(solve_precise(c_b.clone(), dim, d_state.qb[m].clone())?);
                }
                let kf_tilde = into(wf_cols, &uc)?;
                let kb_tilde = into(wb_cols, &vc)?;
                let n_perp = kept - rk;
                let u_perp = complement_precise(&kf_tilde, kept)?;
                let v_perp = complement_precise(&kb_tilde, kept)?;
                let mut q_l = vec![TwoFloat::from(0.0); kept * kept];
                let mut q_r = vec![TwoFloat::from(0.0); kept * kept];
                let mut q_l_t = vec![TwoFloat::from(0.0); kept * kept];
                for row in 0..kept {
                    for col in 0..n_perp {
                        q_l[row * kept + col] = u_perp[row * n_perp + col];
                        q_r[row * kept + col] = v_perp[row * n_perp + col];
                    }
                    for col in 0..rk {
                        q_l[row * kept + (n_perp + col)] = kf_tilde[col][row];
                        q_r[row * kept + (n_perp + col)] = kb_tilde[col][row];
                    }
                }
                for row in 0..kept {
                    for col in 0..kept {
                        q_l_t[row * kept + col] = q_l[col * kept + row];
                    }
                }
                let ql_delta = matmul_precise(&q_l_t, &delta_kept, kept, kept, kept);
                let mut m_n = matmul_precise(&ql_delta, &q_r, kept, kept, kept);
                if r == 0 {
                    if n_perp > 0 {
                        let mut u_perp_t = vec![TwoFloat::from(0.0); n_perp * kept];
                        for row in 0..kept {
                            for col in 0..n_perp {
                                u_perp_t[col * kept + row] = u_perp[row * n_perp + col];
                            }
                        }
                        let up_b0 = matmul_precise(&u_perp_t, &b0, n_perp, kept, kept);
                        let b_perp = matmul_precise(&up_b0, &v_perp, n_perp, kept, n_perp);
                        for row in 0..n_perp {
                            for col in 0..n_perp {
                                m_n[row * kept + col] += b_perp[row * n_perp + col];
                            }
                        }
                    }
                } else {
                    let kf = into(
                        frame_coordinates_precise(&yf, &pf, &kink.psi, &kink.psi_dot, rk)?,
                        &uc,
                    )?;
                    let kb = into(
                        frame_coordinates_precise(&yb, &pb, &kink.psi, &kink.psi_dot, rk)?,
                        &vc,
                    )?;
                    let mut uk_cols = vec![vec![TwoFloat::from(0.0); kept]; rk];
                    let mut vk_cols = vec![vec![TwoFloat::from(0.0); kept]; rk];
                    for m in 0..rk {
                        for i in 0..kept {
                            let mut su = TwoFloat::from(0.0);
                            let mut sv = TwoFloat::from(0.0);
                            for k in 0..dim {
                                let mut cf_q = TwoFloat::from(0.0);
                                let mut cb_q = TwoFloat::from(0.0);
                                for l in 0..dim {
                                    cf_q += c_f[l * dim + k] * d_state.qf_orig[m][l];
                                    cb_q += c_b[l * dim + k] * d_state.qb_orig[m][l];
                                }
                                su += uc[k * kept + i] * cf_q;
                                sv += vc[k * kept + i] * cb_q;
                            }
                            uk_cols[m][i] = su;
                            vk_cols[m][i] = sv;
                        }
                    }
                    let mut b_full_kept = vec![TwoFloat::from(0.0); kept * kept];
                    for i in 0..kept {
                        for j in 0..kept {
                            let mut corr = TwoFloat::from(0.0);
                            for m in 0..rk {
                                for n in 0..rk {
                                    let sfj = d_state.s_fj[m * rk + n];
                                    corr += (kf[m][i] - uk_cols[m][i]) * sfj * kb[n][j]
                                        + uk_cols[m][i] * sfj * (kb[n][j] - vk_cols[n][j]);
                                }
                            }
                            b_full_kept[i * kept + j] = b0[i * kept + j] - corr;
                        }
                    }
                    let ql_b0 = matmul_precise(&q_l_t, &b_full_kept, kept, kept, kept);
                    let b_rot = matmul_precise(&ql_b0, &q_r, kept, kept, kept);
                    for idx in 0..(kept * kept) {
                        m_n[idx] += b_rot[idx];
                    }
                }
                if n_perp == 0 {
                    let (_, schur_abs) = block_condition_number(&m_n, rk)?;
                    (cond, kink_schur_abs, smallest) = (1.0, schur_abs, f64::INFINITY);
                    fj_ln_sigma = Some(log_abs_det_precise(m_n, rk)?);
                } else {
                    let mut m00 = vec![TwoFloat::from(0.0); n_perp * n_perp];
                    let mut m10 = vec![TwoFloat::from(0.0); rk * n_perp];
                    let mut sigma_fj = vec![TwoFloat::from(0.0); rk * rk];
                    for row in 0..n_perp {
                        for col in 0..n_perp {
                            m00[row * n_perp + col] = m_n[row * kept + col];
                        }
                    }
                    for row in 0..rk {
                        for col in 0..n_perp {
                            m10[row * n_perp + col] = m_n[(n_perp + row) * kept + col];
                        }
                        for col in 0..rk {
                            sigma_fj[row * rk + col] = m_n[(n_perp + row) * kept + (n_perp + col)];
                        }
                    }
                    let (cond_00, smallest_00) = block_condition_number(&m00, n_perp)?;
                    let ln_det_00 = log_abs_det_precise(m00.clone(), n_perp)?;
                    for col in 0..rk {
                        let mut rhs_col = vec![TwoFloat::from(0.0); n_perp];
                        for row in 0..n_perp {
                            rhs_col[row] = m_n[row * kept + (n_perp + col)];
                        }
                        let z_col = solve_precise(m00.clone(), n_perp, rhs_col)?;
                        for row in 0..rk {
                            let mut corr = TwoFloat::from(0.0);
                            for p in 0..n_perp {
                                corr += m10[row * n_perp + p] * z_col[p];
                            }
                            sigma_fj[row * rk + col] -= corr;
                        }
                    }
                    let (_, schur_abs) = block_condition_number(&sigma_fj, rk)?;
                    let ln_det_schur = log_abs_det_precise(sigma_fj, rk)?;
                    (cond, kink_schur_abs, smallest) = (cond_00, schur_abs, smallest_00);
                    fj_ln_sigma = Some(ln_det_00 + ln_det_schur);
                }
            } else {
                let kf = into(
                    frame_coordinates_precise(&yf, &pf, &kink.psi, &kink.psi_dot, rk)?,
                    &uc,
                )?;
                let kb = into(
                    frame_coordinates_precise(&yb, &pb, &kink.psi, &kink.psi_dot, rk)?,
                    &vc,
                )?;
                for i in 0..kept {
                    for j in 0..kept {
                        let mut s = TwoFloat::from(0.0);
                        for m in 0..rk {
                            for n in 0..rk {
                                s += kf[m][i] * shift[m * rk + n] * kb[n][j];
                            }
                        }
                        a[i * kept + j] -= s;
                    }
                }
                let (cond_n, smallest_n) = block_condition_number(&a, kept)?;
                (cond, kink_schur_abs, smallest) = (cond_n, smallest_n, smallest_n);
            }
            None
        }
    };
    let amplification = if kept == 0 {
        1.0
    } else {
        block_amplification(cond, smallest, problem.omega_max)
    };
    /// Empty-product identity for r == dim; the d = 1 Dirichlet sector needs it.
    const EMPTY_LOG_DETERMINANT: f64 = 0.0;
    let roundoff_matrix = if prop.leg_sensitivity > 0.0 && fj_ln_sigma.is_none() && kept > 0 {
        Some(a.clone())
    } else {
        None
    };
    let ln_sigma = if let Some(val) = fj_ln_sigma {
        val
    } else if kept == 0 {
        TwoFloat::from(EMPTY_LOG_DETERMINANT)
    } else if kept == 1 {
        let magnitude = a[0].abs();
        if precise(magnitude).partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(SiError::runtime(
                "the matched Wronskian lost a nonzero direction",
            ));
        }
        logarithm(magnitude)
    } else if problem.precise {
        log_abs_det_precise(a, kept)?
    } else {
        let a: Vec<f64> = a.into_iter().map(precise).collect();
        let sv = linalg::svd_values(&a, kept, kept)?;
        let mut log_product = 0.0;
        for s in &sv {
            if (*s).partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                return Err(SiError::runtime(
                    "the matched Wronskian lost a nonzero direction",
                ));
            }
            log_product += s.ln();
        }
        TwoFloat::from(log_product)
    };
    charge_removal_roundoff(prop, roundoff_matrix.as_deref(), kept)?;
    Ok(SectorLogDet {
        value: ln_f
            + ln_b
            + ln_sigma
            + TwoFloat::from(modes.log_ratio(dim)? + problem.free as f64 * half.ln()),
        state: state_out,
        cond,
        kink_schur_abs,
        amplification,
    })
}

fn matched_sector_log_det<X>(
    problem: &SectorProblem<'_, X>,
    forward: PropagatedFrame,
    backward: PropagatedFrame,
    shift: Option<&[TwoFloat]>,
    dirichlet: bool,
) -> Result<(TwoFloat, Vec<TwoFloat>), SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
{
    let PropagatedFrame {
        y: yf,
        p: pf,
        log_det: ln_f,
    } = forward;
    let PropagatedFrame {
        y: yb,
        p: pb,
        log_det: ln_b,
    } = backward;
    let dim = problem.dim;
    let half = 0.5 * problem.beta;
    let mut omega = vec![TwoFloat::from(0.0); dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let mut s = TwoFloat::from(0.0);
            for a in 0..dim {
                s = s + yf[i][a] * pb[j][a] - pf[i][a] * yb[j][a];
            }
            omega[i * dim + j] = s;
        }
    }
    let modes = if dirichlet {
        &problem.dirichlet
    } else {
        &problem.neumann
    };
    let r = modes.count;
    let kept = dim
        .checked_sub(r)
        .ok_or_else(|| SiError::value("more zero modes than propagated directions"))?;
    let qf = frame_coordinates_precise(&yf, &pf, &modes.psi, &modes.psi_dot, r)?;
    let qb = frame_coordinates_precise(&yb, &pb, &modes.psi, &modes.psi_dot, r)?;
    let uc = complement_precise(&qf, dim)?;
    let vc = complement_precise(&qb, dim)?;
    let mut a = vec![TwoFloat::from(0.0); kept * kept];
    for i in 0..kept {
        for j in 0..kept {
            let mut s = TwoFloat::from(0.0);
            for k in 0..dim {
                for l in 0..dim {
                    s = s + uc[k * kept + i] * omega[k * dim + l] * vc[l * kept + j];
                }
            }
            a[i * kept + j] = s;
        }
    }
    let kink = &problem.dirichlet;
    let rk = kink.count;
    let lattice = match shift {
        None => {
            let mut s = vec![TwoFloat::from(0.0); rk * rk];
            for i in 0..rk {
                for j in 0..rk {
                    for k in 0..dim {
                        for l in 0..dim {
                            s[i * rk + j] += qf[i][k] * omega[k * dim + l] * qb[j][l];
                        }
                    }
                }
            }
            s
        }
        Some(shift) => {
            if shift.len() != rk * rk {
                return Err(SiError::value(
                    "the kink shift does not match the Dirichlet zero modes",
                ));
            }
            let into = |cols: Vec<Vec<TwoFloat>>,
                        basis: &[TwoFloat]|
             -> Result<Vec<Vec<TwoFloat>>, SiError> {
                let mut out: Vec<Vec<TwoFloat>> = cols
                    .iter()
                    .map(|c| {
                        (0..kept)
                            .map(|i| {
                                (0..dim).fold(TwoFloat::from(0.0), |sum, k| {
                                    sum + basis[k * kept + i] * c[k]
                                })
                            })
                            .collect()
                    })
                    .collect();
                let mut zeros = vec![vec![TwoFloat::from(0.0); kept]; out.len()];
                orthonormalise_precise(&mut out, &mut zeros)?;
                Ok(out)
            };
            let kf = into(
                frame_coordinates_precise(&yf, &pf, &kink.psi, &kink.psi_dot, rk)?,
                &uc,
            )?;
            let kb = into(
                frame_coordinates_precise(&yb, &pb, &kink.psi, &kink.psi_dot, rk)?,
                &vc,
            )?;
            for i in 0..kept {
                for j in 0..kept {
                    let mut s = TwoFloat::from(0.0);
                    for m in 0..rk {
                        for n in 0..rk {
                            s += kf[m][i] * shift[m * rk + n] * kb[n][j];
                        }
                    }
                    a[i * kept + j] -= s;
                }
            }
            Vec::new()
        }
    };
    /// Empty-product identity for r == dim; the d = 1 Dirichlet sector needs it.
    const EMPTY_LOG_DETERMINANT: f64 = 0.0;
    let ln_sigma = if kept == 0 {
        TwoFloat::from(EMPTY_LOG_DETERMINANT)
    } else if kept == 1 {
        let magnitude = a[0].abs();
        if !(precise(magnitude) > 0.0) {
            return Err(SiError::runtime(
                "the matched Wronskian lost a nonzero direction",
            ));
        }
        logarithm(magnitude)
    } else if problem.precise {
        log_abs_det_precise(a, kept)?
    } else {
        let a: Vec<f64> = a.into_iter().map(precise).collect();
        let sv = linalg::svd_values(&a, kept, kept)?;
        let mut log_product = 0.0;
        for s in &sv {
            if !(*s > 0.0) {
                return Err(SiError::runtime(
                    "the matched Wronskian lost a nonzero direction",
                ));
            }
            log_product += s.ln();
        }
        TwoFloat::from(log_product)
    };
    Ok((
        ln_f + ln_b
            + ln_sigma
            + TwoFloat::from(modes.log_ratio(dim)? + problem.free as f64 * half.ln()),
        lattice,
    ))
}
fn frobenius_gap(left: &[f64], right: &[f64]) -> Result<f64, SiError> {
    if left.len() != right.len() {
        return Err(SiError::value(
            "the frozen sector curvatures have incompatible dimensions",
        ));
    }
    let value = left
        .iter()
        .zip(right)
        .fold(0.0, |sum, (a, b)| {
            let gap = a - b;
            sum + gap * gap
        })
        .sqrt();
    if !value.is_finite() {
        return Err(SiError::runtime(
            "the frozen sector curvature gap was not finite",
        ));
    }
    Ok(value)
}

fn cached_curvature<X, P>(
    prop: &mut Propagator<'_, '_, X, P>,
    cache: &mut HashMap<Vec<u64>, CurvatureSample>,
    tau: f64,
) -> Result<CurvatureSample, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let x = (prop.problem.orbit_at)(tau)?;
    if x.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime(
            "the log-domain sector orbit was not finite",
        ));
    }
    let key: Vec<u64> = x.iter().map(|value| value.to_bits()).collect();
    if let Some(sample) = cache.get(&key) {
        return Ok(sample.clone());
    }
    let sample = prop.curvature_matrix(&x)?;
    cache.insert(key, sample.clone());
    Ok(sample)
}

fn frozen_step(matrix: Vec<f64>, dim: usize, duration: f64) -> Result<AnalyticStep, SiError> {
    let (values, vectors) = linalg::eigh(&matrix, dim)?;
    if values.iter().any(|value| !value.is_finite())
        || vectors.iter().any(|value| !value.is_finite())
    {
        return Err(SiError::runtime(
            "the frozen sector eigensystem was not finite",
        ));
    }
    Ok(AnalyticStep {
        duration,
        values,
        vectors,
    })
}

fn curvature_cells<X, P>(
    prop: &mut Propagator<'_, '_, X, P>,
    cache: &mut HashMap<Vec<u64>, CurvatureSample>,
    intervals: &[(f64, f64)],
    tol: f64,
) -> Result<Vec<CurvatureCell>, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let dim = prop.problem.dim;
    let half = 0.5 * prop.problem.beta;
    let root = 3.0_f64.sqrt();
    let low = (3.0 - 2.0 * root) / 6.0;
    let high = (3.0 + 2.0 * root) / 6.0;
    let mut cells = Vec::with_capacity(intervals.len());
    for &(start, end) in intervals {
        let duration = end - start;
        if !(duration > 0.0 && duration.is_finite()) {
            return Err(SiError::value(
                "the log-domain chirp partition is not strictly increasing",
            ));
        }
        let centre = 0.5 * (start + end);
        let offset = 0.5 * duration / root;
        let left = cached_curvature(prop, cache, centre - offset)?;
        let middle = cached_curvature(prop, cache, centre)?;
        let right = cached_curvature(prop, cache, centre + offset)?;
        let mut first = vec![0.0; dim * dim];
        let mut second = vec![0.0; dim * dim];
        for entry in 0..dim * dim {
            first[entry] = high * left.matrix[entry] + low * right.matrix[entry];
            second[entry] = low * left.matrix[entry] + high * right.matrix[entry];
        }
        let variation = frobenius_gap(&first, &second)?
            .max(frobenius_gap(&left.matrix, &middle.matrix)?)
            .max(frobenius_gap(&middle.matrix, &right.matrix)?);
        // This is the same left-freezing perturbation budget used by
        // `shooting`: h/2 times the curvature change. The two commutator-free
        // half steps put h/4 on their difference. The skew part discarded
        // before the symmetric eigensolve is charged over the whole cell.
        let bar = 0.25 * duration * variation
            + duration / 3.0 * (left.symmetry_bar + middle.symmetry_bar + right.symmetry_bar);
        let allowance = 0.5 * tol * duration / half;
        let steps = if bar <= allowance {
            let average: Vec<f64> = first
                .iter()
                .zip(&second)
                .map(|(a, b)| 0.5 * (a + b))
                .collect();
            vec![frozen_step(average, dim, duration)?]
        } else {
            vec![
                frozen_step(first, dim, 0.5 * duration)?,
                frozen_step(second, dim, 0.5 * duration)?,
            ]
        };
        cells.push(CurvatureCell {
            start,
            end,
            bar,
            steps,
        });
    }
    Ok(cells)
}

fn analytic_sector_log_det<X, P>(
    prop: &mut Propagator<'_, '_, X, P>,
    cells: &[CurvatureCell],
    shift: Option<&[TwoFloat]>,
) -> Result<(TwoFloat, Vec<TwoFloat>), SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let problem = prop.problem;
    let dim = problem.dim;
    let half = 0.5 * problem.beta;
    let star = problem.tau_star;
    let dirichlet = shift.is_none();
    let zero = vec![vec![0.0; dim]; dim];
    let (y0, p0, yb, pb) = if dirichlet {
        (
            zero.clone(),
            identity_columns(dim, 1.0),
            zero,
            identity_columns(dim, -1.0),
        )
    } else {
        (
            identity_columns(dim, 1.0),
            zero.clone(),
            identity_columns(dim, 1.0),
            zero,
        )
    };
    let mut forward = Vec::new();
    let mut backward = Vec::new();
    for cell in cells {
        if cell.end <= star {
            forward.extend(cell.steps.iter().cloned());
        } else if cell.start >= star {
            backward.extend(cell.steps.iter().cloned());
        } else {
            return Err(SiError::runtime(
                "the log-domain partition did not break at the kink",
            ));
        }
    }
    if forward.is_empty()
        || backward.is_empty()
        || cells.first().map(|cell| cell.start.to_bits()) != Some(0.0_f64.to_bits())
        || cells.last().map(|cell| cell.end.to_bits()) != Some(half.to_bits())
    {
        return Err(SiError::value(
            "the log-domain partition does not cover both sector legs",
        ));
    }
    backward.reverse();
    let forward_frame = prop.run_analytic(forward.into_iter().map(|step| (step, 1.0)), y0, p0)?;
    let backward_frame =
        prop.run_analytic(backward.into_iter().map(|step| (step, -1.0)), yb, pb)?;
    matched_sector_log_det(problem, forward_frame, backward_frame, shift, dirichlet)
}

/// Opt-in log-domain Forman determinant on a physical-time chirp partition.
///
/// Every partition cell is sampled at its two Gauss points. A cell whose
/// system-derived freezing perturbation fits its share of `tol` is one
/// analytic constant-curvature transfer; the others take two half transfers.
/// The chirp cells are bisected until the last two determinant refinements
/// meet the same half-gap test as [`sector_ratio`]; no sampled freezing
/// diagnostic is promoted to an unobserved determinant-error bound.
/// Hyperbolic growth is accumulated as a logarithm and internal QR steps make
/// no additional [`Pes::product`] calls. The default path is unchanged.
pub fn sector_ratio_logdomain<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    tol: f64,
    partition: &ChirpGrid,
) -> Result<SectorDet, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let d = problem.masses.len();
    if problem.basis.len() != d * problem.dim || problem.dim + problem.free != d {
        return Err(SiError::value(
            "the propagated basis does not fit the coordinates",
        ));
    }
    if !(problem.omega_max > 0.0 && tol > 0.0 && tol.is_finite()) {
        return Err(SiError::value(
            "the determinant needs a positive frequency and tolerance",
        ));
    }
    let half = 0.5 * problem.beta;
    let omega = 2.0 * crate::spectral::PI / partition.beta;
    let first_phase =
        partition.phi.first().copied().ok_or_else(|| {
            SiError::value("the log-domain chirp partition has no first endpoint")
        })?;
    let last_phase = partition
        .phi
        .last()
        .copied()
        .ok_or_else(|| SiError::value("the log-domain chirp partition has no last endpoint"))?;
    let mapped_first = partition.map.inverse(first_phase)?.theta / omega;
    let mapped_last = partition.map.inverse(last_phase)?.theta / omega;
    let first =
        partition.tau.first().copied().ok_or_else(|| {
            SiError::value("the log-domain chirp partition has no first endpoint")
        })?;
    let last = partition
        .tau
        .last()
        .copied()
        .ok_or_else(|| SiError::value("the log-domain chirp partition has no last endpoint"))?;
    if first.to_bits() != mapped_first.to_bits() || last.to_bits() != mapped_last.to_bits() {
        return Err(SiError::value(
            "the log-domain chirp partition endpoints do not match its map inversion",
        ));
    }
    // ChirpGrid obtains each physical endpoint from ChirpMap::inverse and a
    // division by its map frequency. Take the resulting endpoint residuals
    // from that same dependency computation instead of attributing them only
    // to the subtraction performed by this validation. The orbit continuation
    // stores beta through its logarithm, so transfer the dependency's bound
    // from its reconstructed period to the determinant period by the triangle
    // inequality. `next_up` directs the one bound addition outward.
    let source_half = 0.5 * partition.beta;
    let first_endpoint_bar = mapped_first.abs();
    let inversion_endpoint_bar = (mapped_last - source_half).abs();
    let period_endpoint_bar = (source_half - half).abs();
    let last_endpoint_bar = if inversion_endpoint_bar == 0.0 && period_endpoint_bar == 0.0 {
        0.0
    } else {
        (inversion_endpoint_bar + period_endpoint_bar).next_up()
    };
    #[cfg(test)]
    eprintln!(
        "chirp endpoint certificate: beta {:.12e}, residual {:.12e}, inversion {:.12e}, period transfer {:.12e}, bound {:.12e}",
        problem.beta,
        (last - half).abs(),
        inversion_endpoint_bar,
        period_endpoint_bar,
        last_endpoint_bar
    );
    if partition.tau.len() < 2
        || first.abs() > first_endpoint_bar
        || (last - half).abs() > last_endpoint_bar
        || partition
            .tau
            .windows(2)
            .any(|pair| pair[1].partial_cmp(&pair[0]) != Some(std::cmp::Ordering::Greater))
        || !(problem.tau_star > 0.0 && problem.tau_star < half)
    {
        return Err(SiError::value(
            "the log-domain determinant needs an ordered half-period partition and an interior kink",
        ));
    }
    let mut points = partition.tau.clone();
    points[0] = 0.0;
    let last = points.len() - 1;
    points[last] = half;
    if points
        .binary_search_by(|value| value.total_cmp(&problem.tau_star))
        .is_err()
    {
        points.push(problem.tau_star);
        points.sort_by(f64::total_cmp);
    }
    let coarse = points.len() - 1;
    let mut intervals: Vec<(f64, f64)> = points.windows(2).map(|pair| (pair[0], pair[1])).collect();
    let mut prop = open_propagator(problem, pes, SectorOptions::default(), None)?;
    let mut cache = HashMap::new();
    let mut previous: Option<TwoFloat> = None;
    let mut last_gap = f64::INFINITY;
    let mut level = 0usize;
    loop {
        level += 1;
        let cells = curvature_cells(&mut prop, &mut cache, &intervals, tol)?;
        let freezing_bar: f64 = cells.iter().map(|cell| cell.bar).sum();
        if !freezing_bar.is_finite() {
            return Err(SiError::runtime(
                "the log-domain freezing bar was not finite",
            ));
        }
        let (ln_b, shift) = analytic_sector_log_det(&mut prop, &cells, None)?;
        let (ln_c, _) = analytic_sector_log_det(&mut prop, &cells, Some(&shift))?;
        let value = ln_b + ln_c;
        if !precise(value).is_finite() {
            return Err(SiError::runtime(
                "a log-domain sector determinant was not finite",
            ));
        }
        let gap = previous
            .map(|old| precise((value - old).abs()))
            .unwrap_or(f64::INFINITY);
        eprintln!(
            "log-domain sector determinant level {level}: {} cells, value {:.12e}, freezing {freezing_bar:.3e}, gap {gap:.3e}",
            cells.len(),
            precise(value)
        );
        if previous.is_some() && 0.5 * gap <= tol {
            let raw = -0.5 * (d as f64 * 4.0_f64.ln() + precise(value))
                + problem.removed as f64 * problem.beta.ln();
            return Ok(SectorDet {
                raw,
                jumps: Vec::new(),
                bar: 0.5 * gap,
                continuum_estimate: 0.5 * gap,
                step_estimate: 0.5 * gap,
                noise: 0.0,
                unstable_mode: 0.0,
                products: prop.products,
                levels: level,
                coarse_steps: coarse,
                // This path does not form the Störmer blocks those fields measure.
                dirichlet_cond: None,
                neumann_cond: None,
                kink_schur_abs: None,
                product_change: None,
                reflection_error: 0.0,
            });
        }
        if previous.is_some() && gap.partial_cmp(&last_gap) != Some(std::cmp::Ordering::Less) {
            return Err(SiError::sector(SectorRefusal::Stalled {
                level,
                gap,
                previous: last_gap,
                roundoff: None,
                tol,
            }));
        }
        if previous.is_some() {
            last_gap = gap;
        }
        previous = Some(value);
        let mut refined = Vec::with_capacity(intervals.len() * 2);
        for cell in cells {
            let midpoint = 0.5 * (cell.start + cell.end);
            if !(midpoint > cell.start && midpoint < cell.end) {
                return Err(SiError::coarse(
                    "the log-domain chirp cell can no longer be bisected",
                ));
            }
            refined.push((cell.start, midpoint));
            refined.push((midpoint, cell.end));
        }
        intervals = refined;
    }
}

/// Kink Schur value together with an absolute rounding enclosure.
///
/// `abs_error` encloses rounding of the nodal drift–kick–drift map: the
/// accumulated unit roundoff, the f64 exp/ln that rebuild a scaled column,
/// and the SVD gap of the bordered solve. The frames and the kink sample
/// meet at the node, so the half-cell mismatch is not an extra term. The
/// frozen nodal curvature is the map being certified. `resolved` returns
/// [`SiError::UnresolvedKinkSign`] when this enclosure contains zero or
/// could not be formed. That is a refusal, not a smaller stand-in radius.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FjSchur {
    pub value: f64,
    pub abs_error: f64,
}

impl FjSchur {
    pub(crate) fn resolved(self) -> Result<f64, SiError> {
        if !self.value.is_finite() || self.abs_error.is_nan() || self.abs_error < 0.0 {
            return Err(SiError::runtime(
                "the Fairgrieve-Jepson kink estimate was not finite",
            ));
        }
        if self.abs_error.is_infinite() || self.value.abs() <= self.abs_error {
            return Err(SiError::UnresolvedKinkSign {
                value: self.value,
                radius: self.abs_error,
            });
        }
        Ok(self.value)
    }
}

/// Absolute rounding bound for the propagated frames.
///
/// Each of the `48 * steps * dim²` arithmetic operations is charged one
/// binary64 unit roundoff through [`rounding_gamma`]. A nonzero column scale
/// is rebuilt with `exp`, so that magnitude is widened by the elementary
/// charge in [`crate::certified_math::ELEMENTARY_STEPS`] before the
/// accumulation. TwoFloat is tighter than this model. When `nε ≥ 1` the
/// first-order factor is not an enclosure and the bound is infinite, which
/// [`FjSchur::resolved`] refuses. An empty or all-zero frame has no magnitude
/// and is refused, rather than replaced by a unit floor.
fn propagation_abs_estimate(
    frames: &[&[Vec<TwoFloat>]],
    logs: &[&[f64]],
    steps: usize,
    dim: usize,
) -> Result<f64, SiError> {
    let mut max_abs = 0.0_f64;
    let mut saw_column = false;
    for (frame, log) in frames.iter().zip(logs.iter()) {
        for (column, scale) in frame.iter().zip(log.iter()) {
            saw_column = true;
            if !scale.is_finite() {
                return Err(SiError::runtime("the inverse-growth scale overflowed"));
            }
            let growth = if *scale == 0.0 {
                1.0
            } else {
                let growth = scale.exp();
                if !growth.is_finite() {
                    return Ok(f64::INFINITY);
                }
                let elementary = match rounding_gamma(crate::certified_math::ELEMENTARY_STEPS) {
                    Ok(gamma) => gamma,
                    Err(_) => return Ok(f64::INFINITY),
                };
                let widened = growth * (1.0 + elementary);
                if !widened.is_finite() {
                    return Ok(f64::INFINITY);
                }
                widened
            };
            for value in column {
                let magnitude = precise(*value).abs();
                if !magnitude.is_finite() {
                    return Err(SiError::runtime(
                        "a propagated fluctuation column was not finite",
                    ));
                }
                let grown = magnitude * growth;
                if !grown.is_finite() {
                    return Ok(f64::INFINITY);
                }
                if grown > max_abs {
                    max_abs = grown;
                }
            }
        }
    }
    if !saw_column || max_abs == 0.0 {
        return Err(SiError::runtime(
            "a propagated fluctuation frame has no finite magnitude",
        ));
    }
    let ops = (steps as u64)
        .checked_mul(dim as u64)
        .and_then(|value| value.checked_mul(dim as u64))
        .and_then(|value| value.checked_mul(48));
    let ops = match ops.and_then(|value| usize::try_from(value).ok()) {
        Some(ops) => ops,
        None => return Ok(f64::INFINITY),
    };
    let gamma = match rounding_gamma(ops) {
        Ok(gamma) => gamma,
        Err(_) => return Ok(f64::INFINITY),
    };
    let err = gamma * max_abs;
    if !err.is_finite() {
        return Ok(f64::INFINITY);
    }
    Ok(err)
}

/// Outward sum of two nonnegative shares.
///
/// The sum stays at or above the exact sum. An exact sum is unchanged.
/// A non-finite or negative share is not a radius: the result is infinite
/// and [`FjSchur::resolved`] refuses it. Both shares zero stay zero. A
/// comparison with `<=` against either share would turn that exact zero
/// into an infinite radius.
fn widened_nonnegative_sum(left: f64, right: f64) -> f64 {
    outward_add(left, right)
}

fn invalid_share(value: f64) -> bool {
    !value.is_finite() || value < 0.0
}

fn outward_add(left: f64, right: f64) -> f64 {
    if invalid_share(left) || invalid_share(right) {
        return f64::INFINITY;
    }
    let sum = crate::outward::add_up(left, right);
    if !sum.is_finite() || sum < left || sum < right {
        f64::INFINITY
    } else {
        sum
    }
}

fn outward_mul(left: f64, right: f64) -> f64 {
    if invalid_share(left) || invalid_share(right) {
        return f64::INFINITY;
    }
    let product = crate::outward::mul_up(left, right);
    if product.is_finite() {
        product
    } else {
        f64::INFINITY
    }
}

fn outward_sub_down(left: f64, right: f64) -> f64 {
    if !left.is_finite() || !right.is_finite() {
        return f64::NEG_INFINITY;
    }
    let difference = crate::outward::sub_down(left, right);
    if difference.is_nan() {
        f64::NEG_INFINITY
    } else {
        difference
    }
}

fn outward_div(numerator: f64, denominator: f64) -> f64 {
    if invalid_share(numerator) || !denominator.is_finite() || denominator <= 0.0 {
        return f64::INFINITY;
    }
    let quotient = crate::outward::div_up(numerator, denominator);
    if quotient.is_finite() {
        quotient
    } else {
        f64::INFINITY
    }
}

/// Absolute bounds for a TwoFloat whose real value is `hi + lo`.
///
/// A zero low word is an exact binary64 magnitude. Otherwise the rounded
/// sum lies between its neighbors, and the absolute value takes the outward
/// endpoint.
fn twofloat_abs_upper(value: TwoFloat) -> Result<f64, SiError> {
    twofloat_abs_bounds(value).map(|bounds| bounds.1)
}

fn twofloat_abs_lower(value: TwoFloat) -> Result<f64, SiError> {
    twofloat_abs_bounds(value).map(|bounds| bounds.0)
}

fn twofloat_abs_bounds(value: TwoFloat) -> Result<(f64, f64), SiError> {
    let hi = value.hi();
    let lo = value.lo();
    if !hi.is_finite() || !lo.is_finite() {
        return Err(SiError::runtime(
            "Fairgrieve-Jepson kink Schur complement was not finite",
        ));
    }
    if lo == 0.0 {
        let magnitude = hi.abs();
        return Ok((magnitude, magnitude));
    }
    let rounded = hi + lo;
    if !rounded.is_finite() {
        return Err(SiError::runtime(
            "Fairgrieve-Jepson kink Schur complement was not finite",
        ));
    }
    let low = rounded.next_down();
    let high = rounded.next_up();
    let lower = if low <= 0.0 && high >= 0.0 {
        0.0
    } else {
        low.abs().min(high.abs())
    };
    let upper = low.abs().max(high.abs());
    Ok((lower, upper))
}

/// Divide the Schur value by the Neumann overlap and enclose the quotient.
///
/// `propagated` bounds the absolute error on both the numerator and the
/// denominator. `extra` is the further absolute error on the numerator from
/// the bordered solve. For `|θ_D| <= propagated` and
/// `|θ_N| <= propagated + extra`,
///
/// `|q − N/D| <= (δ_N |D| + |N| δ_D) / (|D| (|D| − δ_D))`
///
/// when `|D| > δ_D`, and the quotient is unbounded otherwise. The factor
/// `|D| / (|D| − δ_D)` is the solve and propagation amplification. Each
/// nonnegative upper bound rounds with `next_up`, and the denominator gap
/// rounds with `next_down`. The gap between the reported binary64 value and
/// `N/D` is added the same way. A non-positive gap, or a bound that
/// overflows, is an infinite radius, which [`FjSchur::resolved`] refuses
/// instead of certifying a sign.
fn schur_estimate(
    numerator: TwoFloat,
    denominator: TwoFloat,
    propagated: f64,
    extra: f64,
) -> Result<FjSchur, SiError> {
    let numerator_error = if invalid_share(propagated) || invalid_share(extra) {
        f64::INFINITY
    } else {
        outward_add(propagated, extra)
    };
    schur_estimate_of(numerator, denominator, numerator_error, propagated)
}

/// [`schur_estimate`] with `|θ_N| <= delta_n` and `|θ_D| <= propagated`.
fn schur_estimate_of(
    numerator: TwoFloat,
    denominator: TwoFloat,
    delta_n: f64,
    propagated: f64,
) -> Result<FjSchur, SiError> {
    let value = precise(quotient(numerator, denominator));
    if !value.is_finite() {
        return Err(SiError::runtime(
            "Fairgrieve-Jepson kink Schur complement was not finite",
        ));
    }
    let numerator_upper = twofloat_abs_upper(numerator)?;
    let denominator_lower = twofloat_abs_lower(denominator)?;
    if !numerator_upper.is_finite() || !denominator_lower.is_finite() {
        return Err(SiError::runtime(
            "Fairgrieve-Jepson kink Schur complement was not finite",
        ));
    }
    if !(denominator_lower > 0.0) {
        return Ok(FjSchur {
            value,
            abs_error: f64::INFINITY,
        });
    }
    if invalid_share(propagated) || invalid_share(delta_n) {
        return Ok(FjSchur {
            value,
            abs_error: f64::INFINITY,
        });
    }
    let gap = outward_sub_down(denominator_lower, propagated);
    if !(gap.is_finite() && gap > 0.0) || !delta_n.is_finite() {
        return Ok(FjSchur {
            value,
            abs_error: f64::INFINITY,
        });
    }
    let term_n = outward_div(delta_n, gap);
    let weighted = outward_mul(numerator_upper, propagated);
    let scale = denominator_lower * gap;
    if !scale.is_finite() || !(scale > 0.0) {
        return Ok(FjSchur {
            value,
            abs_error: f64::INFINITY,
        });
    }
    let scale_lower = scale.next_down();
    if !(scale_lower > 0.0) {
        return Ok(FjSchur {
            value,
            abs_error: f64::INFINITY,
        });
    }
    let term_d = outward_div(weighted, scale_lower);
    let model = outward_add(term_n, term_d);
    let defect = (TwoFloat::from(value) * denominator - numerator).abs();
    let defect_upper = twofloat_abs_upper(defect)?;
    let conversion = outward_div(defect_upper, denominator_lower);
    let abs_error = if conversion == 0.0 {
        model
    } else {
        outward_add(model, conversion)
    };
    let abs_error = if abs_error.is_finite() {
        abs_error
    } else {
        f64::INFINITY
    };
    Ok(FjSchur { value, abs_error })
}

/// Absolute error of one log-domain product `left * right * exp(left_log + right_log)`.
///
/// A zero pair of scales is a TwoFloat product, charged one unit roundoff on
/// its f64 magnitude. A nonzero scale evaluates two logarithms and one
/// exponential in f64. Each elementary evaluation is charged
/// [`crate::certified_math::ELEMENTARY_STEPS`] unit roundoffs. The product
/// that [`inverse_pair`] refuses is refused here as well.
fn inverse_pair_abs_error(
    left: TwoFloat,
    left_log: f64,
    right: TwoFloat,
    right_log: f64,
) -> Result<f64, SiError> {
    if left_log == 0.0 && right_log == 0.0 {
        let magnitude = precise((left * right).abs());
        if !magnitude.is_finite() {
            return Err(SiError::runtime(
                "the inverse-growth product overflowed before cancellation",
            ));
        }
        let gamma = match rounding_gamma(1) {
            Ok(gamma) => gamma,
            Err(_) => return Ok(f64::INFINITY),
        };
        let err = magnitude * gamma;
        return Ok(if err.is_finite() { err } else { f64::INFINITY });
    }
    let left_f = precise(left);
    let right_f = precise(right);
    if !left_f.is_finite() || !right_f.is_finite() {
        return Err(SiError::runtime(
            "the inverse-growth product overflowed before cancellation",
        ));
    }
    if left_f == 0.0 || right_f == 0.0 {
        return Ok(0.0);
    }
    let log_abs = left_log + right_log + left_f.abs().ln() + right_f.abs().ln();
    if !log_abs.is_finite() || log_abs > f64::MAX.ln() {
        return Err(SiError::runtime(
            "the inverse-growth product overflowed before cancellation",
        ));
    }
    let magnitude = log_abs.exp();
    if !magnitude.is_finite() {
        return Err(SiError::runtime(
            "the inverse-growth product overflowed before cancellation",
        ));
    }
    let elementary = 3 * crate::certified_math::ELEMENTARY_STEPS;
    let gamma = match rounding_gamma(elementary) {
        Ok(gamma) => gamma,
        Err(_) => return Ok(f64::INFINITY),
    };
    let err = magnitude * gamma;
    Ok(if err.is_finite() { err } else { f64::INFINITY })
}

/// Absolute error of `E[i, j] = sign * Σ_a R_D^{-1}[i, a] R_N^{-1}[j, a]`.
///
/// The sign does not change the magnitude. Each summand contributes
/// [`inverse_pair_abs_error`], and the sum of `dim` terms is charged
/// [`rounding_gamma`].
fn inverse_growth_abs_error(
    r_d: &[Vec<TwoFloat>],
    log_d: &[f64],
    r_n: &[Vec<TwoFloat>],
    log_n: &[f64],
) -> Result<f64, SiError> {
    let dim = r_d.len();
    let mut total = 0.0_f64;
    for i in 0..dim {
        for j in 0..dim {
            let mut magnitude_sum = 0.0_f64;
            let mut error_sum = 0.0_f64;
            for a in 0..dim {
                let left = r_d[i][a];
                let right = r_n[j][a];
                error_sum += inverse_pair_abs_error(left, log_d[i], right, log_n[j])?;
                let magnitude = if log_d[i] == 0.0 && log_n[j] == 0.0 {
                    precise((left * right).abs())
                } else if precise(left) == 0.0 || precise(right) == 0.0 {
                    0.0
                } else {
                    let log_abs =
                        log_d[i] + log_n[j] + precise(left).abs().ln() + precise(right).abs().ln();
                    log_abs.exp()
                };
                if !magnitude.is_finite() {
                    return Ok(f64::INFINITY);
                }
                magnitude_sum += magnitude;
            }
            let summation = match rounding_gamma(dim) {
                Ok(gamma) => gamma * magnitude_sum,
                Err(_) => return Ok(f64::INFINITY),
            };
            total += error_sum + summation;
            if !total.is_finite() {
                return Ok(f64::INFINITY);
            }
        }
    }
    Ok(total)
}

/// `E[i, j] = sign * Σ_a R_D^{-1}[i, a] R_N^{-1}[j, a]`.
///
/// `sign = -1` is the forward block `E_f = -R_{f,D}^{-T} R_{f,N}^{-1}`.
/// `sign = +1` is the backward block. A zero scale keeps the product in
/// double-double; a nonzero scale uses the log-domain product.
fn inverse_growth_block(
    r_d: &[Vec<TwoFloat>],
    log_d: &[f64],
    r_n: &[Vec<TwoFloat>],
    log_n: &[f64],
    sign: f64,
) -> Result<Vec<TwoFloat>, SiError> {
    let dim = r_d.len();
    let mut block = vec![TwoFloat::from(0.0); dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let mut acc = TwoFloat::from(0.0);
            for a in 0..dim {
                if log_d[i] == 0.0 && log_n[j] == 0.0 {
                    let product = r_d[i][a] * r_n[j][a];
                    if sign < 0.0 {
                        acc -= product;
                    } else {
                        acc += product;
                    }
                } else {
                    acc += inverse_pair(r_d[i][a], log_d[i], r_n[j][a], log_n[j], sign)?;
                }
            }
            block[i * dim + j] = acc;
        }
    }
    Ok(block)
}

/// `σ = M_11 - M_10 M_00^{-1} M_01` on the last row and column of `m_n`.
///
/// The second return encloses the residual of that dot product. The solve
/// charges `γ_{32n}` and divides by a lower bound on the smallest singular
/// value, `σ_min − γ_{32 n²} ‖M₀₀‖_F`. A non-positive lower bound is not an
/// enclosure: the radius is infinite and [`FjSchur::resolved`] refuses it.
/// Dropping the subtraction returns the bare corner and fails the bordered
/// identity.
fn bordered_schur(
    m_n: &[TwoFloat],
    kept: usize,
    n_perp: usize,
) -> Result<(TwoFloat, f64), SiError> {
    let m11 = m_n[n_perp * kept + n_perp];
    if n_perp == 0 {
        return Ok((m11, 0.0));
    }
    let mut m00 = vec![TwoFloat::from(0.0); n_perp * n_perp];
    let mut m01 = vec![TwoFloat::from(0.0); n_perp];
    let mut m10 = vec![TwoFloat::from(0.0); n_perp];
    for p in 0..n_perp {
        m01[p] = m_n[p * kept + n_perp];
        m10[p] = m_n[n_perp * kept + p];
        for q in 0..n_perp {
            m00[p * n_perp + q] = m_n[p * kept + q];
        }
    }
    let m00_residual = m00.clone();
    let m01_residual = m01.clone();
    let z = solve_precise(m00, n_perp, m01_residual.clone())?;
    let mut residual2 = 0.0_f64;
    let mut m_norm2 = 0.0_f64;
    let mut z_norm2 = 0.0_f64;
    let mut rhs_norm2 = 0.0_f64;
    for i in 0..n_perp {
        let mut acc = TwoFloat::from(0.0);
        for j in 0..n_perp {
            acc += m00_residual[i * n_perp + j] * z[j];
            let entry = precise(m00_residual[i * n_perp + j]);
            if !entry.is_finite() {
                return Err(SiError::ConditioningSvd);
            }
            m_norm2 += entry * entry;
        }
        acc -= m01_residual[i];
        let residual = precise(acc);
        if !residual.is_finite() {
            return Err(SiError::runtime(
                "the Fairgrieve-Jepson Schur residual was not finite",
            ));
        }
        residual2 += residual * residual;
        let rhs = precise(m01_residual[i]);
        let solved = precise(z[i]);
        if !rhs.is_finite() {
            return Err(SiError::runtime(
                "the Fairgrieve-Jepson Schur residual was not finite",
            ));
        }
        if !solved.is_finite() {
            return Err(SiError::runtime(
                "the Fairgrieve-Jepson Schur residual was not finite",
            ));
        }
        rhs_norm2 += rhs * rhs;
        z_norm2 += solved * solved;
    }
    let m00_f64: Vec<f64> = m00_residual.iter().copied().map(precise).collect();
    let singular =
        linalg::svd_values(&m00_f64, n_perp, n_perp).map_err(|_| SiError::ConditioningSvd)?;
    let s_min = singular[n_perp - 1];
    if !s_min.is_finite() {
        return Err(SiError::ConditioningSvd);
    }
    if s_min.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(SiError::ConditioningSvd);
    }
    let mut sigma_fj = m11;
    for (border, solved) in m10.iter().zip(&z) {
        sigma_fj -= *border * *solved;
    }
    let mut m10_norm2 = 0.0_f64;
    for border in &m10 {
        let entry = precise(*border);
        m10_norm2 += entry * entry;
    }
    let gamma = match rounding_gamma(32 * n_perp) {
        Ok(gamma) => gamma,
        Err(_) => return Ok((sigma_fj, f64::INFINITY)),
    };
    let svd_operations = match n_perp
        .checked_mul(n_perp)
        .and_then(|value| value.checked_mul(32))
    {
        Some(operations) => operations,
        None => return Ok((sigma_fj, f64::INFINITY)),
    };
    let svd_gamma = match rounding_gamma(svd_operations) {
        Ok(gamma) => gamma,
        Err(_) => return Ok((sigma_fj, f64::INFINITY)),
    };
    let frobenius = m_norm2.sqrt();
    let s_lower = s_min - svd_gamma * frobenius;
    if !(s_lower.is_finite() && s_lower > 0.0) {
        return Ok((sigma_fj, f64::INFINITY));
    }
    let solve_error =
        (residual2.sqrt() + gamma * frobenius * z_norm2.sqrt() + gamma * rhs_norm2.sqrt())
            / s_lower;
    let dot_error = m10_norm2.sqrt() * solve_error
        + gamma * (m10_norm2.sqrt() * z_norm2.sqrt() + precise(m11).abs());
    let dot_error = if dot_error.is_finite() {
        dot_error
    } else {
        f64::INFINITY
    };
    Ok((sigma_fj, dot_error))
}

/// Adaptation inspired by Fairgrieve and Jepson, SIAM J. Numer. Anal. 28(5),
/// 1446–1462 (1991), doi:10.1137/0728075. That paper removes the trivial
/// Floquet multiplier at 1 by a generalized eigenproblem. It does not supply
/// the formulas below.
///
/// The chirp collocation rule in this crate is `dτ = dφ / φ̇` with
/// `φ̇ = rate` and `∫ f(φ) dφ ≈ Σ weights f`. The physical element owned by
/// node `t` is therefore `durations[t] = weights[t] / rate[t]`
/// (`chirp::kink_moments`). It is a quadrature element, not the gap
/// `τ_{t+1} - τ_t`. On that partition the drift–kick–drift step freezes the
/// already-computed curvature, which is the symplectic Euler map for
/// `y' = p`, `p' = W(τ) y`.
///
/// For two Jacobi solutions the Wronskian `y_a p_b - p_a y_b` is constant.
/// The matched blocks are the Dirichlet/Neumann frame overlaps `C`, the
/// Gram blocks `G`, and the inverse-growth blocks
/// `E_f = -R_{f,D}^{-T} R_{f,N}^{-1}`, `E_b = +R_{b,D}^{-T} R_{b,N}^{-1}`.
/// Transport of the Dirichlet Wronskian into the Neumann leg is
/// `Δ = C_f^T G_D E_b - E_f^T G_D C_b + E_f^T Ω_D E_b`. Bordering the kink
/// direction out of `Δ` is the Schur complement
/// `σ = M_11 - M_10 M_00^{-1} M_01`, divided by the Neumann kink overlap.
///
/// Let `y_N` be the even mode of `-d²/dτ² + W` with eigenvalue `λ` and
/// Neumann ends, and let `ψ = x'` be the kink, which solves the same
/// equation at `λ = 0` and is Dirichlet at the turning points. Green's
/// identity on the half period gives
/// `σ_FJ = -λ ∫ ‖y_N‖² dτ + O(λ²)` plus the quadrature remainder of the
/// element `weights/rate`, so the exact continuum quotient has the sign of
/// `-λ`. The value certified here is the nodal map. Its radius is the
/// rounding enclosure from [`propagation_abs_estimate`],
/// [`inverse_growth_abs_error`] and [`bordered_schur`]. The half-cell gap is
/// absent because both legs stop at the node where `ψ` is sampled. A radius
/// that cannot be formed, or that contains zero, is refused by
/// [`FjSchur::resolved`].
pub(crate) fn fj_grid_kink_schur(
    durations: &[f64],
    curvatures: &[Vec<f64>],
    dim: usize,
    t_star: usize,
    psi_star: &[f64],
    psi_dot_star: &[f64],
    rot: Option<(&[f64], &[f64], usize)>,
) -> Result<FjSchur, SiError> {
    let nodes = durations.len();
    if nodes < 2 {
        return Err(SiError::value(
            "invalid grid for Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if curvatures.len() != nodes {
        return Err(SiError::value(
            "invalid grid for Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if t_star == 0 {
        return Err(SiError::value(
            "invalid grid for Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if t_star >= nodes {
        return Err(SiError::value(
            "invalid grid for Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if dim == 0 {
        return Err(SiError::value(
            "invalid dimension for Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if psi_star.len() != dim {
        return Err(SiError::value(
            "invalid dimension for Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if psi_dot_star.len() != dim {
        return Err(SiError::value(
            "invalid dimension for Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if durations.iter().any(|dt| !dt.is_finite()) {
        return Err(SiError::value(
            "non-finite duration in Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if durations
        .iter()
        .any(|dt| dt.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater))
    {
        return Err(SiError::value(
            "non-positive duration in Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if psi_star
        .iter()
        .chain(psi_dot_star.iter())
        .any(|v| !v.is_finite())
    {
        return Err(SiError::value(
            "non-finite kink data in Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if curvatures.iter().any(|w| w.len() != dim * dim) {
        return Err(SiError::value(
            "curvature block has the wrong dimension for Fairgrieve-Jepson kink Schur complement",
        ));
    }
    if curvatures.iter().any(|w| w.iter().any(|v| !v.is_finite())) {
        return Err(SiError::value(
            "non-finite curvature in Fairgrieve-Jepson kink Schur complement",
        ));
    }
    let step_leg = |indices: &[usize], sign: f64, dirichlet: bool| -> Result<GridLeg, SiError> {
        let (y0, p0) = if dirichlet {
            (vec![vec![0.0; dim]; dim], identity_columns(dim, sign))
        } else {
            (identity_columns(dim, 1.0), vec![vec![0.0; dim]; dim])
        };
        let mut y: Vec<Vec<TwoFloat>> = y0
            .into_iter()
            .map(|col| col.into_iter().map(TwoFloat::from).collect())
            .collect();
        let mut p: Vec<Vec<TwoFloat>> = p0
            .into_iter()
            .map(|col| col.into_iter().map(TwoFloat::from).collect())
            .collect();
        let (mut r_inv, mut r_log) = inverse_frame(dim);
        {
            let mut advance = |h: f64, w: &[f64]| -> Result<(), SiError> {
                let half_h = TwoFloat::from(0.5 * h);
                let h_tf = TwoFloat::from(h);
                for col in 0..dim {
                    for i in 0..dim {
                        y[col][i] += half_h * p[col][i];
                    }
                }
                for col in 0..dim {
                    for i in 0..dim {
                        let mut wy = TwoFloat::from(0.0);
                        for b in 0..dim {
                            wy += TwoFloat::from(w[i * dim + b]) * y[col][b];
                        }
                        p[col][i] += h_tf * wy;
                    }
                }
                for col in 0..dim {
                    for i in 0..dim {
                        y[col][i] += half_h * p[col][i];
                    }
                }
                orthonormalise_triple(&mut y, &mut p, &mut r_inv, &mut r_log)?;
                Ok(())
            };
            for &t in indices {
                advance(sign * durations[t], &curvatures[t])?;
            }
            // `durations[t]` is the cell centred on node `t`. Full cells `0..t_star`
            // and `(t_star+1)..nodes` end half a cell away from `τ[t_star]`. The
            // remaining half-cell, with curvature frozen at that node, is where
            // `psi_star` and `psi_dot_star` are sampled.
            advance(sign * 0.5 * durations[t_star], &curvatures[t_star])?;
        }
        Ok((y, p, r_inv, r_log))
    };
    let forward_indices: Vec<usize> = (0..t_star).collect();
    let backward_indices: Vec<usize> = ((t_star + 1)..nodes).rev().collect();
    let (yf_d, pf_d, r_inv_f_d, r_log_f_d) = step_leg(&forward_indices, 1.0, true)?;
    let (yb_d, pb_d, r_inv_b_d, r_log_b_d) = step_leg(&backward_indices, -1.0, true)?;
    let (yf_n, pf_n, r_inv_f_n, r_log_f_n) = step_leg(&forward_indices, 1.0, false)?;
    let (yb_n, pb_n, r_inv_b_n, r_log_b_n) = step_leg(&backward_indices, -1.0, false)?;

    let mut omega_d = vec![TwoFloat::from(0.0); dim * dim];
    let mut g_d = vec![TwoFloat::from(0.0); dim * dim];
    let mut g_n = vec![TwoFloat::from(0.0); dim * dim];
    let mut c_f = vec![TwoFloat::from(0.0); dim * dim];
    let mut c_b = vec![TwoFloat::from(0.0); dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let mut od = TwoFloat::from(0.0);
            let mut gd = TwoFloat::from(0.0);
            let mut gn = TwoFloat::from(0.0);
            let mut cf = TwoFloat::from(0.0);
            let mut cb = TwoFloat::from(0.0);
            for a in 0..dim {
                od += yf_d[i][a] * pb_d[j][a] - pf_d[i][a] * yb_d[j][a];
                gd += yf_d[i][a] * yb_d[j][a] + pf_d[i][a] * pb_d[j][a];
                gn += yf_n[i][a] * yb_n[j][a] + pf_n[i][a] * pb_n[j][a];
                cf += yf_d[i][a] * yf_n[j][a] + pf_d[i][a] * pf_n[j][a];
                cb += yb_d[i][a] * yb_n[j][a] + pb_d[i][a] * pb_n[j][a];
            }
            omega_d[i * dim + j] = od;
            g_d[i * dim + j] = gd;
            g_n[i * dim + j] = gn;
            c_f[i * dim + j] = cf;
            c_b[i * dim + j] = cb;
        }
    }
    let e_f = inverse_growth_block(&r_inv_f_d, &r_log_f_d, &r_inv_f_n, &r_log_f_n, -1.0)?;
    let e_b = inverse_growth_block(&r_inv_b_d, &r_log_b_d, &r_inv_b_n, &r_log_b_n, 1.0)?;
    let qf_orig = frame_coordinates_precise(&yf_d, &pf_d, psi_star, psi_dot_star, 1)?;
    let qb_orig = frame_coordinates_precise(&yb_d, &pb_d, psi_star, psi_dot_star, 1)?;
    let mut s_fj = TwoFloat::from(0.0);
    for k in 0..dim {
        for l in 0..dim {
            s_fj += qf_orig[0][k] * omega_d[k * dim + l] * qb_orig[0][l];
        }
    }
    let uc_d = complement_precise(&qf_orig, dim)?;
    let vc_d = complement_precise(&qb_orig, dim)?;
    let kept_d = dim - 1;
    let mut a_d = vec![TwoFloat::from(0.0); kept_d * kept_d];
    for i in 0..kept_d {
        for j in 0..kept_d {
            let mut s = TwoFloat::from(0.0);
            for k in 0..dim {
                for l in 0..dim {
                    s += uc_d[k * kept_d + i] * omega_d[k * dim + l] * vc_d[l * kept_d + j];
                }
            }
            a_d[i * kept_d + j] = s;
        }
    }
    let mut u_tilde = uc_d.clone();
    let mut v_tilde = vc_d.clone();
    let mut vl = qf_orig.clone();
    let mut vr = qb_orig.clone();
    if kept_d > 0 {
        let mut a_d_t = vec![TwoFloat::from(0.0); kept_d * kept_d];
        for i in 0..kept_d {
            for j in 0..kept_d {
                a_d_t[i * kept_d + j] = a_d[j * kept_d + i];
            }
        }
        let mut b01 = vec![TwoFloat::from(0.0); kept_d];
        let mut b10 = vec![TwoFloat::from(0.0); kept_d];
        for i in 0..kept_d {
            let mut s01 = TwoFloat::from(0.0);
            let mut s10 = TwoFloat::from(0.0);
            for k in 0..dim {
                for l in 0..dim {
                    s01 += uc_d[k * kept_d + i] * omega_d[k * dim + l] * qb_orig[0][l];
                    s10 += qf_orig[0][k] * omega_d[k * dim + l] * vc_d[l * kept_d + i];
                }
            }
            b01[i] = s01;
            b10[i] = s10;
        }
        let xr = solve_precise(a_d.clone(), kept_d, b01)?;
        let xl = solve_precise(a_d_t, kept_d, b10.clone())?;
        for i in 0..kept_d {
            s_fj -= b10[i] * xr[i];
        }
        for k in 0..dim {
            let mut ul = TwoFloat::from(0.0);
            let mut vr_val = TwoFloat::from(0.0);
            for i in 0..kept_d {
                ul += uc_d[k * kept_d + i] * xl[i];
                vr_val += vc_d[k * kept_d + i] * xr[i];
                u_tilde[k * kept_d + i] += qf_orig[0][k] * xl[i];
                v_tilde[k * kept_d + i] += qb_orig[0][k] * xr[i];
            }
            vl[0][k] = qf_orig[0][k] - ul;
            vr[0][k] = qb_orig[0][k] - vr_val;
        }
    }
    let (uc_n, vc_n, kept, r_rot) = match rot {
        Some((rot_psi, rot_psi_dot, r)) if r > 0 => {
            if r + 1 > dim {
                return Err(SiError::value(
                    "invalid rotational modes for Fairgrieve-Jepson kink Schur complement",
                ));
            }
            if rot_psi.len() != dim * r {
                return Err(SiError::value(
                    "invalid rotational modes for Fairgrieve-Jepson kink Schur complement",
                ));
            }
            if rot_psi_dot.len() != dim * r {
                return Err(SiError::value(
                    "invalid rotational modes for Fairgrieve-Jepson kink Schur complement",
                ));
            }
            if rot_psi
                .iter()
                .chain(rot_psi_dot.iter())
                .any(|v| !v.is_finite())
            {
                return Err(SiError::value(
                    "invalid rotational modes for Fairgrieve-Jepson kink Schur complement",
                ));
            }
            let qf_rot = frame_coordinates_precise(&yf_n, &pf_n, rot_psi, rot_psi_dot, r)?;
            let qb_rot = frame_coordinates_precise(&yb_n, &pb_n, rot_psi, rot_psi_dot, r)?;
            let uc = complement_precise(&qf_rot, dim)?;
            let vc = complement_precise(&qb_rot, dim)?;
            (uc, vc, dim - r, r)
        }
        _ => {
            let mut ident = vec![TwoFloat::from(0.0); dim * dim];
            for i in 0..dim {
                ident[i * dim + i] = TwoFloat::from(1.0);
            }
            (ident.clone(), ident, dim, 0usize)
        }
    };
    let into =
        |cols: Vec<Vec<TwoFloat>>, basis: &[TwoFloat]| -> Result<Vec<Vec<TwoFloat>>, SiError> {
            let mut out: Vec<Vec<TwoFloat>> = cols
                .iter()
                .map(|c| {
                    (0..kept)
                        .map(|i| {
                            (0..dim).fold(TwoFloat::from(0.0), |sum, k| {
                                sum + basis[k * kept + i] * c[k]
                            })
                        })
                        .collect()
                })
                .collect();
            let mut zeros = vec![vec![TwoFloat::from(0.0); kept]; out.len()];
            orthonormalise_precise(&mut out, &mut zeros)?;
            Ok(out)
        };
    let mut vc_d_t = vec![TwoFloat::from(0.0); kept_d * dim];
    let mut uc_n_t = vec![TwoFloat::from(0.0); kept * dim];
    let mut c_f_t = vec![TwoFloat::from(0.0); dim * dim];
    let mut e_f_t = vec![TwoFloat::from(0.0); dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            c_f_t[i * dim + j] = c_f[j * dim + i];
            e_f_t[i * dim + j] = e_f[j * dim + i];
        }
        for p in 0..kept_d {
            vc_d_t[p * dim + i] = v_tilde[i * kept_d + p];
        }
        for p in 0..kept {
            uc_n_t[p * dim + i] = uc_n[i * kept + p];
        }
    }
    let u_a_d = matmul_precise(&u_tilde, &a_d, dim, kept_d, kept_d);
    let omega_d_fj = matmul_precise(&u_a_d, &vc_d_t, dim, kept_d, dim);
    let cf_gd = matmul_precise(&c_f_t, &g_d, dim, dim, dim);
    let term1 = matmul_precise(&cf_gd, &e_b, dim, dim, dim);
    let ef_gd = matmul_precise(&e_f_t, &g_d, dim, dim, dim);
    let term2 = matmul_precise(&ef_gd, &c_b, dim, dim, dim);
    let ef_om = matmul_precise(&e_f_t, &omega_d_fj, dim, dim, dim);
    let term3 = matmul_precise(&ef_om, &e_b, dim, dim, dim);
    let mut delta_symp = vec![TwoFloat::from(0.0); dim * dim];
    for idx in 0..(dim * dim) {
        delta_symp[idx] = term1[idx] - term2[idx] + term3[idx];
    }
    let u_delta = matmul_precise(&uc_n_t, &delta_symp, kept, dim, dim);
    let delta_kept = matmul_precise(&u_delta, &vc_n, kept, dim, kept);
    let cf_om = matmul_precise(&c_f_t, &omega_d_fj, dim, dim, dim);
    let b0_full = matmul_precise(&cf_om, &c_b, dim, dim, dim);
    let u_b0 = matmul_precise(&uc_n_t, &b0_full, kept, dim, dim);
    let b0 = matmul_precise(&u_b0, &vc_n, kept, dim, kept);
    let u_gn = matmul_precise(&uc_n_t, &g_n, kept, dim, dim);
    let gn_kept = matmul_precise(&u_gn, &vc_n, kept, dim, kept);

    let wf_cols = vec![solve_precise(c_f.clone(), dim, vl[0].clone())?];
    let wb_cols = vec![solve_precise(c_b.clone(), dim, vr[0].clone())?];
    let kf_tilde = into(wf_cols, &uc_n)?;
    let kb_tilde = into(wb_cols, &vc_n)?;
    let n_perp = kept - 1;
    let u_perp = complement_precise(&kf_tilde, kept)?;
    let v_perp = complement_precise(&kb_tilde, kept)?;
    let mut q_l = vec![TwoFloat::from(0.0); kept * kept];
    let mut q_r = vec![TwoFloat::from(0.0); kept * kept];
    let mut q_l_t = vec![TwoFloat::from(0.0); kept * kept];
    for row in 0..kept {
        for col in 0..n_perp {
            q_l[row * kept + col] = u_perp[row * n_perp + col];
            q_r[row * kept + col] = v_perp[row * n_perp + col];
        }
        q_l[row * kept + n_perp] = kf_tilde[0][row];
        q_r[row * kept + n_perp] = kb_tilde[0][row];
    }
    for row in 0..kept {
        for col in 0..kept {
            q_l_t[row * kept + col] = q_l[col * kept + row];
        }
    }
    let ql_delta = matmul_precise(&q_l_t, &delta_kept, kept, kept, kept);
    let mut m_n = matmul_precise(&ql_delta, &q_r, kept, kept, kept);
    if r_rot == 0 {
        if n_perp > 0 {
            let mut u_perp_t = vec![TwoFloat::from(0.0); n_perp * kept];
            for row in 0..kept {
                for col in 0..n_perp {
                    u_perp_t[col * kept + row] = u_perp[row * n_perp + col];
                }
            }
            let up_b0 = matmul_precise(&u_perp_t, &b0, n_perp, kept, kept);
            let b_perp = matmul_precise(&up_b0, &v_perp, n_perp, kept, n_perp);
            for row in 0..n_perp {
                for col in 0..n_perp {
                    m_n[row * kept + col] += b_perp[row * n_perp + col];
                }
            }
        }
    } else {
        let kf = into(
            frame_coordinates_precise(&yf_n, &pf_n, psi_star, psi_dot_star, 1)?,
            &uc_n,
        )?;
        let kb = into(
            frame_coordinates_precise(&yb_n, &pb_n, psi_star, psi_dot_star, 1)?,
            &vc_n,
        )?;
        let mut uk_col = vec![TwoFloat::from(0.0); kept];
        let mut vk_col = vec![TwoFloat::from(0.0); kept];
        for i in 0..kept {
            let mut su = TwoFloat::from(0.0);
            let mut sv = TwoFloat::from(0.0);
            for k in 0..dim {
                let mut cf_q = TwoFloat::from(0.0);
                let mut cb_q = TwoFloat::from(0.0);
                for l in 0..dim {
                    cf_q += c_f[l * dim + k] * qf_orig[0][l];
                    cb_q += c_b[l * dim + k] * qb_orig[0][l];
                }
                su += uc_n[k * kept + i] * cf_q;
                sv += vc_n[k * kept + i] * cb_q;
            }
            uk_col[i] = su;
            vk_col[i] = sv;
        }
        let mut b_full_kept = vec![TwoFloat::from(0.0); kept * kept];
        for i in 0..kept {
            for j in 0..kept {
                let corr = (kf[0][i] - uk_col[i]) * s_fj * kb[0][j]
                    + uk_col[i] * s_fj * (kb[0][j] - vk_col[j]);
                b_full_kept[i * kept + j] = b0[i * kept + j] - corr;
            }
        }
        let ql_b0 = matmul_precise(&q_l_t, &b_full_kept, kept, kept, kept);
        let b_rot = matmul_precise(&ql_b0, &q_r, kept, kept, kept);
        for idx in 0..(kept * kept) {
            m_n[idx] += b_rot[idx];
        }
    }
    let mut g_match = TwoFloat::from(0.0);
    for i in 0..kept {
        for j in 0..kept {
            g_match += kf_tilde[0][i] * gn_kept[i * kept + j] * kb_tilde[0][j];
        }
    }
    let g_match_f64 = precise(g_match);
    if !g_match_f64.is_finite() {
        return Err(SiError::runtime(
            "Fairgrieve-Jepson Neumann matching overlap was not finite",
        ));
    }
    if g_match_f64 == 0.0 {
        return Err(SiError::runtime(
            "Fairgrieve-Jepson Neumann matching overlap vanished",
        ));
    }
    let bare_log = vec![0.0; dim];
    let propagated = propagation_abs_estimate(
        &[
            &yf_d, &pf_d, &yb_d, &pb_d, &yf_n, &pf_n, &yb_n, &pb_n, &r_inv_f_d, &r_inv_f_n,
            &r_inv_b_d, &r_inv_b_n,
        ],
        &[
            &bare_log, &bare_log, &bare_log, &bare_log, &bare_log, &bare_log, &bare_log, &bare_log,
            &r_log_f_d, &r_log_f_n, &r_log_b_d, &r_log_b_n,
        ],
        nodes,
        dim,
    )?;
    let inverse_error = widened_nonnegative_sum(
        inverse_growth_abs_error(&r_inv_f_d, &r_log_f_d, &r_inv_f_n, &r_log_f_n)?,
        inverse_growth_abs_error(&r_inv_b_d, &r_log_b_d, &r_inv_b_n, &r_log_b_n)?,
    );
    // Both legs now stop on the node, so the cell-boundary defect is zero
    // rather than a half-cell of `durations[t_star]`.
    let matching_gap = 0.0;
    let propagated = widened_nonnegative_sum(propagated, inverse_error);
    let propagated = widened_nonnegative_sum(propagated, matching_gap);
    let (sigma_fj, border_error) = bordered_schur(&m_n, kept, n_perp)?;
    if r_rot > 0 {
        return schur_estimate(sigma_fj, g_match, propagated, border_error);
    }
    // Without rotations the order-one block enters `M_00` alone, and every
    // other entry of `M` is a sum of terms with one factor `E`. A frame error
    // reaches `σ` through that factor.
    let growth = widened_nonnegative_sum(
        inverse_growth_size(&r_inv_f_d, &r_log_f_d, &r_inv_f_n, &r_log_f_n)?,
        inverse_growth_size(&r_inv_b_d, &r_log_b_d, &r_inv_b_n, &r_log_b_n)?,
    );
    let carried = outward_mul(outward_mul(E_FACTORS, propagated), growth);
    let extra = widened_nonnegative_sum(border_error, inverse_error);
    let numerator_error = widened_nonnegative_sum(carried, extra)
        .min(widened_nonnegative_sum(propagated, border_error));
    schur_estimate_of(sigma_fj, g_match, numerator_error, propagated)
}

/// Factors beside `E` in a term of the last row of `M`: the overlap `C`, the
/// Gram block `G` or `Ω`, and the kink's coordinates on both legs, each formed
/// from two frames.
const E_FACTORS: f64 = 8.0;

/// Upper bound on the sum of the magnitudes that form the entries of
/// [`inverse_growth_block`], with each row of a frame at its largest entry.
fn inverse_growth_size(
    r_d: &[Vec<TwoFloat>],
    log_d: &[f64],
    r_n: &[Vec<TwoFloat>],
    log_n: &[f64],
) -> Result<f64, SiError> {
    // The exponential is within one ulp, which is two roundings.
    const SCALE_ROUNDINGS: usize = 2;
    let widen = 1.0 + 2.0 * rounding_gamma(SCALE_ROUNDINGS)?;
    let size = |frame: &[Vec<TwoFloat>], log: &[f64]| -> Result<f64, SiError> {
        let mut total = 0.0;
        for (row, scale) in frame.iter().zip(log) {
            let mut largest = 0.0_f64;
            for value in row {
                largest = largest.max(twofloat_abs_upper(*value)?);
            }
            // An underflow must not make the bound zero.
            let scale = scale.exp().max(f64::MIN_POSITIVE);
            total = widened_nonnegative_sum(total, outward_mul(largest, scale));
        }
        Ok(outward_mul(total, widen))
    };
    let pair = outward_mul(size(r_d, log_d)?, size(r_n, log_n)?);
    Ok(outward_mul(r_d.len() as f64, pair))
}

/// Running diagonal gaps of one Neville table.
struct DiagonalGaps {
    previous: Vec<f64>,
    last: f64,
    confirming: bool,
    /// An inside-tolerance gap with fewer than two contractions is held.
    /// The earlier extrapolant is returned only when everything it has
    /// moved since, plus the geometric tail beyond the newest gap, fits in
    /// the tolerance, and only once [`CERTIFYING_RATIOS`] later gaps are in
    /// hand. The tail rate is [`held_contraction_ratio`].
    hold_early: bool,
    holding: bool,
    held_level: usize,
    /// Index in `previous` of the held gap.
    held_index: usize,
    /// Sum of the gaps observed after the held extrapolant.
    moved: f64,
    /// Levels left for [`DiagonalGaps::refine_past`].
    spare_levels: usize,
    /// Whether the table goes on past its spare levels while
    /// [`DiagonalGaps::falls_inside`] holds.
    persistent: bool,
    /// How many gaps were stored when the last spare level was taken.
    spared_at: usize,
    /// Bar of the newest extrapolant where its gap certifies it and only
    /// [`DiagonalGaps::trend_of_earlier`] is more than the tolerance.
    passed: Option<f64>,
}

/// Consecutive gap ratios a certificate needs.
///
/// One ratio below one says nothing about the next: `[8.5985e-5, 2.8662e-5]`
/// followed by a constant ratio `0.9` has ratio `1/3` at the hold and a true
/// remaining tail of `2.866e-4`. Two ratios still let a single jittered
/// ratio decide the tail. The last three ratios, all strictly below one,
/// with the largest of them charged to every later level, is the evidence a
/// certificate rests on.
const CERTIFYING_RATIOS: usize = 3;

/// How many tolerances the later levels of a strict table may move away from the
/// one that [`DiagonalGaps::foreseen`] gave a bar. The rounding of H + H2 on the
/// CCI surface moves them by up to 3.
const ROOM_FOR_ROUNDING: f64 = 10.0;

/// Last level of a table.
///
/// Two kinds of table would go on without it. Gaps that fall at every level,
/// but ever more slowly, ask for the next one until they are inside the
/// tolerance. And [`DiagonalGaps::bar_of_rise`] gives a table its spare levels
/// again at every gap that is small by chance, so a table with such a gap at
/// every second level never spends them.
///
/// The highest level seen on model barriers is 19, with the strict tolerance.
/// All levels up to 24 cost 1.6 times the products of those up to 19.
const LAST_LEVEL: usize = 24;

#[derive(Debug, Clone, Copy)]
enum DiagonalStep {
    /// Certify the extrapolant just computed. `level` is that level.
    Certify {
        bar: f64,
        level: usize,
    },
    /// Certify the extrapolant saved when [`DiagonalStep::Hold`] was returned.
    CertifyHeld {
        bar: f64,
        level: usize,
    },
    /// Save the extrapolant just computed and refine one more level.
    Hold,
    Continue,
    NonFinite,
    Unbounded {
        floor: f64,
    },
    Stall,
    /// The table asks for a level past [`LAST_LEVEL`].
    LevelLimit,
}

/// Whether a table goes on past a gap that certified nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PastGap {
    Refine,
    /// The spare levels are used up and the next one would certify nothing.
    Spent,
    /// The next level would lie past [`LAST_LEVEL`].
    LevelLimit,
}

/// What a gap says once the rounding error of the extrapolants is known.
#[derive(Debug, Clone, Copy, PartialEq)]
enum FloorStep {
    /// The newest extrapolant is certified, to this bar. `truncation` is the
    /// bar before it is raised to the rounding floor, and `steps` the part of
    /// it that rounding cannot have made.
    Certify {
        bar: f64,
        truncation: f64,
        steps: f64,
    },
    /// The gaps are rounding, on fewer levels than a certificate needs.
    Refine,
    /// Nothing certifies the gap, and rounding does not explain it.
    Above,
}

impl DiagonalGaps {
    /// The periodic sector determinant waits for [`CERTIFYING_RATIOS`] ratios.
    fn new() -> Self {
        Self {
            previous: Vec::new(),
            last: f64::INFINITY,
            confirming: false,
            hold_early: false,
            holding: false,
            held_level: 0,
            held_index: 0,
            moved: 0.0,
            spare_levels: CERTIFYING_RATIOS,
            persistent: false,
            spared_at: 0,
            passed: None,
        }
    }

    /// A periodic determinant, `expanded` in the form that a refused table is
    /// computed again in.
    ///
    /// The plain form is not persistent: a rate that the expanded one gives keeps
    /// its digits, and at the strict tolerance the levels past the spare ones find
    /// noise of the products that the gaps are inside of by chance.
    fn periodic(expanded: bool) -> Self {
        Self {
            persistent: expanded,
            ..Self::new()
        }
    }

    /// An open segment may return a level-2 or level-3 extrapolant.
    ///
    /// The bar on that value is every gap observed after it plus the
    /// geometric tail beyond the newest one. Half the held gap plus the next
    /// step only bounds the movement already seen. A ratio of `0.9` charges
    /// `4.2e-5` that way and still leaves a `2.7e-4` tail, and one ratio of
    /// `1/3` before a run of `0.9` leaves `2.9e-4`. An exactly zero gap collapses
    /// the charge to half the held gap, which is not a bound: the level-3
    /// Störmer witness has error `5.313735e-5` against a half-gap of
    /// `4.988264e-5`. Deferring the value itself, instead of keeping it,
    /// moves the golden-rule segments from a level-2 truncation onto a
    /// roundoff gap.
    fn holding_early() -> Self {
        Self {
            hold_early: true,
            ..Self::new()
        }
    }

    /// Decide what this diagonal gap does. A gap that asks for another level at
    /// [`LAST_LEVEL`] ends the table.
    fn observe(&mut self, gap: f64, tol: f64, level: usize) -> DiagonalStep {
        match self.judge(gap, tol, level) {
            DiagonalStep::Continue | DiagonalStep::Hold if level >= LAST_LEVEL => {
                DiagonalStep::LevelLimit
            }
            step => step,
        }
    }

    /// What this diagonal gap says of the table, without a limit on its levels.
    ///
    /// The periodic determinant waits until [`CERTIFYING_RATIOS`] gaps are
    /// stored, so the newest gap closes that many ratios. A
    /// gap whose half lies inside the tolerance and that undercuts
    /// [`diagonal_gap_floor`] is not refused on the spot: the next level
    /// certifies only when its geometric tail fits and its ratio stays below
    /// one. Clearing the floor is not a certificate. The bar is the tail
    /// [`geometric_tail_of_newest`], and a tail outside the tolerance is
    /// refused.
    fn judge(&mut self, gap: f64, tol: f64, level: usize) -> DiagonalStep {
        if !gap.is_finite() {
            return DiagonalStep::NonFinite;
        }
        if self.holding {
            // `gap` is a movement of the held extrapolant and is charged in
            // full. Every later ratio is checked: a rise is not a rate, and
            // it does not hide a slower contraction after it.
            if gap.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                return DiagonalStep::Unbounded { floor: self.last };
            }
            self.moved += gap;
            if matches!(
                self.moved.partial_cmp(&tol),
                Some(std::cmp::Ordering::Greater) | None
            ) {
                return DiagonalStep::Unbounded { floor: self.last };
            }
            if self.previous.len() - self.held_index < CERTIFYING_RATIOS {
                self.last = gap;
                self.previous.push(gap);
                return DiagonalStep::Continue;
            }
            return match held_contraction_ratio(&self.previous, self.held_index, gap) {
                Some(ratio) if self.moved + gap * ratio / (1.0 - ratio) <= tol => {
                    DiagonalStep::CertifyHeld {
                        bar: advertised_gap_bar(
                            self.moved + gap * ratio / (1.0 - ratio),
                            self.previous[self.held_index],
                        ),
                        level: self.held_level,
                    }
                }
                _ => DiagonalStep::Unbounded { floor: self.last },
            };
        }
        if self.confirming {
            if 0.5 * gap <= tol {
                if let Some(tail) = self.tail_of_newest(gap).filter(|tail| *tail <= tol) {
                    return self.certify(tail, gap, tol, level);
                }
            }
            return DiagonalStep::Unbounded { floor: self.last };
        }
        if 0.5 * gap <= tol && self.previous.len() < 2 && self.hold_early {
            self.holding = true;
            self.held_level = level;
            self.held_index = self.previous.len();
            self.last = gap;
            self.previous.push(gap);
            return DiagonalStep::Hold;
        }
        if 0.5 * gap <= tol && self.previous.len() >= CERTIFYING_RATIOS {
            match diagonal_gap_floor(&self.previous) {
                // A gap of exactly zero lies behind: no series predicts the
                // next one.
                None => return DiagonalStep::Unbounded { floor: self.last },
                Some(floor) if gap < floor => {
                    self.confirming = true;
                    self.last = gap;
                    self.previous.push(gap);
                    return DiagonalStep::Continue;
                }
                Some(_) => {
                    return match self.tail_of_newest(gap) {
                        Some(tail) if tail <= tol => self.certify(tail, gap, tol, level),
                        _ => DiagonalStep::Unbounded { floor: self.last },
                    };
                }
            }
        }
        if !(gap < self.last) {
            return DiagonalStep::Stall;
        }
        self.last = gap;
        self.previous.push(gap);
        DiagonalStep::Continue
    }

    /// Certify the extrapolant whose `tail` fits `tol`, or go on where
    /// [`DiagonalGaps::next_gap`] does not.
    fn certify(&mut self, tail: f64, gap: f64, tol: f64, level: usize) -> DiagonalStep {
        let next = self.next_gap(gap);
        if next > tol {
            self.confirming = false;
            self.last = gap;
            self.previous.push(gap);
            return DiagonalStep::Continue;
        }
        DiagonalStep::Certify {
            bar: advertised_gap_bar(tail.max(next), gap),
            level,
        }
    }

    /// Bound of the gap at the next level, from how large the coefficients of
    /// the error series were and not from how fast the gaps fell.
    ///
    /// With the step `h_L = h_1 / L` the gap at level `k` is
    ///
    /// ```text
    /// a_{k−1} / ((k − 1)!)²,   a_m = |f[h_1², …, h_{m+1}²]| h_1^{2m},
    /// ```
    ///
    /// with the divided difference `f[…]` of the values, the `m`-th coefficient
    /// of the series. The parts of a coefficient that come from the vibrations
    /// and from the barrier can cancel, for two levels in a row as well. Both
    /// gaps are then small, and their ratios with them, while the next gap has
    /// its full size. The next coefficient is taken as no larger than the
    /// largest of the last [`CERTIFYING_RATIOS`]. They can grow from level to
    /// level, and [`DiagonalGaps::trend_of_earlier`] is for the tables where
    /// this estimate is too small then.
    fn next_gap(&self, gap: f64) -> f64 {
        let level = self.previous.len() + 2;
        let mut factor = 1.0;
        std::iter::once(&gap)
            .chain(self.previous.iter().rev())
            .take(CERTIFYING_RATIOS)
            .enumerate()
            .map(|(back, gap)| {
                factor /= ((level - back) as f64).powi(2);
                gap * factor
            })
            .fold(0.0, f64::max)
    }

    /// The bar of the newest extrapolant where `gap` is inside `tol` and the
    /// table may still have to go on.
    ///
    /// The contractions of the gaps ask for further levels, but the products of
    /// a surface have more rounding than [`extrapolation_roundoff_floor`] knows
    /// of, and in it they say nothing. This bar takes none of them. It holds
    /// [`DiagonalGaps::next_gap`] and, for what follows, the contraction
    /// `((k − 1)/k)²` of the second-order rule without any extrapolation. The
    /// caller adds what the later levels move by.
    ///
    /// Where the determinant itself rounds by more than `tol` there is no such
    /// bar: another form of the matrix can round less.
    fn foreseen(&self, gap: f64, roundoff: f64, tol: f64) -> Option<f64> {
        let inside = 0.5 * gap <= tol && roundoff <= tol;
        if !inside || self.previous.len() < CERTIFYING_RATIOS {
            return None;
        }
        let level = (self.previous.len() + 2) as f64;
        let q = ((level - 1.0) / level).powi(2);
        let left = (gap + 2.0 * roundoff) * q / (1.0 - q);
        Some(left.max(self.next_gap(gap)).max(roundoff))
    }

    /// [`geometric_tail_of_newest`], and never less than `gap` once the table
    /// went past a gap that certified nothing. A gap that was small by chance
    /// can come again, and then the newest one is no measure of a fast tail.
    fn tail_of_newest(&self, gap: f64) -> Option<f64> {
        let tail = geometric_tail_of_newest(&self.previous, gap)?;
        Some(if self.spare_levels < CERTIFYING_RATIOS {
            tail.max(gap)
        } else {
            tail
        })
    }

    /// Go on to the next level past a gap that certified nothing, if one is
    /// left for it.
    ///
    /// The error of the diagonal can change sign from one level to the next.
    /// The gap there is small by chance, and the next one then grows or shows
    /// a ratio near one although the table converges. [`CERTIFYING_RATIOS`]
    /// further levels move the chance gap out of the window of ratios that a
    /// certificate rests on. A table that converges to nothing is refused
    /// once they are spent, or, where it is persistent, once its gaps no
    /// longer fall fast enough. None is taken past [`LAST_LEVEL`].
    fn refine_past(&mut self, gap: f64, roundoff: f64, tol: f64) -> PastGap {
        if self.spare_levels == 0 && !(self.persistent && self.falls_inside(gap, roundoff, tol)) {
            return PastGap::Spent;
        }
        if self.previous.len() + 2 >= LAST_LEVEL {
            return PastGap::LevelLimit;
        }
        self.spare_levels = self.spare_levels.saturating_sub(1);
        self.confirming = false;
        self.last = gap;
        self.previous.push(gap);
        self.spared_at = self.previous.len();
        PastGap::Refine
    }

    /// Whether the contraction that ends at `gap` would bring the tail inside
    /// `tol` within [`CERTIFYING_RATIOS`] levels.
    ///
    /// The contraction is that of the last level or, for each level, that of
    /// the last two together: the gap between them may be small by chance. A
    /// gap inside the rounding shows no contraction, and
    /// [`DiagonalGaps::beside_rounding`] can certify it at the next level.
    fn falls_inside(&self, gap: f64, roundoff: f64, tol: f64) -> bool {
        let fits =
            |q: f64| q < 1.0 && gap * q.powi(CERTIFYING_RATIOS as i32 + 1) / (1.0 - q) <= tol;
        match *self.previous {
            [.., before, last] => {
                gap <= 2.0 * roundoff || fits(gap / last) || fits((gap / before).sqrt())
            }
            _ => false,
        }
    }

    /// Judge the `step` that [`DiagonalGaps::observe`] made of `gap` by the
    /// rounding error `F` of the extrapolants, `roundoff`.
    ///
    /// The extrapolant of level `k` is `T + E_k + ρ_k` with the truncation
    /// `E_k` and `|ρ_k| ≤ F`, so a gap is the step `|E_k − E_{k−1}|` to within
    /// `2F`. With a contraction `q` of the steps the truncation left is
    ///
    /// ```text
    /// |E_k| ≤ (gap + 2F) q / (1 − q).
    /// ```
    ///
    /// The error of the determinant's logarithm is `|E_k| + F` and that of the
    /// ratio half of it, so the larger of the two is a bar.
    ///
    /// A certified gap brings its own `q`, and is charged at least what
    /// [`DiagonalGaps::trend_of_earlier`] predicts. Where that is more than
    /// `tol`, the table goes on while it has levels to spare. The last level is
    /// charged just below `tol` then, which leaves the sum of the bars room for
    /// its rounding. Two gaps in a row inside `2F` show nothing but `ρ`, and
    /// further levels only sample it again: `q` is then the largest of the last
    /// [`CERTIFYING_RATIOS`] contractions that started above `2F`. A table that
    /// got there in fewer steps is charged no less than `((k − 1)/k)²`, the
    /// contraction of the second-order rule without any extrapolation, and is
    /// not decided before it has shown as many steps as any other certificate
    /// needs.
    fn beside_rounding(
        &mut self,
        step: DiagonalStep,
        gap: f64,
        roundoff: f64,
        tol: f64,
    ) -> FloorStep {
        self.passed = None;
        let noise = 2.0 * roundoff;
        let left = |q: f64| (gap + noise) * q / (1.0 - q);
        let of_steps = |q: f64| (gap - noise).max(0.0) * q / (1.0 - q);
        if let DiagonalStep::Certify { bar, .. } = step {
            let contraction = certified_contraction_ratio(&self.previous, gap);
            let tail = contraction.map_or(f64::INFINITY, left);
            let trend = self.trend_of_earlier();
            if trend > tol && self.spare_levels > 0 {
                self.passed = Some(bar.max(tail).max(trend).max(roundoff));
                return FloorStep::Above;
            }
            let trend = trend.min(0.9999 * tol);
            let truncation = bar.max(tail).max(trend);
            return FloorStep::Certify {
                bar: truncation.max(roundoff),
                truncation,
                steps: trend.max(contraction.map_or(f64::INFINITY, of_steps)),
            };
        }
        if !(gap <= noise && self.last <= noise) {
            return FloorStep::Above;
        }
        self.last = gap;
        self.previous.push(gap);
        if self.previous.len() <= CERTIFYING_RATIOS {
            return FloorStep::Refine;
        }
        let level = (self.previous.len() + 1) as f64;
        let contractions: Vec<f64> = self
            .previous
            .windows(2)
            .rev()
            .filter(|pair| pair[0] > noise)
            .take(CERTIFYING_RATIOS)
            .map(|pair| pair[1] / pair[0])
            .collect();
        let slowest = if contractions.len() < CERTIFYING_RATIOS {
            ((level - 1.0) / level).powi(2)
        } else {
            0.0
        };
        let q = contractions.into_iter().fold(slowest, f64::max);
        if !(q < 1.0) {
            // `refine_past` stores the gap if the table goes on.
            self.previous.pop();
            return FloorStep::Above;
        }
        let truncation = left(q);
        FloorStep::Certify {
            bar: truncation.max(roundoff),
            truncation,
            steps: of_steps(q),
        }
    }

    /// Take a certified table to the next level.
    fn go_on(&mut self, gap: f64) {
        if self.last != gap {
            self.previous.push(gap);
            self.last = gap;
        }
        self.confirming = false;
    }

    /// What the gaps before the newest one predict for the error that the
    /// newest extrapolant has left.
    ///
    /// The truncation passes through zero where it changes sign. A gap that is
    /// small there falls faster than any before it, passes for a fast
    /// contraction, and says less than the error. So the two gaps before it
    /// are carried on to it as well, at the slower one of their contractions.
    fn trend_of_earlier(&self) -> f64 {
        let [.., c, b, a] = self.previous[..] else {
            return 0.0;
        };
        let q = (a / b).max(b / c);
        (a * q.powi(2)).max(b * q.powi(3))
    }

    /// The gap before `gap`, when it was small by chance and not because the
    /// table had converged.
    ///
    /// A gap is `|E_k − E_{k−1}|` and passes through zero where the truncation
    /// `E` turns around between two levels. The next gap is then larger, or
    /// smaller by less than `((k − 1)/k)²`, the contraction of the second-order
    /// rule without any extrapolation, although the table converges. Over the
    /// two levels together it still falls by at least `((k − 2)/k)²`, as that
    /// rule does. A gap that fell less is a table that does not converge, as on
    /// an orbit at the temperature where one of its modes turns unstable. Both
    /// conditions never hold at two levels in a row, so a table that contracts
    /// slowly at every level has no dip.
    fn dip_below(&self, gap: f64) -> Option<f64> {
        if self.previous.len() < CERTIFYING_RATIOS {
            return None;
        }
        let [.., before, dip] = self.previous[..] else {
            return None;
        };
        let level = (self.previous.len() + 2) as f64;
        let slow = gap >= dip * ((level - 1.0) / level).powi(2);
        let fell = gap <= before * ((level - 2.0) / level).powi(2);
        (dip > 0.0 && slow && fell).then_some(dip)
    }

    /// The bar of the extrapolant whose `gap` rose from a chance dip, if there
    /// is one and it fits `tol`, and the bar before it is raised to the
    /// rounding floor.
    ///
    /// The contractions next to a dip say nothing about the truncation left.
    /// The dip and the rise, widened by the rounding error as in
    /// [`DiagonalGaps::beside_rounding`], are both charged at `((k − 1)/k)²`,
    /// the contraction of the second-order rule without any extrapolation.
    ///
    /// Where that does not fit, or where the gap after the dip did not rise,
    /// [`DiagonalGaps::refine_past`] has to move the dip out of the window of a
    /// certificate. It gets all its levels for that, however many went to
    /// earlier gaps, if the gap is inside `tol`. A gap outside could certify
    /// nothing at any level, so neither it nor its dip takes a spare one.
    fn bar_of_rise(&mut self, gap: f64, roundoff: f64, tol: f64) -> Option<(f64, f64)> {
        let dip = self.dip_below(gap)?;
        let level = (self.previous.len() + 2) as f64;
        let q = ((level - 1.0) / level).powi(2);
        let truncation = (dip + gap + 2.0 * roundoff) * q / (1.0 - q);
        if gap >= dip && truncation <= tol {
            return Some((truncation.max(roundoff), truncation));
        }
        self.spare_levels = if 0.5 * gap <= tol {
            CERTIFYING_RATIOS
        } else {
            // The level of this gap, and that of the dip where it took one.
            let taken = 1 + usize::from(self.spared_at == self.previous.len());
            CERTIFYING_RATIOS.min(self.spare_levels + taken)
        };
        None
    }
}

/// Smallest next gap a geometric `h²` series can show.
///
/// `previous` holds the diagonal gaps at levels `2, 3, …`. The gap about to
/// be tested is level `k = previous.len() + 2`. Each earlier ratio
/// `r_m = gap_m / gap_{m-1}` is carried to that level by `((m-1)/(k-1))²`,
/// the factor Neville's diagonal applies when the step is `h_L = h_1 / L`.
/// The floor is the smallest of those predictions times the latest gap.
///
/// Fewer than two stored gaps returns `0`: there is not yet a contraction
/// to compare, and [`DiagonalGaps::observe`] defers certification until
/// there are two. A non-positive or non-finite history returns `None`.
///
/// Undercutting this floor does not mean the gap is a cancellation. It is a
/// necessary condition for a geometric series of finite radius. The caller
/// checks a faster remainder with one further level.
///
/// Clearing the floor is not a bound on the extrapolant. A constant ratio
/// `0.8` stays above the floor and, once half the gap is inside `5e-5`,
/// still has geometric tail `3.4e-4`. Certification uses that tail and
/// refuses it when it exceeds the tolerance.
fn diagonal_gap_floor(previous: &[f64]) -> Option<f64> {
    let n = previous.len();
    if n < 2 {
        return Some(0.0);
    }
    let k = n + 2;
    let latest = *previous.last()?;
    if !(latest.is_finite() && latest > 0.0) {
        return None;
    }
    let mut floor_ratio = f64::INFINITY;
    for m in 3..k {
        let numerator = previous[m - 2];
        let denominator = previous[m - 3];
        if !(numerator.is_finite()
            && denominator.is_finite()
            && denominator > 0.0
            && numerator >= 0.0)
        {
            return None;
        }
        let ratio = numerator / denominator;
        let scale = (m - 1) as f64 / (k - 1) as f64;
        let predicted = ratio * scale * scale;
        if !predicted.is_finite() {
            return None;
        }
        if predicted < floor_ratio {
            floor_ratio = predicted;
        }
    }
    if !floor_ratio.is_finite() {
        return None;
    }
    let floor = floor_ratio * latest;
    if floor.is_finite() {
        Some(floor)
    } else {
        None
    }
}

/// Largest of the last [`CERTIFYING_RATIOS`] successive gap ratios, when
/// every one of them is a contraction.
///
/// `previous` is the gaps already stored, oldest first, and `latest` is the
/// gap just observed. Each of the last ratios `gap_m / gap_{m-1}` through
/// `latest` has to lie strictly between zero and one, and the largest is
/// returned unscaled. Carrying an early ratio by Neville's
/// `((m - 1) / (k - 1))²` assumes the table is already asymptotic: a ratio
/// jittered by 30% around a constant then reads as a faster contraction
/// than the next level shows. A ratio older than the window is the
/// pre-asymptotic hump of a real tableau (`0.387` before `0.207`, `0.127`,
/// `0.108` on the chirped Eckart sector) and is not charged. An exact zero
/// is not a ratio: it would collapse the tail to half the previous gap.
/// `None` means the tail cannot be certified.
fn certified_contraction_ratio(previous: &[f64], latest: f64) -> Option<f64> {
    let start = previous.len().checked_sub(CERTIFYING_RATIOS)?;
    let (&first, rest) = previous[start..].split_first()?;
    let mut denominator = first;
    let mut max_ratio = 0.0_f64;
    for &numerator in rest.iter().chain(std::iter::once(&latest)) {
        let ratio = numerator / denominator;
        if !(ratio > 0.0 && ratio < 1.0) {
            return None;
        }
        if ratio > max_ratio {
            max_ratio = ratio;
        }
        denominator = numerator;
    }
    Some(max_ratio)
}

/// Tail still ahead of the newest extrapolant.
///
/// The next unseen gap is at most `latest * ratio`, with `ratio` the
/// largest observed contraction, and the geometric series of later gaps sums
/// to `latest * ratio / (1 - ratio)`.
fn geometric_tail_of_newest(previous: &[f64], latest: f64) -> Option<f64> {
    let ratio = certified_contraction_ratio(previous, latest)?;
    let tail = latest * ratio / (1.0 - ratio);
    if tail.is_finite() && tail >= 0.0 {
        Some(tail)
    } else {
        None
    }
}

/// Contraction rate charged to the tail of a held extrapolant.
///
/// `previous` is every stored gap, `held` the index of the held one, and
/// `latest` the gap just observed. Every successive ratio from the first
/// stored gap through `latest` is checked. The scan does not stop at the
/// first rise. A later step raises the rate when it is a strict contraction
/// and the gap undercuts every earlier gap. Stopping at the rise certified
/// `[1, 0.1, 0.11, 0.099]` with bar `0.5` and missed `0.099/0.11 = 0.9`,
/// whose true remainder is `1.2`. A step that only recovers part of a rise
/// does not raise the rate: the gap has not undercut the smallest one
/// already stored. The decay `(gap_{held+j} / gap_held)^{1/j}` still has
/// to lie strictly below one, which is what certifies roundoff below the
/// held gap. A decay that is not strictly below one is `None`. An exact
/// zero is not a ratio.
fn held_contraction_ratio(previous: &[f64], held: usize, latest: f64) -> Option<f64> {
    let held_gap = *previous.get(held)?;
    let (&first, rest) = previous.split_first()?;
    let mut ratio = 0.0_f64;
    let mut before = first;
    let mut smallest = first;
    for &gap in rest.iter().chain(std::iter::once(&latest)) {
        let step = gap / before;
        // A rise does not end the scan. A later step is a contraction of the
        // series only when the gap undercuts every earlier one: `[1, 0.1,
        // 0.11, 0.099]` charges `0.099/0.11`. A step that merely comes back
        // toward a gap already passed is the plateau after the rise, which
        // the decay from the held gap prices, and is not a second rate.
        let undercuts = gap < smallest;
        if step.is_finite() && step > 0.0 && step < 1.0 && undercuts && step > ratio {
            ratio = step;
        }
        if undercuts {
            smallest = gap;
        }
        before = gap;
    }
    for (j, &gap) in previous[held + 1..]
        .iter()
        .chain(std::iter::once(&latest))
        .enumerate()
    {
        let rate = (gap / held_gap).powf(1.0 / (j + 1) as f64);
        if rate.partial_cmp(&1.0) != Some(std::cmp::Ordering::Less) {
            return None;
        }
        if rate > ratio {
            ratio = rate;
        }
    }
    Some(ratio)
}

/// Rounding floor of the extrapolated log-determinant: unit roundoff times
/// the larger [`block_amplification`] of the two sectors plus the magnitude
/// of the value, amplified by the Lebesgue constant `Σ|ℓᵢ(0)|` of the
/// polynomial extrapolation in `h²` through `nodes`.
fn extrapolation_roundoff_floor(nodes: &[f64], amplification: f64, value: f64) -> f64 {
    f64::EPSILON * lebesgue_constant(nodes) * (amplification.max(1.0) + value.abs())
}

/// `Σ|ℓᵢ(0)|` of the polynomial extrapolation in `h²` through `nodes`.
fn lebesgue_constant(nodes: &[f64]) -> f64 {
    extrapolation_weights(nodes).map(f64::abs).sum()
}

/// `ℓᵢ(0)`, the weight of the value at every one of the `nodes` in the
/// polynomial extrapolation to zero.
fn extrapolation_weights(nodes: &[f64]) -> impl Iterator<Item = f64> + '_ {
    nodes.iter().enumerate().map(move |(i, &hi)| {
        let mut weight = 1.0_f64;
        for (j, &hj) in nodes.iter().enumerate() {
            if i != j {
                weight *= hj / (hj - hi);
            }
        }
        weight
    })
}

/// Add `R S Rᵀ` to `sum`: the curvature at the mirrored time is `R Ω Rᵀ`.
fn add_turned(sum: &mut [f64], s: &[f64], reflection: &[f64], dim: usize) -> Result<(), SiError> {
    let view = |a| {
        ArrayView2::from_shape((dim, dim), a)
            .map_err(|_| SiError::runtime("a curvature sum does not fit the subspace"))
    };
    let turned = view(reflection)?.dot(&view(s)?).dot(&view(reflection)?.t());
    for (total, value) in sum.iter_mut().zip(&turned) {
        *total += value;
    }
    Ok(())
}

/// Factor on the node sums in [`curvature_defect`]. The finest sum stands for
/// the integral and has an error of its own.
const CURVATURE_DEFECT_MARGIN: f64 = 2.0;
/// The same factor on the response at the mean curvature alone. Close to an
/// instability the determinant responds more than that, and [`soft_modes`] are not
/// found on every path. In scans over jumps and cusps at all positions the error was
/// at most 2.7 times the unscaled estimate.
const MEAN_DEFECT_MARGIN: f64 = 4.0;
/// The same factor on [`misfit_at_the_ends`]. The node sums do not show that error,
/// so nothing else holds a part of it.
const END_DEFECT_MARGIN: f64 = 4.0;
/// The same factor where a jump is looked for. A jump that is found costs less than
/// one that is charged.
const JUMP_MARGIN: f64 = 4.0;

/// Error of the ratio's logarithm from a curvature `Ω(τ)` that has no
/// expansion in `h²`: a jump, a cusp, or a feature narrower than the step.
///
/// An orbit retraces its path, so `Ω` is even and periodic and its
/// trapezoidal sums `S_j` over the nodes of the levels agree beyond every
/// power of `h` where it is smooth. A jump `J` at a fraction `s` between two
/// nodes moves `S_j` by `J h_j (½ − s)`, which no power of `h` describes, and
/// `ln D` moves by the same sum in first order, `δ ln D = Σ h tr(G δΩ)`. `G`
/// is the sum of the Dirichlet and the Neumann Green function at equal times,
/// `Ω^{−1/2}` for a constant curvature, taken here at the mean of `Ω`. The
/// extrapolation adds the errors of the levels with its weights `ℓ_j(0)`:
///
/// ```text
/// ½ Σ_j |ℓ_j(0)| ‖Ω̄^{−1/4} (S_j − S_k) Ω̄^{−1/4}‖₁
/// ```
///
/// with the finest sum `S_k` for the integral, times [`CURVATURE_DEFECT_MARGIN`],
/// and at least [`MEAN_DEFECT_MARGIN`] times the same without the soft modes. The
/// gaps do not show this error before they have reached it. One rounding of `S_k`
/// is taken off each distance: [`extrapolation_roundoff_floor`] has it already.
///
/// On a grid that is `divided` the sums also keep a series in `h²`: the part
/// of the end terms that the derivatives at the ends do not describe. The
/// table extrapolates it to zero, but the sum above multiplies it by
/// `Σ|ℓ_j(0)|`. There the distances are added with the signs of the weights,
/// which cancels every such series, and those of the finer half of the levels
/// once more, in case the shifts by a jump cancel, too. In first order this is
/// at least the error from one jump or cusp, wherever it is.
fn curvature_defect(
    nodes: &[f64],
    sums: &[Vec<f64>],
    divided: bool,
    response: &Response,
) -> Result<f64, SiError> {
    defect_with(nodes, sums, divided, response, Response::of)
}

/// [`curvature_defect`] with the error of the ratio from a shift of the
/// curvature's integral as `error` gives it.
fn defect_with(
    nodes: &[f64],
    sums: &[Vec<f64>],
    divided: bool,
    response: &Response,
    error: impl Fn(&Response, &[f64]) -> Result<f64, SiError>,
) -> Result<f64, SiError> {
    let all = shifts_of_the_sums(nodes, sums, divided, |shift| error(response, shift))?;
    let mean = response.at_the_mean();
    let at_the_mean = shifts_of_the_sums(nodes, sums, divided, |shift| error(&mean, shift))?;
    Ok((CURVATURE_DEFECT_MARGIN * all).max(MEAN_DEFECT_MARGIN * at_the_mean))
}

/// The estimate of [`curvature_defect`] without a factor.
fn shifts_of_the_sums(
    nodes: &[f64],
    sums: &[Vec<f64>],
    divided: bool,
    error: impl Fn(&[f64]) -> Result<f64, SiError>,
) -> Result<f64, SiError> {
    let Some(finest) = sums.last() else {
        return Ok(0.0);
    };
    let rounding = f64::EPSILON * error(finest)?;
    let beyond_rounding =
        |shift: &[f64]| -> Result<f64, SiError> { Ok((error(shift)? - rounding).max(0.0)) };
    let mut total = 0.0;
    let mut signed = vec![0.0; finest.len()];
    for (index, (weight, sum)) in extrapolation_weights(nodes).zip(sums).enumerate() {
        let distance = difference(sum, finest);
        if !divided {
            total += weight.abs() * beyond_rounding(&distance)?;
            continue;
        }
        for (sum, value) in signed.iter_mut().zip(&distance) {
            *sum += weight * value;
        }
        if index + 1 >= sums.len() / 2 {
            total += beyond_rounding(&distance)?;
        }
    }
    if divided {
        total += error(&signed)?;
    }
    Ok(total)
}

/// The most that `jumps` move the extrapolant through the levels with the squared
/// steps `nodes` when they stay between the nodes. Their shifts of the node sums
/// can cancel in [`curvature_defect`]. `finest` is the squared step of the level
/// that showed them, and the shift of a sum grows with its step.
fn error_of_jumps_inside(nodes: &[f64], finest: f64, jumps: &[Jump]) -> f64 {
    let steps = extrapolation_weights(nodes).zip(nodes);
    let sums: f64 = steps
        .map(|(weight, node)| weight.abs() * (node / finest).sqrt())
        .sum();
    sums * jumps.iter().map(|jump| jump.most).sum::<f64>()
}

/// [`curvature_defect`] with the ends of the stretches, which count `steps`
/// times the step that `response` saw them at. Infinite where one of the `sums`
/// is not finite, and zero without any.
fn defect_of(
    nodes: &[f64],
    sums: &[Vec<f64>],
    divided: bool,
    response: Option<&Response>,
    steps: f64,
) -> Result<f64, SiError> {
    match response {
        Some(response) => {
            let ends = steps * response.ends.error(nodes);
            Ok(curvature_defect(nodes, sums, divided, response)? + ends)
        }
        None if sums.is_empty() => Ok(0.0),
        None => Ok(f64::INFINITY),
    }
}

/// How much more [`defect_of`] is with the orbit's own unstable mode, or what the mode
/// itself shows of it, [`OwnMode::defect`], where that is less.
fn defect_of_the_unstable_mode<X>(
    nodes: &[f64],
    sums: &[Vec<f64>],
    response: Option<&Response>,
    levels: &GridLevels<'_>,
    problem: &SectorProblem<'_, X>,
) -> Result<f64, SiError> {
    let Some(whole) = response.and_then(|response| response.whole.as_deref()) else {
        return Ok(0.0);
    };
    let (divided, steps) = (levels.grid.is_divided(), levels.steps_beyond(nodes.len()));
    let all = defect_of(nodes, sums, divided, Some(&whole.response), steps)?;
    let most = (all - defect_of(nodes, sums, divided, response, steps)?).max(0.0);
    let shown = whole.mode.defect(nodes, levels, problem)?;
    Ok(shown.map_or(most, |shown| most.min(shown)))
}

/// [`defect_of`] with half the step, as far as the levels show it: every second
/// level is one of that grid. Infinite with fewer than three of them.
fn defect_with_half_the_step(
    nodes: &[f64],
    sums: &[Vec<f64>],
    divided: bool,
    response: Option<&Response>,
) -> Result<f64, SiError> {
    let nodes: Vec<f64> = nodes.iter().copied().skip(1).step_by(2).collect();
    let sums: Vec<Vec<f64>> = sums.iter().cloned().skip(1).step_by(2).collect();
    if sums.len() < 3 {
        return Ok(f64::INFINITY);
    }
    defect_of(&nodes, &sums, divided, response, 1.0)
}

/// The node `sums` of the levels as they would be on a periodic grid: without
/// the terms of the stretches' ends on a grid that is `divided`, and over the
/// whole half period where only the forward leg was sampled.
fn periodic_sums<X>(
    sums: &[Vec<f64>],
    finest: Option<&CurvatureRecord>,
    divided: bool,
    quarter_reflection: Option<&[f64]>,
    problem: &SectorProblem<'_, X>,
) -> Result<Vec<Vec<f64>>, SiError> {
    let mut out = sums.to_vec();
    if divided {
        let terms = finest.and_then(CurvatureRecord::end_terms);
        for (index, sum) in out.iter_mut().enumerate() {
            let Some(terms) = &terms else {
                sum.fill(f64::NAN);
                continue;
            };
            // Every step is one over the level.
            let ratio = (sums.len() as f64 / (index + 1) as f64).powi(2);
            let mut power = 1.0;
            for term in terms {
                power *= ratio;
                for (total, value) in sum.iter_mut().zip(term) {
                    *total -= power * value;
                }
            }
        }
    }
    if let Some(reflection) = quarter_reflection {
        for sum in &mut out {
            let forward = sum.clone();
            add_turned(sum, &forward, reflection, problem.dim)?;
        }
    }
    Ok(out)
}

fn difference(left: &[f64], right: &[f64]) -> Vec<f64> {
    left.iter().zip(right).map(|(a, b)| a - b).collect()
}

/// Fewest waves along the half period that a soft mode is made of.
const LEAST_SOFT_WAVES: usize = 4;
/// Largest number of waves times directions, unless [`LEAST_SOFT_WAVES`] need more.
const MOST_SOFT_UNKNOWNS: usize = 600;
/// Largest part of its eigenvalue that the waves may leave out of a soft mode. The
/// response is then at most a factor two off, which the margins hold.
const SOFT_MODE_ERROR: f64 = 0.5;
/// The same for a mode at rest, as a part of the distance to the next mode. Its largest
/// square is then at most 7 % too low.
const SHAPE_ERROR: f64 = 0.01;

/// How the logarithm of the ratio responds to a change of the curvature's
/// integral over the half period, in first order: `½ ‖Fᵀ δS F‖₁`, where `F Fᵀ`
/// stands for the sum of the two Green functions of the half period at one time.
///
/// Fast directions respond by `|Ω̄|^{−1/2}` of the mean curvature. A mode whose
/// eigenvalue `λ` is close to zero, as next to an instability, responds by
/// `φ φᵀ / |λ|`, which can be hundreds of times as much. The mean curvature
/// does not show how close it is where the curvature varies along the path.
struct Response {
    /// `V |λ|^{−1/4}` of the mean curvature `Ω̄`, and a column for each
    /// [`soft_modes`] at the time where it is largest.
    frame: Array2<f64>,
    /// [`misfit_at_the_ends`] of a divided grid.
    ends: EndMisfit,
    /// The same with [`Response::of_a_jump`].
    end_jumps: EndMisfit,
    /// The response with the orbit's own unstable mode, which the others leave out.
    /// It decides nothing and is charged as [`SectorDet::unstable_mode`].
    whole: Option<Box<WholeResponse>>,
}

struct WholeResponse {
    response: Response,
    mode: OwnMode,
}

/// The levels of one grid, for [`OwnMode::defect`].
struct GridLevels<'l> {
    records: &'l LevelRecords,
    grid: Grid,
    quarter_reflection: Option<&'l [f64]>,
}

impl GridLevels<'_> {
    /// The step of the first `count` levels in that of all of them.
    fn steps_beyond(&self, count: usize) -> f64 {
        (self.records.earlier.len() + 1) as f64 / count as f64
    }
}

/// The mode in which the orbit itself is unstable, as a sum of waves of its `sector`.
///
/// On a cold path it is the velocity of the orbit up to its eigenvalue, which goes to
/// zero with the temperature. The time steps shift both alike, and the even sector takes
/// off the shift of the velocity, its zero mode in the Dirichlet sector. Only what the
/// two do not share leaves an error.
///
/// The response to that stays finite while the eigenvalue falls below every error of
/// the samples. At a crossing it is at most `ψ²/ω`, where `ψ` is the velocity and `ω`
/// the frequency with which it dies away ([`rate_of_rest`]), and elsewhere no more than
/// that of the mean curvature. A path that rests at both ends has `ψ` for its mode and
/// `ω` for the eigenvalue.
struct OwnMode {
    sector: Boundary,
    parts: Vec<f64>,
    /// The velocity as a sum of waves of the Dirichlet sector, if that is its only zero
    /// mode and the path does not rest at both ends.
    velocity: Option<Vec<f64>>,
    /// Magnitude of the eigenvalue, in units of the half period `T⁻²`.
    eigenvalue: f64,
}

impl OwnMode {
    /// What the time steps leave of the curvature between the nodes in the eigenvalue of
    /// the mode, as an error of the ratio's logarithm: [`curvature_defect`] with
    /// `φᵀ Ω φ − ψᵀ Ω ψ` for the curvature, where `ψ` is the velocity. The ratio responds
    /// to it with `½ T/|λ|`. Both are smooth, so a smooth curvature leaves nothing, and a
    /// jump leaves what the two see of it at its time. `None` where a level has no samples.
    ///
    /// A level with the squared step `h²` is in the newest gap with `h²/h_k²` times its
    /// weight in the extrapolant. So the levels with twice the newest step or more leave
    /// no larger error than the finer ones and a quarter of the gap together, and the
    /// table charges the gap already. The finer levels then count twice in place of all
    /// levels once.
    ///
    /// A surface that is written in the distance from its mirror plane has a corner
    /// where a path that is its own mirror image crosses it. Every level has a node
    /// there, so the error is a series in `h²`, which the extrapolation takes off. The
    /// form for a divided grid leaves it out as well.
    fn defect<X>(
        &self,
        nodes: &[f64],
        levels: &GridLevels<'_>,
        problem: &SectorProblem<'_, X>,
    ) -> Result<Option<f64>, SiError> {
        let half = 0.5 * problem.beta;
        let LevelRecords { earlier, newest } = levels.records;
        let seen: Option<Vec<CurvatureRecord>> = earlier
            .iter()
            .chain(newest)
            .map(|record| self.seen_in(record, levels.quarter_reflection, half, problem.dim))
            .collect::<Result<_, SiError>>()?;
        let Some(seen) = seen.filter(|seen| !seen.is_empty() && seen.len() >= nodes.len()) else {
            return Ok(None);
        };
        let mirrored = levels.quarter_reflection.is_some();
        let error = |divided: bool, smooth_match: bool| {
            let inside = self.defect_inside(nodes, &seen, divided, problem)?;
            if !divided {
                return Ok(inside);
            }
            let finest = newest.as_ref().or(earlier.last());
            let ends =
                self.misfit_of_the_ends(finest, levels.quarter_reflection, smooth_match, problem)?;
            Ok::<_, SiError>(inside + levels.steps_beyond(nodes.len()) * ends.error(nodes))
        };
        let defect = match levels.grid {
            Grid::Divided { smooth_match } => error(true, smooth_match)?,
            Grid::Uniform if mirrored => error(false, true)?.min(error(true, false)?),
            Grid::Uniform => error(false, true)?,
        };
        Ok(Some(defect).filter(|defect| defect.is_finite()))
    }

    /// The error of the ratio's logarithm from a `shift` of `∫ φᵀ Ω φ − ψᵀ Ω ψ`.
    fn charge(&self, shift: f64, half: f64) -> f64 {
        0.5 * half * shift.abs() / self.eigenvalue
    }

    /// [`Self::defect`] from what the mode has `seen` of the levels between the ends of
    /// the stretches, on a grid that is `divided` or as if it were.
    fn defect_inside<X>(
        &self,
        nodes: &[f64],
        seen: &[CurvatureRecord],
        divided: bool,
        problem: &SectorProblem<'_, X>,
    ) -> Result<f64, SiError> {
        let half = 0.5 * problem.beta;
        let sums: Vec<Vec<f64>> = seen.iter().map(|record| record.sum.clone()).collect();
        let sums = periodic_sums(&sums, seen.last(), divided, None, problem)?;
        let charge = |shift: &[f64]| {
            Ok(shift
                .iter()
                .map(|part| self.charge(*part, half))
                .sum::<f64>())
        };
        let sums = &sums[..nodes.len()];
        let inside = shifts_of_the_sums(nodes, sums, divided, charge)?;
        if divided {
            return Ok(CURVATURE_DEFECT_MARGIN * inside);
        }
        let [.., newest] = nodes else {
            return Ok(0.0);
        };
        let finer: Vec<Vec<f64>> = nodes
            .iter()
            .zip(sums)
            .map(|(node, sum)| {
                if *node < 4.0 * newest {
                    sum
                } else {
                    &sums[sums.len() - 1]
                }
            })
            .cloned()
            .collect();
        let finer = shifts_of_the_sums(nodes, &finer, divided, charge)?;
        Ok(CURVATURE_DEFECT_MARGIN * inside.min(2.0 * finer))
    }

    /// [`misfit_at_the_ends`] of the `finest` nodes for this mode, with legs that meet at
    /// a smooth place or at a corner.
    ///
    /// The nodes predict the curvature alone, and the mode sees what they miss at its
    /// time. `φᵀ Ω φ − ψᵀ Ω ψ` changes faster than each of its factors, and the nodes on
    /// one side of a corner would predict it up to forty times worse.
    fn misfit_of_the_ends<X>(
        &self,
        finest: Option<&CurvatureRecord>,
        quarter_reflection: Option<&[f64]>,
        smooth_match: bool,
        problem: &SectorProblem<'_, X>,
    ) -> Result<EndMisfit, SiError> {
        let (dim, half) = (problem.dim, 0.5 * problem.beta);
        let mirrored = match (finest, quarter_reflection) {
            (Some(record), Some(reflection)) => {
                Some(record.with_the_mirrored_leg(reflection, half)?)
            }
            _ => None,
        };
        let smooth = smooth_match.then_some(SmoothMatch {
            at: problem.tau_star,
            reflection: None,
        });
        // The jump can be anywhere in the step beside the end.
        let error = |misfit: &[f64], place: End| {
            let seen = [-place.step, 0.0, place.step].map(|away| {
                let time = ((place.at + away) / half).clamp(0.0, 1.0);
                self.charge(self.difference_of_the_squares(misfit, dim, time), half)
            });
            Ok(seen.into_iter().fold(0.0, f64::max))
        };
        let mut ends = misfit_at_the_ends(mirrored.as_ref().or(finest), 1.0, smooth, error)?;
        if !smooth_match && mirrored.is_some() {
            // Two jumps between the mirror plane and the next nodes shift the node
            // there and nothing else, as an error of its product does.
            ends.jump += ends.node;
        }
        Ok(ends)
    }

    /// `φᵀ Ω φ − ψᵀ Ω ψ` for the curvature `omega` at a `time` in half periods.
    fn difference_of_the_squares(&self, omega: &[f64], dim: usize, time: f64) -> f64 {
        let along = |sector: Boundary, parts: &[f64]| -> f64 {
            let mode = sector.sum_at(parts, dim, time);
            (omega.chunks_exact(dim).zip(&mode))
                .map(|(row, part)| part * dot(row, &mode))
                .sum()
        };
        let taken =
            (self.velocity.as_deref()).map_or(0.0, |velocity| along(Boundary::Dirichlet, velocity));
        along(self.sector, &self.parts) - taken
    }

    /// The `record` with `φᵀ Ω φ − ψᵀ Ω ψ` in place of the curvature `Ω`, over the whole
    /// half period where only the forward leg was sampled.
    fn seen_in(
        &self,
        record: &CurvatureRecord,
        quarter_reflection: Option<&[f64]>,
        half: f64,
        dim: usize,
    ) -> Result<Option<CurvatureRecord>, SiError> {
        let Some(stretches) = &record.nodes else {
            return Ok(None);
        };
        let mut seen = CurvatureRecord::new(1);
        for StretchNodes { stretch, values } in stretches {
            let mirrored =
                quarter_reflection.map(|reflection| (stretch.mirrored(half), Some(reflection)));
            for (stretch, reflection) in std::iter::once((*stretch, None)).chain(mirrored) {
                seen.nodes.iter_mut().for_each(|nodes| {
                    nodes.push(StretchNodes {
                        stretch,
                        values: Vec::new(),
                    });
                });
                for (n, omega) in values.iter().enumerate() {
                    let end = n == 0 || n + 1 == values.len();
                    let weight = stretch.h.abs() * if end { 0.5 } else { 1.0 };
                    let time = (stretch.start + stretch.h * n as f64) / half;
                    let along = |sector: Boundary, parts: &[f64]| -> f64 {
                        let mut mode = sector.sum_at(parts, dim, time);
                        if let Some(reflection) = reflection {
                            // `φᵀ R Ω Rᵀ φ`.
                            mode = (0..dim)
                                .map(|b| (0..dim).map(|a| mode[a] * reflection[a * dim + b]).sum())
                                .collect();
                        }
                        (omega.chunks_exact(dim).zip(&mode))
                            .map(|(row, part)| part * dot(row, &mode))
                            .sum()
                    };
                    let taken = (self.velocity.as_deref())
                        .map_or(0.0, |velocity| along(Boundary::Dirichlet, velocity));
                    let along = along(self.sector, &self.parts) - taken;
                    seen.add(weight, vec![along]);
                }
            }
        }
        Ok(Some(seen))
    }
}

impl Response {
    fn new(integral: &[f64], half: f64, soft: &[Vec<f64>]) -> Result<Self, SiError> {
        let mean = mean_frame(integral, half)?;
        let dim = mean.nrows();
        let frame = Array2::from_shape_fn((dim, dim + soft.len()), |(row, column)| {
            let part = match column.checked_sub(dim) {
                Some(mode) => soft[mode][row],
                None => mean[[row, column]],
            };
            half.sqrt() * part
        });
        Ok(Self {
            frame,
            ends: EndMisfit::default(),
            end_jumps: EndMisfit::default(),
            whole: None,
        })
    }

    /// At the finest of the periodic `sums`, if all of them are finite. `finest`
    /// has its nodes.
    fn to<X>(
        sums: &[Vec<f64>],
        finest: Option<&CurvatureRecord>,
        grid: Grid,
        quarter_reflection: Option<&[f64]>,
        problem: &SectorProblem<'_, X>,
    ) -> Result<Option<Self>, SiError>
    where
        X: Fn(f64) -> Result<Vec<f64>, SiError>,
    {
        if sums.iter().flatten().any(|value| !value.is_finite()) {
            return Ok(None);
        }
        let Some(integral) = sums.last() else {
            return Ok(None);
        };
        let half = 0.5 * problem.beta;
        let SoftModes { mut modes, own, .. } =
            soft_modes(integral, finest, quarter_reflection, problem)?;
        let mut response = Self::new(integral, half, &modes)?;
        if let Some((largest, mode)) = own {
            modes.push(largest);
            response.whole = Some(Box::new(WholeResponse {
                response: Self::new(integral, half, &modes)?,
                mode,
            }));
        }
        if let Grid::Divided { smooth_match } = grid {
            let smooth = smooth_match.then_some(SmoothMatch {
                at: problem.tau_star,
                reflection: quarter_reflection,
            });
            // The mirrored stretches have the same ends.
            let legs = if quarter_reflection.is_some() {
                2.0
            } else {
                1.0
            };
            if let Some(whole) = &mut response.whole {
                (whole.response).see_the_ends(finest, legs, smooth)?;
            }
            response.see_the_ends(finest, legs, smooth)?;
        }
        Ok(Some(response))
    }

    fn see_the_ends(
        &mut self,
        finest: Option<&CurvatureRecord>,
        legs: f64,
        smooth: Option<SmoothMatch<'_>>,
    ) -> Result<(), SiError> {
        self.ends = misfit_at_the_ends(finest, legs, smooth, |shift, _| self.of(shift))?;
        self.end_jumps =
            misfit_at_the_ends(finest, legs, smooth, |shift, _| self.of_a_jump(shift))?;
        Ok(())
    }

    /// The response at the mean curvature alone. It tells whether noise explains
    /// a shift. With the soft modes their noise is so large that it also seems to
    /// explain a jump in another direction, which the grid can be divided at.
    fn at_the_mean(&self) -> Self {
        let dim = self.frame.nrows();
        Self {
            frame: self.frame.slice(ndarray::s![.., ..dim]).to_owned(),
            ends: EndMisfit::default(),
            end_jumps: EndMisfit::default(),
            whole: None,
        }
    }

    fn of(&self, shift: &[f64]) -> Result<f64, SiError> {
        let values = self.eigenvalues(shift)?;
        Ok(0.5 * values.iter().map(|value| value.abs()).sum::<f64>())
    }

    /// The same for a jump of the curvature in a shift that noise explains: the
    /// largest eigenvalue, or the sum of all where that is larger.
    ///
    /// Noise turns every direction, and with `n` of them [`Self::of`] is about
    /// `n/2` times what it does to the ratio. A jump has a direction. In first
    /// order the ratio follows the sum of the eigenvalues, and a jump of one mode
    /// is all in the largest one.
    fn of_a_jump(&self, shift: &[f64]) -> Result<f64, SiError> {
        let values = self.eigenvalues(shift)?;
        let largest = values.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        Ok(0.5 * largest.max(values.iter().sum::<f64>().abs()))
    }

    fn eigenvalues(&self, shift: &[f64]) -> Result<Vec<f64>, SiError> {
        let (dim, columns) = self.frame.dim();
        let shift = symmetric(shift, dim);
        let shift = ArrayView2::from_shape((dim, dim), &shift)
            .map_err(|_| SiError::runtime("a curvature sum does not fit the subspace"))?;
        let scaled = self.frame.t().dot(&shift).dot(&self.frame);
        let scaled: Vec<f64> = scaled.iter().copied().collect();
        linalg::eigvalsh(&scaled, columns)
    }
}

/// `V (T² |Λ|)^{−1/4}` of the mean curvature `V Λ Vᵀ` over the half period `T`.
/// A direction without curvature responds over the half period.
fn mean_frame(integral: &[f64], half: f64) -> Result<Array2<f64>, SiError> {
    let dim = integral.len().isqrt();
    let scaled: Vec<f64> = symmetric(integral, dim).iter().map(|s| s * half).collect();
    let (values, vectors) = linalg::eigh(&scaled, dim)?;
    Ok(Array2::from_shape_fn((dim, dim), |(row, column)| {
        vectors[row * dim + column] * values[column].abs().max(1.0).powf(-0.25)
    }))
}

/// What [`soft_modes`] finds.
#[derive(Default)]
struct SoftModes {
    modes: Vec<Vec<f64>>,
    /// The mode in which the orbit itself is unstable, and the same as in `modes`.
    own: Option<(Vec<f64>, OwnMode)>,
    /// The zero modes of the Dirichlet sector as sums of its waves.
    zero_modes: Vec<Vec<f64>>,
}

/// The modes of both sectors that respond more than the mean curvature does in
/// their direction: `φ |λ|^{−1/2}` at the time where `φ` is largest, with the
/// eigenvalue `λ` in units of the half period `T⁻²`.
///
/// They are sums of cosines in the Neumann sector and of sines in the Dirichlet
/// sector. The zero modes, which the primed determinants leave out, are taken out
/// before.
///
/// A cold path binds its soft modes at the crossing, in a small part of the half
/// period, and they need many waves. Their number is doubled until it resolves
/// every such mode ([`SectorWaves::left_out`]), up to [`MOST_SOFT_UNKNOWNS`]. A mode
/// that is still open there is left to the mean curvature, because `1/|λ|` then says
/// nothing.
fn soft_modes<X>(
    integral: &[f64],
    finest: Option<&CurvatureRecord>,
    quarter_reflection: Option<&[f64]>,
    problem: &SectorProblem<'_, X>,
) -> Result<SoftModes, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
{
    let (dim, half) = (problem.dim, 0.5 * problem.beta);
    let stretches = finest.and_then(|record| record.nodes.as_deref());
    let stretches = stretches.unwrap_or_default();
    let varies = stretches
        .iter()
        .flat_map(|stretch| &stretch.values)
        .map(|omega| {
            let apart = omega.iter().zip(integral).map(|(a, b)| a - b / half);
            apart.map(|value| value * value).sum::<f64>()
        })
        .fold(0.0, f64::max);
    let mean = mean_frame(integral, half)?;
    let most = (MOST_SOFT_UNKNOWNS / dim.max(1)).max(LEAST_SOFT_WAVES);
    // Waves up to the shortest one that the curvature can bind.
    let shortest = half * varies.powf(0.25) / std::f64::consts::PI;
    let mut waves = LEAST_SOFT_WAVES.saturating_add(shortest as usize).min(most);
    let place = problem.tau_star / half;
    loop {
        let moments = curvature_moments(
            integral,
            stretches,
            quarter_reflection,
            4 * waves,
            half,
            dim,
        )?;
        let mut soft = SoftModes::default();
        let mut resolved = true;
        // The Dirichlet sector has the velocity, which the Neumann sector asks for.
        for (sector, known) in [
            (Boundary::Dirichlet, &problem.dirichlet),
            (Boundary::Neumann, &problem.neumann),
        ] {
            let operator = SectorWaves {
                sector,
                moments: &moments,
                half,
                dim,
            };
            let rest = match (sector, &soft.zero_modes[..]) {
                (Boundary::Neumann, [velocity]) => {
                    let mirrored = quarter_reflection.is_some();
                    rate_of_rest(velocity, waves, stretches, mirrored, half, dim)
                }
                _ => None,
            };
            resolved &= operator.soft_modes(waves, &mean, known, place, rest, &mut soft)?;
        }
        if resolved || waves == most {
            if let (Some((_, own)), [_]) = (&mut soft.own, &soft.zero_modes[..]) {
                if matches!(own.sector, Boundary::Neumann) {
                    own.velocity = soft.zero_modes.pop();
                }
            }
            return Ok(soft);
        }
        waves = (2 * waves).min(most);
    }
}

/// The frequency, in units of `1/T`, with which the `velocity` of an orbit dies away on
/// both sides of its crossing, the lower one of the two. `None` where it does not come to
/// rest within the half period, or where the curvature along it is not known there.
fn rate_of_rest(
    velocity: &[f64],
    waves: usize,
    stretches: &[StretchNodes],
    mirrored: bool,
    half: f64,
    dim: usize,
) -> Option<f64> {
    /// Part of its largest value that the velocity has fallen to.
    const AT_REST: f64 = 1.0e-3;
    /// Least time at rest, in units of `1/ω`.
    const LONG: f64 = 2.0;
    let steps = 4 * waves;
    let at = |n: usize| Boundary::Dirichlet.sum_at(velocity, dim, n as f64 / steps as f64);
    let speeds: Vec<f64> = (0..=steps).map(|n| norm(&at(n))).collect();
    let (crossing, most) =
        (speeds.iter().copied().enumerate()).max_by(|a, b| a.1.total_cmp(&b.1))?;
    let rests = |n: &usize| speeds[*n] < AT_REST * most;
    let before = (0..crossing).rev().find(rests)?;
    let after = (crossing..=steps).find(rests)?;
    let rate = |n: usize| -> Option<f64> {
        let time = n as f64 / steps as f64;
        let nodes = stretches
            .iter()
            .flat_map(|StretchNodes { stretch, values }| {
                let times =
                    (0..values.len()).map(|k| (stretch.start + stretch.h * k as f64) / half);
                times.zip(values)
            });
        let (_, omega) =
            nodes.min_by(|(a, _), (b, _)| (a - time).abs().total_cmp(&(b - time).abs()))?;
        let along = at(n);
        let turned = omega.chunks_exact(dim).zip(&along);
        let square = turned
            .map(|(row, part)| part * dot(row, &along))
            .sum::<f64>();
        let rate = half * (square / dot(&along, &along)).sqrt();
        (rate * time.min(1.0 - time) >= LONG).then_some(rate)
    };
    // The mirrored half has no samples, and rests as the other one does.
    let first = rate(before)?;
    if mirrored {
        return Some(first);
    }
    Some(first.min(rate(after)?))
}

/// `T² (−∂² + Ω)` of one sector between its waves. A row or column is a wave times
/// the directions, plus the direction.
struct SectorWaves<'a> {
    sector: Boundary,
    /// [`curvature_moments`].
    moments: &'a [Vec<f64>],
    half: f64,
    dim: usize,
}

impl SectorWaves<'_> {
    fn element(&self, row: usize, column: usize) -> f64 {
        let (j, a) = (row / self.dim, row % self.dim);
        let (k, b) = (column / self.dim, column % self.dim);
        let (first, second) = (self.sector.wave(j), self.sector.wave(k));
        let sign = match self.sector {
            Boundary::Neumann => 1.0,
            Boundary::Dirichlet => -1.0,
        };
        let at = a * self.dim + b;
        let product =
            self.moments[first.abs_diff(second)][at] + sign * self.moments[first + second][at];
        let scale = 0.5 * self.half * self.sector.height(j) * self.sector.height(k);
        let kinetic = (std::f64::consts::PI * first as f64).powi(2);
        scale * product + if row == column { kinetic } else { 0.0 }
    }

    /// Adds the soft modes among the first `waves` to `soft`, and tells whether the
    /// waves resolve all of them. `mean` is the [`mean_frame`], and `known` holds the
    /// zero modes at the `place` of the match. The orbit's own mode has the `rest` of
    /// [`rate_of_rest`] in place of its eigenvalue, if there is one.
    fn soft_modes(
        &self,
        waves: usize,
        mean: &Array2<f64>,
        known: &SectorModes,
        place: f64,
        rest: Option<f64>,
        soft: &mut SoftModes,
    ) -> Result<bool, SiError> {
        let size = waves * self.dim;
        let mut matrix = vec![0.0; size * size];
        for (row, line) in matrix.chunks_exact_mut(size).enumerate() {
            for (column, value) in line.iter_mut().enumerate() {
                *value = self.element(row, column);
            }
        }
        let (mut values, mut vectors) = linalg::eigh(&matrix, size)?;
        let solved = (&values[..], &vectors[..]);
        let half = self.half;
        let zero_modes =
            zero_mode_waves(self.sector, known, solved, waves, self.dim, (place, half))?;
        if !zero_modes.is_empty() {
            (values, vectors) = linalg::eigh(&without(matrix, &zero_modes), size)?;
        }
        let left_out = self.left_out(&vectors, size)?;
        let unstable = match self.sector {
            Boundary::Neumann => self.own_mode(&values, &vectors, &soft.zero_modes),
            Boundary::Dirichlet => None,
        };
        let peaks = self.peaks(&vectors, waves)?;
        let mut resolved = true;
        for (column, (value, left_out)) in values.iter().zip(left_out).enumerate() {
            let mode: Vec<f64> = vectors.iter().skip(column).step_by(size).copied().collect();
            let zero: f64 = zero_modes.iter().map(|z| dot(z, &mode).powi(2)).sum();
            if zero > 0.5 {
                continue;
            }
            let peak = &peaks[column];
            let square = dot(peak, peak);
            let along: f64 = (mean.t().dot(&ndarray::aview1(peak)).iter())
                .map(|part| part * part)
                .sum();
            let counts = |value: f64| square * square > along * value;
            let own = unstable == Some(column);
            if let (true, Some(rate), [velocity]) = (own, rest, &soft.zero_modes[..]) {
                // Only its shape matters, and the next mode is `ω²` away.
                resolved &= left_out <= SHAPE_ERROR * rate * rate;
                let weight = rate.sqrt().recip();
                let largest = peak.iter().map(|part| weight * part).collect();
                let mode = OwnMode {
                    sector: Boundary::Dirichlet,
                    parts: velocity.clone(),
                    velocity: None,
                    eigenvalue: rate,
                };
                soft.own = Some((largest, mode));
                continue;
            }
            let value = value.abs();
            if left_out > SOFT_MODE_ERROR * value {
                resolved &= !counts(value - left_out);
            } else if counts(value) {
                let weight = value.max(f64::EPSILON).sqrt().recip();
                let largest = peak.iter().map(|part| weight * part).collect();
                if own {
                    let mode = OwnMode {
                        sector: Boundary::Neumann,
                        parts: mode,
                        velocity: None,
                        eigenvalue: value.max(f64::EPSILON),
                    };
                    soft.own = Some((largest, mode));
                } else {
                    soft.modes.push(largest);
                }
            }
        }
        if matches!(self.sector, Boundary::Dirichlet) {
            soft.zero_modes = zero_modes;
        }
        Ok(resolved)
    }

    /// The column of the Neumann `vectors` in which the orbit itself is unstable.
    ///
    /// On a cold path it is the velocity of the orbit, the zero mode of the Dirichlet
    /// sector, up to its eigenvalue. That falls exponentially with the temperature, far
    /// below the error of the samples, and its sign then says nothing. On a warm path the
    /// two differ, and it is the one mode with an eigenvalue below zero.
    fn own_mode(&self, values: &[f64], vectors: &[f64], velocity: &[Vec<f64>]) -> Option<usize> {
        let size = values.len();
        let mut shared = vec![0.0; size];
        for velocity in velocity {
            // The velocity in the waves of this sector: `∫ cos(aπt) sin(bπt) dt` is
            // `2b / π(b² − a²)` for an odd `a + b`, and zero otherwise.
            let mut along = vec![0.0; size];
            for (j, along) in along.chunks_exact_mut(self.dim).enumerate() {
                let a = self.sector.wave(j);
                for (k, parts) in velocity.chunks_exact(self.dim).enumerate() {
                    let b = Boundary::Dirichlet.wave(k);
                    if (a + b) % 2 == 0 {
                        continue;
                    }
                    let (a, b) = (a as f64, b as f64);
                    let height = self.sector.height(j) * Boundary::Dirichlet.height(k);
                    let weight = height * 2.0 * b / (std::f64::consts::PI * (b * b - a * a));
                    for (sum, part) in along.iter_mut().zip(parts) {
                        *sum += weight * part;
                    }
                }
            }
            for (column, shared) in shared.iter_mut().enumerate() {
                let mode = vectors.iter().skip(column).step_by(size);
                *shared += mode.zip(&along).map(|(a, b)| a * b).sum::<f64>().powi(2);
            }
        }
        // No two modes can share more than half of the velocity.
        let velocity = shared.iter().position(|shared| *shared > 0.5);
        velocity.or_else(|| {
            values
                .first()
                .is_some_and(|value| *value < 0.0)
                .then_some(0)
        })
    }

    /// Each of the `modes`, the columns of a matrix, at the time where it is largest.
    fn peaks(&self, modes: &[f64], waves: usize) -> Result<Vec<Vec<f64>>, SiError> {
        let size = waves * self.dim;
        let modes = ArrayView2::from_shape((size, size), modes)
            .map_err(|_| SiError::runtime("the soft modes do not fit their waves"))?;
        let times = 4 * waves;
        let heights = Array2::from_shape_fn((times + 1, waves), |(at, k)| {
            self.sector.at(k, at as f64 / times as f64)
        });
        // One table for each direction, with a row for each time.
        let along: Vec<Array2<f64>> = (0..self.dim)
            .map(|a| heights.dot(&modes.slice(ndarray::s![a..;self.dim, ..])))
            .collect();
        let peak = |mode: usize| {
            let square = |at: usize| {
                along
                    .iter()
                    .map(|part| part[[at, mode]].powi(2))
                    .sum::<f64>()
            };
            let squares = (0..=times).map(square).enumerate();
            let (at, _) = squares.fold(
                (0, -1.0),
                |most, next| if next.1 > most.1 { next } else { most },
            );
            along.iter().map(|part| part[[at, mode]]).collect()
        };
        Ok((0..size).map(peak).collect())
    }

    /// How much lower the eigenvalue of each of the `modes`, the columns of a matrix
    /// of this `size`, would be with twice the waves, in second order.
    fn left_out(&self, modes: &[f64], size: usize) -> Result<Vec<f64>, SiError> {
        let modes = ArrayView2::from_shape((size, size), modes)
            .map_err(|_| SiError::runtime("the soft modes do not fit their waves"))?;
        let further = Array2::from_shape_fn((size, size), |(row, column)| {
            self.element(size + row, column)
        });
        let pulls = further.dot(&modes);
        let mut lower = vec![0.0; size];
        for (row, pulls) in (size..).zip(pulls.rows()) {
            let kinetic = (std::f64::consts::PI * self.sector.wave(row / self.dim) as f64).powi(2);
            let own = self.element(row, row).max(kinetic);
            for (sum, pull) in lower.iter_mut().zip(pulls) {
                *sum += pull * pull / own;
            }
        }
        Ok(lower)
    }
}

/// Whether the defect of a table still falls with its levels.
///
/// The part from the ends of the stretches is the least of several predictions.
/// One of them can hit the value at an end by chance, and the part then rises at the
/// next level although it falls in the long run.
///
/// Where the ends are most of the defect, the small rest can rise while the whole
/// falls, as at a corner that differences of forces smear out.
#[derive(Default)]
struct SteadyFall {
    /// Least defect.
    whole: Option<f64>,
    /// Least defect without the ends of the stretches.
    inside: Option<f64>,
    /// Least part of the ends, and its level.
    ends: Option<(usize, f64)>,
}

impl SteadyFall {
    /// Adds the `defect` of a `level`, of which `ends` is the part of the ends. What
    /// is `enough` need not fall further.
    fn falls(&mut self, level: usize, defect: f64, ends: f64, enough: f64) -> bool {
        let whole = self.whole.unwrap_or(f64::INFINITY);
        self.whole = Some(defect.min(whole));
        let inside = defect - ends;
        let before = self.inside.unwrap_or(f64::INFINITY);
        self.inside = Some(inside.min(before));
        if ends == 0.0 {
            return inside < before;
        }
        let (at, least) = self.ends.unwrap_or((level, f64::INFINITY));
        let last = if ends < least { level } else { at };
        self.ends = Some((last, ends.min(least)));
        defect < whole
            || (inside < before || inside <= enough) && level - last <= LEVELS_BESIDE_A_DIP
    }
}

/// Levels that may follow the least part of the ends without a lower one.
const LEVELS_BESIDE_A_DIP: usize = 3;

/// Boundary conditions at the turning points, and the waves that satisfy them.
#[derive(Clone, Copy)]
enum Boundary {
    Neumann,
    Dirichlet,
}

impl Boundary {
    /// Half waves along the half period in function `k`.
    fn wave(self, k: usize) -> usize {
        match self {
            Self::Neumann => k,
            Self::Dirichlet => k + 1,
        }
    }

    /// Height of function `k` for a mean square of one.
    fn height(self, k: usize) -> f64 {
        if self.wave(k) == 0 {
            1.0
        } else {
            std::f64::consts::SQRT_2
        }
    }

    /// Function `k` at a `time` in half periods.
    fn at(self, k: usize, time: f64) -> f64 {
        let angle = std::f64::consts::PI * self.wave(k) as f64 * time;
        let wave = match self {
            Self::Neumann => angle.cos(),
            Self::Dirichlet => angle.sin(),
        };
        self.height(k) * wave
    }

    /// The sum of the functions with the `parts` in `dim` directions, one function after
    /// the other, at a `time` in half periods.
    fn sum_at(self, parts: &[f64], dim: usize, time: f64) -> Vec<f64> {
        let mut there = vec![0.0; dim];
        for (k, parts) in parts.chunks_exact(dim).enumerate() {
            let height = self.at(k, time);
            for (slot, part) in there.iter_mut().zip(parts) {
                *slot += height * part;
            }
        }
        there
    }

    /// Slope of function `k` at a `time` in half periods.
    fn slope(self, k: usize, time: f64) -> f64 {
        let rate = std::f64::consts::PI * self.wave(k) as f64;
        let angle = rate * time;
        let wave = match self {
            Self::Neumann => -angle.sin(),
            Self::Dirichlet => angle.cos(),
        };
        self.height(k) * rate * wave
    }
}

/// `∫ Ω cos(mπτ/T) dτ` over the half period `T` for `m = 0, …, most`, from the
/// nodes of `stretches`. The first is the `integral`, and without nodes the
/// curvature is taken as constant.
fn curvature_moments(
    integral: &[f64],
    stretches: &[StretchNodes],
    quarter_reflection: Option<&[f64]>,
    most: usize,
    half: f64,
    dim: usize,
) -> Result<Vec<Vec<f64>>, SiError> {
    let mut moments = vec![vec![0.0; integral.len()]; most + 1];
    for StretchNodes { stretch, values } in stretches {
        for (n, omega) in values.iter().enumerate() {
            let time = (stretch.start + stretch.h * n as f64) / half;
            let end = n == 0 || n + 1 == values.len();
            let weight = stretch.h.abs() * if end { 0.5 } else { 1.0 };
            for (m, moment) in moments.iter_mut().enumerate().skip(1) {
                let weight = weight * (std::f64::consts::PI * m as f64 * time).cos();
                for (sum, value) in moment.iter_mut().zip(omega) {
                    *sum += weight * value;
                }
            }
        }
    }
    if let Some(reflection) = quarter_reflection {
        for (m, moment) in moments.iter_mut().enumerate().skip(1) {
            // The mirrored time is `T − τ`.
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            let mirrored: Vec<f64> = moment.iter().map(|value| sign * value).collect();
            add_turned(moment, &mirrored, reflection, dim)?;
        }
    }
    moments[0] = integral.to_vec();
    Ok(moments
        .iter()
        .map(|moment| symmetric(moment, dim))
        .collect())
}

/// The zero modes of one sector as orthonormal sums of its `waves`, from the
/// eigenvalues and eigenvectors of its operator.
///
/// A zero mode is the sum that the operator takes closest to zero among those with
/// its value and slope at the match, which the determinant has. A soft mode beside
/// it has others.
fn zero_mode_waves(
    boundary: Boundary,
    modes: &SectorModes,
    (values, vectors): (&[f64], &[f64]),
    waves: usize,
    dim: usize,
    (place, half): (f64, f64),
) -> Result<Vec<Vec<f64>>, SiError> {
    /// Squared error of the known values, and squared eigenvalue of a zero mode.
    const LOOSE: f64 = 1.0e-2;
    const ZERO: f64 = 1.0e-6;
    let (size, count) = (waves * dim, modes.count);
    let mut found: Vec<Vec<f64>> = Vec::new();
    if count == 0 {
        return Ok(found);
    }
    // Values and slopes of the eigenvectors at the match, one row for each.
    let mut there = vec![0.0; 2 * dim * size];
    for k in 0..waves {
        let (value, slope) = (boundary.at(k, place), boundary.slope(k, place));
        for (a, column) in (0..dim).flat_map(|a| (0..size).map(move |column| (a, column))) {
            let part = vectors[(k * dim + a) * size + column];
            there[a * size + column] += value * part;
            there[(dim + a) * size + column] += slope * part;
        }
    }
    let freedom: Vec<f64> = values
        .iter()
        .map(|value| (value * value + ZERO).recip())
        .collect();
    let mut gram = vec![0.0; 4 * dim * dim];
    for (i, j) in (0..2 * dim).flat_map(|i| (0..2 * dim).map(move |j| (i, j))) {
        let (left, right) = (&there[i * size..][..size], &there[j * size..][..size]);
        let sum: f64 = (left.iter().zip(right).zip(&freedom))
            .map(|((a, b), free)| a * b * free)
            .sum();
        gram[i * 2 * dim + j] = sum + if i == j { LOOSE } else { 0.0 };
    }
    let factor = linalg::factor_positive_definite(&gram, 2 * dim)?;
    for mode in 0..count {
        let known: Vec<f64> = (0..dim)
            .map(|a| modes.psi[a * count + mode])
            .chain((0..dim).map(|a| half * modes.psi_dot[a * count + mode]))
            .collect();
        let pull = linalg::solve_positive_definite(&factor, &known)?;
        let parts: Vec<f64> = (0..size)
            .map(|column| {
                let along: f64 = (0..2 * dim)
                    .map(|i| there[i * size + column] * pull[i])
                    .sum();
                along * freedom[column]
            })
            .collect();
        let mut wave: Vec<f64> = vectors
            .chunks_exact(size)
            .map(|row| dot(row, &parts))
            .collect();
        for other in &found {
            let along = dot(other, &wave);
            for (value, other) in wave.iter_mut().zip(other) {
                *value -= along * other;
            }
        }
        let length = norm(&wave);
        if length > 0.0 {
            wave.iter_mut().for_each(|value| *value /= length);
            found.push(wave);
        }
    }
    Ok(found)
}

/// The symmetric `matrix` on the complement of the orthonormal `modes`, which
/// get an eigenvalue far from zero.
fn without(mut matrix: Vec<f64>, modes: &[Vec<f64>]) -> Vec<f64> {
    const FAR: f64 = 1.0e3;
    for mode in modes {
        let n = mode.len();
        let image: Vec<f64> = matrix.chunks_exact(n).map(|row| dot(row, mode)).collect();
        let along = dot(&image, mode) + FAR;
        for (i, row) in matrix.chunks_exact_mut(n).enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value += along * mode[i] * mode[j] - image[i] * mode[j] - mode[i] * image[j];
            }
        }
    }
    matrix
}

/// The steps of a level.
#[derive(Clone, Copy)]
enum Grid {
    /// Of one length over the whole half period.
    Uniform,
    /// Of several stretches.
    Divided {
        /// Whether the legs meet where no jump or corner is known.
        smooth_match: bool,
    },
}

impl Grid {
    fn is_divided(self) -> bool {
        matches!(self, Self::Divided { .. })
    }
}

/// A place where the curvature is smooth as far as is known and two legs meet.
#[derive(Clone, Copy)]
struct SmoothMatch<'r> {
    at: f64,
    /// Turns the nodes of the first leg into those of the second one, where only
    /// the first one was sampled.
    reflection: Option<&'r [f64]>,
}

/// How far the curvature at the ends of the stretches lies from what the nodes
/// inside them predict, as errors of the finest node sum.
#[derive(Clone, Copy, Default)]
struct EndMisfit {
    /// From a jump between the last two nodes of a stretch.
    jump: f64,
    /// From the node of a corner alone.
    node: f64,
}

impl EndMisfit {
    /// The error of the extrapolant through the levels with the squared steps
    /// `nodes`. The shift of one node is the same at every level, so its error is
    /// known in first order.
    fn error(self, nodes: &[f64]) -> f64 {
        let finest = nodes.last().copied().unwrap_or(1.0);
        let shift: f64 = (extrapolation_weights(nodes).zip(nodes))
            .map(|(weight, node)| weight * (node / finest).sqrt())
            .sum();
        END_DEFECT_MARGIN * self.jump + shift.abs() * self.node
    }
}

/// The end of a stretch at a time, and the longest step beside it.
#[derive(Clone, Copy)]
struct End {
    at: f64,
    step: f64,
}

/// The [`EndMisfit`] of the `finest` nodes for `legs` equal legs. `error` is that of the
/// ratio from a shift of the curvature's integral that comes from this end.
///
/// A jump between the last two nodes of a stretch leaves only its end on the
/// other side. The polynomial that [`CurvatureRecord::end_terms`] puts through
/// the end follows it, so the node sums hardly show such a jump.
///
/// Two stretches that meet at a corner share the node there. A product from a
/// difference of forces shifts it alone, and both sides then predict the same
/// curvature. Behind a jump they don't.
///
/// Where the legs meet at a `smooth` place, the nodes on both sides together
/// predict the curvature there, far better than those on one side where it changes
/// over a few steps. One of the many predictions from one side can then also hide a
/// jump by chance. At a corner both sides together predict nothing.
fn misfit_at_the_ends(
    finest: Option<&CurvatureRecord>,
    legs: f64,
    smooth: Option<SmoothMatch<'_>>,
    error: impl Fn(&[f64], End) -> Result<f64, SiError>,
) -> Result<EndMisfit, SiError> {
    // Many nodes follow a bend and few nodes add little noise. A jump stands out
    // from all of the predictions.
    let least = |most: usize, end: End, misfit: &dyn Fn(usize) -> Vec<f64>| {
        let mut least = f64::INFINITY;
        for count in 2..=most.min(MOST_NODES_TO_AN_END) {
            least = least.min(error(&misfit(count), end)?);
        }
        Ok::<_, SiError>(if least.is_finite() { least } else { 0.0 })
    };
    let predicted = |nodes: &[&[f64]], count: usize| extrapolate(&nodes[1..=count], 1.0);
    let mut total = EndMisfit::default();
    let stretches = finest.and_then(|record| record.nodes.as_deref());
    let mut ends: Vec<(f64, f64, Vec<&[f64]>, f64)> = Vec::new();
    for StretchNodes { stretch, values } in stretches.unwrap_or_default() {
        let inward: Vec<&[f64]> = values.iter().map(Vec::as_slice).collect();
        let outward: Vec<&[f64]> = inward.iter().rev().copied().collect();
        for (nodes, read) in [inward, outward].into_iter().zip(stretch.ends) {
            let most = nodes.len().saturating_sub(1);
            let step = stretch.h.abs();
            let misfit = least(most, End { at: read, step }, &|count| {
                difference(nodes[0], &predicted(&nodes, count))
            })?;
            ends.push((read, step, nodes, misfit));
        }
    }
    while let Some((read, h, nodes, misfit)) = ends.pop() {
        let smooth = smooth.filter(|place| place.at == read);
        let other = ends.iter().position(|end| end.0 == read);
        let Some((_, other_h, others, other_misfit)) = other.map(|at| ends.remove(at)) else {
            // The mirrored jump is as far away on the other side.
            let turned = match smooth.and_then(|place| place.reflection) {
                Some(reflection) => turned_nodes(&nodes, reflection)?,
                None => Vec::new(),
            };
            let turned: Vec<&[f64]> = turned.iter().map(Vec::as_slice).collect();
            let misfit = match misfit_across(&nodes, &turned, 1.0) {
                Some((across, _)) => error(&across, End { at: read, step: h })?,
                None => misfit,
            };
            total.jump += legs * h * misfit;
            continue;
        };
        let end = End {
            at: read,
            step: h.max(other_h),
        };
        let across = smooth.and_then(|_| misfit_across(&nodes, &others, other_h / h));
        let [apart, shifted] = if let Some((across, share)) = across {
            let misfit = error(&across, end)?;
            [misfit / share, misfit]
        } else {
            let most = nodes.len().min(others.len()).saturating_sub(1);
            let apart = least(most, end, &|count| {
                difference(&predicted(&nodes, count), &predicted(&others, count))
            })?;
            [apart, misfit.min(other_misfit)]
        };
        total.jump += legs * end.step * apart;
        total.node += legs * 0.5 * (h + other_h) * shifted;
    }
    Ok(total)
}

/// The node that two stretches share against what as many nodes of both predict, and
/// the least part of a jump beside it that this shows. `nodes` and `others` lead away
/// from it, the second ones in steps `ratio` times as long. `None` with too few nodes,
/// and where the nodes of one side hardly count.
fn misfit_across(nodes: &[&[f64]], others: &[&[f64]], ratio: f64) -> Option<(Vec<f64>, f64)> {
    let count = nodes.len().min(others.len()).saturating_sub(1);
    let count = count.min(MOST_NODES_ACROSS);
    if count < 2 {
        return None;
    }
    let places = |step: f64| (1..=count).map(move |at| step * at as f64);
    let places: Vec<f64> = places(1.0).chain(places(-ratio)).collect();
    let weights: Vec<f64> = extrapolation_weights(&places).collect();
    let share: f64 = weights[..count].iter().sum();
    let share = share.min(1.0 - share);
    if share < LEAST_SHARE {
        return None;
    }
    let mut misfit = nodes[0].to_vec();
    let both = nodes[1..=count].iter().chain(&others[1..=count]);
    for (weight, node) in weights.iter().zip(both) {
        for (sum, value) in misfit.iter_mut().zip(*node) {
            *sum -= weight * value;
        }
    }
    Some((misfit, share))
}

/// Most nodes on each side in [`misfit_across`]. They amplify noise less than two
/// from one side do.
const MOST_NODES_ACROSS: usize = 5;
/// Least share of one side in the weights that still shows its jumps.
const LEAST_SHARE: f64 = 0.25;

/// `nodes` as a `reflection` turns them.
fn turned_nodes(nodes: &[&[f64]], reflection: &[f64]) -> Result<Vec<Vec<f64>>, SiError> {
    let turned = |node: &&[f64]| {
        let mut turned = vec![0.0; node.len()];
        add_turned(&mut turned, node, reflection, node.len().isqrt())?;
        Ok(turned)
    };
    nodes.iter().map(turned).collect()
}

/// Most nodes inside a stretch that predict the curvature at its end. With six of
/// them the prediction itself is off by more than a strict tolerance on a kink.
const MOST_NODES_TO_AN_END: usize = 10;

fn symmetric(a: &[f64], dim: usize) -> Vec<f64> {
    (0..dim * dim)
        .map(|at| 0.5 * (a[at] + a[at % dim * dim + at / dim]))
        .collect()
}

/// Most nodes on one side of an interval that predict the curvature in it.
const MOST_SIDE_NODES: usize = 8;
/// Fewest of them that show a jump beside a smooth change.
const FEWEST_SIDE_NODES: usize = 3;
/// The two sides of a jump disagree by this many times their own
/// [`roughness`]. Next to the interval of the jump, one side holds nodes of
/// both and is itself rough by half of the disagreement or more.
const JUMP_OVER_ROUGHNESS: f64 = 4.0;
/// A jump that costs less than this part of the tolerance is left alone, and
/// its place is found to a hundredth of that.
const JUMP_SHARE: f64 = 0.05;
/// Longest smear on one side of a jump, as a part of the interval between two
/// nodes. A wider change is none that the grid can be divided at.
const MOST_SMEAR: f64 = 0.125;
/// Halvings of the interval that find the place of a jump. More than these leave no
/// number between its two ends.
const MOST_HALVINGS: usize = 50;
/// A reading is on neither course where it is off both by more than this many times
/// what the noise does to their distance.
const OFF_BY_NOISE: f64 = 4.0;
/// Two courses cross at a corner where they are apart by more than this part of the
/// same. On a coarse grid a corner itself passes for so much noise.
const APART_BY_NOISE: f64 = 0.25;
/// Halvings of the distance beside a corner at which its smear is looked for.
const MOST_SMEAR_HALVINGS: i32 = 8;
/// Distances from the crossing of the two courses at which a corner is
/// confirmed, in parts of the two steps around it.
const BESIDE_A_CORNER: [f64; 2] = [1.0 / 32.0, 0.25];
/// The curvature is as close to the course of its side there, in parts of the
/// change of their distance over the two steps.
const OFF_A_CORNER: f64 = 0.02;
/// A corner is no further from the middle of two steps, in parts of both. A
/// quarter would do if the crossing had no error.
const CLOSE_TO_THE_MIDDLE: f64 = 0.3;
/// Steps to the crossing of two courses, which are close to straight there.
const CROSSING_ROUNDS: usize = 5;
/// Beyond the smear the curvature is as close to that of its side, in jumps.
const LEFT_THE_SMEAR: f64 = 0.3;
/// Panels of the node sum over a jump that force differences smear out.
const SMEAR_PANELS: usize = 32;
/// Beyond this many places to look at, the surface is rough and not piecewise
/// smooth.
const MOST_JUMPS: usize = 64;
/// More places than this that look like a jump and are none come from noise of
/// the products.
const MOST_MISSES: usize = 8;

/// Where the products carry noise, the two sides of a jump disagree by this
/// many times what the noise does to their difference. Among the entries at all
/// the nodes of an orbit the noise alone reaches four to five times.
const JUMP_OVER_NOISE: f64 = 8.0;
/// Orders of the differences that the noise of the nodes is read from.
const NOISE_ORDERS: std::ops::RangeInclusive<usize> = 3..=7;
/// The median size of a normal deviate.
const NORMAL_MEDIAN: f64 = 0.674_489_750_196_081_7;

/// Weights of `count` equally spaced nodes in the value at `ahead` steps past
/// the first one, away from the others.
fn extrapolating(count: usize, ahead: f64) -> impl Iterator<Item = f64> {
    (0..count).map(move |i| {
        (0..count)
            .filter(|j| *j != i)
            .map(|j| (ahead + j as f64) / (j as f64 - i as f64))
            .product()
    })
}

/// The value at `ahead` steps past the first of equally spaced `nodes`, which
/// lead away from it.
fn extrapolate(nodes: &[&[f64]], ahead: f64) -> Vec<f64> {
    let mut out = vec![0.0; nodes[0].len()];
    for (weight, node) in extrapolating(nodes.len(), ahead).zip(nodes) {
        for (sum, value) in out.iter_mut().zip(*node) {
            *sum += weight * value;
        }
    }
    out
}

/// The larger one of the two highest differences but one of `nodes`. The
/// highest one can vanish by chance.
fn roughness(nodes: &[&[f64]]) -> Vec<f64> {
    let last = nodes.len() - 1;
    let pairs = highest_difference(&nodes[..last])
        .into_iter()
        .zip(highest_difference(&nodes[1..]));
    pairs.map(|(a, b)| a.abs().max(b.abs())).collect()
}

fn highest_difference(nodes: &[&[f64]]) -> Vec<f64> {
    let order = nodes.len() - 1;
    let mut out = vec![0.0; nodes[0].len()];
    let mut binomial = 1.0;
    for (i, node) in nodes.iter().enumerate() {
        for (sum, value) in out.iter_mut().zip(*node) {
            *sum += binomial * value;
        }
        binomial *= -((order - i) as f64) / (i + 1) as f64;
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn norm(a: &[f64]) -> f64 {
    a.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// Nodes at one spacing, in the order of time, with what a periodic orbit
/// shows beyond them.
struct NodeRow<'r> {
    start: f64,
    spacing: f64,
    values: Vec<&'r [f64]>,
    /// The curvature is even about the first and the last node.
    even: bool,
    /// Noise in each entry of the values, empty where the products have none.
    noise: Vec<f64>,
    /// What [`NodeRow::scatter`] reads from the values, whether it is noise or not.
    scatter: Vec<f64>,
}

impl NodeRow<'_> {
    /// The noise of every entry from the differences along the row. A smooth
    /// course leaves the high ones, and a jump is in few of them, so the median
    /// of one order holds neither. The least of the orders has the least of both.
    /// Infinite in a row that is too short to tell.
    fn scatter(&self) -> Vec<f64> {
        let size = self.values[0].len();
        let mut noise = vec![f64::INFINITY; size];
        for order in NOISE_ORDERS {
            // A jump and its mirror image are then in less than half of them.
            if self.values.len() < 5 * (order + 1) {
                break;
            }
            let differences: Vec<Vec<f64>> = self
                .values
                .windows(order + 1)
                .map(highest_difference)
                .collect();
            // The squares of the binomial coefficients add up to the middle one
            // of twice the order.
            let gain: f64 = (1..=order)
                .map(|i| (order + i) as f64 / i as f64)
                .product::<f64>()
                .sqrt();
            for (entry, least) in noise.iter_mut().enumerate() {
                let mut sizes: Vec<f64> = differences.iter().map(|d| d[entry].abs()).collect();
                sizes.sort_by(f64::total_cmp);
                *least = least.min(sizes[sizes.len() / 2] / (NORMAL_MEDIAN * gain));
            }
        }
        noise
    }

    fn node(&self, at: isize) -> Option<&[f64]> {
        let last = self.values.len() as isize - 1;
        let inside = (0..=last).contains(&at);
        let at = match at {
            _ if inside => at,
            _ if !self.even => return None,
            _ if at < 0 => -at,
            _ => 2 * last - at,
        };
        self.values.get(usize::try_from(at).ok()?).copied()
    }

    /// The nodes on both sides of the two steps behind node `at`, if they show a
    /// corner there, and the change of their distance over the two steps.
    fn sides_of_a_corner(&self, at: usize) -> Option<(Sides<'_>, Vec<f64>)> {
        let at = at as isize;
        (FEWEST_SIDE_NODES..=MOST_SIDE_NODES)
            .rev()
            .find_map(|count| {
                let nodes = |from: isize, way: isize| -> Option<Vec<_>> {
                    let count = count as isize;
                    (0..count).map(|i| self.node(from + way * i)).collect()
                };
                let (left, right) = (nodes(at, -1)?, nodes(at + 2, 1)?);
                let apart =
                    |t: f64| difference(&extrapolate(&right, 2.0 - t), &extrapolate(&left, t));
                let turn = difference(&apart(2.0), &apart(0.0));
                let rough = roughness(&left).into_iter().zip(roughness(&right));
                let entries: Vec<bool> = turn
                    .iter()
                    .zip(rough)
                    .map(|(turn, (a, b))| turn.abs() > JUMP_OVER_ROUGHNESS * (a + b))
                    .collect();
                let sides = Sides {
                    span: 2.0,
                    left,
                    right,
                    scatter: self.scatter_of(&entries),
                    entries,
                };
                let turn = sides.only(turn);
                sides.entries.contains(&true).then_some((sides, turn))
            })
    }

    /// The nodes on both sides of the interval that reaches from node `at` over
    /// `span` steps, if they show a jump in it. A jump of one mode can be small
    /// beside the smooth change of another, so every entry of the curvature is
    /// judged by itself.
    fn sides_of_a_jump(&self, at: usize, span: usize) -> Option<Sides<'_>> {
        let at = at as isize;
        (FEWEST_SIDE_NODES..=MOST_SIDE_NODES)
            .rev()
            .find_map(|count| {
                let count = count as isize;
                let left: Option<Vec<_>> = (0..count).map(|i| self.node(at - i)).collect();
                let right: Option<Vec<_>> = (0..count)
                    .map(|i| self.node(at + span as isize + i))
                    .collect();
                let (left, right) = (left?, right?);
                let middle = 0.5 * span as f64;
                let apart = difference(&extrapolate(&right, middle), &extrapolate(&left, middle));
                let rough = roughness(&left).into_iter().zip(roughness(&right));
                let squares = extrapolating(left.len(), middle).map(|weight| weight * weight);
                let of_noise = JUMP_OVER_NOISE * (2.0 * squares.sum::<f64>()).sqrt();
                let noise = self.noise.iter().chain(std::iter::repeat(&0.0));
                let entries: Vec<bool> = apart
                    .iter()
                    .zip(rough)
                    .zip(noise)
                    .map(|((step, (a, b)), noise)| {
                        step.abs() > (JUMP_OVER_ROUGHNESS * (a + b)).max(of_noise * noise)
                    })
                    .collect();
                entries.contains(&true).then_some(Sides {
                    span: span as f64,
                    left,
                    right,
                    scatter: self.scatter_of(&entries),
                    entries,
                })
            })
    }

    fn scatter_of(&self, entries: &[bool]) -> f64 {
        let scatter = self.scatter.iter().zip(entries);
        let squares = scatter.map(|(noise, shows)| if *shows { noise * noise } else { 0.0 });
        squares.sum::<f64>().sqrt()
    }

    /// The span and the first node of every interval that a jump can lie in.
    /// Force differences give a node very close to a jump a value between its
    /// two sides. The jump then shows across that node.
    fn intervals(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let count = self.values.len();
        [1, 2]
            .into_iter()
            .flat_map(move |span| (0..count.saturating_sub(span)).map(move |at| (span, at)))
    }

    /// The sides of a jump that matters at `tol`, and what it costs for each
    /// step that it is off.
    fn jump_beyond(
        &self,
        at: usize,
        span: usize,
        response: &Response,
        tol: f64,
    ) -> Result<Option<(Sides<'_>, f64)>, SiError> {
        let Some(sides) = self.sides_of_a_jump(at, span) else {
            return Ok(None);
        };
        // Half a step of the finest level is the largest shift of a node sum.
        let step = difference(&sides.predicted(1, 0.5), &sides.predicted(0, 0.5));
        let whole = JUMP_MARGIN * self.spacing * response.of(&step)?;
        Ok((0.5 * whole > JUMP_SHARE * tol).then_some((sides, whole)))
    }
}

/// The nodes next to an interval, the nearest ones first.
struct Sides<'r> {
    /// Steps of the nodes in the interval.
    span: f64,
    left: Vec<&'r [f64]>,
    right: Vec<&'r [f64]>,
    /// The entries of the curvature that show a jump.
    entries: Vec<bool>,
    /// Noise of these entries at one node, as far as the row shows it.
    scatter: f64,
}

impl Sides<'_> {
    /// The curvature at `t` of the interval as each side predicts it.
    fn predicted(&self, side: usize, t: f64) -> Vec<f64> {
        self.only(match side {
            0 => extrapolate(&self.left, self.span * t),
            _ => extrapolate(&self.right, self.span * (1.0 - t)),
        })
    }

    /// The second course less the first one.
    fn apart(&self, t: f64) -> Vec<f64> {
        difference(&self.predicted(1, t), &self.predicted(0, t))
    }

    /// What noise does to the distance of a reading at `t` from the two courses.
    fn blur(&self, t: f64) -> f64 {
        let weights = extrapolating(self.left.len(), self.span * t)
            .chain(extrapolating(self.right.len(), self.span * (1.0 - t)));
        let squares: f64 = weights.map(|weight| weight * weight).sum();
        self.scatter * (1.0 + squares).sqrt()
    }

    /// Where the two courses are closest in the interval, by Gauss and Newton, and
    /// the slope of their distance there.
    fn crossing(&self) -> (f64, Vec<f64>) {
        const STEP: f64 = 1.0e-3;
        let slope = |t: f64| -> Vec<f64> {
            let change = difference(&self.apart(t + STEP), &self.apart(t - STEP));
            change.iter().map(|value| value / (2.0 * STEP)).collect()
        };
        let mut place = 0.5;
        for _ in 0..CROSSING_ROUNDS {
            let slope = slope(place);
            let along = crate::bend::dot(&self.apart(place), &slope);
            let step = along / crate::bend::dot(&slope, &slope);
            if !step.is_finite() {
                break;
            }
            place = (place - step).clamp(0.0, 1.0);
        }
        (place, slope(place))
    }

    fn only(&self, mut value: Vec<f64>) -> Vec<f64> {
        for (value, _) in value
            .iter_mut()
            .zip(&self.entries)
            .filter(|(_, jumps)| !**jumps)
        {
            *value = 0.0;
        }
        value
    }
}

impl<X, P> Propagator<'_, '_, X, P>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    /// Whether the curvature has a corner that explains a defect of `least` in
    /// the node sums of the newest `level`. The caller finds its place, and no
    /// finer grid shows more than that.
    ///
    /// The courses of the two sides cross at a corner, with different slopes. A
    /// jump beside the crossing would leave the readings around it on the course
    /// of the other side.
    fn has_a_corner(
        &mut self,
        record: Option<&CurvatureRecord>,
        response: &Response,
        level: &TableLevel,
        least: f64,
    ) -> Result<bool, SiError> {
        let Some(stretches) = record.and_then(|record| record.nodes.as_ref()) else {
            return Ok(false);
        };
        let mirrored = self.mirrored_nodes(stretches)?;
        let rows = self.node_rows(stretches, &mirrored, false);
        let mut sharpest = None;
        let mut largest = 0.0;
        for row in &rows {
            for at in 0..row.values.len().saturating_sub(2) {
                let Some((sides, turn)) = row.sides_of_a_corner(at) else {
                    continue;
                };
                // Every corner is in the middle half of one of these intervals. A
                // node on the wrong side of a corner or of a jump next to the
                // interval turns its course so that both cross close to an end.
                let (place, _) = sides.crossing();
                if (place - 0.5).abs() > CLOSE_TO_THE_MIDDLE {
                    continue;
                }
                // The shift of a node sum by a change `s` of the slope is at most
                // `s h² / 8`, and `turn` is `2 h s`.
                let shift = row.spacing / 16.0 * response.of(&turn)?;
                if shift > largest {
                    largest = shift;
                    sharpest = Some((
                        row.start + row.spacing * at as f64,
                        row.spacing,
                        sides,
                        place,
                    ));
                }
            }
        }
        let Some((from, spacing, sides, place)) = sharpest else {
            return Ok(false);
        };
        if JUMP_MARGIN * level.lebesgue * largest < least {
            return Ok(false);
        }
        let turn = difference(&sides.apart(1.0), &sides.apart(0.0));
        let mut off = norm(&sides.apart(place));
        for (side, way) in [(0, -1.0), (1, 1.0)] {
            for beside in BESIDE_A_CORNER {
                let t = place + way * beside;
                let value = sides.only(self.curvature_at(from + 2.0 * spacing * t)?);
                off = off.max(norm(&difference(&value, &sides.predicted(side, t))));
            }
        }
        Ok(off <= OFF_A_CORNER * norm(&turn))
    }

    /// The jumps of the curvature between the recorded nodes that matter at
    /// `tol`, in the order of time.
    ///
    /// The curvature between two nodes is predicted from the nodes on either
    /// side of them. Where the two predictions disagree by more than each side
    /// varies, the surface is read inside the interval.
    fn find_jumps(
        &mut self,
        record: Option<&CurvatureRecord>,
        sums: &[Vec<f64>],
        known: &[Jump],
        tol: f64,
    ) -> Result<Vec<Jump>, SiError> {
        let half = 0.5 * self.problem.beta;
        // The legs then meet at a jump that the grid already has.
        let parted = known.iter().any(|jump| jump.at == self.problem.tau_star);
        let Some(stretches) = record.and_then(|record| record.nodes.as_ref()) else {
            return Ok(Vec::new());
        };
        let reflection = self.quarter_reflection;
        let Some(response) = Response::to(sums, record, Grid::Uniform, reflection, self.problem)?
        else {
            return Ok(Vec::new());
        };
        let mirrored = self.mirrored_nodes(stretches)?;
        let rows = self.node_rows(stretches, &mirrored, parted);
        let mut jumps = Vec::new();
        let (mut looked, mut misses) = (0, 0);
        'rows: for row in &rows {
            let steps = row.values.len() - 1;
            let mut found = vec![false; steps];
            for (span, at) in row.intervals() {
                let from = row.start + row.spacing * at as f64;
                if self.quarter_reflection.is_some() && from >= self.problem.tau_star {
                    continue;
                }
                if found[at..at + span].contains(&true) {
                    continue;
                }
                let Some((sides, whole)) = row.jump_beyond(at, span, &response, tol)? else {
                    continue;
                };
                looked += 1;
                if looked > MOST_JUMPS {
                    return Ok(Vec::new());
                }
                if misses > MOST_MISSES {
                    break 'rows;
                }
                let length = row.spacing * sides.span;
                let whole = whole * sides.span;
                // Noise can show one at a turning point, where the grid has
                // nothing to divide.
                let jump = self
                    .locate_jump(from, length, &sides, &response, whole, tol)?
                    .filter(|jump| jump.is_inside(half));
                found[at..at + span].fill(jump.is_some());
                misses += usize::from(jump.is_none());
                // The mirrored half repeats the jumps of the other one.
                jumps.extend(jump.filter(|jump| {
                    self.quarter_reflection.is_none() || jump.at <= self.problem.tau_star
                }));
            }
        }
        jumps.sort_by(|a, b| a.at.total_cmp(&b.at));
        Ok(jumps)
    }

    /// Whether some interval between the recorded nodes looks like a jump that
    /// matters at `tol`. This takes no products, and [`Self::find_jumps`] can
    /// still find the surface smooth there.
    fn jump_shows(
        &mut self,
        record: Option<&CurvatureRecord>,
        sums: &[Vec<f64>],
        known: &[Jump],
        tol: f64,
    ) -> Result<bool, SiError> {
        let parted = known.iter().any(|jump| jump.at == self.problem.tau_star);
        let Some(stretches) = record.and_then(|record| record.nodes.as_ref()) else {
            return Ok(false);
        };
        let reflection = self.quarter_reflection;
        let Some(response) = Response::to(sums, record, Grid::Uniform, reflection, self.problem)?
        else {
            return Ok(false);
        };
        let mirrored = self.mirrored_nodes(stretches)?;
        for row in &self.node_rows(stretches, &mirrored, parted) {
            for (span, at) in row.intervals() {
                if row.jump_beyond(at, span, &response, tol)?.is_some() {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// The nodes of the half that a reflection repeats, in the order of time.
    fn mirrored_nodes(&self, stretches: &[StretchNodes]) -> Result<Vec<Vec<f64>>, SiError> {
        let (Some(reflection), [forward]) = (self.quarter_reflection, stretches) else {
            return Ok(Vec::new());
        };
        let dim = self.problem.dim;
        let inner = forward.values.iter().rev().skip(1);
        inner
            .map(|value| {
                let mut out = vec![0.0; dim * dim];
                add_turned(&mut out, value, reflection, dim)?;
                Ok(out)
            })
            .collect()
    }

    /// The recorded nodes as rows of equal spacing, with their noise.
    fn node_rows<'r>(
        &mut self,
        stretches: &'r [StretchNodes],
        mirrored: &'r [Vec<f64>],
        parted: bool,
    ) -> Vec<NodeRow<'r>> {
        let values = |stretch: &'_ StretchNodes| stretch.values.len();
        let mut rows: Vec<NodeRow<'_>> = Vec::with_capacity(stretches.len());
        if let [forward, backward] = stretches {
            if forward.stretch.h == -backward.stretch.h
                && self.quarter_reflection.is_none()
                && !parted
            {
                let ahead = forward.values.iter();
                let behind = backward.values.iter().rev().skip(1);
                rows.push(NodeRow {
                    start: 0.0,
                    spacing: forward.stretch.h,
                    values: ahead.chain(behind).map(Vec::as_slice).collect(),
                    even: true,
                    noise: Vec::new(),
                    scatter: Vec::new(),
                });
            }
        }
        if let ([forward], false) = (stretches, mirrored.is_empty() || parted) {
            rows.push(NodeRow {
                start: 0.0,
                spacing: forward.stretch.h,
                values: forward
                    .values
                    .iter()
                    .chain(mirrored)
                    .map(Vec::as_slice)
                    .collect(),
                even: true,
                noise: Vec::new(),
                scatter: Vec::new(),
            });
        }
        if rows.is_empty() {
            for nodes in stretches.iter().filter(|nodes| values(nodes) > 1) {
                let Stretch {
                    start, h, steps, ..
                } = nodes.stretch;
                let mut values: Vec<&[f64]> = nodes.values.iter().map(Vec::as_slice).collect();
                if h < 0.0 {
                    values.reverse();
                }
                rows.push(NodeRow {
                    start: start.min(start + h * steps as f64),
                    spacing: h.abs(),
                    values,
                    even: false,
                    noise: Vec::new(),
                    scatter: Vec::new(),
                });
            }
        }
        let noisy = self.pes.redraw_noise(1);
        for row in &mut rows {
            row.scatter = row.scatter();
            if noisy && row.scatter.iter().all(|noise| noise.is_finite()) {
                row.noise.clone_from(&row.scatter);
            }
        }
        rows
    }

    /// [`Self::find_jumps`] on a finer grid than the newest `level` has, where it
    /// found none. Further levels cost more, and the weights of the extrapolation
    /// grow with them. `known` holds the curvature at the nodes of that level.
    fn jumps_between(
        &mut self,
        level: &TableLevel,
        mut known: HashMap<i64, Vec<f64>>,
        sums: &[Vec<f64>],
        jumps: &[Jump],
        tol: f64,
    ) -> Result<Vec<Jump>, SiError> {
        for finer in FINER_COURSE {
            let legs = level.legs.refined(finer);
            self.expect_level(&legs)?;
            let record = self.curvature_along_axes(&legs, &mut known)?;
            // The jump moves the sums of `level` by its own, longer step, and the
            // extrapolation magnifies that.
            let least = tol / (finer as f64 * level.lebesgue.max(1.0));
            let found = self.find_jumps(Some(&record), sums, jumps, least)?;
            if !found.is_empty() {
                return Ok(found);
            }
        }
        Ok(Vec::new())
    }

    /// Whether the curvature goes from one course to the other where the two cross,
    /// without a jump larger than `least`. A corner in the interval or next to it
    /// does this, and a few readings tell it from a jump. They say nothing about the
    /// place of a jump: so close to the crossing, noise is enough to swap the courses.
    fn only_crosses(
        &mut self,
        from: f64,
        h: f64,
        sides: &Sides<'_>,
        response: &Response,
        least: f64,
    ) -> Result<bool, SiError> {
        let (place, slope) = sides.crossing();
        let apart = sides.apart(place);
        let missed = response.of(&apart)?;
        let far = BESIDE_A_CORNER[0];
        let near = least.max(2.0 * missed) / response.of(&slope)?;
        // Noise puts readings on the sides of a corner that is not there.
        let hidden = far * norm(&slope) <= APART_BY_NOISE * sides.blur(place);
        if near.is_nan() || near >= far || hidden {
            return Ok(false);
        }
        let mut step = apart.clone();
        for off in [far, near] {
            step.clone_from(&apart);
            for (side, way) in [(0, -1.0), (1, 1.0)] {
                let t = (place + way * off).clamp(0.0, 1.0);
                let value = sides.only(self.curvature_at(from + h * t)?);
                let own = difference(&value, &sides.predicted(side, t));
                let on_its_own =
                    norm(&own) <= norm(&difference(&value, &sides.predicted(1 - side, t)));
                if !on_its_own {
                    return Ok(false);
                }
                for (step, own) in step.iter_mut().zip(own) {
                    *step += way * own;
                }
            }
        }
        // The courses miss each other by their error. A jump would be as large.
        Ok(missed <= 0.5 * least || norm(&step) <= 0.5 * norm(&apart))
    }

    /// Place of the jump in the interval of length `h` behind `from`, whose
    /// `sides` predict different curvatures in it. A misplaced jump costs
    /// `whole` times the part of `h` by which it is off. `None` where the
    /// surface turns out to be smooth.
    fn locate_jump(
        &mut self,
        from: f64,
        h: f64,
        sides: &Sides<'_>,
        response: &Response,
        whole: f64,
        tol: f64,
    ) -> Result<Option<Jump>, SiError> {
        let close = 0.01 * JUMP_SHARE * tol;
        let (mut low, mut high) = (0.0_f64, 1.0_f64);
        let mut between = 0;
        let least = JUMP_SHARE * tol / (0.5 * JUMP_MARGIN * h);
        if self.only_crosses(from, h, sides, response, least)? {
            return Ok(None);
        }
        for _ in 0..MOST_HALVINGS {
            if whole * (high - low) <= close {
                break;
            }
            let middle = 0.5 * (low + high);
            let value = sides.only(self.curvature_at(from + h * middle)?);
            let off = |side| norm(&difference(&value, &sides.predicted(side, middle)));
            // Two readings further apart than a smear is wide are not both in one.
            let nearest = off(0).min(off(1));
            let smeared = LEFT_THE_SMEAR * norm(&sides.apart(middle));
            between += usize::from(nearest > smeared.max(OFF_BY_NOISE * sides.blur(middle)));
            if between == 2 && high - low >= 2.0 * MOST_SMEAR {
                return Ok(None);
            }
            if off(0) < off(1) {
                low = middle;
            } else {
                high = middle;
            }
        }
        // A product from a difference of forces is smeared around the jump, by
        // the same length on both sides. The surface is read beyond that.
        let place = 0.5 * (low + high);
        // A bend at the same place parts the two courses everywhere else.
        let jump = sides.apart(place);
        if response.of(&jump)? <= least {
            return Ok(None);
        }
        let step = norm(&jump);
        let mut error = close;
        let mut beside = [(0.0, Vec::new()), (0.0, Vec::new())];
        let mut outside = 0.0;
        for (side, found) in beside.iter_mut().enumerate() {
            let way = if side == 0 { -1.0 } else { 1.0 };
            let mut left_the_smear = false;
            // Where the curvature is on neither side out there, the many steps
            // from the place outwards find nothing.
            for out in [MOST_SMEAR, 2.0 * MOST_SMEAR] {
                let there = place + way * out;
                let value = sides.only(self.curvature_at(from + h * there)?);
                let off = norm(&difference(&value, &sides.predicted(side, there)));
                left_the_smear = off < LEFT_THE_SMEAR * step;
                if left_the_smear {
                    break;
                }
            }
            if !left_the_smear {
                return Ok(None);
            }
            let mut away = high - low;
            let mut value = sides.only(self.curvature_at(from + h * (place + way * away))?);
            let mut ended = false;
            // As many doublings lead back over the whole interval.
            for _ in 0..MOST_HALVINGS {
                let further = place + 2.0 * way * away;
                let next = sides.only(self.curvature_at(from + h * further)?);
                let smooth = difference(
                    &sides.predicted(side, further),
                    &sides.predicted(side, place + way * away),
                );
                // Halfway through a smear the curvature is level, too.
                let left_it = norm(&difference(&next, &sides.predicted(side, further)))
                    < LEFT_THE_SMEAR * step;
                let level = norm(&difference(&next, &value)) <= 2.0 * norm(&smooth) + 1e-3 * step;
                ended = left_it && level;
                if ended {
                    outside += norm(&difference(&next, &value));
                    break;
                }
                away *= 2.0;
                value = next;
                if away > MOST_SMEAR {
                    break;
                }
            }
            if !ended {
                return Ok(None);
            }
            let there = place + way * away;
            let moved = difference(&sides.predicted(side, place), &sides.predicted(side, there));
            error += JUMP_MARGIN * h * response.of(&moved)?;
            *found = (there, value);
        }
        let [(before, left), (after, right)] = beside;
        // A smooth curvature changes as much beside the place as across it. The
        // interval next to a jump sees it at its end, but not as large as it is.
        let across = difference(&right, &left);
        if norm(&difference(&across, &jump)) > 0.5 * step || norm(&across) < 4.0 * outside {
            return Ok(None);
        }
        let mut place = place;
        let width = after - before;
        if width <= 8.0 * (high - low) {
            error += whole * width;
        } else {
            // The determinant depends in first order on the integral of the
            // curvature, so the jump goes where it keeps the integral over the
            // smear.
            let mut mean = vec![0.0; jump.len()];
            for i in 0..=SMEAR_PANELS {
                let t = before + width * i as f64 / SMEAR_PANELS as f64;
                let weight = if i == 0 || i == SMEAR_PANELS {
                    0.5
                } else {
                    1.0
                };
                let value = sides.only(self.curvature_at(from + h * t)?);
                for (sum, above) in mean
                    .iter_mut()
                    .zip(difference(&value, &sides.predicted(0, t)))
                {
                    *sum += weight / SMEAR_PANELS as f64 * above;
                }
            }
            let along: f64 = mean.iter().zip(&jump).map(|(a, b)| a * b).sum();
            let behind = (along / norm(&jump).powi(2)).clamp(0.0, 1.0);
            place = after - width * behind;
            let rest: Vec<f64> = mean
                .iter()
                .zip(&jump)
                .map(|(a, b)| a - behind * b)
                .collect();
            error += whole * width / SMEAR_PANELS as f64
                + JUMP_MARGIN * h * width * response.of(&rest)?;
        }
        let [before, after] = [before, after].map(|t| from + h * t);
        let mut at = from + h * place;
        // The match divides the half period already.
        let offset = whole * (at - self.problem.tau_star).abs() / h;
        if offset <= 2.0 * close {
            at = self.problem.tau_star;
            error += offset;
        }
        Ok(Some(Jump {
            at,
            before,
            after,
            clear: 0.0,
            error,
            most: 0.5 * whole,
        }))
    }

    /// The curvature at `tau`, also beyond a turning point, where the orbit runs
    /// back as it came.
    fn curvature_at(&mut self, tau: f64) -> Result<Vec<f64>, SiError> {
        let half = 0.5 * self.problem.beta;
        let tau = tau.abs();
        let tau = if tau > half { 2.0 * half - tau } else { tau };
        let x = (self.problem.orbit_at)(tau)?;
        Ok(self.curvature_matrix(&x)?.matrix)
    }

    /// The sum of the curvatures at the times of `readings` with their weights.
    fn curvature_from(&mut self, readings: &[(f64, f64)]) -> Result<Vec<f64>, SiError> {
        let mut total = vec![0.0; self.problem.dim * self.problem.dim];
        for (tau, weight) in readings {
            for (sum, value) in total.iter_mut().zip(self.curvature_at(*tau)?) {
                *sum += weight * value;
            }
        }
        Ok(total)
    }

    /// A smeared corner at the match, with the times beside it from which the
    /// curvature is continued. `None` where the node itself gives the same.
    ///
    /// A product from a difference of forces takes the mean over its step. At a
    /// corner this shifts one node by the same amount on every grid, so its part
    /// of the node sums falls as `h` and not as `h²`. Outside the step both sides
    /// are smooth, and a polynomial from there gets better with every halving of
    /// the distance until its first reading enters the smear.
    fn smeared_corner(
        &mut self,
        legs: &Legs,
        response: &Response,
        tol: f64,
    ) -> Result<Option<Jump>, SiError> {
        let (Some(left), Some(right)) = (legs.forward.last(), legs.backward.last()) else {
            return Ok(None);
        };
        let at = self.problem.tau_star;
        // Each leg gives the node half of its own step.
        let halves = [left, right].map(|leg| 0.5 * leg.h.abs());
        let step = 2.0 * halves[0].min(halves[1]);
        // No reading is beyond a turning point or in the smear of a jump at the
        // other end, next to which the stretch is read first.
        let room = [left, right].map(|leg| (at - leg.ends[0]).abs());
        let widest = room[0].min(room[1]) / NEXT_ORDER.len() as f64;
        let least = JUMP_SHARE * tol;
        let mut best = (0.0, f64::INFINITY);
        for halving in 0..MOST_SMEAR_HALVINGS {
            let clear = step.min(widest) * 0.5_f64.powi(halving);
            let error = self.error_beside(at, clear, halves, response)?;
            if error > best.1 / LEAST_FALL {
                break;
            }
            best = (clear, error);
            if error <= least {
                break;
            }
        }
        let (clear, error) = best;
        let at_node = self.curvature_at(at)?;
        let mut shift = 0.0;
        for (way, length) in [-clear, clear].into_iter().zip(halves) {
            let beside = self.curvature_from(&continued(at + way, way, 1.0))?;
            shift += length * response.of(&difference(&beside, &at_node))?;
        }
        let seen = JUMP_MARGIN * shift > least.max(LEAST_FALL * error);
        Ok(seen.then_some(Jump {
            at,
            before: at - clear,
            after: at + clear,
            clear,
            error,
            most: 0.0,
        }))
    }

    /// Error of the ratio where the curvature over the `lengths` before and behind
    /// `at` is continued from points that begin `clear` beside it.
    fn error_beside(
        &mut self,
        at: f64,
        clear: f64,
        lengths: [f64; 2],
        response: &Response,
    ) -> Result<f64, SiError> {
        let mut total = 0.0;
        for (way, length) in [-clear, clear].into_iter().zip(lengths) {
            let points: Vec<(f64, f64)> = (1..)
                .zip(NEXT_ORDER)
                .map(|(point, weight)| (at + way * f64::from(point), weight))
                .collect();
            total += length * response.of(&self.curvature_from(&points)?)?;
        }
        // The nearest reading counts this much more in the continuation than in
        // its next order.
        let nearest = continued(0.0, 1.0, 1.0)[0].1;
        Ok(JUMP_MARGIN * nearest * total)
    }

    /// Whether the products along the propagated columns give another curvature
    /// than those along the axes. The error of a product from a difference of
    /// forces depends on its direction.
    fn directions_matter(&mut self, record: Option<&CurvatureRecord>) -> Result<bool, SiError> {
        let stretches = record.and_then(|record| record.nodes.as_ref());
        let Some(nodes) = stretches.and_then(|stretches| stretches.first()) else {
            return Ok(false);
        };
        // The columns start along the axes and have turned most at the match.
        let Some(at) = nodes.values.len().checked_sub(2).filter(|at| *at > 0) else {
            return Ok(false);
        };
        let recorded = symmetric(&nodes.values[at], self.problem.dim);
        let along_axes = self.curvature_at(nodes.stretch.node(at))?;
        let apart = norm(&difference(&recorded, &along_axes));
        Ok(apart > SAME_CURVATURE * norm(&along_axes))
    }

    /// The curvature at the nodes of `legs` from products along the axes. The
    /// levels share many of their nodes, which `known` keeps by their time.
    fn curvature_along_axes(
        &mut self,
        legs: &Legs,
        known: &mut HashMap<i64, Vec<f64>>,
    ) -> Result<CurvatureRecord, SiError> {
        let half = 0.5 * self.problem.beta;
        // The image of the first leg stands for the second one.
        let second = match self.quarter_reflection {
            Some(_) => &[][..],
            None => &legs.backward[..],
        };
        let divided = legs.forward.len() + legs.backward.len() > 2;
        let mut record = CurvatureRecord::new(self.problem.dim);
        for stretch in legs.forward.iter().chain(second) {
            if let Some(nodes) = &mut record.nodes {
                nodes.push(StretchNodes {
                    stretch: *stretch,
                    values: Vec::with_capacity(stretch.steps + 1),
                });
            }
            for n in 0..=stretch.steps {
                let end = n == 0 || n == stretch.steps;
                let tau = stretch.node(n);
                let readings = stretch.readings(n);
                let omega = if divided && end || readings.len() > 1 {
                    // Both sides of a jump may be one time to `known`.
                    self.curvature_from(&readings)?
                } else {
                    let time = key_of(tau, half);
                    match known.get(&time) {
                        Some(omega) => omega.clone(),
                        None => {
                            let omega = self.curvature_at(tau)?;
                            known.insert(time, omega.clone());
                            omega
                        }
                    }
                };
                let share = if end { 0.5 } else { 1.0 };
                record.add(share * stretch.h.abs(), omega);
            }
        }
        Ok(record)
    }
}

/// The node sums of all levels from products along the axes.
#[derive(Default)]
struct AlongAxes {
    known: HashMap<i64, Vec<f64>>,
    sums: Vec<Vec<f64>>,
    records: LevelRecords,
}

impl AlongAxes {
    /// Measure those of `levels` that are new.
    fn follow<X, P>(
        &mut self,
        prop: &mut Propagator<'_, '_, X, P>,
        levels: &[TableLevel],
    ) -> Result<(), SiError>
    where
        X: Fn(f64) -> Result<Vec<f64>, SiError>,
        P: Pes,
    {
        for level in &levels[self.sums.len()..] {
            let record = prop.curvature_along_axes(&level.legs, &mut self.known)?;
            self.sums.push(record.sum.clone());
            self.records.push(Some(record));
        }
        Ok(())
    }
}

/// Divides the grid at the jumps that were `found` as well.
fn split_at(jumps: &mut Vec<Jump>, found: &mut Vec<Jump>, half: f64) {
    jumps.append(found);
    jumps.sort_by(|a, b| a.at.total_cmp(&b.at));
    eprintln!(
        "sector determinant: the curvature jumps at {:?} of the half period, splitting the grid there",
        jumps.iter().map(|jump| jump.at / half).collect::<Vec<_>>()
    );
}

/// The time `tau` as a key, equal for the same node of two grids.
fn key_of(tau: f64, half: f64) -> i64 {
    (tau / half * (1_i64 << 46) as f64).round() as i64
}

/// The curvature at the nodes of a `record`, for the points of a finer grid.
fn known_curvature(record: Option<&CurvatureRecord>, half: f64) -> HashMap<i64, Vec<f64>> {
    (record
        .and_then(|record| record.nodes.as_ref())
        .into_iter()
        .flatten())
    .flat_map(|nodes| {
        let at =
            |(n, value): (usize, &Vec<f64>)| (key_of(nodes.stretch.node(n), half), value.clone());
        let as_read = |(n, _): &(usize, &Vec<f64>)| nodes.stretch.readings(*n).len() == 1;
        nodes.values.iter().enumerate().filter(as_read).map(at)
    })
    .collect()
}

/// Two curvatures of one geometry that differ by less than this part of it are
/// from the same products.
const SAME_CURVATURE: f64 = 1.0e-12;

/// Largest error of `ln κ` that the noise of the products may leave, one per
/// cent of the rate. It is a limit of its own: [`LN_KAPPA_CERTIFICATION_BAR`]
/// holds what a calculation can lower by itself, and only the engine can lower
/// this.
///
/// [`LN_KAPPA_CERTIFICATION_BAR`]: crate::hill::LN_KAPPA_CERTIFICATION_BAR
pub const PRODUCT_NOISE_LIMIT: f64 = 1.0e-2;

/// The same on forces whose noise has lifted the target of the orbit already. The
/// error is propagated to first order, which says nothing beyond a factor `e`.
const NOISY_FORCES_LIMIT: f64 = 1.0;
/// The same where the row would have no rate otherwise. The bar is [`NOISE_ROOM`] times the
/// noise, which is then below 1 itself.
const LAST_TRY_LIMIT: f64 = 3.0;

/// The same for one of several orbits behind a fit. The rate of H + CH4 at 300 K
/// moves by 0.005 without one of its four orbits. Without two it has only the
/// orbit of the temperature itself, and moves by 0.04.
const FITTED_NOISE_LIMIT: f64 = 1.0e-1;

/// Levels that are propagated a second time to measure the noise.
pub(crate) const NOISE_LEVELS: usize = 4;

/// Products of the second way that may fail before the noise counts as not
/// measured.
const MISSING_PRODUCTS: usize = 10;

/// How many times the scatter measured on [`NOISE_LEVELS`] levels the newest
/// gap of a table may show and still count as the same noise.
pub(crate) const SCATTER_ROOM: f64 = 3.0;

/// The same on forces whose noise the orbit search has found. Where the engine
/// gives exact products, the table of H + H2 with a noise of 9e-7 hartree/bohr
/// shows up to 7 times the measured scatter.
const NOISY_SCATTER_ROOM: f64 = 12.0;

/// Part of the last gap that is left of a gap where noise ends the convergence. Without
/// noise a quarter or less is left.
const SLOW_ON_NOISE: f64 = 0.5;

/// Draws of the noise in stored Hessians that price what every level shares.
const NOISE_DRAWS: u64 = 8;

/// The noise charged for them, in root mean squares of the draws. A Student
/// variable with eight degrees of freedom is above it once in 250 times.
pub(crate) const NOISE_ROOM: f64 = 4.0;

/// Two first draws below this part of the bar need no others. One alone can be
/// small by chance.
const NEGLIGIBLE_NOISE: f64 = 5.0e-4;

/// Grids, in panels of the newest level, whose Hessians are measured as well
/// while the noise is open ([`Pes::noise_is_open`]) and more than `tol` allows.
const FINER_COURSE: [usize; 2] = [2, 4];

/// How much less a jump of the second derivative of the curvature shifts the node
/// sums with half the step.
const HALF_STEP_GAIN: f64 = 8.0;

/// How much less the node sums must be shifted with half the step before a value
/// is taken from there. The shift falls by two at a jump, by four at a corner and
/// faster where the curvature is smoother.
const LEAST_FALL: f64 = 3.0;

/// One level of a Neville table.
#[derive(Clone)]
struct TableLevel {
    legs: Legs,
    /// `ln D_B + ln D_C` on these legs.
    value: TwoFloat,
    /// Newest diagonal extrapolant.
    extrapolant: f64,
    /// Its distance to the one before. Infinite at the first level.
    gap: f64,
    /// Lebesgue constant of the extrapolation.
    lebesgue: f64,
    roundoff: f64,
    column_bar: f64,
    conditions: [f64; 3],
}

/// The size of a single draw is exact, also where its square underflows.
fn root_mean_square<T>(draws: &[T], of: impl Fn(&T) -> f64) -> f64 {
    if let [only] = draws {
        return of(only).abs();
    }
    let squares: f64 = draws.iter().map(|draw| of(draw).powi(2)).sum();
    (squares / draws.len().max(1) as f64).sqrt()
}

/// What noise in the products does to `ln D_B + ln D_C`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProductNoise {
    /// Change that all levels share.
    pub(crate) offset: f64,
    /// Largest distance of the change of one level from that.
    pub(crate) scatter: f64,
    /// The same distance for the node sums of the curvature, as an error of
    /// the ratio. Zero where those sums were not taken.
    shift: f64,
}

impl ProductNoise {
    /// Root mean square of several measurements.
    fn mean_square(draws: &[Self]) -> Self {
        Self {
            offset: root_mean_square(draws, |draw| draw.offset),
            scatter: root_mean_square(draws, |draw| draw.scatter),
            shift: root_mean_square(draws, |draw| draw.shift),
        }
    }

    /// `shift` is what one draw moves the node sums by, as an error of the ratio.
    pub(crate) fn of(changes: &[f64], shift: f64) -> Self {
        let mean = changes.iter().sum::<f64>() / changes.len().max(1) as f64;
        Self {
            offset: mean.abs(),
            scatter: changes
                .iter()
                .fold(0.0, |most, change| (change - mean).abs().max(most)),
            shift,
        }
    }
}

/// Changes of `ln D_B + ln D_C` and of the node sums on the first levels of a
/// table.
type IndependentChanges = (Vec<f64>, Vec<Vec<f64>>);

/// What the node sums of the curvature say about each level of a table.
struct NodeSumErrors {
    /// What a jump in the node sums of the levels up to this one can do, from
    /// [`Response::of_a_jump`].
    jumps: Vec<f64>,
    /// [`curvature_defect`] at the mean curvature, as [`ProductNoise::shift`] is.
    shown: Vec<f64>,
    /// Error from the places of the jumps that the grid is divided at.
    placed: f64,
    /// [`MEAN_DEFECT_MARGIN`].
    margin: f64,
}

/// The level of a table to return where noise in the products ended its
/// convergence, as `(index, bar, truncation)`.
///
/// The extrapolants of level `k` scatter by `F_k = Λ_k σ`, and never less than
/// the rounding error. Each level is priced as in
/// [`DiagonalGaps::beside_rounding`]: with `(gap + 2F_k) q / (1 − q)` for the
/// truncation, or with the offset and `F_k` where that is larger. `Λ` grows
/// with the level and the truncation falls, so one level has the smallest bar.
///
/// The newest gap shows the scatter too, since it is at most `F_{n−1} + F_n`.
/// It raises `σ` where it needs up to `room` times the measured one, which four
/// levels leave possible with [`SCATTER_ROOM`].
///
/// A jump of the curvature that is left in the grid shifts the node sums, and
/// so does noise. The noise explains the shifts up to [`SCATTER_ROOM`] times
/// what it does to one sum. The bar still holds what a jump could do with these
/// shifts ([`Response::of_a_jump`]), in the place of `F_k` where that is smaller.
///
/// `None` unless the noise explains what the table shows: the newest gap and
/// the shifts of the node sums need no more than that, every later extrapolant
/// agrees with the one returned to within both errors, and what the gap shows
/// of the truncation above the noise meets `tol`.
fn noisy_level(
    levels: &[TableLevel],
    sums: &NodeSumErrors,
    product: ProductNoise,
    room: f64,
    tol: f64,
) -> Option<(usize, f64, f64)> {
    let explained = |level: &TableLevel, defect: f64| {
        let one = sums.margin * level.lebesgue * product.shift;
        defect <= SCATTER_ROOM * one
    };
    let [.., before, newest] = levels else {
        return None;
    };
    if !explained(newest, *sums.shown.last()?) {
        return None;
    }
    let shown = newest.gap / (before.lebesgue + newest.lebesgue);
    if !(shown <= room * product.scatter) {
        return None;
    }
    let scatter = shown.max(product.scatter);
    let noise = |level: &TableLevel| (level.lebesgue * scatter).max(level.roundoff);
    let mut best: Option<(usize, f64, f64)> = None;
    let errors = sums.jumps.iter().zip(&sums.shown);
    for (at, (level, (&jump, &shown))) in levels.iter().zip(errors).enumerate().skip(2) {
        if !explained(level, shown) {
            continue;
        }
        let twice = 2.0 * noise(level);
        let contractions: Vec<f64> = levels[1..=at]
            .windows(2)
            .rev()
            .filter(|pair| pair[0].gap > twice)
            .take(CERTIFYING_RATIOS)
            .map(|pair| pair[1].gap / pair[0].gap)
            .collect();
        let slowest = if contractions.len() < CERTIFYING_RATIOS {
            (at as f64 / (at + 1) as f64).powi(2)
        } else {
            0.0
        };
        let q = contractions.into_iter().fold(slowest, f64::max);
        if !(q < 1.0) || (level.gap > twice && level.gap * q / (1.0 - q) > tol) {
            continue;
        }
        let truncation = (level.gap + twice) * q / (1.0 - q);
        let unseen = jump + sums.placed;
        let bar = truncation.max(product.offset + noise(level).max(unseen));
        let agrees = levels[at + 1..].iter().all(|later| {
            let apart = (later.extrapolant - level.extrapolant).abs();
            apart <= truncation.max(noise(level)) + noise(later)
        });
        if agrees && best.is_none_or(|(_, least, _)| bar < least) {
            best = Some((at, bar, truncation.max(unseen)));
        }
    }
    best
}

impl<X, P> Propagator<'_, '_, X, P>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    /// Change of `ln D_B + ln D_C` and of the node sums on the first levels of
    /// a table when the products come from other evaluations. `None` for a
    /// surface that has no second way to a product, and where that way fails:
    /// the table then keeps the refusal that it has without the noise.
    ///
    /// The levels share a draw of the noise in stored Hessians, so only their
    /// changes in one draw may be compared. The shift is the root mean square,
    /// over those draws, of how far one draw moves the node sums.
    fn product_noise(
        &mut self,
        levels: &[TableLevel],
        sums: &[Vec<f64>],
        response: Option<&Response>,
    ) -> Option<ProductNoise> {
        let draws = if self.pes.redraw_noise(1) {
            NOISE_DRAWS
        } else {
            1
        };
        let mut noises = Vec::with_capacity(draws as usize);
        for draw in 1..=draws {
            self.pes.redraw_noise(draw);
            self.missing = 0;
            match self.independent_changes(levels, sums, |at| at.len() == NOISE_LEVELS) {
                Ok(Some((changes, moved))) => {
                    let shift = match response {
                        Some(response) => match self.shift_of_curvature(&moved, response) {
                            Ok(shift) => shift,
                            Err(error) => {
                                eprintln!(
                                    "sector determinant: the noise of the curvature was not measured: {error}"
                                );
                                return None;
                            }
                        },
                        None => 0.0,
                    };
                    noises.push(ProductNoise::of(&changes, shift));
                }
                Ok(None) => return None,
                Err(error) => {
                    eprintln!(
                        "sector determinant: the noise of the products was not measured: {error}"
                    );
                    return None;
                }
            }
        }
        Some(ProductNoise::mean_square(&noises))
    }

    /// The most that one of the changes `moved` of the node sums moves the
    /// curvature away from their mean.
    fn shift_of_curvature(&self, moved: &[Vec<f64>], response: &Response) -> Result<f64, SiError> {
        let moved = periodic_sums(moved, None, false, self.quarter_reflection, self.problem)?;
        let mut mean = vec![0.0; self.problem.dim.pow(2)];
        for sum in &moved {
            for (slot, value) in mean.iter_mut().zip(sum) {
                *slot += value / moved.len() as f64;
            }
        }
        let mut most = 0.0_f64;
        for sum in &moved {
            most = most.max(response.of(&difference(sum, &mean))?);
        }
        Ok(most)
    }

    /// The same change for an accepted table, extrapolated to no time step. It
    /// is for the error of a difference step, so stored Hessians are measured
    /// again. Their noise is in [`Self::shared_noise`].
    fn product_change(
        &mut self,
        levels: &[TableLevel],
        tol: f64,
    ) -> Option<Result<ProductChange, String>> {
        let small = FIRST_LEVEL_SHARE * tol;
        let mut measure = || {
            self.pes.measure_again();
            // A product from the first way would hide its part of the change.
            self.missing = MISSING_PRODUCTS;
            self.independent_changes(levels, &[], |changes| match changes {
                [first] => 0.5 * first.abs() <= small,
                _ => true,
            })
        };
        // One call of an engine can fail among thousands.
        match measure().or_else(|_| measure()) {
            Ok(Some((changes, _))) => ProductChange::of(&changes).map(Ok),
            Ok(None) => None,
            Err(error) => Some(Err(format!(
                "the second measurement of the determinant failed: {error}"
            ))),
        }
    }

    /// Bound on what the reflection does to [`SectorDet::raw`].
    ///
    /// The reflection enters the determinant only as the image of the first leg
    /// in the place of the second one. On the grid of a level the error of that
    /// is the difference from the determinant with both legs propagated. It
    /// holds the asymmetry of the path as well as that of the surface.
    ///
    /// The difference has a series in `h²` like the two determinants. A leading
    /// term `c h²` leaves `c h_j²` at the last measured level, and each step
    /// between two levels gives a value of `c`. The largest of them is charged
    /// with the square of the step length one level before, which covers what
    /// the higher terms add. The last term is the rounding `F` of both
    /// determinants.
    fn reflection_error(&mut self, levels: &[TableLevel]) -> Result<f64, SiError> {
        let Some(reflection) = self.quarter_reflection.take() else {
            return Ok(0.0);
        };
        let column_bar = self.ln_bar;
        let error = self.measure_reflection(levels);
        self.ln_bar = column_bar;
        self.quarter_reflection = Some(reflection);
        error
    }

    fn measure_reflection(&mut self, levels: &[TableLevel]) -> Result<f64, SiError> {
        let mut last: Option<(f64, f64)> = None;
        let (mut coefficient, mut remainder, mut rounding) = (0.0_f64, None, 0.0_f64);
        for level in levels.iter().take(REFLECTION_LEVELS) {
            self.expect_level(&level.legs)?;
            let odd = sector_log_det(self, &level.legs, None)?;
            let even = sector_log_det(self, &level.legs, odd.state.as_ref())?;
            let change = 0.5 * precise(odd.value + even.value - level.value);
            if !change.is_finite() {
                return Err(SiError::runtime(
                    "the error of the reflection was not finite",
                ));
            }
            let h2 = level
                .legs
                .forward
                .first()
                .map(|stretch| stretch.h * stretch.h)
                .ok_or_else(|| SiError::runtime("a reflected leg has no stretch"))?;
            if let Some((h2_before, before)) = last {
                coefficient = coefficient.max((change - before).abs() / (h2_before - h2));
                remainder = Some(coefficient * h2_before);
            }
            rounding = rounding.max(2.0 * level.roundoff);
            last = Some((h2, change));
        }
        match (last, remainder) {
            (Some((_, change)), Some(remainder)) => Ok(change.abs() + remainder + rounding),
            _ => Err(SiError::runtime(
                "the error of the reflection needs two levels of the determinant",
            )),
        }
    }

    /// Changes on the first levels, until there are `enough`, and those of the
    /// node sums `sums` of the same levels, for each draw of the noise.
    fn independent_changes(
        &mut self,
        levels: &[TableLevel],
        sums: &[Vec<f64>],
        enough: impl Fn(&[f64]) -> bool,
    ) -> Result<Option<IndependentChanges>, SiError> {
        let changes = self.measure_independent_changes(levels, sums, enough);
        if self.independent {
            self.independent = false;
            self.record = None;
            self.drop_columns(self.generation);
        }
        changes
    }

    fn measure_independent_changes(
        &mut self,
        levels: &[TableLevel],
        sums: &[Vec<f64>],
        enough: impl Fn(&[f64]) -> bool,
    ) -> Result<Option<IndependentChanges>, SiError> {
        let x = (self.problem.orbit_at)(0.0)?;
        let mut unit = vec![0.0; x.len()];
        unit[0] = 1.0;
        if self.pes.independent_product(&x, &unit)?.is_none() {
            return Ok(None);
        }
        self.products += 1;
        Ok(Some(self.changes(levels, sums, &enough)?))
    }

    /// Change of `ln D_B + ln D_C` at each of `levels` with the independent
    /// products, until there are `enough`, and of their node sums `sums` where
    /// some were taken.
    fn changes(
        &mut self,
        levels: &[TableLevel],
        sums: &[Vec<f64>],
        enough: &impl Fn(&[f64]) -> bool,
    ) -> Result<IndependentChanges, SiError> {
        self.drop_columns(self.generation);
        self.independent = true;
        let mut changes = Vec::with_capacity(NOISE_LEVELS);
        let mut moved = Vec::new();
        for (at, level) in levels.iter().enumerate() {
            let odd = sector_log_det(self, &level.legs, None)?;
            self.record = (!sums.is_empty()).then(|| CurvatureRecord::new(self.problem.dim));
            let even = sector_log_det(self, &level.legs, odd.state.as_ref())?;
            let change = precise(odd.value + even.value - level.value);
            if !change.is_finite() {
                return Err(SiError::runtime("a sector determinant was not finite"));
            }
            changes.push(change);
            moved.extend(
                self.record
                    .take()
                    .zip(sums.get(at))
                    .map(|(record, sum)| difference(&record.sum, sum)),
            );
            if enough(&changes) {
                break;
            }
        }
        Ok((changes, moved))
    }

    /// How large a defect of the node sums of the newest of `levels` noise of the
    /// products alone may leave. Shorter steps do not lower it.
    ///
    /// While the noise is open, what passes for it may be the course of the
    /// curvature. Its size is then the most that the noise can have. `sums` are
    /// the node sums as they were added up, and `periodic` those of
    /// [`periodic_sums`].
    fn defect_of_noise(
        &mut self,
        levels: &[TableLevel],
        sums: &[Vec<f64>],
        periodic: &[Vec<f64>],
        finest: Option<&CurvatureRecord>,
        measured: Option<ProductNoise>,
    ) -> Result<f64, SiError> {
        let noise = if self.pes.noise_is_open() {
            let reflection = self.quarter_reflection;
            let response = Response::to(periodic, finest, Grid::Uniform, reflection, self.problem)?;
            let at_the_mean = response.as_ref().map(Response::at_the_mean);
            self.product_noise(levels, sums, at_the_mean.as_ref())
        } else {
            measured
        };
        let (Some(noise), Some(newest)) = (noise, levels.last()) else {
            return Ok(0.0);
        };
        let room = if self.options.noisy_forces {
            NOISY_SCATTER_ROOM
        } else {
            SCATTER_ROOM
        };
        let most = room * MEAN_DEFECT_MARGIN * newest.lebesgue * noise.shift;
        eprintln!(
            "sector determinant: noise of the products may leave {most:.3e} between the nodes"
        );
        Ok(most)
    }

    /// Whether `det`, a ratio with noise in its bar, ends a table that has levels
    /// left. A jump of the curvature passes for noise until finer levels show its
    /// place. On stored Hessians they cost no products, so a wide bar waits for
    /// them, unless the forces are known to have noise.
    fn ends_early(&mut self, det: &SectorDet) -> bool {
        det.bar <= PRODUCT_NOISE_LIMIT || self.options.noisy_forces || !self.pes.redraw_noise(1)
    }

    /// The ratio from the level of a table with the smallest bar for the noise
    /// of the products, or `None` where noise does not explain the table.
    /// `noise` keeps the measurement for a table that goes on.
    ///
    /// The refusal is [`SectorRefusal::ProductNoise`] where the noise is more
    /// than [`SectorOptions::noise_limit`]. A strict determinant charges no
    /// estimate and is refused for any noise.
    fn noisy_ratio(
        &mut self,
        table: &NoisyTable<'_>,
        noise: &mut Option<Option<ProductNoise>>,
        tol: f64,
    ) -> Result<Option<SectorDet>, SiError> {
        let problem = self.problem;
        let levels = table.levels;
        // A strict determinant charges no estimate. It is refused below, once
        // the noise is known to explain the table.
        let diagnosed = levels.iter().all(|level| {
            level.roundoff.is_finite() && level.conditions.iter().all(|value| value.is_finite())
        });
        // Rounding above `tol` changes with every product and would pass for
        // their noise. The expanded form of the determinant does not have it.
        let rounded = !table.expanded && levels.iter().any(|level| level.roundoff > tol);
        if !diagnosed || rounded {
            return Ok(None);
        }
        if let Some(newest) = levels.last().filter(|_| table.last) {
            for finer in FINER_COURSE {
                if self.pes.noise_is_open() {
                    self.expect_level(&newest.legs.refined(finer))?;
                }
            }
        }
        if self.pes.noise_is_open() {
            return Ok(None);
        }
        let sums = periodic_sums(
            table.sums,
            table.records.newest.as_ref(),
            table.grid.is_divided(),
            self.quarter_reflection,
            problem,
        )?;
        let reflection = self.quarter_reflection;
        let newest = table.records.newest.as_ref();
        let response = Response::to(&sums, newest, table.grid, reflection, problem)?;
        let at_the_mean = response.as_ref().map(Response::at_the_mean);
        let of_each_level = |of: &dyn Fn(&[f64], &[Vec<f64>]) -> Result<f64, SiError>| {
            (1..=levels.len())
                .map(|count| of(&table.nodes[..count], &sums[..count]))
                .collect::<Result<Vec<f64>, SiError>>()
        };
        let of_jumps = |response: &Response| {
            of_each_level(&|nodes, sums| {
                let steps = levels.len() as f64 / sums.len() as f64;
                let of_a_jump = Response::of_a_jump;
                let inside =
                    defect_with(nodes, sums, table.grid.is_divided(), response, of_a_jump)?;
                Ok(inside + steps * response.end_jumps.error(nodes))
            })
        };
        let (jumps, shown) = match (&response, &at_the_mean) {
            (Some(response), Some(at_the_mean)) => (
                of_jumps(response)?,
                of_each_level(&|nodes, sums| {
                    curvature_defect(nodes, sums, table.grid.is_divided(), at_the_mean)
                })?,
            ),
            _ if sums.is_empty() => (vec![0.0; levels.len()], vec![0.0; levels.len()]),
            _ => return Ok(None),
        };
        let measured = match *noise {
            Some(measured) => measured,
            None => *noise.insert(self.product_noise(levels, table.sums, at_the_mean.as_ref())),
        };
        let Some(product) = measured else {
            return Ok(None);
        };
        let sums = NodeSumErrors {
            jumps,
            shown,
            placed: table.jumps.iter().map(|jump| jump.error).sum(),
            margin: MEAN_DEFECT_MARGIN,
        };
        let room = if self.options.noisy_forces {
            NOISY_SCATTER_ROOM
        } else {
            SCATTER_ROOM
        };
        let found = noisy_level(levels, &sums, product, room, tol);
        eprintln!(
            "sector determinant: the noise of the products shifts every level by {:.3e} and each by {:.3e}, {}",
            product.offset,
            product.scatter,
            found.map_or_else(
                || "which does not explain the table".to_owned(),
                |(at, bar, _)| format!("bar {bar:.3e} at level {}", at + 1)
            )
        );
        let Some((at, bar, truncation)) = found else {
            return Ok(None);
        };
        let bar = match self.shared_noise(&levels[..=at], bar)? {
            0.0 => bar,
            noise => truncation + noise,
        };
        if problem.precise {
            return Err(SiError::sector(SectorRefusal::ProductNoise {
                level: at + 1,
                bar,
                limit: tol,
            }));
        }
        within_noise_limit(at + 1, bar, self.options.noise_limit())?;
        let unstable_mode = match response.as_ref().and_then(|found| found.whole.as_deref()) {
            Some(WholeResponse { response, mode }) => {
                let most = (of_jumps(response)?[at] - sums.jumps[at]).max(0.0);
                let levels = GridLevels {
                    records: table.records,
                    grid: table.grid,
                    quarter_reflection: reflection,
                };
                let shown = mode.defect(&table.nodes[..=at], &levels, problem)?;
                shown.map_or(most, |shown| most.min(shown))
            }
            None => 0.0,
        };
        let level = &levels[at];
        let [dirichlet, neumann, kink] = level.conditions;
        let reflection_error = self.reflection_error(levels)?;
        // Redrawn noise leaves out the error of a difference step.
        let product_change = if self.pes.redraw_noise(1) {
            self.product_change(&levels[..=at], tol)
        } else {
            None
        };
        Ok(Some(SectorDet {
            jumps: over_the_half(
                table.jumps,
                self.quarter_reflection.is_some(),
                0.5 * problem.beta,
            ),
            raw: -0.5 * (problem.masses.len() as f64 * 4.0_f64.ln() + level.extrapolant)
                + problem.removed as f64 * problem.beta.ln(),
            bar: summed_sector_bar(bar, level.column_bar)?,
            continuum_estimate: truncation,
            step_estimate: truncation,
            noise: bar,
            unstable_mode,
            products: self.products,
            levels: at + 1,
            coarse_steps: table.coarse,
            dirichlet_cond: Some(dirichlet),
            neumann_cond: Some(neumann),
            kink_schur_abs: Some(kink),
            product_change,
            reflection_error,
        }))
    }

    /// `det` with what the gaps of its table do not show: the noise that all of
    /// `levels` share, and the change by independent products.
    ///
    /// It measures more Hessians where the ones at hand do not tell their noise
    /// from their course, as far as `tol` asks for it.
    fn with_noise(
        &mut self,
        mut det: SectorDet,
        levels: &[TableLevel],
        tol: f64,
    ) -> Result<SectorDet, SiError> {
        let used = &levels[..det.levels];
        let mut noise = self.shared_noise(used, det.bar)?;
        for finer in FINER_COURSE {
            if !self.pes.noise_is_open() || det.bar + noise <= tol {
                break;
            }
            self.expect_level(&used[det.levels - 1].legs.refined(finer))?;
            noise = self.shared_noise(used, det.bar)?;
        }
        within_noise_limit(det.levels, noise, self.options.noise_limit())?;
        det.bar = summed_sector_bar(det.bar, noise)?;
        det.noise = noise;
        det.reflection_error = self.reflection_error(levels)?;
        det.product_change = self.product_change(levels, tol);
        det.products = self.products;
        Ok(det)
    }

    /// Error of `ln κ` from noise in stored Hessians, which the levels share
    /// and their gaps do not show. `levels` are those of the extrapolant that is
    /// returned, and `bar` is its bar without this. Zero for any other surface.
    fn shared_noise(&mut self, levels: &[TableLevel], bar: f64) -> Result<f64, SiError> {
        let half = 0.5 * self.problem.beta;
        let nodes: Vec<f64> = levels
            .iter()
            .map(|level| {
                let steps = level.legs.steps();
                (half / steps as f64).powi(2)
            })
            .collect();
        let weights: Vec<f64> = extrapolation_weights(&nodes).collect();
        let mut squares = 0.0;
        for draw in 1..=NOISE_DRAWS {
            if !self.pes.redraw_noise(draw) {
                return Ok(0.0);
            }
            self.missing = 0;
            let changes = self.changes(levels, &[], &|_| false);
            self.independent = false;
            self.drop_columns(self.generation);
            let changes = changes?.0;
            let change: f64 = changes.iter().zip(&weights).map(|(c, w)| c * w).sum();
            squares += change * change;
            if draw == 2 && squares.sqrt() <= NEGLIGIBLE_NOISE * bar {
                return Ok(0.0);
            }
        }
        // `ln κ` has half of `ln D_B + ln D_C`.
        let noise = 0.5 * NOISE_ROOM * (squares / NOISE_DRAWS as f64).sqrt();
        eprintln!("sector determinant: noise that every level shares adds {noise:.3e} to the bar");
        Ok(noise)
    }
}

pub(crate) fn within_noise_limit(level: usize, bar: f64, limit: f64) -> Result<(), SiError> {
    if bar <= limit {
        return Ok(());
    }
    Err(SiError::sector(SectorRefusal::ProductNoise {
        level,
        bar,
        limit,
    }))
}

/// A table that did not converge, with what [`Propagator::noisy_ratio`] needs.
struct NoisyTable<'t> {
    levels: &'t [TableLevel],
    /// Squared steps of the levels.
    nodes: &'t [f64],
    /// Node sums of the curvature, empty where none were taken.
    sums: &'t [Vec<f64>],
    records: &'t LevelRecords,
    grid: Grid,
    jumps: &'t [Jump],
    coarse: usize,
    /// Whether the determinant is in its expanded form.
    expanded: bool,
    /// Whether no level follows.
    last: bool,
}

/// Bar stored on a certified gap.
///
/// The geometric tail has to fit before this is called. Half `gap` is the
/// error of the previous extrapolant, and several callers treat the stored
/// bar as that noise. The stored bar is the tail when the tail is larger,
/// and half the gap when the half is larger, so the certificate never
/// quotes a remainder below the tail.
fn advertised_gap_bar(tail: f64, gap: f64) -> f64 {
    let half = 0.5 * gap;
    if tail > half {
        tail
    } else {
        half
    }
}

/// The Hill ratio of [`crate::hill::hill_log_ratio`] to `±tol`.
#[allow(dead_code)]
pub fn sector_ratio<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    tol: f64,
) -> Result<SectorDet, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    sector_ratio_with_options(problem, pes, tol, SectorOptions::default())
}

/// The Hill ratio with an explicit [`SymplecticIntegrator`].
///
/// Quarter-period reflection is available only through the cold path, which
/// finds the reflection and takes the half period where its error is too large.
pub fn sector_ratio_with_options<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    tol: f64,
    options: SectorOptions,
) -> Result<SectorDet, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    sector_ratio_from(problem, pes, tol, options, &mut FirstGrid::finer(1))
}

/// [`sector_ratio_with_options`] with a choice of the first `grid`.
pub(crate) fn sector_ratio_from<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    tol: f64,
    options: SectorOptions,
    grid: &mut FirstGrid,
) -> Result<SectorDet, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    sector_ratio_impl(problem, pes, tol, options, SectorMatch::Node, grid)
}

/// The Hill ratio with both legs propagated on the nodes that
/// [`sector_ratio_with_reflection`] takes, for a problem with `τ*` at the
/// middle of the half period.
pub(crate) fn sector_ratio_at_middle<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    tol: f64,
    options: SectorOptions,
    grid: &mut FirstGrid,
) -> Result<SectorDet, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    sector_ratio_impl(problem, pes, tol, options, SectorMatch::Middle, grid)
}

/// [`sector_ratio_at_middle`] with the second leg taken as the image of the
/// first one under `reflection`, `dim × dim`. What that leaves in the result is
/// [`SectorDet::reflection_error`].
pub(crate) fn sector_ratio_with_reflection<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    tol: f64,
    options: SectorOptions,
    reflection: &[f64],
    grid: &mut FirstGrid,
) -> Result<SectorDet, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let place = SectorMatch::Reflection(reflection);
    sector_ratio_impl(problem, pes, tol, options, place, grid)
}

/// The Hill ratio on a mesh that has a node at `τ*` on every level, wherever
/// `τ*` is.
///
/// The error of the propagation is a series in `h²` only between two times at
/// which the curvature is smooth. With `τ*` at a [`curvature_corner`] both legs
/// see one smooth piece each.
pub(crate) fn sector_ratio_at_corner<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    tol: f64,
    options: SectorOptions,
    grid: &mut FirstGrid,
) -> Result<SectorDet, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    sector_ratio_impl(problem, pes, tol, options, SectorMatch::Corner, grid)
}

/// Panels of the corner search per panel of the coarse mesh. `ω h ≤ 1/8` there,
/// so the fourth difference of a smooth curvature is about `8⁻⁴` of its size,
/// and that of a corner `1/8`.
const CORNER_SCAN: usize = 8;

/// Movement of the corner, in coarse panels, that ends its search. The error
/// left is of a higher order in the movement.
const CORNER_SHIFT: f64 = 1e-4;

/// The time in `(0, T)` at which the slope of the propagated curvature jumps.
///
/// A surface that is written with an odd power of `|q|` has such a corner where
/// the orbit crosses `q = 0`. The search starts at the largest fourth
/// difference on a uniform mesh. It then continues the curvature from both
/// sides with cubics and moves to the time at which the two meet, on a window
/// that shrinks fourfold. The jump of the slope stays at a corner and falls
/// 64-fold per round where the curvature is smooth, which gives `None`.
pub(crate) fn curvature_corner<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    options: SectorOptions,
) -> Result<Option<f64>, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    const ROUNDS: usize = 6;
    const FOURTH: [f64; 5] = [1.0, -4.0, 6.0, -4.0, 1.0];
    /// Distances of the four samples of one side, in half-windows.
    const SAMPLES: [f64; 4] = [1.0, 1.5, 2.0, 2.5];
    let half = 0.5 * problem.beta;
    let coarse = (problem.omega_max * half).ceil();
    let nodes = coarse as usize * CORNER_SCAN;
    if !(coarse.is_finite() && nodes > 2 * CORNER_SCAN) {
        return Ok(None);
    }
    let step = half / nodes as f64;
    let mut prop = open_propagator(problem, pes, options, None)?;
    prop.pes.expect_hessians(
        &mut (1..nodes).map(|node| {
            let tau = step * node as f64;
            (tau, (problem.orbit_at)(tau))
        }),
        half,
    )?;
    let axes = identity_columns(problem.dim, 1.0);
    let mut curvature = |tau: f64| -> Result<Vec<f64>, SiError> {
        let x = (problem.orbit_at)(tau)?;
        Ok(prop.curvature_shared(&x, &axes)?.concat())
    };

    let mut window: VecDeque<Vec<f64>> = VecDeque::new();
    let mut largest = (0.0, 0);
    for node in 1..nodes {
        window.push_back(curvature(step * node as f64)?);
        if window.len() < FOURTH.len() {
            continue;
        }
        let size: f64 = (0..window[0].len())
            .map(|i| {
                let difference: f64 = FOURTH.iter().zip(&window).map(|(c, w)| c * w[i]).sum();
                difference * difference
            })
            .sum();
        if size > largest.0 {
            largest = (size, node - FOURTH.len() / 2);
        }
        window.pop_front();
    }

    let mut corner = step * largest.1 as f64;
    let mut width = 3.0 * step;
    let mut before: Option<f64> = None;
    for _ in 0..ROUNDS {
        let reach = SAMPLES[SAMPLES.len() - 1] * width;
        if !(corner - reach > 0.0 && corner + reach < half) {
            return Ok(None);
        }
        // Right less left: the value and the slope of the cubics at `corner`.
        let (mut value, mut slope) = (vec![], vec![]);
        for side in [1.0, -1.0] {
            for (k, at) in SAMPLES.iter().enumerate() {
                let others = || SAMPLES.iter().enumerate().filter(move |(j, _)| *j != k);
                let weight: f64 = others().map(|(_, b)| b / (b - at)).product();
                let rate = -weight * others().map(|(_, b)| 1.0 / b).sum::<f64>();
                let sample = curvature(corner + side * at * width)?;
                value.resize(sample.len(), 0.0);
                slope.resize(sample.len(), 0.0);
                for (i, w) in sample.iter().enumerate() {
                    value[i] += side * weight * w;
                    slope[i] += rate * w / width;
                }
            }
        }
        let jump = crate::bend::dot(&slope, &slope);
        if !(jump.is_finite() && jump > 0.0) {
            return Ok(None);
        }
        let shift = -crate::bend::dot(&slope, &value) / jump;
        if shift.abs() > width {
            return Ok(None);
        }
        corner += shift;
        // The first windows are as wide as the orbit's own changes and may
        // not show the jump yet.
        let jump = jump.sqrt();
        let steady = before.is_some_and(|before| 0.5 * before <= jump && jump <= 2.0 * before);
        if steady && shift.abs() <= CORNER_SHIFT * half / coarse {
            return Ok(Some(corner));
        }
        before = Some(jump);
        width *= 0.25;
    }
    Ok(None)
}

/// Where the two legs of the propagation meet.
#[derive(Clone, Copy)]
enum SectorMatch<'r> {
    /// At `τ*`, which is a node of the uniform mesh.
    Node,
    /// At the middle, which is `τ*`. Every level has the nodes of the same
    /// level with [`Self::Reflection`].
    Middle,
    /// At the middle, where the second leg is the reflected first one.
    Reflection(&'r [f64]),
    /// At `τ*`, with a step length of its own on each side.
    Corner,
}

/// Change of [`SectorDet::raw`] from `from` to `to`, two paths of one orbit
/// that lie close together, and the products spent.
///
/// Both are taken on one grid of `panels` steps a half period, without
/// extrapolation: the error of the step is almost the same for the two and
/// cancels from the difference. Where the common `τ*` of the two is no node of
/// it, each side of `τ*` has a step length of its own, as in
/// [`sector_ratio_at_corner`].
pub(crate) fn sector_ratio_change<X, Y, P>(
    from: &SectorProblem<'_, X>,
    to: &SectorProblem<'_, Y>,
    pes: &mut P,
    panels: usize,
    options: SectorOptions,
    jumps: &[Jump],
) -> Result<(f64, u64), SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    Y: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let mut products = 0;
    let legs = legs_beside(from, to, pes, panels, options, jumps, &mut products)?;
    let [here_on, there_on] = match &legs {
        Some([here, there]) => [Some(here), Some(there)],
        None => [None, None],
    };
    let mut change = |options| -> Result<f64, SiError> {
        let there = log_det_on_one_grid(to, pes, panels, options, there_on, &mut products)?;
        let here = log_det_on_one_grid(from, pes, panels, options, here_on, &mut products)?;
        Ok(-0.5 * precise(there - here))
    };
    let change = match change(options) {
        Err(_) if !options.fairgrieve_jepson => change(options.with_fairgrieve_jepson(true))?,
        first => first?,
    };
    Ok((change, products))
}

/// The grids of [`sector_ratio_change`] where the curvature jumps at `jumps` on
/// the path `from`, or `None` where it jumps on no path or not on both.
///
/// A jump is at another time on the path `to`. That changes the determinant in
/// first order, and a grid that is the same for both paths does not see it with
/// any number of steps.
fn legs_beside<X, Y, P>(
    from: &SectorProblem<'_, X>,
    to: &SectorProblem<'_, Y>,
    pes: &mut P,
    panels: usize,
    options: SectorOptions,
    jumps: &[Jump],
    products: &mut u64,
) -> Result<Option<[Legs; 2]>, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    Y: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let half = 0.5 * from.beta;
    let mut sides = Vec::with_capacity(jumps.len());
    if !jumps.is_empty() {
        let mut prop = open_propagator(from, pes, options, None)?;
        for jump in jumps {
            sides.push([
                prop.curvature_at(jump.before)?,
                prop.curvature_at(jump.after)?,
            ]);
        }
        *products += prop.products;
    }
    let mut kept = Vec::with_capacity(jumps.len());
    let mut moved = Vec::with_capacity(jumps.len());
    if !jumps.is_empty() {
        let mut prop = open_propagator(to, pes, options, None)?;
        for (jump, sides) in jumps.iter().zip(&sides) {
            let most = half / panels as f64;
            let there = jump_beside(jump, sides, &mut |tau| prop.curvature_at(tau), most, half)?;
            let Some([low, high]) = there else {
                continue;
            };
            moved.push(Jump {
                // The zero modes are those at the match, so a jump there does not move it.
                at: if jump.at == from.tau_star {
                    to.tau_star
                } else {
                    0.5 * (low + high)
                },
                before: (low - (jump.at - jump.before)).max(0.0),
                after: (high + (jump.after - jump.at)).min(half),
                ..jump.clone()
            });
            kept.push(jump.clone());
        }
        *products += prop.products;
    }
    if kept.is_empty() {
        return Ok(None);
    }
    let here = Legs::split(half, from.tau_star, panels, 1, &kept);
    // The match can lie between the two places of a jump. The other leg then has it.
    let there = Legs::split(half, to.tau_star, panels, 1, &moved).with_steps_of(&here);
    Ok(Some([here, there]))
}

/// `ln(D_B D_C)` on one grid of `panels` steps a half period, with the error
/// of that step, or on `legs`.
fn log_det_on_one_grid<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    panels: usize,
    options: SectorOptions,
    legs: Option<&Legs>,
    products: &mut u64,
) -> Result<TwoFloat, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let half = 0.5 * problem.beta;
    let at = problem.tau_star / half * panels as f64;
    let star = at.round() as usize;
    let on_node = (at - star as f64).abs() <= 4.0 * f64::EPSILON * at;
    let inside = if on_node {
        star > 0 && star < panels
    } else {
        problem.tau_star > 0.0 && problem.tau_star < half
    };
    if !inside {
        return Err(SiError::value(format!(
            "the kink time {:.6e} does not fall inside the {panels}-panel half period",
            problem.tau_star
        )));
    }
    let own;
    let legs = if let Some(legs) = legs {
        legs
    } else {
        own = if on_node {
            Legs::uniform(half, panels, star)
        } else {
            Legs::split(half, problem.tau_star, panels, 1, &[])
        };
        &own
    };
    let mut prop = open_propagator(problem, pes, options, None)?;
    let odd = sector_log_det(&mut prop, legs, None);
    let both = odd.and_then(|odd| {
        let even = sector_log_det(&mut prop, legs, odd.state.as_ref())?;
        Ok(odd.value + even.value)
    });
    *products += prop.products;
    let both = both?;
    if !precise(both).is_finite() {
        return Err(SiError::runtime("a sector determinant was not finite"));
    }
    Ok(both)
}

/// The coarsest grid of the tables of a determinant, and how the last table ended.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FirstGrid {
    /// How many times more panels it has than the largest frequency asks for.
    pub finer: usize,
    /// The smallest gap of the last table, infinite without one.
    pub closest: f64,
}

impl FirstGrid {
    pub fn finer(finer: usize) -> Self {
        Self {
            finer,
            closest: f64::INFINITY,
        }
    }
}

fn sector_ratio_impl<X, P>(
    problem: &SectorProblem<'_, X>,
    pes: &mut P,
    tol: f64,
    options: SectorOptions,
    place: SectorMatch<'_>,
    grid: &mut FirstGrid,
) -> Result<SectorDet, SiError>
where
    X: Fn(f64) -> Result<Vec<f64>, SiError>,
    P: Pes,
{
    let d = problem.masses.len();
    if problem.basis.len() != d * problem.dim || problem.dim + problem.free != d {
        return Err(SiError::value(
            "the propagated basis does not fit the coordinates",
        ));
    }
    if !(problem.omega_max > 0.0 && tol > 0.0) {
        return Err(SiError::value(
            "the determinant needs a positive frequency and tolerance",
        ));
    }
    let quarter_reflection = match place {
        SectorMatch::Reflection(matrix) => Some(matrix),
        SectorMatch::Node | SectorMatch::Middle | SectorMatch::Corner => None,
    };
    let half = 0.5 * problem.beta;
    let mut base_coarse = (problem.omega_max * half).ceil() as usize;
    let at_middle = matches!(place, SectorMatch::Middle | SectorMatch::Reflection(_));
    if (at_middle || options.integrator != SymplecticIntegrator::StormerTwoStep)
        && base_coarse % 2 == 1
    {
        base_coarse = base_coarse
            .checked_add(1)
            .ok_or_else(|| SiError::runtime("coarse panel count overflowed"))?;
    }
    base_coarse = base_coarse
        .checked_mul(grid.finer)
        .ok_or_else(|| SiError::runtime("coarse panel count overflowed"))?;
    if let Some(r_mat) = quarter_reflection {
        if r_mat.len() != problem.dim * problem.dim {
            return Err(SiError::value(
                "the quarter-period reflection matrix does not match the propagated subspace",
            ));
        }
    }
    let mut prop = open_propagator(problem, pes, options, quarter_reflection)?;
    let mut doubling = 0u8;
    let mut jumps: Vec<Jump> = Vec::new();
    // With the levels of its own grid.
    let mut fallback: Option<(SectorDet, Vec<TableLevel>)> = None;
    // With half the step, the defect that the longer one left.
    let mut finer: Option<f64> = None;
    loop {
        let scale = 1usize
            .checked_shl(u32::from(doubling) + u32::from(finer.is_some()))
            .ok_or_else(|| SiError::runtime("coarse panel count overflowed"))?;
        let coarse = base_coarse
            .checked_mul(scale)
            .ok_or_else(|| SiError::runtime("coarse panel count overflowed"))?;
        let at = problem.tau_star / half * coarse as f64;
        let n_star = match place {
            SectorMatch::Node => at.round() as usize,
            SectorMatch::Middle | SectorMatch::Reflection(_) => coarse / 2,
            SectorMatch::Corner => at.ceil() as usize,
        };
        let inside = match place {
            SectorMatch::Corner => problem.tau_star > 0.0 && problem.tau_star < half,
            SectorMatch::Node | SectorMatch::Middle | SectorMatch::Reflection(_) => {
                n_star > 0 && n_star < coarse
            }
        };
        if !inside {
            return Err(SiError::value(format!(
                "the kink time {:.6e} does not fall inside the {coarse}-panel half period",
                problem.tau_star
            )));
        }
        // The zero modes are given at `τ*`. Every level matches at the same
        // time, so an offset between the two is an error that no gap shows.
        // A caller's node and `at` are four roundings apart at most.
        let modes = problem.dirichlet.count + problem.neumann.count;
        if !matches!(place, SectorMatch::Corner)
            && modes > 0
            && (at - n_star as f64).abs() > 4.0 * f64::EPSILON * at
        {
            return Err(SiError::value(format!(
                "the zero modes are given at {:.6e}, which is no node of the {coarse}-panel half period",
                problem.tau_star
            )));
        }
        let fell = |defect: f64| finer.is_none_or(|before| defect <= tol.max(before / LEAST_FALL));
        let mut h2: Vec<TwoFloat> = Vec::new();
        let mut table: Vec<TwoFloat> = Vec::new();
        let mut gaps = DiagonalGaps::periodic(options.fairgrieve_jepson);
        let mut sums: Vec<Vec<f64>> = Vec::new();
        let mut defect_before: Option<f64> = None;
        let mut steady = SteadyFall::default();
        let mut with_half_the_step = f64::INFINITY;
        let mut records = LevelRecords::default();
        let mut more: Vec<Jump> = Vec::new();
        let mut levels: Vec<TableLevel> = Vec::new();
        grid.closest = f64::INFINITY;
        prop.first_legs.clear();
        let mut product_noise: Option<Option<ProductNoise>> = None;
        let mut searched = 0usize;
        let mut jump_shows = false;
        let mut along_axes: Option<AlongAxes> = None;
        let mut passed: Option<(usize, f64)> = None;
        let mut foreseen: Vec<(usize, f64)> = Vec::new();
        let mut of_this_grid = false;
        let mut level = 0usize;
        let mut judged = false;
        // Every level has a node at a jump, and at a corner, where the legs meet.
        let corner = matches!(place, SectorMatch::Corner);
        let divided = corner || !jumps.is_empty();
        let mesh = if divided {
            let parted = corner || jumps.iter().any(|jump| jump.at == problem.tau_star);
            Grid::Divided {
                smooth_match: !parted,
            }
        } else {
            Grid::Uniform
        };
        let mut bounds: Vec<(f64, f64)> = jumps.iter().map(|j| (j.before, j.after)).collect();
        if matches!(place, SectorMatch::Corner) {
            bounds.push((problem.tau_star, problem.tau_star));
        }
        prop.pes.expect_jumps(&bounds);
        let refusal = 'levels: loop {
            level += 1;
            // The diagonal gap bounds the coarser rows. The column term added
            // to it is only the matched pair at this level.
            prop.ln_bar = 0.0;
            let n_steps = coarse * level;
            let star = n_star * level;
            let legs = if !divided {
                Legs::uniform(half, n_steps, star)
            } else {
                Legs::split(half, problem.tau_star, coarse, level, &jumps)
            };
            prop.expect_level(&legs)?;
            let odd = sector_log_det(&mut prop, &legs, None)?;
            if options.integrator == SymplecticIntegrator::StormerTwoStep {
                prop.record = Some(CurvatureRecord::new(problem.dim));
            }
            let even = sector_log_det(&mut prop, &legs, odd.state.as_ref())?;
            if options.integrator == SymplecticIntegrator::StormerTwoStep {
                records.push(prop.record.take());
                sums.push(match &records.newest {
                    Some(record) => record.sum.clone(),
                    None => vec![f64::NAN; problem.dim * problem.dim],
                });
            }
            let value = odd.value + even.value;
            if !precise(value).is_finite() {
                return Err(SiError::runtime("a sector determinant was not finite"));
            }
            let step = half / n_steps as f64;
            h2.push(TwoFloat::from(step) * TwoFloat::from(step));
            // Neville: table[i] holds the extrapolant through levels i..=level.
            let previous = table.first().copied();
            table.push(value);
            let top = table.len() - 1;
            for i in (0..top).rev() {
                let correction = (table[i + 1] - table[i]) * h2[top];
                table[i] = table[i + 1] + quotient(correction, h2[i] - h2[top]);
            }
            let nodes: Vec<f64> = h2.iter().map(|h| precise(*h)).collect();
            let roundoff = extrapolation_roundoff_floor(
                &nodes,
                odd.amplification.max(even.amplification),
                precise(table[0]),
            );
            levels.push(TableLevel {
                legs,
                value,
                extrapolant: precise(table[0]),
                gap: previous.map_or(f64::INFINITY, |old| precise((table[0] - old).abs())),
                lebesgue: lebesgue_constant(&nodes),
                roundoff,
                column_bar: prop.ln_bar,
                conditions: [odd.cond, even.cond, even.kink_schur_abs],
            });
            if let Some(previous) = previous {
                // The gap between successive diagonal extrapolants is the error
                // of the earlier one, which bounds the later one's once the
                // table converges. The two highest orders at one level (Hairer,
                // Nørsett and Wanner II.9) can agree far below that gap where the
                // coarse levels sit outside the asymptotic range, ω h near the
                // radius of Störmer's series, and both carry the same error.
                let gap = precise((table[0] - previous).abs());
                grid.closest = grid.closest.min(gap);
                eprintln!(
                    "sector determinant level {level}: {n_steps} panels, extrapolant {:.12e}, gap {gap:.3e}, rounding {roundoff:.3e}, cond {:.3e}/{:.3e}",
                    precise(table[0]),
                    odd.cond,
                    even.cond
                );
                // A diagnostic that is not finite prices nothing.
                let roundoff = [odd.cond, even.cond, even.kink_schur_abs, roundoff]
                    .iter()
                    .all(|value| value.is_finite())
                    .then_some(roundoff);
                let before = gaps.last;
                if let Some(roundoff) = roundoff.filter(|_| problem.precise) {
                    let bar = gaps.foreseen(gap, roundoff, tol);
                    foreseen.extend(bar.map(|bar| (level, bar)));
                }
                let step = gaps.observe(gap, tol, level);
                let bar = match step {
                    DiagonalStep::Continue => {
                        // On forces with noise a table ends to converge at a few levels, and
                        // the ones after them only show more of the noise. Stored Hessians
                        // need more levels for that, see below.
                        let slow = gap > SLOW_ON_NOISE * before;
                        if slow
                            && options.noise_in_bar
                            && level > NOISE_LEVELS
                            && !judged
                            && !prop.pes.products_are_smooth()
                            && !prop.pes.redraw_noise(1)
                        {
                            let table = NoisyTable {
                                levels: &levels,
                                nodes: &nodes,
                                sums: &sums,
                                records: &records,
                                grid: mesh,
                                jumps: &jumps,
                                coarse,
                                expanded: options.fairgrieve_jepson,
                                last: false,
                            };
                            let found = prop.noisy_ratio(&table, &mut product_noise, tol)?;
                            judged = found.is_some();
                            // More levels can still lower the error of the time step.
                            let best = found.filter(|det| det.continuum_estimate < det.noise);
                            if let Some(det) = best {
                                return Ok(det);
                            }
                        }
                        continue;
                    }
                    DiagonalStep::LevelLimit => {
                        break 'levels SectorRefusal::LevelLimit { level, gap, tol };
                    }
                    DiagonalStep::NonFinite => {
                        return Err(SiError::sector(SectorRefusal::NonFiniteGap { level }));
                    }
                    DiagonalStep::CertifyHeld { .. } | DiagonalStep::Hold => {
                        return Err(SiError::runtime(
                            "the periodic sector determinant does not hold an early gap",
                        ));
                    }
                    DiagonalStep::Certify { .. } if roundoff.is_none() => {
                        return Err(SiError::runtime(
                            "a Störmer sector diagnostic was not finite",
                        ));
                    }
                    DiagonalStep::Certify { .. }
                    | DiagonalStep::Unbounded { .. }
                    | DiagonalStep::Stall => {
                        match roundoff
                            .map(|roundoff| gaps.beside_rounding(step, gap, roundoff, tol))
                        {
                            Some(FloorStep::Refine) => continue,
                            Some(FloorStep::Certify {
                                bar,
                                truncation,
                                steps,
                            }) => Some((bar, truncation, steps)),
                            Some(FloorStep::Above) | None => roundoff
                                .and_then(|roundoff| gaps.bar_of_rise(gap, roundoff, tol))
                                .map(|(bar, truncation)| (bar, truncation, truncation)),
                        }
                    }
                };
                if let Some(bar) = gaps.passed.take() {
                    if passed.is_none_or(|(_, least)| bar < least) {
                        passed = Some((level, bar));
                    }
                }
                // Double precision need not reach `tol`. The bar then says so,
                // as long as a rate may carry it.
                let limit = tol.max(crate::hill::LN_KAPPA_CERTIFICATION_BAR);
                if let Some((bar, truncation, steps)) = bar.filter(|(bar, ..)| *bar <= limit) {
                    // The gaps do not show what the curvature does between
                    // the nodes before they have reached it.
                    let placed: f64 = jumps.iter().map(|jump| jump.error).sum();
                    let errors = |sums: &[Vec<f64>], newest: Option<&CurvatureRecord>| {
                        let sums =
                            periodic_sums(sums, newest, divided, quarter_reflection, problem)?;
                        let response =
                            Response::to(&sums, newest, mesh, quarter_reflection, problem)?;
                        let defect = defect_of(&nodes, &sums, divided, response.as_ref(), 1.0)?;
                        Ok::<_, SiError>((sums, defect + placed, response))
                    };
                    if let Some(axes) = &mut along_axes {
                        axes.follow(&mut prop, &levels)?;
                    }
                    let (mut periodic, mut defect, mut response) = match &along_axes {
                        Some(axes) => errors(&axes.sums, axes.records.newest.as_ref())?,
                        None => errors(&sums, records.newest.as_ref())?,
                    };
                    // The shifts of the node sums by a jump can cancel by
                    // chance, so a jump that shows is never left in the grid.
                    let record = along_axes
                        .as_ref()
                        .map_or(&records.newest, |axes| &axes.records.newest);
                    more = prop.find_jumps(record.as_ref(), &periodic, &jumps, tol)?;
                    // The columns turn with the step, and the error of products
                    // from differences of forces with them. That is no change of
                    // the curvature between the nodes.
                    if more.is_empty()
                        && defect > tol.max(bar)
                        && along_axes.is_none()
                        && prop.directions_matter(records.newest.as_ref())?
                    {
                        let mut axes = AlongAxes::default();
                        axes.follow(&mut prop, &levels)?;
                        (periodic, defect, response) =
                            errors(&axes.sums, axes.records.newest.as_ref())?;
                        more =
                            prop.find_jumps(axes.records.newest.as_ref(), &periodic, &jumps, tol)?;
                        along_axes = Some(axes);
                    }
                    searched = level;
                    if defect > tol.max(bar) {
                        eprintln!(
                            "sector determinant level {level}: the curvature between the nodes leaves {defect:.3e} beside {bar:.3e}"
                        );
                        with_half_the_step = with_half_the_step.min(defect_with_half_the_step(
                            &nodes,
                            &periodic,
                            divided,
                            response.as_ref(),
                        )?);
                    }
                    let mut det = SectorDet {
                        jumps: over_the_half(&jumps, quarter_reflection.is_some(), half),
                        raw: -0.5 * (d as f64 * 4.0_f64.ln() + precise(table[0]))
                            + problem.removed as f64 * problem.beta.ln(),
                        bar: summed_sector_bar(bar.max(defect), levels[level - 1].column_bar)?,
                        continuum_estimate: truncation.max(defect),
                        step_estimate: steps.max(defect),
                        noise: 0.0,
                        unstable_mode: defect_of_the_unstable_mode(
                            &nodes,
                            &periodic,
                            response.as_ref(),
                            &GridLevels {
                                records: (along_axes.as_ref())
                                    .map_or(&records, |axes| &axes.records),
                                grid: mesh,
                                quarter_reflection,
                            },
                            problem,
                        )?,
                        products: prop.products,
                        levels: level,
                        coarse_steps: coarse,
                        dirichlet_cond: Some(odd.cond),
                        neumann_cond: Some(even.cond),
                        kink_schur_abs: Some(even.kink_schur_abs),
                        product_change: None,
                        reflection_error: 0.0,
                    };
                    if more.is_empty() && defect <= tol.max(bar) && fell(defect) {
                        // The rounding grows with every level.
                        let earlier = fallback
                            .map(|(old, _)| old)
                            .filter(|old| of_this_grid && old.bar < det.bar);
                        return prop.with_noise(earlier.unwrap_or(det), &levels, tol);
                    }
                    if let Some(finest) = nodes.last().filter(|_| !more.is_empty()) {
                        defect = defect.max(error_of_jumps_inside(&nodes, *finest, &more));
                        det.bar = summed_sector_bar(bar.max(defect), levels[level - 1].column_bar)?;
                        det.continuum_estimate = truncation.max(defect);
                        det.step_estimate = steps.max(defect);
                    }
                    let better = |(old, _): &(SectorDet, _)| {
                        !(of_this_grid || finer.is_some()) || det.bar < old.bar
                    };
                    if defect <= limit && fell(defect) && fallback.as_ref().is_none_or(better) {
                        fallback = Some((det, levels.clone()));
                        of_this_grid = true;
                    }
                    // Noise of the products moves the node sums, too, and
                    // further levels do not lower it.
                    if more.is_empty() && fallback.is_none() && !problem.precise {
                        let table = NoisyTable {
                            levels: &levels,
                            nodes: &nodes,
                            sums: &sums,
                            records: &records,
                            grid: mesh,
                            jumps: &jumps,
                            coarse,
                            expanded: options.fairgrieve_jepson,
                            last: false,
                        };
                        match prop.noisy_ratio(&table, &mut product_noise, tol) {
                            Ok(Some(det)) if prop.ends_early(&det) => return Ok(det),
                            // A later level may come below the limit.
                            Ok(_) | Err(SiError::Sector(SectorRefusal::ProductNoise { .. })) => {}
                            Err(error) => return Err(error),
                        }
                    }
                    // A smooth curvature that the coarse levels do not resolve
                    // converges faster than any power of the step.
                    let least = defect_before.map_or(defect, |before| defect.min(before));
                    let mut goes_on = more.is_empty() && level < LAST_LEVEL;
                    let ends = (response.as_ref()).map_or(0.0, |found| found.ends.error(&nodes));
                    let falls = steady.falls(level, defect, ends, tol.max(bar));
                    if goes_on && !falls {
                        // Noise that is open may alone be too much. The points
                        // of further levels tell it from the course of the
                        // curvature.
                        goes_on = defect.is_finite()
                            && prop.pes.noise_is_open()
                            && prop.defect_of_noise(
                                &levels,
                                &sums,
                                &periodic,
                                records.newest.as_ref(),
                                None,
                            )? > tol;
                    }
                    if goes_on {
                        defect_before = Some(least);
                        gaps.go_on(gap);
                        continue;
                    }
                    break 'levels SectorRefusal::CurvatureUnresolved { level, defect, tol };
                }
                // More levels do not lower the rounding, and a diagnostic
                // that is not finite stays so.
                let past = match roundoff {
                    Some(roundoff) if bar.is_none() => {
                        // Other draws of stored Hessians cost no products, so the
                        // first rise asks for their noise. A jump of the curvature
                        // that the grid does not know passes for noise there. Where
                        // one shows, the table goes on, because finer levels place
                        // it better. Elsewhere the draws cost products: the gap
                        // after a dip is large by chance and the next one falls
                        // again, while noise grows with every level. A strict table
                        // is refused for noise, so it goes on. So does one on smooth
                        // products, whose gaps rise for another reason.
                        let rises = |gaps: usize| {
                            let pairs = levels[1..].windows(2).rev().take(gaps);
                            pairs.filter(|pair| pair[1].gap > pair[0].gap).count() == gaps
                        };
                        let smooth = prop.pes.products_are_smooth();
                        let stored = !smooth && prop.pes.redraw_noise(1);
                        let asks = fallback.is_none()
                            && !smooth
                            && foreseen.is_empty()
                            && if stored {
                                !problem.precise && !jump_shows && rises(1)
                            } else {
                                passed.is_none() && rises(2)
                            };
                        if asks && stored {
                            let periodic = periodic_sums(
                                &sums,
                                records.newest.as_ref(),
                                divided,
                                quarter_reflection,
                                problem,
                            )?;
                            jump_shows =
                                prop.jump_shows(records.newest.as_ref(), &periodic, &jumps, tol)?;
                        }
                        if asks && !jump_shows {
                            let table = NoisyTable {
                                levels: &levels,
                                nodes: &nodes,
                                sums: &sums,
                                records: &records,
                                grid: mesh,
                                jumps: &jumps,
                                coarse,
                                expanded: options.fairgrieve_jepson,
                                last: false,
                            };
                            match prop.noisy_ratio(&table, &mut product_noise, tol) {
                                Ok(Some(det)) if prop.ends_early(&det) => return Ok(det),
                                Ok(_) => {}
                                // At a first rise the noise may be a jump that only
                                // finer levels show.
                                Err(SiError::Sector(SectorRefusal::ProductNoise { .. }))
                                    if stored => {}
                                Err(error) => return Err(error),
                            }
                        }
                        // The products of a surface have more rounding than the
                        // determinant knows of. A strict table can get into it
                        // before its prediction is inside the tolerance.
                        if !foreseen.is_empty() && rises(2) {
                            PastGap::Spent
                        } else {
                            gaps.refine_past(gap, roundoff, tol)
                        }
                    }
                    _ => PastGap::Spent,
                };
                break 'levels match step {
                    _ if past == PastGap::Refine => continue,
                    _ if past == PastGap::LevelLimit => {
                        SectorRefusal::LevelLimit { level, gap, tol }
                    }
                    _ if defect_before.is_some() => SectorRefusal::CurvatureUnresolved {
                        level,
                        defect: defect_before.unwrap_or(f64::INFINITY),
                        tol,
                    },
                    DiagonalStep::Unbounded { floor } if bar.is_none() => {
                        SectorRefusal::UnboundedGap { level, gap, floor }
                    }
                    // A gap that grew, or a converged table on blocks so close
                    // to singular that its rounding is more than a rate may
                    // carry.
                    _ => SectorRefusal::Stalled {
                        level,
                        gap,
                        previous: before,
                        roundoff,
                        tol,
                    },
                };
            }
        };
        if more.is_empty() && searched != level {
            let periodic = periodic_sums(
                &sums,
                records.newest.as_ref(),
                divided,
                quarter_reflection,
                problem,
            )?;
            // A strict table is refused for changes far below its tolerance. A
            // jump that makes them moves each level by one part in the Lebesgue
            // constant of what the extrapolants change by.
            let least = (levels.iter().skip(2))
                .filter(|level| problem.precise && level.gap > 4.0 * level.roundoff)
                .map(|level| level.gap / level.lebesgue)
                .fold(tol, f64::min);
            more = prop.find_jumps(records.newest.as_ref(), &periodic, &jumps, least)?;
        }
        if !more.is_empty() && jumps.len() + more.len() <= MOST_JUMPS {
            split_at(&mut jumps, &mut more, half);
            continue;
        }
        let nodes: Vec<f64> = h2.iter().map(|h| precise(*h)).collect();
        let moved_since = |at: usize| {
            (levels[at..].iter())
                .map(|later| (later.extrapolant - levels[at - 1].extrapolant).abs())
                .fold(0.0, f64::max)
        };
        // No later level certified. The one whose gap did keeps what the gaps
        // before it predict, and what the later ones moved by. Where that is far
        // more than predicted the products have noise, which is measured below.
        let kept = (foreseen.into_iter())
            .filter(|(at, bar)| moved_since(*at) <= bar.max(ROOM_FOR_ROUNDING * tol))
            .chain(passed)
            .map(|(at, bar)| (at, bar.max(moved_since(at))))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let (false, Some((at, bar))) = (of_this_grid, kept) {
            let mut axes = AlongAxes::default();
            let matter = prop.directions_matter(records.newest.as_ref())?;
            let used = if matter {
                axes.follow(&mut prop, &levels)?;
                (&axes.sums, axes.records.newest.as_ref())
            } else {
                (&sums, records.newest.as_ref())
            };
            let periodic = periodic_sums(used.0, used.1, divided, quarter_reflection, problem)?;
            let response = Response::to(&periodic, used.1, mesh, quarter_reflection, problem)?;
            let steps = nodes.len() as f64 / at as f64;
            let (nodes_of, sums_of) = (&nodes[..at], &periodic[..at]);
            let defect = defect_of(nodes_of, sums_of, divided, response.as_ref(), steps)?
                + jumps.iter().map(|jump| jump.error).sum::<f64>();
            let inside = (nodes.last()).map_or(0.0, |finest| {
                error_of_jumps_inside(&nodes[..at], *finest, &more)
            });
            let taken = &levels[at - 1];
            let bar = bar.max(defect).max(inside);
            if bar <= tol.max(crate::hill::LN_KAPPA_CERTIFICATION_BAR) && fell(defect) {
                let [dirichlet, neumann, kink] = taken.conditions;
                let det = SectorDet {
                    jumps: over_the_half(&jumps, quarter_reflection.is_some(), half),
                    raw: -0.5 * (d as f64 * 4.0_f64.ln() + taken.extrapolant)
                        + problem.removed as f64 * problem.beta.ln(),
                    bar: summed_sector_bar(bar, taken.column_bar)?,
                    continuum_estimate: bar,
                    step_estimate: bar,
                    noise: 0.0,
                    unstable_mode: defect_of_the_unstable_mode(
                        nodes_of,
                        sums_of,
                        response.as_ref(),
                        &GridLevels {
                            records: if matter { &axes.records } else { &records },
                            grid: mesh,
                            quarter_reflection,
                        },
                        problem,
                    )?,
                    products: prop.products,
                    levels: at,
                    coarse_steps: coarse,
                    dirichlet_cond: Some(dirichlet),
                    neumann_cond: Some(neumann),
                    kink_schur_abs: Some(kink),
                    product_change: None,
                    reflection_error: 0.0,
                };
                if finer.is_none() || fallback.as_ref().is_none_or(|(old, _)| bar < old.bar) {
                    fallback = Some((det, levels.clone()));
                }
            }
        }
        let table = NoisyTable {
            levels: &levels,
            nodes: &nodes,
            sums: &sums,
            records: &records,
            grid: mesh,
            jumps: &jumps,
            coarse,
            expanded: options.fairgrieve_jepson,
            last: true,
        };
        let limit = tol.max(crate::hill::LN_KAPPA_CERTIFICATION_BAR);
        let unresolved = matches!(refusal, SectorRefusal::CurvatureUnresolved { .. });
        let least = match &refusal {
            _ if !more.is_empty() => None,
            SectorRefusal::CurvatureUnresolved { defect, .. } => {
                Some(defect_before.map_or(*defect, |before| defect.min(before)))
            }
            // A small jump also keeps small gaps from falling. A strict table goes
            // on behind the smallest one, where the weights of the extrapolation
            // make them grow again. Elsewhere a large last gap is mostly from a
            // corner, which the caller finds with fewer products.
            SectorRefusal::Stalled { .. } | SectorRefusal::UnboundedGap { .. } => {
                (levels.last().filter(|_| fallback.is_none()))
                    .filter(|level| level.gap > 4.0 * level.roundoff)
                    .map(|level| {
                        let all = levels.iter().filter(|_| problem.precise);
                        all.map(|level| level.gap).fold(level.gap, f64::min)
                    })
                    .filter(|gap| *gap <= HALF_STEP_GAIN * limit)
            }
            _ => None,
        };
        let mut unexplained =
            least.is_some() && fallback.as_ref().is_none_or(|(det, _)| det.bar > tol);
        let mut explained = false;
        if let Some((det, _)) = &fallback {
            // Noise of the products shifts the node sums as an unresolved
            // curvature does, but it has a limit of its own. A strict table
            // would be refused for it.
            let unclear = of_this_grid && more.is_empty() && !problem.precise && det.bar > tol;
            if unclear || unexplained {
                match prop.noisy_ratio(&table, &mut product_noise, tol) {
                    Ok(Some(noisy)) if noisy.bar < det.bar => return Ok(noisy),
                    Ok(noisy) => explained = noisy.is_some(),
                    Err(SiError::Sector(SectorRefusal::ProductNoise { .. })) => {
                        unexplained = false;
                    }
                    Err(error) => return Err(error),
                }
            }
        } else if let Some(det) = prop.noisy_ratio(&table, &mut product_noise, tol)? {
            return Ok(det);
        }
        if let Some(least) = least.filter(|_| unexplained && !explained) {
            let periodic = periodic_sums(
                &sums,
                records.newest.as_ref(),
                divided,
                quarter_reflection,
                problem,
            )?;
            let noise = product_noise.flatten();
            let finest = records.newest.as_ref();
            let left = prop.defect_of_noise(&levels, &sums, &periodic, finest, noise)?;
            let shown = if unresolved {
                let integral = periodic.last().map_or(&[][..], Vec::as_slice);
                let at_the_mean = Response::new(integral, half, &[])?;
                defect_of(&nodes, &periodic, divided, Some(&at_the_mean), 1.0)?
            } else {
                least
            };
            let noisy = shown.min(least) <= left;
            if let Some(newest_level) = levels.last().filter(|_| !noisy) {
                let corner = corner && jumps.iter().all(|jump| jump.at != problem.tau_star);
                let response = Response::to(
                    &periodic,
                    records.newest.as_ref(),
                    Grid::Uniform,
                    quarter_reflection,
                    problem,
                )?;
                if let (true, Some(response)) = (unresolved && corner, &response) {
                    let legs = &newest_level.legs;
                    if let Some(smeared) = prop.smeared_corner(legs, response, tol)? {
                        eprintln!(
                            "sector determinant: the products smear the corner, reading {:.3e} beside it leaves {:.3e}",
                            smeared.clear, smeared.error
                        );
                        jumps.push(smeared);
                        jumps.sort_by(|a, b| a.at.total_cmp(&b.at));
                        continue;
                    }
                }
                let bends = match &response {
                    Some(response) if !divided => {
                        let record = along_axes
                            .as_ref()
                            .map_or(&records.newest, |axes| &axes.records.newest);
                        prop.has_a_corner(record.as_ref(), response, newest_level, least)?
                    }
                    _ => false,
                };
                let known = match along_axes.take() {
                    _ if bends => HashMap::new(),
                    Some(axes) => axes.known,
                    // The finer grid has its products along the axes.
                    None if prop.directions_matter(records.newest.as_ref())? => HashMap::new(),
                    None => known_curvature(records.newest.as_ref(), half),
                };
                let mut found = if bends {
                    Vec::new()
                } else {
                    prop.jumps_between(newest_level, known, &periodic, &jumps, tol)?
                };
                if !found.is_empty() && jumps.len() + found.len() <= MOST_JUMPS {
                    split_at(&mut jumps, &mut found, half);
                    continue;
                }
                // A weak kink and a ripple shorter than the step shift the node
                // sums at every level, and a level more adds little. Half the step
                // takes most of both away. A corner keeps a quarter and is for the
                // caller to find.
                let helps = least <= HALF_STEP_GAIN * limit || with_half_the_step <= limit;
                if unresolved && finer.is_none() && helps {
                    finer = Some(least);
                    eprintln!(
                        "sector determinant: the curvature needs shorter steps, halving them"
                    );
                    continue;
                }
            }
        }
        if let Some((det, own)) = &fallback {
            let mut det = prop.with_noise(det.clone(), own, tol)?;
            // The noise of this grid says nothing about a value from another one.
            if explained && of_this_grid {
                // The rounding along the columns is no noise.
                let rounding = own[det.levels - 1].column_bar;
                det.noise = det.noise.max(det.bar - rounding);
            }
            return Ok(det);
        }
        if doubling >= options.unbounded_grid_doublings {
            return Err(SiError::sector(refusal));
        }
        doubling += 1;
        let next = coarse
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("coarse panel count overflowed"))?;
        eprintln!("sector determinant: uncertified table at {coarse} panels, doubling to {next}");
    }
}

/// Mass-weighted monodromy of one open segment, propagated with the same
/// Störmer rule as the periodic sector determinant.
///
/// `A = ∂q(τ)/∂q(0)`, `B = ∂q(τ)/∂p(0)`, `C = ∂p(τ)/∂q(0)`, `D = ∂p(τ)/∂p(0)`,
/// with `q = M^{1/2} x`. A negative `duration` is the analytic continuation
/// used in the inverted regime: the step reverses and the blocks follow.
#[derive(Debug, Clone)]
pub struct SegmentMonodromy {
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub d: Vec<f64>,
    /// Geometric tail of `ln|det B|` at the certified extrapolant.
    pub bar: f64,
    pub products: u64,
    /// Neville level at which half the gap fell inside `tol`.
    pub level: usize,
}

/// Coarse Störmer panel count.
///
/// The expansion in `(ω h)²` converges for `ω h < 2`. Half that radius is
/// `ω h ≤ 1`, which asks for `φ = ω|τ|` panels. On a constant curvature the
/// position block is `B = h sinh(nγ) / sinh γ` with `cosh γ = 1 + (ω h)²/2`
/// and `n h = |τ|`. Expanding `γ` gives
/// `Δ ln|B| = (ω h)² (φ coth φ / 24 + 1/8) + O((ω h)^4)`. That term is at
/// most `tol` once the count also includes
/// `φ sqrt((φ coth φ / 24 + 1/8) / tol)`. The panel count is the sum of the
/// two requirements. A phase of zero does not request a panel; the call
/// refuses instead of substituting a constant minimum. The Neville loop then
/// stops when the geometric tail of a contracting gap fits in `tol`, or
/// refuses when that tail cannot be certified.
pub(crate) fn coarse_panels(omega_max: f64, span: f64, tol: f64) -> Result<usize, SiError> {
    let phase = omega_max * span;
    if !(phase.is_finite() && phase >= 0.0 && tol.is_finite() && tol > 0.0) {
        return Err(SiError::value(
            "the monodromy phase and tolerance must be finite",
        ));
    }
    if phase == 0.0 {
        return Err(SiError::golden(GoldenRefusal::MissingPanel));
    }
    let weight = phase / phase.tanh();
    let coefficient = weight / 24.0 + 1.0 / 8.0;
    let from_error = phase * (coefficient / tol).sqrt();
    if !(weight.is_finite() && coefficient.is_finite() && from_error.is_finite()) {
        return Err(SiError::coarse(
            "the monodromy error target is not a panel count",
        ));
    }
    let need = phase + from_error;
    if need > usize::MAX as f64 {
        return Err(SiError::coarse(
            "the monodromy phase does not fit a panel count",
        ));
    }
    let coarse = need.ceil() as usize;
    if coarse == 0 {
        return Err(SiError::golden(GoldenRefusal::MissingPanel));
    }
    Ok(coarse)
}

/// Jacobi monodromy of `q'' = M^{-1/2} H(x(u)) M^{-1/2} q` on `[0, duration]`.
pub fn segment_monodromy<P: Pes>(
    orbit: &impl Fn(f64) -> Vec<f64>,
    masses: &[f64],
    duration: f64,
    omega_max: f64,
    pes: &mut P,
    tol: f64,
) -> Result<SegmentMonodromy, SiError> {
    let dim = masses.len();
    if dim == 0 || !(duration != 0.0 && duration.is_finite()) {
        return Err(SiError::value(
            "a segment monodromy needs a nonzero finite duration",
        ));
    }
    if !(omega_max.is_finite() && omega_max >= 0.0 && tol.is_finite() && tol > 0.0) {
        return Err(SiError::value(
            "a segment monodromy needs a nonnegative frequency and a positive tolerance",
        ));
    }
    let span = duration.abs();
    let coarse = coarse_panels(omega_max, span, tol)?;
    let mut h2: Vec<f64> = Vec::new();
    let mut table: Vec<Vec<f64>> = Vec::new();
    let mut log_table: Vec<f64> = Vec::new();
    let mut products = 0u64;
    let mut gaps = DiagonalGaps::holding_early();
    let mut held_flat: Option<Vec<f64>> = None;
    let mut level = 0usize;
    loop {
        level += 1;
        let steps = coarse.checked_mul(level).ok_or_else(|| {
            SiError::coarse("the monodromy panel count overflowed before the tolerance was met")
        })?;
        let (blocks, calls) = stormer_monodromy(orbit, masses, pes, duration, steps)?;
        products += calls;
        let log_b = signed_log_abs_det(&blocks.b, dim)?.0;
        let step = span / steps as f64;
        h2.push(step * step);
        let previous = log_table.first().copied();
        table.push(flatten_blocks(&blocks));
        log_table.push(log_b);
        let top = table.len() - 1;
        for i in (0..top).rev() {
            let factor = h2[top] / (h2[i] - h2[top]);
            let newer = table[i + 1].clone();
            for (slot, value) in table[i].iter_mut().zip(&newer) {
                *slot = value + (value - *slot) * factor;
            }
            log_table[i] = log_table[i + 1] + (log_table[i + 1] - log_table[i]) * factor;
        }
        if let Some(previous) = previous {
            let gap = (log_table[0] - previous).abs();
            let step = gaps.observe(gap, tol, level);
            let certified = match step {
                DiagonalStep::Certify {
                    bar,
                    level: certified,
                } => Some((bar, certified, table[0].clone())),
                DiagonalStep::CertifyHeld {
                    bar,
                    level: certified,
                } => Some((
                    bar,
                    certified,
                    held_flat.take().expect("the held monodromy"),
                )),
                DiagonalStep::Hold => {
                    held_flat = Some(table[0].clone());
                    None
                }
                DiagonalStep::NonFinite => {
                    return Err(SiError::sector(SectorRefusal::NonFiniteGap { level }));
                }
                DiagonalStep::Unbounded { floor } => {
                    return Err(SiError::sector(SectorRefusal::UnboundedGap {
                        level,
                        gap,
                        floor,
                    }));
                }
                DiagonalStep::Stall => {
                    return Err(SiError::golden(GoldenRefusal::MonodromyStalled { level }));
                }
                DiagonalStep::LevelLimit => {
                    return Err(SiError::sector(SectorRefusal::LevelLimit {
                        level,
                        gap,
                        tol,
                    }));
                }
                DiagonalStep::Continue => None,
            };
            if let Some((bar, certified, flat)) = certified {
                let width = dim * dim;
                let out = SegmentMonodromy {
                    a: flat[0..width].to_vec(),
                    b: flat[width..2 * width].to_vec(),
                    c: flat[2 * width..3 * width].to_vec(),
                    d: flat[3 * width..4 * width].to_vec(),
                    bar,
                    products,
                    level: certified,
                };
                if out.level == 0
                    || out.c.iter().any(|value| !value.is_finite())
                    || out.products == 0
                {
                    return Err(SiError::runtime(
                        "the segment monodromy momentum block is not finite",
                    ));
                }
                return Ok(out);
            }
        }
    }
}

struct RawBlocks {
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

fn flatten_blocks(blocks: &RawBlocks) -> Vec<f64> {
    let mut out = Vec::with_capacity(blocks.a.len() * 4);
    out.extend_from_slice(&blocks.a);
    out.extend_from_slice(&blocks.b);
    out.extend_from_slice(&blocks.c);
    out.extend_from_slice(&blocks.d);
    out
}

fn stormer_monodromy<P: Pes>(
    orbit: &impl Fn(f64) -> Vec<f64>,
    masses: &[f64],
    pes: &mut P,
    duration: f64,
    steps: usize,
) -> Result<(RawBlocks, u64), SiError> {
    let dim = masses.len();
    let cols = 2 * dim;
    let h = duration / steps as f64;
    let mut y = vec![0.0; dim * cols];
    let mut p = vec![0.0; dim * cols];
    for i in 0..dim {
        y[i * cols + i] = 1.0;
        p[i * cols + dim + i] = 1.0;
    }
    let mut calls = 0u64;
    let curvature = |pes: &mut P, u: f64, y: &[f64]| -> Result<Vec<f64>, SiError> {
        let x = orbit(u);
        if x.len() != dim {
            return Err(SiError::value("segment orbit dimension"));
        }
        if x.iter().any(|value| !value.is_finite()) {
            return Err(SiError::golden(GoldenRefusal::NonFiniteOrbit));
        }
        let mut out = vec![0.0; y.len()];
        let direction = |col: usize| -> Vec<f64> {
            (0..dim)
                .map(|row| y[row * cols + col] / masses[row].sqrt())
                .collect()
        };
        pes.expect_products(&mut (0..cols).map(|col| (x.clone(), direction(col))));
        for col in 0..cols {
            let hv = pes.product(&x, &direction(col))?;
            if hv.len() != dim {
                return Err(SiError::value("directional product length"));
            }
            for row in 0..dim {
                out[row * cols + col] = hv[row] / masses[row].sqrt();
            }
        }
        Ok(out)
    };
    let f0 = curvature(pes, 0.0, &y)?;
    calls += cols as u64;
    let mut prev = y.clone();
    for i in 0..y.len() {
        y[i] += h * p[i] + 0.5 * h * h * f0[i];
    }
    for n in 1..=steps {
        let u = h * n as f64;
        let f = curvature(pes, u, &y)?;
        calls += cols as u64;
        let mut next = vec![0.0; y.len()];
        for i in 0..y.len() {
            next[i] = 2.0 * y[i] - prev[i] + h * h * f[i];
        }
        if n == steps {
            for i in 0..p.len() {
                p[i] = (next[i] - prev[i]) / (2.0 * h);
            }
        } else {
            prev = std::mem::take(&mut y);
            y = next;
        }
    }
    for value in y.iter().chain(p.iter()) {
        if !value.is_finite() {
            return Err(SiError::runtime(
                "the segment monodromy left the finite range",
            ));
        }
    }
    let mut a = vec![0.0; dim * dim];
    let mut b = vec![0.0; dim * dim];
    let mut c = vec![0.0; dim * dim];
    let mut d = vec![0.0; dim * dim];
    for row in 0..dim {
        for col in 0..dim {
            a[row * dim + col] = y[row * cols + col];
            c[row * dim + col] = p[row * cols + col];
            b[row * dim + col] = y[row * cols + dim + col];
            d[row * dim + col] = p[row * cols + dim + col];
        }
    }
    Ok((RawBlocks { a, b, c, d }, calls))
}

/// `(ln|det|, sign)` by Gaussian elimination with partial pivoting.
pub fn signed_log_abs_det(a: &[f64], n: usize) -> Result<(f64, f64), SiError> {
    if a.len() != n * n {
        return Err(SiError::value("determinant dimension"));
    }
    if n == 0 {
        return Ok((0.0, 1.0));
    }
    let mut lu = a.to_vec();
    let mut sign = 1.0;
    let mut log_abs = 0.0;
    for k in 0..n {
        let mut pivot = k;
        let mut best = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let value = lu[i * n + k].abs();
            if value > best {
                best = value;
                pivot = i;
            }
        }
        if best.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(SiError::runtime("a fluctuation matrix is singular"));
        }
        if pivot != k {
            for j in 0..n {
                lu.swap(k * n + j, pivot * n + j);
            }
            sign = -sign;
        }
        let diag = lu[k * n + k];
        log_abs += diag.abs().ln();
        if diag < 0.0 {
            sign = -sign;
        }
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / diag;
            for j in (k + 1)..n {
                lu[i * n + j] -= factor * lu[k * n + j];
            }
        }
    }
    if !log_abs.is_finite() {
        return Err(SiError::runtime("a fluctuation determinant was not finite"));
    }
    Ok((log_abs, sign))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::noise_place;

    fn test_chirp_grid(beta: f64, panels: usize) -> ChirpGrid {
        let map = crate::chirp::ChirpMap::new(
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::FRAC_PI_2.sin(),
        )
        .expect("test chirp map");
        ChirpGrid::new(map, beta, panels).expect("test chirp grid")
    }

    fn drive(gaps: &[f64], tol: f64) -> DiagonalStep {
        drive_with(DiagonalGaps::new(), gaps, tol)
    }

    fn drive_open(gaps: &[f64], tol: f64) -> DiagonalStep {
        drive_with(DiagonalGaps::holding_early(), gaps, tol)
    }

    /// Independent copy of the largest of the last three successive ratios.
    fn largest_ratio(gaps: &[f64]) -> f64 {
        let mut best = 0.0;
        for pair in gaps[gaps.len() - 4..].windows(2) {
            let ratio = pair[1] / pair[0];
            if ratio > best {
                best = ratio;
            }
        }
        best
    }

    fn newest_tail(gaps: &[f64]) -> f64 {
        let ratio = largest_ratio(gaps);
        let latest = *gaps.last().expect("a gap");
        latest * ratio / (1.0 - ratio)
    }

    /// Independent copy of [`DiagonalGaps::next_gap`], from the coefficients.
    fn next_from_coefficients(gaps: &[f64]) -> f64 {
        let factorial = |n: usize| (1..=n).map(|i| i as f64).product::<f64>();
        let largest = (0..gaps.len())
            .rev()
            .take(3)
            .map(|i| gaps[i] * factorial(i + 1).powi(2))
            .fold(0.0, f64::max);
        largest / factorial(gaps.len() + 1).powi(2)
    }

    /// Everything the extrapolant at gap `held` moved since, plus the tail
    /// at the larger of the sub-one successive ratios and the decay rates
    /// from the held gap.
    fn held_bound(gaps: &[f64], held: usize) -> f64 {
        let mut rate = 0.0;
        for pair in gaps.windows(2) {
            let ratio = pair[1] / pair[0];
            if ratio >= 1.0 {
                break;
            }
            if ratio > rate {
                rate = ratio;
            }
        }
        for (j, gap) in gaps[held + 1..].iter().enumerate() {
            let decay = (gap / gaps[held]).powf(1.0 / (j + 1) as f64);
            if decay > rate {
                rate = decay;
            }
        }
        let moved: f64 = gaps[held + 1..].iter().sum();
        let latest = *gaps.last().expect("a gap");
        moved + latest * rate / (1.0 - rate)
    }

    fn advertised(tail: f64, gap: f64) -> f64 {
        let half = 0.5 * gap;
        if tail > half {
            tail
        } else {
            half
        }
    }

    fn drive_with(mut watch: DiagonalGaps, gaps: &[f64], tol: f64) -> DiagonalStep {
        let mut step = DiagonalStep::Continue;
        for (i, &gap) in gaps.iter().enumerate() {
            step = watch.observe(gap, tol, i + 2);
            if !matches!(step, DiagonalStep::Continue | DiagonalStep::Hold) {
                return step;
            }
        }
        step
    }

    /// A curvature `mean + wave cos(πτ/T)` on one leg of the half period `T`.
    fn waved_record(mean: f64, wave: f64, half: f64) -> CurvatureRecord {
        let steps = 64;
        let h = half / steps as f64;
        let at = |k: usize| mean + wave * (std::f64::consts::PI * k as f64 / steps as f64).cos();
        CurvatureRecord {
            sum: vec![mean * half],
            nodes: Some(vec![StretchNodes {
                stretch: Stretch {
                    start: 0.0,
                    h,
                    steps,
                    ends: [0.0, half],
                    clear: [0.0; 2],
                },
                values: (0..=steps).map(|k| vec![at(k)]).collect(),
            }]),
        }
    }

    /// `y` and `y'` at the half period for `y'' = (mean + wave cos(πτ/T)) y`.
    fn shot(mean: f64, wave: f64, half: f64, start: [f64; 2]) -> [f64; 2] {
        let steps = 2000;
        let h = half / f64::from(steps);
        let slope = |time: f64, y: [f64; 2]| {
            let omega = mean + wave * (std::f64::consts::PI * time / half).cos();
            [y[1], omega * y[0]]
        };
        let along = |y: [f64; 2], k: [f64; 2], by: f64| [y[0] + by * k[0], y[1] + by * k[1]];
        (0..steps).fold(start, |y, step| {
            let time = f64::from(step) * h;
            let first = slope(time, y);
            let second = slope(time + 0.5 * h, along(y, first, 0.5 * h));
            let third = slope(time + 0.5 * h, along(y, second, 0.5 * h));
            let fourth = slope(time + h, along(y, third, h));
            let sum = along(along(first, second, 2.0), along(fourth, third, 2.0), 1.0);
            along(y, sum, h / 6.0)
        })
    }

    /// The mean for which the lowest mode without a slope at the ends is at zero.
    fn mean_with_a_zero_mode(wave: f64, half: f64) -> f64 {
        // The next mode is five times as far below `wave` where the well is deep.
        let below = std::f64::consts::PI * (0.5 * wave).sqrt() / half;
        let (mut low, mut high) = ((wave - 3.0 * below).max(0.0), wave);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if shot(middle, wave, half, [1.0, 0.0])[1] > 0.0 {
                high = middle;
            } else {
                low = middle;
            }
        }
        high
    }

    /// Where the curvature varies, its mean does not show that a mode is close to
    /// zero. The response is at least the slope of the exact determinants.
    #[test]
    fn a_soft_mode_carries_its_response() -> Result<(), SiError> {
        let problem = SectorProblem {
            dim: 1,
            ..pair_problem(false)
        };
        let half = 0.5 * problem.beta;
        let wave = 4.0 / (half * half);
        let zero = mean_with_a_zero_mode(wave, half);
        let logs = |mean: f64| {
            let neumann = shot(mean, wave, half, [1.0, 0.0])[1];
            let dirichlet = shot(mean, wave, half, [0.0, 1.0])[0];
            0.5 * (neumann.abs().ln() + dirichlet.abs().ln())
        };
        for lowest in [0.3, 0.1, 0.03, 0.01] {
            let mean = zero + lowest / (half * half);
            let change = 1.0e-3 * lowest;
            let exact = (logs(mean + change) - logs(mean - change)) / (2.0 * change * half);
            let record = waved_record(mean, wave, half);
            let sums = [record.sum.clone()];
            let response = Response::to(&sums, Some(&record), Grid::Uniform, None, &problem)?
                .expect("finite sums");
            let (all, mean_alone) = (response.of(&[1.0])?, response.at_the_mean().of(&[1.0])?);
            assert!(
                all >= exact && all <= 5.0 * exact,
                "{lowest}: {all} {exact}"
            );
            assert!(mean_alone < 0.7 * exact, "{lowest}: {mean_alone} {exact}");
        }
        Ok(())
    }

    /// A cold path binds its lowest mode in a narrow place. The mode responds more
    /// than the mean curvature also where its eigenvalue is far above one.
    #[test]
    fn a_mode_of_a_cold_path_carries_its_response() -> Result<(), SiError> {
        let problem = SectorProblem {
            dim: 1,
            ..pair_problem(false)
        };
        let half = 0.5 * problem.beta;
        for depth in [3.0e2, 3.0e3, 1.2e4] {
            let wave = depth / (half * half);
            let zero = mean_with_a_zero_mode(wave, half);
            for lowest in [-2.0, -0.1, 0.1, 0.9, 2.0, 5.0, 20.0] {
                let mean = zero + lowest / (half * half);
                // A shift at the end changes the slope there by the value.
                let [value, slope] = shot(mean, wave, half, [1.0, 0.0]);
                let exact = 0.5 * (value / slope).abs();
                let record = waved_record(mean, wave, half);
                let sums = [record.sum.clone()];
                let response = Response::to(&sums, Some(&record), Grid::Uniform, None, &problem)?
                    .expect("finite sums");
                let mean_alone = response.at_the_mean().of(&[1.0])?;
                // The unstable mode is held apart from what decides.
                assert_eq!(response.whole.is_some(), lowest < 0.0);
                let whole = response.whole.as_deref().map(|whole| &whole.response);
                let all = whole.unwrap_or(&response).of(&[1.0])?;
                assert!(lowest > 0.0 || response.of(&[1.0])? < 0.5 * all);
                assert!(
                    all >= 0.9 * exact && all <= 1.5 * exact,
                    "{depth} {lowest}: {all} {exact}"
                );
                assert!(
                    mean_alone < 0.5 * exact,
                    "{depth} {lowest}: {mean_alone} {exact}"
                );
            }
        }
        Ok(())
    }

    /// The defect that decides on a table does not have the unstable mode, and without
    /// the samples of the levels the two parts add up to the defect with it.
    #[test]
    fn the_unstable_mode_adds_to_the_defect_and_decides_nothing() -> Result<(), SiError> {
        let problem = SectorProblem {
            dim: 1,
            ..pair_problem(false)
        };
        let half = 0.5 * problem.beta;
        let wave = 3.0e3 / (half * half);
        let nodes = [1.0, 0.25, 0.0625];
        for lowest in [-2.0, 2.0] {
            let mean = mean_with_a_zero_mode(wave, half) + lowest / (half * half);
            let record = waved_record(mean, wave, half);
            let sum = record.sum[0];
            let sums = [1.3, 1.1, 1.0].map(|factor| vec![factor * sum]);
            let response = Response::to(&sums, Some(&record), Grid::Uniform, None, &problem)?;
            let unsampled = || CurvatureRecord {
                sum: vec![sum],
                nodes: None,
            };
            let records = LevelRecords {
                earlier: vec![unsampled(), unsampled()],
                newest: Some(unsampled()),
            };
            let levels = GridLevels {
                records: &records,
                grid: Grid::Uniform,
                quarter_reflection: None,
            };
            let own =
                defect_of_the_unstable_mode(&nodes, &sums, response.as_ref(), &levels, &problem)?;
            let decides = defect_of(&nodes, &sums, false, response.as_ref(), 1.0)?;
            let response = response.expect("finite sums");
            let Some(whole) = response.whole.as_deref() else {
                assert!(lowest > 0.0 && own == 0.0, "{lowest}: {own}");
                continue;
            };
            let all = defect_of(&nodes, &sums, false, Some(&whole.response), 1.0)?;
            assert!(own > decides, "{lowest}: {own} {decides}");
            assert!((own + decides - all).abs() < 1.0e-12 * all);
        }
        Ok(())
    }

    /// The eigenvalue of the unstable mode falls below the error of the samples on a
    /// cold path. The mode is then still the velocity, whatever sign the samples give the
    /// eigenvalue, and the frequency at rest stands in for it.
    #[test]
    fn the_unstable_mode_is_known_by_the_velocity() -> Result<(), SiError> {
        // The curvature along the velocity `sech(rate (t − ½))`, with `t` from 0 to 1.
        let found = |rate: f64, error: f64| -> Result<SoftModes, SiError> {
            let mut problem = SectorProblem {
                dim: 1,
                ..pair_problem(false)
            };
            let half = 0.5 * problem.beta;
            problem.dirichlet = SectorModes {
                psi: vec![1.0],
                psi_dot: vec![0.0],
                norm: vec![2.0 * half / rate],
                count: 1,
            };
            let mut record = waved_record(0.0, 0.0, half);
            let nodes = record.nodes.as_mut().expect("nodes");
            let StretchNodes { stretch, values } = &mut nodes[0];
            (stretch.steps, stretch.h) = (1000, half / 1000.0);
            *values = (0..=1000)
                .map(|n| {
                    let bound = (rate * (f64::from(n) / 1000.0 - 0.5))
                        .cosh()
                        .powi(2)
                        .recip();
                    vec![(rate * rate * (1.0 - 2.0 * bound) + error) / (half * half)]
                })
                .collect();
            let ends = 0.5 * (values[0][0] + values[1000][0]);
            let sum = stretch.h * (values.iter().map(|value| value[0]).sum::<f64>() - ends);
            soft_modes(&[sum], Some(&record), None, &problem)
        };
        for rate in [30.0, 60.0, 120.0] {
            for error in [-1.0e-6, -1.0e-9, 0.0, 1.0e-9, 1.0e-6] {
                let soft = found(rate, error)?;
                assert!(soft.modes.is_empty(), "{rate} {error}: {:?}", soft.modes);
                let (largest, own) = soft.own.expect("the unstable mode");
                assert!(
                    (own.eigenvalue / rate - 1.0).abs() < 0.01,
                    "{rate}: {}",
                    own.eigenvalue
                );
                // `ψ²/ω` with `ψ² = ω/2` at the crossing.
                let response = largest[0] * largest[0];
                assert!(
                    (2.0 * response - 1.0).abs() < 0.07,
                    "{rate} {error}: {response}"
                );
            }
        }
        // This path does not come to rest, and its eigenvalue is well above the error.
        let (_, own) = found(8.0, 0.0)?.own.expect("the unstable mode");
        assert!(own.velocity.is_some());
        assert!(
            own.eigenvalue > 1.0e-2 && own.eigenvalue < 1.0,
            "{}",
            own.eigenvalue
        );
        Ok(())
    }

    /// A narrow bump in the middle of the half period, with the integral of its square one.
    fn crossing(time: f64) -> f64 {
        let width = 0.05;
        ((time - 0.5) / width).cosh().recip() / (2.0 * width).sqrt()
    }

    /// [`crossing`] as the unstable mode of a path, and as its velocity if that is `known`.
    fn mode_of_the_crossing(known: bool) -> OwnMode {
        let points = 4000;
        let parts = |sector: Boundary| -> Vec<f64> {
            (0..120)
                .map(|k| {
                    let at = |n: usize| (n as f64 + 0.5) / points as f64;
                    let values = (0..points).map(|n| sector.at(k, at(n)) * crossing(at(n)));
                    values.sum::<f64>() / points as f64
                })
                .collect()
        };
        OwnMode {
            sector: Boundary::Neumann,
            parts: parts(Boundary::Neumann),
            velocity: known.then(|| parts(Boundary::Dirichlet)),
            eigenvalue: 0.01,
        }
    }

    /// What `mode` makes of a `curvature` over the times from 0 to 1 on five levels of
    /// a uniform grid, and the error of the extrapolant that the node sums leave.
    fn defect_and_error(
        mode: &OwnMode,
        curvature: &dyn Fn(f64) -> f64,
        mirrored: bool,
    ) -> Result<(f64, f64), SiError> {
        let problem = SectorProblem {
            dim: 1,
            ..pair_problem(false)
        };
        let half = 0.5 * problem.beta;
        let sample = |steps: usize| {
            let mut record = CurvatureRecord::new(1);
            let legs: &[(f64, f64)] = if mirrored {
                &[(0.0, 1.0)]
            } else {
                &[(0.0, 1.0), (half, -1.0)]
            };
            for &(start, ahead) in legs {
                let h = ahead * half / (2 * steps) as f64;
                let stretch = Stretch {
                    start,
                    h,
                    steps,
                    ends: [start, 0.5 * half],
                    clear: [0.0; 2],
                };
                record.nodes.iter_mut().for_each(|nodes| {
                    nodes.push(StretchNodes {
                        stretch,
                        values: Vec::new(),
                    });
                });
                for n in 0..=steps {
                    let weight = h.abs() * if n == 0 || n == steps { 0.5 } else { 1.0 };
                    record.add(weight, vec![curvature((start + h * n as f64) / half)]);
                }
            }
            record
        };
        let mut records = LevelRecords::default();
        (1..=5).for_each(|level| records.push(Some(sample(16 * level))));
        let nodes: Vec<f64> = (1..=5)
            .map(|level| f64::from(level * level).recip())
            .collect();
        let reflection = [1.0];
        let levels = GridLevels {
            records: &records,
            grid: Grid::Uniform,
            quarter_reflection: mirrored.then_some(&reflection[..]),
        };
        let defect = mode.defect(&nodes, &levels, &problem)?.expect("samples");
        let sum = |steps: usize| -> f64 {
            let at = |n: usize| n as f64 / steps as f64;
            let inside = (1..steps).map(|n| curvature(at(n)) * crossing(at(n)).powi(2));
            half * inside.sum::<f64>() / steps as f64
        };
        let levels = (1..=5).map(|level| sum(32 * level));
        let extrapolated: f64 = extrapolation_weights(&nodes)
            .zip(levels)
            .map(|(w, s)| w * s)
            .sum();
        let error = 0.5 * half * (extrapolated - sum(400_000)).abs() / mode.eigenvalue;
        Ok((defect, error))
    }

    /// The mode sees a jump of the curvature with all of its response, wherever it is.
    /// What it shares with the velocity of the orbit, the even sector takes off.
    #[test]
    fn the_unstable_mode_is_charged_for_what_the_velocity_does_not_share() -> Result<(), SiError> {
        let (alone, beside) = (mode_of_the_crossing(false), mode_of_the_crossing(true));
        let smooth = |time: f64| 3.0 * (std::f64::consts::TAU * time).cos();
        let (nothing, _) = defect_and_error(&alone, &smooth, false)?;
        let mut largest = 0.0_f64;
        for place in 0..40 {
            let jump = |time: f64| {
                if time > 0.45 + 0.0037 * f64::from(place) {
                    1.0
                } else {
                    0.0
                }
            };
            let (defect, error) = defect_and_error(&alone, &jump, false)?;
            assert!(defect >= error, "{place}: {defect} {error}");
            assert!(nothing < 1.0e-3 * defect, "{place}: {nothing} {defect}");
            let (shared, _) = defect_and_error(&beside, &jump, false)?;
            assert!(shared < 1.0e-3 * defect, "{place}: {shared} {defect}");
            largest = largest.max(error);
        }
        assert!(largest > 1.0, "{largest}");
        Ok(())
    }

    /// Two stretches that meet in the middle of a narrow mode, at a corner. Only a jump in
    /// the last step costs something there, not how fast the mode itself changes.
    #[test]
    fn the_ends_charge_a_jump_and_not_the_shape_of_the_unstable_mode() -> Result<(), SiError> {
        let mode = mode_of_the_crossing(false);
        let problem = SectorProblem {
            dim: 1,
            ..pair_problem(false)
        };
        let half = 0.5 * problem.beta;
        let ends = |curvature: &dyn Fn(f64) -> f64| {
            let mut record = CurvatureRecord::new(1);
            record.nodes = Some(
                [(0.0, 50), (half, 60)]
                    .map(|(start, steps)| {
                        let h = (0.5 * half - start) / f64::from(steps);
                        let time = |n: i32| (start + h * f64::from(n)) / half;
                        StretchNodes {
                            stretch: Stretch {
                                start,
                                h,
                                steps: steps as usize,
                                ends: [start, 0.5 * half],
                                clear: [0.0; 2],
                            },
                            values: (0..=steps).map(|n| vec![curvature(time(n))]).collect(),
                        }
                    })
                    .into(),
            );
            mode.misfit_of_the_ends(Some(&record), None, false, &problem)
        };
        let corner = |time: f64| (3.0 * time).cos() + 20.0 * (time - 0.5).abs();
        let without = ends(&corner)?.error(&[1.0]);
        let step = 0.01;
        for part in [0.1, 0.5, 0.9] {
            let from = 0.5 - part * step;
            let jump = |time: f64| corner(time) + f64::from(u8::from(time > from));
            let with = ends(&jump)?.error(&[1.0]);
            // The sum has the node of the corner with half of the step.
            let shift = half * (part - 0.5).abs() * step * crossing(0.5).powi(2);
            let error = mode.charge(shift, half);
            assert!(with >= error, "{part}: {with} {error}");
            assert!(without < 1.0e-6 * with, "{part}: {without} {with}");
        }
        Ok(())
    }

    /// On a path that is its own mirror image every level has a node at the mirror
    /// plane. The extrapolation takes off what a corner there does, but not a jump
    /// beside it.
    #[test]
    fn a_corner_on_the_mirror_plane_is_not_charged_to_the_unstable_mode() -> Result<(), SiError> {
        let mode = mode_of_the_crossing(false);
        let corner = |time: f64| 20.0 * (time - 0.5).abs();
        let (through, _) = defect_and_error(&mode, &corner, false)?;
        let (mirrored, error) = defect_and_error(&mode, &corner, true)?;
        assert!(mirrored >= error, "{mirrored} {error}");
        assert!(mirrored < 0.02 * through, "{mirrored} {through}");
        for place in 0..40 {
            let away = 0.0011 + 0.0037 * f64::from(place);
            let jump = |time: f64| if (time - 0.5).abs() < away { 1.0 } else { 0.0 };
            let (defect, error) = defect_and_error(&mode, &jump, true)?;
            assert!(defect >= error, "{place}: {defect} {error}");
        }
        Ok(())
    }

    /// With many directions the waves can be too few for a narrow mode. What they
    /// give for its eigenvalue says nothing, and it is left to the mean curvature.
    #[test]
    fn a_mode_that_the_waves_miss_does_not_carry_the_response() -> Result<(), SiError> {
        let dim = MOST_SOFT_UNKNOWNS / LEAST_SOFT_WAVES;
        let problem = SectorProblem {
            dim,
            ..pair_problem(false)
        };
        let half = 0.5 * problem.beta;
        let wave = 1.2e4 / (half * half);
        let mean = mean_with_a_zero_mode(wave, half) + 0.1 / (half * half);
        let mut record = waved_record(mean, wave, half);
        // The other directions are stiff and do not vary.
        let spread = |first: f64, other: f64| {
            let mut matrix = vec![0.0; dim * dim];
            matrix
                .iter_mut()
                .step_by(dim + 1)
                .for_each(|own| *own = other);
            matrix[0] = first;
            matrix
        };
        record.sum = spread(record.sum[0], 4.0 * wave * half);
        for stretch in record.nodes.iter_mut().flatten() {
            for value in &mut stretch.values {
                *value = spread(value[0], 4.0 * wave);
            }
        }
        let sums = [record.sum.clone()];
        let response = Response::to(&sums, Some(&record), Grid::Uniform, None, &problem)?
            .expect("finite sums");
        let shift = spread(1.0, 0.0);
        assert_eq!(response.of(&shift)?, response.at_the_mean().of(&shift)?);
        Ok(())
    }

    /// The waves can miss a mode close to zero on every grid.
    #[test]
    fn a_response_without_soft_modes_keeps_the_factor_of_the_mean() -> Result<(), SiError> {
        let mean = Response::new(&[4.0], 1.0, &[])?;
        let (nodes, sums) = ([1.0, 0.25, 0.0625], [vec![1.3], vec![1.1], vec![1.0]]);
        for divided in [false, true] {
            let bare = shifts_of_the_sums(&nodes, &sums, divided, |shift| mean.of(shift))?;
            let defect = curvature_defect(&nodes, &sums, divided, &mean)?;
            assert!(bare > 0.0);
            assert_eq!(defect, MEAN_DEFECT_MARGIN * bare, "{divided}");
        }
        Ok(())
    }

    #[test]
    fn a_dip_at_the_ends_does_not_end_a_table_that_falls() {
        let run = |rows: &[[f64; 2]]| {
            let mut steady = SteadyFall::default();
            let falls = rows.iter().enumerate();
            let falls = falls
                .map(|(level, &[inside, ends])| steady.falls(level, inside + ends, ends, 5.0e-5));
            falls.collect::<Vec<bool>>()
        };
        // From a barrier with one corner: the second level hits the value by chance.
        let dip = run(&[
            [1.0e-3, 5.8e-3],
            [1.0e-5, 8.2e-4],
            [2.0e-5, 1.5e-3],
            [1.0e-5, 4.0e-4],
        ]);
        assert_eq!(dip, [true; 4]);
        // A part that stays is no dip.
        let stays = run(&[[1.0e-5, 1.0e-3]; 5]);
        assert_eq!(stays, [true, true, true, true, false]);
        // The nodes inside have no predictions to choose from.
        assert_eq!(run(&[[1.0e-3, 0.0], [2.0e-3, 0.0]]), [true, false]);
        assert_eq!(run(&[[1.0e-3, 1.0e-3], [2.0e-3, 1.0e-4]]), [true, false]);
        // The rest rises, and the whole falls.
        assert_eq!(run(&[[4.0e-5, 4.61e-3], [7.0e-5, 4.22e-3]]), [true, true]);
    }

    #[test]
    fn a_jump_beside_the_end_of_a_stretch_is_seen_there() -> Result<(), SiError> {
        let response = Response {
            frame: Array2::from_elem((1, 1), 1.0),
            ends: EndMisfit::default(),
            end_jumps: EndMisfit::default(),
            whole: None,
        };
        let mut record = waved_record(1.0, 0.5, 1.0);
        let smooth = misfit_at_the_ends(Some(&record), 1.0, None, |shift, _| response.of(shift))?;
        assert!(smooth.jump < 1.0e-8, "{}", smooth.jump);
        let jump = 0.1;
        for ends in 1..=2 {
            let nodes = record.nodes.as_mut().expect("nodes");
            let values = &mut nodes[0].values;
            let at = if ends == 1 { 0 } else { values.len() - 1 };
            values[at][0] += jump;
            let misfit =
                misfit_at_the_ends(Some(&record), 1.0, None, |shift, _| response.of(shift))?.jump;
            let whole = f64::from(ends) * response.of(&[jump])? / 64.0;
            assert!((misfit - whole).abs() < 0.05 * whole, "{misfit} {whole}");
        }
        Ok(())
    }

    /// Products from differences of forces shift the node of a corner alone.
    #[test]
    fn a_shifted_node_at_a_corner_is_no_jump() -> Result<(), SiError> {
        let response = Response {
            frame: Array2::from_elem((1, 1), 1.0),
            ends: EndMisfit::default(),
            end_jumps: EndMisfit::default(),
            whole: None,
        };
        let unit = response.of(&[1.0])?;
        let (steps, h, change) = (32, 1.0 / 64.0, 0.1);
        let of = |shift: f64, jump: f64| {
            let leg = |start: f64, h: f64, before: f64| {
                let at = |k: usize| 1.0 + 0.5 * h.abs() * (steps - k) as f64 + before;
                let mut values: Vec<Vec<f64>> = (0..=steps).map(|k| vec![at(k)]).collect();
                values[steps] = vec![1.0 + shift];
                let stretch = Stretch {
                    start,
                    h,
                    steps,
                    ends: [start, 0.5],
                    clear: [0.0; 2],
                };
                StretchNodes { stretch, values }
            };
            let record = CurvatureRecord {
                sum: vec![1.0],
                nodes: Some(vec![leg(0.0, h, jump), leg(1.0, -h, 0.0)]),
            };
            misfit_at_the_ends(Some(&record), 1.0, None, |shift, _| response.of(shift))
        };
        let whole = h * change * unit;
        let node = of(change, 0.0)?;
        assert!(node.jump < 1.0e-9 * whole, "{}", node.jump / whole);
        assert!((node.node / whole - 1.0).abs() < 1.0e-9);
        let jump = of(0.0, change)?;
        assert!((jump.jump / whole - 1.0).abs() < 1.0e-9);
        assert!(jump.node < 1.0e-9 * whole, "{}", jump.node / whole);

        // Every level has the shift with a step of its own.
        let nodes: Vec<f64> = (1..=6)
            .map(|level| (6.0 * h / f64::from(level)).powi(2))
            .collect();
        let error: f64 = (extrapolation_weights(&nodes).zip(&nodes))
            .map(|(weight, node)| weight * node.sqrt() * change * unit)
            .sum();
        assert!((node.error(&nodes) / error.abs() - 1.0).abs() < 1.0e-6);
        Ok(())
    }

    /// The curvature dips over a few steps where the legs meet. One side alone does
    /// not predict it there, and a jump beside that place still shows in full.
    #[test]
    fn a_dip_where_the_legs_meet_is_no_jump() -> Result<(), SiError> {
        let response = Response {
            frame: Array2::from_elem((1, 1), 1.0),
            ends: EndMisfit::default(),
            end_jumps: EndMisfit::default(),
            whole: None,
        };
        let leg = |start: f64, steps: usize, jump: f64| {
            let h = (0.5 - start) / steps as f64;
            let at = |k: usize| 1.0 - 2.0 * (-((steps - k) as f64 * h / 0.14).powi(2)).exp();
            let mut values: Vec<Vec<f64>> = (0..=steps).map(|k| vec![at(k)]).collect();
            for value in &mut values[..steps] {
                value[0] += jump;
            }
            let stretch = Stretch::new(start, h, steps);
            StretchNodes { stretch, values }
        };
        let of = |legs: Vec<StretchNodes>, smooth| {
            let record = CurvatureRecord {
                sum: vec![1.0],
                nodes: Some(legs),
            };
            misfit_at_the_ends(Some(&record), 1.0, smooth, |shift, _| response.of(shift))
        };
        let smooth = |reflection| {
            Some(SmoothMatch {
                at: 0.5,
                reflection,
            })
        };
        let (steps, others, jump) = (14, 10, 0.1);
        let whole = 0.5 / others as f64 * response.of(&[jump])?;
        let both = |first, second| vec![leg(0.0, steps, first), leg(1.0, others, second)];
        let one_sided = of(both(0.0, 0.0), None)?.jump;
        assert!(one_sided > 0.2 * whole, "{}", one_sided / whole);
        let found = of(both(0.0, 0.0), smooth(None))?;
        assert!(found.jump < 0.02 * whole, "{}", found.jump / whole);
        assert!(found.node < 0.02 * whole, "{}", found.node / whole);
        for jump in [-jump, jump] {
            // The nodes of the shorter steps have the larger share.
            for (first, second, most) in [(jump, 0.0, 2.2), (0.0, jump, 1.1)] {
                let found = of(both(first, second), smooth(None))?.jump / whole;
                assert!(found > 0.9 && found < most, "{first} {second}: {found}");
            }
        }

        // Only the first leg, whose image the second one is.
        let reflection = [-1.0];
        let whole = 0.5 / steps as f64 * response.of(&[jump])?;
        let alone = |jump: f64| vec![leg(0.0, steps, jump)];
        let found = of(alone(0.0), smooth(Some(&reflection[..])))?.jump;
        assert!(found < 0.02 * whole, "{}", found / whole);
        let found = of(alone(jump), smooth(Some(&reflection[..])))?.jump / whole;
        assert!((found - 1.0).abs() < 0.05, "{found}");
        Ok(())
    }

    #[test]
    fn a_jump_left_in_a_divided_grid_is_charged_at_least_its_error() -> Result<(), SiError> {
        let response = Response {
            frame: Array2::from_elem((1, 1), 1.0),
            ends: EndMisfit::default(),
            end_jumps: EndMisfit::default(),
            whole: None,
        };
        for levels in 3..=13 {
            let nodes: Vec<f64> = (1..=levels).map(|k| f64::from(k).powi(-2)).collect();
            for place in 1..2000 {
                let at = f64::from(place) / 667.0;
                // What a unit step at `at` coarse panels does to the sums.
                let shift = |k: i32| (0.5 - (at * f64::from(k)).fract()) / f64::from(k);
                let sums: Vec<Vec<f64>> = (1..=levels).map(|k| vec![shift(k)]).collect();
                let extrapolated: f64 = extrapolation_weights(&nodes)
                    .zip(&sums)
                    .map(|(weight, sum)| weight * sum[0])
                    .sum();
                let defect = curvature_defect(&nodes, &sums, true, &response)?;
                let error = CURVATURE_DEFECT_MARGIN * response.of(&[extrapolated])?;
                assert!(defect >= error, "{levels} {at}: {defect} {error}");
                let jump = Jump {
                    at,
                    before: at,
                    after: at,
                    clear: 0.0,
                    error: 0.0,
                    most: 0.5 * CURVATURE_DEFECT_MARGIN / f64::from(levels)
                        * response.of(&[1.0])?,
                };
                let finest = f64::from(levels).powi(-2);
                let most = error_of_jumps_inside(&nodes, finest, &[jump]);
                assert!(most >= error, "{levels} {at}: {most} {error}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_non_finite_gap_is_not_a_bound() {
        assert!(matches!(
            drive(&[1.0, 0.2, f64::NAN], 5.0e-5),
            DiagonalStep::NonFinite
        ));
    }

    #[test]
    fn levels_two_and_three_do_not_certify() {
        assert!(matches!(drive(&[1.0e-8], 5.0e-5), DiagonalStep::Continue));
        assert!(matches!(
            drive(&[1.0, 1.0e-5], 5.0e-5),
            DiagonalStep::Continue
        ));
        assert!(matches!(
            drive(&[1.0, 1.0e-5, 1.0e-10], 5.0e-5),
            DiagonalStep::Continue
        ));
    }

    /// Level-3 Störmer witness. Half the held gap is `4.988264e-5`, and the
    /// true error of that extrapolant is `5.313735e-5`. The next gap is
    /// `5.228191e-5`, so the movement alone is outside `5e-5` and the value
    /// is refused without waiting for more ratios.
    #[test]
    fn an_open_segment_does_not_hold_a_level_three_gap_whose_bar_exceeds_tolerance() {
        let gaps = [2.632431e-1, 9.976528e-5, 5.228191e-5];
        assert!(matches!(
            drive_open(&gaps, 5.0e-5),
            DiagonalStep::Unbounded { .. }
        ));
    }

    #[test]
    fn an_open_segment_holds_an_early_gap_when_the_charged_bar_fits() {
        let gaps = [1.0, 4.0e-8, 1.0e-12, 1.0e-14, 1.0e-16];
        match drive_open(&gaps, 5.0e-8) {
            DiagonalStep::CertifyHeld { bar, level } => {
                let bound = held_bound(&gaps, 1);
                assert_eq!(level, 3);
                assert_eq!(bar.to_bits(), advertised(bound, gaps[1]).to_bits());
                assert!(bar <= 5.0e-8);
            }
            other => panic!("the early gap must be held with the charged bar, got {other:?}"),
        }
    }

    /// The held value is charged with every later gap, not only the last.
    /// Here the half held gap is small, so the stored bar is that sum plus
    /// the tail.
    #[test]
    fn an_early_hold_charges_every_gap_after_it() {
        let gaps = [1.0, 2.0e-9, 1.0e-9, 4.0e-10, 1.6e-10];
        let bound = held_bound(&gaps, 1);
        assert!(bound > 0.5 * gaps[1]);
        assert!(bound > gaps[4] + newest_tail(&gaps));
        match drive_open(&gaps, 5.0e-8) {
            DiagonalStep::CertifyHeld { bar, level } => {
                assert_eq!(level, 3);
                assert_eq!(bar.to_bits(), bound.to_bits());
            }
            other => panic!("the early gap must be held with the summed bar, got {other:?}"),
        }
        let moved: f64 = gaps[2..].iter().sum();
        assert!(0.5 * gaps[1] <= 1.65e-9 && moved <= 1.65e-9);
        assert!(bound > 1.65e-9);
        assert!(matches!(
            drive_open(&gaps, 1.65e-9),
            DiagonalStep::Unbounded { .. }
        ));
    }

    /// A slow successive ratio after a hold is charged even when every decay
    /// rate from the held gap is fast: `0.1`, `0.9`, `0.9` charges `0.9`, not
    /// the decay rate `0.43` of the newest gap.
    #[test]
    fn an_early_hold_charges_a_slow_successive_ratio() {
        let gaps = [1.0_f64, 1.0e-5, 1.0e-6, 9.0e-7, 8.1e-7];
        let (older, newer) = (gaps[3] / gaps[2], gaps[4] / gaps[3]);
        let ratio = if newer > older { newer } else { older };
        let decay = (gaps[4] / gaps[1]).powf(1.0 / 3.0);
        assert!(decay < 0.5 && ratio > 0.85);
        let moved = gaps[2] + gaps[3] + gaps[4];
        let bound = moved + gaps[4] * ratio / (1.0 - ratio);
        let fast = moved + gaps[4] * decay / (1.0 - decay);
        assert!(fast <= 5.0e-6 && bound > 5.0e-6);
        assert!(matches!(
            drive_open(&gaps, 5.0e-6),
            DiagonalStep::Unbounded { .. }
        ));
        match drive_open(&gaps, 1.1e-5) {
            DiagonalStep::CertifyHeld { bar, level } => {
                assert_eq!(level, 3);
                assert_eq!(bar.to_bits(), bound.to_bits());
            }
            other => panic!("the held gap must certify on the slow ratio, got {other:?}"),
        }
    }

    /// One ratio after a hold is not evidence. The open segment waits for
    /// three later gaps even when the held value has barely moved.
    #[test]
    fn an_early_hold_waits_for_three_ratios() {
        assert!(matches!(
            drive_open(&[1.0, 4.0e-8, 1.0e-12], 5.0e-8),
            DiagonalStep::Continue
        ));
        assert!(matches!(
            drive_open(&[4.0e-8, 1.0e-12, 1.0e-14], 5.0e-8),
            DiagonalStep::Continue
        ));
        assert!(matches!(
            drive_open(&[4.0e-8, 1.0e-12, 1.0e-14, 1.0e-16], 5.0e-8),
            DiagonalStep::CertifyHeld { level: 2, .. }
        ));
    }

    /// A later gap at or above the held gap leaves no rate below one.
    #[test]
    fn an_early_hold_refuses_a_later_gap_at_the_held_gap() {
        assert!(matches!(
            drive_open(&[1.0, 4.0e-8, 1.0e-12, 4.0e-8, 1.0e-14], 1.0e-6),
            DiagonalStep::Unbounded { .. }
        ));
        assert!(matches!(
            drive_open(&[1.0, 4.0e-8, 5.0e-8, 1.0e-12, 1.0e-14], 1.0e-6),
            DiagonalStep::Unbounded { .. }
        ));
    }

    /// Roundoff after a level-3 hold: the gaps repeat and then rise. Those
    /// steps are not contractions, so they do not set the rate, and the
    /// decay from the held gap still certifies the value. A repeat read as
    /// a ratio of one would leave an infinite tail.
    #[test]
    fn an_early_hold_charges_a_roundoff_rise() {
        let gaps = [1.0, 4.0e-8, 1.0e-12, 1.0e-12, 1.0e-11];
        let bound = held_bound(&gaps, 1);
        let moved: f64 = gaps[2..].iter().sum();
        assert!(bound > moved && bound < 5.0e-8);
        match drive_open(&gaps, 5.0e-8) {
            DiagonalStep::CertifyHeld { bar, level } => {
                assert_eq!(level, 3);
                assert_eq!(bar.to_bits(), advertised(bound, gaps[1]).to_bits());
            }
            other => panic!("a roundoff rise below the held gap must be charged, got {other:?}"),
        }
        assert_eq!(
            held_contraction_ratio(&gaps[..4], 1, gaps[4]).map(f64::to_bits),
            Some((gaps[4] / gaps[1]).powf(1.0 / 3.0).to_bits())
        );
        assert_eq!(held_contraction_ratio(&gaps[..1], 1, 1.0e-12), None);
    }

    /// `[1, 0.1, 0.11, 0.099]` rises from `0.1` to `0.11` and then contracts
    /// by `0.9`. Stopping at the rise certified the hold with bar `0.5`.
    /// The `0.9` is checked, so the tail is `1.2` and a tolerance of `0.5`
    /// refuses. A window whose ratios all contract still certifies.
    #[test]
    fn an_early_hold_checks_every_ratio_in_the_window() {
        let gaps = [1.0, 0.1, 0.11, 0.099];
        let slow = gaps[3] / gaps[2];
        let true_remainder = gaps[1] + gaps[2] + gaps[3] / (1.0 - slow);
        assert!((slow - 0.9_f64).abs() < 1e-12);
        assert!((true_remainder - 1.2_f64).abs() < 1e-12);
        let ratio = held_contraction_ratio(&gaps[..3], 0, gaps[3]).expect("the 0.9 is a ratio");
        assert!(ratio + 1e-12 >= slow);
        let covered = gaps[1] + gaps[2] + gaps[3] + gaps[3] * ratio / (1.0 - ratio);
        assert!(covered + 1e-12 >= true_remainder);
        match drive_open(&gaps, 0.5) {
            DiagonalStep::Unbounded { .. } => {}
            DiagonalStep::CertifyHeld { bar, .. } => {
                assert!(
                    bar >= true_remainder,
                    "bar {bar} does not cover the 1.2 tail"
                );
            }
            other => panic!("the witness must refuse or cover 1.2, got {other:?}"),
        }

        let good = [1.0, 1.0e-5, 5.0e-6, 2.0e-6, 8.0e-7];
        let good_ratio =
            held_contraction_ratio(&good[..4], 1, good[4]).expect("three contractions");
        assert!(good_ratio >= 0.5 && good_ratio < 1.0);
        match drive_open(&good, 1.0e-4) {
            DiagonalStep::CertifyHeld { bar, level } => {
                assert_eq!(level, 3);
                assert!(bar <= 1.0e-4);
            }
            other => panic!("a contracting window must certify, got {other:?}"),
        }
    }

    /// Gate F1. Ratio `1/3` at the hold, then a constant ratio `0.9`. The
    /// held level-2 value used to certify with bar `4.3e-5` while its true
    /// remaining tail is `2.866e-4`. It must be refused at `5e-5` and at
    /// `1e-4`, on the open segment and on the periodic path.
    #[test]
    fn one_ratio_at_a_hold_does_not_certify_a_later_slow_contraction() {
        let mut gaps = vec![8.5985e-5, 2.8662e-5];
        for _ in 0..40 {
            let last = *gaps.last().expect("a gap");
            gaps.push(0.9 * last);
        }
        let remaining = gaps[1] / (1.0 - 0.9);
        assert!(remaining > 2.86e-4 && remaining < 2.87e-4);
        for tol in [5.0e-5, 1.0e-4] {
            assert!(0.5 * gaps[0] <= tol);
            assert!(matches!(
                drive_open(&gaps, tol),
                DiagonalStep::Unbounded { .. }
            ));
            assert!(matches!(drive(&gaps, tol), DiagonalStep::Unbounded { .. }));
        }
    }

    /// Ratio `0.9` on a held gap of `3e-5`. The observed charge
    /// `0.5 * 3e-5 + 2.7e-5` is `4.2e-5`, inside `5e-5`, and the tail of the
    /// held extrapolant is `2.7e-4`.
    #[test]
    fn an_early_hold_does_not_certify_a_contracting_tail_outside_tolerance() {
        let gaps: [f64; 3] = [3.0e-5, 2.7e-5, 2.43e-5];
        let observed = 0.5 * gaps[0] + gaps[1];
        assert_eq!(observed.to_bits(), 4.2e-5_f64.to_bits());
        let tail = gaps[1] / (1.0 - gaps[1] / gaps[0]);
        assert!(tail > 2.69e-4 && tail < 2.71e-4);
        assert!(tail > observed);
        assert!(matches!(
            drive_open(&gaps, 5.0e-5),
            DiagonalStep::Unbounded { .. }
        ));
    }

    /// A zero next gap used to return half the held gap. That form does not
    /// bound the remainder, so the hold is refused.
    #[test]
    fn an_exactly_zero_next_gap_is_not_an_early_hold() {
        assert!(matches!(
            drive_open(&[1.0, 4.0e-8, 0.0], 5.0e-8),
            DiagonalStep::Unbounded { .. }
        ));
    }

    #[test]
    fn the_openblas_30k_cancellation_grows_on_the_confirming_level() {
        let gaps = [
            7.471292e0,
            2.661126e0,
            7.644340e-1,
            1.084268e-1,
            1.263522e-2,
            1.849014e-3,
            1.708016e-5,
            4.994027e-5,
        ];
        assert!(matches!(
            drive(&gaps, 5.0e-5),
            DiagonalStep::Unbounded { .. }
        ));
    }

    #[test]
    fn the_445k_accelerating_tableau_certifies_on_the_confirming_level() {
        let gaps = [3.076e-1, 3.058e-3, 5.872e-5, 3.069e-7, 3.025e-10, 2.494e-10];
        match drive(&gaps, 5.0e-8) {
            DiagonalStep::Certify { bar, .. } => {
                let tail = newest_tail(&gaps);
                assert_eq!(bar.to_bits(), advertised(tail, gaps[5]).to_bits());
                assert!(tail <= 5.0e-8);
                assert!(tail > 0.5 * gaps[5]);
            }
            other => panic!("445 K gaps must certify, got {other:?}"),
        }
    }

    /// Constant ratio `0.8` from `1e-3`. Half the certifying gap is inside
    /// `5e-5` and the gap clears the floor, but the tail is `3.4e-4`.
    #[test]
    fn a_ratio_point_eight_series_is_not_a_half_gap_certificate() {
        let mut gap = 1.0e-3;
        let mut gaps = Vec::new();
        for _ in 0..12 {
            gaps.push(gap);
            gap *= 0.8;
        }
        let half = 0.5 * gaps[gaps.len() - 1];
        assert!(half <= 5.0e-5);
        assert!(half > 4.0e-5);
        let tail = newest_tail(&gaps);
        assert!(tail > 3.4e-4);
        assert!(tail > 5.0e-5);
        assert!(matches!(
            drive(&gaps, 5.0e-5),
            DiagonalStep::Unbounded { .. }
        ));
    }

    /// A tail that lands on the tolerance is still a certificate. A strict
    /// `<` against the tolerance would refuse it.
    #[test]
    fn a_geometric_tail_equal_to_the_tolerance_certifies() {
        let gaps = [4.0e-4, 2.0e-4, 1.0e-4, 5.0e-5];
        let tail = newest_tail(&gaps);
        assert_eq!(tail.to_bits(), 5.0e-5_f64.to_bits());
        match drive(&gaps, 5.0e-5) {
            DiagonalStep::Certify { bar, .. } => {
                assert_eq!(bar.to_bits(), advertised(tail, gaps[3]).to_bits())
            }
            other => panic!("a tail on the tolerance must certify, got {other:?}"),
        }
    }

    /// The confirming level used to treat a zero gap as a zero bar.
    #[test]
    fn a_zero_gap_on_the_confirming_level_is_not_a_certificate() {
        let gaps = [
            7.471292e0,
            2.661126e0,
            7.644340e-1,
            1.084268e-1,
            1.263522e-2,
            1.849014e-3,
            1.708016e-5,
            0.0,
        ];
        assert!(matches!(
            drive(&gaps, 5.0e-5),
            DiagonalStep::Unbounded { .. }
        ));
    }

    /// Equal gaps are not a contraction. `!(gap < last)` must stall; a `<=`
    /// comparison would keep the series going.
    #[test]
    fn a_repeated_gap_stalls() {
        assert!(matches!(drive(&[1.0, 1.0], 5.0e-5), DiagonalStep::Stall));
    }

    /// Drives a table with no rounding past the gaps that certify nothing, as
    /// the sector determinant does. Returns the level and the bar, or `None`
    /// where the table is refused.
    fn bar_past_chance(gaps: impl IntoIterator<Item = f64>, tol: f64) -> Option<(usize, f64)> {
        let mut watch = DiagonalGaps::new();
        for (i, gap) in gaps.into_iter().enumerate() {
            match watch.observe(gap, tol, i + 2) {
                DiagonalStep::Continue => {}
                DiagonalStep::Certify { bar, level } => return Some((level, bar)),
                _ if watch.refine_past(gap, 0.0, tol) == PastGap::Refine => {}
                _ => return None,
            }
        }
        panic!("the table was never decided")
    }

    #[test]
    fn a_gap_that_is_small_by_chance_does_not_end_the_table() {
        // A contraction by ten with one gap a hundred times too small.
        let chance = [1e-1, 1e-2, 1e-5, 1e-4, 1e-5, 1e-6, 1e-7];
        assert!(matches!(
            drive(&chance[..4], 5e-5),
            DiagonalStep::Unbounded { .. }
        ));
        // The rise is out of the last three ratios at the seventh gap. The
        // tail alone is a ninth of it.
        assert_eq!(bar_past_chance(chance, 5e-5), Some((8, 1e-7)));
    }

    /// Two gaps in a row are small by chance, and the third would be larger.
    /// The first table is of a barrier with nine coordinates at 0.70 of its
    /// crossover temperature, off by 3.0e-7 in the logarithm at level 5.
    #[test]
    fn two_gaps_that_are_small_by_chance_do_not_certify() {
        let measured = [3.614e-1, 1.426e-2, 2.447e-5, 5.380e-8];
        assert!(newest_tail(&measured) < 5.0e-8);
        assert!(matches!(drive(&measured, 5.0e-8), DiagonalStep::Continue));
        // The largest of the last three coefficients is charged where it fits.
        let DiagonalStep::Certify { bar, level: 5 } = drive(&measured, 5.0e-5) else {
            panic!("the loose tolerance has room for it");
        };
        assert!((bar * 3600.0 / 1.426e-2 - 1.0).abs() < 1.0e-12);

        // Series with coefficients that cancel at the third and fourth order.
        for (third, fourth) in [(1e-2, 1e-2), (1e-2, 1e-4), (1e-4, 1e-4), (-1e-3, 1e-5)] {
            let series = [0.4, 0.06, third * 0.06, fourth * 0.06, 5e-3, 1e-3, 1e-4];
            let value = |step: f64| -> f64 {
                let x = step * step;
                series.iter().rev().fold(0.0, |sum, a| (sum + a) * x)
            };
            let mut nodes = Vec::new();
            let mut table: Vec<f64> = Vec::new();
            let mut diagonal = Vec::new();
            for level in 1..=12 {
                let x = 1.0 / f64::from(level * level);
                nodes.push(x);
                table.push(value(x.sqrt()));
                for i in (0..table.len() - 1).rev() {
                    table[i] = table[i + 1] + (table[i + 1] - table[i]) * x / (nodes[i] - x);
                }
                diagonal.push(table[0]);
            }
            let gaps = diagonal.windows(2).map(|pair| (pair[1] - pair[0]).abs());
            let (level, bar) = bar_past_chance(gaps, 5.0e-8).expect("a table that converges");
            let error = 0.5 * diagonal[level - 1].abs();
            assert!(
                error <= bar,
                "{third:e} {fourth:e}: {error:e} at {level}, {bar:e}"
            );
        }
    }

    #[test]
    fn gaps_that_do_not_shrink_are_refused_after_the_spare_levels() {
        for (name, gap) in [
            ("constant", Box::new(|_| 1e-5) as Box<dyn Fn(i32) -> f64>),
            ("growing", Box::new(|k| 1e-5 * 1.1_f64.powi(k))),
            ("a ratio of 0.9", Box::new(|k| 1e-3 * 0.9_f64.powi(k))),
            ("to and fro", Box::new(|k| 1e-5 * f64::from(2 + k % 2))),
        ] {
            assert_eq!(bar_past_chance((0..200).map(gap), 5e-5), None, "{name}");
        }
    }

    /// Drives a table whose extrapolants round by up to `roundoff` until it is
    /// decided, as the sector determinant does. Returns the bar, or `None`
    /// where the table is refused.
    fn bar_beside_rounding(
        gaps: impl IntoIterator<Item = f64>,
        roundoff: f64,
        tol: f64,
    ) -> Option<f64> {
        let mut watch = DiagonalGaps::new();
        for (i, gap) in gaps.into_iter().enumerate() {
            let step = watch.observe(gap, tol, i + 2);
            if matches!(step, DiagonalStep::Continue) {
                continue;
            }
            match watch.beside_rounding(step, gap, roundoff, tol) {
                FloorStep::Refine => {}
                FloorStep::Certify {
                    bar, truncation, ..
                } => {
                    assert_eq!(bar, truncation.max(roundoff));
                    return Some(bar);
                }
                FloorStep::Above => return None,
            }
        }
        panic!("the table was never decided")
    }

    /// The rise to `3e-7` keeps rounding from deciding the table at `4e-8`. A
    /// table that stored that gap twice would read a ratio of one at the next.
    #[test]
    fn a_gap_inside_the_rounding_is_stored_once_when_the_table_goes_on() {
        let gaps = [1e-4, 1e-5, 2e-7, 3e-7, 8e-8, 4e-8, 1.5e-8];
        let mut watch = DiagonalGaps::new();
        let bar = gaps.into_iter().enumerate().find_map(|(i, gap)| {
            let step = watch.observe(gap, 5e-8, i + 2);
            if matches!(step, DiagonalStep::Continue) {
                return None;
            }
            match watch.beside_rounding(step, gap, 5e-8, 5e-8) {
                FloorStep::Refine => None,
                FloorStep::Certify { bar, .. } => Some(bar),
                FloorStep::Above => {
                    let past = watch.refine_past(gap, 5e-8, 5e-8);
                    assert_eq!(past, PastGap::Refine, "refused at {gap:e}");
                    None
                }
            }
        });
        let bar = bar.expect("a bar");
        assert!((bar - 1.15e-7).abs() < 1e-12, "{bar:e}");
    }

    #[test]
    fn a_table_at_its_rounding_floor_is_certified_with_a_bar_that_covers_it() {
        // A contraction by ten from level to level leaves less than the floor.
        let fast = [5e-3, 6e-4, 6e-5, 6e-6, 4e-7, 1.6e-7, 2.5e-7];
        assert_eq!(bar_beside_rounding(fast, 1.8e-6, 1e-9), Some(1.8e-6));
        // By 0.6, the levels to come may still move three quarters of `gap + 2F`.
        let slow = (0..).map(|k| 1e-3 * 0.6_f64.powi(k)).take(12);
        let floor = 5e-6;
        let newest = 4e-6;
        let bar = bar_beside_rounding(slow.chain([3e-6, newest]), floor, 1e-9).expect("a bar");
        assert!(
            (bar - 1.5 * (newest + 2.0 * floor)).abs() < 1e-12,
            "{bar:e}"
        );
        // One contraction is no rate. The table is watched for as long as any
        // other and charged that of the rule without extrapolation.
        let one = [1e-7, 1e-13, 3e-13, 2e-13, 4e-13];
        let bar = bar_beside_rounding(one, 1e-12, 1e-16).expect("a bar");
        let second_order = (5.0_f64 / 6.0).powi(2);
        let tail = 2.4e-12 * second_order / (1.0 - second_order);
        assert!((bar - tail).abs() < 1e-24, "{bar:e} {tail:e}");
        assert!(bar_beside_rounding([0.0, 0.0, 0.0, 0.0], 1e-15, 1e-9).expect("a bar") > 1e-15);
        // Gaps that contract inside the floor by chance are no better than it.
        let chance = [1e-3, 1e-9, 1e-10, 1e-11];
        assert_eq!(bar_beside_rounding(chance, 1e-8, 1e-4), Some(1e-8));
        // A certified gap may be short of the step it shows by the floor too.
        let near = [1e-3, 5e-4, 2.5e-4, 1.25e-4];
        let bar = bar_beside_rounding(near, 5e-5, 1e-3).expect("a bar");
        assert!((bar - (1.25e-4 + 1e-4)).abs() < 1e-15, "{bar:e}");
    }

    /// The table of a molecule of three atoms near an eighth of the crossover
    /// temperature. Its Neumann block has a condition number of 6e7, so the
    /// rounding doubles from level to level and overtakes the gaps.
    #[test]
    fn gaps_inside_the_rounding_leave_nothing_to_the_time_steps() {
        let table = [
            (7.585e-1, 1.297e-9),
            (1.733, 1.005e-8),
            (5.654e-1, 4.164e-8),
            (2.065e-1, 1.210e-7),
            (2.361e-1, 2.968e-7),
            (4.353e-2, 6.783e-7),
            (1.147e-2, 1.506e-6),
            (3.605e-3, 3.309e-6),
            (1.141e-4, 7.246e-6),
            (8.912e-5, 1.586e-5),
            (2.418e-6, 3.477e-5),
            (4.172e-6, 7.634e-5),
        ];
        let tol = 5.0e-5;
        let mut watch = DiagonalGaps::new();
        let decided = table
            .into_iter()
            .enumerate()
            .find_map(|(i, (gap, roundoff))| {
                let step = watch.observe(gap, tol, i + 2);
                if matches!(step, DiagonalStep::Continue) {
                    return None;
                }
                match watch.beside_rounding(step, gap, roundoff, tol) {
                    FloorStep::Certify {
                        bar,
                        truncation,
                        steps,
                    } => Some((i + 2, bar, truncation, steps)),
                    FloorStep::Refine => None,
                    FloorStep::Above => {
                        assert_eq!(watch.bar_of_rise(gap, roundoff, tol), None);
                        assert_eq!(watch.refine_past(gap, roundoff, tol), PastGap::Refine);
                        None
                    }
                }
            });
        let (level, bar, truncation, steps) = decided.expect("a bar");
        assert_eq!((level, bar, steps), (13, 7.634e-5, 0.0));
        assert!(truncation > 0.5 * bar, "{truncation:e}");
        // A gap far above the rounding is made by the time steps.
        let mut watch = DiagonalGaps::new();
        let gaps = [1e-3, 5e-4, 2.5e-4, 1.25e-4];
        let steps = gaps.into_iter().enumerate().find_map(|(i, gap)| {
            let step = watch.observe(gap, 1e-3, i + 2);
            match watch.beside_rounding(step, gap, 1e-6, 1e-3) {
                FloorStep::Certify { steps, .. } => Some(steps),
                _ => None,
            }
        });
        assert!((steps.expect("a bar") - 1.23e-4).abs() < 1e-15, "{steps:?}");
    }

    /// Drives a table as the sector determinant does, with its rounding and
    /// its spare levels. Returns the level and the bar, or `None` where the
    /// table is refused.
    fn decide(gaps: &[f64], roundoff: f64, tol: f64) -> Option<(usize, f64)> {
        decide_with(DiagonalGaps::new(), gaps, roundoff, tol)
    }

    fn decide_with(
        mut watch: DiagonalGaps,
        gaps: &[f64],
        roundoff: f64,
        tol: f64,
    ) -> Option<(usize, f64)> {
        for (i, &gap) in gaps.iter().enumerate() {
            let step = watch.observe(gap, tol, i + 2);
            if matches!(step, DiagonalStep::Continue) {
                continue;
            }
            match watch.beside_rounding(step, gap, roundoff, tol) {
                FloorStep::Refine => {}
                FloorStep::Certify { bar, .. } => return Some((i + 2, bar)),
                FloorStep::Above => {
                    if let Some((bar, _)) = watch.bar_of_rise(gap, roundoff, tol) {
                        return Some((i + 2, bar));
                    }
                    if watch.refine_past(gap, roundoff, tol) != PastGap::Refine {
                        return None;
                    }
                }
            }
        }
        panic!("the table was never decided")
    }

    /// The gaps of `1/(1 + x² + 1.797x⁴)` with opacity 4.40 at 139 K. Those of
    /// levels 5 and 9 are small by chance, and the coefficients of the series
    /// grow. Level 9 is off by `1.5e-7`.
    #[test]
    fn a_strict_table_with_growing_coefficients_does_not_stop_at_a_chance_gap() {
        let gaps = [
            4.065e-1, 1.215e-1, 1.472e-2, 4.250e-5, 3.343e-4, 8.448e-5, 1.143e-5, 1.023e-8,
            3.728e-7, 7.739e-8, 4.616e-9, 1.201e-9, 3.397e-10, 3.582e-11,
        ];
        let (tol, roundoff) = (5e-8, 1.449e-12);
        // The gaps before level 9 predict a larger error there than `tol`.
        let plain = decide(&gaps, roundoff, tol);
        assert!(plain.is_none_or(|(level, _)| level > 9), "{plain:?}");
        let strict = DiagonalGaps::periodic(true);
        let (level, bar) = decide_with(strict, &gaps, roundoff, tol).expect("a certificate");
        let left: f64 = gaps[level - 1..].iter().sum();
        assert!(
            level > 9 && left <= bar && bar <= tol,
            "{level} {bar:e} {left:e}"
        );
    }

    /// The gaps of `exp(−x² − 0.018x⁴)` with opacity 15.2 at 218 K. What level 7
    /// leaves is a thirtieth of the tolerance. Coefficients that grow by 25 a level
    /// would ask for two levels more.
    #[test]
    fn a_strict_table_takes_no_level_for_coefficients_that_could_grow() {
        let gaps = [
            5.543e-2, 1.058e-3, 1.141e-4, 5.251e-6, 9.060e-7, 4.956e-8, 1.652e-9, 4.540e-11,
        ];
        for expanded in [false, true] {
            let table = DiagonalGaps::periodic(expanded);
            let (level, bar) = decide_with(table, &gaps, 1.651e-13, 5e-8).expect("a certificate");
            let left: f64 = gaps[level - 1..].iter().sum();
            assert_eq!(level, 7);
            assert!(left <= bar && bar <= 5e-8, "{bar:e} {left:e}");
        }
    }

    /// The gaps of H + H2 on the CCI surface at 145 K. The surface has rounding of
    /// about 1e-8 in them from level 6 on.
    #[test]
    fn a_gap_inside_the_tolerance_has_a_bar_before_the_table_ends_in_rounding() {
        let gaps = [
            1.069, 2.555e-2, 2.583e-4, 4.893e-6, 1.530e-8, 1.370e-8, 1.872e-8, 1.459e-9, 8.852e-8,
        ];
        let (roundoff, tol) = (1e-12, 5e-8);
        let mut watch = DiagonalGaps::periodic(false);
        let bars: Vec<Option<f64>> = (gaps.iter().enumerate())
            .map(|(i, &gap)| {
                let bar = watch.foreseen(gap, roundoff, tol);
                watch.observe(gap, tol, i + 2);
                bar
            })
            .collect();
        // Level 5 is not there yet, and level 6 is.
        assert_eq!(bars[..4], [None; 4]);
        for (bar, gap) in bars[4..8].iter().zip(&gaps[4..]) {
            let bar = bar.expect("a bar");
            assert!(bar >= *gap && bar < 3e-7, "{bar:e} {gap:e}");
        }
        assert_eq!(watch.foreseen(3.0 * tol, roundoff, tol), None);
        assert_eq!(watch.foreseen(1e-9, 2.0 * tol, tol), None);
        // Too few gaps say nothing.
        assert_eq!(
            DiagonalGaps::periodic(false).foreseen(1e-9, roundoff, tol),
            None
        );
    }

    /// The gaps of `exp(−x² − 3.91x⁴)` with opacity 4.69 at 160 K. Three rises use up
    /// the spare levels, and the gap of level 11 lies outside the tolerance.
    #[test]
    fn a_strict_table_goes_on_past_its_spare_levels_while_it_falls() {
        let gaps = [
            1.2, 0.24, 9.5e-3, 1.4e-2, 2.4e-3, 2.9e-5, 7.2e-5, 1.1e-5, 9.6e-8, 2.8e-7, 4.2e-8,
            4.8e-10, 8.8e-10, 1.8e-10,
        ];
        for expanded in [false, true] {
            let table = DiagonalGaps::periodic(expanded);
            let (level, bar) = decide_with(table, &gaps, 2.5e-11, 5e-8).expect("a certificate");
            let left: f64 = gaps[level - 1..].iter().sum();
            assert!(
                level <= 14 && 0.5 * left <= bar && bar <= 5e-8,
                "{level} {bar:e}"
            );
        }
    }

    /// The gaps of `exp(−x² − 0.475x⁴ − 1.883x⁶)` with opacity 5.74 at 128 K. The
    /// newest falls by a fifth, and the last two together by a factor of 18.
    #[test]
    fn a_table_that_falls_over_two_levels_goes_on_without_spare_levels() {
        for persistent in [false, true] {
            let mut watch = DiagonalGaps {
                previous: vec![1.086e-4, 1.167e-4, 4.044e-5, 7.828e-6, 7.999e-7, 5.404e-8],
                spare_levels: 0,
                ..DiagonalGaps::periodic(persistent)
            };
            let past = watch.refine_past(4.369e-8, 4.5e-10, 5e-8);
            assert_eq!(past == PastGap::Refine, persistent);
        }
    }

    /// The gaps of OH + CH4 on the PES-2014 surface at 70 K. Two of them are
    /// small by chance, at levels 5 and 7, and the levels past both rises
    /// would outnumber the spare ones.
    #[test]
    fn a_rise_far_below_the_tolerance_is_certified_without_a_spare_level() {
        let gaps = [
            9.196, 0.1523, 2.599e-3, 2.115e-7, 3.514e-7, 3.156e-9, 4.874e-9, 1.640e-9,
        ];
        let (tol, roundoff) = (5e-5, 1.759e-11);
        let (level, bar) = decide(&gaps, roundoff, tol).expect("a certificate");
        assert_eq!(level, 6);
        let second_order = (5.0_f64 / 6.0).powi(2);
        let tail = (gaps[3] + gaps[4] + 2.0 * roundoff) * second_order / (1.0 - second_order);
        assert!((bar - tail).abs() < 1e-12 * tail, "{bar:e} {tail:e}");
        // A gap that grew past the one before the small one is no such rise,
        // however far below the tolerance it is.
        let growing = [1e-2, 1e-4, 2e-6, 1e-10, 2.1e-6, 2.2e-6, 2.3e-6, 2.4e-6];
        assert_eq!(decide(&growing, 1e-12, tol), None);
    }

    /// Every second gap is small by chance, and over two levels the table falls
    /// hardly faster than a rule without extrapolation. Each rise starts the
    /// spare levels again and no bar ever fits.
    #[test]
    fn a_table_with_a_dip_at_every_second_level_ends_at_the_level_limit() {
        let tol = 5e-5;
        let mut watch = DiagonalGaps::periodic(true);
        let end = (2..100_i32).find_map(|level| {
            let part = if level % 2 == 0 { 1.0 } else { 0.7 };
            let gap = 75.0 * tol * part * f64::from(level).powf(-2.1);
            if matches!(
                watch.observe(gap, tol, level as usize),
                DiagonalStep::Continue
            ) {
                return None;
            }
            assert_eq!(watch.bar_of_rise(gap, 0.0, tol), None, "{level}");
            let past = watch.refine_past(gap, 0.0, tol);
            (past != PastGap::Refine).then_some((level, past))
        });
        assert_eq!(end, Some((24, PastGap::LevelLimit)));
    }

    /// Gaps that fall by a tenth at every level are never refused for what they
    /// show. From `1e3` they would need some 150 levels to come inside the tolerance.
    #[test]
    fn a_table_that_falls_slowly_at_every_level_ends_at_the_level_limit() {
        for mut watch in [DiagonalGaps::new(), DiagonalGaps::holding_early()] {
            let end = (2..200_i32).find_map(|level| {
                let gap = 1e3 * 0.9_f64.powi(level);
                match watch.observe(gap, 5e-5, level as usize) {
                    DiagonalStep::Continue => None,
                    step => Some((level, step)),
                }
            });
            assert!(
                matches!(end, Some((24, DiagonalStep::LevelLimit))),
                "{end:?}"
            );
        }
    }

    /// The gaps of two one-dimensional barriers, `1/(1 + x²)` at opacity 12 and
    /// `exp(−x² − 2x⁴)` at opacity 6, at 1/5 and 1/4 of the crossover
    /// temperature. The first rises once more after the spare levels began, the
    /// second on its last one.
    #[test]
    fn a_rise_after_a_spare_level_is_certified() {
        let tol = 5e-5;
        let lorentz = [1.648e-1, 6.834e-3, 6.212e-3, 7.853e-4, 6.556e-6, 1.090e-5];
        let (level, bar) = decide(&lorentz, 6.139e-13, tol).expect("a certificate");
        assert_eq!(level, 7);
        assert!(bar > lorentz[4] + lorentz[5] && bar <= tol, "{bar:e}");
        let steep = [
            2.590, 5.462e-1, 4.425e-2, 2.679e-3, 8.027e-4, 5.565e-6, 2.038e-5, 3.296e-6, 4.292e-8,
            6.685e-8,
        ];
        let (level, bar) = decide(&steep, 4.552e-10, tol).expect("a certificate");
        assert_eq!(level, 11);
        assert!(bar > steep[8] + steep[9] && bar <= tol, "{bar:e}");
    }

    /// The gaps of `1/(1 + x²)` at opacity 3 and 40 K for a crossover at 300 K.
    /// The third level takes a spare one, and the rise at the seventh is a
    /// little too large for a bar of its own.
    #[test]
    fn a_chance_dip_after_a_spare_level_has_all_of_them_again() {
        let gaps = [
            3.306e-2, 4.464e-2, 1.071e-2, 1.017e-3, 5.573e-6, 1.455e-5, 1.776e-6, 2.395e-8, 1e-9,
        ];
        let (level, bar) = decide(&gaps, 3.218e-12, 5e-5).expect("a certificate");
        assert_eq!(level, 10);
        assert!((gaps[8]..=5e-5).contains(&bar), "{bar:e}");
        // A rise outside the tolerance takes no level of its own.
        let coarse = [
            7.331, 8.262e-2, 2.123e-1, 3.840e-2, 8.429e-3, 7.117e-5, 3.914e-4, 5.961e-5, 5.842e-6,
            2.896e-6,
        ];
        let (level, bar) = decide(&coarse, 1.515e-10, 5e-5).expect("a certificate");
        assert_eq!(level, 11);
        assert!((coarse[9]..=5e-5).contains(&bar), "{bar:e}");
    }

    /// Two barriers with further modes, at 0.8 and at 0.45 of the crossover
    /// temperature. The dip is just inside the tolerance and the rise after it
    /// just outside. With a tolerance above the rise or below the dip the table
    /// was certified, and between them refused.
    #[test]
    fn a_rise_out_of_the_tolerance_takes_no_spare_level() {
        let hot = [
            1.086e-1, 4.976e-4, 2.654e-4, 5.221e-7, 2.068e-6, 1.974e-7, 1.126e-8, 5.25e-10, 1e-11,
        ];
        let cold = [
            4.773e-1, 3.503e-3, 5.245e-5, 5.681e-5, 1.642e-7, 3.954e-7, 4.275e-8, 4.332e-9,
            5.045e-10,
        ];
        let cases = [
            (hot, 2.5e-7, 9),
            (hot, 4e-7, 9),
            (hot, 5e-7, 9),
            (cold, 2.5e-8, 10),
            (cold, 7.5e-8, 10),
            (cold, 1e-7, 10),
            (cold, 1.52e-7, 10),
        ];
        for (gaps, tol, at) in cases {
            let (level, bar) = decide(&gaps, 2.5e-11, tol).expect("a certificate");
            assert_eq!(level, at, "{tol:e}");
            assert!(bar >= gaps[level - 2] && bar <= tol, "{tol:e}: {bar:e}");
        }
    }

    /// The gaps of `exp(−x² − 2x⁴)` at opacity 3 and 108 K for a crossover at
    /// 300 K. The sixth gap is small by chance and the seventh is 0.92 of it,
    /// after two spare levels were taken.
    #[test]
    fn a_chance_dip_without_a_rise_has_all_spare_levels_again() {
        let tol = 5e-5;
        let gaps = [
            1.112, 2.331e-1, 6.615e-3, 8.008e-3, 1.583e-3, 3.636e-5, 3.337e-5, 5.690e-6, 7.502e-8,
        ];
        let (level, bar) = decide(&gaps, 1.422e-11, tol).expect("a certificate");
        assert_eq!(level, 10);
        // The ratio next to the dip is still charged to the tail.
        let slowest = gaps[6] / gaps[5];
        assert!(
            bar >= gaps[8] * slowest / (1.0 - slowest) && bar <= tol,
            "{bar:e}"
        );
        // A table that contracts slowly at every level has no dip and ends
        // with its spare levels.
        let slow: Vec<f64> = (0..12).map(|i| 9e-5 * 0.9_f64.powi(i)).collect();
        assert_eq!(decide(&slow, 1e-12, tol), None);
    }

    /// The gaps of a barrier beside a stiff mode with products from differences
    /// of forces. The sixth level certifies, but the gaps before it predict
    /// more than the tolerance, and no later gap certifies again.
    #[test]
    fn a_certificate_that_the_earlier_gaps_doubt_is_kept_with_what_they_predict() {
        let tol = 5e-8;
        let gaps = [
            5.980e-1, 2.793e-3, 7.003e-4, 2.605e-5, 5.373e-8, 1.603e-7, 1.600e-8, 8.499e-10,
        ];
        let mut watch = DiagonalGaps::new();
        let mut kept = Vec::new();
        for (i, &gap) in gaps.iter().enumerate() {
            let step = watch.observe(gap, tol, i + 2);
            if matches!(step, DiagonalStep::Continue) {
                continue;
            }
            assert!(matches!(
                watch.beside_rounding(step, gap, 1.0e-12, tol),
                FloorStep::Above
            ));
            kept.extend(watch.passed.take().map(|bar| (i + 2, bar)));
            assert!(watch.bar_of_rise(gap, 1.0e-12, tol).is_none());
            if watch.refine_past(gap, 1.0e-12, tol) != PastGap::Refine {
                break;
            }
        }
        let [(6, bar)] = kept[..] else {
            panic!("{kept:?}");
        };
        let moved: f64 = gaps[5..].iter().sum();
        assert!(bar > moved && bar < 1.0e-4, "{bar:e}");
    }

    /// The gaps of H + CH4 on the CBE surface at 57.52 K, next to the
    /// temperature where its bend turns unstable. The grid moves the
    /// eigenvalue of the bend through zero and the table diverges.
    #[test]
    fn a_table_next_to_an_instability_is_refused() {
        let gaps = [4.387, 2.542, 2.601, 3.539, 8.241, 43.66];
        assert_eq!(decide(&gaps, 2e-10, 5e-5), None);
    }

    /// `ln|λ + c h² + d h⁴|` is what a mode of eigenvalue `λ` adds to the
    /// table. For small `λ` the grid changes its sign at some level and the
    /// coarse levels do not converge. The error is small by chance at some
    /// levels, and the bar covers it in every table that is certified.
    #[test]
    fn the_bar_of_a_rise_covers_the_error_next_to_an_instability() {
        cover_the_error_next_to_an_instability(5e-5);
        cover_the_error_next_to_an_instability(5e-8);
    }

    fn cover_the_error_next_to_an_instability(tol: f64) {
        let (mut certified, mut refused, mut dips) = (0, 0, 0);
        for seed in 0..200_000 {
            let part = |k: f64| (k * (f64::from(seed) + 1.0)).fract();
            let sign = if seed % 2 == 0 { 1.0 } else { -1.0 };
            let lambda = sign * 10.0_f64.powf(1.0 - 4.0 * part(0.754_877_666));
            let (c, d) = (2.0 * part(0.569_840_291) - 1.0, part(0.438_579_021) - 0.5);
            let value = |x: f64| (lambda + c * x + d * x * x).abs().ln();
            let (mut h2, mut table): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
            let mut watch = DiagonalGaps::new();
            let mut rose = false;
            let bar = loop {
                let level = h2.len() + 1;
                let x = (level as f64).powi(-2);
                let previous = table.first().copied();
                h2.push(x);
                table.push(value(x));
                for i in (0..level - 1).rev() {
                    table[i] = table[i + 1] + (table[i + 1] - table[i]) * x / (h2[i] - x);
                }
                let Some(previous) = previous else { continue };
                let gap = (table[0] - previous).abs();
                let roundoff = extrapolation_roundoff_floor(&h2, 1.0, table[0]);
                match watch.observe(gap, tol, level) {
                    DiagonalStep::Continue => {}
                    step => match watch.beside_rounding(step, gap, roundoff, tol) {
                        FloorStep::Refine => {}
                        FloorStep::Certify { bar, .. } => break Some(bar),
                        FloorStep::Above => {
                            if let Some((bar, _)) = watch.bar_of_rise(gap, roundoff, tol) {
                                rose = true;
                                break Some(bar);
                            }
                            if watch.refine_past(gap, roundoff, tol) != PastGap::Refine {
                                break None;
                            }
                        }
                    },
                }
            };
            let Some(bar) = bar else {
                refused += 1;
                continue;
            };
            let error = 0.5 * (table[0] - value(0.0)).abs();
            assert!(error <= bar, "{lambda} {c} {d}: {error:e} {bar:e}");
            certified += 1;
            dips += u32::from(rose);
        }
        let (certified_floor, refused_floor, dips_floor) = if tol <= 1e-7 {
            (10_000, 5_000, 100)
        } else {
            // The plain table at the usual tolerance, which the jump-charge
            // branch counted on its own.
            (100_000, 25_000, 500)
        };
        assert!(
            certified > certified_floor && refused > refused_floor && dips > dips_floor,
            "{certified} {refused} {dips}"
        );
    }

    #[test]
    fn a_gap_that_rounding_does_not_explain_is_not_a_certificate() {
        let floor = 1e-6;
        for (gaps, tol) in [
            (vec![1e-2, 1e-3, 2.1e-6, 2.2e-6], 1e-9),
            (vec![1e-2, 1e-3, 1.5e-6, 2.2e-6], 1e-9),
            (vec![1e-2, 1e-3, 1e-4, 2.2e-6, 2.3e-6], 1e-5),
            (vec![1.25, 1.6], 5e-5),
        ] {
            assert_eq!(
                bar_beside_rounding(gaps.clone(), floor, tol),
                None,
                "{gaps:?}"
            );
        }
    }

    /// Tables with a known truncation `±qᵏ` and a rounding that no pattern of
    /// the levels predicts, at tolerances on both sides of the floor.
    #[test]
    fn the_bar_beside_rounding_covers_the_error_of_a_known_series() {
        let floor = 1e-7;
        for q in [0.01_f64, 0.1, 0.3, 0.5, 0.7] {
            let (mut certified, mut worst) = (0, 0.0_f64);
            // The slowest series starts lower, to meet the rounding error
            // before the last level.
            let start = if q > 0.5 { 3e-5 } else { 1.0 };
            for seed in 0..400 {
                let sign = if seed % 2 == 0 { 1.0 } else { -1.0 };
                let error = |k: usize| {
                    let phase = (12.9898 * k as f64 + 78.233 * f64::from(seed)).sin() * 43_758.545;
                    start * (sign * q).powi(k as i32)
                        + floor * (2.0 * (phase - phase.floor()) - 1.0)
                };
                let tol = floor * [1e-3, 0.3, 3.0, 100.0][seed as usize / 2 % 4];
                let mut newest = 1;
                let gaps = (2..200).map(|k| {
                    newest = k;
                    (error(k) - error(k - 1)).abs()
                });
                if let Some(bar) = bar_beside_rounding(gaps, floor, tol) {
                    // The ratio carries half of the logarithm's error.
                    let covered = 0.5 * error(newest).abs() / bar;
                    assert!(covered <= 1.0, "q {q} seed {seed}: {covered}");
                    (certified, worst) = (certified + 1, worst.max(covered));
                }
            }
            // Slow contractions meet the rounding error early and are mostly
            // refused.
            assert!(certified > 50 && worst > 0.1, "q {q}: {certified} {worst}");
        }
    }

    /// The early hold is only for the first stored contraction. Once two
    /// gaps are in hand the floor path decides, so `previous.len() < 2`
    /// must not widen to `<=`.
    #[test]
    fn an_open_segment_does_not_hold_once_two_gaps_are_stored() {
        assert!(matches!(
            drive_open(&[1.0, 0.5, 1.0e-6], 5.0e-5),
            DiagonalStep::Continue
        ));
    }

    /// Ratio `0.2`, then a gap whose half is `9.5e-5` and whose tail is
    /// `4.75e-5`. The tail fits and the gap clears the floor. Half the gap
    /// does not, so the series must keep going. Treating the half-gap gate
    /// as already passed would certify it.
    #[test]
    fn a_gap_outside_the_half_tolerance_is_not_certified_while_its_tail_fits() {
        let gaps = [5.0e-2, 1.0e-2, 2.0e-3, 1.9e-4];
        let half = 0.5 * gaps[3];
        assert!(half > 5.0e-5);
        let tail = newest_tail(&gaps);
        assert!(tail <= 5.0e-5);
        assert!(tail < half);
        assert!(matches!(drive(&gaps, 5.0e-5), DiagonalStep::Continue));
    }

    /// Sitting on the floor is not an undercut. The tail is the certificate.
    #[test]
    fn a_gap_equal_to_the_contraction_floor_is_not_an_undercut() {
        let previous = [5.0e-3, 1.0e-3, 2.0e-4];
        let floor = diagonal_gap_floor(&previous).expect("three positive gaps have a floor");
        assert!(0.5 * floor <= 5.0e-5);
        let mut gaps = previous.to_vec();
        gaps.push(floor);
        match drive(&gaps, 5.0e-5) {
            DiagonalStep::Certify { bar, .. } => {
                let tail = newest_tail(&gaps);
                let certified = *gaps.last().expect("a gap");
                assert_eq!(bar.to_bits(), advertised(tail, certified).to_bits());
            }
            other => panic!("a gap sitting on the floor must be judged by its tail, got {other:?}"),
        }
    }

    #[test]
    fn the_contraction_floor_is_the_smallest_scaled_ratio() {
        assert_eq!(diagonal_gap_floor(&[]), Some(0.0));
        assert_eq!(diagonal_gap_floor(&[1.0]), Some(0.0));
        assert_eq!(diagonal_gap_floor(&[1.0, 0.0]), None);
        assert_eq!(diagonal_gap_floor(&[1.0, f64::NAN]), None);
        assert_eq!(diagonal_gap_floor(&[1.0, f64::INFINITY]), None);
        assert_eq!(diagonal_gap_floor(&[-1.0, 1.0]), None);
        assert_eq!(diagonal_gap_floor(&[0.0, 1.0]), None);
        let two = diagonal_gap_floor(&[9.0, 3.0]).expect("two gaps have a floor");
        assert_eq!(two.to_bits(), (4.0_f64 / 9.0).to_bits());
        for previous in [[1.0, 0.9, 0.1], [8.0, 4.0, 1.0]] {
            let got = diagonal_gap_floor(&previous).expect("three gaps have a floor");
            assert_eq!(got.to_bits(), smallest_scaled_ratio(&previous).to_bits());
        }
        // Four gaps: the last numerator is `previous[m - 2]` at m = 5, which
        // is not `previous[m / 2]`. The minimum has to be that last prediction.
        let four = [1.0, 0.9, 0.8, 0.01];
        let got = diagonal_gap_floor(&four).expect("four gaps have a floor");
        assert_eq!(got.to_bits(), smallest_scaled_ratio(&four).to_bits());
    }

    /// The floor as written out here, so a mutated production formula cannot
    /// satisfy the assertion by agreeing with itself.
    fn smallest_scaled_ratio(previous: &[f64]) -> f64 {
        let n = previous.len();
        let level = n + 2;
        let mut best = f64::INFINITY;
        let mut step = 3usize;
        while step < level {
            let ratio = previous[step - 2] / previous[step - 3];
            let scale = (step - 1) as f64 / (level - 1) as f64;
            let predicted = ratio * scale * scale;
            if predicted < best {
                best = predicted;
            }
            step += 1;
        }
        best * previous[n - 1]
    }

    /// An early ratio of 0.8 is not discounted. Neville's `((m-1)/(k-1))²`
    /// would carry it to 0.2 at the certifying gap and a `2.5e-5` tail; the
    /// observed ratio leaves a `4e-4` tail, outside `5e-5`.
    #[test]
    fn an_early_ratio_is_not_discounted() {
        let gaps = [1.0, 0.8, 1.0e-3, 1.0e-4];
        let scaled = {
            let ratio = 0.8 * (2.0_f64 / 4.0).powi(2);
            gaps[3] * ratio / (1.0 - ratio)
        };
        assert!(scaled <= 5.0e-5);
        let tail = newest_tail(&gaps);
        assert!(tail > 3.9e-4 && tail < 4.1e-4);
        assert_eq!(
            certified_contraction_ratio(&gaps[..3], gaps[3]).map(f64::to_bits),
            Some(0.8_f64.to_bits())
        );
        assert!(matches!(
            drive(&gaps, 5.0e-5),
            DiagonalStep::Unbounded { .. }
        ));
    }

    /// Chirped Eckart sector gaps. The first ratio, `0.387`, is the hump
    /// before the table turns asymptotic. Charging it leaves a `5.3e-5` tail;
    /// the last three ratios leave `2.2e-5`.
    #[test]
    fn a_ratio_older_than_the_window_is_not_charged() {
        let gaps = [7.625e-2, 2.953e-2, 6.121e-3, 7.755e-4, 8.377e-5];
        let hump = gaps[1] / gaps[0];
        assert!(gaps[4] * hump / (1.0 - hump) > 5.0e-5);
        let tail = newest_tail(&gaps);
        assert!(tail < 2.3e-5);
        match drive(&gaps, 5.0e-5) {
            DiagonalStep::Certify { bar, level } => {
                assert_eq!(level, 6);
                assert_eq!(bar.to_bits(), advertised(tail, gaps[4]).to_bits());
            }
            other => panic!("the asymptotic window must certify, got {other:?}"),
        }
    }

    /// A ratio in the window that is not strictly below one is a refusal. A contraction can also overflow the geometric sum, and that
    /// overflow is not a finite tail.
    #[test]
    fn an_early_ratio_at_or_above_one_is_not_a_contraction() {
        assert_eq!(certified_contraction_ratio(&[1.0, 1.0], 0.5), None);
        assert_eq!(certified_contraction_ratio(&[1.0, 1.5], 1.0), None);
        let huge: f64 = 1.0e308;
        let latest = huge * 0.9;
        assert!(latest.is_finite() && latest > 0.0);
        assert_eq!(geometric_tail_of_newest(&[huge], latest), None);
        assert_eq!(certified_contraction_ratio(&[1.0, 0.5, 0.25], 0.0), None);
        assert_eq!(certified_contraction_ratio(&[1.0, 0.0, 0.0], 0.0), None);
        assert_eq!(certified_contraction_ratio(&[], 0.5), None);
        assert_eq!(certified_contraction_ratio(&[1.0, 0.5], 0.25), None);
        assert_eq!(
            certified_contraction_ratio(&[1.0, 0.5, 0.4], 0.1).map(f64::to_bits),
            Some(0.8_f64.to_bits())
        );
    }

    #[test]
    fn honest_diagonal_gaps_clear_the_contraction_floor() {
        let rows = [
            [1.575229e0, 3.602598e-2, 5.008493e-4, 4.773018e-6, 0.0, 0.0],
            [2.701984e0, 6.372473e-2, 9.169743e-4, 8.834896e-6, 0.0, 0.0],
            [
                4.022796e0,
                2.402191e-1,
                1.298427e-1,
                5.541170e-3,
                1.056679e-3,
                4.026984e-5,
            ],
            [1.903668e0, 4.050742e-2, 5.580695e-4, 4.937176e-6, 0.0, 0.0],
        ];
        let lengths = [4usize, 4, 6, 4];
        for (row, length) in rows.iter().zip(lengths) {
            let gaps = &row[..length];
            match drive(gaps, 5.0e-5) {
                DiagonalStep::Certify { bar, .. } => {
                    let tail = newest_tail(gaps);
                    let certified = *gaps.last().expect("a gap");
                    let next = next_from_coefficients(gaps);
                    assert_eq!(
                        bar.to_bits(),
                        advertised(tail.max(next), certified).to_bits()
                    );
                    assert!(tail.max(next) <= 5.0e-5);
                }
                other => panic!("honest gaps must certify at the same gap, got {other:?}"),
            }
        }
    }

    fn forman_problem<'a>(
        operator: &'a [f64],
        first: &'a [f64],
        second: &'a [f64],
        kernel: &'a [f64],
        kernel_first: &'a [f64],
        kernel_second: &'a [f64],
    ) -> FormanTangentProblem<'a> {
        FormanTangentProblem {
            operator,
            first_tangent: first,
            second_tangent: second,
            kernel_projector: kernel,
            kernel_projector_first: kernel_first,
            kernel_projector_second: kernel_second,
            log_gram_first: 0.0,
            log_gram_second: 0.0,
            n: 2,
            rank: 1,
        }
    }

    struct Harmonic {
        w: Vec<f64>,
    }

    impl Pes for Harmonic {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            _n: usize,
            _d: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            unreachable!("the determinant only asks for directional products")
        }
        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            Ok(crate::pes::DirectionalProduct::quadratic(
                v.iter().zip(&self.w).map(|(a, b)| a * b).collect(),
                v.len() as u64,
                1.0,
            ))
        }
    }

    struct MatrixHarmonic {
        w: Vec<f64>,
        dim: usize,
    }

    impl Pes for MatrixHarmonic {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            _n: usize,
            _d: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            unreachable!("the determinant only asks for directional products")
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let value = (0..self.dim)
                .map(|row| {
                    (0..self.dim)
                        .map(|column| self.w[row * self.dim + column] * v[column])
                        .sum()
                })
                .collect();
            Ok(crate::pes::DirectionalProduct::quadratic(
                value,
                (2 * self.dim * self.dim) as u64,
                1.0,
            ))
        }
    }

    struct ScheduleReplay {
        expected: Vec<Vec<u64>>,
        next: usize,
    }

    impl Pes for ScheduleReplay {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            _n: usize,
            _d: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            unreachable!("the replay only answers recorded directional products")
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let key: Vec<u64> = x.iter().map(|value| value.to_bits()).collect();
            let Some(recorded) = self.expected.get(self.next) else {
                return Err(SiError::runtime(
                    "the determinant requested an extra replay frame",
                ));
            };
            if key != *recorded {
                return Err(SiError::runtime(
                    "the determinant left the recorded replay schedule",
                ));
            }
            self.next += 1;
            Ok(crate::pes::DirectionalProduct::quadratic(
                v.to_vec(),
                v.len() as u64,
                1.0,
            ))
        }
    }

    #[test]
    fn precise_propagation_replays_without_extra_frames() {
        let masses = [1.0, 1.0];
        let basis = [1.0, 0.0, 0.0, 1.0];
        let problem = SectorProblem {
            beta: 1.0,
            masses: &masses,
            basis: &basis,
            dim: 2,
            free: 0,
            orbit_at: |tau: f64| Ok(vec![tau, -tau]),
            tau_star: 0.5,
            omega_max: 1.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let mut expected = Vec::new();
        for tau in [0.0_f64, 0.25, 0.5, 0.75] {
            let key = vec![tau.to_bits(), (-tau).to_bits()];
            expected.push(key.clone());
            expected.push(key);
        }
        let mut replay = ScheduleReplay { expected, next: 0 };
        let mut propagator = open_propagator(&problem, &mut replay, SectorOptions::default(), None)
            .expect("a replay surface does not store columns");
        let identity = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let zero = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let (_y, _p, _log_det, _inverse, _scale) = propagator
            .run_leg(&[Stretch::new(0.0, 0.25, 3)], identity, zero, false)
            .expect("the recorded determinant schedule replays");
        assert_eq!(propagator.pes.next, propagator.pes.expected.len());
    }

    #[test]
    fn constant_curvature_gives_the_harmonic_ratio() {
        let masses = vec![2.0, 0.5];
        let omega = [0.7, 3.0];
        let w: Vec<f64> = omega.iter().zip(&masses).map(|(o, m)| o * o * m).collect();
        let beta = 4.0;
        let basis = vec![1.0, 0.0, 0.0, 1.0];
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 2,
            free: 0,
            orbit_at: |_tau: f64| Ok(vec![0.0, 0.0]),
            tau_star: 0.3 * beta,
            omega_max: 3.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let tol = crate::hill::action_tolerance();
        let got = sector_ratio(&problem, &mut Harmonic { w }, tol).unwrap();
        let exact: f64 = -omega
            .iter()
            .map(|o| crate::spectral::log_two_sinh(0.5 * beta * o).unwrap())
            .sum::<f64>();
        assert!(
            (got.raw - exact).abs() <= got.bar,
            "raw {} exact {exact} bar {}",
            got.raw,
            got.bar
        );
    }

    /// The error of a coarse determinant against the closed form is its
    /// continuum remainder, so the estimate alone has to cover it.
    #[test]
    fn the_continuum_estimate_covers_the_error_of_the_time_steps() {
        let masses = [1.0];
        let basis = [1.0];
        for omega in [0.7, 3.0] {
            for beta in [4.0, 40.0] {
                let problem = SectorProblem {
                    beta,
                    masses: &masses,
                    basis: &basis,
                    dim: 1,
                    free: 0,
                    orbit_at: |_tau: f64| Ok(vec![0.0]),
                    tau_star: 0.3 * beta,
                    omega_max: omega,
                    dirichlet: SectorModes::none(),
                    neumann: SectorModes::none(),
                    removed: 0,
                    precise: true,
                };
                let exact = -crate::spectral::log_two_sinh(0.5 * beta * omega).unwrap();
                for tol in [1e-4, 1e-6, 1e-8] {
                    let w = vec![omega * omega];
                    let got = sector_ratio(&problem, &mut Harmonic { w }, tol).unwrap();
                    let error = (got.raw - exact).abs();
                    let rest = got.bar - got.continuum_estimate;
                    assert!(
                        rest >= 0.0 && error <= got.continuum_estimate,
                        "beta {beta} omega {omega} tol {tol:e}: error {error:e} {got:?}"
                    );
                    assert!(tol < 1e-4 || error > rest, "{error:e} {rest:e}");
                }
            }
        }
    }

    #[test]
    fn log_domain_harmonic_survives_beta_omega_800() {
        let masses = [1.0];
        let basis = [1.0];
        let beta = 800.0;
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 1,
            free: 0,
            orbit_at: |_tau: f64| Ok(vec![0.0]),
            tau_star: 0.375 * beta,
            omega_max: 1.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let tol = crate::hill::action_tolerance();
        let panels = problem
            .basis
            .len()
            .checked_add(problem.dim)
            .expect("test grid size");
        let partition = test_chirp_grid(beta, panels);
        let got = sector_ratio_logdomain(&problem, &mut Harmonic { w: vec![1.0] }, tol, &partition)
            .expect("the logarithmic fundamental matrix stays finite");
        let (reference, _) =
            crate::detprime::matsubara_raw(&[1.0], beta, 0).expect("Matsubara reference");
        assert!(
            (got.raw - reference).abs() <= 32.0 * f64::EPSILON * reference.abs(),
            "raw {} reference {reference} bar {}",
            got.raw,
            got.bar
        );
        assert_eq!(
            got.products, problem.dim as u64,
            "one curvature frame is cached"
        );
        assert!(got.dirichlet_cond.is_none());
        assert!(got.neumann_cond.is_none());
        assert!(got.kink_schur_abs.is_none());

        let raw = stormer_monodromy(
            &|_tau| vec![0.0],
            &masses,
            &mut Harmonic { w: vec![1.0] },
            beta,
            (beta * problem.omega_max).ceil() as usize,
        );
        assert!(
            matches!(raw, Err(SiError::Runtime(message)) if message.contains("finite range")),
            "raw monodromy unexpectedly remained finite"
        );
    }

    #[test]
    fn log_domain_rotated_harmonic_keeps_all_growing_directions() {
        let masses = [1.0, 1.0];
        let basis = [1.0, 0.0, 0.0, 1.0];
        let curvature = vec![4.0, 1.0, 1.0, 2.0];
        let eigenvalues = linalg::eigvalsh(&curvature, 2).expect("spectrum");
        let beta = 400.0;
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 2,
            free: 0,
            orbit_at: |_tau: f64| Ok(vec![0.0, 0.0]),
            tau_star: 0.3 * beta,
            omega_max: eigenvalues[1].sqrt(),
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let got = sector_ratio_logdomain(
            &problem,
            &mut MatrixHarmonic {
                w: curvature,
                dim: problem.dim,
            },
            crate::hill::action_tolerance(),
            &test_chirp_grid(
                beta,
                problem
                    .basis
                    .len()
                    .checked_add(problem.dim)
                    .expect("test grid size"),
            ),
        )
        .expect("rotated harmonic logarithmic determinant");
        let (reference, _) =
            crate::detprime::matsubara_raw(&eigenvalues, beta, 0).expect("Matsubara reference");
        assert!(
            (got.raw - reference).abs() <= 64.0 * f64::EPSILON * reference.abs(),
            "raw {} reference {reference}",
            got.raw
        );
        assert_eq!(got.products, problem.dim as u64);
        assert!(got.dirichlet_cond.is_none());
        assert!(got.neumann_cond.is_none());
        assert!(got.kink_schur_abs.is_none());
    }

    #[test]
    fn opt_in_integrators_enclose_the_harmonic_ratio() {
        let masses = vec![2.0, 0.5];
        let omega = [0.7, 3.0];
        let w: Vec<f64> = omega.iter().zip(&masses).map(|(o, m)| o * o * m).collect();
        let beta = 4.0;
        let basis = vec![1.0, 0.0, 0.0, 1.0];
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 2,
            free: 0,
            orbit_at: |_tau: f64| Ok(vec![0.0, 0.0]),
            tau_star: 0.3 * beta,
            omega_max: 3.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let exact: f64 = -omega
            .iter()
            .map(|value| crate::spectral::log_two_sinh(0.5 * beta * value).unwrap())
            .sum::<f64>();
        for integrator in [
            SymplecticIntegrator::StormerVerlet,
            SymplecticIntegrator::Yoshida4,
            SymplecticIntegrator::Suzuki4,
            SymplecticIntegrator::Yoshida6,
            SymplecticIntegrator::ProcessedP3S4,
            SymplecticIntegrator::GaussLegendre4,
            SymplecticIntegrator::BlanesCasasMuruaOmf4,
            SymplecticIntegrator::BlanesCasasMuruaSrkn6b,
        ] {
            let got = sector_ratio_with_options(
                &problem,
                &mut Harmonic { w: w.clone() },
                crate::hill::action_tolerance(),
                SectorOptions {
                    integrator,
                    ..SectorOptions::default()
                },
            )
            .unwrap();
            assert!(
                (got.raw - exact).abs() <= got.bar,
                "{integrator:?}: raw {} exact {exact} bar {}",
                got.raw,
                got.bar
            );
        }
    }

    #[test]
    fn free_translation_gives_zero() {
        let masses = vec![1.5, 1.5];
        let omega = 1.3;
        let w = vec![0.0, omega * omega * 1.5];
        let beta = 5.0;
        let basis = vec![0.0, 1.0];
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 1,
            free: 1,
            orbit_at: |_tau: f64| Ok(vec![0.0, 0.0]),
            tau_star: 0.4 * beta,
            omega_max: omega,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 1,
            precise: true,
        };
        let tol = crate::hill::action_tolerance();
        let got = sector_ratio(&problem, &mut Harmonic { w }, tol).unwrap();
        let exact = -crate::spectral::log_two_sinh(0.5 * beta * omega).unwrap();
        assert!(
            (got.raw - exact).abs() <= got.bar,
            "raw {} exact {exact} bar {}",
            got.raw,
            got.bar
        );
    }

    #[test]
    fn forman_trace_projects_the_supplied_kernel() {
        let operator = vec![0.0, 0.0, 0.0, -2.0];
        let first = vec![0.0, 0.0, 0.0, -3.0];
        let second = vec![0.0, 0.0, 0.0, -5.0];
        let kernel_projector = vec![1.0, 0.0, 0.0, 0.0];
        let zeros = [0.0; 4];
        let got = forman_tangent_trace(FormanTangentProblem {
            operator: &operator,
            first_tangent: &first,
            second_tangent: &second,
            kernel_projector: &kernel_projector,
            kernel_projector_first: &zeros,
            kernel_projector_second: &zeros,
            log_gram_first: 0.2,
            log_gram_second: 0.3,
            n: 2,
            rank: 1,
        })
        .unwrap();
        assert_eq!(got.first, 1.7);
        assert_eq!(got.second, 0.55);
        assert_eq!(got.first_bar.to_bits(), 4_402_036_418_898_873_594);
        assert_eq!(got.second_bar.to_bits(), 4_412_069_242_600_004_065);
        assert!(got.condition_upper >= 2.0);
    }

    #[test]
    fn forman_trace_includes_the_moving_kernel_projector() {
        let operator = [0.0, 0.0, 0.0, -2.0];
        let kernel = [1.0, 0.0, 0.0, 0.0];
        let kernel_first = [0.0, 1.0, 1.0, 0.0];
        let kernel_second = [-2.0, 0.0, 0.0, 2.0];
        let operator_first = kernel_first.map(|x| 2.0 * x);
        let operator_second = kernel_second.map(|x| 2.0 * x);
        let got = forman_tangent_trace(FormanTangentProblem {
            operator: &operator,
            first_tangent: &operator_first,
            second_tangent: &operator_second,
            kernel_projector: &kernel,
            kernel_projector_first: &kernel_first,
            kernel_projector_second: &kernel_second,
            log_gram_first: 0.0,
            log_gram_second: 0.0,
            n: 2,
            rank: 1,
        })
        .unwrap();
        assert_eq!(got.first, 0.0);
        assert_eq!(got.second, 0.0);
        assert!(got.first_bar > 0.0);
        assert!(got.second_bar > 0.0);
    }

    #[test]
    fn forman_trace_refuses_uncertified_algebraic_inputs() {
        let operator = [0.0, 0.0, 0.0, 2.0];
        let first = [0.0; 4];
        let second = [0.0; 4];
        let kernel = [1.0, 0.0, 0.0, 0.0];
        let zeros = [0.0; 4];

        let nonsymmetric_operator = [0.0, 1.0, 0.0, 2.0];
        assert!(matches!(
            forman_tangent_trace(forman_problem(
                &nonsymmetric_operator,
                &first,
                &second,
                &kernel,
                &zeros,
                &zeros,
            )),
            Err(SiError::Value(_))
        ));

        let oblique_kernel = [1.0, 1.0, 0.0, 0.0];
        assert!(matches!(
            forman_tangent_trace(forman_problem(
                &operator,
                &first,
                &second,
                &oblique_kernel,
                &zeros,
                &zeros,
            )),
            Err(SiError::Value(_))
        ));

        let invalid_first = [1.0, 0.0, 0.0, 1.0];
        assert!(matches!(
            forman_tangent_trace(forman_problem(
                &operator,
                &first,
                &second,
                &kernel,
                &invalid_first,
                &zeros,
            )),
            Err(SiError::Value(_))
        ));

        let invalid_second = [1.0, 0.0, 0.0, 1.0];
        assert!(matches!(
            forman_tangent_trace(forman_problem(
                &operator,
                &first,
                &second,
                &kernel,
                &zeros,
                &invalid_second,
            )),
            Err(SiError::Value(_))
        ));

        let incompatible_operator_first = [1.0, 0.0, 0.0, 0.0];
        assert!(matches!(
            forman_tangent_trace(forman_problem(
                &operator,
                &incompatible_operator_first,
                &second,
                &kernel,
                &zeros,
                &zeros,
            )),
            Err(SiError::Value(_))
        ));
    }

    #[test]
    fn forman_trace_pins_each_symmetry_and_projector_refusal() {
        let operator = [0.0, 0.0, 0.0, -2.0];
        let first = [0.0, 0.0, 0.0, -3.0];
        let second = [0.0, 0.0, 0.0, -5.0];
        let kernel = [1.0, 0.0, 0.0, 0.0];
        let zeros = [0.0; 4];
        let refused = [
            forman_tangent_trace(forman_problem(
                &operator,
                &[0.0, 1.0e-10, 0.0, -3.0],
                &second,
                &kernel,
                &zeros,
                &zeros,
            )),
            forman_tangent_trace(forman_problem(
                &operator,
                &first,
                &[0.0, 1.0e-10, 0.0, -5.0],
                &kernel,
                &zeros,
                &zeros,
            )),
            forman_tangent_trace(forman_problem(
                &operator,
                &first,
                &second,
                &kernel,
                &zeros,
                &[0.0, 1.0e-10, 0.0, 0.0],
            )),
            forman_tangent_trace(forman_problem(
                &operator,
                &first,
                &second,
                &[1.0, 0.0, 0.0, 1.0e-10],
                &zeros,
                &zeros,
            )),
            forman_tangent_trace(forman_problem(
                &[1.0e-10, 0.0, 0.0, -2.0],
                &first,
                &second,
                &kernel,
                &zeros,
                &zeros,
            )),
            forman_tangent_trace(forman_problem(
                &[0.0; 4],
                &[0.0; 4],
                &[0.0; 4],
                &[0.5, 0.0, 0.0, 0.5],
                &zeros,
                &zeros,
            )),
        ];
        assert!(refused
            .iter()
            .all(|result| { matches!(result, Err(SiError::Value(_)) | Err(SiError::Runtime(_))) }));
    }

    #[test]
    fn forman_trace_refuses_non_rate_index_with_typed_error() {
        let operator = [0.0, 0.0, 0.0, 2.0];
        let zeros = [0.0; 4];
        let kernel = [1.0, 0.0, 0.0, 0.0];
        let error = forman_tangent_trace(FormanTangentProblem {
            operator: &operator,
            first_tangent: &zeros,
            second_tangent: &zeros,
            kernel_projector: &kernel,
            kernel_projector_first: &zeros,
            kernel_projector_second: &zeros,
            log_gram_first: 0.0,
            log_gram_second: 0.0,
            n: 2,
            rank: 1,
        })
        .unwrap_err();
        assert!(matches!(error, SiError::Index { .. }));

        let operator = [
            0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, -3.0,
        ];
        let kernel = [
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let zeros = [0.0; 16];
        let error = forman_tangent_trace(FormanTangentProblem {
            operator: &operator,
            first_tangent: &zeros,
            second_tangent: &zeros,
            kernel_projector: &kernel,
            kernel_projector_first: &zeros,
            kernel_projector_second: &zeros,
            log_gram_first: 0.0,
            log_gram_second: 0.0,
            n: 4,
            rank: 1,
        })
        .unwrap_err();
        assert!(matches!(
            error,
            SiError::Index {
                expected: 1,
                found: 3,
                ..
            }
        ));
    }

    #[test]
    fn integrator_orders_match_non_autonomous_measurements() {
        assert_eq!(SymplecticIntegrator::StormerTwoStep.order(), 2);
        assert_eq!(SymplecticIntegrator::StormerVerlet.order(), 2);
        assert_eq!(SymplecticIntegrator::ProcessedP3S4.order(), 2);
        assert_eq!(SymplecticIntegrator::Yoshida4.order(), 4);
        assert_eq!(SymplecticIntegrator::Suzuki4.order(), 4);
        assert_eq!(SymplecticIntegrator::GaussLegendre4.order(), 4);
        assert_eq!(SymplecticIntegrator::BlanesCasasMuruaOmf4.order(), 4);
        assert_eq!(SymplecticIntegrator::BlanesCasasMuruaSrkn6b.order(), 4);
        assert_eq!(SymplecticIntegrator::Yoshida6.order(), 6);
    }

    #[test]
    fn coarse_panels_follow_the_stormer_radius() {
        let small = coarse_panels(0.25, 0.4, 1.0).expect("phase 0.1");
        assert_eq!(small, 1);
        let phase = 3.2_f64;
        let tol = 1.0_f64;
        let coefficient = phase / phase.tanh() / 24.0 + 1.0 / 8.0;
        let from_error = phase * (coefficient / tol).sqrt();
        let both = coarse_panels(1.0, phase, tol).expect("phase 3.2");
        assert_eq!(both, (phase + from_error).ceil() as usize);
        assert!(both > phase.ceil() as usize);
        assert!(both > from_error.ceil() as usize);
        let missing = coarse_panels(0.0, 4.0, 1.0e-8).expect_err("no phase");
        assert!(matches!(
            missing,
            SiError::Golden(GoldenRefusal::MissingPanel)
        ));
    }

    #[test]
    fn the_leading_stormer_term_bounds_a_harmonic_segment() {
        let omega = 1.0_f64;
        let tau = 1.0_f64;
        let phase = omega * tau;
        let exact = phase.sinh() / omega;
        let steps = 512usize;
        let mut surface = Harmonic {
            w: vec![omega * omega],
        };
        let (blocks, _) = stormer_monodromy(&|_u: f64| vec![0.0], &[1.0], &mut surface, tau, steps)
            .expect("stormer");
        let ln_err = (blocks.b[0].abs().ln() - exact.ln()).abs();
        let h = tau / steps as f64;
        let coefficient = phase / phase.tanh() / 24.0 + 1.0 / 8.0;
        let ratio = ln_err / (omega * h).powi(2);
        assert!(
            (ratio - coefficient).abs() <= 1.0e-4 * coefficient,
            "measured {ratio:.6e} against {coefficient:.6e}"
        );
        let tol = 1.0e-6_f64;
        let count = coarse_panels(omega, tau, tol).expect("panels");
        let mut surface = Harmonic {
            w: vec![omega * omega],
        };
        let (blocks, _) = stormer_monodromy(&|_u: f64| vec![0.0], &[1.0], &mut surface, tau, count)
            .expect("stormer");
        let held = (blocks.b[0].abs().ln() - exact.ln()).abs();
        assert!(
            held <= tol,
            "ln|det B| error {held:.3e} at {count} panels exceeds {tol:.3e}"
        );
    }

    #[test]
    fn open_segment_matches_the_harmonic_monodromy() {
        let mass = 2.0;
        let omega = 0.7;
        let curvature = mass * omega * omega;
        struct Curve {
            w: f64,
        }
        impl Pes for Curve {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                _n_dof: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                crate::pes::PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: None,
                    hessian: None,
                }
            }
            fn directional(
                &mut self,
                _x: &[f64],
                v: &[f64],
            ) -> Result<crate::pes::DirectionalProduct, SiError> {
                Ok(crate::pes::DirectionalProduct::quadratic(
                    vec![self.w * v[0]],
                    2,
                    self.w.abs(),
                ))
            }
        }
        for tau in [1.5_f64, -0.8] {
            let got = segment_monodromy(
                &|_| vec![0.0],
                &[mass],
                tau,
                omega,
                &mut Curve { w: curvature },
                1e-9,
            )
            .expect("harmonic monodromy");
            let a = (omega * tau).cosh();
            let b = (omega * tau).sinh() / omega;
            let c = omega * (omega * tau).sinh();
            let d = a;
            assert!(
                (got.a[0] - a).abs() < 1e-8
                    && (got.b[0] - b).abs() < 1e-8
                    && (got.c[0] - c).abs() < 1e-8
                    && (got.d[0] - d).abs() < 1e-8,
                "tau {tau}: A {} ({a}) B {} ({b}) C {} ({c}) D {} bar {}",
                got.a[0],
                got.b[0],
                got.c[0],
                got.d[0],
                got.bar
            );
            assert!(got.products > 0, "products {}", got.products);
            assert!(got.bar < 1e-8, "bar {}", got.bar);
            assert!(got.level >= 2, "level {}", got.level);
        }
    }

    /// Two decoupled harmonic directions. Every block is `2 x 2`, so each
    /// of `A`, `B`, `C`, `D` has to come from its own quarter of the flat
    /// table; at `dim == 1` a slice bound of `2 / width` equals `2 * width`.
    #[test]
    fn open_segment_matches_a_two_dimensional_harmonic_monodromy() {
        struct Diagonal {
            w: [f64; 2],
        }
        impl Pes for Diagonal {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                _n_dof: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                crate::pes::PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: None,
                    hessian: None,
                }
            }
            fn directional(
                &mut self,
                _x: &[f64],
                v: &[f64],
            ) -> Result<crate::pes::DirectionalProduct, SiError> {
                Ok(crate::pes::DirectionalProduct::quadratic(
                    vec![self.w[0] * v[0], self.w[1] * v[1]],
                    2,
                    self.w[0].abs() + self.w[1].abs(),
                ))
            }
        }
        let masses = [2.0, 1.0];
        let omegas = [0.7_f64, 0.4];
        let tau = 1.5;
        let got = segment_monodromy(
            &|_| vec![0.0, 0.0],
            &masses,
            tau,
            omegas[0],
            &mut Diagonal {
                w: [masses[0] * omegas[0].powi(2), masses[1] * omegas[1].powi(2)],
            },
            1e-7,
        )
        .expect("two-dimensional harmonic monodromy");
        assert_eq!(
            [got.a.len(), got.b.len(), got.c.len(), got.d.len()],
            [4, 4, 4, 4]
        );
        for (i, &w) in omegas.iter().enumerate() {
            for j in 0..2 {
                let k = 2 * i + j;
                let (a, b, c) = if i == j {
                    ((w * tau).cosh(), (w * tau).sinh() / w, w * (w * tau).sinh())
                } else {
                    (0.0, 0.0, 0.0)
                };
                assert!(
                    (got.a[k] - a).abs() < 1e-6,
                    "A[{k}] {} against {a}",
                    got.a[k]
                );
                assert!(
                    (got.b[k] - b).abs() < 1e-6,
                    "B[{k}] {} against {b}",
                    got.b[k]
                );
                assert!(
                    (got.c[k] - c).abs() < 1e-6,
                    "C[{k}] {} against {c}",
                    got.c[k]
                );
                assert!(
                    (got.d[k] - a).abs() < 1e-6,
                    "D[{k}] {} against {a}",
                    got.d[k]
                );
            }
        }
    }

    enum Profile {
        Step { high: f64 },
        Tanh { high: f64, width: f64 },
    }

    struct ProfileCurvature {
        profile: Profile,
    }

    impl Pes for ProfileCurvature {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            let _ = xs;
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: Some(vec![0.0; n_geom * n_dof]),
                hessian: Some(vec![0.0; n_geom * n_dof * n_dof]),
            }
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let w = self.curvature(x[0]);
            Ok(crate::pes::DirectionalProduct::quadratic(
                vec![w * v[0]],
                2,
                w.abs(),
            ))
        }
    }

    impl ProfileCurvature {
        fn curvature(&self, x: f64) -> f64 {
            match self.profile {
                Profile::Step { high } => {
                    if x < 0.3 {
                        1.0
                    } else {
                        high
                    }
                }
                Profile::Tanh { high, width } => {
                    let s = ((x - 0.3) / width).tanh();
                    0.5 * (1.0 + high) + 0.5 * (high - 1.0) * s
                }
            }
        }
    }

    #[test]
    fn a_step_in_the_curvature_stalls() {
        let mut pes = ProfileCurvature {
            profile: Profile::Step { high: 4.0 },
        };
        let err = segment_monodromy(&|u| vec![u / 1.5], &[1.0], 1.5, 1.6, &mut pes, 5.0e-8)
            .expect_err("stall");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::MonodromyStalled { level }) if level >= 3
        ));
    }

    /// Gaps 7.23e-3, 1.48e-3, 1.55e-2. Half of the second is inside 1e-3.
    /// That gap is held, and the next gap grows, so it is not a certificate.
    #[test]
    fn a_steep_curvature_does_not_certify_its_level_three_gap() {
        let mut pes = ProfileCurvature {
            profile: Profile::Tanh {
                high: 4.0,
                width: 2.0e-5,
            },
        };
        let got = segment_monodromy(&|u| vec![u / 1.5], &[1.0], 1.5, 2.0, &mut pes, 1.0e-3);
        assert!(
            matches!(
                got,
                Err(SiError::Sector(SectorRefusal::UnboundedGap {
                    level: 4,
                    ..
                }))
            ),
            "a level-3 gap whose next gap grows must be refused, got {got:?}"
        );
    }

    struct Branchy;

    impl Pes for Branchy {
        fn evaluate(
            &mut self,
            xs: &[f64],
            n_geom: usize,
            n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            let x = xs[0];
            let t = if x > 0.3 { x - 0.3 } else { 0.0 };
            crate::pes::PesDeriv {
                energy: vec![0.5 * t * t; n_geom],
                gradient: Some(vec![t; n_geom * n_dof]),
                hessian: Some(vec![1.0 + 3.0 * t; n_geom * n_dof * n_dof]),
            }
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let t = if x[0] > 0.3 { x[0] - 0.3 } else { 0.0 };
            let w = 1.0 + 3.0 * t;
            Ok(crate::pes::DirectionalProduct::quadratic(
                vec![w * v[0]],
                2,
                w.abs(),
            ))
        }
    }

    #[test]
    fn a_nan_orbit_is_refused_before_the_blocks() {
        let mut pes = Branchy;
        let err = segment_monodromy(&|_u| vec![f64::NAN], &[1.0], 1.5, 1.6, &mut pes, 5.0e-8)
            .expect_err("nan");
        assert!(matches!(
            err,
            SiError::Golden(GoldenRefusal::NonFiniteOrbit)
        ));
        let got = segment_monodromy(&|u| vec![u / 1.5], &[1.0], 1.5, 1.6, &mut pes, 5.0e-8)
            .expect("finite orbit");
        assert!(got
            .a
            .iter()
            .chain(got.b.iter())
            .all(|value| value.is_finite()));
        assert!(got.level >= 2, "level {}", got.level);
    }

    #[test]
    fn log_det_spd_matches_analytic_kac_murdock_szego_for_n_ge_32_and_refuses_indefinite() {
        let n = 40usize;
        let rho = 0.5_f64;
        let mut kms = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                kms[i * n + j] = rho.powi(i.abs_diff(j) as i32);
            }
        }
        let got = log_det_spd(&kms, n).expect("SPD KMS matrix");
        let expected = ((n - 1) as f64) * (1.0 - rho * rho).ln();
        assert!(
            (got - expected).abs() < 1e-12,
            "got {got} vs expected {expected}"
        );

        let mut indefinite = kms;
        indefinite[0] = -1.0;
        let err = log_det_spd(&indefinite, n).expect_err("indefinite must fail");
        assert!(matches!(err, SiError::Runtime(_)));
    }

    /// Diagonal curvature whose first coordinate has Dirichlet kernel
    /// `ψ = sin θ + shape sin 3θ`, `θ = π τ / T`, and whose second coordinate
    /// is a constant oscillator.
    struct SeparableKink {
        shape: f64,
        omega: f64,
        kappa: f64,
    }

    impl Pes for SeparableKink {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            _n: usize,
            _d: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            unreachable!("the determinant only asks for directional products")
        }

        fn directional(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let theta = self.kappa * x[0];
            let sine = theta.sin();
            let sine3 = (3.0 * theta).sin();
            let denominator = sine + self.shape * sine3;
            let numerator = sine + 9.0 * self.shape * sine3;
            // `sin θ + shape sin 3θ` has simple zeros at the half-period ends,
            // where the quotient tends to `(1 + 27 shape) / (1 + 3 shape)`.
            let factor = if sine == 0.0 && sine3 == 0.0 {
                (1.0 + 27.0 * self.shape) / (1.0 + 3.0 * self.shape)
            } else {
                numerator / denominator
            };
            let mut value = vec![0.0; v.len()];
            value[0] = -self.kappa * self.kappa * factor * v[0];
            if v.len() == 2 {
                value[1] = self.omega * self.omega * v[1];
            }
            Ok(crate::pes::DirectionalProduct::quadratic(
                value,
                v.len() as u64,
                1.0,
            ))
        }
    }

    #[test]
    fn fairgrieve_jepson_agrees_with_the_harmonic_ratio_across_integrators() {
        let beta = 4.0;
        let half = 0.5 * beta;
        let shape = 0.2;
        let omega = 1.5;
        let kappa = std::f64::consts::PI / half;
        let tau_star = 0.5 * half;
        let theta = kappa * tau_star;
        let psi = theta.sin() + shape * (3.0 * theta).sin();
        let psi_dot = kappa * (theta.cos() + 3.0 * shape * (3.0 * theta).cos());
        // ∫₀^T ψ² dτ = (T/2) (1 + shape²). The modes are orthogonal on [0, π].
        let norm = 0.5 * half * (1.0 + shape * shape);
        let harmonic = -crate::spectral::log_two_sinh(0.5 * beta * omega).unwrap();
        // Gel'fand–Yaglom: the Dirichlet solution with φ(0)=0, φ'(0)=1 is
        // ψ/ψ'(0), and a simple zero at T replaces ln|φ(T)| by ln ∫φ².
        // The Neumann end velocity is 8 π κ shape / ((1-shape)^{3/2} √(1+3 shape)).
        let psi_prime_0 = kappa * (1.0 + 3.0 * shape);
        let end_velocity = 8.0 * kappa * std::f64::consts::PI * shape
            / ((1.0 - shape) * (1.0 - shape).sqrt() * (1.0 + 3.0 * shape).sqrt());
        let raw_zero = -0.5
            * ((4.0_f64).ln() + (norm / (psi_prime_0 * psi_prime_0)).ln() + end_velocity.ln())
            + beta.ln();
        let exact = raw_zero + harmonic;
        let kink = || SectorModes {
            psi: vec![psi, 0.0],
            psi_dot: vec![psi_dot, 0.0],
            norm: vec![norm],
            count: 1,
        };
        let masses = vec![1.0, 1.0];
        let basis = vec![1.0, 0.0, 0.0, 1.0];
        let problem = || SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 2,
            free: 0,
            orbit_at: |tau: f64| Ok(vec![tau, 0.0]),
            tau_star,
            // The kernel curvature peaks at frequency π, above the oscillator.
            // The next whole number puts the match time on a node.
            omega_max: 4.0,
            dirichlet: kink(),
            neumann: SectorModes::none(),
            removed: 1,
            precise: true,
        };
        for integrator in [
            SymplecticIntegrator::StormerTwoStep,
            SymplecticIntegrator::StormerVerlet,
            SymplecticIntegrator::Yoshida4,
            SymplecticIntegrator::ProcessedP3S4,
            SymplecticIntegrator::GaussLegendre4,
            SymplecticIntegrator::BlanesCasasMuruaOmf4,
            SymplecticIntegrator::BlanesCasasMuruaSrkn6b,
        ] {
            let options = SectorOptions {
                integrator,
                ..SectorOptions::default()
            };
            let got = sector_ratio_with_options(
                &problem(),
                &mut SeparableKink {
                    shape,
                    omega,
                    kappa,
                },
                crate::hill::action_tolerance(),
                options.with_fairgrieve_jepson(true),
            )
            .unwrap_or_else(|err| panic!("{integrator:?}: {err}"));
            assert!(
                (got.raw - exact).abs() <= got.bar,
                "{integrator:?}: raw {} exact {exact} bar {}",
                got.raw,
                got.bar
            );
            let dirichlet = got
                .dirichlet_cond
                .expect("the Störmer path records a Dirichlet condition");
            let neumann = got
                .neumann_cond
                .expect("the Störmer path records a Neumann condition");
            let schur = got
                .kink_schur_abs
                .expect("the Störmer path records a kink Schur magnitude");
            assert!(dirichlet.is_finite() && dirichlet >= 1.0);
            // The Neumann complement of one kink in two directions is 1×1,
            // so Fairgrieve–Jepson reports condition 1. The removal route
            // reports the condition of the full 2×2 block instead.
            assert_eq!(neumann, 1.0, "{integrator:?}: Neumann condition {neumann}");
            assert!(
                schur.is_finite() && schur > 0.0,
                "{integrator:?}: schur {schur}"
            );
            let plain = sector_ratio_with_options(
                &problem(),
                &mut SeparableKink {
                    shape,
                    omega,
                    kappa,
                },
                crate::hill::action_tolerance(),
                options,
            )
            .unwrap_or_else(|err| panic!("{integrator:?} removal: {err}"));
            let plain_neumann = plain
                .neumann_cond
                .expect("the removal route records a Neumann condition");
            assert!(
                plain_neumann > 1.0,
                "{integrator:?}: removal Neumann condition {plain_neumann}"
            );
            assert!(
                (plain.raw - exact).abs() <= plain.bar,
                "{integrator:?} removal: raw {} exact {exact} bar {}",
                plain.raw,
                plain.bar
            );
        }
    }

    #[test]
    fn solve_precise_refuses_a_non_finite_overlap_before_pivoting() {
        let finite = vec![
            TwoFloat::from(2.0),
            TwoFloat::from(0.0),
            TwoFloat::from(0.0),
            TwoFloat::from(4.0),
        ];
        let solved = solve_precise(finite, 2, vec![TwoFloat::from(2.0), TwoFloat::from(8.0)])
            .expect("finite overlap");
        assert!((precise(solved[0]) - 1.0).abs() <= 1.0e-12);
        assert!((precise(solved[1]) - 2.0).abs() <= 1.0e-12);
        let identity = vec![
            TwoFloat::from(1.0),
            TwoFloat::from(0.0),
            TwoFloat::from(0.0),
            TwoFloat::from(1.0),
        ];
        assert!(matches!(
            solve_precise(
                identity,
                2,
                vec![TwoFloat::from(1.0), TwoFloat::from(f64::NAN)]
            ),
            Err(SiError::Runtime(_))
        ));
    }

    #[test]
    fn fj_grid_kink_schur_refuses_invalid_inputs() {
        let w = vec![vec![1.0, 0.0, 0.0, 1.0]; 4];
        assert!(matches!(
            fj_grid_kink_schur(&[0.1], &w[..1], 2, 0, &[1.0, 0.0], &[0.0, 1.0], None),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            fj_grid_kink_schur(
                &[0.1, 0.1, 0.1, 0.1],
                &w,
                2,
                0,
                &[1.0, 0.0],
                &[0.0, 1.0],
                None
            ),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            fj_grid_kink_schur(&[0.1, 0.1, 0.1, 0.1], &w, 2, 2, &[1.0], &[0.0, 1.0], None),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            fj_grid_kink_schur(
                &[0.1, 0.1, 0.1, 0.1],
                &w,
                2,
                2,
                &[1.0, 0.0],
                &[0.0, 1.0],
                Some((&[1.0, 0.0], &[0.0, 1.0], 2))
            ),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            fj_grid_kink_schur(
                &[0.1, f64::NAN, 0.1, 0.1],
                &w,
                2,
                2,
                &[1.0, 0.0],
                &[0.0, 1.0],
                None
            ),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            fj_grid_kink_schur(
                &[0.1, 0.1, 0.1, 0.1],
                &w,
                2,
                2,
                &[f64::NAN, 0.0],
                &[0.0, 1.0],
                None
            ),
            Err(SiError::Value(_))
        ));
        let mut nan_curvature = w.clone();
        nan_curvature[1][0] = f64::NAN;
        assert!(matches!(
            fj_grid_kink_schur(
                &[0.1, 0.1, 0.1, 0.1],
                &nan_curvature,
                2,
                2,
                &[1.0, 0.0],
                &[0.0, 1.0],
                None
            ),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            fj_grid_kink_schur(
                &[0.1, 0.1, 0.1, 0.1],
                &w,
                2,
                2,
                &[1.0, 0.0],
                &[0.0, 1.0],
                Some((&[f64::NAN, 0.0], &[0.0, 0.0], 1))
            ),
            Err(SiError::Value(_))
        ));
    }

    #[test]
    fn solve_precise_refuses_a_finite_input_that_overflows() {
        let solved = solve_precise(vec![TwoFloat::from(1e-308)], 1, vec![TwoFloat::from(1e308)]);
        assert!(matches!(solved, Err(SiError::Runtime(_))));
    }

    #[test]
    fn block_condition_number_types_an_unavailable_svd() {
        assert!(matches!(
            block_condition_number(&[TwoFloat::from(f64::NAN)], 1),
            Err(SiError::ConditioningSvd)
        ));
        assert!(matches!(
            block_condition_number(&[TwoFloat::from(0.0)], 1),
            Err(SiError::ConditioningSvd)
        ));
        assert!(matches!(
            block_condition_number(
                &[
                    TwoFloat::from(1.0),
                    TwoFloat::from(0.0),
                    TwoFloat::from(0.0),
                    TwoFloat::from(0.0),
                ],
                2
            ),
            Err(SiError::ConditioningSvd)
        ));
    }

    #[test]
    fn inverse_growth_scale_keeps_a_product_that_overflows_f64() {
        let bare = (1e200_f64 / 1e-200_f64) * (1e-200_f64 / 1e200_f64);
        assert!(!bare.is_finite());
        let mut huge = vec![vec![TwoFloat::from(1e200)]];
        let mut huge_log = vec![0.0];
        absorb_inverse_norm(&mut huge, &mut huge_log, 0, TwoFloat::from(1e-200))
            .expect("scale the overflowing column");
        let mut tiny = vec![vec![TwoFloat::from(1e-200)]];
        let mut tiny_log = vec![0.0];
        absorb_inverse_norm(&mut tiny, &mut tiny_log, 0, TwoFloat::from(1e200))
            .expect("scale the compensating column");
        let paired = inverse_pair(huge[0][0], huge_log[0], tiny[0][0], tiny_log[0], -1.0)
            .expect("the scaled product stays in range");
        let value = precise(paired);
        assert!(value.is_finite());
        assert!((value + 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_zero_inverse_axpy_does_not_replace_a_dominated_column() {
        let mut aux = vec![vec![TwoFloat::from(3.0)], vec![TwoFloat::from(4.0)]];
        let mut logs = vec![100.0, 0.0];
        absorb_inverse_axpy(&mut aux, &mut logs, 1, 0, TwoFloat::from(0.0))
            .expect("a zero coefficient is defined");
        assert_eq!(precise(aux[1][0]), 4.0);
        assert_eq!(logs[1], 0.0);
        assert_eq!(precise(aux[0][0]), 3.0);
        assert_eq!(logs[0], 100.0);

        let mut replaced = vec![vec![TwoFloat::from(3.0)], vec![TwoFloat::from(4.0)]];
        let mut replaced_logs = vec![100.0, 0.0];
        absorb_inverse_axpy(&mut replaced, &mut replaced_logs, 1, 0, TwoFloat::from(2.0))
            .expect("a nonzero dominated update still replaces the column");
        assert!((precise(replaced[1][0]) + 6.0).abs() < 1e-12);
        assert_eq!(replaced_logs[1], 100.0);
    }

    #[test]
    fn inverse_pair_keeps_a_finite_product_of_underflowing_mantissas() {
        let mantissa = TwoFloat::from(1.0e-200);
        let scale = 200.0 * 10.0_f64.ln();
        let paired = inverse_pair(mantissa, scale, mantissa, scale, 1.0)
            .expect("compensating scales keep the product finite");
        let value = precise(paired);
        assert!(value.is_finite());
        assert!((value - 1.0).abs() < 1e-9);
        let negative = inverse_pair(-mantissa, scale, mantissa, scale, 1.0)
            .expect("the mantissa sign survives the log-domain product");
        assert!((precise(negative) + 1.0).abs() < 1e-9);
    }

    #[test]
    fn inverse_pair_accepts_a_representable_product_past_the_old_cutoff() {
        let log_abs = 709.0_f64;
        assert!(log_abs > 700.0);
        assert!(log_abs < f64::MAX.ln());
        let paired = inverse_pair(TwoFloat::from(1.0), log_abs, TwoFloat::from(1.0), 0.0, 1.0)
            .expect("709 is still a finite exponential");
        let value = precise(paired);
        assert!(value.is_finite());
        assert!((value.ln() - log_abs).abs() < 1e-8);
        assert!(matches!(
            inverse_pair(TwoFloat::from(1.0), 710.0, TwoFloat::from(1.0), 0.0, 1.0),
            Err(SiError::Runtime(_))
        ));
    }

    #[test]
    fn inverse_growth_error_pins_the_unscaled_and_scaled_products() {
        // 2 * 4 is exact, and exp(ln 2 + ln 4) is not, so the unscaled
        // branch is distinct from the exponential branch.
        let unscaled = inverse_pair_abs_error(TwoFloat::from(2.0), 0.0, TwoFloat::from(4.0), 0.0)
            .expect("a zero scale is a TwoFloat product");
        let gamma_one = rounding_gamma(1).expect("one operation stays inside gamma");
        assert_eq!(unscaled.to_bits(), (8.0 * gamma_one).to_bits());

        let zero = inverse_pair_abs_error(TwoFloat::from(0.0), 1.5, TwoFloat::from(4.0), -2.5)
            .expect("a zero mantissa has an empty product");
        assert_eq!(zero, 0.0);

        let left_log = 0.5;
        let right_log = 0.25;
        let scaled = inverse_pair_abs_error(
            TwoFloat::from(2.0),
            left_log,
            TwoFloat::from(4.0),
            right_log,
        )
        .expect("a moderate scale stays finite");
        let log_abs = left_log + right_log + 2.0_f64.ln() + 4.0_f64.ln();
        let gamma_scaled = rounding_gamma(3 * crate::certified_math::ELEMENTARY_STEPS)
            .expect("the elementary charge stays inside gamma");
        assert_eq!(scaled.to_bits(), (log_abs.exp() * gamma_scaled).to_bits());
        assert!(matches!(
            inverse_pair_abs_error(TwoFloat::from(1.0), 710.0, TwoFloat::from(1.0), 0.0),
            Err(SiError::Runtime(_))
        ));
        assert!(matches!(
            inverse_pair_abs_error(TwoFloat::from(f64::NAN), 0.5, TwoFloat::from(1.0), 0.5),
            Err(SiError::Runtime(_))
        ));

        let logs = vec![0.0];
        let unscaled_block = inverse_growth_abs_error(
            &[vec![TwoFloat::from(2.0)]],
            &logs,
            &[vec![TwoFloat::from(4.0)]],
            &logs,
        )
        .expect("an unscaled 1x1 block has a finite radius");
        let unscaled_expected = unscaled + gamma_one * 8.0;
        assert_eq!(unscaled_block.to_bits(), unscaled_expected.to_bits());

        let scaled_block = inverse_growth_abs_error(
            &[vec![TwoFloat::from(2.0)]],
            &[left_log],
            &[vec![TwoFloat::from(4.0)]],
            &[right_log],
        )
        .expect("a scaled 1x1 block has a finite radius");
        let scaled_expected = scaled + gamma_one * log_abs.exp();
        assert_eq!(scaled_block.to_bits(), scaled_expected.to_bits());

        let mixed = inverse_growth_abs_error(
            &[vec![TwoFloat::from(2.0)]],
            &[0.0],
            &[vec![TwoFloat::from(4.0)]],
            &[right_log],
        )
        .expect("one nonzero scale still uses the exponential");
        let mixed_log = right_log + 2.0_f64.ln() + 4.0_f64.ln();
        let mixed_pair = mixed_log.exp() * gamma_scaled;
        let mixed_expected = mixed_pair + gamma_one * mixed_log.exp();
        assert_eq!(mixed.to_bits(), mixed_expected.to_bits());

        let vanished = inverse_growth_abs_error(
            &[vec![TwoFloat::from(0.0)]],
            &[left_log],
            &[vec![TwoFloat::from(4.0)]],
            &[right_log],
        )
        .expect("a zero factor contributes no magnitude");
        assert_eq!(vanished, 0.0);
    }

    #[test]
    fn propagation_estimate_uses_the_frame_maximum_without_a_unit_floor() {
        let frame = vec![vec![TwoFloat::from(1.0e-8)]];
        let log = vec![0.0];
        let err = propagation_abs_estimate(&[&frame], &[&log], 4, 2)
            .expect("a tiny frame still has a magnitude");
        let ops = 4 * 2 * 2 * 48;
        let gamma = rounding_gamma(ops).expect("the step count stays inside the gamma domain");
        let expected = gamma * 1.0e-8;
        assert_eq!(err.to_bits(), expected.to_bits());
        let legacy = (ops as f64) * f64::EPSILON * f64::EPSILON * 1.0e-8;
        assert!(err > legacy);
        assert!(err * 1.0e6 < gamma);

        let zero = vec![vec![TwoFloat::from(0.0)]];
        assert!(matches!(
            propagation_abs_estimate(&[&zero], &[&log], 4, 2),
            Err(SiError::Runtime(_))
        ));
        assert!(matches!(
            propagation_abs_estimate(&[], &[], 4, 2),
            Err(SiError::Runtime(_))
        ));

        let grown = vec![vec![TwoFloat::from(1.0e-8)]];
        let grown_log = vec![2.0_f64.ln()];
        let grown_err = propagation_abs_estimate(&[&grown], &[&grown_log], 4, 2)
            .expect("a scaled frame uses its exponential");
        let elementary = rounding_gamma(crate::certified_math::ELEMENTARY_STEPS)
            .expect("the elementary charge stays inside the gamma domain");
        let grown_expected = gamma * (1.0e-8 * (2.0 * (1.0 + elementary)));
        assert_eq!(grown_err.to_bits(), grown_expected.to_bits());
    }

    #[test]
    fn absorb_inverse_axpy_follows_each_scale_gap() {
        let mut moderate = vec![vec![TwoFloat::from(1.0)], vec![TwoFloat::from(4.0)]];
        let mut moderate_logs = vec![2.0, 1.0];
        absorb_inverse_axpy(&mut moderate, &mut moderate_logs, 1, 0, TwoFloat::from(2.0))
            .expect("a one-decade gap is a scaled subtraction");
        let expected = 4.0 - 2.0 * 1.0_f64.exp();
        assert!((precise(moderate[1][0]) - expected).abs() < 1.0e-12);
        assert_eq!(moderate_logs, vec![2.0, 1.0]);

        let mut edge = vec![vec![TwoFloat::from(3.0)], vec![TwoFloat::from(4.0)]];
        let mut edge_logs = vec![80.0, 0.0];
        absorb_inverse_axpy(&mut edge, &mut edge_logs, 1, 0, TwoFloat::from(2.0))
            .expect("a gap of 80 stays on the factor path");
        let edge_expected = 4.0 - 6.0 * 80.0_f64.exp();
        assert!((precise(edge[1][0]) - edge_expected).abs() / edge_expected.abs() < 1.0e-12);
        assert_eq!(edge_logs[1], 0.0);

        let mut below = vec![vec![TwoFloat::from(3.0)], vec![TwoFloat::from(4.0)]];
        let below_log = 80.0 + 1.0e-8;
        let mut below_logs = vec![0.0, below_log];
        absorb_inverse_axpy(&mut below, &mut below_logs, 1, 0, TwoFloat::from(2.0))
            .expect("a source below the gap is ignored");
        assert_eq!(precise(below[1][0]), 4.0);
        assert_eq!(below[1][0].lo(), 0.0);
        assert_eq!(below_logs[1], below_log);

        let mut boundary = vec![vec![TwoFloat::from(3.0)], vec![TwoFloat::from(4.0)]];
        let mut boundary_logs = vec![0.0, 80.0];
        absorb_inverse_axpy(&mut boundary, &mut boundary_logs, 1, 0, TwoFloat::from(2.0))
            .expect("a gap of exactly -80 still applies the factor");
        let boundary_expected =
            TwoFloat::from(4.0) - TwoFloat::from(6.0) * TwoFloat::from((-80.0_f64).exp());
        assert_eq!(boundary[1][0].hi(), boundary_expected.hi());
        assert_eq!(boundary[1][0].lo(), boundary_expected.lo());
        assert_eq!(boundary_logs[1], 80.0);
    }

    #[test]
    fn inverse_pair_keeps_the_unscaled_product_and_its_sign() {
        let positive = inverse_pair(TwoFloat::from(2.0), 0.0, TwoFloat::from(3.0), 0.0, 1.0)
            .expect("an unscaled product");
        let product = TwoFloat::from(2.0) * TwoFloat::from(3.0);
        assert_eq!(positive.hi(), product.hi());
        assert_eq!(positive.lo(), product.lo());
        let negative = inverse_pair(TwoFloat::from(2.0), 0.0, TwoFloat::from(3.0), 0.0, -1.0)
            .expect("a negative unscaled product");
        assert_eq!(precise(negative), -6.0);
        let unsigned = inverse_pair(TwoFloat::from(2.0), 0.0, TwoFloat::from(3.0), 0.0, 0.0)
            .expect("a zero sign does not negate");
        assert_eq!(precise(unsigned), 6.0);
        assert!(matches!(
            inverse_pair(
                TwoFloat::from(1.0e200),
                0.0,
                TwoFloat::from(1.0e200),
                0.0,
                1.0
            ),
            Err(SiError::Runtime(_))
        ));
        let zero = inverse_pair(TwoFloat::from(0.0), 5.0, TwoFloat::from(1.0), 5.0, 1.0)
            .expect("one zero mantissa is a zero product");
        assert_eq!(precise(zero), 0.0);
        assert!(matches!(
            inverse_pair(
                TwoFloat::from(f64::INFINITY),
                0.0,
                TwoFloat::from(1.0),
                1.0,
                1.0
            ),
            Err(SiError::Runtime(_))
        ));
        let limit = f64::MAX.ln();
        let at_limit = inverse_pair(TwoFloat::from(1.0), limit, TwoFloat::from(1.0), 0.0, 1.0)
            .expect("ln(f64::MAX) is still representable");
        assert!(precise(at_limit).is_finite());
        assert!((precise(at_limit).ln() - limit).abs() < 1.0e-8);
    }

    #[test]
    fn fairgrieve_jepson_option_builder_stores_the_requested_flag() {
        assert!(
            SectorOptions::default()
                .with_fairgrieve_jepson(true)
                .fairgrieve_jepson
        );
        assert!(
            !SectorOptions::default()
                .with_fairgrieve_jepson(false)
                .fairgrieve_jepson
        );
    }

    #[test]
    fn ef_is_the_negative_inverse_growth_product() {
        let r_d = vec![
            vec![TwoFloat::from(2.0), TwoFloat::from(0.0)],
            vec![TwoFloat::from(1.0), TwoFloat::from(3.0)],
        ];
        let r_n = vec![
            vec![TwoFloat::from(4.0), TwoFloat::from(0.0)],
            vec![TwoFloat::from(-1.0), TwoFloat::from(5.0)],
        ];
        let scale = vec![0.0, 0.0];
        let forward = inverse_growth_block(&r_d, &scale, &r_n, &scale, -1.0).expect("E_f");
        let backward = inverse_growth_block(&r_d, &scale, &r_n, &scale, 1.0).expect("E_b");
        let dots = [8.0, -2.0, 4.0, 14.0];
        for (index, dot) in dots.iter().enumerate() {
            assert!((precise(forward[index]) + dot).abs() < 1e-12);
            assert!((precise(backward[index]) - dot).abs() < 1e-12);
        }
    }

    #[test]
    fn bordered_schur_is_m11_minus_m10_m00_inv_m01() {
        let matrix = vec![
            TwoFloat::from(4.0),
            TwoFloat::from(1.0),
            TwoFloat::from(2.0),
            TwoFloat::from(1.0),
            TwoFloat::from(5.0),
            TwoFloat::from(3.0),
            TwoFloat::from(0.5),
            TwoFloat::from(0.25),
            TwoFloat::from(6.0),
        ];
        let (sigma, radius) = bordered_schur(&matrix, 3, 2).expect("bordered Schur");
        let det = 4.0 * 5.0 - 1.0 * 1.0;
        let z0 = (5.0 * 2.0 - 1.0 * 3.0) / det;
        let z1 = (-2.0 + 4.0 * 3.0) / det;
        let independent = 6.0 - (0.5 * z0 + 0.25 * z1);
        let got = precise(sigma);
        assert!((got - independent).abs() < 1e-12);
        assert!((got - 6.0).abs() > 1e-6);
        assert!(radius.is_finite() && radius < 1e-8);
    }

    #[test]
    fn quadrature_steps_converge_the_two_mode_kink_schur() {
        let schur = |steps: usize| -> FjSchur {
            let h = 1.0 / steps as f64;
            let durations = vec![h; steps];
            let curvature = vec![vec![1.0, 0.0, 0.0, -0.25]; steps];
            fj_grid_kink_schur(
                &durations,
                &curvature,
                2,
                steps / 2,
                &[1.0, 0.0],
                &[0.0, 0.0],
                None,
            )
            .expect("two-mode Schur")
        };
        let coarse = schur(16);
        let middle = schur(32);
        let fine = schur(64);
        for estimate in [&coarse, &middle, &fine] {
            assert!(estimate.value.is_finite());
            assert!(estimate.abs_error < estimate.value.abs());
        }
        let coarse_gap = (coarse.value - middle.value).abs();
        let fine_gap = (middle.value - fine.value).abs();
        assert!(fine_gap < coarse_gap / 2.0);
    }

    #[test]
    fn fj_grid_kink_schur_uses_the_negative_forward_block() {
        // One binary step each way and zero curvature. The production literal
        // inside `fj_grid_kink_schur` is the `-1` passed to
        // `inverse_growth_block`. This oracle writes that minus itself, so
        // flipping the production literal to `+1` lands on `positive`.
        let h = 0.25_f64;
        let curvature = 0.0_f64;
        let step = |mut y: f64, mut p: f64, step_h: f64| -> (f64, f64, f64) {
            y += 0.5 * step_h * p;
            p += step_h * curvature * y;
            y += 0.5 * step_h * p;
            let norm = (y * y + p * p).sqrt();
            (y / norm, p / norm, 1.0 / norm)
        };
        let compose = |mut y: f64, mut p: f64, widths: &[f64]| -> (f64, f64, f64) {
            let mut scale = 1.0;
            for width in widths {
                let (next_y, next_p, inverse) = step(y, p, *width);
                y = next_y;
                p = next_p;
                scale *= inverse;
            }
            (y, p, scale)
        };
        // Full cell 0, then half of the matching cell. The backward leg is
        // only that half-cell, so both frames stop on the node.
        let (yf_d, pf_d, r_f_d) = compose(0.0, 1.0, &[h, 0.5 * h]);
        let (yb_d, pb_d, r_b_d) = compose(0.0, -1.0, &[-0.5 * h]);
        let (yf_n, pf_n, r_f_n) = compose(1.0, 0.0, &[h, 0.5 * h]);
        let (yb_n, pb_n, r_b_n) = compose(1.0, 0.0, &[-0.5 * h]);
        let g_d = yf_d * yb_d + pf_d * pb_d;
        let c_f = yf_d * yf_n + pf_d * pf_n;
        let c_b = yb_d * yb_n + pb_d * pb_n;
        let e_b = r_b_d * r_b_n;
        let product_f = r_f_d * r_f_n;
        let sigma_of = |e_f: f64| c_f * g_d * e_b - e_f * g_d * c_b;
        let negative = sigma_of(-product_f);
        let positive = sigma_of(product_f);
        assert!(
            (negative - positive).abs() > 1.0e-6,
            "the forward sign has to move the quotient, {negative} vs {positive}"
        );
        let got = fj_grid_kink_schur(
            &[h, h],
            &[vec![curvature], vec![curvature]],
            1,
            1,
            &[1.0],
            &[0.0],
            None,
        )
        .expect("one-mode kink Schur");
        assert!(
            (got.value - negative).abs() < 1.0e-12,
            "production {} left the negative-forward oracle {}",
            got.value,
            negative
        );
        assert!(
            (got.value - positive).abs() > 1.0e-3,
            "production {} collapsed onto the flipped-forward value {}",
            got.value,
            positive
        );
    }

    #[test]
    fn half_cell_offset_flips_the_kink_schur_sign() {
        let h = 1.6_f64;
        let first = 0.0_f64;
        let matching = -1.0_f64;
        let step = |mut y: f64, mut p: f64, step_h: f64, curvature: f64| -> (f64, f64, f64) {
            y += 0.5 * step_h * p;
            p += step_h * curvature * y;
            y += 0.5 * step_h * p;
            let norm = (y * y + p * p).sqrt();
            (y / norm, p / norm, 1.0 / norm)
        };
        let leg = |mut y: f64, mut p: f64, parts: &[(f64, f64)]| -> (f64, f64, f64) {
            let mut scale = 1.0;
            for (width, curvature) in parts {
                let (next_y, next_p, inverse) = step(y, p, *width, *curvature);
                y = next_y;
                p = next_p;
                scale *= inverse;
            }
            (y, p, scale)
        };
        let quotient = |forward: &[(f64, f64)], backward: &[(f64, f64)]| -> f64 {
            let (yf_d, pf_d, r_f_d) = leg(0.0, 1.0, forward);
            let (yb_d, pb_d, r_b_d) = leg(0.0, -1.0, backward);
            let (yf_n, pf_n, r_f_n) = leg(1.0, 0.0, forward);
            let (yb_n, pb_n, r_b_n) = leg(1.0, 0.0, backward);
            let g_d = yf_d * yb_d + pf_d * pb_d;
            let c_f = yf_d * yf_n + pf_d * pf_n;
            let c_b = yb_d * yb_n + pb_d * pb_n;
            let g_n = yf_n * yb_n + pf_n * pb_n;
            let e_b = r_b_d * r_b_n;
            let product_f = r_f_d * r_f_n;
            let short = c_f * g_d * e_b - (-product_f) * g_d * c_b;
            // One-dimensional kink sample (1, 0): the Neumann overlap keeps
            // the sign of each position coordinate.
            let overlap = yf_n.signum() * yb_n.signum() * g_n;
            short / overlap
        };
        let boundary = quotient(&[(h, first)], &[(-h, matching)]);
        let node = quotient(&[(h, first), (0.5 * h, matching)], &[(-0.5 * h, matching)]);
        assert!(
            boundary * node < 0.0 && boundary.abs() > 1.0 && node.abs() > 1.0,
            "boundary {boundary} node {node}"
        );
        let got = fj_grid_kink_schur(
            &[h, h],
            &[vec![first], vec![matching]],
            1,
            1,
            &[1.0],
            &[0.0],
            None,
        )
        .expect("node meeting");
        assert!(
            (got.value - node).abs() < 1.0e-12,
            "library {} left the node quotient {node}",
            got.value
        );
        assert!(
            got.value * boundary < 0.0,
            "library {} kept the half-cell sign {boundary}",
            got.value
        );
    }

    #[test]
    fn orthonormalise_triple_refuses_a_finite_zero_residual() {
        let mut top = vec![vec![TwoFloat::from(1.0)], vec![TwoFloat::from(2.0)]];
        let mut bottom = vec![vec![TwoFloat::from(0.0)], vec![TwoFloat::from(0.0)]];
        let mut aux = vec![vec![TwoFloat::from(1.0)], vec![TwoFloat::from(1.0)]];
        let mut aux_log = vec![0.0, 0.0];
        let err = orthonormalise_triple(&mut top, &mut bottom, &mut aux, &mut aux_log)
            .expect_err("a dependent column collapses");
        assert!(
            matches!(err, SiError::Runtime(ref message) if message.contains("collapsed")),
            "{err}"
        );
    }

    #[test]
    fn a_heuristic_radius_that_contains_zero_is_refused() {
        let unresolved = FjSchur {
            value: 1.0e-40,
            abs_error: 1.0e-20,
        };
        assert!(matches!(
            unresolved.resolved(),
            Err(SiError::UnresolvedKinkSign { .. })
        ));
        let separated = FjSchur {
            value: 1.0,
            abs_error: 1.0e-8,
        };
        assert_eq!(separated.resolved().expect("guard"), 1.0);
        let nan = FjSchur {
            value: f64::NAN,
            abs_error: 0.0,
        };
        assert!(matches!(nan.resolved(), Err(SiError::Runtime(_))));
        let open = FjSchur {
            value: 1.0e-40,
            abs_error: f64::INFINITY,
        };
        assert!(matches!(
            open.resolved(),
            Err(SiError::UnresolvedKinkSign { .. })
        ));
        let touching = FjSchur {
            value: -1.25e-9,
            abs_error: 1.25e-9,
        };
        assert!(matches!(
            touching.resolved(),
            Err(SiError::UnresolvedKinkSign { .. })
        ));
        let zero_radius = FjSchur {
            value: 1.0,
            abs_error: 0.0,
        };
        assert_eq!(zero_radius.resolved().expect("zero radius"), 1.0);
    }

    #[test]
    fn a_nan_radius_with_a_finite_estimate_is_refused() {
        let nan_radius = FjSchur {
            value: 1.0,
            abs_error: f64::NAN,
        };
        assert!(matches!(nan_radius.resolved(), Err(SiError::Runtime(_))));
    }

    #[test]
    fn a_negative_radius_with_a_finite_estimate_is_refused() {
        let negative = FjSchur {
            value: 1.0,
            abs_error: -1.0,
        };
        assert!(matches!(negative.resolved(), Err(SiError::Runtime(_))));
    }

    #[test]
    fn fj_grid_kink_schur_refuses_a_non_positive_or_non_finite_duration() {
        let curvature = vec![vec![0.0], vec![0.0]];
        let good = fj_grid_kink_schur(&[0.25, 0.25], &curvature, 1, 1, &[1.0], &[0.0], None)
            .expect("positive durations");
        assert!(good.value.is_finite());
        for bad in [-0.25, 0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = fj_grid_kink_schur(&[0.25, bad], &curvature, 1, 1, &[1.0], &[0.0], None);
            assert!(
                matches!(err, Err(SiError::Value(_))),
                "duration {bad:?} returned {err:?}"
            );
        }
    }

    #[test]
    fn fj_grid_kink_schur_refuses_each_invalid_grid_arm() {
        let w = vec![vec![1.0, 0.0, 0.0, 1.0]; 4];
        let psi = [1.0, 0.0];
        let psi_dot = [0.0, 1.0];
        assert!(matches!(
            fj_grid_kink_schur(&[0.1, 0.1, 0.1, 0.1], &w[..3], 2, 2, &psi, &psi_dot, None),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            fj_grid_kink_schur(&[0.1, 0.1, 0.1, 0.1], &w, 2, 4, &psi, &psi_dot, None),
            Err(SiError::Value(_))
        ));
        let narrow = vec![vec![1.0]; 4];
        assert!(matches!(
            fj_grid_kink_schur(&[0.1, 0.1, 0.1, 0.1], &narrow, 2, 2, &psi, &psi_dot, None),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            fj_grid_kink_schur(
                &[0.1, 0.1, 0.1, 0.1],
                &w,
                2,
                2,
                &psi,
                &psi_dot,
                Some((&[1.0], &[0.0, 0.0], 1))
            ),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            fj_grid_kink_schur(
                &[0.1, 0.1, 0.1, 0.1],
                &w,
                2,
                2,
                &psi,
                &psi_dot,
                Some((&[1.0, 0.0], &[0.0], 1))
            ),
            Err(SiError::Value(_))
        ));
    }

    #[test]
    fn schur_estimate_widened_radius_that_contains_zero_is_refused() {
        // Neither denominator share contains the quotient. Their widened sum
        // does. A product of those shares drops the radius below the quotient.
        let numerator = 3.0e-4;
        let denominator = 1.0;
        let propagated = 2.0e-4;
        let extra = 2.0e-4;
        let value = numerator / denominator;
        let share_num = numerator * propagated;
        let share_prop = denominator * propagated;
        let share_extra = denominator * extra;
        let den2 = denominator * denominator;
        let expected = (share_num + share_prop + share_extra) / den2;
        assert!(share_num / den2 < value);
        assert!(share_prop / den2 < value);
        assert!(share_extra / den2 < value);
        assert!(expected >= value);
        let grouped = share_num * (share_prop + share_extra) / den2;
        let replaced = (share_num + denominator * (propagated * extra)) / den2;
        assert!(grouped < value);
        assert!(replaced < value);
        let got = schur_estimate(
            TwoFloat::from(numerator),
            TwoFloat::from(denominator),
            propagated,
            extra,
        )
        .expect("finite shares");
        assert!(got.abs_error.is_finite());
        assert!((got.value - value).abs() <= 1.0e-18);
        // δN = 4e-4, δD = 2e-4, |D| = 1, |N| = 3e-4.
        // R = δN / (|D| − δD) + |N| δD / (|D| (|D| − δD)) > 4.0014e-4,
        // above both the quotient and the unamplified sum `expected`.
        assert!(
            got.abs_error > 4.0014e-4 && got.abs_error < 4.0015e-4,
            "amplified radius {}",
            got.abs_error
        );
        assert!(expected < got.abs_error);
        assert!(got.value.abs() <= got.abs_error);
        assert!(matches!(
            got.resolved(),
            Err(SiError::UnresolvedKinkSign { .. })
        ));
    }

    #[test]
    fn schur_estimate_refuses_non_finite_shares_on_their_own() {
        assert!(matches!(
            schur_estimate(TwoFloat::from(f64::NAN), TwoFloat::from(1.0), 1.0, 1.0),
            Err(SiError::Runtime(_))
        ));
        assert!(matches!(
            schur_estimate(TwoFloat::from(1.0), TwoFloat::from(f64::INFINITY), 1.0, 1.0),
            Err(SiError::Runtime(_))
        ));
        let open = schur_estimate(TwoFloat::from(1.0), TwoFloat::from(2.0), f64::INFINITY, 1.0)
            .expect("infinite propagation is a radius");
        assert!(open.value.is_finite());
        assert!(open.abs_error.is_infinite());
        assert!(matches!(
            open.resolved(),
            Err(SiError::UnresolvedKinkSign { .. })
        ));
        let extra = schur_estimate(TwoFloat::from(1.0), TwoFloat::from(2.0), 1.0e-8, f64::NAN)
            .expect("non-finite border share is a radius");
        assert!(extra.abs_error.is_infinite());
        assert!(matches!(
            extra.resolved(),
            Err(SiError::UnresolvedKinkSign { .. })
        ));
        let negative = schur_estimate(TwoFloat::from(1.0), TwoFloat::from(2.0), 1.0e-8, -1.0)
            .expect("a negative share is not a widened radius");
        assert!(negative.abs_error.is_infinite());
        assert!(matches!(
            negative.resolved(),
            Err(SiError::UnresolvedKinkSign { .. })
        ));
        // denominator² overflows. Dividing the finite numerator error by that
        // scale would be zero and would accept the quotient.
        let overflow = schur_estimate(
            TwoFloat::from(1.0e200),
            TwoFloat::from(1.0e200),
            1.0e-200,
            1.0e-200,
        )
        .expect("an overflowing scale is a radius");
        assert!((overflow.value - 1.0).abs() <= 1.0e-18);
        assert!(overflow.abs_error.is_infinite());
        assert!(matches!(
            overflow.resolved(),
            Err(SiError::UnresolvedKinkSign { .. })
        ));
    }

    #[test]
    fn bordered_schur_refuses_a_non_positive_singular_value() {
        let singular = vec![
            TwoFloat::from(1.0),
            TwoFloat::from(0.0),
            TwoFloat::from(1.0),
            TwoFloat::from(0.0),
            TwoFloat::from(0.0),
            TwoFloat::from(1.0),
            TwoFloat::from(0.0),
            TwoFloat::from(0.0),
            TwoFloat::from(1.0),
        ];
        assert!(matches!(
            bordered_schur(&singular, 3, 2),
            Err(SiError::Runtime(_))
        ));
    }

    #[test]
    fn schur_estimate_accepts_a_zero_share_equal_shares_and_a_radius_equal_to_the_value() {
        // `<` is false when the shares are equal, including a zero share.
        // `<=` and `==` are true there and turn the widened sum into +∞.
        // An exact dyadic sum stays at that sum.
        assert_eq!(widened_nonnegative_sum(0.0, 0.25), 0.25);
        assert_eq!(widened_nonnegative_sum(0.25, 0.0), 0.25);
        assert_eq!(widened_nonnegative_sum(0.0, 0.0), 0.0);
        assert_eq!(widened_nonnegative_sum(0.25, 0.25), 0.5);

        // p = 1/8, x = 0, |N| = 1, |D| = 2.
        // R = (1/8)/(2 − 1/8) + (1/8)/(2 (2 − 1/8)) = 1/10.
        let zero_border = schur_estimate(TwoFloat::from(1.0), TwoFloat::from(2.0), 0.125, 0.0)
            .expect("a zero border share stays a finite radius");
        assert_eq!(zero_border.value, 0.5);
        assert!(zero_border.abs_error >= 0.1 && zero_border.abs_error < 0.1 + 1.0e-12);
        assert_eq!(
            zero_border
                .resolved()
                .expect("a zero border share accepts the quotient"),
            0.5
        );

        // p = 0, x = 1/8. The denominator gap is |D|, so R = (1/8)/2 = 1/16.
        let zero_propagation = schur_estimate(TwoFloat::from(1.0), TwoFloat::from(2.0), 0.0, 0.125)
            .expect("a zero propagation share stays a finite radius");
        assert_eq!(zero_propagation.value, 0.5);
        assert!(
            zero_propagation.abs_error >= 0.0625 && zero_propagation.abs_error < 0.0625 + 1.0e-12
        );
        assert_eq!(
            zero_propagation
                .resolved()
                .expect("a zero propagation share accepts the quotient"),
            0.5
        );

        // p = x = 1/8. R = (1/4)/(15/8) + (1/8)/(2 · 15/8) = 1/6.
        let equal = schur_estimate(TwoFloat::from(1.0), TwoFloat::from(2.0), 0.125, 0.125)
            .expect("equal shares stay a finite radius");
        assert_eq!(equal.value, 0.5);
        assert!(equal.abs_error >= 1.0 / 6.0 && equal.abs_error < 1.0 / 6.0 + 1.0e-12);
        assert_eq!(
            equal.resolved().expect("equal shares accept the quotient"),
            0.5
        );

        // p = 0, x = 1. R = 1/2. Outward rounding sits strictly above 1/2,
        // so the closed ball contains zero. `<=` on the zero share returns +∞.
        let touching = schur_estimate(TwoFloat::from(1.0), TwoFloat::from(2.0), 0.0, 1.0)
            .expect("a radius equal to the value is still that quotient");
        assert_eq!(touching.value, 0.5);
        assert!(touching.abs_error >= 0.5 && touching.abs_error < 0.5 + 1.0e-12);
        assert!(matches!(
            touching.resolved(),
            Err(SiError::UnresolvedKinkSign {
                value,
                radius
            }) if value == 0.5 && radius >= 0.5 && radius < 0.5 + 1.0e-12
        ));
    }

    #[test]
    fn schur_estimate_pins_the_radius_quotient_of_an_accepted_half() {
        // value = 1/2. With p = 0 and x = 0.1, R = x/|D| = 0.05.
        // Replacing the quotient by a product reports 0.8 and refuses.
        // Replacing it by a remainder reports 0.2, above this band.
        let got = schur_estimate(TwoFloat::from(1.0), TwoFloat::from(2.0), 0.0, 0.1)
            .expect("the accepted quotient");
        assert_eq!(got.value, 0.5);
        assert!(got.abs_error >= 0.05 && got.abs_error < 0.05 + 1.0e-12);
        assert_eq!(got.resolved().expect("radius near 0.05 accepts 0.5"), 0.5);
        assert!(0.8 > got.value.abs());
        assert!(0.2 > got.abs_error);
    }

    #[test]
    fn schur_estimate_refuses_a_near_zero_quotient_whose_rounded_radius_was_understated() {
        // N = 1, D = 2, propagated = 1/3, extra = 1/2. The quotient is 1/2.
        // Unamplified radius, in exact arithmetic:
        //   (|N| p + |D| (p + x)) / |D|²
        //   = (1·(1/3) + 2·(1/3 + 1/2)) / 4
        //   = (1/3 + 5/3) / 4
        //   = 1/2.
        // Binary64 evaluates that expression to the predecessor of 1/2, which
        // is strictly below the quotient, so the old guard certified a
        // positive sign. The perturbed quotient with |θ_N| <= p + x and
        // |θ_D| <= p has absolute error
        //   ((5/6)·2 + 1·(1/3)) / (2·(2 − 1/3)) = 2 / (10/3) = 3/5.
        // 3/5 > 1/2, so the enclosure contains zero and the sign is refused.
        let propagated = 1.0 / 3.0;
        let extra = 1.0 / 2.0;
        let unamplified = {
            let share = propagated + extra;
            let numerator_error = propagated + 2.0 * share;
            numerator_error / 4.0
        };
        assert!(
            unamplified < 0.5,
            "rounded unamplified radius {unamplified} is not strictly below 1/2"
        );
        let got = schur_estimate(TwoFloat::from(1.0), TwoFloat::from(2.0), propagated, extra)
            .expect("finite inputs");
        assert_eq!(got.value, 0.5);
        assert!(
            got.abs_error >= 0.6 && got.abs_error < 0.6 + 1.0e-12,
            "outward radius {} is not the exact 3/5 enclosure",
            got.abs_error
        );
        assert!(matches!(
            got.resolved(),
            Err(SiError::UnresolvedKinkSign { value, radius })
                if value == 0.5 && radius >= 0.6 && radius < 0.6 + 1.0e-12
        ));
    }

    #[test]
    fn bordered_schur_pins_a_zero_residual_radius_quotient() {
        // diag(4, 4) solves the border [4, 0] with residual zero, so the
        // radius is the first-order gamma quotient divided by the singular
        // value's lower bound.
        let matrix = vec![
            TwoFloat::from(4.0),
            TwoFloat::from(0.0),
            TwoFloat::from(4.0),
            TwoFloat::from(0.0),
            TwoFloat::from(4.0),
            TwoFloat::from(0.0),
            TwoFloat::from(0.5),
            TwoFloat::from(0.25),
            TwoFloat::from(3.0),
        ];
        let (sigma, radius) = bordered_schur(&matrix, 3, 2).expect("exact border");
        assert_eq!(precise(sigma), 2.5);
        let gamma = rounding_gamma(32 * 2).expect("solve factor");
        let svd_gamma = rounding_gamma(32 * 2 * 2).expect("singular-value factor");
        let matrix_norm = (16.0_f64 + 16.0).sqrt();
        let solved_norm = 1.0_f64;
        let rhs_norm = 4.0_f64;
        let singular_min = 4.0_f64;
        let singular_lower = singular_min - svd_gamma * matrix_norm;
        assert!(singular_lower > 0.0 && singular_lower < singular_min);
        let solve_error = (gamma * matrix_norm * solved_norm + gamma * rhs_norm) / singular_lower;
        let border_norm = (0.25_f64 + 0.0625).sqrt();
        let expected = border_norm * solve_error + gamma * (border_norm * solved_norm + 3.0);
        assert_eq!(radius.to_bits(), expected.to_bits());
        let squared = 32.0 * 2.0 * f64::EPSILON * f64::EPSILON;
        assert!(gamma > squared);
    }

    #[test]
    fn bordered_schur_refuses_a_singular_value_inside_the_svd_rounding() {
        // s_min is positive and far below γ ‖M₀₀‖_F, so the lower bound is
        // negative. The guard returns an infinite radius. Replacing `&&`
        // with `||` divides by that bound and returns a finite radius.
        let tiny = 1.0e-18;
        let matrix = vec![
            TwoFloat::from(1.0),
            TwoFloat::from(0.0),
            TwoFloat::from(0.0),
            TwoFloat::from(0.0),
            TwoFloat::from(tiny),
            TwoFloat::from(0.0),
            TwoFloat::from(0.0),
            TwoFloat::from(0.0),
            TwoFloat::from(1.0),
        ];
        let (sigma, radius) = bordered_schur(&matrix, 3, 2).expect("the corner stays finite");
        assert!(precise(sigma).is_finite());
        assert!(radius.is_infinite(), "radius {radius}");
    }

    fn curved_block(dim: usize, scale: f64) -> Vec<f64> {
        (0..dim * dim)
            .map(|index| scale * (0.13 + 0.017 * index as f64))
            .collect()
    }

    /// One nodal quotient in 50-digit arithmetic: the same binary64 data, frames
    /// by Gram–Schmidt and blocks by the definitions above
    /// [`fj_grid_kink_schur`].
    struct ExactSchur {
        value: f64,
        /// The enclosure of [`schur_estimate`] without its last term, the
        /// rounding of the quotient.
        radius: f64,
        /// Order and condition number of the block that borders the kink.
        border: (usize, f64),
    }

    /// Compare a quotient and its enclosure with exact arithmetic.
    ///
    /// *Value.* Everything before the last division carries two words, so the
    /// numerator and the denominator are exact to the operation count times
    /// `2⁻¹⁰⁴`, far below the last place of a binary64. The quotient is then
    /// rounded once, and so is the decimal reference, by half a last place
    /// each: together at most `ε |value|`.
    ///
    /// *Radius.* It is built from nonnegative numbers by at most `32 dim³`
    /// sums, products and quotients, which leaves a relative error of `γ` of
    /// that count. The one difference in it is the lower bound on the smallest
    /// singular value of the border, `σ_min − γ_{32 n²} ‖M₀₀‖_F`. The
    /// decomposition may move `σ_min` by its backward error, the subtracted
    /// term itself, hence by a fraction `√n κ(M₀₀) γ_{32 n²}`. The rounding of
    /// the quotient adds up to half a last place of the value.
    fn assert_schur(label: &str, got: &FjSchur, dim: usize, exact: ExactSchur) {
        let miss = (got.value - exact.value).abs();
        assert!(
            miss <= f64::EPSILON * exact.value.abs() && miss <= got.abs_error,
            "{label} value {:e} against {:e}",
            got.value,
            exact.value
        );
        let (n, condition) = exact.border;
        let share = rounding_gamma(32 * dim.pow(3)).expect("few operations")
            + (n as f64).sqrt() * condition * rounding_gamma(32 * n * n).expect("few operations");
        let excess = got.abs_error - exact.radius;
        assert!(
            excess >= -share * exact.radius
                && excess <= share * exact.radius + 0.5 * f64::EPSILON * exact.value.abs(),
            "{label} radius {:e} against {:e}, relative {:e}",
            got.abs_error,
            exact.radius,
            excess / exact.radius
        );
    }

    /// One-dimensional nodal quotient of the drift–kick–drift map.
    ///
    /// Full cells before the node, then half the node cell, with the backward
    /// leg reversed. Each step normalises `(y, p)` and keeps the inverse
    /// scale. The forward block carries a minus. In one dimension the kink
    /// sample cancels between the Schur value and the Neumann overlap, so the
    /// quotient does not depend on that sample. This recurrence does not call
    /// [`fj_grid_kink_schur`].
    fn independent_one_mode_node_quotient(durations: &[f64], curvature: &[f64]) -> f64 {
        fn step(mut y: f64, mut p: f64, h: f64, curvature: f64) -> (f64, f64, f64) {
            y += 0.5 * h * p;
            p += h * curvature * y;
            y += 0.5 * h * p;
            let norm = (y * y + p * p).sqrt();
            (y / norm, p / norm, 1.0 / norm)
        }
        fn leg(mut y: f64, mut p: f64, parts: &[(f64, f64)]) -> (f64, f64, f64) {
            let mut scale = 1.0;
            for (width, curvature) in parts {
                let (next_y, next_p, inverse) = step(y, p, *width, *curvature);
                y = next_y;
                p = next_p;
                scale *= inverse;
            }
            (y, p, scale)
        }
        let forward = [
            (durations[0], curvature[0]),
            (0.5 * durations[1], curvature[1]),
        ];
        let backward = [(-0.5 * durations[1], curvature[1])];
        let (yf_d, pf_d, r_f_d) = leg(0.0, 1.0, &forward);
        let (yb_d, pb_d, r_b_d) = leg(0.0, -1.0, &backward);
        let (yf_n, pf_n, r_f_n) = leg(1.0, 0.0, &forward);
        let (yb_n, pb_n, r_b_n) = leg(1.0, 0.0, &backward);
        let g_d = yf_d * yb_d + pf_d * pb_d;
        let c_f = yf_d * yf_n + pf_d * pf_n;
        let c_b = yb_d * yb_n + pb_d * pb_n;
        let g_n = yf_n * yb_n + pf_n * pb_n;
        let short = c_f * g_d * (r_b_d * r_b_n) - (-(r_f_d * r_f_n)) * g_d * c_b;
        let overlap = yf_n.signum() * yb_n.signum() * g_n;
        short / overlap
    }

    #[test]
    fn fj_grid_kink_schur_agrees_with_curved_quotients_in_fifty_digits() {
        let one = fj_grid_kink_schur(
            &[0.25, 0.5],
            &[vec![0.4], vec![-0.2]],
            1,
            1,
            &[0.8],
            &[0.3],
            None,
        )
        .expect("one-mode curved Schur");
        assert_schur(
            "dim1",
            &one,
            1,
            ExactSchur {
                value: -0.493_153_707_159_176_45,
                radius: 3.321_579_831_580_434e-14,
                border: (0, 1.0),
            },
        );
        let oracle = independent_one_mode_node_quotient(&[0.25, 0.5], &[0.4, -0.2]);
        assert!(
            (one.value - oracle).abs() <= 1.0e-12,
            "default nodal quotient {} left the independent map {oracle}",
            one.value
        );

        let transverse = fj_grid_kink_schur(
            &[0.2, 0.15, 0.25],
            &[
                curved_block(3, 0.4),
                curved_block(3, -0.2),
                curved_block(3, 0.15),
            ],
            3,
            1,
            &[0.6, -0.2, 0.5],
            &[0.1, 0.7, -0.3],
            None,
        )
        .expect("three-mode transverse Schur");
        assert_schur(
            "dim3",
            &transverse,
            3,
            ExactSchur {
                value: -0.010_212_022_449_299_173,
                radius: 5.429_783_328_394_128e-13,
                border: (2, 7.792),
            },
        );

        let rotated = fj_grid_kink_schur(
            &[0.2, 0.18, 0.22],
            &[
                curved_block(4, 0.3),
                curved_block(4, -0.1),
                curved_block(4, 0.2),
            ],
            4,
            1,
            &[0.6, -0.1, 0.4, 0.9],
            &[-0.3, 0.8, 0.2, -0.5],
            Some((&[0.2, -0.5, 0.7, 0.1], &[0.3, 0.4, -0.2, 0.8], 1)),
        )
        .expect("four-mode rotational Schur");
        assert_schur(
            "dim4-rot",
            &rotated,
            4,
            ExactSchur {
                value: -0.755_936_139_057_812_9,
                radius: 2.930_950_810_958_04e-12,
                border: (2, 177.97),
            },
        );

        let boundary = fj_grid_kink_schur(
            &[0.2, 0.3],
            &[curved_block(2, 0.25), curved_block(2, -0.15)],
            2,
            1,
            &[1.0, 0.3],
            &[0.1, -0.4],
            Some((&[0.4, -0.7], &[0.2, 0.5], 1)),
        )
        .expect("a rotational count one below the dimension is inside the block");
        assert_schur(
            "dim2-r1",
            &boundary,
            2,
            ExactSchur {
                value: -0.778_119_670_962_210_9,
                radius: 1.562_376_929_775_259e-13,
                border: (0, 1.0),
            },
        );

        let absent = fj_grid_kink_schur(
            &[0.2, 0.3],
            &[curved_block(2, 0.25), curved_block(2, -0.15)],
            2,
            1,
            &[1.0, 0.3],
            &[0.1, -0.4],
            None,
        )
        .expect("no rotation");
        assert_schur(
            "dim2",
            &absent,
            2,
            ExactSchur {
                value: 0.001_295_091_335_944_805_3,
                radius: 2.053_289_179_764_508e-13,
                border: (1, 1.0),
            },
        );
        let empty_rotation = fj_grid_kink_schur(
            &[0.2, 0.3],
            &[curved_block(2, 0.25), curved_block(2, -0.15)],
            2,
            1,
            &[1.0, 0.3],
            &[0.1, -0.4],
            Some((&[], &[], 0)),
        )
        .expect("a zero rotational count is the unrotated block");
        assert_eq!(absent.value.to_bits(), empty_rotation.value.to_bits());
        assert_eq!(
            absent.abs_error.to_bits(),
            empty_rotation.abs_error.to_bits()
        );
        let ignored_rotation = fj_grid_kink_schur(
            &[0.2, 0.3],
            &[curved_block(2, 0.25), curved_block(2, -0.15)],
            2,
            1,
            &[1.0, 0.3],
            &[0.1, -0.4],
            Some((&[1.0, -0.5, 0.25, 0.0], &[0.0, 1.0, -1.0, 0.5], 0)),
        )
        .expect("a zero rotational count ignores the unused slices");
        assert_eq!(absent.value.to_bits(), ignored_rotation.value.to_bits());
        assert_eq!(
            absent.abs_error.to_bits(),
            ignored_rotation.abs_error.to_bits()
        );

        let outside = fj_grid_kink_schur(
            &[0.2, 0.3],
            &[curved_block(2, 0.25), curved_block(2, -0.15)],
            2,
            1,
            &[1.0, 0.3],
            &[0.1, -0.4],
            Some((&[0.1, 0.2, 0.3, 0.4], &[0.2, 0.1, -0.3, 0.5], 2)),
        );
        assert!(
            matches!(outside, Err(SiError::Value(_))),
            "r = dim returned {outside:?}"
        );
    }

    const PAIR_MASSES: [f64; 2] = [1.0, 1.0];
    const PAIR_BASIS: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

    fn flat_orbit(_tau: f64) -> Result<Vec<f64>, SiError> {
        Ok(vec![0.0, 0.0])
    }

    fn pair_problem(precise: bool) -> SectorProblem<'static, fn(f64) -> Result<Vec<f64>, SiError>> {
        SectorProblem {
            beta: 1.0,
            masses: &PAIR_MASSES,
            basis: &PAIR_BASIS,
            dim: 2,
            free: 0,
            orbit_at: flat_orbit,
            tau_star: 0.25,
            omega_max: 4.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise,
        }
    }

    fn open_pair<'p, P: Pes>(
        problem: &'p SectorProblem<'static, fn(f64) -> Result<Vec<f64>, SiError>>,
        pes: &'p mut P,
    ) -> Propagator<'p, 'static, fn(f64) -> Result<Vec<f64>, SiError>, P> {
        open_propagator(problem, pes, SectorOptions::default(), None)
            .expect("a two-dimensional column payload fits the default budget")
    }

    fn blank_deriv(n: usize) -> crate::pes::PesDeriv {
        crate::pes::PesDeriv {
            energy: vec![0.0; n],
            gradient: None,
            hessian: None,
        }
    }

    /// Identity Hessian-vector product. The map is linear in the direction.
    struct IdentityScale;

    impl Pes for IdentityScale {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            n: usize,
            _d: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            blank_deriv(n)
        }

        fn product(&mut self, _x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(v.to_vec())
        }

        fn linear_product(&self) -> bool {
            true
        }
    }

    #[test]
    fn column_allowance_is_the_dot_and_product_rounding_model() {
        let columns = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let y = [1.0, -2.0];
        let mixed = combine_columns(&columns, &y).unwrap();
        assert_eq!(mixed, vec![-5.0, -6.0]);
        let got = column_allowance(2, &columns, &y, &mixed).unwrap();
        let dot = crate::pes::gamma_n(2).unwrap();
        let product = crate::pes::gamma_n(6).unwrap();
        let abs_row = 0.0_f64.hypot(7.0).hypot(10.0);
        let mixed_norm = 0.0_f64.hypot(5.0).hypot(6.0);
        let expect = dot * abs_row + (2.0 * product) * mixed_norm;
        assert_eq!(got.to_bits(), expect.to_bits());
        assert!(column_allowance(2, &[vec![1.0, 2.0]], &y, &mixed).is_err());
        assert!(column_allowance(2, &[vec![1.0], vec![3.0]], &y, &mixed).is_err());
    }

    #[test]
    fn vector_norm_is_the_euclidean_norm_of_a_finite_column() {
        assert_eq!(
            vector_norm(&[3.0, 4.0]).unwrap().to_bits(),
            5.0_f64.to_bits()
        );
        assert_eq!(vector_norm(&[]).unwrap().to_bits(), 0.0_f64.to_bits());
        match vector_norm(&[1.0, f64::NAN]) {
            Err(SiError::NonFinite { quantity }) if quantity == "projected curvature column" => {}
            other => panic!("a non-finite column was accepted: {other:?}"),
        }
    }

    /// Identical geometries at one generation share the projected columns.
    /// Advancing [`Pes::generation`] drops them.
    #[test]
    fn a_bumped_generation_discards_projected_columns() {
        use std::cell::Cell;
        use std::rc::Rc;
        struct Scaling {
            factor: Rc<Cell<f64>>,
            generation: Rc<Cell<u64>>,
        }
        impl Pes for Scaling {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n: usize,
                _d: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                blank_deriv(n)
            }
            fn product(&mut self, _x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                let factor = self.factor.get();
                Ok(v.iter().map(|component| factor * component).collect())
            }
            fn generation(&self) -> u64 {
                self.generation.get()
            }
            fn linear_product(&self) -> bool {
                true
            }
        }
        let factor = Rc::new(Cell::new(2.0));
        let generation = Rc::new(Cell::new(4u64));
        let mut pes = Scaling {
            factor: Rc::clone(&factor),
            generation: Rc::clone(&generation),
        };
        let problem = pair_problem(false);
        let mut prop = open_pair(&problem, &mut pes);
        let x = vec![0.3, -0.2];
        let first = prop.projected_columns(&x).unwrap();
        let spent = prop.products;
        assert!(spent > 0);
        let again = prop.projected_columns(&x).unwrap();
        assert_eq!(prop.products, spent);
        assert_eq!(first, again);
        factor.set(5.0);
        generation.set(5);
        let rebuilt = prop.projected_columns(&x).unwrap();
        assert_eq!(prop.generation, 5);
        assert_eq!(prop.projected.len(), 1);
        assert_eq!(prop.order.len(), 1);
        assert!(prop.products > spent);
        let gap = (rebuilt[0][0] - 5.0).abs();
        assert!(gap <= (rebuilt[0].len() as f64) * f64::EPSILON * 5.0);
        let stale = (first[0][0] - rebuilt[0][0]).abs();
        assert!(stale > 0.0);
    }

    #[test]
    fn a_mid_column_generation_bump_is_not_cached() {
        use std::cell::Cell;
        struct Bump {
            factor: Cell<f64>,
            generation: Cell<u64>,
            calls: Cell<usize>,
        }
        impl Pes for Bump {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n: usize,
                _d: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                blank_deriv(n)
            }
            fn product(&mut self, _x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                let call = self.calls.get() + 1;
                self.calls.set(call);
                let factor = self.factor.get();
                let out: Vec<f64> = v.iter().map(|component| factor * component).collect();
                if call == 1 {
                    self.factor.set(4.0);
                    self.generation.set(self.generation.get() + 1);
                }
                Ok(out)
            }
            fn generation(&self) -> u64 {
                self.generation.get()
            }
            fn linear_product(&self) -> bool {
                true
            }
        }
        let problem = pair_problem(false);
        let mut pes = Bump {
            factor: Cell::new(1.0),
            generation: Cell::new(0),
            calls: Cell::new(0),
        };
        let mut prop = open_pair(&problem, &mut pes);
        let columns = prop.projected_columns(&[0.3, -0.2]).unwrap();
        assert_eq!(columns, vec![vec![4.0, 0.0], vec![0.0, 4.0]]);
        let spent = prop.products;
        let again = prop.projected_columns(&[0.3, -0.2]).unwrap();
        assert_eq!(again, columns);
        assert_eq!(prop.products, spent);
    }

    /// One column build reads two identity directions and one probe. A cap of
    /// one allows that single restart and stores the settled columns. The
    /// next restart is past the cap.
    #[test]
    fn projected_columns_allow_one_restart_and_refuse_the_next() {
        use std::cell::Cell;
        struct Bumps {
            generation: Cell<u64>,
            calls: Cell<u64>,
            stop_after: u64,
        }
        impl Pes for Bumps {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n: usize,
                _d: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                blank_deriv(n)
            }
            fn product(&mut self, _x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                let call = self.calls.get() + 1;
                self.calls.set(call);
                if call <= self.stop_after {
                    self.generation.set(self.generation.get() + 1);
                }
                Ok(v.to_vec())
            }
            fn generation(&self) -> u64 {
                self.generation.get()
            }
            fn linear_product(&self) -> bool {
                true
            }
        }
        let problem = pair_problem(false);
        let mut allowed = Bumps {
            generation: Cell::new(0),
            calls: Cell::new(0),
            stop_after: 3,
        };
        let mut prop = open_pair(&problem, &mut allowed);
        prop.restart_limit = 1;
        let columns = prop
            .projected_columns(&[0.3, -0.2])
            .expect("one restart is inside a cap of one");
        assert_eq!(columns, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        let mut refused = Bumps {
            generation: Cell::new(0),
            calls: Cell::new(0),
            stop_after: u64::MAX,
        };
        let mut prop = open_pair(&problem, &mut refused);
        prop.restart_limit = 1;
        let error = prop
            .projected_columns(&[0.3, -0.2])
            .expect_err("a second restart is past a cap of one");
        assert!(
            matches!(
                error,
                SiError::Budget(crate::BudgetRefusal::GenerationRestarts {
                    restarts: 2,
                    limit: 1,
                })
            ),
            "restart cap refused with {error}"
        );
    }

    /// A surface that claims a linear product and returns a quadratic one
    /// is refused. The columns are not served.
    #[test]
    fn a_nonlinear_product_is_refused() {
        struct QuadraticMap;
        impl Pes for QuadraticMap {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n: usize,
                _d: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                blank_deriv(n)
            }
            fn product(&mut self, _x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                let Some(scale) = v.first().copied() else {
                    return Err(SiError::value("a quadratic product needs a component"));
                };
                Ok(v.iter().map(|component| scale * component).collect())
            }
            fn linear_product(&self) -> bool {
                true
            }
        }
        let problem = pair_problem(false);
        let mut pes = QuadraticMap;
        let mut prop = open_pair(&problem, &mut pes);
        let error = prop.projected_columns(&[0.1, 0.2]).unwrap_err();
        match error {
            SiError::InconsistentCurvature { gap, allowance } => {
                assert!(gap > allowance, "gap {gap} allowance {allowance}");
                assert!(allowance.is_finite());
            }
            other => panic!("expected InconsistentCurvature, got {other}"),
        }
        assert!(prop.projected.is_empty());
    }

    #[test]
    fn projected_column_slots_stay_inside_the_byte_budget() {
        let budget = crate::pes::CurvatureBudget::default().column_bytes;
        assert_eq!(column_slots(0, budget).unwrap(), 0);
        let slots = column_slots(2, budget).unwrap();
        assert!(slots >= 1);
        let bytes = slots * 2 * 2 * std::mem::size_of::<f64>();
        assert!(bytes <= 1 << 20, "bytes {bytes}");
        // 362² · 8 = 1_048_352 fits in one slot. 363² · 8 = 1_054_152 does not.
        assert_eq!(column_slots(362, budget).unwrap(), 1);
        let one_geometry = 2 * 2 * std::mem::size_of::<f64>();
        assert_eq!(column_slots(2, one_geometry).unwrap(), 1);
        let overflow = column_slots(363, budget).unwrap_err();
        assert!(
            matches!(
                overflow,
                SiError::Budget(crate::BudgetRefusal::ColumnPayload {
                    bytes: Some(1_054_152),
                    budget: got,
                }) if got == budget
            ),
            "363-dimensional payload was {overflow}"
        );
        let wide = column_slots(10_000, budget).unwrap_err();
        assert!(
            matches!(
                wide,
                SiError::Budget(crate::BudgetRefusal::ColumnPayload { bytes: Some(_), .. })
            ),
            "a wide payload was {wide}"
        );
        let overflowed = column_slots(1usize << (usize::BITS / 2), budget).unwrap_err();
        assert!(
            matches!(
                overflowed,
                SiError::Budget(crate::BudgetRefusal::ColumnPayload {
                    bytes: None,
                    budget: got,
                }) if got == budget
            ),
            "an overflowing payload was {overflowed}"
        );
    }

    /// A zero slot count does not store columns. The second call pays again.
    #[test]
    fn a_zero_slot_budget_evaluates_fresh_products() {
        let problem = pair_problem(false);
        let mut pes = IdentityScale;
        let mut prop = open_pair(&problem, &mut pes);
        prop.column_slots = 0;
        let y = vec![vec![1.0, 0.0]];
        prop.curvature_shared(&[0.1, 0.2], &y).unwrap();
        let spent = prop.products;
        prop.curvature_shared(&[0.1, 0.2], &y).unwrap();
        assert!(prop.products > spent);
        assert!(prop.projected.is_empty());
        assert_eq!(prop.cache_bar, 0.0);
    }

    /// One slot keeps the newest geometry and drops the oldest.
    #[test]
    fn a_full_column_cache_drops_the_oldest_geometry() {
        let problem = pair_problem(false);
        let mut pes = IdentityScale;
        let mut prop = open_pair(&problem, &mut pes);
        prop.column_slots = 1;
        prop.projected_columns(&[0.1, 0.2]).unwrap();
        let spent = prop.products;
        prop.projected_columns(&[0.3, 0.4]).unwrap();
        assert_eq!(prop.projected.len(), 1);
        assert_eq!(prop.order.len(), 1);
        let again = prop.products;
        prop.projected_columns(&[0.1, 0.2]).unwrap();
        assert!(
            prop.products > again,
            "an evicted geometry was served from the cache"
        );
        assert!(spent > 0);
    }

    fn identity_basis(dim: usize) -> Vec<f64> {
        let mut basis = vec![0.0; dim * dim];
        for i in 0..dim {
            basis[i * dim + i] = 1.0;
        }
        basis
    }

    /// Dimension 363 does not fit in the default column budget. A surface
    /// that does not store columns is still integrated: the first product
    /// runs, and the refusal is the sentinel from that product.
    #[test]
    fn a_nonlinear_harmonic_past_the_default_column_budget_is_evaluated() {
        const DIM: usize = 363;
        struct FreshHarmonic {
            calls: std::cell::Cell<u64>,
        }
        impl Pes for FreshHarmonic {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n: usize,
                _d: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                blank_deriv(n)
            }
            fn directional(
                &mut self,
                _x: &[f64],
                _v: &[f64],
            ) -> Result<crate::pes::DirectionalProduct, SiError> {
                self.calls.set(self.calls.get() + 1);
                Err(SiError::value("fresh harmonic product"))
            }
            fn linear_product(&self) -> bool {
                false
            }
        }
        let masses = vec![1.0; DIM];
        let basis = identity_basis(DIM);
        let beta = 4.0;
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: DIM,
            free: 0,
            orbit_at: |_tau: f64| Ok(vec![0.0; DIM]),
            tau_star: 0.3 * beta,
            omega_max: 3.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let mut pes = FreshHarmonic {
            calls: std::cell::Cell::new(0),
        };
        let error = sector_ratio(&problem, &mut pes, crate::hill::action_tolerance()).unwrap_err();
        assert!(
            matches!(error, SiError::Value(ref message) if message == "fresh harmonic product"),
            "a nonlinear surface was refused before its first product: {error}"
        );
        assert!(pes.calls.get() >= 1);
    }

    /// The same dimension, on a surface that does store columns, is still
    /// [`BudgetRefusal::ColumnPayload`] at the default budget. No product runs.
    #[test]
    fn a_linear_harmonic_past_the_default_column_budget_is_refused() {
        const DIM: usize = 363;
        struct StoredHarmonic {
            calls: std::cell::Cell<u64>,
        }
        impl Pes for StoredHarmonic {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n: usize,
                _d: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                blank_deriv(n)
            }
            fn directional(
                &mut self,
                _x: &[f64],
                _v: &[f64],
            ) -> Result<crate::pes::DirectionalProduct, SiError> {
                self.calls.set(self.calls.get() + 1);
                Err(SiError::value("stored harmonic product"))
            }
            fn linear_product(&self) -> bool {
                true
            }
        }
        let masses = vec![1.0; DIM];
        let basis = identity_basis(DIM);
        let beta = 4.0;
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: DIM,
            free: 0,
            orbit_at: |_tau: f64| Ok(vec![0.0; DIM]),
            tau_star: 0.3 * beta,
            omega_max: 3.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let mut pes = StoredHarmonic {
            calls: std::cell::Cell::new(0),
        };
        let budget = crate::pes::CurvatureBudget::default().column_bytes;
        let payload = DIM * DIM * std::mem::size_of::<f64>();
        let error = sector_ratio(&problem, &mut pes, crate::hill::action_tolerance()).unwrap_err();
        assert!(
            matches!(
                error,
                SiError::Budget(crate::BudgetRefusal::ColumnPayload {
                    bytes: Some(got_bytes),
                    budget: got_budget,
                }) if got_bytes == payload && got_budget == budget
            ),
            "linear dim {DIM} should refuse the column payload, got {error}"
        );
        assert_eq!(pes.calls.get(), 0);
    }

    /// A column cache whose payload exceeds the caller's byte budget is
    /// refused. The default budget would accept this two-dimensional surface.
    #[test]
    fn a_column_cache_over_a_custom_budget_is_refused() {
        struct DiagonalLinear {
            w: Vec<f64>,
        }
        impl Pes for DiagonalLinear {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n: usize,
                _d: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                blank_deriv(n)
            }
            fn directional(
                &mut self,
                _x: &[f64],
                v: &[f64],
            ) -> Result<crate::pes::DirectionalProduct, SiError> {
                Ok(crate::pes::DirectionalProduct::quadratic(
                    v.iter().zip(&self.w).map(|(a, b)| a * b).collect(),
                    v.len() as u64,
                    1.0,
                ))
            }
            fn linear_product(&self) -> bool {
                true
            }
        }
        let masses = vec![2.0, 0.5];
        let omega = [0.7, 3.0];
        let w: Vec<f64> = omega.iter().zip(&masses).map(|(o, m)| o * o * m).collect();
        let beta = 4.0;
        let basis = vec![1.0, 0.0, 0.0, 1.0];
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 2,
            free: 0,
            orbit_at: flat_orbit,
            tau_star: 0.3 * beta,
            omega_max: 3.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let payload = 2 * 2 * std::mem::size_of::<f64>();
        let budget = crate::pes::CurvatureBudget {
            column_bytes: payload / 2,
            ..crate::pes::CurvatureBudget::default()
        };
        let error = sector_ratio_with_options(
            &problem,
            &mut DiagonalLinear { w },
            crate::hill::action_tolerance(),
            SectorOptions {
                curvature: budget,
                ..SectorOptions::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                SiError::Budget(crate::BudgetRefusal::ColumnPayload {
                    bytes: Some(got_bytes),
                    budget: got_budget,
                }) if got_bytes == payload && got_budget == budget.column_bytes
            ),
            "custom column budget was not the refusal: {error}"
        );
    }

    /// The fresh probe is NaN and the stored columns are finite. The gap is
    /// NaN, `partial_cmp` is `None`, and the columns are not stored.
    #[test]
    fn a_nan_column_gap_is_refused() {
        struct NanProbe;
        impl Pes for NanProbe {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n: usize,
                _d: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                blank_deriv(n)
            }
            fn product(&mut self, _x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
                if v.iter().all(|component| *component == 1.0) {
                    Ok(vec![f64::NAN; v.len()])
                } else {
                    Ok(v.to_vec())
                }
            }
            fn linear_product(&self) -> bool {
                true
            }
        }
        let problem = pair_problem(false);
        let mut pes = NanProbe;
        let mut prop = open_pair(&problem, &mut pes);
        let error = prop.projected_columns(&[0.1, 0.2]).unwrap_err();
        match error {
            SiError::InconsistentCurvature { gap, allowance } => {
                assert!(gap.is_nan(), "gap {gap}");
                assert!(allowance.is_finite(), "allowance {allowance}");
            }
            other => panic!("a NaN gap was not InconsistentCurvature: {other}"),
        }
        assert!(prop.projected.is_empty());
    }

    /// A cached combination adds its outward defect. Subtracting it would
    /// drive the bar negative.
    #[test]
    fn a_cached_combination_adds_its_allowance() {
        let problem = pair_problem(false);
        let mut pes = IdentityScale;
        let mut prop = open_pair(&problem, &mut pes);
        prop.column_slots = 1;
        let y = vec![vec![1.0, 0.0]];
        prop.curvature_shared(&[0.1, 0.2], &y).unwrap();
        let once = prop.cache_bar;
        assert!(once > 0.0, "cache bar {once}");
        prop.curvature_shared(&[0.1, 0.2], &y).unwrap();
        assert!(
            prop.cache_bar > once,
            "second charge {} did not add to {once}",
            prop.cache_bar
        );
    }

    /// Dimension two reads the shared columns on the opening sample. The
    /// one-dimensional branch would apply the columns afresh.
    #[test]
    fn a_two_dimensional_leg_shares_the_opening_columns() {
        let problem = pair_problem(false);
        let mut pes = IdentityScale;
        let mut prop = open_pair(&problem, &mut pes);
        prop.column_slots = 1;
        let y0 = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let p0 = vec![vec![0.0, 0.0], vec![0.0, 1.0]];
        prop.run_leg(&[Stretch::new(0.0, 0.1, 1)], y0, p0, false)
            .unwrap();
        assert_eq!(
            prop.products, 3,
            "opening sample plus the shared step spent {}",
            prop.products
        );
    }

    /// The returned determinant bar adds the column roundoff. A fresh surface
    /// pays the same geometric tail and no column term, so its bar is smaller.
    /// The added term is the smaller one: a max of the two parts would have
    /// returned the fresh bar.
    #[test]
    fn the_determinant_bar_adds_the_column_cache() {
        let masses = vec![2.0, 0.5];
        let omega = [0.7, 3.0];
        let w: Vec<f64> = omega.iter().zip(&masses).map(|(o, m)| o * o * m).collect();
        let beta = 4.0;
        let basis = vec![1.0, 0.0, 0.0, 1.0];
        let problem = SectorProblem {
            beta,
            masses: &masses,
            basis: &basis,
            dim: 2,
            free: 0,
            orbit_at: flat_orbit,
            tau_star: 0.3 * beta,
            omega_max: 3.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: true,
        };
        let tol = crate::hill::action_tolerance();
        struct Toggle {
            w: Vec<f64>,
            linear: bool,
        }
        impl Pes for Toggle {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                _n: usize,
                _d: usize,
                _deriv: u8,
            ) -> crate::pes::PesDeriv {
                unreachable!("the determinant only asks for directional products")
            }
            fn directional(
                &mut self,
                _x: &[f64],
                v: &[f64],
            ) -> Result<crate::pes::DirectionalProduct, SiError> {
                Ok(crate::pes::DirectionalProduct::quadratic(
                    v.iter().zip(&self.w).map(|(a, b)| a * b).collect(),
                    v.len() as u64,
                    1.0,
                ))
            }
            fn linear_product(&self) -> bool {
                self.linear
            }
        }
        let cached = sector_ratio(
            &problem,
            &mut Toggle {
                w: w.clone(),
                linear: true,
            },
            tol,
        )
        .unwrap();
        let fresh = sector_ratio(&problem, &mut Toggle { w, linear: false }, tol).unwrap();
        assert!(cached.bar.is_finite() && fresh.bar.is_finite());
        let extra = cached.bar - fresh.bar;
        assert!(
            extra.is_finite() && extra > 0.0 && extra < fresh.bar,
            "cached bar {} fresh bar {} extra {extra}",
            cached.bar,
            fresh.bar
        );
        assert!(
            (cached.raw - fresh.raw).abs() <= fresh.bar,
            "raws {} and {} differ by more than the fresh bar {}",
            cached.raw,
            fresh.raw,
            fresh.bar
        );
    }

    #[test]
    fn projected_column_roundoff_is_a_log_determinant_bound() {
        // A = 0.5 I_2, E = −2^{−20} I_2. ‖E‖₂ = 2^{−20}, σ_min = 0.5, kept = 2.
        // |ln det(A+E) − ln det A| = −2 ln(1 − 2^{−19}), and the first-order
        // |tr(A^{−1} E)| is 2^{−18}. injected·(1 + 1/σ_min) sits under both.
        let injected = 2.0_f64.powi(-20);
        let sigma = 0.5;
        let kept = 2usize;
        let bound = column_roundoff_ln_bound(injected, sigma, kept).unwrap();
        let exact = ((kept as f64) * (sigma - injected).ln() - (kept as f64) * sigma.ln()).abs();
        let trace = (kept as f64) * injected / sigma;
        assert!(exact.is_finite());
        assert!(trace.is_finite());
        assert!(
            bound >= exact,
            "bound {bound} does not cover |Δ ln det| {exact}"
        );
        assert!(bound >= trace, "bound {bound} does not cover |tr| {trace}");
        let closed = -(kept as f64) * (1.0 - injected / sigma).ln();
        assert!(bound >= exact);
        assert!(bound >= trace);
        assert!(bound >= closed);
        assert!(injected * (1.0 + 1.0 / sigma) < exact);
        match column_roundoff_ln_bound(injected, injected, kept) {
            Err(SiError::Runtime(message))
                if message
                    == "the matched determinant is singular at the projected-column roundoff" => {}
            other => panic!("‖E‖ = σ_min was not refused: {other:?}"),
        }
        match column_roundoff_ln_bound(injected * 2.0, injected, kept) {
            Err(SiError::Runtime(message))
                if message
                    == "the matched determinant is singular at the projected-column roundoff" => {}
            other => panic!("‖E‖ > σ_min was not refused: {other:?}"),
        }
        match column_roundoff_ln_bound(1.0, 1.0, 2) {
            Err(SiError::Runtime(message))
                if message
                    == "the matched determinant is singular at the projected-column roundoff" => {}
            other => panic!("singular matched determinant was not refused: {other:?}"),
        }
        assert_eq!(
            column_roundoff_ln_bound(0.0, 0.0, 4).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            column_roundoff_ln_bound(injected, f64::INFINITY, 0)
                .unwrap()
                .to_bits(),
            injected.to_bits()
        );
        match column_roundoff_ln_bound(-injected, 0.5, 2) {
            Err(SiError::Runtime(message))
                if message == "the projected-column roundoff was not a positive finite defect" => {}
            other => panic!("a negative frame defect was accepted: {other:?}"),
        }
        match column_roundoff_ln_bound(f64::NAN, 0.5, 2) {
            Err(SiError::Runtime(message))
                if message == "the projected-column roundoff was not a positive finite defect" => {}
            other => panic!("a non-finite frame defect was accepted: {other:?}"),
        }
        assert_eq!(
            smallest_singular(&[3.0, 0.25]).unwrap().to_bits(),
            0.25_f64.to_bits()
        );
        match smallest_singular(&[0.0]) {
            Err(SiError::Runtime(message))
                if message == "the matched Wronskian lost a nonzero direction" => {}
            other => panic!("a zero singular value was accepted: {other:?}"),
        }
        match smallest_singular(&[-1.0]) {
            Err(SiError::Runtime(message))
                if message == "the matched Wronskian lost a nonzero direction" => {}
            other => panic!("a negative singular value was accepted: {other:?}"),
        }
    }

    /// `A = I_4`, `E = 3e-5 I_4`. The short product `injected·(1 + 1/σ)` is
    /// `6e-5`, under both `4 ln(1.00003)` and the `1e-4` certification bar.
    #[test]
    fn a_four_kept_identity_shift_scales_past_the_certification_bar() {
        let injected = 3.0e-5;
        let sigma = 1.0;
        let kept = 4usize;
        let bound = column_roundoff_ln_bound(injected, sigma, kept).unwrap();
        let exact = (kept as f64) * (1.0 + injected).ln();
        assert_eq!(exact.to_bits(), 1.1999820003589716e-4_f64.to_bits());
        assert!(exact > 6.0e-5);
        assert!(exact > 1.0e-4);
        assert!(
            bound >= exact,
            "bound {bound} does not cover 4 ln(1.00003) = {exact}"
        );
        let one = column_roundoff_ln_bound(injected, sigma, 1).unwrap();
        assert!(
            bound > one,
            "the kept count did not raise the bound: four {bound} one {one}"
        );
        let short = injected * (1.0 + 1.0 / sigma);
        assert_eq!(short.to_bits(), 6.0e-5_f64.to_bits());
        assert!(short < exact);
        assert!(bound > short);
        assert!(bound > 1.0e-4);
    }

    /// `A = [1.1e-4]`, `E = [-1e-4]`. The short product is about `0.909`,
    /// and `|ln(σ − ‖E‖) − ln σ| = ln 11`.
    #[test]
    fn a_near_singular_scalar_shift_is_at_least_ln_eleven() {
        let injected = 1.0e-4;
        let sigma = 1.1e-4;
        let bound = column_roundoff_ln_bound(injected, sigma, 1).unwrap();
        let exact = 11.0_f64.ln();
        assert_eq!(exact.to_bits(), 2.397895272798370669e0_f64.to_bits());
        let det = ((sigma - injected).ln() - sigma.ln()).abs();
        assert_eq!(det.to_bits(), exact.to_bits());
        assert!(bound >= exact, "bound {bound} is under ln(11) = {exact}");
        let short = injected * (1.0 + 1.0 / sigma);
        assert_eq!(short.to_bits(), 9.091909090909090496e-1_f64.to_bits());
        assert!(short < exact);
    }

    #[test]
    fn a_cached_column_charges_the_step_scale() {
        let problem = pair_problem(false);
        let mut pes = IdentityScale;
        let mut prop = open_pair(&problem, &mut pes);
        prop.column_slots = 1;
        prop.step_h = 0.1;
        prop.curvature_shared(&[0.1, 0.2], &[vec![1.0, 0.0]])
            .unwrap();
        // `|h|(|h| + 1)` at this step. Calling `step_frame_scale` for the
        // expected value would accept any formula the function returns.
        let scale = 0.1_f64 * (0.1 + 1.0);
        assert_eq!(step_frame_scale(0.1).unwrap().to_bits(), scale.to_bits());
        assert_eq!(step_frame_scale(-0.1).unwrap().to_bits(), scale.to_bits());
        match step_frame_scale(f64::NAN) {
            Err(SiError::NonFinite { quantity }) if quantity == "projected-column step" => {}
            other => panic!("a non-finite step was accepted: {other:?}"),
        }
        let expected = scale * prop.cache_bar;
        assert!(
            (prop.leg_sensitivity - expected).abs() <= expected * 1.0e-12,
            "sensitivity {} cache {} scale {scale}",
            prop.leg_sensitivity,
            prop.cache_bar
        );
        let bound = column_roundoff_ln_bound(prop.leg_sensitivity, 0.5, 2).unwrap();
        assert!(
            bound < prop.cache_bar,
            "ln bound {bound} was not below the vector defect {}",
            prop.cache_bar
        );
    }

    #[test]
    fn summed_sector_bar_adds_the_column_roundoff() {
        let tail = 2.0_f64.powi(-20);
        let roundoff = 2.0_f64.powi(-30);
        let sum = summed_sector_bar(tail, roundoff).unwrap();
        let nearest = tail + roundoff;
        // `2^{-20} + 2^{-30}` is an exact binary64 sum, so the bar keeps it.
        assert_eq!(sum.to_bits(), nearest.to_bits());
        assert!(sum > tail);
        assert!(sum > roundoff);
        match summed_sector_bar(-tail, roundoff) {
            Err(SiError::Value(message)) if message == "a sector bar part was negative" => {}
            other => panic!("a negative bar part was accepted: {other:?}"),
        }
        match summed_sector_bar(tail, f64::NAN) {
            Err(SiError::NonFinite { quantity }) if quantity == "projected-column roundoff" => {}
            other => panic!("a non-finite roundoff was accepted: {other:?}"),
        }
        match summed_sector_bar(f64::MAX, f64::MAX) {
            Err(SiError::Runtime(message))
                if message == "the sector determinant bar overflowed" => {}
            other => panic!("an overflowing bar was accepted: {other:?}"),
        }
    }

    /// `1 + column_roundoff_ln_bound(2^{-60}, 1, 1)` rounds to `1`.
    /// The stored bar has to keep that column piece.
    #[test]
    fn a_unit_tail_keeps_the_sub_ulp_column_piece() {
        let piece = column_roundoff_ln_bound(2.0_f64.powi(-60), 1.0, 1).unwrap();
        // `0x1.0000000000001p-60`
        assert_eq!(piece.to_bits(), 0x3c30000000000001);
        let nearest = 1.0_f64 + piece;
        assert_eq!(nearest.to_bits(), 1.0_f64.to_bits());
        let stored = summed_sector_bar(1.0, piece).unwrap();
        assert!(stored > 1.0);
    }

    /// Gaps `8e-4, 4e-4, 2e-4, 1e-4` contract by `1/2`, so the truncation
    /// piece is `1e-4`. A column piece near `2^{-68}` is below half an ulp
    /// of that piece. The stored bar has to exceed `1e-4`, which is the
    /// cold certification bar.
    #[test]
    fn a_halving_truncation_plus_a_sub_ulp_column_piece_exceeds_the_certification_bar() {
        let tol = crate::hill::LN_KAPPA_CERTIFICATION_BAR;
        assert_eq!(tol.to_bits(), 1.0e-4_f64.to_bits());
        let gaps = [8.0e-4, 4.0e-4, 2.0e-4, 1.0e-4];
        let tail = match drive(&gaps, tol) {
            DiagonalStep::Certify { bar, .. } => bar,
            other => panic!("the halving gaps must certify, got {other:?}"),
        };
        assert_eq!(tail.to_bits(), 1.0e-4_f64.to_bits());
        let column = column_roundoff_ln_bound(2.0_f64.powi(-68), 1.0, 1).unwrap();
        assert!(column > 0.0);
        let nearest = tail + column;
        assert_eq!(nearest.to_bits(), tail.to_bits());
        let stored = summed_sector_bar(tail, column).unwrap();
        assert!(stored > 1.0e-4);
        assert!(stored > tol);
    }

    /// Row-major `[1, 1, 1, 1+2^{-40}]`. The computed `σ_min` sits above
    /// `4.548e-13` and the true singular value sits below it, so pricing
    /// the computed value returns a finite bar. The certified lower bound
    /// refuses.
    #[test]
    fn a_dgesdd_sigma_above_the_defect_does_not_price_the_column_bound() {
        let matrix = [1.0, 1.0, 1.0, 1.0 + 2.0_f64.powi(-40)];
        let singular = crate::linalg::svd_values(&matrix, 2, 2).expect("dgesdd values");
        let computed = smallest_singular(&singular).expect("positive singular values");
        let injected = 4.548e-13_f64;
        // `0x1.00079668d1778p-41`
        assert_eq!(injected.to_bits(), 0x3d600079668d1778);
        assert!(computed > injected);
        match column_roundoff_ln_bound(injected, computed, 2) {
            Ok(bar) => assert!(bar.is_finite() && bar > 0.0),
            other => panic!("the computed singular value still prices a finite bar: {other:?}"),
        }
        match certified_dgesdd_sigma_min(injected, &singular, 2) {
            Err(SiError::Sector(SectorRefusal::Uncertified {
                injected: got,
                lower,
            })) => {
                assert_eq!(got.to_bits(), injected.to_bits());
                assert!(!(lower.is_finite() && injected < lower));
            }
            other => panic!("expected an uncertified singular value, got {other:?}"),
        }
        let diagonal = [2.0, 0.0, 0.0, 0.5];
        let diagonal_values = crate::linalg::svd_values(&diagonal, 2, 2).expect("diagonal values");
        let diagonal_min = smallest_singular(&diagonal_values).expect("diagonal minimum");
        let small = 1.0e-8;
        let lower = certified_dgesdd_sigma_min(small, &diagonal_values, 2)
            .expect("a conditioned gap stays certified");
        assert!(lower < diagonal_min);
        assert!(lower > small);
        let priced = column_roundoff_ln_bound(small, lower, 2).unwrap();
        let naive = column_roundoff_ln_bound(small, diagonal_min, 2).unwrap();
        assert!(priced > naive);
    }

    /// A negative or non-finite column part must not come back as `Ok`.
    /// Refusing only a negative tail still returns `tail + roundoff` when
    /// `roundoff` is negative, and that sum is a smaller bar.
    #[test]
    fn a_negative_or_non_finite_column_part_is_refused() {
        let tail = 2.0_f64.powi(-20);
        let roundoff = 2.0_f64.powi(-30);
        let shrunk = tail - roundoff;
        assert!(shrunk.is_finite() && shrunk < tail && shrunk > 0.0);
        match summed_sector_bar(tail, -roundoff) {
            Err(SiError::Value(message)) if message == "a sector bar part was negative" => {}
            Ok(bar) => panic!("a negative roundoff returned {bar}, below the tail {tail}"),
            other => panic!("a negative roundoff was not the negative-part refusal: {other:?}"),
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            match summed_sector_bar(tail, bad) {
                Err(SiError::NonFinite { quantity }) if quantity == "projected-column roundoff" => {
                }
                Ok(bar) => panic!("a non-finite roundoff returned {bar}"),
                other => panic!("a non-finite roundoff was not NonFinite: {other:?}"),
            }
            match column_roundoff_ln_bound(bad, 0.5, 2) {
                Err(SiError::Runtime(message))
                    if message
                        == "the projected-column roundoff was not a positive finite defect" => {}
                Ok(bar) => panic!("a non-finite defect returned {bar}"),
                other => panic!("a non-finite defect was not refused: {other:?}"),
            }
        }
        match column_roundoff_ln_bound(-roundoff, 0.5, 2) {
            Err(SiError::Runtime(message))
                if message == "the projected-column roundoff was not a positive finite defect" => {}
            Ok(bar) => panic!("a negative defect returned {bar}"),
            other => panic!("a negative defect was not refused: {other:?}"),
        }
    }

    /// A positive column defect on the Fairgrieve–Jepson route is unpriced.
    /// Returning the Schur determinant would omit that defect from the bar.
    #[test]
    fn a_fairgrieve_route_refuses_a_positive_column_defect() {
        let problem = pair_problem(false);
        let mut pes = IdentityScale;
        let mut prop = open_pair(&problem, &mut pes);
        prop.options.fairgrieve_jepson = true;
        let error = match sector_log_det(&mut prop, &Legs::uniform(0.5, 2, 1), None) {
            Err(error) => error,
            Ok(_) => panic!("a positive column defect was priced on the fairgrieve route"),
        };
        assert!(
            matches!(
                error,
                SiError::UnpricedColumnRoundoff {
                    route: "fairgrieve-jepson",
                }
            ),
            "fairgrieve route returned {error}"
        );
    }

    /// Quarter reflection marches one leg and reflects it. The frame defect
    /// of that leg is charged again for the reflected copy. A full sector of
    /// zero modes makes the log-determinant bound equal to the defect, so
    /// the factor of two is the bar itself.
    #[test]
    fn a_reflected_leg_doubles_the_projected_column_defect() -> Result<(), SiError> {
        let dirichlet = SectorModes {
            psi: vec![1.0, 0.0, 0.0, 1.0],
            psi_dot: vec![0.0; 4],
            norm: vec![1.0, 0.0, 0.0, 1.0],
            count: 2,
        };
        let problem = SectorProblem {
            beta: 1.0,
            masses: &PAIR_MASSES,
            basis: &PAIR_BASIS,
            dim: 2,
            free: 0,
            orbit_at: flat_orbit,
            tau_star: 0.25,
            omega_max: 4.0,
            dirichlet,
            neumann: SectorModes::none(),
            removed: 0,
            precise: false,
        };
        let mirror = [1.0, 0.0, 0.0, 1.0];
        let measure = |reflection: Option<&[f64]>| -> Result<(f64, f64), SiError> {
            let mut pes = IdentityScale;
            let mut prop =
                open_propagator(&problem, &mut pes, SectorOptions::default(), reflection)?;
            prop.column_slots = 1;
            let _ = sector_log_det(&mut prop, &Legs::uniform(0.5, 2, 1), None)?;
            Ok((prop.leg_sensitivity, prop.ln_bar))
        };
        let (forward, doubled) = measure(Some(&mirror))?;
        assert!(
            forward > 0.0 && forward.is_finite(),
            "the cached leg did not charge a frame defect"
        );
        let expected = 2.0 * forward;
        assert!(
            (doubled - expected).abs() <= expected * 1.0e-12,
            "reflected ln bar {doubled} sensitivity {forward}"
        );
        let (both, plain) = measure(None)?;
        assert!(
            both > 0.0 && both.is_finite(),
            "the two-leg march did not charge a frame defect"
        );
        assert!(
            (plain - both).abs() <= both * 1.0e-12,
            "unreflected ln bar {plain} sensitivity {both}"
        );
        Ok(())
    }

    /// Pairs of channels whose curvature changes along the path. The products carry
    /// noise that depends on the geometry and the direction and repeats there,
    /// and the independent ones carry other noise of the same size.
    struct NoisyPair {
        seed: u64,
        /// Largest noise of one component, relative to the length of `v`.
        noise: f64,
        /// What the products and the independent ones differ by everywhere.
        shift: f64,
        /// The second channel is stiffer by this part of itself beyond `place`.
        jump: f64,
        place: f64,
        /// The first channel is stiffer by this part of itself beyond the place next
        /// to it.
        other: (f64, f64),
        /// What the second channel is softer by everywhere.
        soft: f64,
        independent: bool,
        /// Independent products before the first one that fails.
        working: usize,
        /// How many fail then.
        failing: usize,
        /// Products of the first way.
        products: usize,
    }

    impl NoisyPair {
        fn quiet() -> Self {
            Self {
                seed: 0,
                noise: 0.0,
                shift: 0.0,
                jump: 0.0,
                place: 0.0,
                other: (0.0, 0.0),
                soft: 0.0,
                independent: false,
                working: usize::MAX,
                failing: usize::MAX,
                products: 0,
            }
        }

        /// The second channel softer by `soft`, and a jump in each at a place that
        /// `seed` gives, by `size` in the first and by `jump` in the second.
        fn with_two_jumps(soft: f64, size: f64, jump: f64, noise: f64, seed: u64) -> Self {
            let place = |by: f64| 0.03 + 0.438 * ((seed + 1) as f64 * by).fract();
            Self {
                seed,
                noise,
                jump,
                place: place(0.754_877_666_2),
                other: (size, place(0.569_840_290_9)),
                soft,
                independent: true,
                ..Self::quiet()
            }
        }

        fn differenced(&self, x: &[f64], v: &[f64], salt: u64) -> Vec<f64> {
            let step = if x[0] > self.place { self.jump } else { 0.0 };
            let (size, place) = self.other;
            let other = if x[0] > place { size } else { 0.0 };
            let curvature = [
                (16.0 + 6.0 * (3.0 * x[0]).sin()) * (1.0 + other),
                (9.0 - 5.0 * x[0]) * (1.0 + step) - self.soft,
            ];
            let length = v.iter().map(|value| value * value).sum::<f64>().sqrt();
            let mut state = self.seed ^ salt;
            for value in x.iter().chain(v) {
                state = (state ^ noise_place(*value)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                state ^= state >> 29;
            }
            (0..v.len())
                .map(|row| {
                    state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    state ^= state >> 32;
                    let unit = (state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0;
                    curvature[row % 2] * v[row] + self.noise * unit * length
                })
                .collect()
        }
    }

    impl Pes for NoisyPair {
        fn evaluate(&mut self, _: &[f64], n: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            blank_deriv(n)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.products += 1;
            Ok(self.differenced(x, v, 0x51))
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            if self.working == 0 && self.failing > 0 {
                self.failing -= 1;
                return Err(SiError::runtime("the engine gave no forces"));
            }
            self.working = self.working.saturating_sub(1);
            let mut product = self.differenced(x, v, 0xa7);
            for (value, v) in product.iter_mut().zip(v) {
                *value += self.shift * v;
            }
            Ok(self.independent.then_some(product))
        }
    }

    fn noisy_problem(
        precise: bool,
    ) -> SectorProblem<'static, fn(f64) -> Result<Vec<f64>, SiError>> {
        SectorProblem {
            // It retraces its path, so the curvature is even and periodic.
            orbit_at: |tau| {
                Ok(vec![
                    0.25 * (1.0 - (2.0 * std::f64::consts::PI * tau).cos()),
                    0.0,
                ])
            },
            ..pair_problem(precise)
        }
    }

    /// The table is refused without a second way to the products, and holds
    /// the quiet value inside its bar with one.
    #[test]
    fn a_noisy_table_is_certified_with_the_noise_in_its_bar() -> Result<(), SiError> {
        let problem = noisy_problem(false);
        let exact = sector_ratio(&problem, &mut NoisyPair::quiet(), 5.0e-5)?;
        assert_eq!(exact.noise, 0.0);
        let (mut certified, mut priced, mut missed) = (0, 0, 0);
        for seed in 0..400 {
            let mut noisy = NoisyPair {
                seed,
                noise: 3.0e-3,
                ..NoisyPair::quiet()
            };
            let plain = sector_ratio(&problem, &mut noisy, 5.0e-5);
            noisy.independent = true;
            let measured = sector_ratio(&problem, &mut noisy, 5.0e-5);
            match (plain, measured) {
                (Ok(plain), Ok(measured)) => {
                    assert_eq!(plain.raw.to_bits(), measured.raw.to_bits());
                    assert_eq!(measured.noise, 0.0);
                    certified += 1;
                }
                (Err(SiError::Sector(_)), Ok(measured)) => {
                    assert!(measured.noise > 0.0 && measured.noise <= measured.bar);
                    assert!(measured.bar <= PRODUCT_NOISE_LIMIT + 1.0e-9);
                    priced += 1;
                    if (measured.raw - exact.raw).abs() > measured.bar {
                        missed += 1;
                    }
                }
                (Err(_), Err(SiError::Sector(SectorRefusal::ProductNoise { .. }))) => {}
                (Err(plain), Err(measured)) => {
                    assert_eq!(plain.to_string(), measured.to_string());
                }
                (Ok(_), Err(error)) => return Err(error),
                (Err(error), Ok(_)) => return Err(error),
            }
        }
        println!("certified {certified}, priced {priced}, missed {missed}");
        assert!(priced > 300, "priced {priced}, certified {certified}");
        assert_eq!(missed, 0);
        Ok(())
    }

    /// Two coupled channels with products whose error depends on the direction,
    /// as those from differences of forces have it from the fourth derivatives.
    struct SkewedPair {
        error: f64,
        products: usize,
    }

    impl Pes for SkewedPair {
        fn evaluate(&mut self, _: &[f64], n: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            blank_deriv(n)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.products += 1;
            let square = v[0] * v[0] + v[1] * v[1];
            let along = [
                (16.0 + 6.0 * (3.0 * x[0]).sin()) * v[0] + 2.0 * v[1],
                2.0 * v[0] + (9.0 - 5.0 * x[0]) * v[1],
            ];
            Ok((0..2)
                .map(|row| along[row] + self.error * v[row].powi(3) / square)
                .collect())
        }
    }

    /// The propagated columns turn with the step, so the node sums of the
    /// levels differ by the error of the products. No finer grid lowers that.
    #[test]
    fn products_with_an_error_of_their_direction_do_not_look_like_a_jump() -> Result<(), SiError> {
        // It runs back and forth twice, so the identity reflects the half period.
        let mut problem = noisy_problem(false);
        problem.orbit_at = |tau: f64| {
            let turn = 4.0 * std::f64::consts::PI * tau;
            Ok(vec![0.25 * (1.0 - turn.cos()), 0.0])
        };
        let reflection = [1.0, 0.0, 0.0, 1.0];
        for reflected in [false, true] {
            let run = |error: f64| {
                let mut surface = SkewedPair { error, products: 0 };
                let options = SectorOptions::default();
                let det = if reflected {
                    sector_ratio_with_reflection(
                        &problem,
                        &mut surface,
                        5.0e-8,
                        options,
                        &reflection,
                        &mut FirstGrid::finer(1),
                    )?
                } else {
                    let grid = &mut FirstGrid::finer(1);
                    sector_ratio_at_middle(&problem, &mut surface, 5.0e-8, options, grid)?
                };
                assert_eq!(det.products, surface.products as u64);
                Ok::<_, SiError>(det)
            };
            let exact = run(0.0)?;
            assert!(exact.bar <= 5.0e-8, "{:e}", exact.bar);
            for error in [1.0e-7, 1.0e-6, 1.0e-5] {
                let skewed = run(error)?;
                assert!(skewed.bar <= 5.0e-8, "{error:e}: {:e}", skewed.bar);
                assert_eq!(skewed.levels, exact.levels);
                let moved = (skewed.raw - exact.raw).abs();
                assert!(moved <= error, "{error:e}: {moved:e}");
            }
        }
        Ok(())
    }

    /// A jump next to a turning point is looked for on both sides of it.
    #[test]
    fn the_curvature_beyond_a_turning_point_is_that_before_it() -> Result<(), SiError> {
        let problem: SectorProblem<'static, fn(f64) -> Result<Vec<f64>, SiError>> = SectorProblem {
            orbit_at: |tau| {
                if (0.0..=0.5).contains(&tau) {
                    Ok(vec![0.3 * tau, 0.0])
                } else {
                    Err(SiError::value("beyond the half period"))
                }
            },
            ..pair_problem(false)
        };
        assert_eq!(problem.beta, 1.0);
        let mut surface = SkewedPair {
            error: 0.0,
            products: 0,
        };
        let mut prop = open_pair(&problem, &mut surface);
        for (beyond, before) in [(-0.125, 0.125), (0.625, 0.375)] {
            assert_eq!(prop.curvature_at(beyond)?, prop.curvature_at(before)?);
        }
        Ok(())
    }

    /// The second way to the products of a [`NoisyPair`] as the only one.
    struct SecondWay(NoisyPair);

    impl Pes for SecondWay {
        fn evaluate(&mut self, _: &[f64], n: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            blank_deriv(n)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let product = self.0.independent_product(x, v)?;
            Ok(product.expect("a second way"))
        }
    }

    /// The first levels tell what all of them would give with the products of
    /// the second way, and an accepted table is not changed by that.
    #[test]
    fn an_accepted_table_knows_what_its_second_products_change() -> Result<(), SiError> {
        let problem = noisy_problem(false);
        let tol = 5.0e-5;
        let pair = |shift: f64| NoisyPair {
            shift,
            independent: true,
            ..NoisyPair::quiet()
        };
        let mut quiet = NoisyPair::quiet();
        let alone = sector_ratio(&problem, &mut quiet, tol)?;
        assert_eq!(alone.product_change, None);
        let mut again = Vec::new();
        for shift in [1.0e-7, 1.0e-2, -1.0e-2] {
            let measured = sector_ratio(&problem, &mut pair(shift), tol)?;
            assert_eq!(measured.raw.to_bits(), alone.raw.to_bits());
            assert_eq!(measured.bar.to_bits(), alone.bar.to_bits());
            let found = measured.product_change.expect("a second way");
            let found = found.expect("no product fails");
            let second = sector_ratio(&problem, &mut SecondWay(pair(shift)), tol)?;
            let change = second.raw - alone.raw;
            assert!(change * shift < 0.0, "{shift}: {change:.3e}");
            assert!(
                (found.change - change).abs() <= found.spread + 1.0e-12,
                "{shift}: {found:?}, {change:.3e}"
            );
            assert!(found.spread < 11.0 * change.abs(), "{shift}: {found:?}");
            assert!(found.size(0.0) >= change.abs());
            again.push(measured.products - alone.products);
        }
        // A small change is measured on the first level alone.
        assert!(again[0] < again[1], "{again:?}");
        assert!(again[1] < alone.products / 4, "{again:?}");
        Ok(())
    }

    #[test]
    fn a_shift_of_every_level_is_in_the_bar() -> Result<(), SiError> {
        let problem = noisy_problem(false);
        let mut noisy = NoisyPair {
            seed: 3,
            noise: 3.0e-3,
            shift: 1.0e-2,
            independent: true,
            ..NoisyPair::quiet()
        };
        let shifted = sector_ratio(&problem, &mut noisy, 5.0e-5)?;
        noisy.shift = 0.0;
        let plain = sector_ratio(&problem, &mut noisy, 5.0e-5)?;
        assert!(shifted.bar > plain.bar, "{} {}", shifted.bar, plain.bar);
        Ok(())
    }

    /// Counts the independent products that were not announced as the next.
    struct Announced {
        surface: NoisyPair,
        next: std::collections::VecDeque<(Vec<f64>, Vec<f64>)>,
        asked: usize,
        alone: usize,
    }

    impl Pes for Announced {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> crate::pes::PesDeriv {
            self.surface.evaluate(xs, n, d, deriv)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.surface.product(x, v)
        }

        fn expect_independent_products(
            &mut self,
            pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
        ) -> bool {
            assert!(self.next.is_empty(), "announced and not asked for");
            self.next.extend(pairs);
            true
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            self.asked += 1;
            match self.next.pop_front() {
                Some((at, along)) => assert!(at == x && along == v, "not the next one"),
                None => self.alone += 1,
            }
            self.surface.independent_product(x, v)
        }
    }

    #[test]
    fn the_products_that_measure_the_noise_are_announced() -> Result<(), SiError> {
        let problem = noisy_problem(false);
        let noisy = || NoisyPair {
            seed: 3,
            noise: 3.0e-3,
            independent: true,
            ..NoisyPair::quiet()
        };
        let plain = sector_ratio(&problem, &mut noisy(), 5.0e-5)?;
        let mut announced = Announced {
            surface: noisy(),
            next: std::collections::VecDeque::new(),
            asked: 0,
            alone: 0,
        };
        let same = sector_ratio(&problem, &mut announced, 5.0e-5)?;
        assert!(same.noise > 0.0);
        assert_eq!(same.raw.to_bits(), plain.raw.to_bits());
        assert_eq!(same.bar.to_bits(), plain.bar.to_bits());
        // The one that finds out whether the surface has a second way.
        assert_eq!(announced.alone, 1);
        assert!(announced.asked > 20, "{}", announced.asked);
        assert!(announced.next.is_empty());
        Ok(())
    }

    /// Shifts the independent products of all levels by a size that every draw
    /// gives another sign, and not at all in the first one.
    struct Redrawn {
        surface: NoisyPair,
        draw: u64,
    }

    impl Pes for Redrawn {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> crate::pes::PesDeriv {
            self.surface.evaluate(xs, n, d, deriv)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.surface.product(x, v)
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            self.surface.shift = match self.draw {
                0 | 1 => 0.0,
                draw if draw % 2 == 0 => 1.0e-2,
                _ => -1.0e-2,
            };
            self.surface.independent_product(x, v)
        }

        fn redraw_noise(&mut self, draw: u64) -> bool {
            self.draw = draw;
            true
        }
    }

    /// Counts the points of the products. Hessians that are `kept` there have
    /// other draws of their noise at no cost.
    struct Stored {
        surface: NoisyPair,
        kept: bool,
        draw: u64,
        points: std::collections::HashSet<u64>,
    }

    impl Pes for Stored {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> crate::pes::PesDeriv {
            self.surface.evaluate(xs, n, d, deriv)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.points.insert(x[0].to_bits());
            self.surface.product(x, v)
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            Ok(Some(self.surface.differenced(x, v, 0xa7 ^ self.draw << 32)))
        }

        fn redraw_noise(&mut self, draw: u64) -> bool {
            self.draw = draw;
            self.kept
        }
    }

    /// Noise alone ends the table of stored Hessians earlier. A jump makes the
    /// gaps rise in the same way, and the grid is still divided at it.
    #[test]
    fn stored_hessians_ask_for_their_noise_at_the_first_rise() -> Result<(), SiError> {
        // As many modes as a small molecule has: fewer entries of the curvature
        // do not tell noise from a jump.
        const MODES: usize = 12;
        let mut basis = vec![0.0; MODES * MODES];
        basis
            .iter_mut()
            .step_by(MODES + 1)
            .for_each(|one| *one = 1.0);
        let problem = SectorProblem {
            masses: &[PAIR_MASSES[0]; MODES],
            basis: &basis,
            dim: MODES,
            orbit_at: |tau| Ok((noisy_problem(false).orbit_at)(tau)?.repeat(MODES / 2)),
            beta: 1.0,
            free: 0,
            tau_star: 0.25,
            omega_max: 12.0,
            dirichlet: SectorModes::none(),
            neumann: SectorModes::none(),
            removed: 0,
            precise: false,
        };
        let exact = sector_ratio(&problem, &mut NoisyPair::quiet(), 5.0e-5)?;
        let (mut all, mut used) = (0, 0);
        for seed in 0..12 {
            let surface = |jump| NoisyPair {
                seed,
                noise: if jump > 0.0 { 1.0e-7 } else { 3.0e-4 },
                jump,
                place: 0.03 + 0.0043 * seed as f64,
                independent: true,
                ..NoisyPair::quiet()
            };
            let stored = |jump, kept| Stored {
                surface: surface(jump),
                kept,
                draw: 0,
                points: Default::default(),
            };
            let [mut every, mut early] = [false, true].map(|kept| stored(0.0, kept));
            sector_ratio(&problem, &mut every, 5.0e-5)?;
            let det = sector_ratio(&problem, &mut early, 5.0e-5)?;
            assert!((det.raw - exact.raw).abs() <= det.bar, "{seed}");
            all += every.points.len();
            used += early.points.len();
            let split = sector_ratio(&problem, &mut stored(5.0e-2, true), 5.0e-5)?;
            let quiet = NoisyPair {
                noise: 0.0,
                ..surface(5.0e-2)
            };
            let known = sector_ratio(&problem, &mut { quiet }, 5.0e-5)?;
            assert!(split.bar < 5.0e-4, "{seed}: {:e}", split.bar);
            assert!((split.raw - known.raw).abs() <= split.bar + known.bar);
        }
        println!("{used} points against {all}");
        assert!(2 * used < all, "{used} against {all}");
        Ok(())
    }

    /// The levels share a draw of the noise, so what one draw moves all of them by
    /// is no scatter between them.
    #[test]
    fn every_draw_of_the_noise_is_measured_on_its_own() -> Result<(), SiError> {
        let problem = noisy_problem(false);
        let mut surface = Redrawn {
            surface: NoisyPair {
                noise: 1.0e-7,
                independent: true,
                ..NoisyPair::quiet()
            },
            draw: 0,
        };
        let mut prop = open_propagator(&problem, &mut surface, SectorOptions::default(), None)?;
        let mut levels = Vec::new();
        for panels in [16, 32, 48] {
            let legs = Legs::uniform(0.5 * problem.beta, panels, panels / 2);
            let odd = sector_log_det(&mut prop, &legs, None)?;
            let even = sector_log_det(&mut prop, &legs, odd.state.as_ref())?;
            levels.push(TableLevel {
                legs,
                value: odd.value + even.value,
                extrapolant: 0.0,
                gap: f64::INFINITY,
                lebesgue: 1.0,
                roundoff: 0.0,
                column_bar: 0.0,
                conditions: [1.0; 3],
            });
        }
        let noise = prop
            .product_noise(&levels, &[], None)
            .expect("a second way");
        assert!(noise.offset > 1.0e-3, "{noise:?}");
        assert!(noise.scatter < 0.1 * noise.offset, "{noise:?}");
        Ok(())
    }

    /// A second way that fails, at once or part of the way, changes neither the
    /// refusal nor the finer grid that is tried before it.
    #[test]
    fn a_measurement_of_the_noise_that_fails_leaves_the_result_as_it_was() {
        let problem = noisy_problem(false);
        let options = SectorOptions {
            unbounded_grid_doublings: 1,
            ..SectorOptions::default()
        };
        let run = |seed: u64, working: Option<usize>| {
            let mut noisy = NoisyPair {
                seed,
                noise: 3.0e-3,
                independent: working.is_some(),
                working: working.unwrap_or(usize::MAX),
                ..NoisyPair::quiet()
            };
            let found = sector_ratio_with_options(&problem, &mut noisy, 5.0e-5, options);
            let found = found.map(|ratio| (ratio.raw.to_bits(), ratio.bar.to_bits()));
            (found.map_err(|error| error.to_string()), noisy.products)
        };
        let mut refused = 0;
        for seed in 0..20 {
            let plain = run(seed, None);
            refused += usize::from(plain.0.is_err());
            for working in [0, 1, 40] {
                let failed = run(seed, Some(working));
                assert_eq!(failed.0, plain.0, "{seed} {working}");
                // Each grid replaces a few before it gives up.
                assert!(
                    failed.1 - plain.1 <= 2 * MISSING_PRODUCTS,
                    "{seed} {working}"
                );
            }
        }
        assert!(refused > 0);
    }

    /// An engine that gives wrong forces at a single geometry is measured.
    #[test]
    fn single_products_that_fail_do_not_end_the_measurement() {
        let problem = noisy_problem(false);
        let run = |failing: usize| {
            let mut noisy = NoisyPair {
                seed: 3,
                noise: 3.0e-3,
                independent: true,
                working: 40,
                failing,
                ..NoisyPair::quiet()
            };
            sector_ratio(&problem, &mut noisy, 5.0e-5)
        };
        let whole = run(0).expect("a rate").noise;
        let holes = run(3).expect("a rate").noise;
        assert!(
            whole > 0.0 && (holes / whole - 1.0).abs() < 0.5,
            "{holes} {whole}"
        );
        run(usize::MAX).expect_err("no measurement");
    }

    #[test]
    fn noise_above_its_limit_is_refused_with_the_setting_to_change() {
        let problem = noisy_problem(false);
        let mut noisy = NoisyPair {
            seed: 3,
            noise: 1.0,
            independent: true,
            ..NoisyPair::quiet()
        };
        let error = sector_ratio(&problem, &mut noisy, 5.0e-5).expect_err("a noisy table");
        assert!(
            matches!(
                error,
                SiError::Sector(SectorRefusal::ProductNoise { bar, .. }) if bar > PRODUCT_NOISE_LIMIT
            ),
            "{error}"
        );
    }

    /// The noise of a surface that is known only once it was asked for finer
    /// points.
    struct OpenNoise {
        surface: NoisyPair,
        asked: std::cell::Cell<bool>,
        open: bool,
    }

    impl Pes for OpenNoise {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> crate::pes::PesDeriv {
            self.surface.evaluate(xs, n, d, deriv)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.surface.product(x, v)
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            self.surface.independent_product(x, v)
        }

        fn expect_hessians(
            &mut self,
            _: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
            _: f64,
        ) -> Result<(), SiError> {
            self.open &= !self.asked.get();
            Ok(())
        }

        fn noise_is_open(&self) -> bool {
            self.asked.set(true);
            self.open
        }
    }

    /// Node sums that move by more than the tolerance and less than the limit
    /// of a rate, which the noise explains.
    #[test]
    fn a_kept_value_says_what_noise_leaves_of_its_bar() -> Result<(), SiError> {
        let problem = noisy_problem(false);
        let tol = 5.0e-5;
        let exact = sector_ratio(&problem, &mut NoisyPair::quiet(), 5.0e-7)?;
        let pair = |seed| NoisyPair {
            seed,
            noise: 1.0e-4,
            independent: true,
            ..NoisyPair::quiet()
        };
        // Such noise leaves the bar there in about half of the draws.
        let (seed, kept) = (0..20)
            .filter_map(|seed| Some((seed, sector_ratio(&problem, &mut pair(seed), tol).ok()?)))
            .find(|(_, kept)| kept.bar > tol && kept.bar < 1.0e-4)
            .expect("a bar above the tolerance and below the limit");
        assert!((kept.raw - exact.raw).abs() < kept.bar);
        // No mode is removed, so the columns leave no rounding.
        assert_eq!(kept.noise, kept.bar);
        let mut open = OpenNoise {
            surface: pair(seed),
            asked: std::cell::Cell::new(false),
            open: true,
        };
        let known = sector_ratio(&problem, &mut open, tol)?;
        assert!(!open.open);
        assert_eq!(known.raw.to_bits(), kept.raw.to_bits());
        assert_eq!(known.noise, kept.noise);
        Ok(())
    }

    /// A second channel that softens within less than a time step, with the noise
    /// of the pair.
    struct Ripple {
        noise: NoisyPair,
        place: f64,
        width: f64,
        open: bool,
        products: usize,
    }

    impl Ripple {
        fn beside(&self, x: &[f64], v: &[f64], mut product: Vec<f64>) -> Vec<f64> {
            product[1] += 2.0 / (1.0 + ((x[0] - self.place) / self.width).exp()) * v[1];
            product
        }
    }

    impl Pes for Ripple {
        fn evaluate(&mut self, _: &[f64], n: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            blank_deriv(n)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.products += 1;
            let product = self.noise.product(x, v)?;
            Ok(self.beside(x, v, product))
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            let product = self.noise.independent_product(x, v)?;
            Ok(product.map(|product| self.beside(x, v, product)))
        }

        fn noise_is_open(&self) -> bool {
            self.open
        }
    }

    /// Shorter steps take a ripple of the curvature away and no noise. Where the
    /// noise is as large, they are not tried.
    #[test]
    fn the_step_is_not_halved_for_noise() -> Result<(), SiError> {
        let problem = noisy_problem(false);
        let coarse = sector_ratio(&problem, &mut NoisyPair::quiet(), 5.0e-5)?.coarse_steps;
        let mut halved = 0;
        for place in 0..12 {
            for width in [0.005, 0.008, 0.011, 0.016, 0.022, 0.03] {
                let run = |noise: f64, open: bool| {
                    let mut surface = Ripple {
                        noise: NoisyPair {
                            seed: place,
                            noise,
                            independent: true,
                            ..NoisyPair::quiet()
                        },
                        place: 0.04 + 0.035 * place as f64,
                        width,
                        open,
                        products: 0,
                    };
                    let det = sector_ratio(&problem, &mut surface, 5.0e-5);
                    (det, surface.products)
                };
                let (Ok(quiet), products) = run(0.0, false) else {
                    continue;
                };
                if quiet.coarse_steps == coarse {
                    continue;
                }
                halved += 1;
                // What is open is no reason to stop, as long as it is small.
                let (open, _) = run(0.0, true);
                assert_eq!(open?.raw.to_bits(), quiet.raw.to_bits());
                let (loud, spent) = run(3.0e-2, false);
                assert!(spent < products, "{place} {width}: {spent} {products}");
                match loud {
                    Ok(det) => {
                        let error = (det.raw - quiet.raw).abs();
                        assert!(error <= det.bar + quiet.bar, "{place} {width}: {error:e}");
                    }
                    Err(SiError::Sector(_)) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        println!("halved {halved}");
        assert!(halved > 3, "{halved}");
        Ok(())
    }

    #[test]
    fn a_strict_determinant_takes_no_noise_bar() {
        let problem = noisy_problem(true);
        let mut noisy = NoisyPair {
            seed: 3,
            noise: 1.0e-2,
            independent: true,
            ..NoisyPair::quiet()
        };
        let error = sector_ratio(&problem, &mut noisy, 5.0e-5).expect_err("a noisy table");
        assert!(
            matches!(
                error,
                SiError::Sector(SectorRefusal::ProductNoise { limit, .. }) if limit == 5.0e-5
            ),
            "{error}"
        );
    }

    /// The products of a surface have more rounding than the determinant knows of,
    /// and the gaps of a strict table then end in it. A level whose gap met the
    /// tolerance gives the value, and what the later ones move is in its bar.
    #[test]
    fn a_strict_table_that_ends_in_rounding_keeps_its_value() -> Result<(), SiError> {
        let problem = noisy_problem(true);
        let tol = 5.0e-8;
        let exact = sector_ratio(&problem, &mut NoisyPair::quiet(), tol)?;
        let mut kept = 0;
        for seed in 0..60 {
            let mut surface = NoisyPair {
                seed,
                noise: 1.0e-7,
                ..NoisyPair::quiet()
            };
            match sector_ratio(&problem, &mut surface, tol) {
                Ok(det) => {
                    let error = (det.raw - exact.raw).abs();
                    assert!(error <= det.bar + exact.bar, "{seed}: {error:e}");
                    kept += 1;
                }
                Err(SiError::Sector(_)) => {}
                Err(error) => return Err(error),
            }
        }
        assert!(kept >= 30, "{kept}");
        Ok(())
    }

    /// Noise right behind a turning point can pass for a jump whose smear begins
    /// before it, where the orbit has no geometry.
    #[test]
    fn a_jump_at_a_turning_point_does_not_divide_the_grid() {
        let inside = |before: f64, at: f64, after: f64| {
            let jump = Jump {
                at,
                before,
                after,
                clear: 0.0,
                error: 0.0,
                most: 0.0,
            };
            jump.is_inside(2.0)
        };
        assert!(inside(0.9, 1.0, 1.1));
        assert!(!inside(-5e-10, 0.0, 5e-10));
        assert!(!inside(-8e-11, 1e-10, 3e-10));
        assert!(!inside(1.9, 1.99, 2.01));
    }

    /// A jump beside noise is divided out, refused, or inside the bar.
    #[test]
    fn a_jump_with_noisy_products_never_leaves_the_bar() -> Result<(), SiError> {
        let problem = noisy_problem(false);
        let (mut priced, mut refused) = (0, 0);
        for (jump, noise) in [(5.0e-2, 1.0e-3), (5.0e-3, 1.0e-4), (2.0e-2, 3.0e-3)] {
            for seed in 0..60 {
                let mut surface = NoisyPair {
                    jump,
                    place: 0.03 + 0.0073 * seed as f64,
                    seed,
                    independent: true,
                    ..NoisyPair::quiet()
                };
                let exact = sector_ratio(&problem, &mut surface, 5.0e-5)?;
                surface.noise = noise;
                match sector_ratio(&problem, &mut surface, 5.0e-5) {
                    Ok(det) => {
                        let error = (det.raw - exact.raw).abs();
                        assert!(
                            error <= det.bar + exact.bar,
                            "{jump} {noise} {seed}: {error:e} {:e}",
                            det.bar
                        );
                        priced += usize::from(det.noise > 0.0);
                    }
                    Err(SiError::Sector(_)) => refused += 1,
                    Err(error) => return Err(error),
                }
            }
        }
        println!("priced {priced}, refused {refused}");
        Ok(())
    }

    /// Refuses its products once there are more than any search needs.
    struct Counted(NoisyPair);

    impl Pes for Counted {
        fn evaluate(&mut self, _: &[f64], n: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            blank_deriv(n)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            if self.0.products == 20_000 {
                return Err(SiError::runtime("the search does not end"));
            }
            self.0.product(x, v)
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            self.0.independent_product(x, v)
        }
    }

    /// With noise the two courses can cross at an end of the interval, where the
    /// reading is on the wrong one. That says nothing about the place of a jump.
    #[test]
    fn the_search_for_a_jump_ends_with_noisy_products() {
        let problem = noisy_problem(false);
        let mut endless = Vec::new();
        for (soft, size, jump, seed) in [
            (42.0, 1.0e-2, 2.0e-3, 1382),
            (45.0, 1.0e-1, 6.0e-3, 1390),
            (42.0, 1.0e-2, 6.0e-3, 1478),
            (46.5, 3.0e-3, 5.0e-4, 1480),
            (46.5, 3.0e-3, 5.0e-4, 1482),
            (46.5, 3.0e-3, 2.0e-2, 1482),
            (45.0, 5.0e-1, 2.0e-2, 1505),
            (0.0, 1.0e-1, 5.0e-4, 2357),
            (0.0, 5.0e-1, 6.0e-3, 2223),
            (42.0, 0.0, 2.0e-2, 2319),
            (42.0, 1.0e-2, 6.0e-3, 2312),
            (42.0, 5.0e-1, 2.0e-3, 2222),
            (45.0, 1.0e-1, 6.0e-3, 2271),
            (45.0, 5.0e-1, 2.0e-2, 2271),
        ] {
            let mut surface = Counted(NoisyPair::with_two_jumps(soft, size, jump, 1.0e-3, seed));
            match sector_ratio(&problem, &mut surface, 5.0e-5) {
                Ok(_) | Err(SiError::Sector(_)) => {}
                Err(error) => endless.push((soft, size, jump, seed, error.to_string())),
            }
        }
        assert!(endless.is_empty(), "{endless:?}");
    }

    /// Noise puts readings next to a jump on the sides of a corner, or between the
    /// two courses. Neither may end the search for the jump.
    #[test]
    fn noise_hides_no_jump_that_a_longer_search_finds() {
        let problem = noisy_problem(false);
        let rows = [
            (0.0, 1.0e-2, 6.0e-3, 1.0e-3, 1385),
            (0.0, 3.0e-3, 2.0e-3, 1.0e-3, 2027),
            (42.0, 0.0, 6.0e-3, 1.0e-3, 2071),
            (42.0, 3.0e-3, 2.0e-3, 1.0e-4, 2081),
            (42.0, 1.0e-2, 2.0e-2, 1.0e-3, 2101),
            (45.0, 5.0e-1, 2.0e-2, 1.0e-3, 2139),
            (35.0, 3.0e-3, 2.0e-3, 1.0e-4, 2168),
            (46.5, 3.0e-3, 6.0e-3, 1.0e-3, 2180),
            (45.0, 3.0e-3, 2.0e-2, 1.0e-3, 2198),
            (42.0, 0.0, 2.0e-3, 1.0e-4, 2230),
            (46.5, 0.0, 5.0e-4, 1.0e-4, 2327),
            (35.0, 3.0e-3, 2.0e-2, 1.0e-4, 2393),
        ];
        let found = rows.iter().filter(|&&(soft, size, jump, noise, seed)| {
            let mut surface = NoisyPair::with_two_jumps(soft, size, jump, noise, seed);
            sector_ratio(&problem, &mut surface, 5.0e-5).is_ok()
        });
        let found = found.count();
        assert!(found >= 8, "{found} of {} rows have a value", rows.len());
    }

    /// A constant curvature with a jump. Its products become noisy once the jump
    /// was found.
    struct LoudAfterAJump {
        noise: NoisyPair,
        told: bool,
    }

    impl Pes for LoudAfterAJump {
        fn evaluate(&mut self, _: &[f64], n: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            blank_deriv(n)
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let NoisyPair { place, jump, .. } = self.noise;
            let step = if x[0] > place { jump } else { 0.0 };
            let mut out = vec![16.0 * v[0], 9.0 * (1.0 + step) * v[1]];
            if self.told {
                let loud = self.noise.differenced(x, v, 0x51);
                let noise = std::mem::take(&mut self.noise.noise);
                let quiet = self.noise.differenced(x, v, 0x51);
                self.noise.noise = noise;
                for (value, (loud, quiet)) in out.iter_mut().zip(loud.iter().zip(quiet)) {
                    *value += loud - quiet;
                }
            }
            Ok(out)
        }

        fn expect_jumps(&mut self, jumps: &[(f64, f64)]) {
            self.told |= !jumps.is_empty();
        }
    }

    /// The value of the undivided grid is all that is left where the divided one
    /// does not settle. It keeps its own levels, and its bar holds the jump.
    #[test]
    fn a_value_from_before_the_grid_was_divided_holds_the_jump() -> Result<(), SiError> {
        let problem = noisy_problem(false);
        let (mut kept, mut refused) = (0, 0);
        for jump in [1.0e-5, 3.0e-5, 1.0e-4, 1.0e-3] {
            for seed in 0..40 {
                let run = |noise: f64| {
                    let mut surface = LoudAfterAJump {
                        noise: NoisyPair {
                            jump,
                            place: 0.03 + 0.0113 * seed as f64,
                            seed,
                            noise,
                            ..NoisyPair::quiet()
                        },
                        told: false,
                    };
                    let det = sector_ratio(&problem, &mut surface, 5.0e-5);
                    (det, surface.told)
                };
                // Next to a turning point the two passes of a jump share a step.
                let Ok(exact) = run(0.0).0 else {
                    continue;
                };
                match run(0.3) {
                    (Ok(det), told) => {
                        let error = (det.raw - exact.raw).abs();
                        assert!(
                            error <= det.bar + exact.bar,
                            "{jump} {seed}: {error:e} {:e}",
                            det.bar
                        );
                        kept += usize::from(told);
                    }
                    (Err(SiError::Sector(_)), true) => refused += 1,
                    (Err(error), _) => return Err(error),
                }
            }
        }
        println!("kept {kept}, refused {refused}");
        assert!(kept > 0 && refused > 0, "{kept} {refused}");
        Ok(())
    }

    /// HCOH with AM1 at 500 K and a self-consistent field converged to `1e−5`.
    /// Every row holds the extrapolant, its gap, the Lebesgue constant and the
    /// defect of one level. There is no jump, and the noise explains the table.
    #[test]
    fn the_noise_of_an_electronic_structure_code_is_no_jump() {
        let rows = [
            (97.787587192575, f64::INFINITY, 1.0, 0.0),
            (98.1917912568995, 4.042e-1, 1.667, 2.266e-3),
            (98.20633200701216, 1.454e-2, 3.133, 5.055e-4),
            (98.20614992991429, 1.821e-4, 6.213, 5.024e-4),
            (98.20609373506623, 5.619e-5, 12.69, 9.159e-4),
        ];
        let levels: Vec<TableLevel> = rows
            .iter()
            .map(|&(extrapolant, gap, lebesgue, _)| TableLevel {
                legs: Legs::uniform(1.0, 2, 1),
                value: TwoFloat::from(extrapolant),
                extrapolant,
                gap,
                lebesgue,
                roundoff: 1.0e-13,
                column_bar: 0.0,
                conditions: [1.0; 3],
            })
            .collect();
        let noise = ProductNoise {
            offset: 7.381e-4,
            scatter: 4.343e-5,
            shift: 4.544e-5,
        };
        let sums = |times: f64| NodeSumErrors {
            jumps: rows.iter().map(|row| times * row.3).collect(),
            shown: rows.iter().map(|row| times * row.3).collect(),
            placed: 0.0,
            margin: 2.0,
        };
        let (at, bar, _) =
            noisy_level(&levels, &sums(1.0), noise, SCATTER_ROOM, 5.0e-5).expect("a rate");
        assert_eq!(at, 3);
        assert!(bar > 1.2e-3 && bar < 1.3e-3, "{bar:e}");
        // A jump shifts the node sums by more than the noise does.
        assert!(noisy_level(&levels, &sums(10.0), noise, SCATTER_ROOM, 5.0e-5).is_none());
    }

    /// A jump of one mode counts in full, and noise in many of them does not add up.
    #[test]
    fn a_jump_moves_the_ratio_by_its_mode_and_not_by_the_noise_of_the_others() -> Result<(), SiError>
    {
        let dim = 6;
        let response = Response {
            frame: Array2::eye(dim),
            ends: EndMisfit::default(),
            end_jumps: EndMisfit::default(),
            whole: None,
        };
        let shift = |diagonal: [f64; 6]| {
            let mut shift = vec![0.0; dim * dim];
            for (i, value) in diagonal.into_iter().enumerate() {
                shift[i * (dim + 1)] = value;
            }
            shift
        };
        let one = shift([0.0, 0.0, -2.0, 0.0, 0.0, 0.0]);
        assert_eq!(response.of_a_jump(&one)?, response.of(&one)?);
        let alike = shift([1.0; 6]);
        assert_eq!(response.of_a_jump(&alike)?, response.of(&alike)?);
        let noise = shift([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);
        assert_eq!(response.of(&noise)?, 3.0);
        assert_eq!(response.of_a_jump(&noise)?, 0.5);
        Ok(())
    }

    /// Noise of the nodes is no jump, and a jump that stands out of it is still
    /// found, at its place and in its entry. The noise passes for one in the
    /// entries that hardly change along the orbit, here every second one.
    #[test]
    fn a_jump_is_told_from_the_noise_of_the_nodes() {
        const SIZE: f64 = 1.0e-5;
        const ENTRIES: usize = 81;
        let (nodes, at) = (65_usize, 40_usize);
        let mut state = 7_u64;
        // The sum of twelve even deviates is close to a normal one.
        let mut deviate = || -> f64 {
            let sum: f64 = (0..12)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (state >> 33) as f64 / (1_u64 << 31) as f64
                })
                .sum();
            sum - 6.0
        };
        let mut noise_passed = false;
        for (jump, mode) in [(0.0, 1), (6.0e-4, 1), (3.0e-3, 0)] {
            let values: Vec<Vec<f64>> = (0..nodes)
                .map(|i| {
                    let t = i as f64 / 16.0;
                    let mut value: Vec<f64> = (0..ENTRIES)
                        .map(|entry| {
                            let changes = f64::from(u8::from(entry % 2 == 0));
                            changes * (t + entry as f64).sin() + SIZE * deviate()
                        })
                        .collect();
                    value[mode] += if i > at { jump } else { 0.0 };
                    value
                })
                .collect();
            let mut row = NodeRow {
                start: 0.0,
                spacing: 1.0,
                values: values.iter().map(Vec::as_slice).collect(),
                even: false,
                noise: Vec::new(),
                scatter: Vec::new(),
            };
            let places = |row: &NodeRow<'_>| -> Vec<(usize, usize)> {
                (0..nodes - 1)
                    .filter_map(|i| Some((i, row.sides_of_a_jump(i, 1)?.entries)))
                    .flat_map(|(i, entries)| {
                        (0..ENTRIES)
                            .filter(move |entry| entries[*entry])
                            .map(move |entry| (i, entry))
                    })
                    .collect()
            };
            noise_passed |= places(&row).iter().any(|(i, _)| *i != at);
            row.noise = row.scatter();
            for noise in &row.noise {
                assert!((0.3 * SIZE..3.0 * SIZE).contains(noise), "{noise:e}");
            }
            let expected = if jump == 0.0 {
                vec![]
            } else {
                vec![(at, mode)]
            };
            assert_eq!(places(&row), expected);
        }
        assert!(noise_passed, "the noise never looked like a jump");
    }

    /// Gaps that noise of the measured size does not make are no noise.
    #[test]
    fn a_table_that_stalls_for_another_reason_is_not_noise() {
        let level = |at: usize, extrapolant: f64, gap: f64| TableLevel {
            legs: Legs::uniform(1.0, 2, 1),
            value: TwoFloat::from(extrapolant),
            extrapolant,
            gap,
            lebesgue: 2.0_f64.powi(at as i32),
            roundoff: 1.0e-14,
            column_bar: 0.0,
            conditions: [1.0; 3],
        };
        let table = |gaps: &[f64]| -> Vec<TableLevel> {
            let mut value = 1.0;
            let mut out = vec![level(0, value, f64::INFINITY)];
            for (at, gap) in gaps.iter().enumerate() {
                value += gap;
                out.push(level(at + 1, value, *gap));
            }
            out
        };
        let noise = ProductNoise {
            offset: 0.0,
            scatter: 1.0e-5,
            shift: 1.0e-5,
        };
        let quiet = NodeSumErrors {
            jumps: vec![0.0; 6],
            shown: vec![0.0; 6],
            placed: 0.0,
            margin: MEAN_DEFECT_MARGIN,
        };
        let noisy = table(&[1.0e-1, 1.0e-3, 5.0e-5, 1.0e-4, 3.0e-4]);
        assert!(noisy_level(&noisy, &quiet, noise, SCATTER_ROOM, 5.0e-5).is_some());
        // The newest gap is ten times what the noise makes of two levels.
        let stalled = table(&[1.0e-1, 1.0e-3, 5.0e-5, 1.0e-4, 5.0e-3]);
        assert!(noisy_level(&stalled, &quiet, noise, SCATTER_ROOM, 5.0e-5).is_none());
        // Forces with noise leave room for it, and the bar then holds it.
        let (at, bar, _) =
            noisy_level(&stalled, &quiet, noise, NOISY_SCATTER_ROOM, 5.0e-5).expect("noise");
        let shown = 5.0e-3 / (stalled[4].lebesgue + stalled[5].lebesgue);
        assert!(bar >= stalled[at].lebesgue * shown, "{bar}");
        let quiet_options = SectorOptions::default();
        let noisy_options = SectorOptions {
            noisy_forces: true,
            ..quiet_options
        };
        let in_bar = SectorOptions {
            noise_in_bar: true,
            ..quiet_options
        };
        assert!(within_noise_limit(3, 0.05, quiet_options.noise_limit()).is_err());
        assert!(within_noise_limit(3, 0.05, in_bar.noise_limit()).is_ok());
        assert!(within_noise_limit(3, 1.1, in_bar.noise_limit()).is_err());
        let last = SectorOptions {
            last_try: true,
            ..in_bar
        };
        assert!(within_noise_limit(3, 1.1, last.noise_limit()).is_ok());
        assert!(within_noise_limit(3, 3.1, last.noise_limit()).is_err());
        assert!(within_noise_limit(3, 0.9, noisy_options.noise_limit()).is_ok());
        assert!(within_noise_limit(3, 1.1, noisy_options.noise_limit()).is_err());
    }

    #[test]
    fn an_orbit_behind_a_fit_may_carry_more_noise() {
        let alone = SectorOptions::default();
        let fitted = SectorOptions {
            behind_a_fit: true,
            ..alone
        };
        assert!(within_noise_limit(3, 0.02, alone.noise_limit()).is_err());
        assert!(within_noise_limit(3, 0.02, fitted.noise_limit()).is_ok());
        assert!(within_noise_limit(3, 0.11, fitted.noise_limit()).is_err());
    }
}
