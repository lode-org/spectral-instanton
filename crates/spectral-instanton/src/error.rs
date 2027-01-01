use std::borrow::Cow;
use std::fmt;

use crate::mpfr_error::{MpfrChebError, MpfrSectorError};
use crate::nonadiabatic_lobatto::CurvatureLevel;

#[derive(Debug, Clone, Copy)]
pub enum CollectiveGenerator {
    TimeTranslation,
    RigidBody { index: usize },
}

#[derive(Debug, Clone)]
pub enum Gamma2Refusal {
    UnsupportedRigidDimension {
        dimensions: usize,
    },
    InsufficientRefinement {
        stage: Cow<'static, str>,
    },
    NumericalEnclosure {
        stage: Cow<'static, str>,
    },
    MissingDirectionalDerivatives {
        order: u8,
    },
    CompleteRitzGap {
        rank: usize,
        products: u64,
        gap: f64,
        uncertainty: f64,
    },
    SpectralTail {
        rank: usize,
        ambient: usize,
        products: u64,
        gap: f64,
        residual: f64,
        complement_lower: f64,
    },
    SpectralTailNotCoercive {
        rank: usize,
        ambient: usize,
        products: u64,
        gap: f64,
        residual: f64,
        potential_upper: f64,
    },
    ApproximateCollectiveMode {
        generator: CollectiveGenerator,
        residual: f64,
        allowance: f64,
    },
    ExactRigidCollectiveMode {
        index: usize,
    },
    NonstationaryAction {
        residual: f64,
        allowance: f64,
    },
    ReactantOptimization {
        gradient: f64,
        tolerance: f64,
    },
    ReactantOptimizer,
    ReactantNotMinimum {
        curvature_upper: f64,
    },
    RatePathNonConverged {
        detail: String,
    },
    LinearSolve {
        stage: Cow<'static, str>,
        residual: f64,
    },
    NonConverged {
        stage: Cow<'static, str>,
        error: f64,
        tolerance: f64,
    },
    /// The bead tail has no certified remainder. Observed Richardson gaps are
    /// a diagnostic and are not a bound.
    AsymptoticRate {
        stage: Cow<'static, str>,
    },
    ExpansionParameter {
        value: f64,
    },
}

#[derive(Debug, Clone)]
pub enum CoupledRefusal {
    UnresolvedMorseIndex {
        certified_negative: usize,
        certified_positive: usize,
        unresolved: usize,
        lowest_ritz: f64,
        lowest_radius: f64,
        residual: f64,
        roundoff: f64,
        krylov_rank: usize,
        dimension: usize,
        operator_scale: f64,
    },
    UncertifiedRateBar {
        bar: f64,
        required: f64,
    },
}

/// Why an earlier version did not admit a requested quarter-orbit reduction.
///
/// No rate is refused for this any more: without a reflection the whole half
/// period is propagated. A checkpoint of an earlier version may hold one.
#[derive(Debug, Clone)]
pub enum SymmetryRefusal {
    KinkCentre {
        drift: f64,
        tolerance: f64,
    },
    Underdetermined {
        determined_rank: usize,
        dimensions: usize,
    },
    NonFinite {
        stage: Cow<'static, str>,
    },
    MixedParity {
        residual: f64,
        tolerance: f64,
    },
    NonIsometry {
        residual: f64,
        tolerance: f64,
    },
    NonInvolution {
        residual: f64,
        tolerance: f64,
    },
    Orbit {
        residual: f64,
        tolerance: f64,
    },
    Energy {
        residual: f64,
        tolerance: f64,
    },
    Gradient {
        residual: f64,
        tolerance: f64,
    },
    Hessian {
        residual: f64,
        tolerance: f64,
    },
}

/// Why the assembled orbit Jacobian was not accepted as a preconditioner.
///
/// The preconditioner shapes the Krylov iteration only, so a refusal returns
/// no rate and changes none.
#[derive(Debug, Clone, PartialEq)]
pub enum NodalRefusal {
    /// An entry of the assembled operator, or an eigenvalue of it, is NaN or
    /// infinite.
    NonFinite { stage: Cow<'static, str> },
    /// The rigid generators span the whole space, so no complement is left.
    NoComplement { order: usize, rigid: usize },
    /// The eigenvalue inserted on the rigid generators is not a positive
    /// finite number.
    RigidShift { shift: f64 },
    /// An eigenvalue taken for a rigid one is further from the inserted shift
    /// than the roundoff of the matrix allows.
    RigidEigenvalue { deviation: f64, tolerance: f64 },
    /// An eigenvalue of the operator is not above the rank tolerance
    /// `n ε ‖A‖₂` in magnitude, so its inverse root would amplify roundoff.
    UnresolvedEigenvalue { magnitude: f64, resolution: f64 },
    /// The dense operator of `cosines · coordinates` rows goes beyond the
    /// integer range of the eigensolver's workspace.
    OrderBeyondEigensolver { cosines: usize, coordinates: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InertiaStage {
    BasisGram,
    RayleighAssembly,
    Eigensolver,
    EigenvectorGram,
    Congruence,
    Radius,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MorseIndexRefusal {
    MissingProductEnclosure,
    InvalidPotentialScale {
        value: f64,
    },
    NonFiniteCoefficient {
        index: usize,
    },
    InvalidMass {
        index: usize,
        value: f64,
    },
    EmptyBasis,
    BasisCount {
        expected: usize,
        actual: usize,
    },
    BasisDimension {
        vector: usize,
        expected: usize,
        actual: usize,
    },
    NonFiniteBasis {
        vector: usize,
        component: usize,
    },
    SingularBasis {
        defect: f64,
    },
    ProductDimension {
        product: usize,
        expected: usize,
        actual: usize,
    },
    NonFiniteProduct {
        product: usize,
        component: usize,
    },
    InconsistentSymmetry {
        row: usize,
        column: usize,
    },
    NonFiniteArithmetic {
        stage: InertiaStage,
    },
    Unresolved {
        certified_negative: usize,
        certified_positive: usize,
        unresolved: usize,
        radius: f64,
        dimension: usize,
    },
}

/// A golden-rule refusal with the data the caller needs to tell the cases apart.
/// A `match` in another crate needs a wildcard arm, because later versions can
/// refuse more cases.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum GoldenRefusal {
    HoppingPoint {
        residual: f64,
        tolerance: f64,
        iterations: usize,
    },
    StationaryTau {
        residual: f64,
        tolerance: f64,
        iterations: usize,
    },
    /// `ω|τ|` is zero, so the Störmer count does not request a panel.
    MissingPanel,
    /// The stored quadrature is below the Hill aliasing order of this basis.
    QuadratureBelowNyquist { required: usize, found: usize },
    /// A seed vector has a different length from the basis that was requested.
    SeedLength { expected: usize, found: usize },
    /// `newton_tolerance` is not a positive finite number, or it is above 0.1 for
    /// a path on two Lobatto panels or on beads.
    /// Or `newton_goal` is not a positive finite number.
    NewtonTolerance,
    /// An orbit sample is not a finite point, so the monodromy is not built.
    NonFiniteOrbit,
    /// `∂²S/∂τ²` is not a strict maximum on both quadratures.
    NonMaximumCurvature { curvature: f64 },
    /// The fixed-`τ` path has unstable fluctuations, and the solver covers only
    /// paths without any. The counts are those that are symmetric and
    /// antisymmetric about the turning points. In the inverted regime they are
    /// counted after the continuation of the product time.
    OrbitIndex { even: usize, odd: usize },
    /// The elements or modes of the path are too few, or of too low a degree. On finer
    /// elements `ln k` changes by about `error` and `∂²S/∂τ²` by the fraction
    /// `curvature_change`. Both are infinite when no finer path is found.
    CoarsePath { error: f64, curvature_change: f64 },
    /// A segment duration is zero, so the split is not a stationary-τ problem.
    DegenerateSplit { tau: f64, period: f64 },
    /// The gradient is inside the Newton tolerance and the action change is not.
    ActionChange {
        change: f64,
        tolerance: f64,
        iterations: usize,
    },
    /// The Neville gap of `ln|det B|` stopped falling.
    MonodromyStalled { level: usize },
    /// The three rates are not a shrinking cubic tail above the roundoff floor.
    ModeTail,
    /// Later windows do not land on the same endpoint limit.
    TailUnverified,
    /// `Δ` at the hopping point is zero, so the leading amplitude vanishes.
    ///
    /// A derivative of the coupling can then be the first nonzero term.
    /// That term is not the `Δ(x‡)²` rate.
    VanishingCoupling,
    /// No diabatic many-atom surface is shipped with a seed and a referee.
    ///
    /// `DiabaticPair::from_rgpot` pairs two caller-supplied evaluators. It does
    /// not certify a molecule, and this crate has no such pair.
    ManyAtomUncertified,
}

/// Why [`lobatto_golden_rule_path_rate`](crate::lobatto_golden_rule_path_rate)
/// does not return a rate.
///
/// `levels` are the orders of the interpolated Hessian that were tried. The
/// display text lists them too, so a log keeps what the Hessians have cost.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PathCurvatureRefusal {
    /// The largest order was reached, and `ln k` still changes by more than
    /// `tolerance`, or the order before the last has no stable path to compare
    /// with.
    NotConverged {
        levels: Vec<CurvatureLevel>,
        tolerance: f64,
    },
    /// A gradient of the Hessian calculations is further from the gradient of
    /// the path than `tolerance` times `largest`, the largest component of the
    /// gradient along the path. The calculation has found another electronic
    /// state, or the elements of the path are too long to interpolate its
    /// gradient.
    GradientGap {
        levels: Vec<CurvatureLevel>,
        largest: f64,
        tolerance: f64,
    },
}

/// How the text of [`SectorRefusal::Stalled`] begins.
pub(crate) const DETERMINANT_STALLED: &str = "sector_refusal:stalled:";

/// How the text of [`SectorRefusal::ProductNoise`] begins.
pub(crate) const PRODUCT_NOISE: &str = "sector_refusal:product_noise:";

/// The sector-determinant extrapolation refused to certify a gap.
///
/// [`SiError::Sector`] carries this type, so it is re-exported at the crate root.
///
/// ```
/// use spectral_instanton::{SectorRefusal, SiError};
///
/// let err = SiError::Sector(SectorRefusal::NonFiniteGap { level: 4 });
/// assert_eq!(err.to_string(), "sector_refusal:non_finite_gap:level=4");
/// ```
#[derive(Debug, Clone, Copy)]
pub enum SectorRefusal {
    /// A diagonal gap was NaN or infinite, so it is not an error bound.
    NonFiniteGap { level: usize },
    /// The confirming level after a gap under the contraction floor did not
    /// stay inside the tolerance without growing.
    ///
    /// `gap` is that confirming gap. `floor` is the previous gap, which it
    /// was not allowed to exceed. A gap under the floor is not itself a
    /// cancellation: a geometric series cannot undercut the floor, and a
    /// faster remainder is certified when the next gap still shrinks.
    UnboundedGap { level: usize, gap: f64, floor: f64 },
    /// The determinant stopped converging at `level`: `gap` is not smaller
    /// than `previous`, the gap before it.
    ///
    /// `roundoff` is the rounding error of the extrapolant there. Two gaps in
    /// a row below it are its rounding and are certified with a bar that
    /// covers it. This is the refusal of a gap above it, which is a remainder
    /// without a rate, and of a `roundoff` that is itself more than `tol` and
    /// more than a rate may carry. It is absent where the determinant does not
    /// price it.
    Stalled {
        level: usize,
        gap: f64,
        previous: f64,
        roundoff: Option<f64>,
        tol: f64,
    },
    /// Two forms of one determinant are `apart`, more than their error bars
    /// `removed` and `expanded` allow, so one of the bars is wrong.
    FormsApart {
        apart: f64,
        removed: f64,
        expanded: f64,
    },
    /// The curvature along the orbit has no expansion in the square of the
    /// time step: it jumps, has a cusp, or changes within less than a step.
    ///
    /// `defect` estimates what this does to the logarithm of the ratio, from
    /// the sums of the curvature over the nodes of the levels up to `level`.
    CurvatureUnresolved { level: usize, defect: f64, tol: f64 },
    /// The Hessian-vector products carry noise that leaves the logarithm of
    /// the ratio uncertain by up to `bar`, more than a rate may carry.
    ProductNoise { level: usize, bar: f64, limit: f64 },
    /// The gaps still ask for another level at `level`, the last one that is
    /// taken.
    ///
    /// They fall too slowly to come inside `tol`, or one of them is small by
    /// chance every few levels and has the levels after it judged anew.
    LevelLimit { level: usize, gap: f64, tol: f64 },
    /// `dgesdd` did not certify a singular value strictly above the column defect.
    ///
    /// `lower` is the singular value after the backward-error allowance is
    /// subtracted and rounded down. `injected` is the defect. The column
    /// bound is not priced from the computed singular value.
    Uncertified { injected: f64, lower: f64 },
}

// Name used by the first golden-rule export.

/// A typed refusal from the generic prefactor mesh-convergence certificate.
#[derive(Debug, Clone, PartialEq)]
pub enum PrefactorRefusal {
    InvalidInput {
        detail: &'static str,
    },
    InsufficientMeshes {
        found: usize,
        required: usize,
    },
    NonRefiningMesh {
        rung: usize,
        previous_spacing: f64,
        current_spacing: f64,
    },
    NonFiniteSample {
        rung: usize,
        nodes: usize,
    },
    ExcessiveTailFraction {
        rung: usize,
        nodes: usize,
        tail_shift: f64,
        result_scale: f64,
        tail_fraction: f64,
        max_fraction: f64,
    },
    NonMonotoneSequence {
        rung: usize,
        previous_delta: f64,
        current_delta: f64,
        roundoff_floor: f64,
    },
    PreasymptoticOrder {
        previous_order: Option<f64>,
        current_order: Option<f64>,
        theoretical_order: f64,
        /// Window for `previous_order`. `None` when that window was not formed.
        previous_tolerance: Option<f64>,
        /// Window for `current_order`. `None` when that window was not formed.
        current_tolerance: Option<f64>,
    },
    /// A turning-point reference eigenvalue is negative, so the harmonic tail
    /// is not the free-particle limit.
    NegativeTurningCurvature {
        eigenvalue: f64,
    },
    /// The Gel'fand--Yaglom micro-step count would allocate past `limit`.
    ExcessiveMicroSteps {
        sub_steps: usize,
        limit: usize,
    },
    NotConverged {
        finest_nodes: usize,
        estimated_error: f64,
        tolerance: f64,
    },
    LostNegativeMode {
        rung: usize,
        nodes: usize,
        expected: usize,
        found: usize,
    },
    InconclusiveMorseParity {
        certified_negative: usize,
        unresolved: usize,
        parity: usize,
    },
    NumericalFailure {
        stage: &'static str,
    },
}

pub type GoldenRuleRefusal = GoldenRefusal;
/// Why the two-loop correction around the periodic orbit, or its uniform
/// completion, declines to give a number at a temperature. Each variant is a
/// reason the estimate cannot be certified, not a rounding of the estimate.
#[derive(Debug, Clone, PartialEq)]
pub enum TwoLoopRefusal {
    /// The surface has more than one degree of freedom. The diagrams here are
    /// one-dimensional; the d-dimensional vertices need polarized products.
    UnsupportedDimension { dimensions: usize },
    /// `beta` is at or below the crossover period, so the saddle is the only
    /// orbit and there is no periodic orbit to expand about.
    NoOrbit { beta: f64, beta_crossover: f64 },
    /// The odd-sector eigenvector of the time-translation zero mode is not the
    /// eigenvector of smallest magnitude, or the overlap with the orbit
    /// velocity is not the maximum there.
    ZeroModeUnresolved { overlap_deficit: f64 },
    /// An even-sector eigenvalue of the fluctuation operator is zero.
    SingularFluctuation,
    /// The refinement ladder ended with a bar above the certification bar.
    NotConverged {
        stage: Cow<'static, str>,
        bar: f64,
        tolerance: f64,
    },
    /// The orbit family is not monotone in energy at this period, so the
    /// Legendre data `W''(E) = -1/E'(beta)` is not positive.
    FamilyNotMonotone { energy_slope: f64 },
    /// The orbit the solver returned does not lie on the family that leaves
    /// the saddle: its energy is outside the open interval between the
    /// reactant threshold and the barrier top.
    WrongBranch { energy: f64 },
    /// The loop expansion parameter is not small: `|Gamma_1| >= 1`.
    ExpansionNotSmall { gamma1: f64 },
    /// The refinement ladder at `stage` reached the kernels with a
    /// contraction `ratio` of its last two differences outside `window`, so
    /// its remainder has no bound.
    NumericsUnbounded {
        stage: Cow<'static, str>,
        ratio: f64,
        window: (f64, f64),
    },
    /// An input, surface derivative, Newton step, Legendre datum, fluctuation
    /// eigenpair or diagram at `stage` is not finite.
    NonFinite { stage: Cow<'static, str> },
    /// The base orbit solver refused a period above crossover, where the
    /// orbit exists. `two_loop_from_seed` continues the orbit from a shorter
    /// period instead of solving it from the saddle at `beta`.
    OrbitSolveFailed {
        beta: f64,
        beta_crossover: f64,
        detail: String,
    },
    /// The slope `dc̃/dβ` of the spatial shift, which the summed bar needs,
    /// could not be measured: a neighbouring period at `beta` refused.
    SpatialSlopeUnavailable { beta: f64, detail: String },
    /// The uniform thermal integral is not positive.
    NonPositiveIntegral { integral: f64 },
}

impl fmt::Display for TwoLoopRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TwoLoopRefusal::UnsupportedDimension { dimensions } => {
                write!(f, "two_loop_refusal:unsupported_dimension:dimensions={dimensions}")
            }
            TwoLoopRefusal::NoOrbit { beta, beta_crossover } => write!(
                f,
                "two_loop_refusal:no_orbit:beta={beta:.8e}:beta_crossover={beta_crossover:.8e}"
            ),
            TwoLoopRefusal::ZeroModeUnresolved { overlap_deficit } => write!(
                f,
                "two_loop_refusal:zero_mode_unresolved:overlap_deficit={overlap_deficit:.8e}"
            ),
            TwoLoopRefusal::SingularFluctuation => {
                f.write_str("two_loop_refusal:singular_fluctuation")
            }
            TwoLoopRefusal::NotConverged { stage, bar, tolerance } => write!(
                f,
                "two_loop_refusal:{stage}_not_converged:bar={bar:.8e}:tolerance={tolerance:.8e}"
            ),
            TwoLoopRefusal::FamilyNotMonotone { energy_slope } => write!(
                f,
                "two_loop_refusal:family_not_monotone:energy_slope={energy_slope:.8e}"
            ),
            TwoLoopRefusal::WrongBranch { energy } => {
                write!(f, "two_loop_refusal:wrong_branch:energy={energy:.8e}")
            }
            TwoLoopRefusal::ExpansionNotSmall { gamma1 } => {
                write!(f, "two_loop_refusal:expansion_not_small:gamma1={gamma1:.8e}")
            }
            TwoLoopRefusal::NumericsUnbounded {
                stage,
                ratio,
                window: (lo, hi),
            } => write!(
                f,
                "two_loop_refusal:{stage}_unbounded:ratio={ratio:.8e}:window={lo:.8e}..{hi:.8e}"
            ),
            TwoLoopRefusal::NonFinite { stage } => {
                write!(f, "two_loop_refusal:{stage}_not_finite")
            }
            TwoLoopRefusal::OrbitSolveFailed { beta, beta_crossover, detail } => write!(
                f,
                "two_loop_refusal:orbit_solve_failed:beta={beta:.8e}:beta_crossover={beta_crossover:.8e}:the base solver refused a period above crossover ({detail}); two_loop_from_seed continues the orbit from a shorter period"
            ),
            TwoLoopRefusal::SpatialSlopeUnavailable { beta, detail } => write!(
                f,
                "two_loop_refusal:spatial_slope_unavailable:beta={beta:.8e}:{detail}"
            ),
            TwoLoopRefusal::NonPositiveIntegral { integral } => {
                write!(f, "two_loop_refusal:non_positive_integral:integral={integral:.8e}")
            }
        }
    }
}

/// The cold pseudo-arclength continuation no longer gets closer to `ln β`. The
/// cold route does not restart: it returns this at once.
#[derive(Debug, Clone)]
pub enum ContinuationFailure {
    /// The step is far shorter than the accuracy of the orbit it starts from,
    /// or changes neither a coefficient nor `ln β` by more than that value's own
    /// rounding.
    StepBelowBranchResolution {
        step: f64,
        beta: f64,
        cosines: usize,
    },
    /// The branch came to rest a second time, at the inverse temperature
    /// `beta`. From there on it is its own mirror image.
    AtRestAgain { beta: f64 },
    /// The branch had not reached its target after `steps` steps.
    TooManySteps { steps: usize, beta: f64 },
}

/// Why a finite-difference jet surface declines a Hessian, a product or a
/// rate. `FdJetPes` records the first one it meets on a call that has no
/// error channel and answers that call with NaN blocks.
#[derive(Debug, Clone, PartialEq)]
pub enum FdJetRefusal {
    /// The coordinate count is zero, or a difference step is not finite and
    /// positive.
    Settings,
    /// The batch is not `n_geom` geometries of the surface's `expected_dof`
    /// coordinates: `n_dof` was asked for and `len` values were passed.
    Shape {
        expected_dof: usize,
        n_dof: usize,
        n_geom: usize,
        len: usize,
    },
    /// Geometry `geometry` of the batch has no Hessian at the served step and
    /// the surface only answers from geometries passed to `prepare`.
    CacheMiss { geometry: usize },
    /// The inner surface returned no gradient (`found` is `None`) or one of
    /// the wrong length.
    InnerGradient {
        expected: usize,
        found: Option<usize>,
    },
    /// An inner gradient or a difference bar at `stage` is NaN or infinite.
    NonFinite { stage: Cow<'static, str> },
    /// The rate bar with the Hessian step term, `|ln κ(h) − ln κ(2h)|` added
    /// to the determinant and orbit bar, is above `limit`.
    HessianStepBar {
        log_kappa: f64,
        log_kappa_doubled: f64,
        bar: f64,
        limit: f64,
    },
}

impl fmt::Display for FdJetRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FdJetRefusal::Settings => f.write_str("fd_jet_refusal:settings"),
            FdJetRefusal::Shape { expected_dof, n_dof, n_geom, len } => write!(
                f,
                "fd_jet_refusal:shape:expected_dof={expected_dof}:n_dof={n_dof}:n_geom={n_geom}:len={len}"
            ),
            FdJetRefusal::CacheMiss { geometry } => {
                write!(f, "fd_jet_refusal:cache_miss:geometry={geometry}")
            }
            FdJetRefusal::InnerGradient { expected, found: Some(found) } => {
                write!(f, "fd_jet_refusal:inner_gradient:expected={expected}:found={found}")
            }
            FdJetRefusal::InnerGradient { expected, found: None } => {
                write!(f, "fd_jet_refusal:inner_gradient:expected={expected}:found=none")
            }
            FdJetRefusal::NonFinite { stage } => write!(f, "fd_jet_refusal:{stage}_not_finite"),
            FdJetRefusal::HessianStepBar { log_kappa, log_kappa_doubled, bar, limit } => write!(
                f,
                "fd_jet_refusal:hessian_step_bar:ln_kappa={log_kappa:.10e}:ln_kappa_doubled_step={log_kappa_doubled:.10e}:bar={bar:.8e}:limit={limit:.8e}"
            ),
        }
    }
}

/// Library operation whose flat-array shape was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeContext {
    GmresProduct,
    KrylovIdentity,
    BatchedHvpPoints,
    BatchedHvpDirections,
    BatchedHvpProduct,
}

/// Typed shape or size-arithmetic refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeRefusal {
    Mismatch {
        context: ShapeContext,
        expected: usize,
        found: usize,
    },
    Overflow {
        context: ShapeContext,
    },
    /// An entry of this array was NaN or infinite.
    NonFinite {
        context: ShapeContext,
    },
}

/// Typed Cholesky factorization or solve refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpdRefusal {
    DimensionOverflow,
    MatrixDimension { expected: usize, found: usize },
    LapackDimension { dimension: usize },
    NonFiniteMatrix,
    NotPositiveDefinite { leading_minor: i32 },
    InvalidFactorArgument { argument: i32 },
    RightHandSideDimension { expected: usize, found: usize },
    NonFiniteRightHandSide,
    InvalidSolveArgument { argument: i32 },
    NonFiniteSolution,
}

/// Why construction or application of a Krylov preconditioner was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreconditionerRefusal {
    NonFinite,
    Dimension,
    HessianDimension,
    NonPositiveMass,
    NegativeKineticScale,
    NotPositiveDefinite,
}

/// A Krylov call that was refused before a solution was returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KrylovRefusal {
    /// Restart length was zero. A floor of one would hide the call.
    NonPositiveRestart,
}

/// Why the real-line Kemble integrator refused its family or its result.
#[cfg(feature = "thimble")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThimbleRefusal {
    /// An input or a returned quantity was NaN or infinite.
    NonFinite { name: &'static str },
    /// `β_c` is not positive and finite, `0 < u_min < u_max ≤ 1` fails, the
    /// node count is below four, or the orbits do not match the grid.
    Grid,
    /// `β` is not strictly between `β_c/u_max` and `β_c/u_min`.
    OutsideFamily { beta: f64, low: f64, high: f64 },
    /// The orbit at `index` is not at its Lobatto period.
    OffNode { index: usize },
    /// Some orbits carry `ln κ` and some do not.
    MixedFamily,
    /// `E_u` or `ε_u` is not positive at `u`: the energy is not monotone in
    /// the period there.
    NotIncreasing { name: &'static str, u: f64 },
    /// At the node `u`, `dS/dβ' − (E − V‡)` in `u` is `residual`, beyond its
    /// interpolation and rounding `bar`: the actions and energies are not one
    /// family.
    HamiltonJacobi { u: f64, residual: f64, bar: f64 },
    /// The orbits' `ln F` extrapolates to `value` at the top, beyond its
    /// `bar`, where the family takes it as zero.
    TransverseTop { value: f64, bar: f64 },
    /// The log-density does not rise and then fall on the sampled energies.
    NotUnimodal { changes: usize },
    /// The log-density peaks above the crest, where only the model is known.
    SaddleAboveCrest,
    /// Newton on `dℓ/du = 0` ended at `u` without a sign change of `dℓ/du`
    /// across it.
    SaddleUnresolved { u: f64 },
    /// The log-density is not strictly concave at its maximum.
    NotConcave { curvature: f64 },
    /// No candidate Bernstein ellipse around the panel passes the sampled
    /// analyticity checks, so the quadrature has no estimate.
    NoAnalyticEllipse { panel: usize, above: bool },
    /// The log-density is not falling past the deepest node on that side.
    OpenTail { above: bool },
    /// The Chebyshev coefficients of `series` do not decay.
    Unresolved { series: &'static str, ratio: f64 },
    /// The integral-relative error terms sum to `fraction`, which is not in
    /// `[0, 1)`, so the lower side of the log interval does not exist.
    WiderThanIntegral { fraction: f64 },
    /// `below` or `above` is past `limit`, so the summed bar on `ln κ` is
    /// wider than the certification bar.
    Uncertified { below: f64, above: f64, limit: f64 },
    /// `name` is finite but not above zero.
    NotPositive { name: &'static str },
}

#[cfg(feature = "thimble")]
impl fmt::Display for ThimbleRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ThimbleRefusal::NonFinite { name } => write!(f, "thimble_refusal:non_finite:{name}"),
            ThimbleRefusal::Grid => f.write_str("thimble_refusal:grid"),
            ThimbleRefusal::OutsideFamily { beta, low, high } => write!(
                f,
                "thimble_refusal:outside_family:beta={beta:.8e}:low={low:.8e}:high={high:.8e}"
            ),
            ThimbleRefusal::OffNode { index } => write!(f, "thimble_refusal:off_node:{index}"),
            ThimbleRefusal::MixedFamily => f.write_str("thimble_refusal:mixed_family"),
            ThimbleRefusal::NotIncreasing { name, u } => {
                write!(f, "thimble_refusal:not_increasing:{name}:u={u:.8e}")
            }
            ThimbleRefusal::HamiltonJacobi { u, residual, bar } => write!(
                f,
                "thimble_refusal:hamilton_jacobi:u={u:.8e}:residual={residual:.8e}:bar={bar:.8e}"
            ),
            ThimbleRefusal::TransverseTop { value, bar } => write!(
                f,
                "thimble_refusal:transverse_top:value={value:.8e}:bar={bar:.8e}"
            ),
            ThimbleRefusal::NotUnimodal { changes } => {
                write!(f, "thimble_refusal:not_unimodal:changes={changes}")
            }
            ThimbleRefusal::SaddleAboveCrest => f.write_str("thimble_refusal:saddle_above_crest"),
            ThimbleRefusal::SaddleUnresolved { u } => {
                write!(f, "thimble_refusal:saddle_unresolved:u={u:.8e}")
            }
            ThimbleRefusal::NotConcave { curvature } => {
                write!(f, "thimble_refusal:not_concave:curvature={curvature:.8e}")
            }
            ThimbleRefusal::NoAnalyticEllipse { panel, above } => write!(
                f,
                "thimble_refusal:no_analytic_ellipse:panel={panel}:above={above}"
            ),
            ThimbleRefusal::OpenTail { above } => {
                write!(f, "thimble_refusal:open_tail:above={above}")
            }
            ThimbleRefusal::Unresolved { series, ratio } => {
                write!(f, "thimble_refusal:unresolved:{series}:ratio={ratio:.8e}")
            }
            ThimbleRefusal::NotPositive { name } => {
                write!(f, "thimble_refusal:not_positive:{name}")
            }
            ThimbleRefusal::WiderThanIntegral { fraction } => {
                write!(
                    f,
                    "thimble_refusal:wider_than_integral:fraction={fraction:.8e}"
                )
            }
            ThimbleRefusal::Uncertified {
                below,
                above,
                limit,
            } => write!(
                f,
                "thimble_refusal:uncertified:below={below:.8e}:above={above:.8e}:limit={limit:.8e}"
            ),
        }
    }
}

/// A quantity a Chebyshev certificate checked before it would return a value.
///
/// Later units add variants. A match outside this crate keeps a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CertifiedQuantity {
    BernsteinEllipse,
    InterpolationTolerance,
    ExponentialArgument,
    ExponentialRange,
    SizingCurvature,
    ChebyshevRemainder,
    OutwardSum,
    OutwardProduct,
    LobattoMass,
    HalfPeriod,
    /// The mass-weighted interpolation budget used to size a degree.
    SizingBudget,
    /// A retained Störmer panel schedule.
    PanelSchedule,
    /// A count of retained panels.
    PanelCount,
    /// The product of retained panel counts.
    PairedPanelCount,
    /// The structural operation count used to size MPFR precision.
    OperationCount,
    /// Guard bits on the barycentric accumulation.
    BarycentricPrecision,
    /// The derived MPFR precision.
    PrecisionCount,
    /// A real CoupledWell orbit passed to a Hessian bound.
    CoupledRealOrbit,
    /// The CoupledWell energy scale.
    CoupledEnergyScale,
    /// The real-segment CoupledWell Hessian bound.
    CoupledRealHessianBound,
    /// A CoupledWell orbit passed to the ellipse majorant.
    CoupledBernsteinOrbit,
    /// Distance from a chirp image to an `asinh` branch point.
    ChirpBranchPoint,
    /// A positive lower bound on the real chirp span.
    ChirpSpan,
    /// The Chebyshev majorant of a CoupledWell orbit on the ellipse.
    CoupledOrbitMajorant,
    /// The CoupledWell Hessian majorant on the ellipse.
    CoupledHessianMajorant,
    /// The interior matching panel of a retained level.
    MatchingPoint,
    /// The propagated Lobatto frame is the two coordinate CoupledWell layout.
    CoupledWellFrame,
}

/// Why a Chebyshev certificate was refused. Variants carry the numbers the
/// refusal compared.
///
/// Later units add variants. A match outside this crate keeps a wildcard arm.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Uncertified {
    /// The quantity is not positive, finite, or consistent.
    Invalid(CertifiedQuantity),
    /// The quantity overflowed its integer or floating-point range.
    Overflow(CertifiedQuantity),
    /// No Chebyshev degree meets `tolerance` on the ellipse.
    NoChebyshevDegree { tolerance: f64 },
    /// A Chebyshev degree leaves a remainder above the tolerance.
    DegreeRemainder {
        degree: usize,
        remainder: f64,
        tolerance: f64,
    },
    /// The exponential upper bound overflowed at `argument`.
    ExponentialOverflow { argument: f64 },
    /// An MPFR interval primitive refused.
    Interval(MpfrChebError),
    /// The Lobatto certificate was requested without `certify_mpfr`.
    FeatureDisabled,
    /// The surface has no proved bound for this input.
    MissingBound(MissingBound),
    /// The sampled HVP radius sits above the sizing tolerance.
    SampledRadius {
        radius: f64,
        required_eta: f64,
        degree: usize,
        precision: u32,
    },
    /// The interval sector calculation refused. The attached numbers are the
    /// degree, precision, sampled radius, and sizing tolerance of that attempt.
    Sector {
        fault: MpfrSectorError,
        degree: usize,
        precision: u32,
        sampled_radius: f64,
        required_eta: f64,
    },
}

/// A surface bound the Lobatto certificate asked for and did not receive.
///
/// Later units add variants. A match outside this crate keeps a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MissingBound {
    /// No closed-form CoupledWell HVP parameter.
    CoupledWellMpfrHvp,
    /// No complex-tau HVP or analytic Hessian bound on the orbit ellipse.
    OrbitEllipseHvpOrHessian,
    /// No analytic Hessian bound on the real orbit segment.
    RealSegmentHessian,
    /// No rgpot complex-tau HVP interval bound on the Bernstein ellipse.
    RgpotBernsteinHvp,
    /// No CBE complex-tau HVP interval bound on the Bernstein ellipse.
    CbeBernsteinHvp,
}

impl fmt::Display for CertifiedQuantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::BernsteinEllipse => {
                "the Bernstein ellipse (rho > 1 and positive finite bounds M and K are required)"
            }
            Self::InterpolationTolerance => {
                "the interpolation tolerance (a positive finite number is required)"
            }
            Self::ExponentialArgument => {
                "the exponential argument (finite and nonnegative is required)"
            }
            Self::ExponentialRange => "the exponential range reduction",
            Self::SizingCurvature => {
                "the sizing curvature from the real Hessian bound and masses (positive is required)"
            }
            Self::ChebyshevRemainder => "the Chebyshev remainder bound",
            Self::OutwardSum => "an outward-rounded sum",
            Self::OutwardProduct => "an outward-rounded product",
            Self::LobattoMass => "a Lobatto mass (a positive finite mass is required)",
            Self::HalfPeriod => "the half period (a positive finite number is required)",
            Self::SizingBudget => "the interpolation sizing budget",
            Self::PanelSchedule => "the retained Störmer panel schedule",
            Self::PanelCount => "the retained panel count",
            Self::PairedPanelCount => "the paired panel count",
            Self::OperationCount => "the MPFR operation count",
            Self::BarycentricPrecision => "the barycentric precision count",
            Self::PrecisionCount => "the MPFR precision count",
            Self::CoupledRealOrbit => "the coupled-well real orbit",
            Self::CoupledEnergyScale => "the coupled-well energy scale",
            Self::CoupledRealHessianBound => "the coupled-well real Hessian bound",
            Self::CoupledBernsteinOrbit => "the coupled-well Bernstein orbit",
            Self::ChirpBranchPoint => "the chirp asinh branch margin",
            Self::ChirpSpan => "the coupled-well chirp span",
            Self::CoupledOrbitMajorant => "the coupled-well orbit majorant",
            Self::CoupledHessianMajorant => "the coupled-well Hessian majorant",
            Self::MatchingPoint => "the fixed matching panel",
            Self::CoupledWellFrame => {
                "the propagated Lobatto frame (two coordinates, two masses, and four basis entries)"
            }
        })
    }
}

impl fmt::Display for MissingBound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::CoupledWellMpfrHvp => "missing an MPFR closed-form CoupledWell HVP",
            Self::OrbitEllipseHvpOrHessian => {
                "missing complex-tau HVP or analytic interval Hessian bound on the orbit ellipse"
            }
            Self::RealSegmentHessian => {
                "missing analytic interval Hessian bound on the real orbit segment"
            }
            Self::RgpotBernsteinHvp => {
                "missing rgpot complex-tau HVP interval bound on the Bernstein ellipse"
            }
            Self::CbeBernsteinHvp => {
                "missing CBE complex-tau HVP interval bound on the Bernstein ellipse"
            }
        })
    }
}

impl fmt::Display for Uncertified {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(quantity) => write!(f, "invalid certificate input: {quantity}"),
            Self::Overflow(quantity) => write!(f, "{quantity} overflowed"),
            Self::NoChebyshevDegree { tolerance } => write!(
                f,
                "no Chebyshev degree meets the tolerance {tolerance:.3e} on this ellipse"
            ),
            Self::DegreeRemainder {
                degree,
                remainder,
                tolerance,
            } => write!(
                f,
                "Chebyshev degree {degree} leaves a remainder {remainder:.3e} above the tolerance {tolerance:.3e}"
            ),
            Self::ExponentialOverflow { argument } => write!(
                f,
                "the exponential upper bound overflowed at argument {argument:.6e}"
            ),
            Self::Interval(fault) => fault.fmt(f),
            Self::FeatureDisabled => f.write_str(
                "the MPFR Lobatto certificate is compiled only with the `certify_mpfr` feature",
            ),
            Self::MissingBound(bound) => bound.fmt(f),
            Self::SampledRadius {
                radius,
                required_eta,
                degree,
                precision,
            } => write!(
                f,
                "sampled mass-weighted HVP radius {radius:.6e} exceeds required eta {required_eta:.6e}; degree {degree}, MPFR precision {precision} bits"
            ),
            Self::Sector {
                fault,
                degree,
                precision,
                sampled_radius,
                required_eta,
            } => write!(
                f,
                "{fault}; degree {degree}, MPFR precision {precision} bits, sampled mass-weighted HVP radius {sampled_radius:.6e}, required eta {required_eta:.6e}"
            ),
        }
    }
}

/// A failure that mirrors the Python control flow.
///
/// `Value` is a `ValueError` and is not swallowed by the beta recursion.
/// `Runtime` is a `RuntimeError`, including a rejected Newton step.
/// `Coarse` is `SamplesTooCoarse`: the caller doubles the sample count.
/// `Resumed` is a fixed-β continuation whose carried contraction diagnostic
/// misses the target now in force. The corrector does not take another step.
/// `Index` is a Morse count other than the one this path requires.
/// `SingularInertia` is a molecular orbit whose averaged inertia tensor is not
/// positive definite.
/// `ColdContinuation` is a cold branch whose step is below rounding.
/// `OutsidePredictionSupport` is a gpridge query outside the kernel support.
/// `Nodal` is an assembled orbit Jacobian that the opt-in nodal preconditioner
/// cannot invert or hold; it names the case.
/// `Numeric` is a non-finite residual or a non-finite stored cold rate.
/// `Checkpoint` is a file that does not match the model, the system, or the bytes it names.
///
/// New refusals are added as new variants, so a match outside this crate
/// needs a wildcard arm.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum SiError {
    Value(String),
    Runtime(String),
    Continuation(String),
    Coarse(String),
    /// A checked spectral rule or mapped-grid input was invalid.
    Spectral(gauss_jacobi_quad::SpectralError),
    /// A conjugate crossing or spectral cut lies inside an uncertified exclusion band.
    SpectralExclusion(String),
    OutsidePredictionSupport(Vec<f64>),
    Resumed(String),
    /// Morse index differs from the required count in `expected`.
    ///
    /// An instanton saddle requires `1`. A minimum requires `0`.
    ///
    /// `flow` and the HVP counts are set only when the opt-in Jacobi gate ran
    /// and agreed with `found`. The default refusal leaves them empty, and
    /// its display text is unchanged.
    Index {
        expected: usize,
        found: usize,
        flow: Option<usize>,
        projected_hvps: Option<u64>,
        flow_hvps: Option<u64>,
    },
    SingularInertia,
    /// The projected second variation contains eigenvalues whose sign is
    /// unresolved within the scale-aware eigensolver rounding allowance.
    UnresolvedMorse {
        certified_negative: usize,
        unresolved: usize,
        tolerance: f64,
        smallest_abs: f64,
    },
    ColdContinuation(ContinuationFailure),
    /// Removed kernel dimension differs from the expected zero-mode count.
    ZeroModes {
        expected: usize,
        found: usize,
    },
    /// A retained determinant factor is zero or subnormal.
    SingularDeterminant {
        factor: f64,
    },
    Gamma2(Gamma2Refusal),
    Coupled(CoupledRefusal),
    MorseIndex(MorseIndexRefusal),
    Golden(GoldenRefusal),
    /// The golden-rule rate from interpolated Hessians has no value.
    PathCurvature(PathCurvatureRefusal),
    Prefactor(PrefactorRefusal),
    Sector(SectorRefusal),
    /// The Dirichlet-to-Neumann fluctuation step refused.
    Dtn(DtnRefusal),
    /// A Gauss–Legendre rule or Lobatto shape request was refused.
    Quadrature(rgmin::quadrature::QuadratureError),
    /// The negative tally does not cover the border directions inside it.
    MorseBorder {
        negative: usize,
        border: usize,
    },
    /// The kink Schur rounding enclosure contains zero or could not be formed,
    /// so the sign guard refuses.
    UnresolvedKinkSign {
        value: f64,
        radius: f64,
    },
    /// A Wronskian conditioning SVD failed or the block was not a finite nonzero matrix.
    ConditioningSvd,
    /// Orbit and transition-state rigid generator ranks disagree.
    RigidRankMismatch {
        orbit_rank: usize,
        ts_rank: usize,
    },
    /// Orbit and transition-state rotational ranks disagree.
    RotationalRankMismatch {
        orbit_rot_rank: usize,
        ts_rot_rank: usize,
    },
    /// A molecular inertia value was NaN or infinite.
    NonFiniteInertia,
    /// `64 ε I_max` was not a strictly positive finite floor.
    ///
    /// A positive subnormal `I_max` underflows that product to zero. Zero is
    /// finite, so a non-finite check accepts it, and a zero floor would treat
    /// every positive eigensolver perturbation as an active moment.
    UnrepresentableInertiaFloor,
    /// A curvature entry was NaN or infinite, so a crossing comparison would skip it.
    NonFiniteCurvature,
    /// A norm that a linear solve tests convergence against was NaN or infinite.
    /// The solve refuses it before any zero or tolerance comparison can read it
    /// as a solved system.
    NonFinite {
        quantity: Cow<'static, str>,
    },
    /// The first Jacobi piece does not start at the reflection point.
    UnanchoredGrid,
    /// Durations or curvatures are not mirror images on the period.
    AsymmetricGrid,
    /// An operator built column by column is not symmetric within the rounding
    /// its columns report: entries `(row, column)` and `(column, row)` differ
    /// by `difference`, more than the sum `bound` of the two columns' bounds.
    AsymmetricOperator {
        row: usize,
        column: usize,
        difference: f64,
        bound: f64,
    },
    /// The named surface has no evaluator in this build.
    RouteUnavailable {
        surface: Cow<'static, str>,
        detail: Cow<'static, str>,
    },
    /// An rgmin session finished its step budget with `grad_norm` still above `gtol`.
    OptimizerNotConverged {
        grad_norm: f64,
        gtol: f64,
    },
    /// The orbit search stopped with `residual` still above its tolerance
    /// after `steps` trials.
    OrbitSearch {
        residual: f64,
        steps: usize,
    },
    /// A requested quarter-orbit reflection was not admitted.
    Symmetry(SymmetryRefusal),
    /// The assembled orbit Jacobian was not accepted as a preconditioner.
    Nodal(NodalRefusal),
    /// A rate was asked of fluctuation curvature taken from a model that was
    /// never trained on a second derivative, so no variance of it is known.
    UntrainedCurvature {
        source: Cow<'static, str>,
    },
    /// A loop spent its budget of `what` (`spent` of `limit`) with no rate.
    BudgetExhausted {
        what: Cow<'static, str>,
        spent: u64,
        limit: u64,
    },
    /// `what` needs more memory than the system has left. Both sizes are in bytes, and
    /// nothing of it was allocated.
    Memory {
        what: Cow<'static, str>,
        needed: usize,
        available: usize,
    },
    /// The true engine, started at the orbit a surrogate settled on, did not
    /// agree with the surrogate's rate to within `bar` in `passes` validation
    /// passes. `validated` is the last pass's rate, `None` if it refused.
    ValidationRefused {
        passes: usize,
        hybrid: f64,
        validated: Option<f64>,
        bar: f64,
    },
    /// A numeric gate that refuses a non-finite residual or a non-finite stored rate.
    Numeric(NumericRefusal),
    /// A checkpoint that does not match the system, the model, or the file it names.
    Checkpoint(CheckpointRefusal),
    /// The one-dimensional next-order correction refused its input.
    NextOrder(NextOrderRefusal),
    /// The surface library keeps process-global state and a handle to it is
    /// already live, so a second one would reinitialise that state under it.
    SurfaceInUse {
        surface: Cow<'static, str>,
    },
    /// The surface does not implement [`crate::pes::Pes::directional`].
    NoDirectional,
    TwoLoop(TwoLoopRefusal),
    FdJet(FdJetRefusal),
    /// The perturbatively corrected ring-polymer instanton refused its input.
    RpiPc(RpiPcRefusal),
    /// The full-operator first-order correction refused a jet or crossover.
    Acc1x(Acc1xRefusal),
    Shape(ShapeRefusal),
    Spd(SpdRefusal),
    Preconditioner(PreconditionerRefusal),
    Krylov(KrylovRefusal),
    /// A spectral decision (`what`) whose eigenvalue margin `gap` does not
    /// exceed the numerical enclosure `radius` of that spectrum.
    UnresolvedSpectrum {
        what: Cow<'static, str>,
        gap: f64,
        radius: f64,
    },
    /// A conjugate crossing sat in the gray window, so its side of the cut is not certified.
    ///
    /// The four fields are the crossing record. They are not folded into a sentence.
    AmbiguousCrossing {
        tau: f64,
        gap: f64,
        slope: f64,
        tolerance: f64,
    },
    /// The certificate is not one negative mode and one zero mode.
    InstantonCertificate {
        negative: usize,
        zero: usize,
    },
    /// A later certificate changed the negative count or the zero count.
    MorseDrift {
        from_negative: usize,
        from_zero: usize,
        to_negative: usize,
        to_zero: usize,
    },
    /// The projected Galerkin index and the half-period Jacobi flow disagree.
    ///
    /// Hu, Wu, and Yang, arXiv:1805.02018, Corollary 1.6 (1.16), give
    /// `μ⁻(z) − m⁻(x) = n − i(Gr(I_{2n}), Λ₀, Λ_D)`. For the periodic
    /// condition their Example 1.7 has that difference equal to `n`, and
    /// (1.17) bounds every such difference by `n`. The two counters here are
    /// not the two sides of (1.16). A disagreement is a refusal.
    IndexDisagreement {
        projected: usize,
        flow: usize,
        projected_hvps: u64,
        flow_hvps: u64,
    },
    /// The lower bound `smallest` on a kept Hill eigenvalue is not above the
    /// bound `floor` on the zero modes and the round-off floor, so its sign
    /// and its logarithm are unresolved.
    UnresolvedHillMode {
        smallest: f64,
        floor: f64,
    },
    /// [`crate::accept_nodal_model_bar`] returns this variant when the upward
    /// sum of the nodal secant block discrepancy and the Jacobian discrepancy
    /// is above the ln κ certification limit. `model_bar` is that upward sum.
    /// An exact sum, including a zero term, stays unchanged. The Hill rate
    /// from [`crate::cold_ln_kappa_with_curvature`] is a different bar. The
    /// fields record the measurement.
    UncertifiedNodalModel {
        model_bar: f64,
        block: f64,
        jacobian: f64,
        limit: f64,
    },
    /// A free geometry is coincident in a dimension that has a rotation.
    Degenerate,
    /// The ColdSystem flags and [`crate::pes::Pes::periodic`] do not describe the same motion.
    ///
    /// `molecule` without `periodic` is the three-dimensional Eckart frame.
    /// `surface_periodic` is the surface's own cell flag.
    FrameMismatch {
        molecule: bool,
        periodic: bool,
        surface_periodic: bool,
    },
    /// The dilute-kink ladder's cosine residual met `target` after `doublings`
    /// lifts, and the cosine gate does not certify that basis. `bar` is the
    /// orbit tolerance `finish` would have charged. The ladder does not take
    /// another lift and does not continue by another route.
    CosineGate {
        shift: f64,
        target: f64,
        doublings: usize,
        bar: f64,
    },
    /// A colder instanton stage produced a higher rate than the warmer instanton stage
    /// under the empirical Ta-route monotonicity policy.
    NonMonotonicInstantonRate {
        temperature_k: f64,
        ln_k_s: f64,
        prev_temperature_k: f64,
        prev_ln_k_s: f64,
    },
    /// Active curvature refinement stopped with a finite ratio still above 1,
    /// or with the probe budget exhausted. That is not a rate.
    UnsettledCurvature {
        worst_ratio: f64,
        passes_run: usize,
        probes_added: usize,
    },
    /// The DFT worker was still running and had not created its socket when
    /// the wait ended, or it accepted the connection and did not finish a
    /// response line within that same wait.
    DftSocketTimeout {
        waited_ms: u64,
    },
    /// A DFT worker response line reached `limit` bytes with no newline.
    /// The line is not parsed.
    DftResponseTooLong {
        limit: usize,
    },
    /// Near-zero reactant eigenvalues are not the rigid-mode count of the surface.
    ///
    /// The count is not used as a guess for which modes to drop.
    ReactantRigidCount {
        near_zero: usize,
        rigid: usize,
    },
    /// The transition-state product in ln κ and the Hill surface are not the
    /// same model. `shift` is the trained product minus the product taken
    /// before that surface was trained. A Hill gap does not measure it.
    InconsistentTsProduct {
        shift: f64,
    },
    /// Adaptive Hill prefactor refinement would exceed a caller node ceiling.
    GridCeiling {
        requested: usize,
        ceiling: usize,
    },
    /// The kink tail is not one positive reactant mode along the approach.
    ///
    /// `overlap` is the absolute overlap of the selected mass-weighted mode
    /// on the path tangent, and `runner_up` is the next one. `eigenvalue` is
    /// that mode's curvature of `M^{-1/2} H M^{-1/2}`. A tie of those overlaps
    /// is this refusal. An eigenvalue on or under the curvature floor is
    /// [`SiError::UnstableReactant`]. A non-finite overlap or eigenvalue is
    /// [`SiError::NonFinite`].
    KinkTail {
        overlap: f64,
        runner_up: f64,
        eigenvalue: f64,
    },
    /// The next cosine count would pass [`crate::orbit::COSINE_LIMIT`].
    CosineLimit {
        count: usize,
    },
    /// The forces carry an error of about `noise` hartree/bohr that jumps from
    /// one geometry to the next. The smallest target of `ln κ` that it allows is
    /// `target`, and that is not acceptable. With `allowed` or less the target
    /// that was asked for can be reached.
    ForceNoise {
        noise: f64,
        allowed: f64,
        target: f64,
    },
    /// The last corrections of a strict orbit stop getting smaller at `size`,
    /// above `target`. `size` is the root mean square of the last
    /// `corrections`. The error of the forces moves the orbit by that much
    /// along the softest direction of its Jacobian.
    OrbitFloor {
        size: f64,
        target: f64,
        corrections: usize,
    },
    /// A kink-tail reactant is not a minimum.
    ///
    /// `eigenvalue` is a curvature of `M^{-1/2} H M^{-1/2}` that is not
    /// strictly above `cutoff`. Modes removed for the declared external
    /// motion are outside this spectrum. A vibrational Cartesian gradient
    /// still above its tolerance is [`SiError::OptimizerNotConverged`].
    UnstableReactant {
        eigenvalue: f64,
        cutoff: f64,
    },
    /// Cached curvature columns did not reproduce a fresh product.
    ///
    /// `gap` is the distance between the linear combination of the stored
    /// columns and one fresh product of a mixed direction. `allowance` is
    /// the outward roundoff model for that comparison. The sector cache
    /// refuses instead of serving the columns.
    InconsistentCurvature {
        gap: f64,
        allowance: f64,
    },
    /// A curvature cache used up a caller-set budget.
    Budget(BudgetRefusal),
    /// A positive projected-column defect has no priced image on `route`.
    ///
    /// The Fairgrieve–Jepson determinant is a Schur factor of the Wronskian.
    /// The defect is a bound on the Wronskian. Omitting it would shrink the
    /// sector bar, so that route is refused while the defect is positive.
    UnpricedColumnRoundoff {
        route: &'static str,
    },
    /// The real-line Kemble integrator refused its family or its result.
    #[cfg(feature = "thimble")]
    Thimble(ThimbleRefusal),
    /// A Chebyshev or MPFR certificate refused its input or its result.
    Uncertified(Uncertified),
}

/// A curvature-cache budget was exhausted.
///
/// These are refusals, not silent fallbacks. A column build that keeps
/// changing generation does not return a product from a mixture of fits. A
/// projected column whose payload does not fit in the byte budget is not
/// stored and is not served as an unbounded cache.
#[derive(Debug, Clone, PartialEq)]
pub enum BudgetRefusal {
    /// One column build restarted after a generation change more times than its limit.
    GenerationRestarts { restarts: u64, limit: u32 },
    /// `dim² · size_of::<f64>()` does not fit in `budget`.
    ///
    /// `bytes` is `None` when that product overflowed `usize`.
    ColumnPayload { bytes: Option<usize>, budget: usize },
}

/// A numeric gate that refuses instead of treating a non-finite value as zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumericRefusal {
    /// A residual or a curvature scale was not finite.
    NonFiniteResidual,
    /// A field of a stored successful rate was NaN or infinite.
    NonFiniteStoredRate,
    /// The cold-rate error bar is not finite or is above the certification bar.
    UncertifiedRate,
}

/// A checkpoint that does not belong to the caller or the resume call, or
/// whose counts do not fit the bytes that remain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointRefusal {
    /// The caller-supplied model digest differs.
    Model,
    /// Masses, saddle, energy, frame flags, or cold options differ.
    System,
    /// A count read from the file overflows, or its elements do not fit in
    /// the bytes still unread.
    Corrupt,
}

/// Why the one-dimensional next-order correction stopped.
///
/// The fluctuation diagrams are contracted for a single Cartesian
/// coordinate. A longer geometry is refused here rather than being passed
/// to a molecular rate.
#[derive(Debug, Clone, PartialEq)]
pub enum NextOrderRefusal {
    /// `found` is the number of coordinates that were supplied.
    Dimension { found: usize },
    /// The pinned fluctuation operator still has `count` non-positive modes.
    /// `lowest` is the smallest of those eigenvalues.
    NegativeMode { count: usize, lowest: f64 },
}

/// Why the perturbatively corrected ring-polymer instanton was not formed.
#[derive(Debug, Clone)]
pub enum RpiPcRefusal {
    /// The orbit must cross the dividing plane exactly twice.
    SurfaceCrossings {
        found: usize,
    },
    /// Each half-trajectory needs at least two segments.
    SegmentTooShort {
        beads_a: usize,
        beads_b: usize,
    },
    /// The bead gradient stopped decreasing outside its arithmetic allowance.
    NonstationaryBeads {
        residual: f64,
        allowance: f64,
    },
    /// `∂S/∂τ` stopped decreasing outside its arithmetic allowance.
    NonstationaryTime {
        derivative: f64,
        allowance: f64,
    },
    /// The supplied saddle has a gradient above the rounding of its position.
    NonstationarySaddle {
        residual: f64,
        allowance: f64,
    },
    /// The reactant bead Hessian is not positive definite.
    NotMinimum {
        stage: Cow<'static, str>,
        info: i32,
    },
    /// The fixed-time bead Hessian is singular to working precision.
    Singular {
        stage: Cow<'static, str>,
        smallest: f64,
        largest: f64,
    },
    /// `-Φ` must be positive on an instanton crossing the plane twice.
    FluxSign {
        phi: f64,
    },
    /// `d²S/dτ²` is not resolved above its rounding bound, or the
    /// (beads, τ) Hessian does not have exactly one negative mode.
    TimeCurvature {
        second: f64,
        bound: f64,
        negative_modes: usize,
    },
    /// The surface returned no cubic or quartic directional jet.
    MissingJet,
    /// Free translation is exact only for a one-dimensional reactant.
    UnsupportedReactant {
        dimensions: usize,
    },
    /// The last three bead rungs do not contract as `1/N²`.
    LadderUnconverged {
        beads: usize,
        lead_ratio: f64,
        gamma_ratio: f64,
    },
    /// The ladder contracts but an extrapolation bar exceeds the target.
    LadderBar {
        beads: usize,
        lead_bar: f64,
        gamma_bar: f64,
        target: f64,
    },
    /// The dense budget ran out before four usable rungs.
    LadderBudget {
        beads: usize,
        max_dense: usize,
        rungs: usize,
    },
    NonFinite {
        stage: Cow<'static, str>,
    },
}

impl fmt::Display for RpiPcRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RpiPcRefusal::SurfaceCrossings { found } => {
                write!(f, "rpipc_refusal:surface_crossings:found={found}")
            }
            RpiPcRefusal::SegmentTooShort { beads_a, beads_b } => {
                write!(f, "rpipc_refusal:segment_too_short:a={beads_a}:b={beads_b}")
            }
            RpiPcRefusal::NonstationaryBeads { residual, allowance } => write!(
                f,
                "rpipc_refusal:nonstationary_beads:residual={residual:.8e}:allowance={allowance:.8e}"
            ),
            RpiPcRefusal::NonstationaryTime { derivative, allowance } => write!(
                f,
                "rpipc_refusal:nonstationary_time:derivative={derivative:.8e}:allowance={allowance:.8e}"
            ),
            RpiPcRefusal::NonstationarySaddle { residual, allowance } => write!(
                f,
                "rpipc_refusal:nonstationary_saddle:residual={residual:.8e}:allowance={allowance:.8e}"
            ),
            RpiPcRefusal::NotMinimum { stage, info } => {
                write!(f, "rpipc_refusal:not_minimum:stage={stage}:info={info}")
            }
            RpiPcRefusal::Singular { stage, smallest, largest } => write!(
                f,
                "rpipc_refusal:singular:stage={stage}:smallest={smallest:.8e}:largest={largest:.8e}"
            ),
            RpiPcRefusal::FluxSign { phi } => write!(f, "rpipc_refusal:flux_sign:phi={phi:.8e}"),
            RpiPcRefusal::TimeCurvature { second, bound, negative_modes } => write!(
                f,
                "rpipc_refusal:time_curvature:second={second:.8e}:bound={bound:.8e}:negative_modes={negative_modes}"
            ),
            RpiPcRefusal::MissingJet => f.write_str("rpipc_refusal:missing_jet"),
            RpiPcRefusal::UnsupportedReactant { dimensions } => {
                write!(f, "rpipc_refusal:unsupported_reactant:dimensions={dimensions}")
            }
            RpiPcRefusal::LadderUnconverged { beads, lead_ratio, gamma_ratio } => write!(
                f,
                "rpipc_refusal:ladder_unconverged:beads={beads}:lead_ratio={lead_ratio:.3e}:gamma_ratio={gamma_ratio:.3e}"
            ),
            RpiPcRefusal::LadderBar { beads, lead_bar, gamma_bar, target } => write!(
                f,
                "rpipc_refusal:ladder_bar:beads={beads}:lead_bar={lead_bar:.3e}:gamma_bar={gamma_bar:.3e}:target={target:.3e}"
            ),
            RpiPcRefusal::LadderBudget { beads, max_dense, rungs } => write!(
                f,
                "rpipc_refusal:ladder_budget:beads={beads}:max_dense={max_dense}:rungs={rungs}"
            ),
            RpiPcRefusal::NonFinite { stage } => write!(f, "rpipc_refusal:non_finite:stage={stage}"),
        }
    }
}

/// In the refusal of a rate whose bar is too wide.
pub(crate) const ABOVE_THE_BAR: &str = "exceeds certification bar";

impl SiError {
    /// Whether the table of a determinant has no series in the time step. The
    /// cause then lies in the curvature along the orbit. Noise of the products
    /// that is measured has a refusal of its own and is no such cause.
    pub(crate) fn has_no_series(&self) -> bool {
        matches!(
            self,
            Self::Sector(
                SectorRefusal::Stalled { .. }
                    | SectorRefusal::UnboundedGap { .. }
                    | SectorRefusal::LevelLimit { .. }
                    | SectorRefusal::CurvatureUnresolved { .. }
            )
        )
    }

    /// Whether a rate was refused because its bar is above the largest one.
    pub(crate) fn is_above_the_bar(&self) -> bool {
        matches!(self, Self::Runtime(reason) if reason.contains(ABOVE_THE_BAR))
    }

    /// Whether a shorter first step can give the determinant that was refused.
    /// Noise of the products weighs more at every level that a table needs, and a
    /// curvature that the coarse levels miss passes for noise. The refusal of a
    /// curvature between the nodes comes after a shorter step already.
    pub(crate) fn may_come_from_the_step(&self) -> bool {
        matches!(
            self,
            Self::Sector(
                SectorRefusal::Stalled { .. }
                    | SectorRefusal::UnboundedGap { .. }
                    | SectorRefusal::ProductNoise { .. }
            )
        )
    }

    /// Whether a determinant was refused for noise of its products.
    pub(crate) fn is_product_noise(&self) -> bool {
        matches!(self, Self::Sector(SectorRefusal::ProductNoise { .. }))
    }

    /// Whether a tighter orbit is refused for the same cause. It has the same
    /// curvature, the same forces and the same products.
    pub(crate) fn stays_on_a_tighter_orbit(&self) -> bool {
        self.has_no_series()
            || self.is_product_noise()
            || matches!(self, Self::ForceNoise { .. } | Self::OrbitFloor { .. })
    }

    /// Whether noise of the forces can end a calculation this way.
    pub(crate) fn can_be_noise(&self) -> bool {
        matches!(
            self,
            Self::ColdContinuation(ContinuationFailure::StepBelowBranchResolution { .. })
                | Self::Continuation(_)
                | Self::ForceNoise { .. }
                | Self::OrbitFloor { .. }
                | Self::Sector(SectorRefusal::ProductNoise { .. })
        )
    }

    pub fn value(msg: impl Into<String>) -> Self {
        SiError::Value(msg.into())
    }
    pub fn runtime(msg: impl Into<String>) -> Self {
        SiError::Runtime(msg.into())
    }
    pub fn degenerate() -> Self {
        SiError::Degenerate
    }
    pub fn continuation(msg: impl Into<String>) -> Self {
        SiError::Continuation(msg.into())
    }
    pub fn coarse(msg: impl Into<String>) -> Self {
        SiError::Coarse(msg.into())
    }
    pub fn resumed(msg: impl Into<String>) -> Self {
        SiError::Resumed(msg.into())
    }
    pub fn spectral_exclusion(msg: impl Into<String>) -> Self {
        SiError::SpectralExclusion(msg.into())
    }
    pub fn optimizer_not_converged(grad_norm: f64, gtol: f64) -> Self {
        SiError::OptimizerNotConverged { grad_norm, gtol }
    }
    pub fn orbit_search(residual: f64, steps: usize) -> Self {
        SiError::OrbitSearch { residual, steps }
    }
    pub fn next_order(refusal: NextOrderRefusal) -> Self {
        SiError::NextOrder(refusal)
    }
    pub fn index(expected: usize, found: usize) -> Self {
        SiError::Index {
            expected,
            found,
            flow: None,
            projected_hvps: None,
            flow_hvps: None,
        }
    }
    pub fn unresolved_morse(
        certified_negative: usize,
        unresolved: usize,
        tolerance: f64,
        smallest_abs: f64,
    ) -> Self {
        SiError::UnresolvedMorse {
            certified_negative,
            unresolved,
            tolerance,
            smallest_abs,
        }
    }
    pub fn zero_modes(expected: usize, found: usize) -> Self {
        SiError::ZeroModes { expected, found }
    }
    pub fn gamma2(refusal: Gamma2Refusal) -> Self {
        SiError::Gamma2(refusal)
    }
    pub fn dtn(refusal: DtnRefusal) -> Self {
        SiError::Dtn(refusal)
    }
    pub fn coupled(refusal: CoupledRefusal) -> Self {
        SiError::Coupled(refusal)
    }
    pub fn morse_index(refusal: MorseIndexRefusal) -> Self {
        SiError::MorseIndex(refusal)
    }
    pub fn golden(refusal: GoldenRefusal) -> Self {
        SiError::Golden(refusal)
    }
    pub fn path_curvature(refusal: PathCurvatureRefusal) -> Self {
        SiError::PathCurvature(refusal)
    }
    pub fn prefactor(refusal: PrefactorRefusal) -> Self {
        SiError::Prefactor(refusal)
    }
    pub fn sector(refusal: SectorRefusal) -> Self {
        SiError::Sector(refusal)
    }
    pub fn morse_border(negative: usize, border: usize) -> Self {
        SiError::MorseBorder { negative, border }
    }
    pub fn symmetry(refusal: SymmetryRefusal) -> Self {
        SiError::Symmetry(refusal)
    }
    pub fn nodal(refusal: NodalRefusal) -> Self {
        SiError::Nodal(refusal)
    }
    pub fn numeric(refusal: NumericRefusal) -> Self {
        SiError::Numeric(refusal)
    }
    pub fn checkpoint(refusal: CheckpointRefusal) -> Self {
        SiError::Checkpoint(refusal)
    }
    pub fn cold_continuation(failure: ContinuationFailure) -> Self {
        SiError::ColdContinuation(failure)
    }
    pub fn two_loop(refusal: TwoLoopRefusal) -> Self {
        SiError::TwoLoop(refusal)
    }
    pub fn acc1x(refusal: Acc1xRefusal) -> Self {
        SiError::Acc1x(refusal)
    }
    pub fn fd_jet(refusal: FdJetRefusal) -> Self {
        SiError::FdJet(refusal)
    }
    pub fn preconditioner(refusal: PreconditionerRefusal) -> Self {
        SiError::Preconditioner(refusal)
    }
    pub fn shape(refusal: ShapeRefusal) -> Self {
        SiError::Shape(refusal)
    }
    pub fn krylov(refusal: KrylovRefusal) -> Self {
        SiError::Krylov(refusal)
    }
    pub fn unresolved_spectrum(what: impl Into<Cow<'static, str>>, gap: f64, radius: f64) -> Self {
        SiError::UnresolvedSpectrum {
            what: what.into(),
            gap,
            radius,
        }
    }
    pub fn grid_ceiling(requested: usize, ceiling: usize) -> Self {
        SiError::GridCeiling { requested, ceiling }
    }
    pub fn cosine_gate(shift: f64, target: f64, doublings: usize, bar: f64) -> Self {
        SiError::CosineGate {
            shift,
            target,
            doublings,
            bar,
        }
    }
    pub fn kink_tail(overlap: f64, runner_up: f64, eigenvalue: f64) -> Self {
        SiError::KinkTail {
            overlap,
            runner_up,
            eigenvalue,
        }
    }
    pub fn cosine_limit(count: usize) -> Self {
        SiError::CosineLimit { count }
    }
    pub fn unstable_reactant(eigenvalue: f64, cutoff: f64) -> Self {
        SiError::UnstableReactant { eigenvalue, cutoff }
    }
    pub fn budget(refusal: BudgetRefusal) -> Self {
        SiError::Budget(refusal)
    }
    #[cfg(feature = "thimble")]
    pub fn thimble(refusal: ThimbleRefusal) -> Self {
        SiError::Thimble(refusal)
    }
    pub fn uncertified(refusal: Uncertified) -> Self {
        SiError::Uncertified(refusal)
    }
}

impl fmt::Display for MorseIndexRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MorseIndexRefusal::MissingProductEnclosure => {
                write!(f, "morse_index_refusal:missing_product_enclosure")
            }
            MorseIndexRefusal::InvalidPotentialScale { value } => {
                write!(f, "morse_index_refusal:invalid_potential_scale:value={value}")
            }
            MorseIndexRefusal::NonFiniteCoefficient { index } => {
                write!(f, "morse_index_refusal:nonfinite_coefficient:index={index}")
            }
            MorseIndexRefusal::InvalidMass { index, value } => {
                write!(f, "morse_index_refusal:invalid_mass:index={index}:value={value}")
            }
            MorseIndexRefusal::EmptyBasis => write!(f, "morse_index_refusal:empty_basis"),
            MorseIndexRefusal::BasisCount { expected, actual } => write!(
                f,
                "morse_index_refusal:basis_count:expected={expected}:actual={actual}"
            ),
            MorseIndexRefusal::BasisDimension {
                vector,
                expected,
                actual,
            } => write!(
                f,
                "morse_index_refusal:basis_dimension:vector={vector}:expected={expected}:actual={actual}"
            ),
            MorseIndexRefusal::NonFiniteBasis { vector, component } => write!(
                f,
                "morse_index_refusal:nonfinite_basis:vector={vector}:component={component}"
            ),
            MorseIndexRefusal::SingularBasis { defect } => {
                write!(f, "morse_index_refusal:singular_basis:defect={defect:.8e}")
            }
            MorseIndexRefusal::ProductDimension {
                product,
                expected,
                actual,
            } => write!(
                f,
                "morse_index_refusal:product_dimension:product={product}:expected={expected}:actual={actual}"
            ),
            MorseIndexRefusal::NonFiniteProduct { product, component } => write!(
                f,
                "morse_index_refusal:nonfinite_product:product={product}:component={component}"
            ),
            MorseIndexRefusal::InconsistentSymmetry { row, column } => write!(
                f,
                "morse_index_refusal:inconsistent_symmetry:row={row}:column={column}"
            ),
            MorseIndexRefusal::NonFiniteArithmetic { stage } => {
                write!(f, "morse_index_refusal:nonfinite_arithmetic:stage={stage:?}")
            }
            MorseIndexRefusal::Unresolved {
                certified_negative,
                certified_positive,
                unresolved,
                radius,
                dimension,
            } => write!(
                f,
                "morse_index_refusal:unresolved:certified_negative={certified_negative}:certified_positive={certified_positive}:unresolved={unresolved}:radius={radius:.8e}:dimension={dimension}"
            ),
        }
    }
}

/// The block of the Dirichlet-to-Neumann reduction a refusal names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DtnStage {
    /// The bubble block of one spectral element.
    Bubble,
    /// A vertex pivot of an inward panel sweep.
    Pivot,
    /// The Dirichlet matching block off its zero modes.
    DirichletComplement,
    /// The Neumann matching block off its zero modes and the kink.
    NeumannComplement,
    /// The gauged Neumann Schur complement on the kink. Its value and margin
    /// are relative to the larger panel's contribution.
    GaugedSchur,
    /// The norm or the Gram matrix of a sector's zero modes.
    ZeroModeNorm,
}

/// A spectral-element Dirichlet-to-Neumann fluctuation step that could not
/// return a determinant or a Morse index.
#[derive(Debug, Clone, PartialEq)]
pub enum DtnRefusal {
    /// An eigenvalue the inertia count needs lies inside its roundoff margin.
    InertiaUnresolved {
        stage: DtnStage,
        value: f64,
        margin: f64,
    },
    /// The Morse count differs between two interface nodes or two degrees.
    InertiaDisagrees { first: usize, second: usize },
    /// `ψ·ψ'` has no sign change around the kink, so the gauge cannot be centred.
    GaugeUnbracketed { lower: f64, upper: f64 },
    /// Degree refinement stopped before the determinant reached `tol`. `gap`
    /// is the last change of the logarithms of the factors of both sector
    /// determinants, added without their signs, and `drift` that of their
    /// product between the matching vertices; `tol` is for the logarithm of the
    /// ratio, half of it.
    NotConverged {
        levels: usize,
        gap: f64,
        drift: f64,
        tol: f64,
    },
    /// A panel cannot hold the gauge window, or the matching time is not
    /// inside `(0, β/2)`.
    Mesh { tau_star: f64, half: f64 },
    /// Strict certification was requested; the panel determinant's error is
    /// an estimate, not an enclosure.
    StrictCertification,
    /// A quarter reflection, a non-default shooting integrator, the chirp
    /// log-domain determinant, or the half-period Jacobi flow gate was
    /// requested. Those controls belong to the shooting route and the panels
    /// read none of them.
    ShootingControls,
    /// The uniform-seed refinement entries evaluate the shooting determinant
    /// only.
    UniformSeed,
    /// The Jacobi period-transfer entries evaluate the shooting determinant
    /// at the orbit's own `β` only.
    JacobiCurve,
    /// The zero modes span every propagated direction, as on a
    /// one-dimensional barrier, so no block remains to reduce; the shooting
    /// route evaluates that sector.
    ZeroModesFillSector,
    /// The curvature is off by `dirichlet` along the kink and by `neumann` along
    /// the rotations, as read off what these zero modes leave of their equation,
    /// and a higher degree does not change that: the path is no orbit of the
    /// surface. The error `remainder` this stands for exceeds `tol`.
    ZeroModeResidual {
        dirichlet: f64,
        neumann: f64,
        remainder: f64,
        tol: f64,
    },
    /// The bound of the accumulated roundoff exceeds `tol`.
    Roundoff { bound: f64, tol: f64 },
    /// The curvature varies between the nodes of the highest degree: a kink or
    /// a jump inside an element, or noise. The error `remainder` that this can
    /// make exceeds `tol`.
    CurvatureUnresolved { remainder: f64, tol: f64 },
}

impl fmt::Display for DtnRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DtnRefusal::InertiaUnresolved { stage, value, margin } => write!(
                f,
                "dtn_refusal:inertia_unresolved:stage={stage:?}:value={value:.8e}:margin={margin:.8e}"
            ),
            DtnRefusal::InertiaDisagrees { first, second } => write!(
                f,
                "dtn_refusal:inertia_disagrees:first={first}:second={second}"
            ),
            DtnRefusal::GaugeUnbracketed { lower, upper } => write!(
                f,
                "dtn_refusal:gauge_unbracketed:lower={lower:.8e}:upper={upper:.8e}"
            ),
            DtnRefusal::NotConverged { levels, gap, drift, tol } => write!(
                f,
                "dtn_refusal:not_converged:levels={levels}:gap={gap:.8e}:drift={drift:.8e}:tol={tol:.8e}"
            ),
            DtnRefusal::Mesh { tau_star, half } => write!(
                f,
                "dtn_refusal:mesh:tau_star={tau_star:.8e}:half={half:.8e}"
            ),
            DtnRefusal::StrictCertification => write!(f, "dtn_refusal:strict_certification"),
            DtnRefusal::ShootingControls => write!(f, "dtn_refusal:shooting_controls"),
            DtnRefusal::UniformSeed => write!(f, "dtn_refusal:uniform_seed"),
            DtnRefusal::JacobiCurve => write!(f, "dtn_refusal:jacobi_curve"),
            DtnRefusal::ZeroModesFillSector => write!(f, "dtn_refusal:zero_modes_fill_sector"),
            DtnRefusal::ZeroModeResidual { dirichlet, neumann, remainder, tol } => write!(
                f,
                "dtn_refusal:zero_mode_residual:dirichlet={dirichlet:.8e}:neumann={neumann:.8e}:remainder={remainder:.8e}:tol={tol:.8e}"
            ),
            DtnRefusal::Roundoff { bound, tol } => {
                write!(f, "dtn_refusal:roundoff:bound={bound:.8e}:tol={tol:.8e}")
            }
            DtnRefusal::CurvatureUnresolved { remainder, tol } => write!(
                f,
                "dtn_refusal:curvature_unresolved:remainder={remainder:.8e}:tol={tol:.8e}"
            ),
        }
    }
}

impl fmt::Display for CoupledRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoupledRefusal::UnresolvedMorseIndex {
                certified_negative,
                certified_positive,
                unresolved,
                lowest_ritz,
                lowest_radius,
                residual,
                roundoff,
                krylov_rank,
                dimension,
                operator_scale,
            } => write!(
                f,
                "coupled_refusal:unresolved_morse_index:certified_negative={certified_negative}:certified_positive={certified_positive}:unresolved={unresolved}:lowest_ritz={lowest_ritz:.8e}:lowest_radius={lowest_radius:.8e}:residual={residual:.8e}:roundoff={roundoff:.8e}:krylov_rank={krylov_rank}:dimension={dimension}:operator_scale={operator_scale:.8e}"
            ),
            CoupledRefusal::UncertifiedRateBar { bar, required } => write!(
                f,
                "coupled_refusal:uncertified_rate_bar:bar={bar:.8e}:required={required:.8e}"
            ),
        }
    }
}

impl fmt::Display for ContinuationFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContinuationFailure::StepBelowBranchResolution {
                step,
                beta,
                cosines,
            } => write!(
                f,
                "continuation_failure:step_below_branch_resolution:step={step:.8e}:beta={beta:.8e}:cosines={cosines}: \
                 the search for the orbit stopped short of this temperature, because its steps became \
                 shorter than the accuracy of the orbits that it goes through"
            ),
            ContinuationFailure::AtRestAgain { beta } => write!(
                f,
                "continuation_failure:at_rest_again:beta={beta:.8e}: the orbits that start at the saddle shrink to a point again before they reach this temperature, so none of them belongs to it"
            ),
            ContinuationFailure::TooManySteps { steps, beta } => write!(
                f,
                "continuation_failure:too_many_steps:steps={steps}:beta={beta:.8e}: the orbits that start at the saddle did not reach this temperature"
            ),
        }
    }
}

impl fmt::Display for Gamma2Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Gamma2Refusal::UnsupportedRigidDimension { dimensions } => write!(
                f,
                "gamma2_refusal:unsupported_rigid_dimension:dimensions={dimensions}"
            ),
            Gamma2Refusal::InsufficientRefinement { stage } => {
                write!(f, "gamma2_refusal:{stage}_insufficient_refinement")
            }
            Gamma2Refusal::NumericalEnclosure { stage } => {
                write!(f, "gamma2_refusal:{stage}_enclosure_failed")
            }
            Gamma2Refusal::MissingDirectionalDerivatives { order } => {
                write!(f, "gamma2_refusal:missing_directional_derivative:order={order}")
            }
            Gamma2Refusal::CompleteRitzGap {
                rank,
                products,
                gap,
                uncertainty,
            } => write!(
                f,
                "gamma2_refusal:complete_ritz_gap:rank={rank}:products={products}:gap={gap:.8e}:uncertainty={uncertainty:.8e}"
            ),
            Gamma2Refusal::SpectralTail {
                rank,
                ambient,
                products,
                gap,
                residual,
                complement_lower,
            } => write!(
                f,
                "gamma2_refusal:spectral_tail:rank={rank}/{ambient}:products={products}:gap={gap:.8e}:residual={residual:.8e}:complement_lower={complement_lower:.8e}"
            ),
            Gamma2Refusal::SpectralTailNotCoercive {
                rank,
                ambient,
                products,
                gap,
                residual,
                potential_upper,
            } => write!(
                f,
                "gamma2_refusal:spectral_tail_not_coercive:rank={rank}/{ambient}:products={products}:gap={gap:.8e}:residual={residual:.8e}:potential_upper={potential_upper:.8e}"
            ),
            Gamma2Refusal::ApproximateCollectiveMode {
                generator,
                residual,
                allowance,
            } => {
                let name = match generator {
                    CollectiveGenerator::TimeTranslation => "time_translation".to_string(),
                    CollectiveGenerator::RigidBody { index } => {
                        format!("rigid_body_{index}")
                    }
                };
                write!(
                    f,
                    "gamma2_refusal:approximate_collective_mode:generator={name}:residual={residual:.8e}:allowance={allowance:.8e}"
                )
            }
            Gamma2Refusal::ExactRigidCollectiveMode { index } => write!(
                f,
                "gamma2_refusal:exact_rigid_collective_mode:index={index}"
            ),
            Gamma2Refusal::NonstationaryAction {
                residual,
                allowance,
            } => write!(
                f,
                "gamma2_refusal:nonstationary_action:residual={residual:.8e}:allowance={allowance:.8e}"
            ),
            Gamma2Refusal::ReactantOptimization {
                gradient,
                tolerance,
            } => write!(
                f,
                "gamma2_refusal:reactant_optimization:gradient={gradient:.8e}:tolerance={tolerance:.8e}"
            ),
            Gamma2Refusal::ReactantOptimizer => {
                f.write_str("gamma2_refusal:reactant_optimizer_failed")
            }
            Gamma2Refusal::ReactantNotMinimum { curvature_upper } => write!(
                f,
                "gamma2_refusal:reactant_not_minimum:curvature_upper={curvature_upper:.8e}"
            ),
            Gamma2Refusal::RatePathNonConverged { detail } => {
                write!(f, "gamma2_refusal:rate_path_nonconverged:{detail}")
            }
            Gamma2Refusal::LinearSolve { stage, residual } => write!(
                f,
                "gamma2_refusal:{stage}_linear_solve:residual={residual:.8e}"
            ),
            Gamma2Refusal::NonConverged {
                stage,
                error,
                tolerance,
            } => write!(
                f,
                "gamma2_refusal:{stage}_not_converged:error={error:.8e}:tolerance={tolerance:.8e}"
            ),
            Gamma2Refusal::AsymptoticRate { stage } => {
                write!(f, "gamma2_refusal:{stage}_rate_not_established")
            }
            Gamma2Refusal::ExpansionParameter { value } => write!(
                f,
                "gamma2_refusal:expansion_parameter_outside_log_series:value={value:.8e}"
            ),
        }
    }
}

impl fmt::Display for SectorRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SectorRefusal::NonFiniteGap { level } => {
                write!(f, "sector_refusal:non_finite_gap:level={level}")
            }
            SectorRefusal::UnboundedGap { level, gap, floor } => write!(
                f,
                "sector_refusal:unbounded_gap:level={level}:gap={gap:.6e}:floor={floor:.6e}"
            ),
            SectorRefusal::Stalled {
                level,
                gap,
                previous,
                roundoff,
                tol,
            } => write!(
                f,
                "{DETERMINANT_STALLED}level={level}:gap={gap:.6e}:previous={previous:.6e}:roundoff={}:tol={tol:.6e}: the determinant does not converge with the time step. A corner in the curvature along the orbit can do that, and noise of the forces can hide one from the search",
                fmt_optional_tolerance(*roundoff)
            ),
            SectorRefusal::FormsApart {
                apart,
                removed,
                expanded,
            } => write!(
                f,
                "sector_refusal:forms_apart:apart={apart:.6e}:removed={removed:.6e}:expanded={expanded:.6e}: two forms of the kink-removed determinant are further apart than their error bars allow"
            ),
            SectorRefusal::CurvatureUnresolved { level, defect, tol } => write!(
                f,
                "sector_refusal:curvature_unresolved:level={level}:defect={defect:.6e}:tol={tol:.6e}"
            ),
            SectorRefusal::ProductNoise { level, bar, limit } => write!(
                f,
                "{PRODUCT_NOISE}level={level}:bar={bar:.6e}:limit={limit:.6e}: the noise of the forces in the Hessian-vector products leaves ln kappa uncertain by up to {bar:.1e}"
            ),
            SectorRefusal::LevelLimit { level, gap, tol } => write!(
                f,
                "sector_refusal:level_limit:level={level}:gap={gap:.6e}:tol={tol:.6e}"
            ),
            SectorRefusal::Uncertified { injected, lower } => write!(
                f,
                "sector_refusal:uncertified:injected={injected:.6e}:lower={lower:.6e}"
            ),
        }
    }
}

impl fmt::Display for GoldenRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GoldenRefusal::HoppingPoint {
                residual,
                tolerance,
                iterations,
            } => write!(
                f,
                "golden_rule_refusal:hopping_point:residual={residual:.8e}:tolerance={tolerance:.8e}:iterations={iterations}"
            ),
            GoldenRefusal::StationaryTau {
                residual,
                tolerance,
                iterations,
            } => write!(
                f,
                "golden_rule_refusal:stationary_tau:residual={residual:.8e}:tolerance={tolerance:.8e}:iterations={iterations}"
            ),
            GoldenRefusal::MissingPanel => f.write_str("golden_rule_refusal:missing_panel"),
            GoldenRefusal::QuadratureBelowNyquist { required, found } => write!(
                f,
                "golden_rule_refusal:quadrature_below_nyquist:required={required}:found={found}"
            ),
            GoldenRefusal::SeedLength { expected, found } => write!(
                f,
                "golden_rule_refusal:seed_length:expected={expected}:found={found}"
            ),
            GoldenRefusal::NewtonTolerance => {
                f.write_str("golden_rule_refusal:newton_tolerance")
            }
            GoldenRefusal::NonFiniteOrbit => f.write_str("golden_rule_refusal:non_finite_orbit"),
            GoldenRefusal::NonMaximumCurvature { curvature } => {
                write!(f, "golden_rule_refusal:non_maximum_curvature:curvature={curvature:.8e}")
            }
            GoldenRefusal::OrbitIndex { even, odd } => {
                write!(f, "golden_rule_refusal:orbit_index:even={even}:odd={odd}")
            }
            GoldenRefusal::CoarsePath {
                error,
                curvature_change,
            } => write!(
                f,
                "golden_rule_refusal:coarse_path:error={error:.3e}:curvature_change={curvature_change:.3e}"
            ),
            GoldenRefusal::DegenerateSplit { tau, period } => write!(
                f,
                "golden_rule_refusal:degenerate_split:tau={tau:.8e}:period={period:.8e}"
            ),
            GoldenRefusal::ActionChange {
                change,
                tolerance,
                iterations,
            } => write!(
                f,
                "golden_rule_refusal:action_change:change={change:.8e}:tolerance={tolerance:.8e}:iterations={iterations}"
            ),
            GoldenRefusal::MonodromyStalled { level } => {
                write!(f, "golden_rule_refusal:monodromy_stalled:level={level}")
            }
            GoldenRefusal::ModeTail => f.write_str("golden_rule_refusal:mode_tail"),
            GoldenRefusal::VanishingCoupling => {
                f.write_str("golden_rule_refusal:vanishing_coupling")
            }
            GoldenRefusal::TailUnverified => f.write_str("golden_rule_refusal:tail_unverified"),
            GoldenRefusal::ManyAtomUncertified => {
                f.write_str("golden_rule_refusal:many_atom_uncertified")
            }
        }
    }
}

impl fmt::Display for PathCurvatureRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let levels = match self {
            PathCurvatureRefusal::NotConverged { levels, tolerance } => {
                write!(
                    f,
                    "golden_rule_refusal:path_curvature_not_converged:tolerance={tolerance:.8e}"
                )?;
                levels
            }
            PathCurvatureRefusal::GradientGap {
                levels,
                largest,
                tolerance,
            } => {
                write!(
                    f,
                    "golden_rule_refusal:path_gradient_gap:largest={largest:.8e}:tolerance={tolerance:.8e}"
                )?;
                levels
            }
        };
        for level in levels {
            write!(f, ":order={}:hessians={}", level.order, level.hessians)?;
            match level.log_rate {
                Some(log_rate) => write!(f, ":ln_k={log_rate:.8e}")?,
                None => f.write_str(":ln_k=none")?,
            }
            write!(f, ":gradient_gap={:.8e}", level.gradient_gap)?;
        }
        Ok(())
    }
}

fn fmt_optional_tolerance(value: Option<f64>) -> String {
    match value {
        Some(tolerance) => format!("{tolerance:.8e}"),
        None => String::from("absent"),
    }
}

impl fmt::Display for PrefactorRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrefactorRefusal::InvalidInput { detail } => {
                write!(f, "prefactor_refusal:invalid_input:{detail}")
            }
            PrefactorRefusal::InsufficientMeshes { found, required } => write!(
                f,
                "prefactor_refusal:insufficient_meshes:found={found}:required={required}"
            ),
            PrefactorRefusal::NonRefiningMesh {
                rung,
                previous_spacing,
                current_spacing,
            } => write!(
                f,
                "prefactor_refusal:non_refining_mesh:rung={rung}:previous_spacing={previous_spacing:.8e}:current_spacing={current_spacing:.8e}"
            ),
            PrefactorRefusal::NonFiniteSample { rung, nodes } => write!(
                f,
                "prefactor_refusal:non_finite_sample:rung={rung}:nodes={nodes}"
            ),
            PrefactorRefusal::ExcessiveTailFraction {
                rung,
                nodes,
                tail_shift,
                result_scale,
                tail_fraction,
                max_fraction,
            } => write!(
                f,
                "prefactor_refusal:excessive_tail_fraction:rung={rung}:nodes={nodes}:tail_shift={tail_shift:.8e}:result_scale={result_scale:.8e}:tail_fraction={tail_fraction:.8e}:max_fraction={max_fraction:.8e}"
            ),
            PrefactorRefusal::NonMonotoneSequence {
                rung,
                previous_delta,
                current_delta,
                roundoff_floor,
            } => write!(
                f,
                "prefactor_refusal:non_monotone_sequence:rung={rung}:previous_delta={previous_delta:.8e}:current_delta={current_delta:.8e}:roundoff_floor={roundoff_floor:.8e}"
            ),
            PrefactorRefusal::PreasymptoticOrder {
                previous_order,
                current_order,
                theoretical_order,
                previous_tolerance,
                current_tolerance,
            } => write!(
                f,
                "prefactor_refusal:preasymptotic_order:previous={previous_order:?}:current={current_order:?}:theoretical={theoretical_order:.8e}:previous_tolerance={}:current_tolerance={}",
                fmt_optional_tolerance(*previous_tolerance),
                fmt_optional_tolerance(*current_tolerance),
            ),
            PrefactorRefusal::NegativeTurningCurvature { eigenvalue } => write!(
                f,
                "prefactor_refusal:negative_turning_curvature:eigenvalue={eigenvalue:.8e}"
            ),
            PrefactorRefusal::ExcessiveMicroSteps { sub_steps, limit } => write!(
                f,
                "prefactor_refusal:excessive_micro_steps:sub_steps={sub_steps}:limit={limit}"
            ),
            PrefactorRefusal::NotConverged {
                finest_nodes,
                estimated_error,
                tolerance,
            } => write!(
                f,
                "prefactor_refusal:not_converged:finest_nodes={finest_nodes}:estimated_error={estimated_error:.8e}:tolerance={tolerance:.8e}"
            ),
            PrefactorRefusal::LostNegativeMode {
                rung,
                nodes,
                expected,
                found,
            } => write!(
                f,
                "prefactor_refusal:lost_negative_mode:rung={rung}:nodes={nodes}:expected={expected}:found={found}"
            ),
            PrefactorRefusal::InconclusiveMorseParity {
                certified_negative,
                unresolved,
                parity,
            } => write!(
                f,
                "prefactor_refusal:inconclusive_morse_parity:certified_negative={certified_negative}:unresolved={unresolved}:parity={parity}"
            ),
            PrefactorRefusal::NumericalFailure { stage } => {
                write!(f, "prefactor_refusal:numerical_failure:{stage}")
            }
        }
    }
}

impl fmt::Display for SiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SiError::Value(s)
            | SiError::Runtime(s)
            | SiError::Continuation(s)
            | SiError::Coarse(s)
            | SiError::Resumed(s)
            | SiError::SpectralExclusion(s) => f.write_str(s),
            SiError::Index {
                expected,
                found,
                flow,
                projected_hvps,
                flow_hvps,
            } => {
                write!(f, "Morse index {found} (expected {expected})")?;
                if let Some(flow) = flow {
                    write!(f, "; Jacobi flow {flow}")?;
                }
                if let (Some(projected_hvps), Some(flow_hvps)) = (projected_hvps, flow_hvps) {
                    write!(
                        f,
                        "; projected HVPs {projected_hvps}; flow HVPs {flow_hvps}"
                    )?;
                }
                Ok(())
            }
            SiError::UnresolvedMorse {
                certified_negative,
                unresolved,
                tolerance,
                smallest_abs,
            } => write!(
                f,
                "unresolved_morse:certified_negative={certified_negative}:unresolved={unresolved}:tolerance={tolerance:.8e}:smallest_abs={smallest_abs:.8e}"
            ),
            SiError::ZeroModes { expected, found } => {
                write!(f, "zero-mode count {found} (expected {expected})")
            }
            SiError::SingularDeterminant { factor } => {
                write!(
                    f,
                    "retained determinant factor is zero or subnormal: {factor}"
                )
            }
            SiError::Spectral(error) => error.fmt(f),
            SiError::ColdContinuation(failure) => failure.fmt(f),
            SiError::OutsidePredictionSupport(point) => {
                write!(
                    f,
                    "gpridge prediction query is outside kernel support: {point:?}"
                )
            }
            SiError::SingularInertia => {
                f.write_str("the averaged molecular inertia tensor is not positive definite")
            }
            SiError::Gamma2(refusal) => refusal.fmt(f),
            SiError::Coupled(refusal) => refusal.fmt(f),
            SiError::MorseIndex(refusal) => refusal.fmt(f),
            SiError::Golden(refusal) => refusal.fmt(f),
            SiError::PathCurvature(refusal) => refusal.fmt(f),
            SiError::Prefactor(refusal) => refusal.fmt(f),
            SiError::Sector(refusal) => refusal.fmt(f),
            SiError::Dtn(refusal) => refusal.fmt(f),
            SiError::Quadrature(error) => error.fmt(f),
            SiError::MorseBorder { negative, border } => {
                write!(f, "morse_border:negative={negative}:border={border}")
            }
            SiError::UnresolvedKinkSign { value, radius } => write!(
                f,
                "unresolved_kink_sign:value={value:.16e}:radius={radius:.16e}"
            ),
            SiError::ConditioningSvd => {
                f.write_str("the Wronskian conditioning SVD was not available")
            }
            SiError::RigidRankMismatch {
                orbit_rank,
                ts_rank,
            } => write!(
                f,
                "rigid_rank_mismatch:orbit={orbit_rank}:transition_state={ts_rank}"
            ),
            SiError::RotationalRankMismatch {
                orbit_rot_rank,
                ts_rot_rank,
            } => write!(
                f,
                "rotational_rank_mismatch:orbit={orbit_rot_rank}:transition_state={ts_rot_rank}"
            ),
            SiError::NonFiniteInertia => {
                f.write_str("a molecular inertia value was not finite")
            }
            SiError::UnrepresentableInertiaFloor => {
                f.write_str("the inertia roundoff floor underflowed or was not positive")
            }
            SiError::NonFiniteCurvature => f.write_str("a Jacobi curvature sample was not finite"),
            SiError::NonFinite { quantity } => write!(f, "{quantity} is not finite"),
            SiError::UnanchoredGrid => {
                f.write_str("the Jacobi grid does not start at the reflection point")
            }
            SiError::AsymmetricGrid => f.write_str("the Jacobi grid is not mirror-symmetric"),
            SiError::AsymmetricOperator {
                row,
                column,
                difference,
                bound,
            } => write!(
                f,
                "asymmetric operator: entries ({row}, {column}) and ({column}, {row}) differ by {difference:e}, beyond the columns' rounding {bound:e}"
            ),
            SiError::RouteUnavailable { surface, detail } => {
                write!(f, "route unavailable for {surface}: {detail}")
            }
            SiError::OptimizerNotConverged { grad_norm, gtol } => {
                write!(
                    f,
                    "optimizer stopped at gradient {grad_norm:.3e} above tolerance {gtol:.3e}"
                )
            }
            SiError::OrbitSearch { residual, steps } => write!(
                f,
                "orbit search stopped after {steps} steps at residual {residual:.16e}"
            ),
            SiError::Symmetry(refusal) => write!(f, "{refusal}"),
            SiError::Nodal(refusal) => write!(f, "{refusal}"),
            SiError::UntrainedCurvature { source } => write!(
                f,
                "untrained_curvature:source={source}: the model was trained on energies and gradients only, so its Hessians carry no error bar and a rate built on them is refused"
            ),
            SiError::BudgetExhausted { what, spent, limit } => {
                write!(f, "budget_exhausted:{what}:spent={spent}:limit={limit}")
            }
            SiError::Memory {
                what,
                needed,
                available,
            } => write!(
                f,
                "{what} needs {:.1} GB of memory, and {:.1} GB are free",
                *needed as f64 / 1e9,
                *available as f64 / 1e9
            ),
            SiError::ValidationRefused {
                passes,
                hybrid,
                validated,
                bar,
            } => match validated {
                Some(validated) => write!(
                    f,
                    "validation_refused:passes={passes}:hybrid={hybrid:.12}:validated={validated:.12}:gap={:e}:bar={bar:e}",
                    (hybrid - validated).abs()
                ),
                None => write!(
                    f,
                    "validation_refused:passes={passes}:hybrid={hybrid:.12}:validated=none:bar={bar:e}"
                ),
            },
            SiError::Numeric(NumericRefusal::NonFiniteResidual) => {
                f.write_str("a residual in a max-fold gate was not finite")
            }
            SiError::Numeric(NumericRefusal::NonFiniteStoredRate) => {
                f.write_str("a stored cold rate was not finite")
            }
            SiError::Numeric(NumericRefusal::UncertifiedRate) => {
                f.write_str("the cold rate bound is not certified")
            }
            SiError::Checkpoint(CheckpointRefusal::Model) => {
                f.write_str("cold checkpoint is for a different model")
            }
            SiError::Checkpoint(CheckpointRefusal::System) => {
                f.write_str("cold checkpoint is for a different system")
            }
            SiError::Checkpoint(CheckpointRefusal::Corrupt) => {
                f.write_str("cold checkpoint length is corrupt: a count does not fit the remaining bytes")
            }
            SiError::NextOrder(refusal) => write!(f, "{refusal}"),
            SiError::SurfaceInUse { surface } => write!(
                f,
                "a {surface} handle is already live in this process; drop it before opening another"
            ),
            SiError::NoDirectional => {
                write!(f, "this surface has no directional second derivative")
            }
            SiError::TwoLoop(refusal) => refusal.fmt(f),
            SiError::FdJet(refusal) => refusal.fmt(f),
            SiError::RpiPc(refusal) => refusal.fmt(f),
            SiError::Acc1x(refusal) => refusal.fmt(f),
            SiError::Shape(refusal) => write!(f, "shape_refusal:{refusal:?}"),
            SiError::Spd(refusal) => write!(f, "spd_refusal:{refusal:?}"),
            SiError::Preconditioner(PreconditionerRefusal::NonFinite) => {
                f.write_str("krylov_preconditioner:non_finite")
            }
            SiError::Preconditioner(PreconditionerRefusal::Dimension) => {
                f.write_str("krylov_preconditioner:dimension")
            }
            SiError::Preconditioner(PreconditionerRefusal::HessianDimension) => {
                f.write_str("krylov_preconditioner:hessian_dimension")
            }
            SiError::Preconditioner(PreconditionerRefusal::NonPositiveMass) => {
                f.write_str("krylov_preconditioner:non_positive_mass")
            }
            SiError::Preconditioner(PreconditionerRefusal::NegativeKineticScale) => {
                f.write_str("krylov_preconditioner:negative_kinetic_scale")
            }
            SiError::Preconditioner(PreconditionerRefusal::NotPositiveDefinite) => {
                f.write_str("krylov_preconditioner:not_positive_definite")
            }
            SiError::Krylov(KrylovRefusal::NonPositiveRestart) => {
                f.write_str("krylov_refusal:non_positive_restart")
            }
            SiError::UnresolvedSpectrum { what, gap, radius } => write!(
                f,
                "{what}: eigenvalue margin {gap:.3e} does not exceed its numerical enclosure {radius:.3e}"
            ),
            SiError::AmbiguousCrossing {
                tau,
                gap,
                slope,
                tolerance,
            } => write!(
                f,
                "conjugate crossing at tau {tau} is ambiguous: gap {gap} slope {slope} tolerance {tolerance}"
            ),
            SiError::InstantonCertificate { negative, zero } => write!(
                f,
                "instanton Morse certificate expected one negative and one zero; got negative {negative} zero {zero}"
            ),
            SiError::MorseDrift {
                from_negative,
                from_zero,
                to_negative,
                to_zero,
            } => write!(
                f,
                "Morse index changed from negative {from_negative} zero {from_zero} to negative {to_negative} zero {to_zero}"
            ),
            SiError::IndexDisagreement {
                projected,
                flow,
                projected_hvps,
                flow_hvps,
            } => write!(
                f,
                "projected Morse index {projected} disagrees with Jacobi flow {flow} (projected HVPs {projected_hvps}, flow HVPs {flow_hvps}); Hu-Wu-Yang arXiv:1805.02018 (1.16) gives μ⁻(z) − m⁻(x) = n − i(Gr(I_{{2n}}), Λ₀, Λ_D), so the integers can differ, and these counters are not the two sides of that identity"
            ),
            SiError::UnresolvedHillMode { smallest, floor } => write!(
                f,
                "hill_unresolved_mode:smallest={smallest:.3e}:floor={floor:.3e}"
            ),
            SiError::UncertifiedNodalModel {
                model_bar,
                block,
                jacobian,
                limit,
            } => write!(
                f,
                "uncertified_nodal_model:model_bar={model_bar:.6e}:block={block:.6e}:jacobian={jacobian:.6e}:limit={limit:.1e}"
            ),
            SiError::Degenerate => f.write_str("the free geometry is coincident"),
            SiError::FrameMismatch {
                molecule,
                periodic,
                surface_periodic,
            } => write!(
                f,
                "frame_mismatch:molecule={molecule}:periodic={periodic}:surface_periodic={surface_periodic}"
            ),
            SiError::CosineGate {
                shift,
                target,
                doublings,
                bar,
            } => write!(
                f,
                "cosine_gate:shift={shift:.8e}:target={target:.8e}:doublings={doublings}:bar={bar:.8e}"
            ),
            SiError::NonMonotonicInstantonRate {
                temperature_k,
                ln_k_s,
                prev_temperature_k,
                prev_ln_k_s,
            } => {
                write!(
                    f,
                    "non-monotonic instanton rate at {temperature_k:.2} K: ln_k_s={ln_k_s:.6} exceeds previous {prev_temperature_k:.2} K rate ln_k_s={prev_ln_k_s:.6}"
                )
            }
            SiError::UnsettledCurvature {
                worst_ratio,
                passes_run,
                probes_added,
            } => write!(
                f,
                "unsettled curvature refinement: worst_ratio={worst_ratio:.6e}, passes={passes_run}, probes={probes_added}"
            ),
            SiError::DftSocketTimeout { waited_ms } => write!(
                f,
                "DFT worker did not open its socket or finish a response line within {waited_ms} ms"
            ),
            SiError::DftResponseTooLong { limit } => write!(
                f,
                "DFT worker response exceeded {limit} bytes before a newline"
            ),
            SiError::ReactantRigidCount { near_zero, rigid } => write!(
                f,
                "reactant near-zero modes {near_zero} do not match the rigid-mode count {rigid}"
            ),
            SiError::InconsistentTsProduct { shift } => write!(
                f,
                "transition-state product and the Hill surface differ by {shift}"
            ),
            SiError::GridCeiling { requested, ceiling } => write!(
                f,
                "hill_grid_ceiling:requested={requested}:ceiling={ceiling}"
            ),
            SiError::KinkTail {
                overlap,
                runner_up,
                eigenvalue,
            } => write!(
                f,
                "kink_tail:overlap={overlap:.8e}:runner_up={runner_up:.8e}:eigenvalue={eigenvalue:.8e}"
            ),
            SiError::CosineLimit { count } => write!(f, "cosine_limit:count={count}"),
            SiError::ForceNoise {
                noise,
                allowed,
                target,
            } => write!(
                f,
                "force_noise:noise={noise:.1e}:allowed={allowed:.1e}:target={target:.1e}"
            ),
            SiError::OrbitFloor {
                size,
                target,
                corrections,
            } => write!(
                f,
                "the fixed-beta corrections of the orbit stop falling at {size:.3e}, the root mean square of the last {corrections}, above the target {target:.3e}: the error of the forces over the softest eigenvalue of the Jacobian"
            ),
            SiError::UnstableReactant { eigenvalue, cutoff } => write!(
                f,
                "unstable_reactant:eigenvalue={eigenvalue:.8e}:cutoff={cutoff:.8e}"
            ),
            SiError::InconsistentCurvature { gap, allowance } => write!(
                f,
                "projected curvature columns disagreed with a fresh product by {gap:.3e}, past the roundoff allowance {allowance:.3e}"
            ),
            SiError::Budget(refusal) => write!(f, "{refusal}"),
            SiError::UnpricedColumnRoundoff { route } => write!(
                f,
                "projected-column roundoff is not priced on the {route} route"
            ),
            #[cfg(feature = "thimble")]
            SiError::Thimble(refusal) => write!(f, "{refusal}"),
            SiError::Uncertified(refusal) => refusal.fmt(f),
        }
    }
}

/// Why the full-operator first-order correction was not reported.
///
/// `JetNotConverged` is a diagram or orbit ladder whose gap is still above
/// the certification bar. `NearCrossover` is an orbit whose omitted
/// barrier-top sector is not smaller than `e^{-1}`, or a period that is not
/// below the crossover period. `action_deficit` is `Some(β(V‡−E)−W)` when
/// that deficit was computed and `None` when it was not. `NonFiniteDeficit`
/// is an action deficit that was not a finite number. That deficit is refused
/// and is never stored as zero. `UncertifiedRateBar` is a summed bar on a
/// certified `ln κ` above the certification bar; the rate is not returned.
/// `DvrGroundMiss` is a Morse ground eigenvalue whose image in `ln κ` is not
/// below `1e-5`. `WingStepNotABound` is a wing step longer than `1/√(2 m ω)`.
/// `TransmissionOutsideUnitInterval` is a probability outside `[0, 1]` by
/// more than the stated roundoff. `PropagatorStep` is a log-derivative step
/// or outer bound that is not finite and strictly positive. `NonFiniteEnergy`
/// is a scattering energy that is not finite. `NonFiniteCurvature` is a
/// curvature or channel eigenvalue that is not finite. `NonFiniteSigma` is a
/// Morse width that is not finite.
#[derive(Debug, Clone, PartialEq)]
pub enum Acc1xRefusal {
    /// `gap` is the ladder change at `stage`; `tolerance` is the bar it had
    /// to land inside.
    JetNotConverged {
        stage: Cow<'static, str>,
        gap: f64,
        tolerance: f64,
    },
    /// `reduced_beta` is `β/β_c`. `action_deficit` is `β(V‡−E)−W` when that
    /// number was computed.
    NearCrossover {
        reduced_beta: f64,
        action_deficit: Option<f64>,
    },
    /// `reduced_beta` is `β/β_c` when that ratio was finite. The deficit
    /// itself is not stored.
    NonFiniteDeficit { reduced_beta: f64 },
    /// `bar` is the summed bar on a certified `ln κ`. `tolerance` is the
    /// certification bar. No rate value is returned.
    UncertifiedRateBar { bar: f64, tolerance: f64 },
    /// `miss` is `|E₀^{DVR} − E₀|`. `ln_bar` is `β` times that miss.
    /// `tolerance` is `1e-5`.
    DvrGroundMiss {
        miss: f64,
        ln_bar: f64,
        tolerance: f64,
    },
    /// `step` was going to be used as a bound. `limit` is `1/√(2 m ω)`.
    WingStepNotABound { step: f64, limit: f64 },
    /// `probability` left `[0, 1]` by more than `tolerance`.
    TransmissionOutsideUnitInterval { probability: f64, tolerance: f64 },
    /// `h` or `xmax` was not finite and strictly positive. The march does not
    /// replace that step, stop, or run without bound and still return a
    /// probability.
    PropagatorStep { h: f64, xmax: f64 },
    /// The scattering energy was not finite. A NaN fails every open-channel
    /// comparison, so it is not a closed channel.
    NonFiniteEnergy { energy: f64 },
    /// A curvature or channel eigenvalue was not finite. The zero-curvature
    /// arm does not accept it.
    NonFiniteCurvature { value: f64 },
    /// `σ_e` was not finite.
    NonFiniteSigma { sigma: f64 },
}

impl fmt::Display for Acc1xRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Acc1xRefusal::JetNotConverged {
                stage,
                gap,
                tolerance,
            } => write!(
                f,
                "acc1x_refusal:jet_not_converged:stage={stage}:gap={gap:.8e}:tolerance={tolerance:.8e}"
            ),
            Acc1xRefusal::NearCrossover {
                reduced_beta,
                action_deficit,
            } => match action_deficit {
                Some(action_deficit) => write!(
                    f,
                    "acc1x_refusal:near_crossover:reduced_beta={reduced_beta:.8e}:action_deficit={action_deficit:.8e}"
                ),
                None => write!(
                    f,
                    "acc1x_refusal:near_crossover:reduced_beta={reduced_beta:.8e}:action_deficit=not_computed"
                ),
            },
            Acc1xRefusal::NonFiniteDeficit { reduced_beta } => write!(
                f,
                "acc1x_refusal:non_finite_deficit:reduced_beta={reduced_beta:.8e}"
            ),
            Acc1xRefusal::UncertifiedRateBar { bar, tolerance } => write!(
                f,
                "acc1x_refusal:uncertified_rate_bar:bar={bar:.8e}:tolerance={tolerance:.8e}"
            ),
            Acc1xRefusal::DvrGroundMiss {
                miss,
                ln_bar,
                tolerance,
            } => write!(
                f,
                "acc1x_refusal:dvr_ground_miss:miss={miss:.8e}:ln_bar={ln_bar:.8e}:tolerance={tolerance:.8e}"
            ),
            Acc1xRefusal::WingStepNotABound { step, limit } => write!(
                f,
                "acc1x_refusal:wing_step_not_a_bound:step={step:.8e}:limit={limit:.8e}"
            ),
            Acc1xRefusal::TransmissionOutsideUnitInterval {
                probability,
                tolerance,
            } => write!(
                f,
                "acc1x_refusal:transmission_outside_unit_interval:probability={probability:.8e}:tolerance={tolerance:.8e}"
            ),
            Acc1xRefusal::PropagatorStep { h, xmax } => write!(
                f,
                "acc1x_refusal:propagator_step:h={h:.8e}:xmax={xmax:.8e}"
            ),
            Acc1xRefusal::NonFiniteEnergy { energy } => {
                write!(f, "acc1x_refusal:non_finite_energy:energy={energy:.8e}")
            }
            Acc1xRefusal::NonFiniteCurvature { value } => {
                write!(f, "acc1x_refusal:non_finite_curvature:value={value:.8e}")
            }
            Acc1xRefusal::NonFiniteSigma { sigma } => {
                write!(f, "acc1x_refusal:non_finite_sigma:sigma={sigma:.8e}")
            }
        }
    }
}

impl fmt::Display for BudgetRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BudgetRefusal::GenerationRestarts { restarts, limit } => write!(
                f,
                "curvature_budget:generation_restarts:restarts={restarts}:limit={limit}"
            ),
            BudgetRefusal::ColumnPayload { bytes, budget } => match bytes {
                Some(bytes) => write!(
                    f,
                    "curvature_budget:column_payload:bytes={bytes}:budget={budget}"
                ),
                None => write!(
                    f,
                    "curvature_budget:column_payload:bytes=overflow:budget={budget}"
                ),
            },
        }
    }
}

impl fmt::Display for NextOrderRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NextOrderRefusal::Dimension { found } => {
                write!(f, "next_order_refusal:dimension:found={found}")
            }
            NextOrderRefusal::NegativeMode { count, lowest } => {
                write!(
                    f,
                    "next_order_refusal:negative_mode:count={count}:lowest={lowest:.16e}"
                )
            }
        }
    }
}

impl fmt::Display for SymmetryRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SymmetryRefusal::KinkCentre { drift, tolerance } => write!(
                f,
                "quarter_symmetry_refusal:kink_centre:drift={drift:.8e}:tolerance={tolerance:.8e}"
            ),
            SymmetryRefusal::Underdetermined {
                determined_rank,
                dimensions,
            } => write!(
                f,
                "quarter_symmetry_refusal:underdetermined:rank={determined_rank}:dimensions={dimensions}"
            ),
            SymmetryRefusal::NonFinite { stage } => {
                write!(f, "quarter_symmetry_refusal:non_finite:stage={stage}")
            }
            SymmetryRefusal::MixedParity {
                residual,
                tolerance,
            } => write!(
                f,
                "quarter_symmetry_refusal:mixed_parity:residual={residual:.8e}:tolerance={tolerance:.8e}"
            ),
            SymmetryRefusal::NonIsometry {
                residual,
                tolerance,
            } => write!(
                f,
                "quarter_symmetry_refusal:mass_metric_isometry:residual={residual:.8e}:tolerance={tolerance:.8e}"
            ),
            SymmetryRefusal::NonInvolution {
                residual,
                tolerance,
            } => write!(
                f,
                "quarter_symmetry_refusal:involution:residual={residual:.8e}:tolerance={tolerance:.8e}"
            ),
            SymmetryRefusal::Orbit {
                residual,
                tolerance,
            } => write!(
                f,
                "quarter_symmetry_refusal:orbit:residual={residual:.8e}:tolerance={tolerance:.8e}"
            ),
            SymmetryRefusal::Energy {
                residual,
                tolerance,
            } => write!(
                f,
                "quarter_symmetry_refusal:energy:residual={residual:.8e}:tolerance={tolerance:.8e}"
            ),
            SymmetryRefusal::Gradient {
                residual,
                tolerance,
            } => write!(
                f,
                "quarter_symmetry_refusal:gradient:residual={residual:.8e}:tolerance={tolerance:.8e}"
            ),
            SymmetryRefusal::Hessian {
                residual,
                tolerance,
            } => write!(
                f,
                "quarter_symmetry_refusal:hessian:residual={residual:.8e}:tolerance={tolerance:.8e}"
            ),
        }
    }
}

impl fmt::Display for NodalRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NodalRefusal::NonFinite { stage } => {
                write!(f, "nodal_refusal:non_finite:stage={stage}")
            }
            NodalRefusal::NoComplement { order, rigid } => {
                write!(f, "nodal_refusal:no_complement:order={order}:rigid={rigid}")
            }
            NodalRefusal::RigidShift { shift } => {
                write!(f, "nodal_refusal:rigid_shift:shift={shift:.8e}")
            }
            NodalRefusal::RigidEigenvalue {
                deviation,
                tolerance,
            } => write!(
                f,
                "nodal_refusal:rigid_eigenvalue:deviation={deviation:.8e}:tolerance={tolerance:.8e}"
            ),
            NodalRefusal::UnresolvedEigenvalue {
                magnitude,
                resolution,
            } => write!(
                f,
                "nodal_refusal:unresolved_eigenvalue:magnitude={magnitude:.8e}:resolution={resolution:.8e}"
            ),
            NodalRefusal::OrderBeyondEigensolver {
                cosines,
                coordinates,
            } => write!(
                f,
                "nodal_refusal:order_beyond_eigensolver:cosines={cosines}:coordinates={coordinates}"
            ),
        }
    }
}

impl std::error::Error for SiError {}

impl From<rgmin::Error> for SiError {
    fn from(error: rgmin::Error) -> Self {
        SiError::Runtime(format!("rgmin: {error}"))
    }
}

impl From<rgmin::quadrature::QuadratureError> for SiError {
    fn from(error: rgmin::quadrature::QuadratureError) -> Self {
        SiError::Quadrature(error)
    }
}

impl From<MpfrChebError> for SiError {
    fn from(fault: MpfrChebError) -> Self {
        SiError::Uncertified(Uncertified::Interval(fault))
    }
}

impl From<gauss_jacobi_quad::SpectralError> for SiError {
    fn from(error: gauss_jacobi_quad::SpectralError) -> Self {
        SiError::Spectral(error)
    }
}

/// Every variant names an argument that a rule or an interpolation refuses.
impl From<gauss_jacobi_quad::RuleError> for SiError {
    fn from(error: gauss_jacobi_quad::RuleError) -> Self {
        SiError::Value(error.to_string())
    }
}

impl From<gauss_jacobi_quad::EvaluationError<SiError>> for SiError {
    fn from(error: gauss_jacobi_quad::EvaluationError<SiError>) -> Self {
        match error {
            gauss_jacobi_quad::EvaluationError::Input(error) => SiError::Spectral(error),
            gauss_jacobi_quad::EvaluationError::Evaluator(error) => error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_mpfr_interval_refusal_is_an_uncertified_interval() {
        let fault = MpfrChebError::Domain("an MPFR input is not finite");
        assert!(matches!(
            SiError::from(fault),
            SiError::Uncertified(Uncertified::Interval(MpfrChebError::Domain(message)))
                if message == "an MPFR input is not finite"
        ));
        assert_eq!(
            Uncertified::NoChebyshevDegree { tolerance: 1.0e-6 }.to_string(),
            "no Chebyshev degree meets the tolerance 1.000e-6 on this ellipse"
        );
        assert_eq!(
            Uncertified::DegreeRemainder {
                degree: 4,
                remainder: 0.5,
                tolerance: 0.25,
            }
            .to_string(),
            "Chebyshev degree 4 leaves a remainder 5.000e-1 above the tolerance 2.500e-1"
        );
        assert_eq!(
            Uncertified::ExponentialOverflow { argument: 800.0 }.to_string(),
            "the exponential upper bound overflowed at argument 8.000000e2"
        );
    }

    #[test]
    fn spectral_errors_remain_typed() {
        let detail = gauss_jacobi_quad::SpectralError::PanelCount {
            name: "test rule",
            panels: 0,
            minimum: 1,
        };
        assert!(matches!(SiError::from(detail), SiError::Spectral(error) if error == detail));
    }

    /// The solver does not know which surface it has.
    fn assert_names_no_setting(text: &str) {
        for setting in ["hvp_step_bohr", "self-consistent", "engine"] {
            assert!(!text.contains(setting), "{text}");
        }
    }

    #[test]
    fn sector_refusals_keep_their_log_keys() {
        let non_finite = SiError::sector(SectorRefusal::NonFiniteGap { level: 4 });
        assert_eq!(
            non_finite.to_string(),
            "sector_refusal:non_finite_gap:level=4"
        );
        let unbounded = SiError::sector(SectorRefusal::UnboundedGap {
            level: 6,
            gap: 2.5e-5,
            floor: 1.25e-5,
        });
        assert_eq!(
            unbounded.to_string(),
            "sector_refusal:unbounded_gap:level=6:gap=2.500000e-5:floor=1.250000e-5"
        );
        let stalled = |roundoff| {
            SiError::sector(SectorRefusal::Stalled {
                level: 4,
                gap: 1.6,
                previous: 1.25,
                roundoff,
                tol: 5.0e-5,
            })
            .to_string()
        };
        for (roundoff, printed) in [(Some(2.5e-9), "2.50000000e-9"), (None, "absent")] {
            let text = stalled(roundoff);
            let key = format!(
                "sector_refusal:stalled:level=4:gap=1.600000e0:previous=1.250000e0:roundoff={printed}:tol=5.000000e-5: "
            );
            assert!(text.starts_with(&key), "{text}");
            assert!(text.contains("corner"), "{text}");
            assert_names_no_setting(&text);
        }
        let unresolved = SiError::sector(SectorRefusal::CurvatureUnresolved {
            level: 5,
            defect: 2.5e-3,
            tol: 5.0e-5,
        });
        assert_eq!(
            unresolved.to_string(),
            "sector_refusal:curvature_unresolved:level=5:defect=2.500000e-3:tol=5.000000e-5"
        );
        let noise = SiError::sector(SectorRefusal::ProductNoise {
            level: 4,
            bar: 0.025,
            limit: 0.01,
        });
        assert!(!noise.has_no_series() && noise.stays_on_a_tighter_orbit());
        let noise = noise.to_string();
        assert!(noise.starts_with(
            "sector_refusal:product_noise:level=4:bar=2.500000e-2:limit=1.000000e-2: "
        ));
        assert_names_no_setting(&noise);
        let limit = SiError::sector(SectorRefusal::LevelLimit {
            level: 24,
            gap: 2.5e-5,
            tol: 5.0e-5,
        });
        assert!(limit.has_no_series() && limit.stays_on_a_tighter_orbit());
        assert_eq!(
            limit.to_string(),
            "sector_refusal:level_limit:level=24:gap=2.500000e-5:tol=5.000000e-5"
        );
        let uncertified = SiError::sector(SectorRefusal::Uncertified {
            injected: 1.25,
            lower: 0.5,
        });
        assert_eq!(
            uncertified.to_string(),
            "sector_refusal:uncertified:injected=1.250000e0:lower=5.000000e-1"
        );
    }

    #[test]
    fn a_continuation_failure_displays_its_variant_and_every_field() {
        let failures = [
            ContinuationFailure::StepBelowBranchResolution {
                step: 1.25e-19,
                beta: 701.5,
                cosines: 12,
            },
            ContinuationFailure::StepBelowBranchResolution {
                step: 3.5e-21,
                beta: 1.0e3,
                cosines: 96,
            },
            ContinuationFailure::AtRestAgain { beta: 701.5 },
            ContinuationFailure::TooManySteps {
                steps: 1000,
                beta: 701.5,
            },
        ];
        let fields = [
            ["step=1.25000000e-19", "beta=7.01500000e2", "cosines=12"],
            ["step=3.50000000e-21", "beta=1.00000000e3", "cosines=96"],
            [
                "at_rest_again",
                "beta=7.01500000e2",
                "shrink to a point again",
            ],
            ["too_many_steps", "steps=1000", "beta=7.01500000e2"],
        ];
        for (failure, fields) in failures.into_iter().zip(fields) {
            let text = failure.to_string();
            assert!(text.starts_with("continuation_failure:"), "{text}");
            for field in fields {
                assert!(text.contains(field), "`{field}` is missing from `{text}`");
            }
            assert_eq!(SiError::cold_continuation(failure).to_string(), text);
        }
    }

    #[test]
    fn a_path_curvature_refusal_displays_its_variant_and_every_level() {
        let levels = vec![
            CurvatureLevel {
                order: 1,
                hessians: 4,
                log_rate: None,
                gradient_gap: 2.5e-6,
            },
            CurvatureLevel {
                order: 2,
                hessians: 6,
                log_rate: Some(-12.5),
                gradient_gap: 0.125,
            },
        ];
        let listed = ":order=1:hessians=4:ln_k=none:gradient_gap=2.50000000e-6\
                      :order=2:hessians=6:ln_k=-1.25000000e1:gradient_gap=1.25000000e-1";
        assert_eq!(
            SiError::path_curvature(PathCurvatureRefusal::NotConverged {
                levels: levels.clone(),
                tolerance: 0.01,
            })
            .to_string(),
            format!(
                "golden_rule_refusal:path_curvature_not_converged:tolerance=1.00000000e-2{listed}"
            )
        );
        assert_eq!(
            SiError::path_curvature(PathCurvatureRefusal::GradientGap {
                levels,
                largest: 0.5,
                tolerance: 0.01,
            })
            .to_string(),
            format!(
                "golden_rule_refusal:path_gradient_gap:largest=5.00000000e-1\
                 :tolerance=1.00000000e-2{listed}"
            )
        );
    }

    #[test]
    fn coupled_refusal_display_names_the_variant_and_bounds() {
        assert_eq!(
            CoupledRefusal::UncertifiedRateBar {
                bar: 1.25e-6,
                required: 2.5e-8,
            }
            .to_string(),
            "coupled_refusal:uncertified_rate_bar:bar=1.25000000e-6:required=2.50000000e-8"
        );
    }

    #[test]
    fn two_loop_and_difference_jet_refusals_display_their_variant_and_every_field() {
        let cases = [
            (
                SiError::two_loop(TwoLoopRefusal::NoOrbit {
                    beta: 12.5,
                    beta_crossover: 10.0,
                }),
                "two_loop_refusal:no_orbit:beta=1.25000000e1:beta_crossover=1.00000000e1",
            ),
            (
                SiError::two_loop(TwoLoopRefusal::NumericsUnbounded {
                    stage: std::borrow::Cow::Borrowed("gamma1"),
                    ratio: 0.5,
                    window: (0.015625, 0.25),
                }),
                "two_loop_refusal:gamma1_unbounded:ratio=5.00000000e-1:window=1.56250000e-2..2.50000000e-1",
            ),
            (
                SiError::fd_jet(FdJetRefusal::CacheMiss { geometry: 2 }),
                "fd_jet_refusal:cache_miss:geometry=2",
            ),
            (
                SiError::fd_jet(FdJetRefusal::HessianStepBar {
                    log_kappa: 6.5,
                    log_kappa_doubled: 6.25,
                    bar: 0.25,
                    limit: 1.0e-4,
                }),
                "fd_jet_refusal:hessian_step_bar:ln_kappa=6.5000000000e0:ln_kappa_doubled_step=6.2500000000e0:bar=2.50000000e-1:limit=1.00000000e-4",
            ),
        ];
        for (error, text) in cases {
            assert_eq!(error.to_string(), text);
        }
    }

    #[test]
    fn rpipc_refusal_displays_its_variant_and_every_field() {
        let cases = [
            (
                RpiPcRefusal::SurfaceCrossings { found: 3 },
                "rpipc_refusal:surface_crossings:found=3",
            ),
            (
                RpiPcRefusal::SegmentTooShort {
                    beads_a: 2,
                    beads_b: 5,
                },
                "rpipc_refusal:segment_too_short:a=2:b=5",
            ),
            (RpiPcRefusal::MissingJet, "rpipc_refusal:missing_jet"),
            (
                RpiPcRefusal::LadderBudget {
                    beads: 3328,
                    max_dense: 4096,
                    rungs: 3,
                },
                "rpipc_refusal:ladder_budget:beads=3328:max_dense=4096:rungs=3",
            ),
            (
                RpiPcRefusal::NonFinite {
                    stage: std::borrow::Cow::Borrowed("proton_150"),
                },
                "rpipc_refusal:non_finite:stage=proton_150",
            ),
        ];
        for (refusal, expected) in cases {
            let text = refusal.to_string();
            assert_eq!(text, expected);
            assert_eq!(SiError::RpiPc(refusal).to_string(), expected);
        }
    }

    #[test]
    fn acc1x_refusal_displays_its_variant_and_every_field() {
        let jet = Acc1xRefusal::JetNotConverged {
            stage: std::borrow::Cow::Borrowed("transverse"),
            gap: 2.5e-3,
            tolerance: 1.0e-4,
        };
        assert_eq!(
            jet.to_string(),
            format!(
                "acc1x_refusal:jet_not_converged:stage=transverse:gap={:.8e}:tolerance={:.8e}",
                2.5e-3, 1.0e-4
            )
        );
        assert_eq!(SiError::acc1x(jet).to_string(), {
            let again = Acc1xRefusal::JetNotConverged {
                stage: std::borrow::Cow::Borrowed("transverse"),
                gap: 2.5e-3,
                tolerance: 1.0e-4,
            };
            again.to_string()
        });
        let cross = Acc1xRefusal::NearCrossover {
            reduced_beta: 4.0 / 3.0,
            action_deficit: Some(1.0),
        };
        assert_eq!(
            SiError::Acc1x(cross.clone()).to_string(),
            format!(
                "acc1x_refusal:near_crossover:reduced_beta={:.8e}:action_deficit={:.8e}",
                4.0 / 3.0,
                1.0
            )
        );
        assert!(matches!(
            SiError::Acc1x(cross),
            SiError::Acc1x(Acc1xRefusal::NearCrossover {
                action_deficit: Some(action_deficit),
                ..
            }) if action_deficit == 1.0
        ));
        let absent = Acc1xRefusal::NearCrossover {
            reduced_beta: 1.0,
            action_deficit: None,
        };
        assert_eq!(
            absent.to_string(),
            format!(
                "acc1x_refusal:near_crossover:reduced_beta={:.8e}:action_deficit=not_computed",
                1.0
            )
        );
        assert!(matches!(
            absent,
            Acc1xRefusal::NearCrossover {
                action_deficit: None,
                ..
            }
        ));
        let uncertified = Acc1xRefusal::UncertifiedRateBar {
            bar: 1.2e-4,
            tolerance: 1.0e-4,
        };
        assert_eq!(
            uncertified.to_string(),
            format!(
                "acc1x_refusal:uncertified_rate_bar:bar={:.8e}:tolerance={:.8e}",
                1.2e-4, 1.0e-4
            )
        );
        let dvr = Acc1xRefusal::DvrGroundMiss {
            miss: 1.0e-6,
            ln_bar: 2.63e-3,
            tolerance: 1.0e-5,
        };
        assert_eq!(
            dvr.to_string(),
            format!(
                "acc1x_refusal:dvr_ground_miss:miss={:.8e}:ln_bar={:.8e}:tolerance={:.8e}",
                1.0e-6, 2.63e-3, 1.0e-5
            )
        );
        let wing = Acc1xRefusal::WingStepNotABound {
            step: 0.4,
            limit: 0.292,
        };
        assert_eq!(
            wing.to_string(),
            format!(
                "acc1x_refusal:wing_step_not_a_bound:step={:.8e}:limit={:.8e}",
                0.4, 0.292
            )
        );
        let transmission = Acc1xRefusal::TransmissionOutsideUnitInterval {
            probability: 1.5,
            tolerance: 1.0e-6,
        };
        assert_eq!(
            transmission.to_string(),
            format!(
                "acc1x_refusal:transmission_outside_unit_interval:probability={:.8e}:tolerance={:.8e}",
                1.5, 1.0e-6
            )
        );
        let missing = Acc1xRefusal::NonFiniteDeficit { reduced_beta: 2.0 };
        assert_eq!(
            missing.to_string(),
            format!("acc1x_refusal:non_finite_deficit:reduced_beta={:.8e}", 2.0)
        );
        assert!(matches!(
            SiError::acc1x(missing),
            SiError::Acc1x(Acc1xRefusal::NonFiniteDeficit { reduced_beta }) if reduced_beta == 2.0
        ));
        let step = Acc1xRefusal::PropagatorStep { h: 0.0, xmax: 10.0 };
        assert_eq!(
            step.to_string(),
            format!(
                "acc1x_refusal:propagator_step:h={:.8e}:xmax={:.8e}",
                0.0, 10.0
            )
        );
        let energy = Acc1xRefusal::NonFiniteEnergy { energy: 1.0 };
        assert_eq!(
            energy.to_string(),
            format!("acc1x_refusal:non_finite_energy:energy={:.8e}", 1.0)
        );
        let curvature = Acc1xRefusal::NonFiniteCurvature { value: -0.01 };
        assert_eq!(
            curvature.to_string(),
            format!("acc1x_refusal:non_finite_curvature:value={:.8e}", -0.01)
        );
        let sigma = Acc1xRefusal::NonFiniteSigma { sigma: 0.25 };
        assert_eq!(
            sigma.to_string(),
            format!("acc1x_refusal:non_finite_sigma:sigma={:.8e}", 0.25)
        );
    }

    #[test]
    fn force_noise_displays_every_field() {
        let error = SiError::ForceNoise {
            noise: 3.1e-4,
            allowed: 2.4e-7,
            target: 0.13,
        };
        assert_eq!(
            error.to_string(),
            "force_noise:noise=3.1e-4:allowed=2.4e-7:target=1.3e-1"
        );
    }

    #[test]
    fn cosine_gate_displays_every_field() {
        let error = SiError::cosine_gate(1.25e-6, 5.0e-6, 2, 5.0e-5);
        assert_eq!(
            error.to_string(),
            "cosine_gate:shift=1.25000000e-6:target=5.00000000e-6:doublings=2:bar=5.00000000e-5"
        );
    }

    #[test]
    fn kink_tail_and_cosine_limit_display_every_field() {
        let tail = SiError::kink_tail(0.5, 0.5, -1.0);
        assert_eq!(
            tail.to_string(),
            "kink_tail:overlap=5.00000000e-1:runner_up=5.00000000e-1:eigenvalue=-1.00000000e0"
        );
        assert_eq!(
            SiError::cosine_limit(8192).to_string(),
            "cosine_limit:count=8192"
        );
        assert_eq!(
            SiError::unstable_reactant(-0.5, 1.5e-8).to_string(),
            "unstable_reactant:eigenvalue=-5.00000000e-1:cutoff=1.50000000e-8"
        );
    }

    #[test]
    fn evaluation_errors_preserve_their_source() {
        let callback = SiError::runtime("callback detail");
        let mapped = SiError::from(gauss_jacobi_quad::EvaluationError::Evaluator(callback));
        assert!(matches!(mapped, SiError::Runtime(detail) if detail == "callback detail"));

        let quadrature = gauss_jacobi_quad::SpectralError::Dimension { name: "test rule" };
        let mapped = SiError::from(gauss_jacobi_quad::EvaluationError::Input(quadrature));
        assert!(matches!(mapped, SiError::Spectral(error) if error == quadrature));
    }

    #[cfg(feature = "thimble")]
    #[test]
    fn thimble_refusals_keep_their_log_keys() {
        let cases = [
            (
                ThimbleRefusal::NonFinite { name: "beta" },
                "thimble_refusal:non_finite:beta",
            ),
            (ThimbleRefusal::Grid, "thimble_refusal:grid"),
            (
                ThimbleRefusal::OutsideFamily {
                    beta: 1.25,
                    low: 1.0,
                    high: 2.0,
                },
                "thimble_refusal:outside_family:beta=1.25000000e0:low=1.00000000e0:high=2.00000000e0",
            ),
            (
                ThimbleRefusal::OffNode { index: 5 },
                "thimble_refusal:off_node:5",
            ),
            (ThimbleRefusal::MixedFamily, "thimble_refusal:mixed_family"),
            (
                ThimbleRefusal::NotIncreasing {
                    name: "E_u",
                    u: 0.5,
                },
                "thimble_refusal:not_increasing:E_u:u=5.00000000e-1",
            ),
            (
                ThimbleRefusal::HamiltonJacobi {
                    u: 0.5,
                    residual: 1.5e-4,
                    bar: 1.0e-6,
                },
                "thimble_refusal:hamilton_jacobi:u=5.00000000e-1:residual=1.50000000e-4:bar=1.00000000e-6",
            ),
            (
                ThimbleRefusal::TransverseTop {
                    value: 1.0e-3,
                    bar: 1.0e-8,
                },
                "thimble_refusal:transverse_top:value=1.00000000e-3:bar=1.00000000e-8",
            ),
            (
                ThimbleRefusal::NotUnimodal { changes: 2 },
                "thimble_refusal:not_unimodal:changes=2",
            ),
            (
                ThimbleRefusal::SaddleAboveCrest,
                "thimble_refusal:saddle_above_crest",
            ),
            (
                ThimbleRefusal::SaddleUnresolved { u: 0.3 },
                "thimble_refusal:saddle_unresolved:u=3.00000000e-1",
            ),
            (
                ThimbleRefusal::NotConcave { curvature: 0.0 },
                "thimble_refusal:not_concave:curvature=0.00000000e0",
            ),
            (
                ThimbleRefusal::NoAnalyticEllipse {
                    panel: 3,
                    above: true,
                },
                "thimble_refusal:no_analytic_ellipse:panel=3:above=true",
            ),
            (
                ThimbleRefusal::OpenTail { above: false },
                "thimble_refusal:open_tail:above=false",
            ),
            (
                ThimbleRefusal::Unresolved {
                    series: "Phi",
                    ratio: 0.75,
                },
                "thimble_refusal:unresolved:Phi:ratio=7.50000000e-1",
            ),
            (
                ThimbleRefusal::WiderThanIntegral { fraction: 1.0 },
                "thimble_refusal:wider_than_integral:fraction=1.00000000e0",
            ),
            (
                ThimbleRefusal::Uncertified {
                    below: 4.6e-4,
                    above: 4.5e-4,
                    limit: 1.0e-4,
                },
                "thimble_refusal:uncertified:below=4.60000000e-4:above=4.50000000e-4:limit=1.00000000e-4",
            ),
            (
                ThimbleRefusal::NotPositive { name: "mass" },
                "thimble_refusal:not_positive:mass",
            ),
        ];
        for (refusal, expected) in cases {
            assert_eq!(refusal.to_string(), expected);
            assert_eq!(SiError::thimble(refusal).to_string(), expected);
        }
    }
}
