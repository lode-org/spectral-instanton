//! Projected next-to-leading-order (NLO) Wick contraction on a finite chart.
//!
//! On a stationary chart with integrated tangent columns `Z`, the relative
//! first-order coefficient of `∫ A exp(-S/ħ)` is
//!
//! ```text
//! Γ = − Q_ijkl G_ij G_kl / 8
//!     + T_ijk T_lmn G_il G_jm G_kn / 12
//!     + T_ijk T_lmn G_ij G_lm G_kn / 8
//!     + A2_ij G_ij / (2 A0)
//!     − A1_i T_jkl G_ij G_kl / (2 A0),
//! ```
//!
//! with `G = Z (Zᵀ H Z)⁻¹ Zᵀ`, `T = S⁽³⁾`, `Q = S⁽⁴⁾`. Writing
//! `G = Σ_i s_i L_i L_iᵀ` with `s_i = ±1`, every term is reached from the
//! directional gradient jet `(H v, S⁽³⁾(v,v,·), S⁽⁴⁾(v,v,v,·))` by
//! polarization,
//!
//! ```text
//! T(L_i, L_j, ·)        = [J3(L_i + L_j) − J3(L_i − L_j)] / 4
//! Q(L_i, L_i, L_j, L_j) = L_j · [J4(L_i + L_j) − J4(L_i − L_j) − 2 J4(L_j)] / 6,
//! ```
//!
//! so no rank-three or rank-four tensor is formed. The kernel spends `r² + r`
//! jet calls for `r` retained modes, and its result is invariant under any
//! rotation of the retained basis. A negative retained mode is admitted only
//! when the caller names the expected Morse index; the contraction is then a
//! signed contour Wick sum, which [`NloDiagnostics::signed_contour`] records.
//!
//! [`SampledAction`] pulls node jets of a sampled surface back through
//! coefficient maps, so the same kernel contracts a spectral path action.
//! [`PinnedBasis`] builds the two-arc chirped chart with shared endpoints and
//! [`BoundaryChart`] the affine endpoint constraints, keeping tangential
//! endpoint fluctuations integrated. [`SurfaceChart`] adapts a [`Pes`] whose jet
//! provenance the caller states explicitly: a surface's default
//! `has_directional_second_derivative` does not prove analytic fourth
//! derivatives, and a finite-difference or HVP-only surface is refused.

use crate::linalg;
use crate::pes::{Pes, Phase};

/// Row-major nested matrix. Tangent bases are lists of column vectors.
pub type Mat = Vec<Vec<f64>>;

/// Where a jet's third and fourth derivatives come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JetSource {
    /// Analytic or automatic derivatives of the true surface.
    Analytic,
    /// Analytic derivatives of a surrogate posterior mean.
    SurrogateMean,
    /// Hessian-vector products only.
    HvpOnly,
    /// Finite differences of lower derivatives.
    FiniteDifference,
}

/// Why the contraction was not formed.
#[derive(Debug, Clone, PartialEq)]
pub enum NloRefusal {
    /// The jets are not exact fourth-order jets of the requested surface.
    Source(JetSource),
    /// A dimension did not match.
    Shape(&'static str),
    /// An input or intermediate was not finite.
    NonFinite(&'static str),
    /// The tangent columns are not orthonormal or are too many.
    Projection,
    /// The affine boundary rows are dependent or the chart is empty.
    BoundaryRank,
    /// The projected Hessian is not symmetric.
    AsymmetricHessian,
    /// The projected eigen-decomposition did not meet its residual.
    Eigen,
    /// The tangent gradient exceeds the stationarity tolerance.
    Nonstationary(f64),
    /// The smallest projected eigenvalue magnitude is below the gap tolerance.
    Singular(f64),
    /// The number of negative retained modes differs from the declared index.
    Inertia { found: usize, expected: usize },
    /// The amplitude is zero, non-finite or has an asymmetric Hessian.
    Amplitude,
    /// `|ħ Γ| ≥ 1`, outside the disk where the first-order factor is used.
    ExpansionDisk(f64),
    /// The surface refused a jet.
    Jet(String),
}

impl std::fmt::Display for NloRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Source(source) => write!(f, "projected NLO needs analytic jets, got {source:?}"),
            Self::Shape(what) => write!(f, "projected NLO shape mismatch: {what}"),
            Self::NonFinite(what) => write!(f, "projected NLO non-finite {what}"),
            Self::Projection => write!(f, "projected NLO tangent columns are not orthonormal"),
            Self::BoundaryRank => write!(f, "projected NLO boundary rows are dependent"),
            Self::AsymmetricHessian => write!(f, "projected NLO Hessian is not symmetric"),
            Self::Eigen => write!(f, "projected NLO eigen-decomposition missed its residual"),
            Self::Nonstationary(g) => write!(f, "projected NLO tangent gradient {g:.3e}"),
            Self::Singular(gap) => write!(f, "projected NLO spectral gap {gap:.3e}"),
            Self::Inertia { found, expected } => {
                write!(
                    f,
                    "projected NLO found {found} negative modes, expected {expected}"
                )
            }
            Self::Amplitude => write!(f, "projected NLO amplitude is zero or ill-formed"),
            Self::ExpansionDisk(x) => write!(f, "projected NLO |ħΓ| = {:.3e} ≥ 1", x.abs()),
            Self::Jet(message) => write!(f, "projected NLO jet refused: {message}"),
        }
    }
}

impl std::error::Error for NloRefusal {}

pub type NloResult<T> = Result<T, NloRefusal>;

/// One directional jet of the action gradient along `v`.
///
/// `value` is `H v`, `cubic` is `S⁽³⁾(v, v, ·)` and `quartic` is
/// `S⁽⁴⁾(v, v, v, ·)`, the convention of [`crate::DirectionalProduct`].
#[derive(Debug, Clone)]
pub struct Jet {
    pub value: Vec<f64>,
    pub cubic: Vec<f64>,
    pub quartic: Vec<f64>,
}

/// An action evaluated at a fixed stationary point of a finite chart.
pub trait ActionChart {
    fn dimension(&self) -> usize;
    fn source(&self) -> JetSource;
    fn gradient(&mut self) -> NloResult<Vec<f64>>;
    fn directional(&mut self, v: &[f64]) -> NloResult<Jet>;
}

/// Amplitude value and its first two derivatives in the ambient chart.
#[derive(Debug, Clone)]
pub struct Amplitude {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Mat,
}

impl Amplitude {
    /// Unit amplitude: only the action vertices contribute.
    pub fn constant(n: usize) -> Self {
        Self {
            value: 1.0,
            gradient: vec![0.0; n],
            hessian: zeros(n, n),
        }
    }

    /// Product `(dl·c)(dr·c)` of two affine flux factors. A negative product
    /// is legal: the relative derivatives do not depend on its overall sign.
    pub fn affine_flux(left: f64, right: f64, dl: &[f64], dr: &[f64]) -> NloResult<Self> {
        let n = dl.len();
        check_vec(dl, n, "left flux gradient")?;
        check_vec(dr, n, "right flux gradient")?;
        let value = left * right;
        if !value.is_finite() || value == 0.0 {
            return Err(NloRefusal::Amplitude);
        }
        let gradient = (0..n).map(|i| left * dr[i] + right * dl[i]).collect();
        let hessian = (0..n)
            .map(|i| (0..n).map(|j| dl[i] * dr[j] + dr[i] * dl[j]).collect())
            .collect();
        Ok(Self {
            value,
            gradient,
            hessian,
        })
    }
}

/// Tolerances and contour policy.
#[derive(Debug, Clone, Copy)]
pub struct NloOptions {
    /// Declared number of negative retained modes.
    pub expected_negative: usize,
    /// Accept jets of a surrogate posterior mean.
    pub allow_surrogate_mean: bool,
    pub stationary_atol: f64,
    pub spectral_atol: f64,
    pub spectral_rtol: f64,
    pub symmetry_rtol: f64,
}

impl Default for NloOptions {
    fn default() -> Self {
        Self {
            expected_negative: 0,
            allow_surrogate_mean: false,
            stationary_atol: 1e-9,
            spectral_atol: 1e-13,
            spectral_rtol: 1e-10,
            symmetry_rtol: 1e-10,
        }
    }
}

/// The five Wick terms of `Γ`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NloTerms {
    pub quartic: f64,
    pub sunset: f64,
    pub tadpole: f64,
    pub amplitude: f64,
    pub mixed: f64,
}

impl NloTerms {
    pub fn array(self) -> [f64; 5] {
        [
            self.quartic,
            self.sunset,
            self.tadpole,
            self.amplitude,
            self.mixed,
        ]
    }

    pub fn total(self) -> f64 {
        self.array().iter().sum()
    }
}

/// Numerical diagnostics of one contraction. They are not interval bounds.
#[derive(Debug, Clone)]
pub struct NloDiagnostics {
    pub ambient: usize,
    pub retained: usize,
    pub tangent_gradient: f64,
    pub eigenvalues: Vec<f64>,
    pub spectral_gap: f64,
    pub inverse_condition: f64,
    pub directional_calls: usize,
    pub covariance: Mat,
    pub signed_contour: bool,
    pub source: JetSource,
    /// Frobenius norm of `H_r U − U Λ`.
    pub eigen_residual: f64,
}

#[derive(Debug, Clone)]
pub struct ProjectedNlo {
    pub terms: NloTerms,
    pub diagnostics: NloDiagnostics,
}

impl ProjectedNlo {
    /// `(ln(1 + ħΓ), ħΓ)`: the linear and cumulant log corrections, refused
    /// outside `|ħΓ| < 1`.
    pub fn rate_factors(&self, hbar: f64) -> NloResult<(f64, f64)> {
        let x = hbar * self.terms.total();
        if !hbar.is_finite() || hbar <= 0.0 || !x.is_finite() || x.abs() >= 1.0 {
            return Err(NloRefusal::ExpansionDisk(x));
        }
        Ok((rgsafemath_core::ln1p_certified(x), x))
    }
}

fn zeros(n: usize, m: usize) -> Mat {
    vec![vec![0.0; m]; n]
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn axpy(dst: &mut [f64], alpha: f64, src: &[f64]) {
    for (x, y) in dst.iter_mut().zip(src) {
        *x += alpha * y;
    }
}

fn mv(a: &Mat, x: &[f64]) -> Vec<f64> {
    a.iter().map(|row| dot(row, x)).collect()
}

fn tv(a: &Mat, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; a.first().map_or(0, Vec::len)];
    for (row, &v) in a.iter().zip(x) {
        axpy(&mut y, v, row);
    }
    y
}

fn check_vec(a: &[f64], n: usize, what: &'static str) -> NloResult<()> {
    if a.len() != n {
        return Err(NloRefusal::Shape(what));
    }
    if !a.iter().all(|x| x.is_finite()) {
        return Err(NloRefusal::NonFinite(what));
    }
    Ok(())
}

fn check_mat(a: &Mat, n: usize, m: usize, what: &'static str) -> NloResult<()> {
    if a.len() != n {
        return Err(NloRefusal::Shape(what));
    }
    a.iter().try_for_each(|row| check_vec(row, m, what))
}

fn symmetric(a: &Mat, rtol: f64) -> bool {
    (0..a.len()).all(|i| {
        (0..i).all(|j| (a[i][j] - a[j][i]).abs() <= 1e-13 + rtol * a[i][j].abs().max(a[j][i].abs()))
    })
}

fn check_basis(z: &Mat, n: usize) -> NloResult<()> {
    let r = z.len();
    if r == 0 || r > n {
        return Err(NloRefusal::Projection);
    }
    check_mat(z, r, n, "tangent columns")?;
    for i in 0..r {
        for j in 0..=i {
            let expected = if i == j { 1.0 } else { 0.0 };
            if (dot(&z[i], &z[j]) - expected).abs() > 1e-10 {
                return Err(NloRefusal::Projection);
            }
        }
    }
    Ok(())
}

/// Ascending eigenpairs of a symmetric matrix through the crate eigensolver,
/// with the Frobenius residual of the decomposition.
fn eigh(a: &Mat) -> NloResult<(Vec<f64>, Mat, f64)> {
    let n = a.len();
    let scale = a.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
    if scale == 0.0 {
        return Err(NloRefusal::Singular(0.0));
    }
    let flat: Vec<f64> = a.iter().flatten().copied().collect();
    let (values, vectors) = linalg::eigh(&flat, n).map_err(|_| NloRefusal::Eigen)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let eval: Vec<f64> = order.iter().map(|&i| values[i]).collect();
    let columns: Mat = order
        .iter()
        .map(|&col| (0..n).map(|row| vectors[row * n + col]).collect())
        .collect();
    let residual = columns
        .iter()
        .zip(&eval)
        .map(|(column, &lambda)| {
            let mut res = mv(a, column);
            axpy(&mut res, -lambda, column);
            dot(&res, &res)
        })
        .sum::<f64>()
        .sqrt();
    if !residual.is_finite() || residual > 1e-10 * scale * n as f64 {
        return Err(NloRefusal::Eigen);
    }
    Ok((eval, columns, residual))
}

fn checked_jet(action: &mut impl ActionChart, v: &[f64], calls: &mut usize) -> NloResult<Jet> {
    let jet = action.directional(v)?;
    *calls += 1;
    let n = action.dimension();
    check_vec(&jet.value, n, "H v")?;
    check_vec(&jet.cubic, n, "S3(v,v,·)")?;
    check_vec(&jet.quartic, n, "S4(v,v,v,·)")?;
    Ok(jet)
}

/// Contract the five NLO Wick terms on the integrated tangent columns `z`.
pub fn projected_nlo(
    action: &mut impl ActionChart,
    z: &Mat,
    amplitude: &Amplitude,
    options: NloOptions,
) -> NloResult<ProjectedNlo> {
    let source = action.source();
    if source != JetSource::Analytic
        && !(options.allow_surrogate_mean && source == JetSource::SurrogateMean)
    {
        return Err(NloRefusal::Source(source));
    }
    let n = action.dimension();
    let r = z.len();
    if ![
        options.stationary_atol,
        options.spectral_atol,
        options.spectral_rtol,
        options.symmetry_rtol,
    ]
    .iter()
    .all(|x| x.is_finite() && *x >= 0.0)
    {
        return Err(NloRefusal::Shape("tolerances"));
    }
    check_basis(z, n)?;
    let gradient = action.gradient()?;
    check_vec(&gradient, n, "gradient")?;
    let tangent_gradient = norm(&mv(z, &gradient));
    if !tangent_gradient.is_finite() || tangent_gradient > options.stationary_atol {
        return Err(NloRefusal::Nonstationary(tangent_gradient));
    }
    if !amplitude.value.is_finite() || amplitude.value == 0.0 {
        return Err(NloRefusal::Amplitude);
    }
    check_vec(&amplitude.gradient, n, "amplitude gradient")?;
    check_mat(&amplitude.hessian, n, n, "amplitude Hessian")?;
    if !symmetric(&amplitude.hessian, options.symmetry_rtol) {
        return Err(NloRefusal::Amplitude);
    }

    let mut calls = 0;
    let mut h = zeros(r, r);
    for j in 0..r {
        let jet = checked_jet(action, &z[j], &mut calls)?;
        for i in 0..r {
            h[i][j] = dot(&z[i], &jet.value);
        }
    }
    check_mat(&h, r, r, "projected Hessian")?;
    if !symmetric(&h, options.symmetry_rtol) {
        return Err(NloRefusal::AsymmetricHessian);
    }
    for i in 0..r {
        for j in 0..i {
            let mean = 0.5 * (h[i][j] + h[j][i]);
            h[i][j] = mean;
            h[j][i] = mean;
        }
    }
    let (eval, u, eigen_residual) = eigh(&h)?;
    let gap = eval.iter().fold(f64::INFINITY, |m, x| m.min(x.abs()));
    let largest = eval.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if gap <= options.spectral_atol + options.spectral_rtol * largest {
        return Err(NloRefusal::Singular(gap));
    }
    let negative = eval.iter().filter(|&&x| x < 0.0).count();
    if negative != options.expected_negative {
        return Err(NloRefusal::Inertia {
            found: negative,
            expected: options.expected_negative,
        });
    }
    let signs: Vec<f64> = eval.iter().map(|x| x.signum()).collect();
    let l: Mat = (0..r)
        .map(|i| {
            let mut v = tv(z, &u[i]);
            let inv = 1.0 / eval[i].abs().sqrt();
            v.iter_mut().for_each(|x| *x *= inv);
            v
        })
        .collect();
    let mut covariance = zeros(n, n);
    for (i, row) in covariance.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            *entry = (0..r).map(|k| signs[k] * l[k][i] * l[k][j]).sum();
        }
    }

    let jets: Vec<Jet> = l
        .iter()
        .map(|v| checked_jet(action, v, &mut calls))
        .collect::<NloResult<_>>()?;
    let mut trace_vec = vec![0.0; n];
    for i in 0..r {
        axpy(&mut trace_vec, signs[i], &jets[i].cubic);
    }
    let trace = mv(&l, &trace_vec);
    let signed_square = |v: &[f64]| -> f64 { v.iter().zip(&signs).map(|(x, s)| s * x * x).sum() };
    let tadpole = signed_square(&trace) / 8.0;
    let (mut quartic, mut sunset) = (0.0, 0.0);
    for i in 0..r {
        sunset += signed_square(&mv(&l, &jets[i].cubic));
        quartic += dot(&l[i], &jets[i].quartic);
        for j in 0..i {
            let mut plus = l[i].clone();
            axpy(&mut plus, 1.0, &l[j]);
            let mut minus = l[i].clone();
            axpy(&mut minus, -1.0, &l[j]);
            let jp = checked_jet(action, &plus, &mut calls)?;
            let jm = checked_jet(action, &minus, &mut calls)?;
            let cubic: Vec<f64> = jp
                .cubic
                .iter()
                .zip(&jm.cubic)
                .map(|(p, m)| 0.25 * (p - m))
                .collect();
            sunset += 2.0 * signs[i] * signs[j] * signed_square(&mv(&l, &cubic));
            let mixed4: Vec<f64> = jp
                .quartic
                .iter()
                .zip(&jm.quartic)
                .zip(&jets[j].quartic)
                .map(|((p, m), b)| (p - m - 2.0 * b) / 6.0)
                .collect();
            quartic += 2.0 * signs[i] * signs[j] * dot(&l[j], &mixed4);
        }
    }
    let amplitude_term = (0..n)
        .map(|i| dot(&amplitude.hessian[i], &covariance[i]))
        .sum::<f64>()
        / (2.0 * amplitude.value);
    let mixed = -(0..r)
        .map(|i| signs[i] * dot(&l[i], &amplitude.gradient) * trace[i])
        .sum::<f64>()
        / (2.0 * amplitude.value);
    let terms = NloTerms {
        quartic: -quartic / 8.0,
        sunset: sunset / 12.0,
        tadpole,
        amplitude: amplitude_term,
        mixed,
    };
    if !terms.total().is_finite() {
        return Err(NloRefusal::NonFinite("Wick contraction"));
    }
    Ok(ProjectedNlo {
        terms,
        diagnostics: NloDiagnostics {
            ambient: n,
            retained: r,
            tangent_gradient,
            eigenvalues: eval,
            spectral_gap: gap,
            inverse_condition: gap / largest,
            directional_calls: calls,
            covariance,
            signed_contour: negative > 0,
            source,
            eigen_residual,
        },
    })
}

/// Affine constraint `C c = b`: an orthonormal nullspace and the
/// minimum-norm lift, from twice-reorthogonalized Gram–Schmidt.
#[derive(Debug, Clone)]
pub struct BoundaryChart {
    pub tangent: Mat,
    rows: Mat,
    lower: Mat,
    n: usize,
}

impl BoundaryChart {
    pub fn new(c: &Mat, n: usize) -> NloResult<Self> {
        let m = c.len();
        if m >= n || n == 0 {
            return Err(NloRefusal::BoundaryRank);
        }
        check_mat(c, m, n, "boundary rows")?;
        let mut rows: Mat = Vec::with_capacity(m);
        let mut lower = zeros(m, m);
        for (i, row) in c.iter().enumerate() {
            let mut v = row.clone();
            let scale = norm(&v);
            if scale == 0.0 || !scale.is_finite() {
                return Err(NloRefusal::BoundaryRank);
            }
            for _ in 0..2 {
                for j in 0..i {
                    let t = dot(&v, &rows[j]);
                    lower[i][j] += t;
                    axpy(&mut v, -t, &rows[j]);
                }
            }
            let d = norm(&v);
            if !d.is_finite() || d <= 1e-12 * scale {
                return Err(NloRefusal::BoundaryRank);
            }
            lower[i][i] = d;
            v.iter_mut().for_each(|y| *y /= d);
            rows.push(v);
        }
        let mut tangent: Mat = Vec::with_capacity(n - m);
        for i in 0..n {
            let mut v = vec![0.0; n];
            v[i] = 1.0;
            for _ in 0..2 {
                for b in rows.iter().chain(tangent.iter()) {
                    let t = dot(&v, b);
                    axpy(&mut v, -t, b);
                }
            }
            let d = norm(&v);
            if d > 1e-10 {
                v.iter_mut().for_each(|x| *x /= d);
                tangent.push(v);
            }
        }
        if tangent.len() != n - m {
            return Err(NloRefusal::BoundaryRank);
        }
        check_basis(&tangent, n)?;
        Ok(Self {
            tangent,
            rows,
            lower,
            n,
        })
    }

    /// Minimum-norm `c` with `C c = b`.
    pub fn lift(&self, b: &[f64]) -> NloResult<Vec<f64>> {
        let m = self.rows.len();
        check_vec(b, m, "boundary values")?;
        let mut y = vec![0.0; m];
        for i in 0..m {
            y[i] = (b[i] - dot(&self.lower[i][..i], &y[..i])) / self.lower[i][i];
        }
        let mut c = vec![0.0; self.n];
        for (yi, row) in y.iter().zip(&self.rows) {
            axpy(&mut c, *yi, row);
        }
        check_vec(&c, self.n, "boundary lift")?;
        Ok(c)
    }

    /// `lift(b) + Σ u_k t_k`.
    pub fn coefficients(&self, b: &[f64], u: &[f64]) -> NloResult<Vec<f64>> {
        check_vec(u, self.tangent.len(), "tangent coordinates")?;
        let mut c = self.lift(b)?;
        for (x, v) in u.iter().zip(&self.tangent) {
            axpy(&mut c, *x, v);
        }
        Ok(c)
    }
}

/// Kinetic `cᵀ K c / 2` plus quadrature-weighted node actions. Each map sends
/// coefficient perturbations to a mass-weighted physical node perturbation,
/// and node jets return through the map's adjoint.
pub struct SampledAction<'a> {
    kinetic: Mat,
    kinetic_gradient: Vec<f64>,
    maps: Vec<Mat>,
    weights: Vec<f64>,
    nodes: Vec<Box<dyn ActionChart + 'a>>,
    node_indices: Vec<usize>,
}

impl<'a> SampledAction<'a> {
    pub fn new(
        kinetic: Mat,
        coefficients: &[f64],
        maps: Vec<Mat>,
        weights: Vec<f64>,
        nodes: Vec<Box<dyn ActionChart + 'a>>,
        node_indices: Vec<usize>,
    ) -> NloResult<Self> {
        let n = coefficients.len();
        let nq = weights.len();
        if n == 0 || nq == 0 || nodes.is_empty() || maps.len() != nq || node_indices.len() != nq {
            return Err(NloRefusal::Shape("sampled action"));
        }
        check_vec(coefficients, n, "coefficients")?;
        check_mat(&kinetic, n, n, "kinetic stiffness")?;
        if !symmetric(&kinetic, 1e-10) {
            return Err(NloRefusal::AsymmetricHessian);
        }
        check_vec(&weights, nq, "weights")?;
        for i in 0..nq {
            if weights[i] <= 0.0 || node_indices[i] >= nodes.len() {
                return Err(NloRefusal::Shape("node weight or index"));
            }
            let d = nodes[node_indices[i]].dimension();
            if d == 0 {
                return Err(NloRefusal::Shape("node dimension"));
            }
            check_mat(&maps[i], d, n, "basis map")?;
        }
        let kinetic_gradient = mv(&kinetic, coefficients);
        Ok(Self {
            kinetic,
            kinetic_gradient,
            maps,
            weights,
            nodes,
            node_indices,
        })
    }
}

impl ActionChart for SampledAction<'_> {
    fn dimension(&self) -> usize {
        self.kinetic_gradient.len()
    }

    fn source(&self) -> JetSource {
        let mut source = JetSource::Analytic;
        for node in &self.nodes {
            match node.source() {
                JetSource::FiniteDifference => return JetSource::FiniteDifference,
                JetSource::HvpOnly => source = JetSource::HvpOnly,
                JetSource::SurrogateMean if source == JetSource::Analytic => {
                    source = JetSource::SurrogateMean
                }
                _ => {}
            }
        }
        source
    }

    fn gradient(&mut self) -> NloResult<Vec<f64>> {
        let mut g = self.kinetic_gradient.clone();
        for i in 0..self.maps.len() {
            let node = &mut self.nodes[self.node_indices[i]];
            let x = node.gradient()?;
            check_vec(&x, node.dimension(), "node gradient")?;
            axpy(&mut g, self.weights[i], &tv(&self.maps[i], &x));
        }
        Ok(g)
    }

    fn directional(&mut self, v: &[f64]) -> NloResult<Jet> {
        let n = self.dimension();
        check_vec(v, n, "coefficient direction")?;
        let mut out = Jet {
            value: mv(&self.kinetic, v),
            cubic: vec![0.0; n],
            quartic: vec![0.0; n],
        };
        for i in 0..self.maps.len() {
            let node = &mut self.nodes[self.node_indices[i]];
            let map = &self.maps[i];
            let jet = node.directional(&mv(map, v))?;
            for (dst, src) in [
                (&mut out.value, &jet.value),
                (&mut out.cubic, &jet.cubic),
                (&mut out.quartic, &jet.quartic),
            ] {
                check_vec(src, node.dimension(), "node jet component")?;
                axpy(dst, self.weights[i], &tv(map, src));
            }
        }
        Ok(out)
    }
}

/// Two chirped arcs with shared endpoint vectors and independent sine modes.
///
/// Coordinates are `[x0, x1, arcA modes…, arcB modes…]`, each a vector of
/// `d` mass-weighted coordinates. Kinetic terms carry `w/J`, node potentials
/// `w J`, each exactly once.
#[derive(Debug, Clone)]
pub struct PinnedBasis {
    pub kinetic: Mat,
    pub maps: Vec<Mat>,
    pub weights: Vec<f64>,
    endpoint_maps: [Mat; 4],
    jacobian_end: [f64; 4],
    d: usize,
}

impl PinnedBasis {
    pub fn new(d: usize, modes: [usize; 2], jacobians: [&[f64]; 2]) -> NloResult<Self> {
        if d == 0 {
            return Err(NloRefusal::Shape("physical dimension"));
        }
        let n = (2 + modes[0] + modes[1]) * d;
        let mut kinetic = zeros(n, n);
        let mut maps = Vec::new();
        let mut weights = Vec::new();
        let mut endpoint_maps: [Mat; 4] = std::array::from_fn(|_| zeros(d, n));
        let mut jacobian_end = [0.0; 4];
        let root2 = std::f64::consts::SQRT_2;
        for leg in 0..2 {
            let nj = jacobians[leg].len();
            let ns = modes[leg];
            if ns == 0 || nj < 2 * ns + 1 {
                return Err(NloRefusal::Shape("segment quadrature"));
            }
            check_vec(jacobians[leg], nj, "chirp Jacobian")?;
            let step = 1.0 / (nj - 1) as f64;
            let first_mode = 2 + if leg == 0 { 0 } else { modes[0] };
            for (i, &jac) in jacobians[leg].iter().enumerate() {
                if jac <= 0.0 {
                    return Err(NloRefusal::Shape("nonpositive chirp Jacobian"));
                }
                let u = i as f64 * step;
                let end_node = i == 0 || i + 1 == nj;
                let w = if end_node { 0.5 * step } else { step };
                let mut b = zeros(d, n);
                let mut db = zeros(d, n);
                for a in 0..d {
                    b[a][leg * d + a] = 1.0 - u;
                    b[a][(1 - leg) * d + a] = u;
                    db[a][leg * d + a] = -1.0;
                    db[a][(1 - leg) * d + a] = 1.0;
                    for k in 0..ns {
                        let freq = (k + 1) as f64 * std::f64::consts::PI;
                        let col = (first_mode + k) * d + a;
                        b[a][col] = if end_node {
                            0.0
                        } else {
                            root2 * rgsafemath_core::sin_certified(freq * u)
                        };
                        db[a][col] = root2 * freq * rgsafemath_core::cos_certified(freq * u);
                    }
                }
                for row in &db {
                    for p in 0..n {
                        if row[p] == 0.0 {
                            continue;
                        }
                        for q in 0..n {
                            kinetic[p][q] += w / jac * row[p] * row[q];
                        }
                    }
                }
                if end_node {
                    let e = 2 * leg + usize::from(i != 0);
                    endpoint_maps[e] = db.clone();
                    jacobian_end[e] = jac;
                }
                maps.push(b);
                weights.push(w * jac);
            }
        }
        Ok(Self {
            kinetic,
            maps,
            weights,
            endpoint_maps,
            jacobian_end,
            d,
        })
    }

    /// Endpoint hyperplanes `n0·x0 = b0`, `n1·x1 = b1`; the values go to
    /// [`BoundaryChart::lift`]. Tangential endpoint fluctuations stay integrated.
    pub fn chart(&self, n0: &[f64], n1: &[f64]) -> NloResult<BoundaryChart> {
        check_vec(n0, self.d, "normal0")?;
        check_vec(n1, self.d, "normal1")?;
        let n = self.kinetic.len();
        let mut c = zeros(2, n);
        c[0][..self.d].copy_from_slice(n0);
        c[1][self.d..2 * self.d].copy_from_slice(n1);
        BoundaryChart::new(&c, n)
    }

    /// Flux amplitude of fixed planar dividing surfaces at fixed arc times:
    /// the product of the signed normal-momentum sums at each surface.
    pub fn flux_amplitude(
        &self,
        coefficients: &[f64],
        n0: &[f64],
        n1: &[f64],
    ) -> NloResult<Amplitude> {
        let n = self.kinetic.len();
        check_vec(coefficients, n, "coefficients")?;
        check_vec(n0, self.d, "normal0")?;
        check_vec(n1, self.d, "normal1")?;
        let mut dl = vec![0.0; n];
        let mut dr = vec![0.0; n];
        for e in [0, 3] {
            axpy(
                &mut dl,
                1.0 / self.jacobian_end[e],
                &tv(&self.endpoint_maps[e], n0),
            );
        }
        for e in [1, 2] {
            axpy(
                &mut dr,
                1.0 / self.jacobian_end[e],
                &tv(&self.endpoint_maps[e], n1),
            );
        }
        Amplitude::affine_flux(dot(&dl, coefficients), dot(&dr, coefficients), &dl, &dr)
    }
}

/// A [`Pes`] at a fixed point, with the jet provenance stated by the caller.
pub struct SurfaceChart<P: Pes> {
    pub pes: P,
    pub x: Vec<f64>,
    pub source: JetSource,
    pub phase: Phase,
}

impl<P: Pes> ActionChart for SurfaceChart<P> {
    fn dimension(&self) -> usize {
        self.x.len()
    }

    fn source(&self) -> JetSource {
        if self.pes.has_directional_second_derivative() {
            self.source
        } else {
            JetSource::HvpOnly
        }
    }

    fn gradient(&mut self) -> NloResult<Vec<f64>> {
        self.pes.set_phase(self.phase);
        let n = self.x.len();
        self.pes
            .try_evaluate(&self.x, 1, n, 1)
            .map_err(|e| NloRefusal::Jet(e.to_string()))?
            .gradient
            .ok_or(NloRefusal::Shape("surface returned no gradient"))
    }

    fn directional(&mut self, v: &[f64]) -> NloResult<Jet> {
        self.pes.set_phase(self.phase);
        let product = self
            .pes
            .directional(&self.x, v)
            .map_err(|e| NloRefusal::Jet(e.to_string()))?;
        Ok(Jet {
            value: product.value,
            cubic: product.cubic,
            quartic: product.quartic,
        })
    }
}

#[cfg(test)]
#[path = "projected_nlo_fixture.rs"]
mod fixture;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::{DirectionalProduct, PesDeriv};
    use crate::SiError;

    fn rows(a: &[f64], n: usize) -> Mat {
        a.chunks(n).map(<[f64]>::to_vec).collect()
    }

    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a:.17e} != {b:.17e}");
    }

    fn close_all(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).for_each(|(x, y)| close(*x, *y, tol));
    }

    #[derive(Clone)]
    struct Polynomial {
        h: Mat,
        t: Vec<f64>,
        q: Vec<f64>,
        g: Vec<f64>,
        source: JetSource,
    }

    impl ActionChart for Polynomial {
        fn dimension(&self) -> usize {
            self.g.len()
        }
        fn source(&self) -> JetSource {
            self.source
        }
        fn gradient(&mut self) -> NloResult<Vec<f64>> {
            Ok(self.g.clone())
        }
        fn directional(&mut self, v: &[f64]) -> NloResult<Jet> {
            let n = self.dimension();
            let mut jet = Jet {
                value: vec![0.0; n],
                cubic: vec![0.0; n],
                quartic: vec![0.0; n],
            };
            for i in 0..n {
                jet.value[i] = dot(&self.h[i], v);
                for k in 0..n {
                    for l in 0..n {
                        jet.cubic[i] += self.t[(i * n + k) * n + l] * v[k] * v[l];
                        for m in 0..n {
                            jet.quartic[i] +=
                                self.q[((i * n + k) * n + l) * n + m] * v[k] * v[l] * v[m];
                        }
                    }
                }
            }
            Ok(jet)
        }
    }

    fn phase2(h: &[f64]) -> Polynomial {
        Polynomial {
            h: rows(h, 4),
            t: fixture::T.to_vec(),
            q: fixture::Q.to_vec(),
            g: vec![0.0; 4],
            source: JetSource::Analytic,
        }
    }

    fn phase2_amplitude() -> Amplitude {
        Amplitude {
            value: fixture::A0,
            gradient: fixture::A.to_vec(),
            hessian: rows(fixture::B, 4),
        }
    }

    fn flat(m: Mat) -> Vec<f64> {
        m.into_iter().flatten().collect()
    }

    #[test]
    fn positive_projection_matches_every_wick_pairing() {
        let r = projected_nlo(
            &mut phase2(fixture::H),
            &rows(fixture::Z, 4),
            &phase2_amplitude(),
            NloOptions::default(),
        )
        .unwrap();
        close_all(&r.terms.array(), fixture::EXPECTED, 2e-13);
        close_all(&flat(r.diagnostics.covariance), fixture::G, 2e-14);
        assert_eq!(r.diagnostics.directional_calls, 12);
        assert!(!r.diagnostics.signed_contour);
    }

    #[test]
    fn a_negative_mode_is_contracted_only_when_declared() {
        let mut action = phase2(fixture::HS);
        let z = rows(fixture::Z, 4);
        assert_eq!(
            projected_nlo(&mut action, &z, &phase2_amplitude(), NloOptions::default()).unwrap_err(),
            NloRefusal::Inertia {
                found: 1,
                expected: 0
            }
        );
        let options = NloOptions {
            expected_negative: 1,
            ..NloOptions::default()
        };
        let r = projected_nlo(&mut action, &z, &phase2_amplitude(), options).unwrap();
        close_all(&r.terms.array(), fixture::SIGNED, 2e-13);
        close_all(&flat(r.diagnostics.covariance), fixture::GS, 2e-14);
        assert!(r.diagnostics.signed_contour);
    }

    #[test]
    fn a_rotated_tangent_basis_leaves_every_term_unchanged() {
        let z = rows(fixture::Z, 4);
        let (c, s) = (0.6_f64, 0.8_f64);
        let mut rotated = z.clone();
        for k in 0..4 {
            rotated[0][k] = c * z[0][k] - s * z[2][k];
            rotated[2][k] = s * z[0][k] + c * z[2][k];
        }
        let base = projected_nlo(
            &mut phase2(fixture::H),
            &z,
            &phase2_amplitude(),
            NloOptions::default(),
        )
        .unwrap();
        let turned = projected_nlo(
            &mut phase2(fixture::H),
            &rotated,
            &phase2_amplitude(),
            NloOptions::default(),
        )
        .unwrap();
        close_all(&base.terms.array(), &turned.terms.array(), 1e-12);
    }

    #[test]
    fn refusals_cover_source_stationarity_amplitude_projection_disk_and_gap() {
        let z = rows(fixture::Z, 4);
        let mut action = phase2(fixture::H);
        let amp = phase2_amplitude();
        let options = NloOptions::default();
        for source in [
            JetSource::HvpOnly,
            JetSource::FiniteDifference,
            JetSource::SurrogateMean,
        ] {
            action.source = source;
            assert_eq!(
                projected_nlo(&mut action, &z, &amp, options).unwrap_err(),
                NloRefusal::Source(source)
            );
        }
        let surrogate = projected_nlo(
            &mut action,
            &z,
            &amp,
            NloOptions {
                allow_surrogate_mean: true,
                ..options
            },
        )
        .unwrap();
        assert_eq!(surrogate.diagnostics.source, JetSource::SurrogateMean);
        action.source = JetSource::Analytic;
        action.g = z[0].clone();
        assert!(matches!(
            projected_nlo(&mut action, &z, &amp, options),
            Err(NloRefusal::Nonstationary(_))
        ));
        action.g = vec![0.0; 4];
        let mut zero = amp.clone();
        zero.value = 0.0;
        assert_eq!(
            projected_nlo(&mut action, &z, &zero, options).unwrap_err(),
            NloRefusal::Amplitude
        );
        let mut bad = z.clone();
        bad[0][0] *= 2.0;
        assert_eq!(
            projected_nlo(&mut action, &bad, &amp, options).unwrap_err(),
            NloRefusal::Projection
        );
        let r = projected_nlo(&mut action, &z, &amp, options).unwrap();
        assert!(r.rate_factors(10.0).is_err());
        assert!(r.rate_factors(0.1).is_ok());
        action.h = zeros(4, 4);
        assert!(matches!(
            projected_nlo(&mut action, &z, &amp, options),
            Err(NloRefusal::Singular(_))
        ));
    }

    #[test]
    fn the_boundary_lift_meets_its_rows_and_refuses_dependent_ones() {
        let c = vec![vec![2.0, 1.0, 0.0, 0.0], vec![1.0, 3.0, 1.0, 0.0]];
        let b = [0.7, -0.42];
        let chart = BoundaryChart::new(&c, 4).unwrap();
        let x = chart.coefficients(&b, &[0.8, 1.4]).unwrap();
        for i in 0..2 {
            close(dot(&c[i], &x), b[i], 1e-14);
            for v in &chart.tangent {
                close(dot(&c[i], v), 0.0, 1e-14);
            }
        }
        assert_eq!(
            BoundaryChart::new(&vec![vec![1.0, 2.0, 3.0], vec![2.0, 4.0, 6.0]], 3).unwrap_err(),
            NloRefusal::BoundaryRank
        );
    }

    #[test]
    fn a_signed_affine_flux_has_the_product_derivatives() {
        let p = Amplitude::affine_flux(-2.0, 3.0, &[0.5, 1.3], &[0.6, -0.2]).unwrap();
        assert_eq!(p.value, -6.0);
        close_all(&p.gradient, &[0.3, 4.3], 1e-14);
        close_all(&p.hessian[0], &[0.6, 0.68], 1e-14);
        close_all(&p.hessian[1], &[0.68, -0.52], 1e-14);
    }

    #[test]
    fn two_pinned_chirped_arcs_contract_with_tangential_endpoints() {
        let a = [1.0; 5];
        let b = [1.4; 5];
        let basis = PinnedBasis::new(2, [1, 1], [&a, &b]).unwrap();
        let normal = [1.0, 0.0];
        let chart = basis.chart(&normal, &normal).unwrap();
        assert_eq!(chart.tangent.len(), 6);
        let c = chart.coefficients(&[0.1, 1.1], &[0.0; 6]).unwrap();
        close_all(&c, fixture::PIN_C, 1e-14);
        let p = basis.flux_amplitude(&c, &normal, &normal).unwrap();
        close(p.value, fixture::PIN_FLUX[0], 1e-14);
        close_all(&p.gradient, fixture::PIN_GRAD, 1e-14);
        close_all(&flat(p.hessian.clone()), fixture::PIN_AMP_HESS, 1e-14);
        let n = basis.maps.len();
        let node = Polynomial {
            h: rows(fixture::PIN_H, 2),
            t: fixture::PIN_T.to_vec(),
            q: fixture::PIN_Q.to_vec(),
            g: vec![0.0; 2],
            source: JetSource::Analytic,
        };
        let nodes = (0..n)
            .map(|_| Box::new(node.clone()) as Box<dyn ActionChart>)
            .collect();
        let mut action = SampledAction::new(
            basis.kinetic,
            &c,
            basis.maps,
            basis.weights,
            nodes,
            (0..n).collect(),
        )
        .unwrap();
        let r = projected_nlo(&mut action, &chart.tangent, &p, NloOptions::default()).unwrap();
        close_all(&r.terms.array(), fixture::PIN_EXPECTED, 2e-12);
        close_all(&flat(r.diagnostics.covariance), fixture::PIN_COV, 2e-14);
        assert_eq!(r.diagnostics.directional_calls, 42);
    }

    struct Separable;
    const H: [f64; 2] = [2.0, 3.0];
    const T: [f64; 2] = [1.2, -0.4];
    const Q: [f64; 2] = [1.8, 0.9];

    impl Pes for Separable {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            assert_eq!(n_dof, 2);
            assert_eq!(xs.len(), 2 * n_geom);
            let mut energy = Vec::new();
            let mut gradient = Vec::new();
            let mut hessian = Vec::new();
            for x in xs.chunks(2) {
                energy.push(
                    (0..2)
                        .map(|i| {
                            H[i] * x[i].powi(2) / 2.0
                                + T[i] * x[i].powi(3) / 6.0
                                + Q[i] * x[i].powi(4) / 24.0
                        })
                        .sum(),
                );
                gradient.extend(
                    (0..2).map(|i| {
                        H[i] * x[i] + T[i] * x[i].powi(2) / 2.0 + Q[i] * x[i].powi(3) / 6.0
                    }),
                );
                hessian.extend([
                    H[0] + T[0] * x[0] + Q[0] * x[0].powi(2) / 2.0,
                    0.0,
                    0.0,
                    H[1] + T[1] * x[1] + Q[1] * x[1].powi(2) / 2.0,
                ]);
            }
            PesDeriv {
                energy,
                gradient: (deriv >= 1).then_some(gradient),
                hessian: (deriv >= 2).then_some(hessian),
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct {
                value: (0..2)
                    .map(|i| (H[i] + T[i] * x[i] + 0.5 * Q[i] * x[i].powi(2)) * v[i])
                    .collect(),
                cubic: (0..2)
                    .map(|i| (T[i] + Q[i] * x[i]) * v[i].powi(2))
                    .collect(),
                quartic: (0..2).map(|i| Q[i] * v[i].powi(3)).collect(),
                ops: 32,
                scale: 4.0,
            })
        }
    }

    #[test]
    fn a_surface_adapter_reproduces_the_separable_coefficients() {
        let mut point = SurfaceChart {
            pes: Separable,
            x: vec![0.0, 0.0],
            source: JetSource::Analytic,
            phase: Phase::Hill,
        };
        let z = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let r = projected_nlo(
            &mut point,
            &z,
            &Amplitude::constant(2),
            NloOptions::default(),
        )
        .unwrap();
        let quartic: f64 = (0..2).map(|i| -Q[i] / (8.0 * H[i].powi(2))).sum();
        let cubic: f64 = (0..2)
            .map(|i| 5.0 * T[i].powi(2) / (24.0 * H[i].powi(3)))
            .sum();
        close(r.terms.quartic, quartic, 1e-14);
        close(r.terms.sunset + r.terms.tadpole, cubic, 1e-14);
        assert_eq!(r.diagnostics.directional_calls, 6);
    }
}
