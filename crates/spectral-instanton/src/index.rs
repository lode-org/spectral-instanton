//! Saddle index and the lowest mode, from rgsaddle.
//!
//! [`index_at`] is the Lanczos index check added in `c0838c9e`. An index
//! that it cannot settle is refused, never returned as a count. The lowest
//! mode is a Lanczos estimate from [`MinModeSession`], with the Hessian
//! action supplied by the rgpot gate. Neither call diagonalises a dense
//! finite-difference Hessian.

use std::collections::VecDeque;
use std::f64::consts::SQRT_2;
use std::sync::Mutex;

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};
use rgsaddle::{
    index_at, IndexCheck, IndexReport, MinModeConfig, MinModeKind, MinModeSession, PointSurface,
    SaddleError,
};

use crate::error::SiError;
use crate::forcegate::RgpotGate;
use crate::galerkin::reorthogonalize;
use crate::linalg::{self, EPS};
use crate::pes::Pes;
use crate::spectral::ExternalMotion;

struct GateSurface<F> {
    gate: Mutex<RgpotGate<F>>,
}

impl<F> PointSurface for GateSurface<F>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let xs = x
            .as_slice()
            .ok_or_else(|| SaddleError::Invalid("index point is not contiguous".into()))?;
        let mut gate = self.gate.lock().unwrap_or_else(|err| err.into_inner());
        let (energy, gradient) = gate
            .one(xs)
            .map_err(|err| SaddleError::Invalid(err.to_string()))?;
        Ok((energy, Array1::from_vec(gradient)))
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        let xs = x
            .as_slice()
            .ok_or_else(|| SaddleError::Invalid("index point is not contiguous".into()))?;
        let dir = v
            .as_slice()
            .ok_or_else(|| SaddleError::Invalid("index direction is not contiguous".into()))?;
        let mut gate = self.gate.lock().unwrap_or_else(|err| err.into_inner());
        let product = gate
            .hvp(xs, dir)
            .map_err(|err| SaddleError::Invalid(err.to_string()))?;
        Ok(Some(Array1::from_vec(product)))
    }
}

fn take<F>(surface: GateSurface<F>) -> RgpotGate<F> {
    surface
        .gate
        .into_inner()
        .unwrap_or_else(|err| err.into_inner())
}

/// Motions of all atoms together that leave the energy as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FreeMotion {
    /// Something holds the atoms in place.
    Held,
    /// A periodic cell with this many coordinates per atom: it moves, but does
    /// not turn.
    Cell(usize),
    /// A free molecule with this many coordinates per atom.
    Molecule(usize),
}

impl FreeMotion {
    /// The motion that [`Pes::spatial_dimension`] and [`Pes::periodic`] declare.
    pub(crate) fn declared(spatial_dimension: Option<usize>, periodic: bool) -> Self {
        match spatial_dimension {
            None => Self::Held,
            Some(dimension) if periodic => Self::Cell(dimension),
            Some(dimension) => Self::Molecule(dimension),
        }
    }

    /// Orthonormal directions of these motions at `x`, one in each row.
    ///
    /// Atoms close to one line hardly move when they turn about it, and next to
    /// a linear saddle that small motion is a bend. A linear molecule bends as
    /// easily in every plane, while one that is bent for good turns freely and
    /// resists only a change of its angle. Such a rotation is therefore one of
    /// these motions only when its curvature is below that of the bend
    /// in the plane of the atoms, by more than errors of `noise` in the gradient
    /// can explain.
    fn directions(
        self,
        x: ArrayView1<f64>,
        noise: f64,
        gradient: impl Fn(ArrayView1<f64>) -> Result<Array1<f64>, SaddleError>,
    ) -> Result<Array2<f64>, SaddleError> {
        // Shortest and longest motion of an orthonormal rotation, as a ratio.
        const NEAR_A_LINE: f64 = 0.05;
        const ON_A_LINE: f64 = 1e-5;
        // Curvature of a free rotation against that of the bend. The ratio is at
        // least 1 next to a linear saddle, and 0 at a bent one.
        const FREE: f64 = 0.75;
        // Shortest bend by the longest rotation, for errors in the gradient.
        const LEAST_BEND: f64 = 0.01;
        let n = x.len();
        let (dimension, turns) = match self {
            Self::Held => return Ok(Array2::zeros((0, n))),
            Self::Cell(dimension) => (dimension, false),
            Self::Molecule(dimension) => (dimension, true),
        };
        let atoms = n / dimension;
        let mut rows: Vec<Array1<f64>> = (0..dimension)
            .map(|axis| {
                let size = (atoms as f64).sqrt().recip();
                Array1::from_shape_fn(n, |dof| if dof % dimension == axis { size } else { 0.0 })
            })
            .collect();
        let planes: Vec<(usize, usize)> = (0..dimension)
            .flat_map(|a| (0..a).map(move |b| (a, b)))
            .collect();
        if turns && !planes.is_empty() {
            let mut centred = x.to_owned();
            for row in &rows {
                centred.scaled_add(-row.dot(&x), row);
            }
            let turned = |vector: &Array1<f64>| -> Vec<Array1<f64>> {
                (planes.iter())
                    .map(|&(a, b)| {
                        Array1::from_shape_fn(n, |dof| match dof % dimension {
                            axis if axis == a => -vector[dof - a + b],
                            axis if axis == b => vector[dof - b + a],
                            _ => 0.0,
                        })
                    })
                    .collect()
            };
            let moved = turned(&centred);
            let count = planes.len();
            let gram: Vec<f64> = (moved.iter())
                .flat_map(|one| moved.iter().map(|other| one.dot(other)))
                .collect();
            let (squares, weights) =
                linalg::eigh(&gram, count).map_err(|err| SaddleError::Invalid(err.to_string()))?;
            let longest = squares[count - 1].max(0.0).sqrt();
            let combined = |vectors: &[Array1<f64>], column: usize| {
                let mut sum = Array1::<f64>::zeros(n);
                for (row, vector) in vectors.iter().enumerate() {
                    sum.scaled_add(weights[count * row + column], vector);
                }
                sum
            };
            let lengths: Vec<f64> = squares
                .iter()
                .map(|square| square.max(0.0).sqrt())
                .collect();
            let norm = |vector: &Array1<f64>| vector.dot(vector).sqrt();
            for (column, &length) in lengths.iter().enumerate() {
                if length <= ON_A_LINE * longest {
                    continue;
                }
                if length < NEAR_A_LINE * longest {
                    // Both are a curvature times the square of `length`.
                    let across = |vector: &Array1<f64>| combined(&turned(vector), column);
                    let force = gradient(x)?;
                    let turning = (norm(&across(&force)) + NOISE_BAR * noise) * length;
                    let off = -across(&across(&centred));
                    // Half a turn about the line reverses the bend, so the energy is
                    // even in its size. The force by the size is then linear in the
                    // square of the size, and two sizes give the curvature at `x`.
                    let size = 1.0 + (LEAST_BEND * longest / length).max(0.5);
                    let (_, along) = bent_line(x, off.view(), 1.0, dimension);
                    let here = force.dot(&along);
                    let (bent, along) = bent_line(x, off.view(), size, dimension);
                    let further = gradient(bent.view())?.dot(&along) / size;
                    let bending = (here + 2.0 * (further - here) / (size * size - 1.0)).abs();
                    if turning > FREE * bending {
                        continue;
                    }
                }
                rows.push(combined(&moved, column) / length);
            }
        }
        let mut directions = Array2::zeros((rows.len(), n));
        for (mut slot, row) in directions.rows_mut().into_iter().zip(&rows) {
            slot.assign(row);
        }
        Ok(directions)
    }
}

impl From<ExternalMotion> for FreeMotion {
    fn from(motion: ExternalMotion) -> Self {
        match motion {
            ExternalMotion::None => Self::Held,
            ExternalMotion::Periodic => Self::Cell(3),
            ExternalMotion::Molecule { .. } => Self::Molecule(3),
        }
    }
}

/// Atoms at `x` close to a line, with their distances `off` it times `scale`,
/// and the derivative of that by `scale`. Neighbours along the line keep their
/// distance, so that no stiff bond hides the force of a soft bend.
fn bent_line(
    x: ArrayView1<f64>,
    off: ArrayView1<f64>,
    scale: f64,
    dimension: usize,
) -> (Array1<f64>, Array1<f64>) {
    let mut bent = &x + &(&off * (scale - 1.0));
    let mut slope = off.to_owned();
    let along = &x - &off;
    let square = |vector: &[f64]| vector.iter().map(|v| v * v).sum::<f64>();
    let between = |vector: ArrayView1<f64>, a: usize, b: usize| -> Vec<f64> {
        (0..dimension)
            .map(|axis| vector[dimension * b + axis] - vector[dimension * a + axis])
            .collect()
    };
    let atoms = x.len() / dimension;
    let far = |from: usize| {
        let apart = |atom: &usize| square(&between(along.view(), from, *atom));
        (0..atoms).max_by(|a, b| apart(a).total_cmp(&apart(b)))
    };
    let Some(end) = far(0) else {
        return (bent, slope);
    };
    let place = |atom: usize| square(&between(along.view(), end, atom)).sqrt();
    let mut order: Vec<usize> = (0..atoms).collect();
    order.sort_by(|&a, &b| place(a).total_cmp(&place(b)));
    let mut shift = vec![(0.0, 0.0); dimension];
    for pair in order.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let gap = between(along.view(), a, b);
        let (long, wide) = (square(&gap), square(&between(off, a, b)));
        let left = long + wide * (1.0 - scale * scale);
        // Atoms side by side are no part of the chain.
        if wide < long && left > 0.0 {
            let stretch = (left / long).sqrt();
            for ((shift, change), gap) in shift.iter_mut().zip(&gap) {
                *shift += (stretch - 1.0) * gap;
                *change -= scale * wide / (long * stretch) * gap;
            }
        }
        for (axis, (shift, change)) in shift.iter().enumerate() {
            bent[dimension * b + axis] += shift;
            slope[dimension * b + axis] += change;
        }
    }
    (bent, slope)
}

/// A surface with the directions of its free motions, which an index check
/// leaves out.
struct Loose<'a, S> {
    surface: &'a S,
    free: Array2<f64>,
}

impl<S: PointSurface> PointSurface for Loose<'_, S> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        self.surface.eval(x)
    }

    fn hessian_vector(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Option<Array1<f64>>, SaddleError> {
        self.surface.hessian_vector(x, v)
    }

    fn excluded_modes(&self, _: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        Ok(self.free.clone())
    }
}

/// Steps of the differences that a noisy gradient gets after the first one, by
/// that one. The error that noise leaves in a curvature falls with the step.
const LONGER_STEPS: [f64; 2] = [10.0, 100.0];

/// Error of a curvature by the root mean square error that noise gives it. Six
/// modes without curvature spread over 3.5 of the latter.
const NOISE_BAR: f64 = 5.0;

/// `H v` for each column `v` of `modes`, from the gradients `step` away.
fn products<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    modes: ArrayView2<f64>,
    step: f64,
) -> Result<Array2<f64>, SiError> {
    let mut products = Array2::zeros(modes.raw_dim());
    for (mode, mut product) in modes.columns().into_iter().zip(products.columns_mut()) {
        let shift = &mode * step;
        let ahead = surface.eval((&x + &shift).view()).map_err(failed)?.1;
        let behind = surface.eval((&x - &shift).view()).map_err(failed)?.1;
        product.assign(&((ahead - behind) / (2.0 * step)));
    }
    if products.iter().any(|value| !value.is_finite()) {
        return Err(failed(SaddleError::NonFinite("index-check gradient")));
    }
    Ok(products)
}

/// Root mean square error that noise in the gradient gives an element of a
/// product with `step`, and the evaluations that this took. The products of one
/// mode with different steps differ by that noise. `twice` are those of `modes`
/// with twice the step.
fn product_noise<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    modes: ArrayView2<f64>,
    step: f64,
    twice: &Array2<f64>,
) -> Result<(f64, usize), SiError> {
    const FEWEST_DIFFERENCES: usize = 8;
    if modes.is_empty() {
        return Ok((0.0, 0));
    }
    let differences = FEWEST_DIFFERENCES.div_ceil(modes.len());
    // The error of a product falls with its step, so its weight is the square.
    let mut mean = twice.clone();
    let (mut weights, mut squares) = (4.0, 0.0);
    for multiple in 3..differences + 3 {
        let multiple = multiple as f64;
        let away = products(surface, x, modes, multiple * step)? - &mean;
        let weight = multiple * multiple;
        squares += weight * weights / (weight + weights) * away.map(|away| away * away).sum();
        weights += weight;
        mean.scaled_add(weight / weights, &away);
    }
    let noise = (squares / (differences * modes.len()) as f64).sqrt();
    Ok((noise, 2 * modes.ncols() * differences))
}

/// [`index_at`] with the modes of `motion` left out before the count: their
/// curvature is zero, so noise in the gradient alone would decide their sign.
///
/// The residuals of the report become error bars. They hold the noise of the
/// gradient, which is measured, and the change of the curvature with twice the
/// step. A mode whose bar contains the cutoff is measured again with longer
/// steps. One that is still open then stays in [`IndexReport::unresolved`]. Of
/// the steps that leave modes open, the report is that of the one whose widest
/// bar of an open mode is smallest.
///
/// A search that ran out of Hessian products can have missed a mode that it
/// does not list. It is [`SiError::UnresolvedMorse`].
pub(crate) fn counted_index<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    mut check: IndexCheck,
    motion: FreeMotion,
) -> Result<IndexReport, SiError> {
    if let FreeMotion::Cell(dimension) | FreeMotion::Molecule(dimension) = motion {
        if dimension == 0 || x.len() % dimension != 0 {
            return Err(SiError::value(format!(
                "{} coordinates are not {dimension} for each atom",
                x.len()
            )));
        }
    }
    let free = |noise: f64| {
        let gradient = |x: ArrayView1<f64>| Ok(surface.eval(x)?.1);
        motion.directions(x, noise, gradient).map_err(failed)
    };
    let mut loose = Loose {
        surface,
        free: free(0.0)?,
    };
    let mut best: Option<IndexReport> = None;
    let mut least = (true, f64::INFINITY);
    let (mut noise, mut evaluations) = (None, 0);
    let mut factors = VecDeque::from([1.0, LONGER_STEPS[0], LONGER_STEPS[1]]);
    while let Some(factor) = factors.pop_front() {
        let step = factor * check.step;
        let mut report = index_at(&loose, x, check.with_step(step)).map_err(failed)?;
        let ran_out = report.evaluations > 2 * check.max_actions;
        evaluations += report.evaluations;
        // The first step takes only the modes that decide the count.
        let listed = report.values.len();
        let below = (report.values).partition_point(|&value| value < check.negative);
        let probed = if best.is_none() {
            listed.min(below + 1)
        } else {
            listed
        };
        let modes = report.vectors.slice(s![.., ..probed]);
        let twice = products(surface, x, modes, 2.0 * step)?;
        evaluations += 2 * probed;
        if noise.is_none() {
            let (measured, calls) = product_noise(surface, x, modes, step, &twice)?;
            noise = Some(measured);
            evaluations += calls;
            // A product is the difference of two gradients by twice the step.
            let certain = free(SQRT_2 * step * measured)?;
            if certain.nrows() < loose.free.nrows() {
                loose.free = certain;
                factors.push_front(factor);
                continue;
            }
        }
        let changes = twice.columns().into_iter().zip(modes.columns());
        let changes: Vec<f64> = changes
            .zip(&report.values)
            .map(|((product, mode), value)| (mode.dot(&product) - value).abs())
            .chain(std::iter::repeat(0.0))
            .take(listed)
            .collect();
        let mut widest = 0.0f64;
        (report.negative, report.unresolved) = (0, 0);
        for ((bar, change), value) in (report.residuals.iter_mut().zip(changes)).zip(&report.values)
        {
            *bar = bar.max(NOISE_BAR * noise.unwrap_or(0.0) / factor) + change;
            if value + *bar < check.negative {
                report.negative += 1;
            } else if value - *bar < check.negative {
                report.unresolved += 1;
                widest = widest.max(*bar);
            }
        }
        let last = report.values.iter().zip(&report.residuals).next_back();
        let more = last.is_some_and(|(value, bar)| value - bar < check.negative)
            && listed < x.len() - loose.free.nrows();
        if ran_out {
            report.unresolved = report.unresolved.max(1);
        } else if more && check.lowest < 2 * listed {
            // The modes past the end of the list can be open as well.
            check = check.with_lowest(2 * listed);
            factors.push_front(factor);
            continue;
        }
        let settled = report.unresolved == 0;
        // Not the fewest open modes: with a short step, noise can lift a falling
        // mode so far that it looks settled, and wider bars then win.
        let open = (ran_out, widest);
        if best.is_none() || open < least {
            (best, least) = (Some(report), open);
        }
        if settled {
            break;
        }
    }
    let Some(mut report) = best else {
        return Err(SiError::runtime("an index check without a step"));
    };
    report.evaluations = evaluations;
    if least.0 && report.unresolved > 0 {
        return Err(open_index(&report, check));
    }
    Ok(report)
}

fn failed(err: SaddleError) -> SiError {
    SiError::runtime(format!("rgsaddle index: {err}"))
}

/// The refusal of a report with open modes. It names the listed mode that is the
/// hardest to place.
fn open_index(report: &IndexReport, check: IndexCheck) -> SiError {
    let overlap = |&(value, residual): &(f64, f64)| residual - (value - check.negative).abs();
    let (value, residual) = report
        .values
        .iter()
        .copied()
        .zip(report.residuals.iter().copied())
        .max_by(|a, b| overlap(a).total_cmp(&overlap(b)))
        .unwrap_or((f64::NAN, f64::NAN));
    SiError::unresolved_morse(report.negative, report.unresolved, residual, value.abs())
}

/// [`counted_index`] with a count that is certain. A report with modes whose
/// sign is open is [`SiError::UnresolvedMorse`], since its count is a lower
/// bound only: a second-order point can look like a first-order saddle there.
pub(crate) fn settled_index<S: PointSurface>(
    surface: &S,
    x: ArrayView1<f64>,
    check: IndexCheck,
    motion: FreeMotion,
) -> Result<IndexReport, SiError> {
    let report = counted_index(surface, x, check, motion)?;
    if report.unresolved > 0 {
        return Err(open_index(&report, check));
    }
    Ok(report)
}

/// Projected index at `x`, using [`IndexCheck::first_order`].
///
/// Noise in the forces can hide the sign of a soft mode. Such a mode is
/// measured again with longer steps. If its sign is still open, the report has
/// it in [`IndexReport::unresolved`], and [`IndexReport::negative`] counts the
/// other modes only: read both, or [`IndexReport::is_first_order`]. The
/// `residuals` of the report are the error bars of its `values`, and a mode is
/// open when `value - bar < -1e-4 <= value + bar`. An index that stays open
/// because the limit of Hessian products is spent is refused with
/// [`SiError::UnresolvedMorse`].
///
/// Declare a free molecule or a periodic cell with
/// [`RgpotGate::with_layout`]. Its translations and rotations are then left
/// out of the count. Without that they are modes without curvature, and an
/// engine whose forces are noisy by 1e-8 leaves their signs open.
///
/// The index is that of the curvatures at `x`, not at the stationary point next
/// to it. A soft bend of atoms close to a line can fall at one and rise at the
/// other: three atoms bent by 1.3 degrees did so with coordinates that missed
/// the stationary point by up to 1e-4 angstrom. Relax the geometry further when
/// a curvature is close to zero.
pub fn saddle_index<F>(
    gate: RgpotGate<F>,
    x: &[f64],
) -> Result<(RgpotGate<F>, IndexReport), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    let motion = FreeMotion::declared(gate.spatial_dimension(), gate.periodic());
    let surface = GateSurface {
        gate: Mutex::new(gate),
    };
    let report = counted_index(
        &surface,
        ArrayView1::from(x),
        IndexCheck::first_order(),
        motion,
    )?;
    Ok((take(surface), report))
}

/// Lowest curvature direction at `x`. The seed is the first coordinate axis;
/// Lanczos replaces it.
pub fn lowest_mode<F>(
    gate: RgpotGate<F>,
    x: &[f64],
) -> Result<(RgpotGate<F>, Vec<f64>, f64), SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send,
{
    if x.is_empty() {
        return Err(SiError::value("lowest mode needs a coordinate"));
    }
    let surface = GateSurface {
        gate: Mutex::new(gate),
    };
    let mut config = MinModeConfig::default();
    config.kind = MinModeKind::Lanczos;
    let mut seed = Array1::zeros(x.len());
    seed[0] = 1.0;
    let mut session = MinModeSession::new(config, Array1::from_vec(x.to_vec()), seed)
        .map_err(|err| SiError::runtime(format!("rgsaddle mode: {err}")))?;
    // A minimum-mode query needs the residual-converged Ritz vector.
    // rgsaddle's stock torque window is an early stop for saddle-search
    // translations and does not certify the lowest-curvature direction.
    session.set_torque_window(Some(false));
    let estimate = session
        .estimate_mode(&surface)
        .map_err(|err| SiError::runtime(format!("rgsaddle mode: {err}")))?;
    Ok((take(surface), estimate.mode.to_vec(), estimate.curvature))
}

/// Full mass-weighted vibrational spectrum at `x`, built from `Pes::directional`.
#[derive(Debug, Clone)]
pub struct VibrationalSpectrum {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors_mw: Vec<Vec<f64>>,
    pub products: u64,
}

/// Mass-weighted Hessian spectrum at `x` using only `Pes::directional`.
/// When `full_basis` is true, a unit-axis seed restarts Lanczos on the
/// orthogonal complement so a symmetric invariant subspace does not stop early.
pub fn vibrational_spectrum<P: Pes>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    full_basis: bool,
) -> Result<VibrationalSpectrum, SiError> {
    let d = x.len();
    if d == 0 || masses.len() != d || masses.iter().any(|&m| !(m.is_finite() && m > 0.0)) {
        return Err(SiError::value(
            "vibrational_spectrum requires positive finite masses matching x",
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value(
            "vibrational_spectrum coordinates must be finite",
        ));
    }
    let mut inv_sqrt_m = Vec::with_capacity(d);
    for &m in masses {
        inv_sqrt_m.push(1.0 / m.sqrt());
    }

    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(d);
    let mut h_mat = vec![0.0_f64; d * d];
    let mut products = 0u64;
    let mut h_norm = 0.0_f64;

    let mut apply_mw = |pes: &mut P, q_mw: &[f64]| -> Result<Vec<f64>, SiError> {
        let mut dir_cart = Vec::with_capacity(d);
        for a in 0..d {
            dir_cart.push(inv_sqrt_m[a] * q_mw[a]);
        }
        let prod = pes.directional(x, &dir_cart)?;
        if prod.value.len() != d {
            return Err(SiError::runtime("directional product dimension mismatch"));
        }
        if prod.value.iter().any(|v| !v.is_finite()) {
            return Err(SiError::NonFiniteCurvature);
        }
        products = products
            .checked_add(1)
            .ok_or_else(|| SiError::runtime("vibrational_spectrum product count overflowed"))?;
        let mut out_mw = Vec::with_capacity(d);
        for (&inv_s, &val) in inv_sqrt_m.iter().zip(&prod.value) {
            out_mw.push(inv_s * val);
        }
        Ok(out_mw)
    };

    let next_seed = |basis: &[Vec<f64>]| -> Result<Option<Vec<f64>>, SiError> {
        for axis in 0..d {
            let mut candidate = vec![0.0; d];
            candidate[axis] = 1.0;
            reorthogonalize(&mut candidate, basis, &[])?;
            let norm: f64 = candidate.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > crate::cbe::SMALLEST_START {
                for v in &mut candidate {
                    *v /= norm;
                }
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    };

    let mut w = next_seed(&q_basis)?
        .ok_or_else(|| SiError::runtime("failed to pick initial Krylov vector"))?;

    while q_basis.len() < d {
        let j = q_basis.len();
        q_basis.push(w);
        let mut z = apply_mw(pes, &q_basis[j])?;
        let apply_norm = z.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !apply_norm.is_finite() {
            return Err(SiError::NonFiniteCurvature);
        }
        if apply_norm > h_norm {
            h_norm = apply_norm;
        }
        for i in 0..=j {
            let hij: f64 = q_basis[i].iter().zip(&z).map(|(a, b)| a * b).sum();
            h_mat[i * d + j] = hij;
            h_mat[j * d + i] = hij;
        }
        reorthogonalize(&mut z, &q_basis, &[])?;
        let beta_j: f64 = z.iter().map(|v| v * v).sum::<f64>().sqrt();
        if q_basis.len() == d {
            break;
        }
        if !beta_j.is_finite() {
            return Err(SiError::NonFiniteCurvature);
        }
        let breakdown = (d as f64) * EPS * h_norm;
        if !breakdown.is_finite() {
            return Err(SiError::NonFiniteCurvature);
        }
        let mut left = beta_j;
        if beta_j > breakdown {
            // What the first pass leaves of an almost dependent product is rounding
            // of the basis too, and as a unit vector it has to pass again.
            for v in &mut z {
                *v /= beta_j;
            }
            reorthogonalize(&mut z, &q_basis, &[])?;
            let norm: f64 = z.iter().map(|v| v * v).sum::<f64>().sqrt();
            left *= norm;
            for v in &mut z {
                *v /= norm;
            }
        }
        if left > breakdown {
            w = z;
        } else if full_basis {
            match next_seed(&q_basis)? {
                Some(seed) => w = seed,
                None => break,
            }
        } else {
            break;
        }
    }

    let k = q_basis.len();
    let mut h_sub = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            h_sub[i * k + j] = 0.5 * (h_mat[i * d + j] + h_mat[j * d + i]);
        }
    }
    let (eigenvalues, rot) = linalg::eigh(&h_sub, k)?;
    let mut eigenvectors_mw = Vec::with_capacity(k);
    for mode in 0..k {
        let mut vec_mw = vec![0.0; d];
        for j in 0..k {
            let weight = rot[j * k + mode];
            for (slot, &q_val) in vec_mw.iter_mut().zip(&q_basis[j]) {
                *slot += weight * q_val;
            }
        }
        let norm: f64 = vec_mw.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            for v in &mut vec_mw {
                *v /= norm;
            }
        }
        eigenvectors_mw.push(vec_mw);
    }

    Ok(VibrationalSpectrum {
        eigenvalues,
        eigenvectors_mw,
        products,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowest_mode_finishes_the_lanczos_residual() -> Result<(), SiError> {
        let mut gate = RgpotGate::new(|_x: &[f64]| Ok((0.0, vec![0.0; 3])));
        gate.set_product(|_x, v| Ok(vec![0.5 * v[1], 0.5 * (v[0] + v[2]), 0.5 * v[1]]));
        let (_gate, _mode, curvature) = lowest_mode(gate, &[0.0, 0.0, 0.0])?;
        let expected = -(0.5f64).sqrt();
        if !curvature.is_finite() || (curvature - expected).abs() > 1e-12 {
            return Err(SiError::runtime(format!("{curvature} != {expected}")));
        }
        Ok(())
    }

    #[test]
    fn vibrational_spectrum_matches_coupled_well_saddle() -> Result<(), SiError> {
        use crate::{coupled_masses, CoupledWell};

        let mut well = CoupledWell::new(0.2);
        let x_ts = [0.0, 0.0];
        let masses = coupled_masses();
        let spec = vibrational_spectrum(&mut well, &x_ts, &masses, true)?;
        assert_eq!(spec.eigenvalues.len(), 2);
        assert_eq!(spec.products, 2);

        let mut mw_h = vec![0.0; 4];
        let mut prod0 = well
            .directional(&x_ts, &[1.0 / masses[0].sqrt(), 0.0])?
            .value;
        let mut prod1 = well
            .directional(&x_ts, &[0.0, 1.0 / masses[1].sqrt()])?
            .value;
        for a in 0..2 {
            prod0[a] /= masses[a].sqrt();
            prod1[a] /= masses[a].sqrt();
        }
        mw_h[0] = prod0[0];
        mw_h[1] = prod1[0];
        mw_h[2] = prod0[1];
        mw_h[3] = prod1[1];
        let (expected, _) = linalg::eigh(&mw_h, 2)?;
        for (got, want) in spec.eigenvalues.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-12, "{got} != {want}");
        }
        Ok(())
    }

    type Evaluate = Box<dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send>;

    /// `x . H x / 2` with the eigenvalues -3, -0.05 and the rest from 0.1 to
    /// 60 on the discrete sine vectors.
    fn soft_index_two(n: usize) -> RgpotGate<Evaluate> {
        let width = n as f64 + 1.0;
        let sine = move |i: usize, j: usize| {
            (2.0 / width).sqrt() * (std::f64::consts::PI * ((i + 1) * (j + 1)) as f64 / width).sin()
        };
        let vectors: Vec<Vec<f64>> = (0..n)
            .map(|j| (0..n).map(|i| sine(i, j)).collect())
            .collect();
        let values: Vec<f64> = (0..n)
            .map(|j| match (j * 37 + 11) % n {
                0 => -3.0,
                1 => -0.05,
                k => 0.1 * 600f64.powf((k - 2) as f64 / (n - 3) as f64),
            })
            .collect();
        let evaluate: Evaluate = Box::new(move |x: &[f64]| {
            let mut gradient = vec![0.0; n];
            for (vector, value) in vectors.iter().zip(&values) {
                let part = value * vector.iter().zip(x).map(|(v, x)| v * x).sum::<f64>();
                for (g, v) in gradient.iter_mut().zip(vector) {
                    *g += part * v;
                }
            }
            let energy = 0.5 * x.iter().zip(&gradient).map(|(x, g)| x * g).sum::<f64>();
            Ok((energy, gradient))
        });
        RgpotGate::new(evaluate)
    }

    #[test]
    fn a_soft_second_negative_mode_is_counted() -> Result<(), SiError> {
        let (_, report) = saddle_index(soft_index_two(480), &[0.0; 480])?;
        assert_eq!(report.negative, 2, "{:?}", report.values);
        assert!(!report.is_first_order());
        Ok(())
    }

    #[test]
    fn an_index_that_stays_open_is_refused() {
        let surface = GateSurface {
            gate: Mutex::new(soft_index_two(240)),
        };
        let check = IndexCheck::first_order().with_max_actions(20);
        match settled_index(
            &surface,
            ArrayView1::from(&[0.0; 240]),
            check,
            FreeMotion::Held,
        ) {
            Err(SiError::UnresolvedMorse {
                certified_negative,
                unresolved,
                tolerance,
                smallest_abs,
            }) => {
                assert!(certified_negative <= 2);
                assert!(unresolved > 0);
                assert!(tolerance > (smallest_abs - 1.0e-4).abs());
            }
            other => panic!("the open index gave {other:?}"),
        }
    }

    /// Errors of `noise` in a gradient, the same ones at each call with `x`.
    fn add_noise(noise: f64, x: &[f64], gradient: &mut [f64]) {
        let mut word = 7u64;
        for value in x {
            // Rounded, so that the last digits of a mathematics library change nothing.
            let place = (value * 1e9).round() as i64 as u64;
            word = (word ^ place).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            word ^= word >> 29;
        }
        for slot in gradient {
            word = word.wrapping_mul(0xbf58_476d_1ce4_e5b9).wrapping_add(1);
            word ^= word >> 31;
            *slot += noise * ((word >> 11) as f64 / (1u64 << 52) as f64 - 1.0);
        }
    }

    /// Three atoms on a triangle with free motions and one negative mode, and
    /// errors of `noise` in the gradient.
    fn noisy_triangle(noise: f64) -> (RgpotGate<Evaluate>, [f64; 9]) {
        let x = [0.0, 0.0, 0.0, 1.0, 0.9, 0.0, 2.1, 0.0, 0.0];
        let springs = [(0, 1, -0.6), (1, 2, 0.5), (0, 2, 0.8)];
        let bond = |x: &[f64], a: usize, b: usize| -> ([f64; 3], f64) {
            let u: [f64; 3] = std::array::from_fn(|k| x[3 * b + k] - x[3 * a + k]);
            (u, u.iter().map(|u| u * u).sum::<f64>().sqrt())
        };
        let rest = springs.map(|(a, b, _)| bond(&x, a, b).1);
        let evaluate: Evaluate = Box::new(move |x: &[f64]| {
            let (mut energy, mut gradient) = (0.0, vec![0.0; 9]);
            for (&(a, b, spring), rest) in springs.iter().zip(rest) {
                let (u, r) = bond(x, a, b);
                energy += 0.5 * spring * (r - rest).powi(2);
                for k in 0..3 {
                    let slope = spring * (r - rest) * u[k] / r;
                    gradient[3 * b + k] += slope;
                    gradient[3 * a + k] -= slope;
                }
            }
            add_noise(noise, x, &mut gradient);
            Ok((energy, gradient))
        });
        (RgpotGate::new(evaluate), x)
    }

    #[test]
    fn a_declared_molecule_has_an_index_with_noisy_forces() -> Result<(), SiError> {
        for noise in [0.0, 5e-7, 5e-6] {
            let (gate, x) = noisy_triangle(noise);
            let (_, report) = saddle_index(gate.with_layout(Some(3), false), &x)?;
            assert!(report.is_first_order(), "{noise}: {:?}", report.values);
            assert_eq!(report.values.len(), 3, "{noise}: {:?}", report.values);
        }
        let (gate, x) = noisy_triangle(5e-7);
        let (_, report) = saddle_index(gate, &x)?;
        assert!(report.negative == 1 && report.unresolved > 0);
        assert!(!report.is_first_order(), "{:?}", report.values);
        Ok(())
    }

    /// Three atoms with two bonds and an energy `of` the bond lengths and the
    /// cosine between them, which gives the value and its three slopes. The
    /// gradient has errors of `noise`.
    fn two_bonds(
        noise: f64,
        of: impl Fn(f64, f64, f64) -> (f64, [f64; 3]) + Send + 'static,
    ) -> RgpotGate<Evaluate> {
        RgpotGate::new(Box::new(move |x: &[f64]| {
            let u: [f64; 3] = std::array::from_fn(|k| x[k] - x[3 + k]);
            let v: [f64; 3] = std::array::from_fn(|k| x[6 + k] - x[3 + k]);
            let dot =
                |a: &[f64; 3], b: &[f64; 3]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
            let (r, s) = (dot(&u, &u).sqrt(), dot(&v, &v).sqrt());
            let cosine = dot(&u, &v) / (r * s);
            let (energy, [by_r, by_s, by_cosine]) = of(r, s, cosine);
            let mut gradient = vec![0.0; 9];
            for k in 0..3 {
                let first =
                    by_r * u[k] / r + by_cosine * (v[k] / (r * s) - cosine * u[k] / (r * r));
                let last = by_s * v[k] / s + by_cosine * (u[k] / (r * s) - cosine * v[k] / (s * s));
                gradient[k] = first;
                gradient[6 + k] = last;
                gradient[3 + k] = -first - last;
            }
            add_noise(noise, x, &mut gradient);
            Ok((energy, gradient))
        }))
    }

    #[test]
    fn a_bend_of_atoms_close_to_a_line_is_counted() -> Result<(), SiError> {
        // Two stiff bonds, and an energy that falls as the angle opens to a line.
        for (off, noise) in [0.0, 1e-12, 1e-7, 1e-3, 0.03]
            .into_iter()
            .flat_map(|off| [(off, 0.0), (off, 5e-7)])
        {
            let gate = two_bonds(noise, |r, s, cosine| {
                let energy =
                    0.5 * (r - 1.0).powi(2) + 0.5 * (s - 1.2).powi(2) - 0.3 * (1.0 + cosine);
                (energy, [r - 1.0, s - 1.2, -0.3])
            });
            let x = [-1.0, 0.0, 0.0, 0.0, off, 0.0, 1.2, 0.0, 0.0];
            let (_, report) = saddle_index(gate.with_layout(Some(3), false), &x)?;
            assert_eq!(report.negative, 2, "{off}, {noise}: {:?}", report.values);
        }
        Ok(())
    }

    #[test]
    fn stiff_bonds_do_not_hide_a_falling_bend() -> Result<(), SiError> {
        // A linear molecule whose bend falls slowly, a few degrees off its line.
        for (stiff, falls) in [(5.0, 0.05), (50.0, 0.05), (50.0, 0.3)] {
            for (off, noise) in [1e-4, 1e-3, 0.01, 0.03, 0.08]
                .into_iter()
                .flat_map(|off| [(off, 0.0), (off, 5e-7)])
            {
                let gate = two_bonds(noise, move |r, s, cosine| {
                    let (first, last) = (r - 1.0, s - 1.2);
                    let energy =
                        0.5 * stiff * (first * first + 0.6 * last * last) - falls * (1.0 + cosine);
                    (energy, [stiff * first, 0.6 * stiff * last, -falls])
                });
                // Bonds of the right length, with the atom in the middle off the line.
                let along = |bond: f64| (bond * bond - off * off).sqrt();
                let x = [-along(1.0), 0.0, 0.0, 0.0, off, 0.0, along(1.2), 0.0, 0.0];
                let (_, report) = saddle_index(gate.with_layout(Some(3), false), &x)?;
                assert_eq!(
                    report.negative, 2,
                    "{stiff}, {falls}, {off}, {noise}: {:?}",
                    report.values
                );
            }
        }
        Ok(())
    }

    #[test]
    fn noise_never_hides_a_falling_bend_next_to_a_line() -> Result<(), SiError> {
        for noise in [1e-5, 1e-4, 1e-3, 1e-2] {
            for draw in 1..=100 {
                let gate = two_bonds(noise, |r, s, cosine| {
                    let (first, last) = (r - 1.0, s - 1.2);
                    let energy = 5.0 * first * first + 4.0 * last * last - 0.05 * (1.0 + cosine);
                    (energy, [10.0 * first, 8.0 * last, -0.05])
                });
                let off = 3e-4 * f64::from(draw);
                let along = |bond: f64| (bond * bond - off * off).sqrt();
                let x = [-along(1.0), 0.0, 0.0, 0.0, off, 0.0, along(1.2), 0.0, 0.0];
                let (_, report) = saddle_index(gate.with_layout(Some(3), false), &x)?;
                let most = report.negative + report.unresolved;
                assert!(
                    report.negative <= 2 && 2 <= most,
                    "{noise}, {off}: {}, {most}, {:?}",
                    report.negative,
                    report.values
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_molecule_bent_by_a_few_degrees_turns_about_its_long_axis() -> Result<(), SiError> {
        // A saddle with 175 degrees between its bonds, and geometries that miss
        // it by what an optimizer leaves.
        let bent = 175f64.to_radians();
        for miss in [-1e-4, 0.0, 1e-4] {
            for noise in [0.0, 5e-7, 5e-6] {
                let gate = two_bonds(noise, move |r, s, cosine| {
                    let (sum, difference, bend) = (r + s - 2.7, r - s, cosine - bent.cos());
                    let energy =
                        0.5 * sum.powi(2) - 0.25 * difference.powi(2) + 50.0 * bend.powi(2);
                    let slopes = [sum - 0.5 * difference, sum + 0.5 * difference, 100.0 * bend];
                    (energy, slopes)
                });
                let (along, off) = (1.35 * (0.5 * bent).sin(), 1.35 * (0.5 * bent).cos() + miss);
                let x = [-along, 0.0, 0.0, 0.0, off, 0.0, along, 0.0, 0.0];
                let (_, report) = saddle_index(gate.with_layout(Some(3), false), &x)?;
                assert!(
                    report.is_first_order() && report.values.len() == 3,
                    "{miss}, {noise}: {:?}",
                    report.values
                );
            }
        }
        Ok(())
    }

    /// The report of a declared molecule with a curvature of -0.8 and one of
    /// about `soft`, in units of the bend, whose forces have errors of `noise`.
    fn soft_bend(soft: f64, noise: f64, draw: usize) -> Result<IndexReport, SiError> {
        let gate = two_bonds(noise, move |r, s, cosine| {
            let (sum, difference) = (r + s - 2.7, r - s);
            let energy = 5.0 * sum.powi(2) - 0.2 * difference.powi(2) + 0.5 * soft * cosine.powi(2);
            let slopes = [
                10.0 * sum - 0.4 * difference,
                10.0 * sum + 0.4 * difference,
                soft * cosine,
            ];
            (energy, slopes)
        });
        // The geometry decides the errors, so each draw is another place.
        let place = 1e-3 * draw as f64;
        let x = [1.35 + place, 0.0, 0.0, place, 0.0, 0.0, place, 1.35, 0.0];
        Ok(saddle_index(gate.with_layout(Some(3), false), &x)?.1)
    }

    #[test]
    fn noise_never_gives_a_soft_mode_the_wrong_sign() -> Result<(), SiError> {
        for soft in [0.05, -0.05] {
            let exact = soft_bend(soft, 0.0, 0)?;
            let index = 1 + usize::from(soft < 0.0);
            assert_eq!((exact.negative, exact.unresolved), (index, 0));
            for noise in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2] {
                for draw in 0..50 {
                    let report = soft_bend(soft, noise, draw)?;
                    let known = (report.negative, report.unresolved);
                    assert!(
                        known.0 <= index && index <= known.0 + known.1,
                        "{soft}, {noise}, {draw}: {known:?}, {:?}",
                        report.values
                    );
                    assert!(noise > 1e-4 || known.1 == 0, "{soft}, {noise}, {draw}");
                    for ((value, bar), exact) in
                        (report.values.iter().zip(&report.residuals)).zip(&exact.values)
                    {
                        assert!((value - exact).abs() <= *bar, "{value} +- {bar}, {exact}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_mode_within_the_noise_comes_with_its_bar() -> Result<(), SiError> {
        for draw in 0..50 {
            let report = soft_bend(0.05, 1e-2, draw)?;
            // The steep mode can be certain, the soft one never is.
            assert!(report.negative <= 1, "{draw}: {:?}", report.values);
            assert!(report.unresolved > 0 && !report.is_first_order(), "{draw}");
            let open = (report.values.iter().zip(&report.residuals))
                .filter(|&(value, bar)| value - bar < -1e-4 && -1e-4 <= value + bar);
            assert_eq!(open.count(), report.unresolved, "{draw}");
        }
        Ok(())
    }

    #[test]
    fn every_mode_within_the_noise_is_counted() -> Result<(), SiError> {
        // Twelve falling modes, more than an index check lists by itself.
        for noise in [1e-5, 1e-4, 1e-3, 1e-2] {
            for draw in 0..200 {
                let gate = RgpotGate::new(|x: &[f64]| {
                    let slopes = x.iter().enumerate();
                    let mut gradient: Vec<f64> =
                        slopes.map(|(i, x)| -0.01 * (i + 1) as f64 * x).collect();
                    add_noise(noise, x, &mut gradient);
                    Ok((0.0, gradient))
                });
                // The geometry decides the errors, so each draw is another place.
                let (_, report) = saddle_index(gate, &[0.1 + 1e-3 * f64::from(draw); 12])?;
                assert_eq!(
                    report.negative + report.unresolved,
                    12,
                    "{noise}, {draw}: {:?}",
                    report.values
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_gradient_that_is_not_finite_further_away_is_refused() {
        let gate = RgpotGate::new(|x: &[f64]| {
            let far = x[0].abs().max(x[1].abs()) > 1.5e-4;
            let slope = if far { f64::NAN } else { x[1] };
            Ok((0.0, vec![-x[0], slope]))
        });
        assert!(saddle_index(gate, &[0.0; 2]).is_err());
    }

    #[test]
    fn the_distance_of_the_outer_atoms_can_hold_a_bend() -> Result<(), SiError> {
        // A saddle with 175 degrees at the atom in the middle. The energy depends
        // on the three distances, and none of its forces bends the atoms.
        let half = 0.5 * 175f64.to_radians();
        let (far, rest) = (2.7 * half.sin(), 1.35 * half.cos());
        for miss in [-1e-3, -1e-4, 0.0, 1e-4, 1e-3] {
            for noise in [0.0, 5e-7] {
                let gate = two_bonds(noise, move |r, s, cosine| {
                    let (sum, difference) = (r + s - 2.7, r - s);
                    let apart = (r * r + s * s - 2.0 * r * s * cosine).sqrt();
                    let pull = 20.0 * (apart - far) / apart;
                    let energy = 12.5 * sum.powi(2) - 2.0 * difference.powi(2)
                        + 10.0 * (apart - far).powi(2);
                    let slopes = [
                        25.0 * sum - 4.0 * difference + pull * (r - s * cosine),
                        25.0 * sum + 4.0 * difference + pull * (s - r * cosine),
                        -pull * r * s,
                    ];
                    (energy, slopes)
                });
                let x = [0.0, 0.0, 0.0, 0.5 * far, rest + miss, 0.0, far, 0.0, 0.0];
                let (_, report) = saddle_index(gate.with_layout(Some(3), false), &x)?;
                assert!(
                    report.is_first_order() && report.values.len() == 3,
                    "{miss}, {noise}: {:?}",
                    report.values
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_hydrogen_between_two_carbons_has_index_one() -> Result<(), SiError> {
        // A barrier for the hydrogen between two equal places, and springs for the
        // sum of its bonds and for the distance of the carbons.
        for degrees in [116.8f64, 160.0, 175.0, 178.0] {
            let half = 0.5 * degrees.to_radians();
            let far = 2.7 * half.sin();
            for miss in [-1e-4, 0.0, 1e-4] {
                let gate = two_bonds(0.0, move |r, s, cosine| {
                    let (height, width, bonds, carbons, lean) = (0.4, 0.25, 25.0, 20.0, 0.5);
                    let shift = 0.5 * (r - s);
                    let slope = (shift / width).tanh();
                    let bell = 1.0 - slope * slope;
                    let apart = (r * r + s * s - 2.0 * r * s * cosine).sqrt();
                    let sum = r + s - 2.7 - lean * shift * shift * bell;
                    let energy = height * bell
                        + 0.5 * bonds * sum * sum
                        + 0.5 * carbons * (apart - far).powi(2);
                    let by_sum = bonds * sum;
                    let by_shift = -2.0 * height * bell * slope / width
                        - 2.0 * by_sum * lean * shift * bell * (1.0 - shift * slope / width);
                    let pull = carbons * (apart - far) / apart;
                    let slopes = [
                        by_sum + 0.5 * by_shift + pull * (r - s * cosine),
                        by_sum - 0.5 * by_shift + pull * (s - r * cosine),
                        -pull * r * s,
                    ];
                    (energy, slopes)
                });
                let x = [
                    0.0,
                    0.0,
                    0.0,
                    0.5 * far,
                    1.35 * half.cos() + miss,
                    0.0,
                    far,
                    0.0,
                    0.0,
                ];
                let (_, report) = saddle_index(gate.with_layout(Some(3), false), &x)?;
                assert!(
                    report.is_first_order() && report.values.len() == 3,
                    "{degrees}, {miss}: {:?}",
                    report.values
                );
            }
        }
        Ok(())
    }

    #[test]
    fn stiff_springs_past_neighbours_do_not_hide_a_falling_bend() -> Result<(), SiError> {
        // Eight atoms on a line with every bend falling, and stiff springs between
        // second and third neighbours that are at rest on the line.
        const ATOMS: usize = 8;
        let springs: Vec<(usize, usize, f64)> = (1..=3)
            .flat_map(|apart| (apart..ATOMS).map(move |b| (b - apart, b)))
            .map(|(a, b)| (a, b, if b - a == 1 { 20.0 } else { 60.0 }))
            .collect();
        for size in [1e-4, 1e-3, 3e-3] {
            let springs = springs.clone();
            let evaluate: Evaluate = Box::new(move |x: &[f64]| {
                let between = |a: usize, b: usize| -> ([f64; 3], f64) {
                    let u: [f64; 3] = std::array::from_fn(|k| x[3 * b + k] - x[3 * a + k]);
                    (u, u.iter().map(|u| u * u).sum::<f64>().sqrt())
                };
                let (mut energy, mut gradient) = (0.0, vec![0.0; 3 * ATOMS]);
                for &(a, b, spring) in &springs {
                    let (u, r) = between(a, b);
                    let away = r - 1.3 * (b - a) as f64;
                    energy += 0.5 * spring * away * away;
                    for k in 0..3 {
                        gradient[3 * b + k] += spring * away * u[k] / r;
                        gradient[3 * a + k] -= spring * away * u[k] / r;
                    }
                }
                for middle in 1..ATOMS - 1 {
                    let ((u, r), (v, s)) =
                        (between(middle - 1, middle), between(middle, middle + 1));
                    let cosine = u.iter().zip(&v).map(|(u, v)| u * v).sum::<f64>() / (r * s);
                    energy += 0.05 * cosine;
                    for k in 0..3 {
                        let first = 0.05 * (v[k] / (r * s) - cosine * u[k] / (r * r));
                        let last = 0.05 * (u[k] / (r * s) - cosine * v[k] / (s * s));
                        gradient[3 * (middle - 1) + k] -= first;
                        gradient[3 * middle + k] += first - last;
                        gradient[3 * (middle + 1) + k] += last;
                    }
                }
                Ok((energy, gradient))
            });
            let mut x = [0.0; 3 * ATOMS];
            for atom in 0..ATOMS {
                let turn = 2.0 * atom as f64;
                (x[3 * atom + 1], x[3 * atom + 2]) = (size * turn.sin(), size * (3.0 * turn).cos());
                if atom > 0 {
                    let wide = (1..3).map(|k| (x[3 * atom + k] - x[3 * atom - 3 + k]).powi(2));
                    x[3 * atom] = x[3 * atom - 3] + (1.69 - wide.sum::<f64>()).sqrt();
                }
            }
            let gate = RgpotGate::new(evaluate).with_layout(Some(3), false);
            let (_, report) = saddle_index(gate, &x)?;
            assert_eq!(report.negative, 12, "{size}: {:?}", report.values);
        }
        Ok(())
    }

    #[test]
    fn a_bent_line_keeps_the_distances_of_its_neighbours() {
        let x = [
            0.0, 0.1, 0.0, 2.6, -0.2, 0.0, 1.2, 0.05, 0.0, 3.9, 0.05, 0.0,
        ];
        let off = Array1::from_shape_fn(12, |dof| if dof % 3 == 1 { x[dof] } else { 0.0 });
        let distance = |x: ArrayView1<f64>, a: usize, b: usize| -> f64 {
            let square = |k: usize| (x[3 * b + k] - x[3 * a + k]).powi(2);
            (0..3).map(square).sum::<f64>().sqrt()
        };
        for scale in [-1.0, 0.0, 0.5, 1.5, 3.0] {
            let at = |scale: f64| bent_line(ArrayView1::from(&x), off.view(), scale, 3);
            let (bent, slope) = at(scale);
            let change = (at(scale + 1e-5).0 - at(scale - 1e-5).0) / 2e-5;
            assert!((change - slope).iter().all(|away| away.abs() < 1e-9));
            for (a, b) in [(0, 2), (2, 1), (1, 3)] {
                let kept = distance(ArrayView1::from(&x), a, b);
                assert!((distance(bent.view(), a, b) - kept).abs() < 1e-12);
            }
            for atom in 0..4 {
                assert!((bent[3 * atom + 1] - scale * x[3 * atom + 1]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn a_layout_has_its_free_motions() -> Result<(), SiError> {
        let bent = [0.0, 0.0, 0.0, 1.0, 0.9, 0.0, 2.1, 0.0, 0.0, 0.3, 0.2, 1.0];
        let line = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0];
        let count = |motion: FreeMotion, x: &[f64]| -> Result<usize, SaddleError> {
            let still = |x: ArrayView1<f64>| Ok(Array1::zeros(x.len()));
            let rows = motion.directions(ArrayView1::from(x), 0.0, still)?;
            for (i, one) in rows.rows().into_iter().enumerate() {
                for (j, other) in rows.rows().into_iter().enumerate() {
                    let expected = f64::from(u8::from(i == j));
                    assert!((one.dot(&other) - expected).abs() < 1e-12);
                }
            }
            Ok(rows.nrows())
        };
        for (motion, x, expected) in [
            (FreeMotion::declared(None, false), &bent[..], 0),
            (FreeMotion::declared(Some(3), true), &bent[..], 3),
            (FreeMotion::declared(Some(3), false), &bent[..], 6),
            (FreeMotion::declared(Some(3), false), &line[..], 5),
            (FreeMotion::declared(Some(3), false), &bent[..3], 3),
            (FreeMotion::declared(Some(2), false), &bent[..], 3),
            (FreeMotion::declared(Some(1), false), &bent[..], 1),
            (ExternalMotion::None.into(), &bent[..], 0),
            (ExternalMotion::Periodic.into(), &bent[..], 3),
            (
                ExternalMotion::Molecule { linear: false }.into(),
                &bent[..],
                6,
            ),
        ] {
            let found = count(motion, x).map_err(|err| SiError::runtime(err.to_string()))?;
            assert_eq!(found, expected, "{motion:?}");
        }
        let gate = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![0.0; x.len()])));
        assert!(saddle_index(gate.with_layout(Some(3), false), &bent[..4]).is_err());
        Ok(())
    }

    struct ScaledLeak {
        scale: f64,
        leak: f64,
    }

    impl Pes for ScaledLeak {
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
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let hv = vec![
                self.scale * v[0] + self.leak * v[1],
                self.leak * v[0] + self.scale * v[1],
            ];
            Ok(crate::pes::DirectionalProduct::quadratic(
                hv,
                1,
                self.scale.abs() + self.leak.abs(),
            ))
        }
    }

    #[test]
    fn lanczos_breakdown_scales_with_hessian_norm() -> Result<(), SiError> {
        let scale = 2.0_f64.powi(20);
        let leak = 2.0_f64.powi(-40);
        let mut buried = ScaledLeak { scale, leak };
        let spec = vibrational_spectrum(&mut buried, &[0.0, 0.0], &[1.0, 1.0], false)?;
        assert_eq!(spec.eigenvalues.len(), 1);
        assert!((spec.eigenvalues[0] - scale).abs() <= 4.0 * f64::EPSILON * scale);

        let scale = 2.0_f64.powi(-10);
        let leak = 2.0_f64.powi(-56);
        let mut kept = ScaledLeak { scale, leak };
        let spec = vibrational_spectrum(&mut kept, &[0.0, 0.0], &[1.0, 1.0], false)?;
        assert_eq!(spec.eigenvalues.len(), 2);
        let trace = spec.eigenvalues[0] + spec.eigenvalues[1];
        assert!((trace - 2.0 * scale).abs() <= 16.0 * f64::EPSILON * scale);
        Ok(())
    }
}
