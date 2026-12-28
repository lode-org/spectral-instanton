//! Trust-region Newton iteration for a stationary path of a discrete action.
//!
//! The unknowns are the path coordinates `c` and the reactant duration `tau`.
//! The iteration reduces `|g|` for the gradient of `S / hbar` by `c` and by
//! `tau / (beta hbar)`, which is free of the units of mass, energy and time. A
//! stationary path is a saddle of `S`, a maximum in `tau`, so the step is the
//! Levenberg--Marquardt step on the gradient and not a descent step on `S`
//! (Levenberg, Q. Appl. Math. 2, 164 (1944), doi:10.1090/qam/10666; Marquardt,
//! J. Soc. Ind. Appl. Math. 11, 431 (1963), doi:10.1137/0111030). The damping is the
//! one that makes the step as long as the trust radius (Moré and Sorensen, SIAM J.
//! Sci. Stat. Comput. 4, 553 (1983), doi:10.1137/0904038), and zero for a Newton step
//! that is shorter.
//!
//! A free molecule that turns along its path keeps its bonds on a curve in Cartesian
//! coordinates. A straight step leaves this curve, and the stiff bonds then make `|g|` larger
//! although the path has come closer. With `|g|` alone the iteration creeps along the curve. Such
//! a step is measured by the next step with the same matrix, which takes the bonds back at once
//! (the natural monotonicity test of Deuflhard, Newton Methods for Nonlinear Problems, 2011,
//! doi:10.1007/978-3-642-23899-4).

use ndarray::{s, Array1, Array2, Axis};
use rgsafemath_core::blue_norm2;

use super::dense::symmetrize_in_place;
use super::element_hessian::ElementSpectrum;
use super::mesh::split_allowed;
use super::path_hessian::{PathHessian, SeparateSpectrum};
use crate::error::{GoldenRefusal, SiError};
use crate::linalg::{self, SymFactor};

/// The largest coordinate change of a free molecule in one step.
const MOLECULE_STEP: f64 = 0.75;
/// The largest change of `tau / (beta hbar)` in one step.
const SPLIT_STEP: f64 = 0.45;
const SMALLEST_RADIUS: f64 = 1e-12;
const RADIUS_TRIES: usize = 20;
/// Largest part of the residual that a step of [`improve`] leaves. A Newton step close to the
/// path leaves far less, unless the noise of the surfaces is as large as the residual.
const IMPROVED: f64 = 0.5;

/// Largest length of the next step with the same matrix over that of a step that makes `|g|`
/// larger and is still a good one. Newton's iteration converges from there.
const NEXT_STEP: f64 = 0.5;
/// Largest rest of a linear system over its right side, for a solution that counts.
const SOLVED: f64 = 1e-8;
/// The largest residual of a path that counts as stationary. The component by
/// `tau / (beta hbar)` is the mismatch of the energies at the hop over `k_B T`.
pub(super) const LARGEST_TOLERANCE: f64 = 0.1;

/// Action, its gradient by the path coordinates and by `tau`, and the magnitude
/// of the terms that cancel in the `tau` component.
pub(super) struct ActionGradient {
    pub action: f64,
    pub gradient: Vec<f64>,
    pub tau_magnitude: f64,
}

/// An action `S(c, tau)` on a finite basis. The last variable is `tau`.
pub(super) trait DiscreteAction {
    /// The path and the surfaces on it, enough for a gradient without a call.
    type Samples;

    /// `beta hbar`.
    fn period(&self) -> f64;
    fn hbar(&self) -> f64;
    fn sample(&mut self, z: &[f64]) -> Result<Self::Samples, SiError>;
    fn gradient(&self, z: &[f64], samples: &Self::Samples) -> ActionGradient;
    fn hessian(&mut self, z: &[f64], samples: &Self::Samples) -> Result<PathHessian, SiError>;
    /// Orthonormal rigid motions of the path of a free molecule.
    fn rigid_basis(&self, z: &[f64]) -> Result<Option<Array2<f64>>, SiError>;
    /// Take what the samples of a step that was refused say about the Hessian at its start.
    /// Without anything to learn the next step has the same Hessian and is shorter.
    fn learn_from_refused(&mut self, _samples: &Self::Samples) -> bool {
        false
    }
    /// Whether [`Self::hessian`] is that of the surfaces, and not a model of it.
    fn has_exact_hessian(&self) -> bool {
        true
    }
}

#[derive(Clone, Copy)]
pub(super) struct NewtonOptions {
    pub tolerance: f64,
    pub max_iterations: usize,
    /// Smallest duration of a panel as a fraction of the period.
    pub min_split: f64,
    /// Try the whole Newton step first, whatever its length. The steps of a free molecule
    /// stay limited.
    pub whole_steps: bool,
    /// Label of the progress lines on standard error.
    pub trace: Option<&'static str>,
}

/// Where the iteration ended.
pub(super) struct StationaryPath<S> {
    pub samples: S,
    pub action: f64,
    /// Largest component of the scaled gradient without its rigid part.
    pub residual: f64,
    /// True when that component is the one by `tau`.
    pub at_tau: bool,
    /// The requested tolerance, or the rounding error of the gradient if larger,
    /// which counts up to [`LARGEST_TOLERANCE`].
    pub tolerance: f64,
    pub iterations: usize,
}

impl<S> StationaryPath<S> {
    pub fn converged(&self) -> bool {
        self.residual <= self.tolerance
    }

    pub fn refusal(&self) -> SiError {
        let (residual, tolerance, iterations) = (self.residual, self.tolerance, self.iterations);
        SiError::golden(if self.at_tau {
            GoldenRefusal::StationaryTau {
                residual,
                tolerance,
                iterations,
            }
        } else {
            GoldenRefusal::HoppingPoint {
                residual,
                tolerance,
                iterations,
            }
        })
    }
}

/// Units of the iteration: coordinates as they are, `tau` over the period, and
/// the action over `hbar`.
#[derive(Clone, Copy)]
struct Units {
    period: f64,
    hbar: f64,
}

struct ScaledGradient {
    values: Vec<f64>,
    residual: f64,
    largest: usize,
}

impl Units {
    fn gradient(self, gradient: &[f64], gauge: Option<&Array2<f64>>) -> ScaledGradient {
        let n = gradient.len() - 1;
        let mut values = gradient.to_vec();
        remove_rigid(gauge, &mut values[..n]);
        values[n] *= self.period;
        for value in &mut values {
            *value /= self.hbar;
        }
        let (mut residual, mut largest) = (0.0_f64, 0);
        for (index, value) in values.iter().enumerate() {
            if value.is_nan() || value.abs() > residual {
                (residual, largest) = (value.abs(), index);
            }
            if !residual.is_finite() {
                residual = f64::INFINITY;
                break;
            }
        }
        ScaledGradient {
            values,
            residual,
            largest,
        }
    }

    /// `P D H D P / hbar` with the projector `P` off the rigid motions. The form by elements
    /// has it only in its [`ElementSpectrum`].
    fn hessian(self, hessian: PathHessian, gauge: Option<&Array2<f64>>) -> PathHessian {
        let mut scaled = match hessian {
            PathHessian::Whole(whole) => whole,
            PathHessian::Separate(separate) => {
                return PathHessian::Separate(separate.scaled(self.period, self.hbar));
            }
            PathHessian::Elements(elements) => {
                return PathHessian::Elements(elements.scaled(self.period, self.hbar));
            }
        };
        let n = scaled.nrows() - 1;
        scaled /= self.hbar;
        scaled.row_mut(n).map_inplace(|value| *value *= self.period);
        scaled
            .column_mut(n)
            .map_inplace(|value| *value *= self.period);
        if let Some(basis) = gauge {
            let image = scaled.slice(s![.., ..n]).dot(basis);
            let block = basis.t().dot(&image.slice(s![..n, ..]));
            let mut half = image;
            let mut top = half.slice_mut(s![..n, ..]);
            top -= &(basis.dot(&block) * 0.5);
            let correction = half.dot(&basis.t());
            let mut columns = scaled.slice_mut(s![.., ..n]);
            columns -= &correction;
            let mut rows = scaled.slice_mut(s![..n, ..]);
            rows -= &correction.t();
        }
        symmetrize_in_place(&mut scaled);
        PathHessian::Whole(scaled)
    }

    /// Rounding error of the scaled gradient at `z`. The rounding of `tau` belongs to it,
    /// because the duration of the product panel is the rest of the period.
    fn rounding(self, hessian: &PathHessian, z: &[f64], state: &ActionGradient) -> f64 {
        let n = z.len() - 1;
        let magnitudes = hessian.magnitudes(z);
        let coordinates = magnitudes[..n].iter().copied().fold(0.0, f64::max);
        let split = self.period * (state.tau_magnitude + magnitudes[n]);
        8.0 * f64::EPSILON * coordinates.max(split) / self.hbar
    }
}

fn remove_rigid(gauge: Option<&Array2<f64>>, coordinates: &mut [f64]) {
    if let Some(basis) = gauge {
        for column in basis.axis_iter(Axis(1)) {
            let overlap: f64 = column.iter().zip(&*coordinates).map(|(q, v)| q * v).sum();
            for (value, q) in coordinates.iter_mut().zip(&column) {
                *value -= overlap * q;
            }
        }
    }
}

/// An internal eigenvector of the scaled Hessian.
struct Mode {
    value: f64,
    /// Component of the scaled gradient along the eigenvector.
    gradient: f64,
    column: usize,
}

struct TrustStep {
    values: Vec<f64>,
    length: f64,
    damping: f64,
    /// Decrease of `|g|^2 / 2` in the linear model.
    predicted: f64,
}

/// The damping that makes a step of the `length` as long as the trust radius, and zero for a
/// `regular` matrix with a shorter Newton step. `largest` is its largest eigenvalue, and
/// `slope` the length of its product with the gradient.
fn trust_damping(
    radius: f64,
    largest: f64,
    slope: f64,
    regular: bool,
    length: impl Fn(f64) -> f64,
) -> f64 {
    if regular && length(0.0) <= radius {
        return 0.0;
    }
    // |d(mu)| <= |lambda c| / mu brackets the root from above.
    let mut high = slope / radius;
    let mut low = (1e-24 * largest * largest).min(1e-12 * high);
    while low > f64::MIN_POSITIVE && length(low) < radius {
        low *= 0.01;
    }
    low = low.max(f64::MIN_POSITIVE);
    for _ in 0..64 {
        let middle = low.sqrt() * high.sqrt();
        if !(middle > low && middle < high) {
            break;
        }
        if length(middle) > radius {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// Factor of the scaled Hessian of a free molecule, for steps without a damping. The
/// eigenvectors that the others need cost far more.
struct Undamped(SymFactor);

impl Undamped {
    /// `None` for a matrix that has no such factor.
    fn new(hessian: &PathHessian, gauge: &Array2<f64>) -> Option<Self> {
        let PathHessian::Whole(whole) = hessian else {
            return None;
        };
        let n = gauge.nrows();
        let scale = whole.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        // The Hessian is zero along the rigid motions.
        let mut regular = whole.clone();
        let mut block = regular.slice_mut(s![..n, ..n]);
        block += &(gauge.dot(&gauge.t()) * scale);
        let factor = linalg::factor_symmetric(&linalg::into_row_major(regular), n + 1);
        factor.ok().map(Self)
    }

    /// The Newton step from this gradient with the `hessian` of the factor, when that is
    /// regular enough for it.
    fn step(&self, hessian: &PathHessian, gradient: &[f64]) -> Option<Vec<f64>> {
        let PathHessian::Whole(whole) = hessian else {
            return None;
        };
        let right: Vec<f64> = gradient.iter().map(|value| -value).collect();
        let step = Array1::from(linalg::solve_symmetric(&self.0, &right).ok()?);
        let rest = whole.dot(&step) - Array1::from(right);
        let solved = blue_norm2(&rest.to_vec()) <= SOLVED * blue_norm2(gradient);
        solved.then(|| step.to_vec())
    }
}

/// Eigenvectors of the scaled Hessian, and the scaled gradient along them.
enum Spectrum {
    Whole {
        modes: Vec<Mode>,
        /// Row-major eigenvectors, one per column.
        vectors: Vec<f64>,
        /// Number of variables.
        n: usize,
    },
    Separate(SeparateSpectrum),
    Elements(Box<ElementSpectrum>),
}

impl Spectrum {
    fn new(
        hessian: PathHessian,
        gradient: &[f64],
        gauge: Option<&Array2<f64>>,
    ) -> Result<Self, SiError> {
        match hessian {
            PathHessian::Whole(whole) => {
                let (values, vectors) = linalg::eigh_of(whole)?;
                Ok(Self::Whole {
                    modes: internal_modes(&values, &vectors, gradient, gauge),
                    vectors,
                    n: gradient.len(),
                })
            }
            PathHessian::Separate(separate) => {
                SeparateSpectrum::new(&separate, gradient).map(Self::Separate)
            }
            PathHessian::Elements(elements) => ElementSpectrum::new(elements, gradient, gauge)
                .map(|spectrum| Self::Elements(Box::new(spectrum))),
        }
    }

    /// Length of the product of the Hessian with the gradient.
    fn slope(&self) -> f64 {
        match self {
            Self::Whole { modes, .. } => blue_norm2(
                &modes
                    .iter()
                    .map(|mode| mode.value * mode.gradient)
                    .collect::<Vec<_>>(),
            ),
            Self::Separate(separate) => separate.slope(),
            Self::Elements(elements) => elements.slope(),
        }
    }

    fn largest(&self) -> f64 {
        match self {
            Self::Whole { modes, .. } => modes
                .iter()
                .fold(0.0_f64, |m, mode| m.max(mode.value.abs())),
            Self::Separate(separate) => separate.largest(),
            Self::Elements(elements) => elements.largest(),
        }
    }

    /// What the surfaces add to a step with this `damping`, when they have the gradient `there`
    /// at its end: the step from there with the same matrix and damping, without the part that
    /// the damping has left. `None` for a separate Hessian.
    fn correction(&self, step: &[f64], there: &[f64], damping: f64) -> Option<Vec<f64>> {
        let Self::Whole { modes, vectors, n } = self else {
            return None;
        };
        let [step, there] = [step, there].map(|vector| linalg::apply_qt(vectors, *n, *n, vector));
        let mut along = vec![0.0; *n];
        for Mode { value, column, .. } in modes {
            along[*column] =
                -(value * there[*column] + damping * step[*column]) / (value.powi(2) + damping);
        }
        Some(linalg::apply_q(vectors, *n, *n, &along))
    }

    /// The minimizer of the linear model of `|g|` inside the trust radius,
    /// `d = -sum_k lambda_k c_k / (lambda_k^2 + mu) v_k`.
    fn step(&self, radius: f64) -> TrustStep {
        let (largest, slope) = (self.largest(), self.slope());
        match self {
            Self::Whole { modes, vectors, n } => {
                let component = |mode: &Mode, damping: f64| {
                    mode.value * mode.gradient / (mode.value.powi(2) + damping)
                };
                let length = |damping: f64| -> f64 {
                    blue_norm2(
                        &modes
                            .iter()
                            .map(|mode| component(mode, damping))
                            .collect::<Vec<_>>(),
                    )
                };
                let regular = modes.iter().all(|mode| mode.value.abs() > 1e-12 * largest);
                let damping = trust_damping(radius, largest, slope, regular, length);
                let mut values = vec![0.0; *n];
                let mut predicted = 0.0;
                for mode in modes {
                    let along = component(mode, damping);
                    for (row, value) in values.iter_mut().enumerate() {
                        *value -= along * vectors[row * n + mode.column];
                    }
                    let square = mode.value.powi(2);
                    predicted += 0.5 * mode.gradient.powi(2) * square * (square + 2.0 * damping)
                        / (square + damping).powi(2);
                }
                TrustStep {
                    values,
                    length: length(damping),
                    damping,
                    predicted,
                }
            }
            Self::Separate(separate) => {
                let length = |damping: f64| blue_norm2(&separate.response(damping).step);
                let regular = separate.is_regular();
                let damping = trust_damping(radius, largest, slope, regular, length);
                let response = separate.response(damping);
                TrustStep {
                    values: separate.in_path_order(&response.step),
                    length: blue_norm2(&response.step),
                    damping,
                    predicted: separate.predicted(&response),
                }
            }
            Self::Elements(elements) => {
                let length = |damping: f64| blue_norm2(&elements.response(damping).step);
                let regular = elements.is_regular();
                let damping = trust_damping(radius, largest, slope, regular, length);
                let response = elements.response(damping);
                TrustStep {
                    length: blue_norm2(&response.step),
                    damping,
                    predicted: elements.predicted(&response),
                    values: response.step,
                }
            }
        }
    }
}

fn internal_modes(
    values: &[f64],
    vectors: &[f64],
    gradient: &[f64],
    gauge: Option<&Array2<f64>>,
) -> Vec<Mode> {
    let n = gradient.len();
    let along = |column: usize, direction: &mut dyn Iterator<Item = f64>| -> f64 {
        direction
            .enumerate()
            .map(|(row, value)| value * vectors[row * n + column])
            .sum()
    };
    let mut modes = Vec::with_capacity(n);
    for (column, &value) in values.iter().enumerate() {
        let rigid: f64 = gauge.map_or(0.0, |basis| {
            basis
                .axis_iter(Axis(1))
                .map(|q| along(column, &mut q.iter().copied()).powi(2))
                .sum()
        });
        if rigid <= 0.5 {
            modes.push(Mode {
                value,
                gradient: along(column, &mut gradient.iter().copied()),
                column,
            });
        }
    }
    modes
}

/// The internal fluctuation of a path with the lowest curvature at fixed `tau`.
pub(super) struct Fluctuation {
    /// Change of the path coordinates. Its largest component is one.
    pub direction: Vec<f64>,
    /// Second derivative of `S / hbar` along `direction`.
    pub curvature: f64,
}

/// Lowest internal eigenvector of the second derivatives of `S` by the path
/// coordinates. The rigid motions of the path are not internal.
pub(super) fn lowest_fluctuation<A: DiscreteAction>(
    action: &mut A,
    z: &[f64],
    samples: &A::Samples,
) -> Result<Fluctuation, SiError> {
    let n = z.len() - 1;
    let units = Units {
        period: action.period(),
        hbar: action.hbar(),
    };
    let gauge = action.rigid_basis(z)?;
    let matrix = match action.hessian(z, samples)? {
        PathHessian::Elements(elements) => elements.whole()?.into(),
        other => other,
    };
    let matrix = units.hessian(matrix, gauge.as_ref());
    let (curvature, mut direction) = match matrix {
        PathHessian::Whole(whole) => {
            let at_fixed_tau = whole.slice(s![..n, ..n]).to_owned();
            drop(whole);
            let (values, vectors) = linalg::eigh_of(at_fixed_tau)?;
            let lowest = internal_modes(&values, &vectors, &vec![0.0; n], gauge.as_ref())
                .into_iter()
                .min_by(|a, b| a.value.total_cmp(&b.value))
                .ok_or_else(|| SiError::value("the path has no internal coordinate"))?;
            let along = (0..n).map(|row| vectors[row * n + lowest.column]).collect();
            (lowest.value, along)
        }
        PathHessian::Separate(separate) => {
            SeparateSpectrum::new(&separate, &vec![0.0; n + 1])?.lowest()
        }
        PathHessian::Elements(_) => {
            return Err(SiError::runtime(
                "the lowest fluctuation needs the whole matrix",
            ));
        }
    };
    let largest = direction.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    direction.iter_mut().for_each(|value| *value /= largest);
    Ok(Fluctuation {
        direction,
        curvature: curvature / (largest * largest),
    })
}

/// Iterate from `z` to a stationary path and leave it in `z`.
///
/// The gradient always comes from the surfaces. The Hessian may be approximate,
/// because it only proposes the step. With such a Hessian, the decrease of `|g|`
/// over the predicted one stays below one however small the step is. So a ratio far
/// below one does not mean that the step is too long, and the trust radius grows as
/// in the routine HYBRD of MINPACK (Moré, Garbow and Hillstrom, User guide for
/// MINPACK-1, ANL-80-74, 1980, doi:10.2172/6997568): after a ratio of at least 0.5,
/// and after two steps in a row with a ratio of at least 0.1. `start` are the samples
/// at `z` when the caller already has them. The rigid motions of the starting path
/// stay the gauge of the iteration, and the final residual uses those of the final
/// path.
///
/// With exact Hessians, a free molecule also takes a step that makes `|g|` larger when the next
/// one with the same matrix is at most [`NEXT_STEP`] as long.
pub(super) fn find_stationary_path<A: DiscreteAction>(
    action: &mut A,
    z: &mut [f64],
    start: Option<A::Samples>,
    options: &NewtonOptions,
) -> Result<StationaryPath<A::Samples>, SiError> {
    let period = action.period();
    let units = Units {
        period,
        hbar: action.hbar(),
    };
    let n = z.len();
    let mut gauge = action.rigid_basis(z)?;
    let free = gauge.is_some();
    let (mut radius, largest_radius) = if free {
        (1.5, 8.0)
    } else if options.whole_steps {
        (f64::MAX, f64::MAX)
    } else {
        (4.0, 64.0)
    };
    let mut good_steps = 0;
    let mut samples = match start {
        Some(samples) => samples,
        None => action.sample(z)?,
    };
    let mut state = action.gradient(z, &samples);
    let mut scaled = units.gradient(&state.gradient, gauge.as_ref());
    let mut rounding = 0.0_f64;
    let mut iterations = 0;
    let mut refused = 0;
    loop {
        let target = options.tolerance.max(rounding);
        if scaled.residual <= target {
            if free {
                gauge = action.rigid_basis(z)?;
                scaled = units.gradient(&state.gradient, gauge.as_ref());
            }
            if scaled.residual <= target {
                break;
            }
        }
        if iterations == options.max_iterations {
            break;
        }
        let hessian = action.hessian(z, &samples)?;
        let error = units.rounding(&hessian, z, &state).min(LARGEST_TOLERANCE);
        let at_rounding = error > rounding && scaled.residual <= error;
        rounding = error;
        if at_rounding {
            continue;
        }
        let hessian = units.hessian(hessian, gauge.as_ref());
        let merit = blue_norm2(&scaled.values);
        let exact = gauge.as_ref().filter(|_| action.has_exact_hessian());
        let undamped = exact.and_then(|gauge| Undamped::new(&hessian, gauge));
        let whole_step = undamped.as_ref().and_then(|undamped| {
            let values = undamped.step(&hessian, &scaled.values)?;
            Some(TrustStep {
                length: blue_norm2(&values),
                values,
                damping: 0.0,
                predicted: 0.5 * merit.powi(2),
            })
        });
        let mut whole_step = whole_step.filter(|step| step.length <= radius);
        let mut hessian = Some(hessian);
        let mut spectrum = None;

        let mut accepted = None;
        let mut learned = false;
        for _ in refused..RADIUS_TRIES {
            if radius < SMALLEST_RADIUS {
                break;
            }
            let step = if let Some(step) = whole_step.take() {
                step
            } else {
                if let Some(hessian) = hessian.take() {
                    spectrum = Some(Spectrum::new(hessian, &scaled.values, gauge.as_ref())?);
                }
                let descending = spectrum.as_ref().filter(|spectrum| {
                    spectrum.slope() > f64::EPSILON * spectrum.largest() * merit
                });
                let Some(spectrum) = descending else {
                    break; // a minimum of |g| that is not a stationary path
                };
                spectrum.step(radius)
            };
            let mut change = step.values;
            remove_rigid(gauge.as_ref(), &mut change[..n - 1]);
            let split_change = change[n - 1];
            let scaled_change = exact.map(|_| change.clone());
            change[n - 1] *= period;
            let reach = change[..n - 1].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let trial: Vec<f64> = z.iter().zip(&change).map(|(a, b)| a + b).collect();
            if split_change.abs() > SPLIT_STEP
                || !split_allowed(trial[n - 1], period, options.min_split)
                || (free && reach > MOLECULE_STEP)
            {
                radius = 0.5 * step.length.min(radius);
                continue;
            }
            let trial_samples = action.sample(&trial)?;
            let trial_state = action.gradient(&trial, &trial_samples);
            let trial_scaled = units.gradient(&trial_state.gradient, gauge.as_ref());
            let trial_merit = blue_norm2(&trial_scaled.values);
            let ratio = 0.5 * (merit - trial_merit) * (merit + trial_merit) / step.predicted;
            let smaller = ratio > 1e-4 || trial_scaled.residual <= options.tolerance.max(rounding);
            let correction = scaled_change.filter(|_| !smaller).and_then(|change| {
                let there = &trial_scaled.values;
                let next = match &spectrum {
                    Some(spectrum) => spectrum.correction(&change, there, step.damping),
                    None => undamped.as_ref()?.step(hessian.as_ref()?, there),
                };
                Some(blue_norm2(&next?))
            });
            let closer = correction.is_some_and(|next| next <= NEXT_STEP * step.length);
            let better = smaller || closer;
            if let Some(label) = options.trace {
                let rejected = if better { "" } else { " rejected" };
                eprintln!(
                    "[{label}] {:>3} mu={:.2e} ratio={ratio:+.2} step={reach:.2e} dsplit={split_change:+.2e} |g|={merit:.3e}->{trial_merit:.3e} max={:.3e}@{} S/hbar={:.8} tau/B={:.6}{rejected}",
                    iterations + 1,
                    step.damping,
                    trial_scaled.residual,
                    trial_scaled.largest,
                    trial_state.action / units.hbar,
                    trial[n - 1] / period,
                );
            }
            if better {
                if ratio < 0.1 && !closer {
                    good_steps = 0;
                    radius = 0.5 * step.length.min(radius);
                } else {
                    good_steps += 1;
                    if closer || ratio >= 0.5 || good_steps > 1 {
                        radius = radius.max(2.0 * step.length).min(largest_radius);
                    }
                }
                accepted = Some((trial, trial_samples, trial_state, trial_scaled));
                break;
            }
            good_steps = 0;
            radius = 0.25 * step.length.min(radius);
            learned = action.learn_from_refused(&trial_samples);
            if learned {
                break;
            }
        }
        if learned {
            refused += 1;
            continue;
        }
        refused = 0;
        let Some((next, next_samples, next_state, next_scaled)) = accepted else {
            break;
        };
        z.copy_from_slice(&next);
        (samples, state, scaled) = (next_samples, next_state, next_scaled);
        iterations += 1;
    }
    let tolerance = options.tolerance.max(rounding);
    if free && scaled.residual > tolerance {
        scaled = units.gradient(&state.gradient, action.rigid_basis(z)?.as_ref());
    }
    Ok(StationaryPath {
        samples,
        action: state.action,
        residual: scaled.residual,
        at_tau: scaled.largest + 1 == n,
        tolerance,
        iterations,
    })
}

/// Newton steps from a converged `path` at `z` to a residual of `goal`.
///
/// They end where the noise of the gradient keeps the residual from falling. A step that
/// cannot be taken leaves the path as it is, so no converged path is refused here.
pub(super) fn improve<A: DiscreteAction>(
    action: &mut A,
    z: &mut [f64],
    mut path: StationaryPath<A::Samples>,
    goal: f64,
    min_split: f64,
) -> StationaryPath<A::Samples> {
    while path.converged() && path.residual > goal {
        let Ok(Some((trial, next))) = newton_step(action, z, &path, min_split) else {
            break;
        };
        let improved = next.residual <= IMPROVED * path.residual;
        if next.residual < path.residual {
            z.copy_from_slice(&trial);
            path = next;
        }
        if !improved {
            break;
        }
    }
    path
}

/// The path one whole Newton step from `path`. `None` where the residual is one of rounding,
/// and where the step is too long for a path that is close to the stationary one.
fn newton_step<A: DiscreteAction>(
    action: &mut A,
    z: &[f64],
    path: &StationaryPath<A::Samples>,
    min_split: f64,
) -> Result<Option<(Vec<f64>, StationaryPath<A::Samples>)>, SiError> {
    let (n, period) = (z.len(), action.period());
    let units = Units {
        period,
        hbar: action.hbar(),
    };
    let gauge = action.rigid_basis(z)?;
    let state = action.gradient(z, &path.samples);
    let scaled = units.gradient(&state.gradient, gauge.as_ref());
    let hessian = action.hessian(z, &path.samples)?;
    if scaled.residual <= units.rounding(&hessian, z, &state) {
        return Ok(None);
    }
    let spectrum = Spectrum::new(
        units.hessian(hessian, gauge.as_ref()),
        &scaled.values,
        gauge.as_ref(),
    )?;
    let mut change = spectrum.step(f64::MAX).values;
    remove_rigid(gauge.as_ref(), &mut change[..n - 1]);
    let split_change = change[n - 1];
    change[n - 1] *= period;
    let trial: Vec<f64> = z.iter().zip(&change).map(|(a, b)| a + b).collect();
    let near = change[..n - 1].iter().all(|v| v.abs() <= MOLECULE_STEP)
        && split_change.abs() <= SPLIT_STEP
        && split_allowed(trial[n - 1], period, min_split);
    if !near {
        return Ok(None);
    }
    let samples = action.sample(&trial)?;
    let state = action.gradient(&trial, &samples);
    let scaled = units.gradient(&state.gradient, action.rigid_basis(&trial)?.as_ref());
    let next = StationaryPath {
        samples,
        action: state.action,
        residual: scaled.residual,
        at_tau: scaled.largest + 1 == n,
        tolerance: path.tolerance,
        iterations: path.iterations + 1,
    };
    Ok(Some((trial, next)))
}
