//! Error of `ln κ` from Hessian-vector products that are differences of
//! forces.
//!
//! The orbit and its action come from the forces, so they have no part in
//! this. The products enter `ln κ` through the determinant of the
//! fluctuations and the vibrations of the saddle. To first order in the error
//! `E` of the Hessian, `δ ln κ = −½ tr(G E)` with the Green's function `G` of
//! the fluctuations, which is largest along a soft mode.
//!
//! `E` is measured at a few points of the orbit: each product is made with
//! the step of the run and with half of it, and the order of the formula turns
//! the difference into the error of the longer step.
//!
//! That error is not linear in the direction of a product, so `E` is not a
//! matrix. On the bent orbit of H + CH4 at 55 K the error along the softest
//! mode has the opposite sign and three times the size of the one put
//! together from the coordinate axes. The determinant takes its products along
//! propagated columns, which are neither. Both are therefore measured and
//! their sizes added.
//!
//! The change is taken in [`GROUPS`] stretches of the orbit whose sizes are
//! added too, so errors of opposite sign do not cancel. Noise in the forces
//! enters the shorter step twice as strongly, and few products are averaged
//! here, so noise makes the result larger. It is still a sample of the noise
//! and not a bound on it.

use std::f64::consts::{PI, SQRT_2};

use crate::chirp::ChirpMap;
use crate::cold::system_motion;
use crate::error::SiError;
use crate::interpolated::{ScatteredTable, Path};
use crate::pes::unit_directions;
use crate::spectral::ExternalMotion;
use crate::{linalg, ColdSystem};

/// Stretches of the orbit whose errors are added by size.
const GROUPS: usize = 8;
/// Modes along which the products are measured besides the coordinate axes.
/// Two, for a degenerate bend.
pub(crate) const SOFT_MODES: usize = 2;
/// Largest number of cosines, and of sines, of the fluctuations.
const WAVES: usize = 32;
/// Largest order of a matrix that is diagonalized, unless eight waves need
/// more.
const ORDER: usize = 1152;

/// A converged orbit `x(θ) = Σ_k c_k b_k(φ(θ))` in Cartesian coordinates.
#[derive(Clone, Debug)]
pub(crate) struct Orbit {
    pub coeff: Vec<f64>,
    pub k_count: usize,
    pub map: ChirpMap,
}

impl Orbit {
    pub fn new(coeff: &[f64], k_count: usize, map: ChirpMap) -> Self {
        Self {
            coeff: coeff.to_vec(),
            k_count,
            map,
        }
    }

    /// Cartesian coordinates at the mapped angle `phi`.
    pub fn at_mapped(&self, phi: f64) -> Vec<f64> {
        let d = self.coeff.len() / self.k_count;
        let mut x = vec![0.0; d];
        for (k, row) in self.coeff.chunks_exact(d).enumerate() {
            let basis = self.map.basis(k, phi, 0);
            for (x, c) in x.iter_mut().zip(row) {
                *x += basis * c;
            }
        }
        x
    }

    /// `count` geometries at equal steps of the mapped angle.
    fn places(&self, count: usize) -> Vec<Vec<f64>> {
        (0..count)
            .map(|i| self.at_mapped(PI * (i as f64 + 0.5) / count as f64))
            .collect()
    }

    /// Cartesian coordinates at the angle `2 π τ / β`.
    pub fn at(&self, theta: f64) -> Result<Vec<f64>, SiError> {
        Ok(self.at_mapped(self.map.forward(theta)?))
    }
}

/// Mass-weighted Hessian and the error of its products at one geometry.
struct Measured {
    hessian: Vec<f64>,
    error: Vec<f64>,
}

/// A geometry with a direction, or the two products there.
pub(crate) type Row = (Vec<f64>, Vec<f64>);

/// Products that [`ln_kappa_step_error`] asks for in `d` coordinates.
pub(crate) fn step_error_products(d: usize, points: usize) -> usize {
    d + points * (d + SOFT_MODES)
}

/// `pairs` returns `H v` from the step of the run and from half of it, for
/// each geometry with a direction `v` that it is given.
/// `order` is the power of the step in the error of the first.
pub(crate) fn ln_kappa_step_error(
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    order: i32,
    points: usize,
    mut pairs: impl FnMut(&[Row]) -> Result<Vec<Row>, SiError>,
) -> Result<f64, SiError> {
    let d = system.masses.len();
    let root: Vec<f64> = system.masses.iter().map(|m| m.sqrt()).collect();
    let extrapolate = extrapolation(order);
    let motion = system_motion(system)?;
    let at_saddle = saddle_step_error(system, beta, order, &mut pairs)?;
    let places = orbit.places(points);
    let along = measure(system.masses, &places, order, &mut pairs)?;
    let response = Response::new(system, beta, orbit, motion, &along)?;

    let count = GROUPS.min(points);
    let mut axes = vec![0.0; count];
    let mut soft = vec![0.0; count];
    let along_modes: Vec<Row> = places
        .iter()
        .enumerate()
        .flat_map(|(i, x)| response.soft.iter().map(move |mode| (i, x, mode)))
        .map(|(i, x, mode)| {
            let shape = mode.along[i * d..(i + 1) * d].iter().zip(&root);
            (x.clone(), shape.map(|(u, root)| u / root).collect())
        })
        .collect();
    let mut products = along_modes.iter().zip(pairs(&along_modes)?);
    for (i, at) in along.iter().enumerate() {
        let group = i * count / points;
        axes[group] += 0.5 * dot(&response.green[i], &at.error);
        for (mode, ((_, v), (run, half))) in response.soft.iter().zip(products.by_ref()) {
            let miss = extrapolate * (dot(v, &run) - dot(v, &half));
            soft[group] += 0.5 * response.weight[i] / mode.value * miss;
        }
    }
    let size = |groups: &[f64]| groups.iter().map(|g| g.abs()).sum::<f64>();
    finite(size(&axes) + size(&soft) + at_saddle)
}

/// Points of the orbit where [`measured_step_error`] reads the Hessian.
const READ_AT: usize = 32;

/// Hessians that a rate measured along the orbit as differences of forces.
pub(crate) struct MeasuredAlong<'a> {
    pub orbit: &'a Orbit,
    pub path: &'a Path,
    /// Geometries of the measured Hessians in the order of the path.
    pub sites: Vec<&'a [f64]>,
    pub saddle: &'a [f64],
    pub saddle_hessian: &'a [f64],
    /// Cartesian Hessians at [`MeasuredAlong::places`].
    pub hessians: Vec<Vec<f64>>,
}

impl MeasuredAlong<'_> {
    pub fn places(orbit: &Orbit) -> Vec<Vec<f64>> {
        orbit.places(READ_AT)
    }
}

/// Error of `ln κ` when its determinant reads whole Hessians that were made of
/// products at a few places of the orbit.
///
/// No other direction of a product occurs, so the error is a matrix at each
/// place, and nothing is measured along soft modes. `error(x)` returns that of
/// the Cartesian Hessian. It is asked at the saddle and at all sites with `everywhere`, and
/// otherwise at the saddle and at both ends of the orbit, where the saddle also
/// stands for the middle of the path.
pub(crate) fn measured_step_error(
    system: &ColdSystem<'_>,
    beta: f64,
    along: &MeasuredAlong<'_>,
    everywhere: bool,
    mut error: impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<f64, SiError> {
    let motion = system_motion(system)?;
    let weighted = |cartesian: &[f64]| mass_weighted(system.masses, cartesian);
    let mut errors_at = |x: &[f64]| error(x).map(|errors| weighted(&errors));
    let at_saddle = errors_at(along.saddle)?;
    let mut sites = along.sites.clone();
    if !everywhere {
        sites = match (along.sites.first(), along.sites.last()) {
            (Some(first), Some(last)) => vec![first, last],
            _ => Vec::new(),
        };
    }
    let mut known = Vec::with_capacity(sites.len() + 1);
    for x in sites {
        known.push((place(along.path, x)?, errors_at(x)?));
    }
    if !everywhere {
        known.push((place(along.path, along.saddle)?, at_saddle.clone()));
    }
    let table = ScatteredTable::new(known)?;
    let along_orbit: Vec<Measured> = MeasuredAlong::places(along.orbit)
        .iter()
        .zip(&along.hessians)
        .map(|(x, hessian)| {
            Ok(Measured {
                hessian: weighted(hessian),
                error: table.at(place(along.path, x)?),
            })
        })
        .collect::<Result<_, SiError>>()?;
    let response = Response::new(system, beta, along.orbit, motion, &along_orbit)?;
    let mut groups = [0.0; GROUPS];
    for (i, (green, measured)) in response.green.iter().zip(&along_orbit).enumerate() {
        groups[i * GROUPS / READ_AT] += 0.5 * dot(green, &measured.error);
    }
    let vibrations = saddle_response(system, beta, motion, &weighted(along.saddle_hessian))?;
    finite(groups.iter().map(|g| g.abs()).sum::<f64>() + dot(&vibrations, &at_saddle).abs())
}

/// Standard deviation of `ln κ` when each component of the products behind the
/// Hessians of `along` has an independent error of standard deviation `noise`.
///
/// The learnt Hessians average over their neighbours, so this is on the large
/// side.
pub(crate) fn noise_of_ln_kappa(
    system: &ColdSystem<'_>,
    beta: f64,
    along: &MeasuredAlong<'_>,
    noise: f64,
) -> Result<f64, SiError> {
    let d = system.masses.len();
    let motion = system_motion(system)?;
    let along_orbit: Vec<Measured> = along
        .hessians
        .iter()
        .map(|hessian| Measured {
            hessian: mass_weighted(system.masses, hessian),
            error: Vec::new(),
        })
        .collect();
    let response = Response::new(system, beta, along.orbit, motion, &along_orbit)?;
    let count = along.sites.len();
    let shares = ScatteredTable::new(
        (along.sites.iter().enumerate())
            .map(|(i, x)| {
                let mut one = vec![0.0; count];
                one[i] = 1.0;
                Ok((place(along.path, x)?, one))
            })
            .collect::<Result<_, SiError>>()?,
    )?;
    let mut slopes = vec![vec![0.0; d * d]; count];
    for (green, x) in response
        .green
        .iter()
        .zip(MeasuredAlong::places(along.orbit))
    {
        for (slope, share) in slopes.iter_mut().zip(shares.at(place(along.path, &x)?)) {
            for (sum, g) in slope.iter_mut().zip(green) {
                *sum += 0.5 * share * g;
            }
        }
    }
    let saddle = mass_weighted(system.masses, along.saddle_hessian);
    slopes.push(saddle_response(system, beta, motion, &saddle)?);
    let squares: f64 = slopes
        .iter()
        .map(|slope| {
            let cartesian = mass_weighted(system.masses, slope);
            dot(&cartesian, &cartesian)
        })
        .sum();
    finite(noise * squares.sqrt())
}

/// `M^{-1/2} H M^{-1/2}`, symmetrized.
fn mass_weighted(masses: &[f64], h: &[f64]) -> Vec<f64> {
    let d = masses.len();
    let mut out = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..d {
            out[a * d + b] =
                0.5 * (h[a * d + b] + h[b * d + a]) / (masses[a].sqrt() * masses[b].sqrt());
        }
    }
    out
}

fn place(path: &Path, x: &[f64]) -> Result<f64, SiError> {
    path.nearest(x)
        .ok_or_else(|| SiError::runtime("step error of the products: the orbit has no length"))
}

/// The part of [`ln_kappa_step_error`] from the vibrations of the saddle, which
/// is all of it when the determinant has exact Hessians. It asks for one
/// product for each coordinate.
pub(crate) fn saddle_step_error(
    system: &ColdSystem<'_>,
    beta: f64,
    order: i32,
    pairs: impl FnMut(&[Row]) -> Result<Vec<Row>, SiError>,
) -> Result<f64, SiError> {
    let motion = system_motion(system)?;
    let saddle = measure(system.masses, &[system.x_ts.to_vec()], order, pairs)?.remove(0);
    let response = saddle_response(system, beta, motion, &saddle.hessian)?;
    finite(dot(&response, &saddle.error).abs())
}

fn finite(error: f64) -> Result<f64, SiError> {
    if error.is_finite() {
        Ok(error)
    } else {
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("step error of the products"),
        })
    }
}

/// Takes the change between a step and half of it to the error of the step.
pub(crate) fn extrapolation(order: i32) -> f64 {
    1.0 / (1.0 - 0.5_f64.powi(order))
}

fn measure(
    masses: &[f64],
    places: &[Vec<f64>],
    order: i32,
    mut pairs: impl FnMut(&[Row]) -> Result<Vec<Row>, SiError>,
) -> Result<Vec<Measured>, SiError> {
    let d = masses.len();
    let axes: Vec<Row> = places.iter().flat_map(|x| unit_directions(x)).collect();
    let products = pairs(&axes)?;
    let at_place = |products: &[Row]| {
        let mut hessian = vec![0.0; d * d];
        let mut error = vec![0.0; d * d];
        for (a, (run, half)) in products.iter().enumerate() {
            for b in 0..d {
                let scale = 0.5 / (masses[a].sqrt() * masses[b].sqrt());
                let miss = extrapolation(order) * (run[b] - half[b]);
                for at in [a * d + b, b * d + a] {
                    hessian[at] += scale * run[b];
                    error[at] += scale * miss;
                }
            }
        }
        Measured { hessian, error }
    };
    Ok(products.chunks(d).map(at_place).collect())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Derivative of `Σ ln 2 sinh(β ω / 2)` over the vibrations of the saddle by
/// its mass-weighted Hessian.
fn saddle_response(
    system: &ColdSystem<'_>,
    beta: f64,
    motion: ExternalMotion,
    hessian: &[f64],
) -> Result<Vec<f64>, SiError> {
    let d = system.masses.len();
    let (rigid, count) = rigid_motions(system.x_ts, system.masses, motion)?;
    let mut projected = hessian.to_vec();
    project_symmetric(&rigid, d, count, &mut projected);
    let (values, vectors) = linalg::eigh(&projected, d)?;
    let mut out = vec![0.0; d * d];
    for (mode, value) in values.iter().enumerate() {
        let v: Vec<f64> = (0..d).map(|a| vectors[a * d + mode]).collect();
        if *value <= 0.0 || overlap(&rigid, count, &v) > 0.5 {
            continue;
        }
        let omega = value.sqrt();
        let slope = beta / (4.0 * omega * (0.5 * beta * omega).tanh());
        for a in 0..d {
            for b in 0..d {
                out[a * d + b] += slope * v[a] * v[b];
            }
        }
    }
    Ok(out)
}

/// A mode of the fluctuations with its shape at the measured points.
struct Mode {
    value: f64,
    along: Vec<f64>,
}

/// Inverse `G` of the fluctuations `A = −∂²_τ + H` about the orbit.
struct Response {
    /// `δ ln |det A| = Σ_i tr(green_i δH_i)` over the measured points `i`.
    green: Vec<Vec<f64>>,
    /// Part of the period that each measured point stands for.
    weight: Vec<f64>,
    /// The [`SOFT_MODES`] modes of smallest `|value|`.
    soft: Vec<Mode>,
}

/// Cosines or sines of the period, orthonormal under its mean.
#[derive(Clone, Copy)]
enum Parity {
    Even,
    Odd,
}

impl Parity {
    fn wave(self, k: usize) -> usize {
        match self {
            Self::Even => k,
            Self::Odd => k + 1,
        }
    }

    fn at(self, k: usize, theta: f64) -> f64 {
        let angle = self.wave(k) as f64 * theta;
        match self {
            Self::Even if k == 0 => 1.0,
            Self::Even => SQRT_2 * angle.cos(),
            Self::Odd => SQRT_2 * angle.sin(),
        }
    }
}

impl Response {
    /// `A` is a dense matrix in cosines and sines of the period, without the
    /// rigid motions and the velocity of the orbit. Eliminating a ring
    /// polymer bead by bead would be cheaper, but it loses to rounding the
    /// eigenvalue for turning a bent orbit about its axis.
    fn new(
        system: &ColdSystem<'_>,
        beta: f64,
        orbit: &Orbit,
        motion: ExternalMotion,
        along: &[Measured],
    ) -> Result<Self, SiError> {
        let (d, points) = (system.masses.len(), along.len());
        let waves = orbit.k_count.min(WAVES).min(ORDER / d).max(8);
        let n = 4 * waves;
        let theta: Vec<f64> = (0..n).map(|j| PI * (j as f64 + 0.5) / n as f64).collect();
        let mut x = Vec::with_capacity(n * d);
        // Hessian at each node of `theta` from the measured ones.
        let mut weights = vec![0.0; n * points];
        for (theta, row) in theta.iter().zip(weights.chunks_exact_mut(points)) {
            let phi = orbit.map.forward(*theta)?;
            x.extend(orbit.at_mapped(phi));
            for (i, w) in row.iter_mut().enumerate() {
                let at = PI * (i as f64 + 0.5) / points as f64;
                let series: f64 = (1..points)
                    .map(|k| 2.0 * (k as f64 * at).cos() * (k as f64 * phi).cos())
                    .sum();
                *w = (1.0 + series) / points as f64;
            }
        }
        // Mean of `H cos(mθ)` over the period.
        let mut harmonics = vec![0.0; 2 * waves * d * d];
        for (m, harmonic) in harmonics.chunks_exact_mut(d * d).enumerate() {
            for (i, point) in along.iter().enumerate() {
                let c = (0..n)
                    .map(|j| (m as f64 * theta[j]).cos() * weights[j * points + i])
                    .sum::<f64>()
                    / n as f64;
                for (h, v) in harmonic.iter_mut().zip(&point.hessian) {
                    *h += c * v;
                }
            }
        }
        let measured: Vec<f64> = (0..points)
            .map(|i| {
                let phi = PI * (i as f64 + 0.5) / points as f64;
                orbit.map.inverse(phi).map(|at| at.theta)
            })
            .collect::<Result<_, _>>()?;

        let mut out = Self {
            green: vec![vec![0.0; d * d]; points],
            weight: (0..points)
                .map(|i| (0..n).map(|j| weights[j * points + i]).sum::<f64>() / n as f64)
                .collect(),
            soft: Vec::new(),
        };
        let size = waves * d;
        for parity in [Parity::Even, Parity::Odd] {
            let mut a = fluctuations(parity, beta, d, waves, &harmonics);
            let zero = zero_modes(parity, system, motion, &x, &theta, waves)?;
            project_symmetric(&zero.0, size, zero.1, &mut a);
            let (values, vectors) = linalg::eigh(&a, size)?;
            let mut green = vec![0.0; n * d * d];
            for (mode, value) in values.iter().enumerate() {
                let v: Vec<f64> = (0..size).map(|i| vectors[i * size + mode]).collect();
                if overlap(&zero.0, zero.1, &v) > 0.5 {
                    continue;
                }
                let shape = |theta: f64| {
                    let mut u = vec![0.0; d];
                    for (k, row) in v.chunks_exact(d).enumerate() {
                        let basis = parity.at(k, theta);
                        for (u, v) in u.iter_mut().zip(row) {
                            *u += basis * v;
                        }
                    }
                    u
                };
                for (theta, block) in theta.iter().zip(green.chunks_exact_mut(d * d)) {
                    let u = shape(*theta);
                    for (row, left) in block.chunks_exact_mut(d).zip(&u) {
                        let scale = left / (value * n as f64);
                        for (g, right) in row.iter_mut().zip(&u) {
                            *g += scale * right;
                        }
                    }
                }
                let place = out
                    .soft
                    .partition_point(|other| other.value.abs() <= value.abs());
                if place < SOFT_MODES {
                    let along = measured.iter().flat_map(|theta| shape(*theta)).collect();
                    out.soft.insert(
                        place,
                        Mode {
                            value: *value,
                            along,
                        },
                    );
                    out.soft.truncate(SOFT_MODES);
                }
            }
            for (row, block) in weights.chunks_exact(points).zip(green.chunks_exact(d * d)) {
                for (w, out) in row.iter().zip(&mut out.green) {
                    for (out, g) in out.iter_mut().zip(block) {
                        *out += w * g;
                    }
                }
            }
        }
        Ok(out)
    }
}

/// `−∂²_τ + H` between the waves of one parity, from the harmonics of `H`.
fn fluctuations(parity: Parity, beta: f64, d: usize, waves: usize, harmonics: &[f64]) -> Vec<f64> {
    let size = waves * d;
    let omega = 2.0 * PI / beta;
    let mut a = vec![0.0; size * size];
    for k in 0..waves {
        for l in 0..waves {
            let (p, q) = (parity.wave(k), parity.wave(l));
            let near = &harmonics[p.abs_diff(q) * d * d..][..d * d];
            // The last sine reaches one harmonic beyond the table.
            let far = harmonics.get((p + q) * d * d..(p + q + 1) * d * d);
            let (norm, sign) = match parity {
                Parity::Even if k == 0 && l == 0 => (0.5, 1.0),
                Parity::Even if k == 0 || l == 0 => (0.5 * SQRT_2, 1.0),
                Parity::Even => (1.0, 1.0),
                Parity::Odd => (1.0, -1.0),
            };
            for r in 0..d {
                for c in 0..d {
                    let e = r * d + c;
                    a[(k * d + r) * size + l * d + c] =
                        norm * (near[e] + sign * far.map_or(0.0, |far| far[e]));
                }
            }
        }
        for r in 0..d {
            a[(k * d + r) * (size + 1)] += (parity.wave(k) as f64 * omega).powi(2);
        }
    }
    a
}

/// Orthonormal zero modes of the orbit `x(theta)`: its rigid motions among the
/// cosines and its velocity among the sines.
fn zero_modes(
    parity: Parity,
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    x: &[f64],
    theta: &[f64],
    waves: usize,
) -> Result<(Vec<f64>, usize), SiError> {
    let d = system.masses.len();
    let (fields, count) = match parity {
        Parity::Even => rigid_motions(x, system.masses, motion)?,
        Parity::Odd => {
            let y = x
                .iter()
                .enumerate()
                .map(|(i, x)| x * system.masses[i % d].sqrt());
            (y.collect(), 1)
        }
    };
    if count == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut out = vec![0.0; waves * d * count];
    for (k, rows) in out.chunks_exact_mut(d * count).enumerate() {
        for (theta, field) in theta.iter().zip(fields.chunks_exact(d * count)) {
            let basis = match parity {
                Parity::Even => parity.at(k, *theta),
                // `∂_θ cos(kθ) = −k sin(kθ)` turns the cosines of the orbit
                // into the sines of its velocity.
                Parity::Odd => {
                    let wave = parity.wave(k) as f64;
                    wave * (wave * theta).cos()
                }
            };
            for (out, field) in rows.iter_mut().zip(field) {
                *out += basis * field;
            }
        }
    }
    linalg::orthonormal_span(&out, waves * d, count)
}

/// `P A P` with the projector `P` onto the complement of the orthonormal
/// columns `q`.
fn project_symmetric(q: &[f64], n: usize, count: usize, a: &mut [f64]) {
    for _ in 0..2 {
        for row in a.chunks_exact_mut(n) {
            linalg::project_out(q, n, count, row);
        }
        for i in 0..n {
            for j in 0..i {
                a.swap(i * n + j, j * n + i);
            }
        }
    }
}

/// Squared norm of the part of the unit vector `v` in the columns `q`.
fn overlap(q: &[f64], count: usize, v: &[f64]) -> f64 {
    linalg::apply_qt(q, v.len(), count, v)
        .iter()
        .map(|c| c * c)
        .sum()
}

/// Orthonormal mass-weighted translations and rotations of the beads `x`.
fn rigid_motions(
    x: &[f64],
    masses: &[f64],
    motion: ExternalMotion,
) -> Result<(Vec<f64>, usize), SiError> {
    let columns = match motion {
        ExternalMotion::None => return Ok((Vec::new(), 0)),
        ExternalMotion::Periodic => 3,
        ExternalMotion::Molecule { .. } => 6,
    };
    let d = masses.len();
    let mut centre = [0.0; 3];
    let mut total = 0.0;
    for (i, v) in x.iter().enumerate() {
        centre[i % 3] += masses[i % d] * v;
        total += masses[i % d];
    }
    centre.iter_mut().for_each(|c| *c *= 3.0 / total);
    let mut out = vec![0.0; x.len() * columns];
    for (row, entries) in out.chunks_exact_mut(columns).enumerate() {
        let axis = row % 3;
        let first = row - axis;
        let root = masses[row % d].sqrt();
        entries[axis] = root;
        if columns == 6 {
            // Component `axis` of `e_k × r`.
            let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
            entries[3 + next] = root * (x[first + last] - centre[last]);
            entries[3 + last] = -root * (x[first + next] - centre[next]);
        }
    }
    linalg::orthonormal_span(&out, x.len(), columns)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BETA: f64 = 9.0;

    /// A barrier with a vibration across it whose error is `miss`, for a step
    /// error of fourth order. Returns the estimate, the part of the saddle in
    /// it and the vibration's squared frequency.
    fn estimate(miss: f64) -> (f64, f64, f64) {
        let first = 2.0 * PI / BETA;
        let barrier = -1.1 * first * first;
        let vibration = 0.3 * first * first;
        let system = ColdSystem {
            masses: &[1.0, 1.0],
            x_ts: &[0.0, 0.0],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut coeff = vec![0.0; 2 * 24];
        coeff[2] = 0.1;
        let orbit = Orbit::new(&coeff, 24, ChirpMap::plain(0.5 * PI).expect("map"));
        let pairs = |asked: &[Row]| {
            let both = |(_, v): &Row| {
                let product = |miss: f64| vec![barrier * v[0], (vibration + miss) * v[1]];
                (product(miss), product(miss / 16.0))
            };
            Ok(asked.iter().map(both).collect())
        };
        let error = ln_kappa_step_error(&system, BETA, &orbit, 4, 16, pairs);
        let saddle = saddle_step_error(&system, BETA, 4, pairs);
        (
            error.expect("estimate"),
            saddle.expect("estimate"),
            vibration,
        )
    }

    #[test]
    fn the_step_error_of_a_vibration_has_its_closed_form() {
        let miss = 1e-6;
        let (error, saddle, square) = estimate(miss);
        let omega = square.sqrt();
        // The orbit and the saddle have the same vibration. Its slowest wave
        // is also one of the soft modes.
        let ring = BETA / (4.0 * omega * (0.5 * BETA * omega).tanh()) * miss;
        assert!(
            (saddle / ring - 1.0).abs() < 0.01,
            "{saddle:.6e} {ring:.6e}"
        );
        let expected = 2.0 * ring + 0.5 * miss / square;
        assert!(
            (error / expected - 1.0).abs() < 0.01,
            "{error:.6e} {expected:.6e}"
        );
        assert!((estimate(-miss).0 / error - 1.0).abs() < 1e-4);
    }

    #[test]
    fn whole_hessians_show_the_error_of_the_vibration_at_few_places() {
        let first = 2.0 * PI / BETA;
        let (barrier, vibration) = (-1.1 * first * first, 0.3 * first * first);
        let system = ColdSystem {
            masses: &[1.0, 1.0],
            x_ts: &[0.0, 0.0],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut coeff = vec![0.0; 2 * 24];
        coeff[2] = 0.1;
        let map = ChirpMap::plain(0.5 * PI).expect("map");
        let orbit = Orbit::new(&coeff, 24, map);
        let path = Path::of_orbit(&[1.0, 1.0], &coeff, 24, map).expect("path");
        let sites: Vec<Vec<f64>> = [-1.0, -0.4, 0.4, 1.0].map(|u| path.position(u)).to_vec();
        let hessian = vec![barrier, 0.0, 0.0, vibration];
        let along = MeasuredAlong {
            orbit: &orbit,
            path: &path,
            sites: sites.iter().map(Vec::as_slice).collect(),
            saddle: &[0.0, 0.0],
            saddle_hessian: &hessian,
            hessians: vec![hessian.clone(); READ_AT],
        };
        let miss = 1e-6;
        let omega = vibration.sqrt();
        let ring = BETA / (4.0 * omega * (0.5 * BETA * omega).tanh()) * miss;
        for (everywhere, places) in [(true, 5), (false, 3)] {
            let mut asked = 0;
            let error = measured_step_error(&system, BETA, &along, everywhere, |_| {
                asked += 1;
                Ok(vec![0.0, 0.0, 0.0, miss])
            })
            .expect("estimate");
            assert_eq!(asked, places);
            assert!(
                (error / (2.0 * ring) - 1.0).abs() < 0.01,
                "{error:.6e} {ring:.6e}"
            );
        }
    }

    #[test]
    fn noise_adds_the_squares_of_what_each_product_does() {
        let first = 2.0 * PI / BETA;
        let system = ColdSystem {
            masses: &[1.0, 2.0],
            x_ts: &[0.0, 0.0],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut coeff = vec![0.0; 2 * 24];
        coeff[2] = 0.1;
        let map = ChirpMap::plain(0.5 * PI).expect("map");
        let orbit = Orbit::new(&coeff, 24, map);
        let path = Path::of_orbit(&[1.0, 2.0], &coeff, 24, map).expect("path");
        let sites: Vec<Vec<f64>> = [-1.0, 1.0].map(|u| path.position(u)).to_vec();
        let hessian = vec![-1.1 * first * first, 0.02, 0.02, 0.6 * first * first];
        let along = MeasuredAlong {
            orbit: &orbit,
            path: &path,
            sites: sites.iter().map(Vec::as_slice).collect(),
            saddle: &[0.0, 0.0],
            saddle_hessian: &hessian,
            hessians: vec![hessian.clone(); READ_AT],
        };
        let noise = 1e-6;
        let mut squares = 0.0;
        for place in 0..3 {
            for component in 0..4 {
                let mut asked = 0;
                let error = measured_step_error(&system, BETA, &along, true, |_| {
                    let mut one = vec![0.0; 4];
                    if asked == place {
                        one[component] = noise;
                    }
                    asked += 1;
                    Ok(one)
                });
                squares += error.expect("effect").powi(2);
            }
        }
        let all = noise_of_ln_kappa(&system, BETA, &along, noise).expect("noise");
        assert!((all / squares.sqrt() - 1.0).abs() < 1e-6, "{all} {squares}");
    }

    #[test]
    fn products_without_a_step_error_add_nothing() {
        let (error, saddle, _) = estimate(0.0);
        assert_eq!((error, saddle), (0.0, 0.0));
    }
}
