//! How well quadratic surfaces know the width of a seam.
//!
//! The curvature of the seam is a sum over both states with the weights of the crossing point. In
//! the inverted regime one weight is negative, and the seam is flat where the two parts nearly
//! cancel. Higher orders, which the files do not have, then decide how wide it is.
//!
//! The Hessians of the reactant at its minimum and at the crossing point together have a part of
//! its third order: how the second derivatives change along the way between the two structures. No
//! file has the third order of the product. What these orders can change is an error of the rate
//! and no correction of it: the third order of the product and the fourth order of both states are
//! as large as the known part.
//!
//! A surface that is quadratic in one kind of coordinates has a third order in another. The change
//! is therefore taken from two surfaces: one that is quadratic in lengths and angles, and the one
//! of the rate, which is quadratic in the places of the atoms. Where one of them has the Hessian of
//! the minimum, the files show nothing beyond it, so the smaller effect on the width counts.
//!
//! The width is an integral along the softest way through the seam. The other vibrations are
//! harmonic around the lowest point of the seam at each place of this way. Only the third order
//! along this way counts. That of a bond is large and gives a surface without a bottom a few tenths
//! of a bohr away, so it says nothing about the error, and a stiff bond does not go that far.

use ndarray::{Array1, Array2};
use rgsafemath_core::{exp_certified, ln_certified};

use super::valence::Bent;
use crate::error::SiError;
use crate::linalg;
use crate::nonadiabatic_lobatto::row_major;

/// Places on each side of the crossing point, and how far they go in widths of the seam.
const PLACES: usize = 150;
const FARTHEST: f64 = 8.0;
/// Newton steps for the lowest point of the seam at a place, and the last one in widths.
const STEPS: usize = 30;
const FOUND: f64 = 1e-9;
/// Distance of that point from the way in widths from which the surfaces have no meaning.
const AWAY: f64 = 50.0;

/// Swing over the seam from which the quadratic surfaces do not know its width. This number is
/// chosen and not calculated: among random molecules with a flat seam it separates best the rates
/// that are off by more than their error from the others.
const LARGEST_SWING: f64 = 0.475;

/// Warning of a row whose seam is flat and that `has_error` or has none.
pub(super) fn warning(has_error: bool) -> String {
    let open = if has_error {
        "the rate can be off by more than its error"
    } else {
        "the row has no error"
    };
    format!(
        "the molecule swings far along the seam of the two states at the crossing point. How wide \
         the seam is there depends on third and higher derivatives, which the files do not have, \
         and {open}"
    )
}

/// What a rate leaves out because the files stop at the second order.
#[derive(Clone, Copy, Debug)]
pub(super) struct SeamWidth {
    /// In `ln k`: the known part of the third order of the reactant, which also stands for the
    /// fourth order, and a third order of the product of the same size with either sign. `None`
    /// where the third order leaves no width.
    pub ln_error: Option<f64>,
    /// Swing of the softest vibration along the seam in radians, or as a part of a bond length,
    /// times the curvatures of both states over the one that they leave. The swing at the minimum
    /// of the reactant is taken off: a turn that is as free there changes both widths, and the rate
    /// has their ratio.
    swing: f64,
    /// Everything else in the error of the rate.
    others: Option<f64>,
}

impl SeamWidth {
    #[cfg(test)]
    pub fn unknown() -> Self {
        Self {
            ln_error: None,
            swing: 0.0,
            others: None,
        }
    }

    /// Whether the second derivatives do not say how wide the seam is.
    pub fn is_flat(self) -> bool {
        let exceeds = |error: f64| self.others.is_some_and(|others| error >= others);
        self.swing >= LARGEST_SWING || self.ln_error.is_none_or(exceeds)
    }
}

/// Third orders of the reactant and the product, or their shares of the known one.
type Shares = [f64; 2];

/// The seam of two bent states around their lowest crossing.
#[derive(Clone, Debug)]
pub(super) struct FlatSeam {
    slopes: [Array1<f64>; 2],
    curvatures: [Array2<f64>; 2],
    share: f64,
    /// Displacement along the way for a change of one of its coordinate.
    along: Array1<f64>,
    third: ThirdOrder,
    /// Directions that leave the coordinate as it is, one per column.
    across: Array2<f64>,
    /// Smallest and largest change of the coordinate.
    limits: [f64; 2],
    /// Curvature by the coordinate, and that of the softest vibration along the seam.
    stiffness: f64,
    softest: f64,
    /// [`SeamWidth::swing`] for a change of one of the coordinate, without what is taken off.
    swing: f64,
    /// Frequencies at the minimum of the reactant, and how much each changes the coordinate, in the
    /// unit of the swing.
    well: Vec<[f64; 2]>,
}

/// Known part of the third order of the reactant: how its curvature by one coordinate changes on
/// the way from the minimum to the crossing point.
#[derive(Clone, Debug)]
struct ThirdOrder {
    /// The change of the curvature.
    change: f64,
    /// The part of it that the surface of the rate does not have.
    beyond: Option<f64>,
    /// The coordinate and the part of the way from the minimum, for a displacement.
    coordinate: Array1<f64>,
    part: Array1<f64>,
    /// The coordinate on the whole way.
    whole: f64,
}

/// Energy, slope and curvature of a state.
type Local = (f64, Array1<f64>, Array2<f64>);

fn dense(rows: usize, columns: usize, values: Vec<f64>) -> Result<Array2<f64>, SiError> {
    Array2::from_shape_vec((rows, columns), values)
        .map_err(|_| SiError::runtime("dense block has the wrong size"))
}

fn without(direction: &Array1<f64>) -> Result<Array2<f64>, SiError> {
    let n = direction.len();
    let free = linalg::orthonormal_complement(&direction.to_vec(), n, 1)?;
    dense(n, n - 1, free)
}

/// Logarithm of the determinant, or `None` where a direction does not curve up.
fn log_determinant(matrix: &Array2<f64>) -> Option<f64> {
    let values = linalg::eigvalsh_values(&row_major(matrix), matrix.nrows()).ok()?;
    let bound = values.iter().all(|value| *value > 0.0);
    bound.then(|| values.iter().map(|value| ln_certified(*value)).sum())
}

impl FlatSeam {
    /// `None` where the crossing point is not the lowest one around it, or has no way that a
    /// coordinate measures.
    pub fn new(bent: Bent) -> Result<Option<Self>, SiError> {
        let n = bent.way.len();
        let normal = &bent.slopes[1] - &bent.slopes[0];
        let steepness = normal.dot(&normal);
        if n < 3 || !(steepness > 0.0) {
            return Ok(None);
        }
        let share = -bent.slopes[0].dot(&normal) / steepness;
        let mixture = &bent.curvatures[0] * (1.0 - share) + &bent.curvatures[1] * share;
        let free = without(&normal)?;
        let seam = free.t().dot(&mixture.dot(&free));
        let (values, modes) = linalg::eigh(&row_major(&seam), n - 1)?;
        if !values.iter().all(|value| *value > 0.0) {
            return Ok(None);
        }
        let modes = dense(n - 1, n - 1, modes)?;
        let softest = free.dot(&modes.column(0));
        let part = |row: &Array1<f64>| row.dot(&softest).powi(2) / row.dot(row);
        let rows = bent.coordinates.rows();
        let measured = rows.into_iter().map(|row| row.to_owned());
        let best = (measured.zip(&bent.limits).zip(&bent.turns))
            .filter(|((row, _), _)| part(row).is_finite())
            .max_by(|((a, _), _), ((b, _), _)| part(a).total_cmp(&part(b)));
        let Some(((row, limits), turn)) = best else {
            return Ok(None);
        };
        // The lowest way over the seam that changes the coordinate.
        let pull = modes.t().dot(&free.t().dot(&row));
        let relaxed: Array1<f64> = pull.iter().zip(&values).map(|(p, v)| p / v).collect();
        let softness = pull.dot(&relaxed);
        let along = free.dot(&modes.dot(&relaxed)) / softness;
        let [reactant, product] = bent.curvatures.each_ref();
        let [reactant, product] = [(reactant, 1.0 - share), (product, share)]
            .map(|(own, weight)| weight * softest.dot(&own.dot(&softest)));
        let square = bent.way.dot(&bent.way);
        let third = ThirdOrder {
            change: along.dot(&bent.change.dot(&along)),
            beyond: (bent.beyond.as_ref()).map(|beyond| along.dot(&beyond.dot(&along))),
            whole: row.dot(&bent.way),
            coordinate: row.to_owned(),
            part: &bent.way / square,
        };
        let bottom = &bent.curvatures[0] - &bent.change;
        let (squares, modes) = linalg::eigh(&row_major(&bottom), n)?;
        let parts = dense(n, n, modes)?.t().dot(&row) * *turn;
        let well = squares
            .iter()
            .zip(&parts)
            .filter(|(square, _)| **square > 0.0);
        Ok(Some(Self {
            well: well.map(|(square, part)| [square.sqrt(), *part]).collect(),
            swing: turn * rgsafemath_core::hypot_certified(reactant, product) / values[0],
            across: without(&row)?,
            limits: *limits,
            stiffness: 1.0 / softness,
            softest: values[0],
            along,
            share,
            third,
            slopes: bent.slopes,
            curvatures: bent.curvatures,
        }))
    }

    /// The width at `beta`, for a rate whose error from everything else is `others`.
    pub fn at(&self, beta: f64, others: Option<f64>) -> SeamWidth {
        // The density of an oscillator in its coordinate is `exp(-2 tanh(beta w / 2) V / w)`.
        let omega = self.softest.sqrt();
        let effective =
            |omega: f64| 2.0 * rgsafemath_core::tanh_certified(0.5 * beta * omega) / omega;
        let well = self.well.iter();
        let well: f64 = well
            .map(|[omega, part]| part * part / (effective(*omega) * omega * omega))
            .sum();
        let beta = effective(omega);
        let seam = self.swing.powi(2) / (beta * self.stiffness);
        SeamWidth {
            ln_error: self.log_error(beta),
            swing: (seam - well).max(0.0).sqrt(),
            others,
        }
    }

    /// The smaller effect of the two changes, or `None` where neither leaves a width.
    fn log_error(&self, beta: f64) -> Option<f64> {
        let changes = [Some(self.third.change), self.third.beyond];
        let errors = changes.into_iter().flatten();
        let errors = errors.filter_map(|change| self.log_error_of(change, beta));
        errors.min_by(f64::total_cmp)
    }

    fn log_error_of(&self, change: f64, beta: f64) -> Option<f64> {
        let of = |shares: Shares| self.log_width(shares.map(|share| share * change), beta);
        let known = of([1.0, 0.0])?;
        let [same, other] = [1.0, -1.0].map(|share| Some((of([1.0, share])? - known).abs()));
        let error = (known - of([0.0, 0.0])?).abs() + same?.max(other?);
        error.is_finite().then_some(error)
    }

    fn state(&self, state: usize, change: f64, x: &Array1<f64>) -> Local {
        let pull = self.curvatures[state].dot(x);
        let mut energy = self.slopes[state].dot(x) + 0.5 * x.dot(&pull);
        let mut force = &self.slopes[state] + &pull;
        let mut second = self.curvatures[state].clone();
        let third = &self.third;
        // With the part `s` of the way and the coordinate `s whole + y` this is the third order
        // with a leg along the way. The one of `y` alone is not known and left out.
        let (s, whole) = (third.part.dot(x), third.whole);
        let y = third.coordinate.dot(x) - s * whole;
        energy += change * s * ((s * whole).powi(2) + 3.0 * s * whole * y + 3.0 * y * y) / 6.0;
        force.scaled_add(0.5 * change * y * y, &third.part);
        force.scaled_add(0.5 * change * s * (s * whole + 2.0 * y), &third.coordinate);
        for ((i, j), value) in second.indexed_iter_mut() {
            let [p, q] = [&third.part, &third.coordinate];
            *value +=
                change * (s * q[i] * q[j] + y * (p[i] * q[j] + q[i] * p[j] - whole * p[i] * p[j]));
        }
        (energy, force, second)
    }

    /// Logarithm of the width of the seam over that of its lowest point to second order.
    fn log_width(&self, changes: Shares, beta: f64) -> Option<f64> {
        let width = 1.0 / (beta * self.stiffness).sqrt();
        let sides = [(1.0, self.limits[1]), (-1.0, -self.limits[0])];
        let sides = sides.map(|(sign, limit)| {
            let end = limit.min(FARTHEST * width);
            self.side(changes, beta, sign * end, width)
        });
        let [up, down] = sides;
        Some(ln_certified((up? + down?) / width) - 0.5 * ln_certified(2.0 * std::f64::consts::PI))
    }

    /// The integral of one side, over the density at the crossing point.
    fn side(&self, changes: Shares, beta: f64, end: f64, width: f64) -> Option<f64> {
        let n = self.along.len();
        let free = n - 1;
        let step = end / PLACES as f64;
        let scale = self.along.dot(&self.along).sqrt() * width;
        let mut aside = Array1::<f64>::zeros(free);
        let mut share = self.share;
        let mut points: Vec<[f64; 2]> = Vec::with_capacity(PLACES + 1);
        for k in 0..=PLACES {
            let place = &self.along * (k as f64 * step);
            let mut found = None;
            for _ in 0..STEPS {
                let x = &place + &self.across.dot(&aside);
                let [one, other] = [0, 1].map(|state| self.state(state, changes[state], &x));
                let normal = self.across.t().dot(&(&other.1 - &one.1));
                let force = &one.1 * (1.0 - share) + &other.1 * share;
                let force = self.across.t().dot(&force);
                let mixture = &one.2 * (1.0 - share) + &other.2 * share;
                let curvature = self.across.t().dot(&mixture.dot(&self.across));
                let mut matrix = Array2::<f64>::zeros((n, n));
                let mut right = Vec::with_capacity(n);
                for i in 0..free {
                    for j in 0..free {
                        matrix[[i, j]] = curvature[[i, j]];
                    }
                    matrix[[i, free]] = normal[i];
                    matrix[[free, i]] = normal[i];
                    right.push(-force[i]);
                }
                right.push(one.0 - other.0);
                let Ok(moved) = linalg::solve(&row_major(&matrix), n, &right) else {
                    break;
                };
                aside
                    .iter_mut()
                    .zip(&moved)
                    .for_each(|(value, step)| *value += step);
                share += moved[free];
                let size = |values: &mut dyn Iterator<Item = f64>| {
                    values.fold(0.0_f64, |most, value| most.max(value.abs()))
                };
                let last = size(&mut moved[..free].iter().copied());
                if last <= FOUND * scale.max(size(&mut aside.iter().copied())) {
                    found = Some((one.0, normal, curvature));
                    break;
                }
            }
            let Some((energy, normal, curvature)) =
                found.filter(|_| aside.iter().all(|value| value.abs() <= AWAY * scale))
            else {
                break;
            };
            let steep = normal.dot(&normal);
            let around = without(&normal).ok()?;
            let Some(log) = log_determinant(&around.t().dot(&curvature.dot(&around))) else {
                break;
            };
            points.push([energy, -0.5 * (log + ln_certified(steep))]);
        }
        let first = *points.first()?;
        // Where the way has no end, what is past a top says nothing.
        let top = (0..points.len()).max_by(|a, b| points[*a][0].total_cmp(&points[*b][0]))?;
        if points.len() <= PLACES {
            points.truncate(top + 1);
        }
        // The crossing point is the lowest one, and a place below it comes from the orders that are
        // left out.
        let density: Vec<f64> = points
            .iter()
            .map(|[energy, log]| {
                exp_certified(log - first[1] - beta * (energy - first[0]).max(0.0))
            })
            .collect();
        let sum: f64 = density
            .windows(2)
            .map(|pair| 0.5 * (pair[0] + pair[1]))
            .sum();
        Some(sum * step.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Two bonds and the cosine of a bend, with a third order of the bend alone.
    fn seam() -> FlatSeam {
        let bent = Bent {
            slopes: [array![-0.040, -0.023, 0.013], array![-0.108, -0.061, 0.042]],
            curvatures: [
                array![[0.39, 0.01, 0.0], [0.01, 0.54, 0.02], [0.0, 0.02, 0.066]],
                array![[0.31, 0.0, 0.02], [0.0, 0.43, 0.01], [0.02, 0.01, 0.18]],
            ],
            way: array![-0.103, -0.043, 0.197],
            change: array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0153]],
            beyond: None,
            coordinates: Array2::eye(3),
            limits: vec![
                [-1.86, f64::INFINITY],
                [-2.14, f64::INFINITY],
                [-0.51, 1.49],
            ],
            turns: vec![0.54, 0.47, 1.15],
        };
        FlatSeam::new(bent).unwrap().unwrap()
    }

    #[test]
    fn a_state_has_the_derivatives_of_its_energy() {
        let seam = seam();
        assert!((seam.third.change - 0.0153).abs() < 1e-12);
        let x = array![0.11, -0.07, 0.23];
        for (state, change) in [(0, 0.0153), (1, -0.0153), (0, 0.0)] {
            let (_, force, second) = seam.state(state, change, &x);
            for i in 0..3 {
                let h = 1e-4;
                let [up, down] = [h, -h].map(|step| {
                    let mut moved = x.clone();
                    moved[i] += step;
                    seam.state(state, change, &moved)
                });
                assert!((force[i] - (up.0 - down.0) / (2.0 * h)).abs() < 1e-9);
                for j in 0..3 {
                    let found = (up.1[j] - down.1[j]) / (2.0 * h);
                    assert!((second[[i, j]] - found).abs() < 1e-9, "{i} {j}");
                }
            }
        }
    }

    #[test]
    fn only_a_third_order_changes_the_error() {
        let beta = 5000.0;
        let mut seam = seam();
        assert!(seam.at(beta, None).ln_error.unwrap() > 0.01);
        seam.third.change = 0.0;
        assert_eq!(seam.at(beta, None).ln_error, Some(0.0));
    }

    #[test]
    fn the_surface_that_explains_more_of_the_minimum_gives_the_error() {
        let error = |change, beyond| {
            let mut seam = seam();
            (seam.third.change, seam.third.beyond) = (change, beyond);
            seam.at(5000.0, None).ln_error.unwrap()
        };
        let small = error(0.0153, None);
        assert!(small < error(0.03, None));
        assert_eq!(error(0.03, Some(0.0153)), small);
        assert_eq!(error(0.0153, Some(0.03)), small);
        assert_eq!(error(0.0153, Some(0.0)), 0.0);
    }

    #[test]
    fn a_third_order_without_a_finite_width_gives_no_error() {
        let mut seam = seam();
        let mut unknown = 0;
        for change in (-2..10).map(|k| 10.0_f64.powi(k)) {
            for change in [change, -change] {
                seam.third.change = change;
                let width = seam.at(5000.0, Some(0.07));
                assert!(width.ln_error.is_none_or(f64::is_finite), "{change}");
                if width.ln_error.is_none() {
                    assert!(width.is_flat());
                    unknown += 1;
                }
            }
        }
        assert!(unknown > 0);
    }

    #[test]
    fn a_seam_is_flat_when_it_swings_far_or_its_error_is_the_larger_part() {
        let is_flat = |ln_error, swing| {
            let others = Some(0.07);
            let width = SeamWidth {
                ln_error,
                swing,
                others,
            };
            width.is_flat()
        };
        assert!(!is_flat(Some(0.06), 0.4));
        assert!(is_flat(Some(0.06), 0.5));
        assert!(is_flat(Some(0.08), 0.4));
        assert!(is_flat(None, 0.4));
    }
}
