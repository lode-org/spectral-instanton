//! Two surfaces as the general method needs them, and quadratic surfaces close to them.

use std::f64::consts::PI;
use std::ops::{Add, Mul};

use faer::linalg::solvers::DenseSolveCore;
use faer::traits::ComplexField;
use faer::{c64, Col, ColRef, Mat, MatRef, Side};

use crate::error::SiError;

/// Step of the differences for a curvature, in mass-weighted atomic units.
const STEP: f64 = 2e-2;
/// Smallest over largest size of the three turns, for a molecule not to be straight.
const STRAIGHT: f64 = 1e-4;
/// Below this product of a frequency and half the time the propagator is a series in it.
const SLOW: f64 = 1e-2;

/// A coordinate of a path: real at a real time, complex at a complex one.
pub(super) trait Coordinate:
    ComplexField<Real = f64> + Copy + Send + Sync + Add<Output = Self> + Mul<Output = Self>
{
    fn complex(self) -> c64;
    fn from_real(value: f64) -> Self;
    fn times(self, by: f64) -> Self;
    /// Energies of one state at places one after the other.
    fn energies(of: &impl Surfaces, state: usize, places: &[Self]) -> Vec<Self>;
    fn couplings(of: &impl Surfaces, places: &[Self]) -> Option<Vec<Self>>;
}

impl Coordinate for f64 {
    fn complex(self) -> c64 {
        c64::new(self, 0.0)
    }

    fn from_real(value: f64) -> Self {
        value
    }

    fn times(self, by: f64) -> Self {
        self * by
    }

    fn energies(of: &impl Surfaces, state: usize, places: &[Self]) -> Vec<Self> {
        of.energies(state, places)
    }

    fn couplings(of: &impl Surfaces, places: &[Self]) -> Option<Vec<Self>> {
        of.couplings(places)
    }
}

impl Coordinate for c64 {
    fn complex(self) -> c64 {
        self
    }

    fn from_real(value: f64) -> Self {
        c64::new(value, 0.0)
    }

    fn times(self, by: f64) -> Self {
        c64::new(self.re * by, self.im * by)
    }

    fn energies(of: &impl Surfaces, state: usize, places: &[Self]) -> Vec<Self> {
        of.complex_energies(state, places)
    }

    fn couplings(of: &impl Surfaces, places: &[Self]) -> Option<Vec<Self>> {
        of.complex_couplings(places)
    }
}

/// The reactant, state 0, the product, state 1, and the coupling between them, in hartree and
/// bohr. All of them have values at complex places.
pub(super) trait Surfaces: Sync {
    fn energies(&self, state: usize, places: &[f64]) -> Vec<f64>;
    fn complex_energies(&self, state: usize, places: &[c64]) -> Vec<c64>;
    /// Over the coupling that the rate is given with. None where it is constant.
    fn couplings(&self, places: &[f64]) -> Option<Vec<f64>>;
    fn complex_couplings(&self, places: &[c64]) -> Option<Vec<c64>>;
}

/// The coordinates of the paths: mass-weighted and, for a molecule, those of the vectors
/// between its atoms, so that its centre of mass is not among them.
#[derive(Clone, Debug)]
pub(super) struct Frame {
    /// Coordinates of the paths from places, and back.
    to: Mat<f64>,
    back: Mat<f64>,
    molecule: bool,
}

impl Frame {
    /// A free molecule of atoms with these masses. The vectors are those of Jacobi.
    pub fn of_molecule(masses: &[f64]) -> Self {
        let atoms = masses.len();
        let mut square = Mat::<f64>::zeros(atoms, atoms);
        let mut before = 0.0;
        for row in 0..atoms - 1 {
            before += masses[row];
            let reduced = (1.0 / (1.0 / before + 1.0 / masses[row + 1])).sqrt();
            for (atom, mass) in masses[..=row].iter().enumerate() {
                square[(row, atom)] = reduced * mass / before;
            }
            square[(row, row + 1)] = -reduced;
        }
        let whole = before + masses[atoms - 1];
        for (atom, mass) in masses.iter().enumerate() {
            square[(atoms - 1, atom)] = mass / whole;
        }
        let inverse = square.partial_piv_lu().inverse();
        let in_space = |matrix: MatRef<f64>| {
            Mat::from_fn(3 * matrix.nrows(), 3 * matrix.ncols(), |i, j| {
                if i % 3 == j % 3 {
                    matrix[(i / 3, j / 3)]
                } else {
                    0.0
                }
            })
        };
        Self {
            to: in_space(square.subrows(0, atoms - 1)),
            back: in_space(inverse.subcols(0, atoms - 1)),
            molecule: true,
        }
    }

    /// Coordinates of these masses, which nothing turns.
    #[cfg(test)]
    pub fn of_coordinates(masses: &[f64]) -> Self {
        let diagonal = |power: f64| {
            Mat::from_fn(masses.len(), masses.len(), |i, j| {
                if i == j {
                    masses[i].powf(power)
                } else {
                    0.0
                }
            })
        };
        Self {
            to: diagonal(0.5),
            back: diagonal(-0.5),
            molecule: false,
        }
    }

    pub fn dimension(&self) -> usize {
        self.to.nrows()
    }

    pub fn coordinates(&self, place: &[f64]) -> Col<f64> {
        &self.to * ColRef::from_slice(place)
    }

    /// Places of the points in `points`, `dimension` numbers of each one after the other.
    pub fn places<T: Coordinate>(&self, points: &[T]) -> Vec<T> {
        let (rows, columns) = (self.back.nrows(), self.back.ncols());
        let mut out = Vec::with_capacity(points.len() / columns * rows);
        // Each place depends on the coordinates along its own axis only.
        for point in points.chunks_exact(columns) {
            for row in 0..rows {
                let mut sum = T::from_real(0.0);
                let from = if self.molecule { row % 3 } else { row };
                let step = if self.molecule { 3 } else { columns };
                for column in (from..columns).step_by(step) {
                    sum += point[column].times(self.back[(row, column)]);
                }
                out.push(sum);
            }
        }
        out
    }

    pub fn energies<T: Coordinate>(
        &self,
        surfaces: &impl Surfaces,
        state: usize,
        points: &[T],
    ) -> Vec<T> {
        T::energies(surfaces, state, &self.places(points))
    }

    /// Slope and row-major curvature of an energy over the places of the atoms.
    pub fn over_places(&self, of: &Expansion) -> (Vec<f64>, Vec<f64>) {
        let slope = self.to.transpose() * &of.gradient;
        let curvature = self.to.transpose() * &of.curvature * &self.to;
        let size = slope.nrows();
        let entries = (0..size * size).map(|k| curvature[(k / size, k % size)]);
        (slope.iter().copied().collect(), entries.collect())
    }

    /// Largest way of an atom, in bohr, for a step of the coordinates.
    pub fn farthest(&self, step: ColRef<f64>) -> f64 {
        let place = &self.back * step;
        let squares = (0..place.nrows() / 3).map(|atom| {
            let way = [0, 1, 2].map(|k| place[3 * atom + k]);
            way.iter().map(|part| part * part).sum::<f64>()
        });
        squares.fold(0.0, f64::max).sqrt()
    }

    /// The turns of the molecule at `point`. None where nothing turns.
    pub fn turns(&self, point: ColRef<f64>) -> Option<Turns> {
        if !self.molecule {
            return None;
        }
        let dimension = self.dimension();
        let moved = Mat::from_fn(3, dimension, |axis, k| {
            let along = [0, 1, 2].map(|part| f64::from(u8::from(part == axis)));
            let vector = [0, 1, 2].map(|part| point[k / 3 * 3 + part]);
            cross(along, vector)[k % 3]
        });
        let svd = moved.thin_svd().expect("a matrix of three rows has values");
        let sizes = svd.S().column_vector();
        let count = if sizes[2] > STRAIGHT * sizes[0] { 3 } else { 2 };
        let directions = Mat::from_fn(count, dimension, |k, j| svd.V()[(j, k)]);
        let axes: Vec<[f64; 3]> = (0..count)
            .map(|k| [0, 1, 2].map(|part| svd.U()[(part, k)]))
            .collect();
        let mut volume = Vec::with_capacity(count * count * dimension);
        for k in 0..count {
            for axis in &axes {
                for vector in 0..dimension / 3 {
                    let along = [0, 1, 2].map(|part| directions[(k, 3 * vector + part)]);
                    volume.extend(cross(along, *axis));
                }
            }
        }
        let angles = if count == 3 { 8.0 * PI * PI } else { 4.0 * PI };
        let mut turns = Turns {
            directions,
            volume,
            log_angles: angles.ln(),
            sign: 1.0,
        };
        let here: Vec<f64> = point.iter().copied().collect();
        turns.sign = turns.volume_at(&here).re.signum();
        Some(turns)
    }
}

/// The directions of a turn at one structure. The paths stay on average across them, and the
/// angles are integrated with the volume that belongs to it.
#[derive(Clone, Debug)]
pub(super) struct Turns {
    /// One direction in each row, all of length one and across each other.
    pub directions: Mat<f64>,
    /// The entries of the matrix of the volume, as coefficients of the mean of a path.
    volume: Vec<f64>,
    pub log_angles: f64,
    sign: f64,
}

impl Turns {
    pub fn count(&self) -> usize {
        self.directions.nrows()
    }

    /// The same turns in the space of the columns of `basis`, which has all of them.
    pub fn within(&self, basis: &Mat<f64>) -> Self {
        Self {
            directions: &self.directions * basis,
            ..self.clone()
        }
    }

    /// The volume at the mean of a path, positive at the structure.
    pub fn volume_at<T: Coordinate>(&self, mean: &[T]) -> c64 {
        let count = self.count();
        let zero = c64::new(0.0, 0.0);
        let mut entries = [[zero; 3]; 3];
        for (k, terms) in self.volume.chunks_exact(mean.len()).enumerate() {
            let parts = terms.iter().zip(mean).map(|(a, x)| x.complex() * *a);
            entries[k / count][k % count] = parts.fold(zero, |sum, part| sum + part);
        }
        let [a, b, c] = entries;
        let volume = if count == 2 {
            a[0] * b[1] - a[1] * b[0]
        } else {
            a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
        };
        volume * self.sign
    }
}

pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| {
        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
        a[i] * b[j] - a[j] * b[i]
    })
}

/// Energy, gradient and curvature at a point, from energies.
pub(super) struct Expansion {
    pub energy: f64,
    pub gradient: Col<f64>,
    pub curvature: Mat<f64>,
}

impl Expansion {
    pub fn at(
        frame: &Frame,
        surfaces: &impl Surfaces,
        state: usize,
        point: ColRef<f64>,
    ) -> Result<Self, SiError> {
        let size = point.nrows();
        let mut points: Vec<f64> = point.iter().copied().collect();
        let mut add = |moves: &[(usize, f64)]| {
            let start = points.len();
            points.extend_from_within(..size);
            for (k, step) in moves {
                points[start + k] += step * STEP;
            }
        };
        for k in 0..size {
            for step in [1.0, -1.0, 2.0, -2.0] {
                add(&[(k, step)]);
            }
        }
        for i in 0..size {
            for j in 0..i {
                for (a, b) in [(1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)] {
                    add(&[(i, a), (j, b)]);
                }
            }
        }
        let energies = frame.energies(surfaces, state, &points);
        if energies.iter().any(|energy| !energy.is_finite()) {
            return Err(SiError::Value(
                "a surface has no energy next to a minimum or a crossing".into(),
            ));
        }
        let (energy, rest) = (energies[0], &energies[1..]);
        let mut gradient = Col::zeros(size);
        let mut curvature = Mat::zeros(size, size);
        for (k, e) in rest[..4 * size].chunks_exact(4).enumerate() {
            gradient[k] = (8.0 * (e[0] - e[1]) - (e[2] - e[3])) / (12.0 * STEP);
            curvature[(k, k)] =
                (16.0 * (e[0] + e[1]) - e[2] - e[3] - 30.0 * energy) / (12.0 * STEP * STEP);
        }
        let mut mixed = rest[4 * size..].chunks_exact(4);
        for i in 0..size {
            for j in 0..i {
                let e = mixed.next().expect("four energies of each pair");
                let entry = (e[0] + e[1] - e[2] - e[3]) / (4.0 * STEP * STEP);
                curvature[(i, j)] = entry;
                curvature[(j, i)] = entry;
            }
        }
        Ok(Self {
            energy,
            gradient,
            curvature,
        })
    }
}

/// The surface `e + g y + y H y / 2`.
#[derive(Clone, Debug)]
pub(super) struct Quadratic {
    pub energy: f64,
    pub gradient: Col<f64>,
    pub curvature: Mat<f64>,
    /// Curvatures along the vibrations, the vibrations, and the gradient along them.
    pub squares: Vec<f64>,
    pub modes: Mat<f64>,
    along: Vec<f64>,
}

/// The propagator of a quadratic surface over a time:
/// `exp(-(y A y + y' A y') / 2 + y B y' - l (y + y') - constant)`.
pub(super) struct Step {
    pub own: Mat<c64>,
    pub mixed: Mat<c64>,
    pub linear: Vec<c64>,
    pub constant: c64,
}

impl Quadratic {
    pub fn new(energy: f64, gradient: Col<f64>, curvature: Mat<f64>) -> Result<Self, SiError> {
        let curvature = (&curvature + curvature.transpose()) * faer::Scale(0.5);
        let eigen = curvature
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| failed("the vibrations of a quadratic surface"))?;
        let modes = eigen.U().to_owned();
        let along = modes.transpose() * &gradient;
        Ok(Self {
            energy,
            squares: eigen.S().column_vector().iter().copied().collect(),
            along: along.iter().copied().collect(),
            modes,
            gradient,
            curvature,
        })
    }

    /// The surface with the energy, the slope and the curvature of an expansion at `point`.
    pub fn of(expansion: &Expansion, point: ColRef<f64>) -> Result<Self, SiError> {
        let pull = &expansion.curvature * point;
        let energy = expansion.energy - expansion.gradient.transpose() * point
            + 0.5 * (point.transpose() * &pull);
        Self::new(
            energy,
            &expansion.gradient - &pull,
            expansion.curvature.clone(),
        )
    }

    /// The part `share` of the way to `other`.
    pub fn towards(&self, other: &Self, share: f64) -> Result<Self, SiError> {
        let between = |a: f64, b: f64| a + share * (b - a);
        Self::new(
            between(self.energy, other.energy),
            Col::from_fn(self.gradient.nrows(), |k| {
                between(self.gradient[k], other.gradient[k])
            }),
            Mat::from_fn(self.curvature.nrows(), self.curvature.ncols(), |i, j| {
                between(self.curvature[(i, j)], other.curvature[(i, j)])
            }),
        )
    }

    /// The same with other curvatures along its vibrations. Its energy and its slope at `point`
    /// stay.
    pub fn with_squares(
        &self,
        point: ColRef<f64>,
        squares: impl Fn(f64) -> f64,
    ) -> Result<Self, SiError> {
        let size = self.squares.len();
        let scaled = Mat::from_fn(size, size, |i, k| {
            self.modes[(i, k)] * squares(self.squares[k])
        });
        let curvature = scaled * self.modes.transpose();
        let pull = (&self.curvature - &curvature) * point;
        Self::new(
            self.energy - 0.5 * (point.transpose() * &pull),
            &self.gradient + &pull,
            curvature,
        )
    }

    pub fn slope(&self, point: ColRef<f64>) -> Col<f64> {
        &self.gradient + &self.curvature * point
    }

    pub fn largest_frequency(&self) -> f64 {
        self.squares.iter().copied().fold(1e-12, f64::max).sqrt()
    }

    pub fn value<T: Coordinate>(&self, point: &[T]) -> T {
        let mut sum = T::from_real(self.energy);
        for (j, y) in point.iter().enumerate() {
            let mut slope = T::from_real(self.gradient[j]);
            let column = self.curvature.col(j);
            // Half of the products, since the curvature is the same both ways.
            for (i, z) in point[..j].iter().enumerate() {
                slope += z.times(column[i]);
            }
            slope += y.times(0.5 * column[j]);
            sum += slope * *y;
        }
        sum
    }

    /// The exact propagator over a time. The time may be complex.
    pub fn step(&self, time: c64) -> Step {
        let size = self.squares.len();
        let one = c64::new(1.0, 0.0);
        let mut own = Vec::with_capacity(size);
        let mut mixed = Vec::with_capacity(size);
        let mut pull = Vec::with_capacity(size);
        let mut constant = time * self.energy;
        for (square, along) in self.squares.iter().zip(&self.along) {
            let half = c64::new(*square, 0.0).sqrt() * time * 0.5;
            let q = half * half;
            // tanh x / x, sinh 2x / 2x and (1 - tanh x / x) / x^2 for x = w t / 2.
            let (tanh, sinh, rest) = if half.norm() < SLOW {
                (
                    one - q / 3.0 + q * q * (2.0 / 15.0),
                    one + q * (2.0 / 3.0) + q * q * (2.0 / 15.0),
                    c64::new(1.0 / 3.0, 0.0) - q * (2.0 / 15.0) + q * q * (17.0 / 315.0),
                )
            } else {
                let tanh = half.tanh() / half;
                (tanh, (half * 2.0).sinh() / (half * 2.0), (one - tanh) / q)
            };
            let turn = one / (sinh * time);
            own.push((half * 2.0).cosh() * turn);
            mixed.push(turn);
            pull.push(time * 0.5 * tanh * *along);
            let cube = (time * 0.5) * (time * 0.5) * (time * 0.5);
            constant = constant - cube * rest * (along * along) - (turn / (2.0 * PI)).ln() * 0.5;
        }
        let around = |values: &[c64]| {
            let scaled = Mat::from_fn(size, size, |i, k| values[k] * self.modes[(i, k)]);
            Mat::from_fn(size, size, |i, j| {
                (0..size).fold(c64::new(0.0, 0.0), |sum, k| {
                    sum + scaled[(i, k)] * self.modes[(j, k)]
                })
            })
        };
        let linear = (0..size).map(|i| {
            (0..size).fold(c64::new(0.0, 0.0), |sum, k| {
                sum + pull[k] * self.modes[(i, k)]
            })
        });
        Step {
            own: around(&own),
            mixed: around(&mixed),
            linear: linear.collect(),
            constant,
        }
    }
}

pub(super) fn failed(what: &str) -> SiError {
    SiError::Runtime(format!("{what} could not be found"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn other_curvatures_leave_the_energy_and_the_slope_at_a_point() {
        let curvature = Mat::from_fn(2, 2, |i, j| [[-3.0, 1.0], [1.0, 2.0]][i][j]);
        let surface = Quadratic::new(0.5, Col::from_fn(2, |k| k as f64 - 0.3), curvature).unwrap();
        let point = Col::from_fn(2, |k| 4.0 - 7.0 * k as f64);
        let stiff = surface.with_squares(point.as_ref(), |square| square.max(0.1));
        let stiff = stiff.unwrap();
        assert!(stiff.squares.iter().all(|square| *square > 0.09));
        let at: Vec<f64> = point.iter().copied().collect();
        assert!((stiff.value(&at) - surface.value(&at)).abs() < 1e-12);
        let slopes = stiff.slope(point.as_ref()) - surface.slope(point.as_ref());
        assert!(slopes.norm_l2() < 1e-12);
    }
}
