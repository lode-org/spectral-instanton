//! Quadratic surfaces that turn with the molecule.
//!
//! A state that is known to second order at the crossing point says nothing about a molecule
//! that is turned. The atoms are therefore moved and turned onto the crossing point first, and
//! the quadratic form takes the displacements that are left:
//! ```text
//! u = R(x) (x - c(x)),   sum_a m_a r_a x u_a = 0,   V(x) = V_0 + g (u - r) + (u - r) H (u - r) / 2
//! ```
//! Here `c` is the centre of mass and `r` the crossing point around its own. The condition is
//! that of Eckart, and of its solutions `R` is the one with the smallest mass-weighted distance
//! of `u` from `r`. Both states have the same `R`, because it depends only on the atoms.
//!
//! `u - r` has no part along the rigid motions at the crossing point, so the energies are those
//! of the quadratic form in the internal coordinates there. The kinetic energy is that of the
//! atoms in space. In the internal coordinates it would change along the path: the angular
//! momentum of a displacement is zero at the crossing point only.

use std::cell::Cell;

use rgsafemath_core::{exact_dot_f64, exact_sum_f64};

use crate::error::SiError;
use crate::linalg;
use crate::pes::{Pes, PesDeriv};

/// Smallest stiffness of the turn against that at the crossing point. It goes to zero where the
/// atoms come to lie on a line, and beyond it the molecule is closer to its turned image.
const SMALLEST_STIFFNESS: f64 = 0.1;

/// Two directions are opposite when one plus their cosine is below this. The shortest turn divides
/// by this sum, which has few digits left there.
const OPPOSITE: f64 = 1e-6;

type Vector = [f64; 3];
pub(super) type Matrix = [[f64; 3]; 3];

fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn times(matrix: &Matrix, vector: Vector) -> Vector {
    matrix.map(|row| dot(row, vector))
}

/// `matrix^T vector`.
fn back(matrix: &Matrix, vector: Vector) -> Vector {
    [0, 1, 2].map(|k| (0..3).map(|i| matrix[i][k] * vector[i]).sum())
}

fn unit(k: usize) -> Vector {
    let mut axis = [0.0; 3];
    axis[k] = 1.0;
    axis
}

fn atoms(x: &[f64]) -> impl Iterator<Item = Vector> + '_ {
    x.chunks_exact(3).map(|atom| [atom[0], atom[1], atom[2]])
}

/// How the crossing point can be turned.
enum Shape {
    /// Its atoms are on a line along this axis. A turn around the axis changes nothing and is
    /// left out.
    Line(Vector),
    /// The stiffness of its softest turn.
    Body(f64),
}

/// The frame of a molecule at its crossing point.
pub(super) struct Frame {
    /// Of the atoms.
    masses: Vec<f64>,
    total: f64,
    /// The atoms around their centre of mass.
    reference: Vec<Vector>,
    shape: Shape,
    /// Whether a geometry had no turn.
    lost: Cell<bool>,
}

/// The atoms of one geometry in the frame.
struct Turned {
    /// Turns the atoms into the frame.
    rotation: Matrix,
    atoms: Vec<Vector>,
    /// Inverse of the stiffness `sum_a m_a [(r_a u_a) 1 - u_a r_a^T]` of the turn.
    softness: Matrix,
}

/// `sum_a m_a a_i b_j`.
fn moments(masses: &[f64], a: &[Vector], b: &[Vector]) -> Matrix {
    let mut sums = [[0.0; 3]; 3];
    for ((mass, a), b) in masses.iter().zip(a).zip(b) {
        for i in 0..3 {
            for j in 0..3 {
                sums[i][j] += mass * a[i] * b[j];
            }
        }
    }
    sums
}

/// The turn of atoms onto others with these moments, and the stiffness of its softest direction.
/// It is the largest eigenvector of Horn's matrix for the quaternion.
fn closest_turn(s: &Matrix) -> Result<(Matrix, f64), SiError> {
    let trace = s[0][0] + s[1][1] + s[2][2];
    let skew = [s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0]];
    let mut horn = vec![0.0; 16];
    horn[0] = trace;
    for i in 0..3 {
        horn[i + 1] = skew[i];
        horn[4 * (i + 1)] = skew[i];
        for j in 0..3 {
            horn[4 * (i + 1) + j + 1] = s[i][j] + s[j][i] - if i == j { trace } else { 0.0 };
        }
    }
    let (values, vectors) = linalg::eigh(&horn, 4)?;
    let [w, x, y, z] = [0, 1, 2, 3].map(|row| vectors[4 * row + 3]);
    let rotation = [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ];
    Ok((rotation, 0.5 * (values[3] - values[2])))
}

/// The shortest turn of the direction of `from` to the unit vector `to`. For opposite directions it
/// is one of the half turns.
fn shortest_turn(from: Vector, to: Vector) -> Matrix {
    let size = dot(from, from).sqrt();
    let from = from.map(|value| value / size);
    if 1.0 + dot(from, to) < OPPOSITE {
        // A half turn first, about the axis that is farthest from the direction.
        let axis = (0..3).map(unit).map(|axis| cross(from, axis));
        let axis = axis.max_by(|a, b| dot(*a, *a).total_cmp(&dot(*b, *b)));
        let axis = axis.expect("three axes");
        let half = [0, 1, 2]
            .map(|i| [0, 1, 2].map(|k| 2.0 * axis[i] * axis[k] / dot(axis, axis) - unit(i)[k]));
        let rest = shortest_turn(from.map(|value| -value), to);
        return rest.map(|row| back(&half, row));
    }
    let axis = cross(from, to);
    let cosine = dot(from, to);
    let mut rotation = [[0.0; 3]; 3];
    for (k, column) in [0, 1, 2].map(|k| (k, unit(k))) {
        let turned = cross(axis, column);
        for (i, row) in rotation.iter_mut().enumerate() {
            row[k] = cosine * column[i] + turned[i] + axis[i] * axis[k] / (1.0 + cosine);
        }
    }
    rotation
}

fn inverse(a: &Matrix) -> Matrix {
    let rows = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])];
    let determinant = dot(a[0], rows[0]);
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| rows[j][i] / determinant))
}

/// `matrix a` for each 3 by 3 block `a` of a Hessian and `a matrix^T` after it.
pub(super) fn turned_hessian(rotation: &Matrix, hessian: &[f64], d: usize) -> Vec<f64> {
    let mut turned = vec![0.0; d * d];
    for (row, column) in (0..d).flat_map(|row| (0..d).map(move |column| (row, column))) {
        let (a, b) = (row - row % 3, column - column % 3);
        let parts = [0, 1, 2].map(|k| {
            let along = [0, 1, 2].map(|l| hessian[(a + k) * d + b + l]);
            rotation[row % 3][k] * dot(along, rotation[column % 3])
        });
        turned[row * d + column] = exact_sum_f64(&parts);
    }
    turned
}

/// The atoms turned by `rotation`.
pub(super) fn turned_vector(rotation: &Matrix, x: &[f64]) -> Vec<f64> {
    atoms(x).flat_map(|atom| times(rotation, atom)).collect()
}

impl Frame {
    /// `masses` are those of the coordinates, and `rigid_modes` the number of rigid motions of
    /// the crossing point.
    pub fn new(crossing: &[f64], masses: &[f64], rigid_modes: usize) -> Result<Self, SiError> {
        let masses: Vec<f64> = masses.iter().step_by(3).copied().collect();
        let mut frame = Self {
            total: exact_sum_f64(&masses),
            masses,
            reference: Vec::new(),
            shape: Shape::Body(0.0),
            lost: Cell::new(false),
        };
        frame.reference = frame.centred(crossing);
        let own = moments(&frame.masses, &frame.reference, &frame.reference);
        frame.shape = if rigid_modes < 6 {
            let (_, axes) = linalg::eigh(&own.concat(), 3)?;
            Shape::Line([axes[2], axes[5], axes[8]])
        } else {
            Shape::Body(closest_turn(&own)?.1)
        };
        Ok(frame)
    }

    fn centred(&self, x: &[f64]) -> Vec<Vector> {
        let centre = [0, 1, 2].map(|k| {
            let along: Vec<f64> = x.iter().skip(k).step_by(3).copied().collect();
            exact_dot_f64(&along, &self.masses) / self.total
        });
        atoms(x)
            .map(|atom| [0, 1, 2].map(|k| atom[k] - centre[k]))
            .collect()
    }

    /// The turn of a geometry onto the crossing point, and the displacements of its atoms that
    /// are left. `None` where the atoms are too close to a line.
    pub fn onto(&self, x: &[f64]) -> Option<(Matrix, Vec<f64>)> {
        let turned = self.turned(x)?;
        let atoms = turned.atoms.iter().zip(&self.reference);
        let left = atoms.flat_map(|(u, r)| [0, 1, 2].map(|k| u[k] - r[k]));
        Some((turned.rotation, left.collect()))
    }

    /// `None` where the atoms are too close to a line.
    fn turned(&self, x: &[f64]) -> Option<Turned> {
        let centred = self.centred(x);
        let moments = moments(&self.masses, &centred, &self.reference);
        let place = |rotation: &Matrix| centred.iter().map(|atom| times(rotation, *atom)).collect();
        match self.shape {
            Shape::Line(axis) => {
                let along = times(&moments, axis);
                let size = dot(along, along).sqrt();
                let rotation = shortest_turn(along, axis);
                let softness =
                    [0, 1, 2].map(|i| [0, 1, 2].map(|j| (unit(i)[j] - axis[i] * axis[j]) / size));
                rotation[0][0].is_finite().then(|| Turned {
                    atoms: place(&rotation),
                    rotation,
                    softness,
                })
            }
            Shape::Body(at_crossing) => {
                let (rotation, stiffness) = closest_turn(&moments).ok()?;
                if !(stiffness > SMALLEST_STIFFNESS * at_crossing) {
                    return None;
                }
                let atoms: Vec<Vector> = place(&rotation);
                // Symmetric at the closest turn.
                let turned = self::moments(&self.masses, &atoms, &self.reference);
                let trace = turned[0][0] + turned[1][1] + turned[2][2];
                let stiffness = [0, 1, 2].map(|i| {
                    [0, 1, 2].map(|j| trace * unit(i)[j] - 0.5 * (turned[i][j] + turned[j][i]))
                });
                Some(Turned {
                    rotation,
                    atoms,
                    softness: inverse(&stiffness),
                })
            }
        }
    }

    /// The displacements of the atoms that are left with a geometry turned onto the crossing
    /// point. `None` where the atoms are too close to a line.
    pub fn left(&self, x: &[f64]) -> Option<Vec<f64>> {
        let turned = self.turned(x)?;
        let atoms = turned.atoms.iter().zip(&self.reference);
        Some(
            atoms
                .flat_map(|(u, r)| [0, 1, 2].map(|k| u[k] - r[k]))
                .collect(),
        )
    }

    /// Whether a surface had to give no number since the last call, because the atoms were
    /// close to a line.
    pub fn was_lost(&self) -> bool {
        self.lost.replace(false)
    }
}

/// One state to second order at the crossing point, on a molecule in space.
pub(super) struct Turning<'a> {
    pub frame: &'a Frame,
    pub energy: f64,
    /// In Cartesian coordinates, as the Hessian. Parts along the rigid motions do not matter.
    pub gradient: &'a [f64],
    /// Row-major.
    pub hessian: &'a [f64],
}

impl Turning<'_> {
    /// Energy, gradient and Hessian at one geometry.
    fn at(&self, x: &[f64], second: bool) -> Option<(f64, Vec<f64>, Vec<f64>)> {
        let frame = self.frame;
        let turned = frame.turned(x)?;
        let d = x.len();
        let moved: Vec<f64> = turned
            .atoms
            .iter()
            .zip(&frame.reference)
            .flat_map(|(u, r)| [0, 1, 2].map(|k| u[k] - r[k]))
            .collect();
        let rows = self.hessian.chunks_exact(d);
        let pull: Vec<f64> = rows.map(|row| exact_dot_f64(row, &moved)).collect();
        let energy = exact_sum_f64(&[
            self.energy,
            exact_dot_f64(self.gradient, &moved),
            0.5 * exact_dot_f64(&pull, &moved),
        ]);
        // The derivative in the frame without the turn of the atoms, and then with it.
        let straight: Vec<Vector> = atoms(&pull)
            .zip(atoms(self.gradient))
            .map(|(h, g)| [0, 1, 2].map(|k| h[k] + g[k]))
            .collect();
        let mut torque = [0.0; 3];
        for (u, force) in turned.atoms.iter().zip(&straight) {
            let part = cross(*u, *force);
            torque = [0, 1, 2].map(|k| torque[k] + part[k]);
        }
        let turn = times(&turned.softness, torque);
        let mut force: Vec<Vector> = straight;
        let mut net = [0.0; 3];
        for ((force, r), mass) in force.iter_mut().zip(&frame.reference).zip(&frame.masses) {
            let part = cross(turn, *r);
            *force = [0, 1, 2].map(|k| force[k] - mass * part[k]);
            net = [0, 1, 2].map(|k| net[k] + force[k]);
        }
        for (force, mass) in force.iter_mut().zip(&frame.masses) {
            *force = [0, 1, 2].map(|k| force[k] - mass / frame.total * net[k]);
        }
        let gradient = force
            .iter()
            .flat_map(|force| back(&turned.rotation, *force))
            .collect();
        let hessian = if second {
            self.second(&turned, &force)
        } else {
            Vec::new()
        };
        Some((energy, gradient, hessian))
    }

    /// The Hessian in space.
    ///
    /// A displacement `e` in the frame moves the atoms there by `P e` with `P = 1 + B Z^T`: the
    /// centre of mass stays, and the frame turns by `W e`. With the gradient `G` in the frame the
    /// Hessian is `P^T H P + W^T J + J^T W + W^T M W`, `J e = sum_a e_a x G_a` and
    /// `M = sum_a [u_a G_a^T - (u_a G_a) 1]`.
    fn second(&self, turned: &Turned, force: &[Vector]) -> Vec<f64> {
        const RIGID: usize = 6;
        let frame = self.frame;
        let d = 3 * force.len();
        let mut shift = vec![[0.0; RIGID]; d];
        let mut load = vec![[0.0; RIGID]; d];
        let mut lever = vec![[0.0; 3]; d];
        let mut twist = [[0.0; 3]; 3];
        for (a, ((u, r), mass)) in turned
            .atoms
            .iter()
            .zip(&frame.reference)
            .zip(&frame.masses)
            .enumerate()
        {
            for k in 0..3 {
                let row = 3 * a + k;
                shift[row][k] = 1.0;
                load[row][k] = -mass / frame.total;
                let turn = times(&turned.softness, cross(*r, unit(k)));
                let arm = cross(*u, unit(k));
                for i in 0..3 {
                    // Component k of the axis i times u.
                    shift[row][3 + i] = arm[i];
                    load[row][3 + i] = -mass * turn[i];
                }
                lever[row] = cross(unit(k), force[a]);
            }
            let along = dot(*u, force[a]);
            for i in 0..3 {
                for j in 0..3 {
                    twist[i][j] += u[i] * force[a][j] - along * unit(i)[j];
                }
            }
        }
        // H P
        let mut result = self.hessian.to_vec();
        for row in result.chunks_exact_mut(d) {
            let mut sums = [0.0; RIGID];
            for (value, shift) in row.iter().zip(&shift) {
                for (sum, shift) in sums.iter_mut().zip(shift) {
                    *sum += value * shift;
                }
            }
            for (value, load) in row.iter_mut().zip(&load) {
                *value += sums.iter().zip(load).map(|(a, b)| a * b).sum::<f64>();
            }
        }
        // B^T H P + [0, J + M W / 2]
        let mut sums = vec![[0.0; RIGID]; d];
        for (row, shift) in result.chunks_exact(d).zip(&shift) {
            for (sum, value) in sums.iter_mut().zip(row) {
                for (sum, shift) in sum.iter_mut().zip(shift) {
                    *sum += value * shift;
                }
            }
        }
        for ((sum, lever), load) in sums.iter_mut().zip(&lever).zip(&load) {
            let turn = times(&twist, [load[3], load[4], load[5]]);
            for i in 0..3 {
                sum[3 + i] += lever[i] + turn[i];
            }
        }
        // Z of that and J^T W
        for ((row, own), lever) in result.chunks_exact_mut(d).zip(&load).zip(&lever) {
            for ((value, sum), load) in row.iter_mut().zip(&sums).zip(&load) {
                let turned: f64 = own.iter().zip(sum).map(|(a, b)| a * b).sum();
                *value += turned + dot(*lever, [load[3], load[4], load[5]]);
            }
        }
        in_space(&result, &turned.rotation)
    }
}

/// `R^T A R` of the symmetric part of `A`, with the same turn of every atom.
fn in_space(matrix: &[f64], rotation: &Matrix) -> Vec<f64> {
    let d = matrix.len().isqrt();
    let mut result = vec![0.0; d * d];
    for a in (0..d).step_by(3) {
        for b in (0..=a).step_by(3) {
            let block = [0, 1, 2].map(|i| {
                [0, 1, 2].map(|j| 0.5 * (matrix[(a + i) * d + b + j] + matrix[(b + j) * d + a + i]))
            });
            let half = block.map(|row| back(rotation, row));
            for j in 0..3 {
                let column = back(rotation, [half[0][j], half[1][j], half[2][j]]);
                for (i, value) in column.into_iter().enumerate() {
                    result[(a + i) * d + b + j] = value;
                    result[(b + j) * d + a + i] = value;
                }
            }
        }
    }
    result
}

impl Pes for Turning<'_> {
    /// Not a number where the atoms are too close to a line, which no path passes.
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut energies = Vec::with_capacity(n_geom);
        let mut gradients = Vec::with_capacity(n_geom * n_dof);
        let mut hessians = Vec::with_capacity(if deriv >= 2 {
            n_geom * n_dof * n_dof
        } else {
            0
        });
        for x in xs.chunks_exact(n_dof) {
            if let Some((energy, gradient, hessian)) = self.at(x, deriv >= 2) {
                energies.push(energy);
                gradients.extend(gradient);
                hessians.extend(hessian);
            } else {
                self.frame.lost.set(true);
                energies.push(f64::NAN);
                gradients.resize(gradients.len() + n_dof, f64::NAN);
                if deriv >= 2 {
                    hessians.resize(hessians.len() + n_dof * n_dof, f64::NAN);
                }
            }
        }
        PesDeriv {
            energy: energies,
            gradient: (deriv >= 1).then_some(gradients),
            hessian: (deriv >= 2).then_some(hessians),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Any quadratic form, with the forces and torques that a free molecule does not have.
    fn form(d: usize) -> (Vec<f64>, Vec<f64>) {
        let gradient = (0..d)
            .map(|i| 0.03 * (1.0 + 2.7 * i as f64).sin())
            .collect();
        let entry = |i: usize, j: usize| {
            let (low, high) = (i.min(j) as f64, i.max(j) as f64);
            0.1 * (0.4 + 1.3 * low + 3.1 * high).cos() + if i == j { 0.4 } else { 0.0 }
        };
        let hessian = (0..d * d).map(|cell| entry(cell / d, cell % d)).collect();
        (gradient, hessian)
    }

    fn moved(crossing: &[f64], size: f64) -> Vec<f64> {
        let step = |i: usize| size * (0.7 + 1.9 * i as f64).cos();
        crossing
            .iter()
            .enumerate()
            .map(|(i, x)| x + step(i))
            .collect()
    }

    fn differences(surface: &Turning<'_>, x: &[f64]) {
        let d = x.len();
        let (_, gradient, hessian) = surface.at(x, true).unwrap();
        let step = 1e-4;
        for i in 0..d {
            let side = |sign: f64| {
                let mut x = x.to_vec();
                x[i] += sign * step;
                surface.at(&x, false).unwrap()
            };
            let [up, down] = [side(1.0), side(-1.0)];
            let slope = (up.0 - down.0) / (2.0 * step);
            assert!(
                (slope - gradient[i]).abs() < 1e-8,
                "{i}: {slope} {}",
                gradient[i]
            );
            for j in 0..d {
                let slope = (up.1[j] - down.1[j]) / (2.0 * step);
                let own = hessian[i * d + j];
                assert!((slope - own).abs() < 1e-7, "{i} {j}: {slope} {own}");
            }
        }
    }

    const BENT: [f64; 12] = [
        0.1, 0.0, 0.2, 1.8, 0.1, -0.3, -0.9, 1.5, 0.2, -0.7, -1.1, 0.9,
    ];

    fn masses(atoms: &[f64]) -> Vec<f64> {
        atoms.iter().flat_map(|mass| [1800.0 * mass; 3]).collect()
    }

    #[test]
    fn a_line_that_is_turned_around_comes_back() {
        let line = [0.0, 0.0, -2.0, 0.0, 0.0, 0.3, 0.0, 0.0, 3.1];
        let frame = Frame::new(&line, &masses(&[16.0, 12.0, 32.0]), 4).unwrap();
        for off in [0.0, 1e-9, 1e-7, 1e-5, 1e-2, 1.0, PI] {
            let (sin, cos) = (PI - off).sin_cos();
            let turn = |atom: &[f64]| [sin * atom[2] + 0.4, 0.0, cos * atom[2] - 1.0];
            let turned: Vec<f64> = line.chunks(3).flat_map(turn).collect();
            let (rotation, left) = frame.onto(&turned).unwrap();
            assert!(
                left.iter().all(|value| value.abs() < 1e-9),
                "{off} {left:?}"
            );
            for (i, j) in (0..9).map(|cell| (cell / 3, cell % 3)) {
                let own = dot(rotation[i], rotation[j]) - unit(i)[j];
                assert!(own.abs() < 1e-9, "{off} {rotation:?}");
            }
        }
    }

    #[test]
    fn the_derivatives_are_those_of_the_energy() {
        let masses = masses(&[14.0, 1.0, 2.0, 1.0]);
        let frame = Frame::new(&BENT, &masses, 6).unwrap();
        let (gradient, hessian) = form(12);
        let surface = Turning {
            frame: &frame,
            energy: 0.2,
            gradient: &gradient,
            hessian: &hessian,
        };
        for size in [0.0, 0.05, 0.3] {
            differences(&surface, &moved(&BENT, size));
        }
    }

    #[test]
    fn a_turned_and_moved_molecule_has_the_same_energy() {
        let masses = masses(&[14.0, 1.0, 2.0, 1.0]);
        let frame = Frame::new(&BENT, &masses, 6).unwrap();
        let (gradient, hessian) = form(12);
        let surface = Turning {
            frame: &frame,
            energy: 0.2,
            gradient: &gradient,
            hessian: &hessian,
        };
        let x = moved(&BENT, 0.2);
        let (energy, slope, _) = surface.at(&x, false).unwrap();
        // Half a turn and more, in two directions one after the other.
        for angles in [[0.3_f64, -0.2], [3.0, 1.0], [-2.0, 2.5]] {
            let turn = |v: Vector| {
                let [(s, c), (t, u)] = angles.map(f64::sin_cos);
                let v: Vector = [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]];
                [v[0], u * v[1] - t * v[2], t * v[1] + u * v[2]]
            };
            let at = |x: &[f64], by: f64| -> Vec<f64> {
                atoms(x)
                    .flat_map(|atom| turn(atom).map(|value| value + by))
                    .collect()
            };
            let (other, other_slope, _) = surface.at(&at(&x, 0.7), false).unwrap();
            assert!((energy - other).abs() < 1e-14, "{energy} {other}");
            let gap = at(&slope, 0.0);
            for (a, b) in gap.iter().zip(&other_slope) {
                assert!((a - b).abs() < 1e-13, "{a} {b}");
            }
        }
    }

    /// The frame takes the displacements along internal coordinates as they are.
    #[test]
    fn an_internal_displacement_keeps_its_energy() {
        let masses = masses(&[14.0, 1.0, 2.0, 1.0]);
        let frame = Frame::new(&BENT, &masses, 6).unwrap();
        let split = crate::nonadiabatic_lobatto::RigidSplit::new(&BENT, &masses, true).unwrap();
        let (gradient, hessian) = form(12);
        let surface = Turning {
            frame: &frame,
            energy: 0.2,
            gradient: &gradient,
            hessian: &hessian,
        };
        let step: Vec<f64> = split
            .internal
            .rows()
            .into_iter()
            .zip(&masses)
            .map(|(row, mass)| 9.0 * row.sum() / mass.sqrt())
            .collect();
        assert!(step.iter().any(|value| value.abs() > 0.1));
        let x: Vec<f64> = BENT.iter().zip(&step).map(|(x, step)| x + step).collect();
        let pull: Vec<f64> = hessian
            .chunks(12)
            .map(|row| exact_dot_f64(row, &step))
            .collect();
        let expected = 0.2 + exact_dot_f64(&gradient, &step) + 0.5 * exact_dot_f64(&pull, &step);
        let (energy, ..) = surface.at(&x, false).unwrap();
        assert!((energy - expected).abs() < 1e-13, "{energy} {expected}");
    }

    /// The form of three atoms on a line that is the same all around it.
    fn around_the_line(axis: Vector) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let places = [-2.1, 0.3, 2.4];
        let x: Vec<f64> = places.iter().flat_map(|z| axis.map(|a| z * a)).collect();
        let slopes = [0.02, -0.05, 0.03];
        let gradient = slopes.iter().flat_map(|g| axis.map(|a| g * a)).collect();
        let stretch = [[0.5, -0.4, -0.1], [-0.4, 0.7, -0.3], [-0.1, -0.3, 0.4]];
        let bend = [[0.1, -0.05, 0.02], [-0.05, 0.2, -0.04], [0.02, -0.04, 0.1]];
        let mut hessian = vec![0.0; 81];
        for (cell, value) in hessian.iter_mut().enumerate() {
            let (i, j) = (cell / 9, cell % 9);
            let along = axis[i % 3] * axis[j % 3];
            let round = f64::from(i % 3 == j % 3) - along;
            *value = stretch[i / 3][j / 3] * along + bend[i / 3][j / 3] * round;
        }
        (x, gradient, hessian)
    }

    #[test]
    fn a_molecule_on_a_line_has_no_turn_around_it() {
        let axis = [0.6, 0.0, 0.8];
        let (x, gradient, hessian) = around_the_line(axis);
        let masses = masses(&[16.0, 12.0, 1.0]);
        let frame = Frame::new(&x, &masses, 5).unwrap();
        let surface = Turning {
            frame: &frame,
            energy: 0.0,
            gradient: &gradient,
            hessian: &hessian,
        };
        for size in [0.0, 0.2] {
            differences(&surface, &moved(&x, size));
        }
    }

    #[test]
    fn atoms_that_come_to_a_line_have_no_number() {
        let bent = |height: f64| [-2.0, 0.0, 0.0, 0.0, height, 0.0, 2.0, 0.0, 0.0];
        let masses = masses(&[16.0, 12.0, 1.0]);
        let frame = Frame::new(&bent(0.2), &masses, 6).unwrap();
        let (gradient, hessian) = form(9);
        let mut surface = Turning {
            frame: &frame,
            energy: 0.0,
            gradient: &gradient,
            hessian: &hessian,
        };
        assert!(surface.evaluate(&bent(0.1), 1, 9, 2).energy[0].is_finite());
        assert!(!frame.was_lost());
        assert!(surface.evaluate(&bent(0.01), 1, 9, 2).energy[0].is_nan());
        assert!(frame.was_lost() && !frame.was_lost());
    }
}
