//! A surface in the coordinates that a CON file leaves free.
//!
//! A fixed coordinate is a constant: it is no coordinate of the orbit, of the
//! saddle's vibrations or of the determinant. What the fixed coordinates leave
//! free to move as a whole is found with [`FreeCoordinates::rigid_motions`] and
//! [`changes_of_the_gradient`].

use crate::error::SiError;
use crate::linalg::eigh;
use crate::pes::{DirectionalProduct, Pes, PesDeriv, Phase};

/// The centre of mass is taken out along one axis. A reflection turns the
/// mass-weighted unit translation onto the first atom, whose coordinate is then
/// left out, and one reference mass turns the rest back into lengths.
#[derive(Clone, Debug)]
struct Centre {
    axis: usize,
    /// Square root of the reference mass over that of each atom, at most one.
    ratio: Vec<f64>,
    /// `v` of the reflection `1 - v v^T`.
    mirror: Vec<f64>,
}

impl Centre {
    fn new(axis: usize, masses: &[f64]) -> Self {
        let masses = || masses.iter().skip(axis).step_by(3);
        let total: f64 = masses().sum();
        let least = masses().copied().fold(f64::INFINITY, f64::min);
        let mut mirror: Vec<f64> = masses().map(|mass| (mass / total).sqrt()).collect();
        // `|e + e_1|^2 = 2 (1 + e_1)`, and the reflection takes `e` to `-e_1`.
        let scale = (1.0 + mirror[0]).sqrt().recip();
        mirror[0] += 1.0;
        mirror.iter_mut().for_each(|entry| *entry *= scale);
        Self {
            axis,
            ratio: masses().map(|mass| (least / mass).sqrt()).collect(),
            mirror,
        }
    }

    fn reflect(&self, entries: &mut [f64]) {
        let along: f64 = self.mirror.iter().zip(&*entries).map(|(v, w)| v * w).sum();
        for (entry, v) in entries.iter_mut().zip(&self.mirror) {
            *entry -= along * v;
        }
    }

    /// Apply `f(ratio, entry)`, the reflection, and `g(ratio, entry)` to the
    /// coordinates of the axis.
    fn turn(&self, full: &mut [f64], f: impl Fn(f64, f64) -> f64, g: impl Fn(f64, f64) -> f64) {
        let mut entries: Vec<f64> = (self.ratio.iter())
            .zip(full.iter().skip(self.axis).step_by(3))
            .map(|(ratio, entry)| f(*ratio, *entry))
            .collect();
        self.reflect(&mut entries);
        for (atom, (entry, ratio)) in entries.iter().zip(&self.ratio).enumerate() {
            full[3 * atom + self.axis] = g(*ratio, *entry);
        }
    }
}

/// A unit displacement of the kept coordinates in which all atoms move as one
/// rigid body.
#[derive(Clone, Debug)]
pub(crate) struct RigidMotion {
    step: Vec<f64>,
    /// The rotation vector that belongs to it.
    turn: [f64; 3],
}

/// The map between all coordinates and those the solver moves.
#[derive(Clone, Debug)]
pub(crate) struct FreeCoordinates {
    /// All coordinates of the file.
    origin: Vec<f64>,
    fixed: Vec<bool>,
    /// The coordinates that are kept. Along a `centre` they are combinations.
    kept: Vec<usize>,
    centres: Vec<Centre>,
    masses: Vec<f64>,
    start: Vec<f64>,
}

impl FreeCoordinates {
    /// `x` and `masses` have three entries per atom. The common translation
    /// along each axis of `centred` is left out as well; no coordinate along
    /// such an axis may be fixed.
    pub(crate) fn new(x: &[f64], masses: &[f64], fixed: &[bool], centred: [bool; 3]) -> Self {
        let centres: Vec<Centre> = (0..3)
            .filter(|&axis| centred[axis])
            .map(|axis| Centre::new(axis, masses))
            .collect();
        let kept: Vec<usize> = (0..x.len())
            .filter(|&dof| !fixed[dof] && (dof >= 3 || !centred[dof]))
            .collect();
        let mut masses = masses.to_vec();
        for centre in &centres {
            let least = masses.iter().skip(centre.axis).step_by(3).copied();
            let least = least.fold(f64::INFINITY, f64::min);
            (masses.iter_mut().skip(centre.axis).step_by(3)).for_each(|mass| *mass = least);
        }
        let mut free = Self {
            origin: x.to_vec(),
            fixed: fixed.to_vec(),
            masses: kept.iter().map(|&dof| masses[dof]).collect(),
            kept,
            centres,
            start: Vec::new(),
        };
        free.start = free.displacement(x);
        free
    }

    /// Axes along which no coordinate is fixed.
    pub(crate) fn open_axes(fixed: &[bool]) -> [bool; 3] {
        std::array::from_fn(|axis| !fixed.iter().skip(axis).step_by(3).any(|fixed| *fixed))
    }

    pub(crate) fn masses(&self) -> &[f64] {
        &self.masses
    }

    /// The point that [`Self::point`] takes to the start.
    pub(crate) fn start(&self) -> &[f64] {
        &self.start
    }

    fn keep(&self, full: &[f64]) -> Vec<f64> {
        self.kept.iter().map(|&dof| full[dof]).collect()
    }

    /// A displacement of all coordinates, without its fixed and common parts.
    pub(crate) fn displacement(&self, full: &[f64]) -> Vec<f64> {
        let mut full = full.to_vec();
        for centre in &self.centres {
            centre.turn(&mut full, |ratio, entry| entry / ratio, |_, entry| entry);
        }
        self.keep(&full)
    }

    /// A gradient, or a product with the Hessian, in the kept coordinates.
    pub(crate) fn gradient(&self, full: &[f64]) -> Vec<f64> {
        let mut full = full.to_vec();
        for centre in &self.centres {
            centre.turn(&mut full, |ratio, entry| entry * ratio, |_, entry| entry);
        }
        self.keep(&full)
    }

    /// The displacement of all coordinates that belongs to one of the kept.
    pub(crate) fn direction(&self, reduced: &[f64]) -> Vec<f64> {
        let mut full = vec![0.0; self.origin.len()];
        for (&dof, value) in self.kept.iter().zip(reduced) {
            full[dof] = *value;
        }
        for centre in &self.centres {
            centre.turn(&mut full, |_, entry| entry, |ratio, entry| entry * ratio);
        }
        full
    }

    /// All coordinates at a point of the kept ones. A fixed coordinate is that
    /// of the file, bit for bit, and so is the centre of mass up to rounding.
    pub(crate) fn point(&self, reduced: &[f64]) -> Vec<f64> {
        let mut full = self.origin.clone();
        if self.centres.is_empty() {
            for (&dof, value) in self.kept.iter().zip(reduced) {
                full[dof] = *value;
            }
            return full;
        }
        let moved: Vec<f64> = (reduced.iter().zip(&self.start))
            .map(|(new, old)| new - old)
            .collect();
        for (dof, step) in self.direction(&moved).into_iter().enumerate() {
            if !self.fixed[dof] {
                full[dof] += step;
            }
        }
        full
    }

    /// The cosine series of all coordinates for one of the kept.
    pub(crate) fn series(&self, reduced: &[f64]) -> Vec<f64> {
        let mut rows = reduced.chunks_exact(self.kept.len());
        let mean = rows.next().map(|mean| self.point(mean));
        (mean.into_iter())
            .chain(rows.map(|row| self.direction(row)))
            .flatten()
            .collect()
    }

    /// The motion of all atoms along an axis with no fixed coordinate.
    pub(crate) fn translation(&self, axis: usize) -> RigidMotion {
        let size = (self.origin.len() as f64 / 3.0).sqrt().recip();
        let step = (self.kept.iter())
            .map(|dof| if dof % 3 == axis { size } else { 0.0 })
            .collect();
        RigidMotion {
            step,
            turn: [0.0; 3],
        }
    }

    /// Orthonormal rigid motions that leave every fixed coordinate in place. The
    /// common translations that are left out already are not among them.
    pub(crate) fn rigid_motions(&self) -> Result<Vec<RigidMotion>, SiError> {
        // A file rounds its coordinates, so atoms on one line miss it by this.
        const ROUNDING: f64 = 1e-10;
        let atoms = self.origin.len() / 3;
        let centre: [f64; 3] = std::array::from_fn(|k| {
            self.origin.iter().skip(k).step_by(3).sum::<f64>() / atoms as f64
        });
        let from_centre: Vec<f64> = (self.origin.iter().enumerate())
            .map(|(dof, x)| x - centre[dof % 3])
            .collect();
        let reach = from_centre
            .iter()
            .fold(1.0_f64, |most, x| most.max(x.abs()));
        // The three translations and the three rotations, on all coordinates.
        let motion = |weights: &[f64; 6]| -> Vec<f64> {
            let turn = [weights[3], weights[4], weights[5]].map(|weight| weight / reach);
            let mut full = cross(turn, &from_centre);
            for (dof, entry) in full.iter_mut().enumerate() {
                *entry += weights[dof % 3];
            }
            full
        };
        let units: [[f64; 6]; 6] =
            std::array::from_fn(|row| std::array::from_fn(|column| f64::from(row == column)));
        let gram = |vectors: &[Vec<f64>]| {
            let n = vectors.len();
            let products: Vec<f64> = (0..n * n)
                .map(|entry| {
                    (vectors[entry / n].iter().zip(&vectors[entry % n]))
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect();
            eigh(&products, n)
        };
        let of_fixed = units.map(|unit| {
            let full = motion(&unit);
            (0..full.len())
                .filter(|&dof| self.fixed[dof])
                .map(|dof| full[dof])
                .collect()
        });
        let (moved, columns) = gram(&of_fixed)?;
        let still: Vec<[f64; 6]> = (0..6)
            .filter(|&column| moved[column] < ROUNDING * atoms as f64)
            .map(|column| std::array::from_fn(|row| columns[6 * row + column]))
            .collect();
        if still.is_empty() || self.kept.is_empty() {
            return Ok(Vec::new());
        }
        let steps: Vec<Vec<f64>> = (still.iter())
            .map(|weights| self.displacement(&motion(weights)))
            .collect();
        let (squares, columns) = gram(&steps)?;
        let n = still.len();
        Ok((0..n)
            // A rotation about the line of all atoms moves none.
            .filter(|&column| squares[column] > ROUNDING * atoms as f64)
            .map(|column| {
                let length = squares[column].sqrt();
                let combine = |entry: &dyn Fn(usize) -> f64| -> f64 {
                    (0..n)
                        .map(|row| columns[n * row + column] * entry(row))
                        .sum::<f64>()
                        / length
                };
                RigidMotion {
                    step: (0..self.kept.len())
                        .map(|k| combine(&|row| steps[row][k]))
                        .collect(),
                    turn: std::array::from_fn(|k| combine(&|row| still[row][3 + k]) / reach),
                }
            })
            .collect())
    }
}

/// `turn` times each row of three.
fn cross(turn: [f64; 3], rows: &[f64]) -> Vec<f64> {
    (0..rows.len())
        .map(|dof| {
            let (row, next, last) = (dof - dof % 3, (dof + 1) % 3, (dof + 2) % 3);
            turn[next] * rows[row + last] - turn[last] * rows[row + next]
        })
        .collect()
}

/// The least and the largest change of the gradient at the start when the atoms
/// move along a unit combination of `motions`, over its change when neighbours in
/// the list move against each other. The gradient turns with the atoms, and this
/// part of its change is left out, so the start need not be stationary.
/// `gradient` takes and gives all coordinates.
pub(crate) fn changes_of_the_gradient(
    free: &FreeCoordinates,
    motions: &[RigidMotion],
    mut gradient: impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<(f64, f64), SiError> {
    /// Largest step of a coordinate in bohr.
    const STEP: f64 = 0.03;
    let start = gradient(&free.origin)?;
    let mut product = |unit: &[f64]| -> Result<Vec<f64>, SiError> {
        let step = STEP
            / unit
                .iter()
                .fold(0.0_f64, |most, entry| most.max(entry.abs()));
        let mut sum = vec![0.0; unit.len()];
        // The error goes with the fourth power of the step.
        for (factor, weight) in [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)] {
            let point: Vec<f64> = (free.start().iter().zip(unit))
                .map(|(start, entry)| start + factor * step * entry)
                .collect();
            let gradient = free.gradient(&gradient(&free.point(&point))?);
            for (sum, entry) in sum.iter_mut().zip(gradient) {
                *sum += weight * entry / (12.0 * step);
            }
        }
        Ok(sum)
    };
    const PATTERN: [f64; 3] = [0.171, 0.113, 0.067];
    let mut against: Vec<f64> = (free.kept.iter())
        .map(|dof| {
            if (dof / 3) % 2 == 1 {
                -PATTERN[dof % 3]
            } else {
                PATTERN[dof % 3]
            }
        })
        .collect();
    let length = against
        .iter()
        .map(|entry| entry * entry)
        .sum::<f64>()
        .sqrt();
    against.iter_mut().for_each(|entry| *entry /= length);
    let scale: f64 = product(&against)?.iter().map(|entry| entry * entry).sum();
    let columns: Vec<Vec<f64>> = motions
        .iter()
        .map(|motion| {
            let turned = free.gradient(&cross(motion.turn, &start));
            let change = product(&motion.step)?;
            Ok(change
                .iter()
                .zip(turned)
                .map(|(new, turned)| new - turned)
                .collect())
        })
        .collect::<Result<_, SiError>>()?;
    let n = columns.len();
    let squares: Vec<f64> = (0..n * n)
        .map(|entry| {
            (columns[entry / n].iter().zip(&columns[entry % n]))
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect();
    let (squares, _) = eigh(&squares, n)?;
    let ratio = |square: Option<&f64>| (square.copied().unwrap_or(0.0).max(0.0) / scale).sqrt();
    Ok((ratio(squares.first()), ratio(squares.last())))
}

/// A surface of all coordinates, seen in the free ones. It declares no symmetry,
/// and it does not pass on the surface's proved Hessian bounds.
pub(crate) struct FreeSurface<'a, P> {
    pub surface: &'a mut P,
    pub free: &'a FreeCoordinates,
}

impl<P: Pes> FreeSurface<'_, P> {
    fn points(&self, xs: &[f64], n_dof: usize) -> Vec<f64> {
        xs.chunks_exact(n_dof.max(1))
            .flat_map(|x| self.free.point(x))
            .collect()
    }

    fn rows(&self, values: &[f64]) -> Vec<f64> {
        values
            .chunks_exact(self.free.origin.len())
            .flat_map(|row| self.free.gradient(row))
            .collect()
    }

    /// One Hessian in the kept coordinates.
    fn hessian(&self, all: &[f64]) -> Vec<f64> {
        let kept = self.free.kept.len();
        let half = self.rows(all);
        (0..kept)
            .flat_map(|column| {
                let column: Vec<f64> = half.iter().skip(column).step_by(kept).copied().collect();
                self.free.gradient(&column)
            })
            .collect()
    }

    fn reduce(&self, all: PesDeriv, n_geom: usize) -> PesDeriv {
        let full = self.free.origin.len();
        let kept = self.free.kept.len();
        PesDeriv {
            energy: all.energy,
            gradient: all.gradient.map(|gradient| self.rows(&gradient)),
            hessian: all.hessian.map(|hessian| {
                let mut out = Vec::with_capacity(n_geom * kept * kept);
                for block in hessian.chunks_exact(full * full) {
                    out.extend(self.hessian(block));
                }
                out
            }),
        }
    }
}

impl<P: Pes> Pes for FreeSurface<'_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let points = self.points(xs, n_dof);
        let all = self
            .surface
            .evaluate(&points, n_geom, self.free.origin.len(), deriv);
        self.reduce(all, n_geom)
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        let points = self.points(xs, n_dof);
        let full = self.free.origin.len();
        let all = self.surface.try_evaluate(&points, n_geom, full, deriv)?;
        Ok(self.reduce(all, n_geom))
    }

    fn settled(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let (energy, gradient) = self.surface.settled(&self.free.point(x))?;
        Ok((energy, self.free.gradient(&gradient)))
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let product = self
            .surface
            .product(&self.free.point(x), &self.free.direction(v))?;
        Ok(self.free.gradient(&product))
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        self.surface
            .check_orbit(&|angle| self.free.point(&at(angle)))
    }

    fn lengthen_steps(&mut self, x: &[f64], v: &[f64]) -> Result<bool, SiError> {
        self.surface
            .lengthen_steps(&self.free.point(x), &self.free.direction(v))
    }

    fn force_differences(
        &mut self,
        x: &[f64],
        v: &[f64],
        widths: &[f64],
    ) -> Result<Option<Vec<crate::pes::ForceDifference>>, SiError> {
        let found =
            self.surface
                .force_differences(&self.free.point(x), &self.free.direction(v), widths)?;
        let of_free = |one: crate::pes::ForceDifference| crate::pes::ForceDifference {
            product: self.free.gradient(&one.product),
            ..one
        };
        Ok(found.map(|all| all.into_iter().map(of_free).collect()))
    }

    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        self.surface.shorten_a_mixed_step()
    }

    fn product_step(&self) -> Option<f64> {
        self.surface.product_step()
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let product = self
            .surface
            .independent_product(&self.free.point(x), &self.free.direction(v))?;
        Ok(product.map(|product| self.free.gradient(&product)))
    }

    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        let free = &self.free;
        self.surface
            .expect_products(&mut pairs.map(|(x, v)| (free.point(&x), free.direction(&v))))
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        let free = &self.free;
        self.surface.expect_independent_products(
            &mut pairs.map(|(x, v)| (free.point(&x), free.direction(&v))),
        )
    }

    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        let Some(all) = self.surface.whole_hessian(&self.free.point(x))? else {
            return Ok(None);
        };
        if all.len() != self.free.origin.len().pow(2) {
            return Err(SiError::value("whole Hessian: length differs from d²"));
        }
        Ok(Some(self.hessian(&all)))
    }

    fn expect_hessians(
        &mut self,
        points: &mut dyn Iterator<Item = (f64, Result<Vec<f64>, SiError>)>,
        half: f64,
    ) -> Result<(), SiError> {
        let free = &self.free;
        self.surface.expect_hessians(
            &mut points.map(|(time, x)| (time, x.map(|x| free.point(&x)))),
            half,
        )
    }

    fn redraw_noise(&mut self, draw: u64) -> bool {
        self.surface.redraw_noise(draw)
    }

    fn measure_again(&mut self) {
        self.surface.measure_again();
    }

    fn measure_noisy_points(&mut self, share: f64) -> Result<bool, SiError> {
        self.surface.measure_noisy_points(share)
    }

    fn expect_jumps(&mut self, jumps: &[(f64, f64)]) {
        self.surface.expect_jumps(jumps);
    }

    fn noise_is_open(&self) -> bool {
        self.surface.noise_is_open()
    }

    fn products_are_smooth(&self) -> bool {
        self.surface.products_are_smooth()
    }

    fn product_noise(&self) -> Option<f64> {
        self.surface.product_noise()
    }

    fn charge_noise(&mut self, noise: f64) {
        self.surface.charge_noise(noise);
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let all = self
            .surface
            .directional(&self.free.point(x), &self.free.direction(v))?;
        // A surface without higher derivatives leaves them empty.
        let kept = |of: &[f64]| -> Vec<f64> {
            if of.is_empty() {
                Vec::new()
            } else {
                self.free.gradient(of)
            }
        };
        Ok(DirectionalProduct {
            value: kept(&all.value),
            cubic: kept(&all.cubic),
            quartic: kept(&all.quartic),
            // No entry of the map is above one.
            ops: all.ops,
            scale: all.scale,
        })
    }

    fn curvature_without_surface_calls(&self) -> bool {
        self.surface.curvature_without_surface_calls()
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.surface.curvature_depends_on_phase()
    }

    fn values_without_surface_calls(&self) -> bool {
        self.surface.values_without_surface_calls()
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.surface.has_directional_second_derivative()
    }

    fn set_phase(&mut self, phase: Phase) {
        self.surface.set_phase(phase)
    }

    fn generation(&self) -> u64 {
        self.surface.generation()
    }

    fn linear_product(&self) -> bool {
        self.surface.linear_product()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASSES: [f64; 9] = [12.0, 12.0, 12.0, 1.0, 1.0, 1.0, 16.0, 16.0, 16.0];
    const X: [f64; 9] = [0.1, 0.2, 0.3, 1.4, -0.3, 0.6, -0.7, 1.1, 2.0];

    /// Springs of different lengths between all pairs of three atoms.
    struct Springs;

    impl Springs {
        fn pairs(x: &[f64]) -> impl Iterator<Item = (usize, usize, [f64; 3], f64, f64)> + '_ {
            [(0, 1, 1.1), (0, 2, 1.7), (1, 2, 2.3)]
                .into_iter()
                .map(|(i, j, rest)| {
                    let d: [f64; 3] = std::array::from_fn(|k| x[3 * j + k] - x[3 * i + k]);
                    let length = d[0].hypot(d[1]).hypot(d[2]);
                    (i, j, d, length, rest)
                })
        }

        fn gradient(x: &[f64]) -> Vec<f64> {
            let mut gradient = vec![0.0; 9];
            for (i, j, d, length, rest) in Self::pairs(x) {
                for k in 0..3 {
                    let pull = (length - rest) * d[k] / length;
                    gradient[3 * j + k] += pull;
                    gradient[3 * i + k] -= pull;
                }
            }
            gradient
        }

        fn hessian(x: &[f64]) -> Vec<f64> {
            let mut hessian = vec![0.0; 81];
            for (i, j, d, length, rest) in Self::pairs(x) {
                for entry in 0..9 {
                    let (k, l) = (entry / 3, entry % 3);
                    let along = d[k] * d[l] / length.powi(2);
                    let value = along + (1.0 - rest / length) * (f64::from(k == l) - along);
                    for (a, b, sign) in [(i, i, 1.0), (j, j, 1.0), (i, j, -1.0), (j, i, -1.0)] {
                        hessian[9 * (3 * a + k) + 3 * b + l] += sign * value;
                    }
                }
            }
            hessian
        }
    }

    impl Pes for Springs {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![Self::pairs(xs)
                    .map(|(.., length, rest)| 0.5 * (length - rest).powi(2))
                    .sum()],
                gradient: Some(Self::gradient(xs)),
                hessian: Some(Self::hessian(xs)),
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let hessian = Self::hessian(x);
            Ok(hessian
                .chunks(9)
                .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
                .collect())
        }

        fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
            Ok(Some(Self::hessian(x)))
        }
    }

    fn free(fixed: &[usize], centred: [bool; 3]) -> FreeCoordinates {
        let fixed: Vec<bool> = (0..9).map(|dof| fixed.contains(&dof)).collect();
        FreeCoordinates::new(&X, &MASSES, &fixed, centred)
    }

    #[test]
    fn a_fixed_coordinate_is_that_of_the_file_at_every_point() {
        let free = free(&[0, 1, 2, 5], [false; 3]);
        assert_eq!(free.start(), [1.4, -0.3, -0.7, 1.1, 2.0]);
        assert_eq!(free.masses(), [1.0, 1.0, 16.0, 16.0, 16.0]);
        let point = free.point(&[9.0, 8.0, 7.0, 6.0, 5.0]);
        assert_eq!(point, [0.1, 0.2, 0.3, 9.0, 8.0, 0.6, 7.0, 6.0, 5.0]);
        assert_eq!(FreeCoordinates::open_axes(&free.fixed), [false; 3]);
    }

    #[test]
    fn the_centre_of_mass_stays_and_the_vibrations_do_not_change() {
        // Only z of the first atom is fixed, so x and y of the centre are free.
        let free = free(&[2], [true, true, false]);
        assert_eq!(free.kept.len(), 6);
        assert_eq!(free.point(free.start()), X);
        let step = [0.3, -0.2, 0.5, 0.1, 0.4, -0.6];
        let y: Vec<f64> = free
            .start()
            .iter()
            .zip(step)
            .map(|(y, step)| y + step)
            .collect();
        let point = free.point(&y);
        assert_eq!(point[2], X[2]);
        for axis in 0..2 {
            let moved = |x: &[f64]| (0..3).map(|a| MASSES[3 * a] * x[3 * a + axis]).sum::<f64>();
            assert!((moved(&point) - moved(&X)).abs() < 1e-13);
        }
        // The kinetic energy is the same in both sets of coordinates.
        let kinetic = |masses: &[f64], v: &[f64]| -> f64 {
            masses.iter().zip(v).map(|(m, v)| m * v * v).sum()
        };
        let full = kinetic(&MASSES, &free.direction(&step));
        assert!((kinetic(free.masses(), &step) - full).abs() < 1e-13);

        let mut inner = Springs;
        let mut surface = FreeSurface {
            surface: &mut inner,
            free: &free,
        };
        let answer = surface.evaluate(&y, 1, 6, 2);
        let (gradient, hessian) = (answer.gradient.unwrap(), answer.hessian.unwrap());
        let whole = surface.whole_hessian(&y).expect("whole Hessian");
        assert_eq!(whole.as_ref(), Some(&hessian));
        let product = surface.product(&y, &step).expect("product");
        for row in 0..6 {
            let from_hessian: f64 = (0..6).map(|k| hessian[6 * row + k] * step[k]).sum();
            assert!((from_hessian - product[row]).abs() < 1e-13);
            let [up, down] = [1e-5, -1e-5].map(|h| {
                let mut y = y.clone();
                y[row] += h;
                surface.evaluate(&y, 1, 6, 0).energy[0]
            });
            assert!(((up - down) / 2e-5 - gradient[row]).abs() < 1e-9);
        }
    }

    #[test]
    fn the_rigid_motions_are_those_that_the_fixed_coordinates_leave() {
        let count = |fixed: &[usize], centred: [bool; 3]| {
            let free = free(fixed, centred);
            let motions = free.rigid_motions().expect("motions");
            if !motions.is_empty() {
                let of = |x: &[f64]| Ok(Springs::gradient(x));
                let (_, most) = changes_of_the_gradient(&free, &motions, of).expect("surface");
                assert!(most < 1e-5, "{most}");
            }
            motions.len()
        };
        let none = [false; 3];
        assert_eq!(count(&[], none), 6);
        assert_eq!(count(&[], [true; 3]), 3);
        // One atom held, two atoms held, three atoms held.
        assert_eq!(count(&[0, 1, 2], none), 3);
        assert_eq!(count(&[0, 1, 2, 3, 4, 5], none), 1);
        assert_eq!(count(&[0, 1, 2, 3, 4, 5, 6], none), 0);
        // z of all atoms: two translations and the rotation about z.
        assert_eq!(count(&[2, 5, 8], none), 3);
        assert_eq!(count(&[2, 5, 8], [true, true, false]), 1);
    }

    #[test]
    fn a_motion_that_the_surface_holds_is_told_from_a_free_one() {
        let free = free(&[0, 1, 2, 3, 4, 5], [false; 3]);
        let motions = free.rigid_motions().expect("motions");
        let held = |spring: f64| {
            let of = |x: &[f64]| {
                let mut gradient = Springs::gradient(x);
                gradient[7] += spring * (x[7] - X[7]);
                Ok(gradient)
            };
            changes_of_the_gradient(&free, &motions, of)
                .expect("surface")
                .0
        };
        assert!(held(0.0) < 1e-5);
        assert!(held(1.0) > 1e-2);
    }
}
