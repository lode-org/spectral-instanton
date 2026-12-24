//! Second-order expansion of the energy of a molecule in the distances of its atoms.

use crate::error::SiError;
use crate::linalg::eigh;

use super::SaddleQuadratic;

/// The metric of the distances has six eigenvalues below this fraction of the
/// largest one, those of the rigid motions.
const RIGID: f64 = 1e-9;

/// Expansion in the distance of every pair of atoms.
///
/// Like the kernel of the process it does not change when the molecule turns. The
/// gradient of an expansion in Cartesian coordinates does not follow a rotation: at
/// a displacement `u` it has the torque `u x H u`, which no function of the distances
/// can take away.
pub(super) struct DistanceExpansion {
    /// Distances at the reference.
    reference: Vec<f64>,
    /// First derivatives of the energy by the distances.
    slope: Vec<f64>,
    /// Shortest displacement for a change of the distances, one row for every
    /// coordinate.
    lift: Vec<f64>,
    /// Second derivatives of the energy by that displacement.
    stiffness: Vec<f64>,
}

struct Pair {
    atoms: [usize; 2],
    distance: f64,
    /// Unit vector from the second atom to the first.
    direction: [f64; 3],
}

impl Pair {
    fn all(x: &[f64]) -> Vec<Self> {
        let atoms: Vec<&[f64]> = x.chunks_exact(3).collect();
        let mut pairs = Vec::with_capacity(atoms.len() * atoms.len() / 2);
        for (i, a) in atoms.iter().enumerate() {
            for (j, b) in atoms.iter().enumerate().skip(i + 1) {
                let apart: [f64; 3] = std::array::from_fn(|c| a[c] - b[c]);
                let distance = dot(&apart, &apart).sqrt();
                pairs.push(Self {
                    atoms: [i, j],
                    distance,
                    direction: apart.map(|v| v / distance),
                });
            }
        }
        pairs
    }

    /// Coordinates of the two atoms and the derivatives of the distance by them.
    fn slope(&self) -> [(usize, f64); 6] {
        let [i, j] = self.atoms.map(|atom| 3 * atom);
        let [x, y, z] = self.direction;
        [
            (i, x),
            (i + 1, y),
            (i + 2, z),
            (j, -x),
            (j + 1, -y),
            (j + 2, -z),
        ]
    }

    /// Adds `weight` times the second derivatives of the distance to a matrix of `d`
    /// coordinates.
    fn add_curvature(&self, matrix: &mut [f64], d: usize, weight: f64) {
        let scale = weight / self.distance;
        for (row, (a, p)) in self.slope().into_iter().enumerate() {
            for (column, (b, q)) in self.slope().into_iter().enumerate() {
                let along = match (row % 3 == column % 3, row / 3 == column / 3) {
                    (true, true) => 1.0,
                    (true, false) => -1.0,
                    _ => 0.0,
                };
                matrix[a * d + b] += scale * (along - p * q);
            }
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(p, q)| p * q).sum()
}

impl DistanceExpansion {
    /// The expansion with the energy derivatives of `saddle` at its reference.
    /// Refused when the distances do not fix the geometry to first order, as in a
    /// flat molecule.
    pub(super) fn new(saddle: &SaddleQuadratic) -> Result<Self, SiError> {
        let d = saddle.x.len();
        let pairs = Pair::all(&saddle.x);
        let m = pairs.len();
        let mut metric = vec![0.0; d * d];
        for pair in &pairs {
            for (a, p) in pair.slope() {
                for (b, q) in pair.slope() {
                    metric[a * d + b] += p * q;
                }
            }
        }
        let (values, vectors) = eigh(&metric, d)?;
        let largest = values.iter().fold(0.0_f64, |top, v| top.max(v.abs()));
        let internal: Vec<usize> = (0..d).filter(|&k| values[k] > RIGID * largest).collect();
        if internal.len() + 6 != d {
            return Err(SiError::value(
                "the distances of the atoms do not fix the geometry of the reference",
            ));
        }
        let mut lift = vec![0.0; d * m];
        for (k, pair) in pairs.iter().enumerate() {
            for &mode in &internal {
                let along: f64 = pair
                    .slope()
                    .iter()
                    .map(|(b, q)| q * vectors[b * d + mode])
                    .sum();
                for a in 0..d {
                    lift[a * m + k] += vectors[a * d + mode] * along / values[mode];
                }
            }
        }
        let mut slope = vec![0.0; m];
        for (row, g) in lift.chunks_exact(m).zip(&saddle.g) {
            slope.iter_mut().zip(row).for_each(|(s, l)| *s += l * g);
        }
        let mut stiffness = saddle.h.clone();
        for (pair, s) in pairs.iter().zip(&slope) {
            pair.add_curvature(&mut stiffness, d, -s);
        }
        Ok(Self {
            reference: pairs.iter().map(|pair| pair.distance).collect(),
            slope,
            lift,
            stiffness,
        })
    }

    /// Energy above the reference and its derivatives by the distances.
    fn energy_slope(&self, pairs: &[Pair]) -> (f64, Vec<f64>) {
        let m = pairs.len();
        let change: Vec<f64> = pairs
            .iter()
            .zip(&self.reference)
            .map(|(pair, r)| pair.distance - r)
            .collect();
        let rows = || self.lift.chunks_exact(m);
        let moved: Vec<f64> = rows().map(|row| dot(row, &change)).collect();
        let force: Vec<f64> = self
            .stiffness
            .chunks_exact(moved.len())
            .map(|row| dot(row, &moved))
            .collect();
        let energy = dot(&self.slope, &change) + 0.5 * dot(&moved, &force);
        let mut slope = self.slope.clone();
        for (row, f) in rows().zip(&force) {
            slope.iter_mut().zip(row).for_each(|(s, l)| *s += l * f);
        }
        (energy, slope)
    }

    /// Energy above the reference and its gradient at `x`.
    pub(super) fn energy_gradient(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let pairs = Pair::all(x);
        let (energy, slope) = self.energy_slope(&pairs);
        let mut gradient = vec![0.0; x.len()];
        for (pair, s) in pairs.iter().zip(&slope) {
            for (a, p) in pair.slope() {
                gradient[a] += s * p;
            }
        }
        (energy, gradient)
    }

    /// Row-major second derivatives of the energy at `x`.
    pub(super) fn hessian(&self, x: &[f64]) -> Vec<f64> {
        let d = x.len();
        let pairs = Pair::all(x);
        let m = pairs.len();
        let (_, slope) = self.energy_slope(&pairs);
        // Derivatives of the lifted displacement by the coordinates.
        let mut moved = vec![0.0; d * d];
        for (k, pair) in pairs.iter().enumerate() {
            for (b, q) in pair.slope() {
                for a in 0..d {
                    moved[a * d + b] += self.lift[a * m + k] * q;
                }
            }
        }
        let mut force = vec![0.0; d * d];
        for a in 0..d {
            for (c, row) in moved.chunks_exact(d).enumerate() {
                let k = self.stiffness[a * d + c];
                for (f, value) in force[a * d..(a + 1) * d].iter_mut().zip(row) {
                    *f += k * value;
                }
            }
        }
        let mut hessian = vec![0.0; d * d];
        for a in 0..d {
            for b in a..d {
                let value: f64 = (0..d).map(|c| moved[c * d + a] * force[c * d + b]).sum();
                hessian[a * d + b] = value;
                hessian[b * d + a] = value;
            }
        }
        for (pair, s) in pairs.iter().zip(&slope) {
            pair.add_curvature(&mut hessian, d, *s);
        }
        hessian
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::super::{GpCurvaturePes, HillPolicy};
    use super::*;
    use crate::pes::{CallbackPes, Pes, PesDeriv, Phase};

    const ATOMS: [f64; 15] = [
        0.0, 0.1, -0.2, 2.6, 0.0, 0.3, 0.4, 2.5, 0.0, -0.3, 0.7, 2.4, 1.9, 2.2, 2.0,
    ];

    /// Springs between all atoms, and the force and the stiffness of each of them.
    fn springs(x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let d = x.len();
        let (mut energy, mut gradient, mut hessian) = (0.0, vec![0.0; d], vec![0.0; d * d]);
        for i in 0..d / 3 {
            for j in 0..i {
                let (k, rest) = (0.2 + 0.03 * (i + 2 * j) as f64, 2.0 + 0.1 * (i * j) as f64);
                let apart: Vec<f64> = (0..3).map(|c| x[3 * i + c] - x[3 * j + c]).collect();
                let r = dot(&apart, &apart).sqrt();
                energy += 0.5 * k * (r - rest) * (r - rest);
                for a in 0..3 {
                    let g = k * (r - rest) * apart[a] / r;
                    gradient[3 * i + a] += g;
                    gradient[3 * j + a] -= g;
                    for b in 0..3 {
                        let same = if a == b { k * (r - rest) / r } else { 0.0 };
                        let h = same + k * rest * apart[a] * apart[b] / (r * r * r);
                        for (p, q, sign) in [(i, i, 1.0), (j, j, 1.0), (i, j, -1.0), (j, i, -1.0)] {
                            hessian[(3 * p + a) * d + 3 * q + b] += sign * h;
                        }
                    }
                }
            }
        }
        (energy, gradient, hessian)
    }

    fn expansion() -> (DistanceExpansion, Vec<f64>, Vec<f64>) {
        let (energy, g, h) = springs(&ATOMS);
        let mut saddle = SaddleQuadratic::new(&ATOMS, energy, &h).expect("finite expansion");
        saddle.g.clone_from(&g);
        let expansion = DistanceExpansion::new(&saddle).expect("a molecule in space");
        (expansion, g, h)
    }

    /// The atoms moved by up to 0.15 in a pattern that `wave` chooses.
    fn displaced(wave: f64) -> Vec<f64> {
        ATOMS
            .iter()
            .enumerate()
            .map(|(k, x)| x + 0.15 * (wave * k as f64).sin())
            .collect()
    }

    /// A rotation around the third axis.
    fn turn(x: &[f64]) -> Vec<f64> {
        let (s, c) = 0.8_f64.sin_cos();
        x.chunks_exact(3)
            .flat_map(|v| [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])
            .collect()
    }

    fn largest_gap(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .fold(0.0, |gap: f64, (p, q)| gap.max((p - q).abs()))
    }

    #[test]
    fn the_expansion_has_the_derivatives_of_its_reference() {
        let (expansion, g, h) = expansion();
        let (energy, gradient) = expansion.energy_gradient(&ATOMS);
        assert!(energy.abs() < 1e-14, "{energy:e}");
        assert!(largest_gap(&gradient, &g) < 1e-12);
        assert!(largest_gap(&expansion.hessian(&ATOMS), &h) < 1e-12);
    }

    #[test]
    fn gradient_and_hessian_are_derivatives_of_the_energy() {
        let (expansion, ..) = expansion();
        let x = displaced(1.7);
        let (d, step) = (x.len(), 1e-4);
        let (_, gradient) = expansion.energy_gradient(&x);
        let hessian = expansion.hessian(&x);
        for a in 0..d {
            let at = |move_by: f64| {
                let mut y = x.clone();
                y[a] += move_by;
                expansion.energy_gradient(&y)
            };
            let ((e_up, g_up), (e_down, g_down)) = (at(step), at(-step));
            let slope = (e_up - e_down) / (2.0 * step);
            assert!((slope - gradient[a]).abs() < 1e-8, "coordinate {a}");
            let row: Vec<f64> = g_up
                .iter()
                .zip(&g_down)
                .map(|(up, down)| (up - down) / (2.0 * step))
                .collect();
            assert!(largest_gap(&row, &hessian[a * d..(a + 1) * d]) < 1e-7);
        }
    }

    #[test]
    fn the_gradient_turns_with_the_molecule() {
        let (expansion, g, h) = expansion();
        let x = displaced(1.7);
        let (energy, gradient) = expansion.energy_gradient(&x);
        let (turned_energy, turned_gradient) = expansion.energy_gradient(&turn(&x));
        assert!((energy - turned_energy).abs() < 1e-12);
        assert!(largest_gap(&turn(&gradient), &turned_gradient) < 1e-12);

        let torque = |gradient: &[f64]| -> f64 {
            x.chunks_exact(3)
                .zip(gradient.chunks_exact(3))
                .map(|(r, f)| r[0] * f[1] - r[1] * f[0])
                .sum()
        };
        let mut cartesian = g;
        for (row, value) in h.chunks_exact(x.len()).zip(&mut cartesian) {
            *value += row
                .iter()
                .zip(x.iter().zip(&ATOMS))
                .map(|(k, (p, q))| k * (p - q))
                .sum::<f64>();
        }
        assert!(torque(&gradient).abs() < 1e-12);
        assert!(torque(&cartesian).abs() > 1e-3);
    }

    #[test]
    fn a_flat_molecule_is_refused() {
        let mut flat = ATOMS;
        flat.chunks_exact_mut(3).for_each(|atom| atom[2] = 0.0);
        let (energy, _, h) = springs(&flat);
        let saddle = SaddleQuadratic::new(&flat, energy, &h).expect("finite expansion");
        assert!(DistanceExpansion::new(&saddle).is_err());
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_fit_in_distances_turns_with_the_molecule() {
        let library = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let (energy, g, h) = springs(&ATOMS);
        let unasked = CallbackPes::new(|_: &[f64], _: usize, _: usize, _: u8| -> PesDeriv {
            unreachable!("every point is learned from outside")
        });
        let mut fit = GpCurvaturePes::new_with_gradient(
            unasked,
            Path::new(&library),
            &ATOMS,
            energy,
            &g,
            &h,
            HillPolicy::Gp,
            |model| {
                model.sigma2 = 1e-12;
                model.jitter_sigma2 = 1e-10;
            },
        )
        .and_then(GpCurvaturePes::with_distance_expansion)
        .expect("a molecule in space");
        fit.set_phase(Phase::Surrogate);
        for wave in [0.6, 1.1, 2.3] {
            let x = displaced(wave);
            let (energy, gradient, _) = springs(&x);
            fit.learn_points(&x, 1, &[energy], &gradient);
        }

        // Close to a learned point, because a Hessian product is refused where the kernel
        // reaches none of them.
        let x: Vec<f64> = displaced(2.3)
            .iter()
            .zip(displaced(1.7))
            .map(|(near, far)| near + 0.1 * (far - near))
            .collect();
        let (energy, gradient) = fit.predict(&x, 1).unwrap();
        let (turned_energy, turned_gradient) = fit.predict(&turn(&x), 1).unwrap();
        assert!((energy[0] - turned_energy[0]).abs() < 1e-9);
        assert!(largest_gap(&turn(&gradient), &turned_gradient) < 1e-9);

        let (d, step) = (x.len(), 1e-4);
        let hessian = fit.hessian(&x).unwrap();
        assert!(largest_gap(&fit.hessian_batch(&x, 1).unwrap(), &hessian) < 1e-9);
        let direction = displaced(0.9);
        let product: Vec<f64> = hessian
            .chunks_exact(d)
            .map(|row| dot(row, &direction))
            .collect();
        let directional = fit.directional(&x, &direction).unwrap().value;
        assert!(largest_gap(&directional, &product) < 1e-9);
        for a in 0..d {
            let mut slope = |move_by: f64| {
                let mut y = x.clone();
                y[a] += move_by;
                fit.predict(&y, 1).unwrap().1
            };
            let (up, down) = (slope(step), slope(-step));
            let row: Vec<f64> = up
                .iter()
                .zip(&down)
                .map(|(p, q)| (p - q) / (2.0 * step))
                .collect();
            assert!(largest_gap(&row, &hessian[a * d..(a + 1) * d]) < 1e-6);
        }

        let late = fit.with_distance_expansion();
        assert!(matches!(late, Err(SiError::Value(_))));
    }
}
