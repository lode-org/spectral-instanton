//! Symmetry of the crossing point and the paths that leave it.
//!
//! A path through a crossing point with a mirror plane keeps the plane or has a mirror
//! image. The image is another path with the same rate.

use spectral_instanton::rearrangements::{distance, rearrangements};

/// Distance of an atom from its image where a path and the image are two, in bohr. A path
/// that keeps the symmetry stays closer, because its gradients are not exact.
const TWO_PATHS: f64 = 0.2;

/// Image of a path, turned back onto the path. The path is given by some of its
/// geometries one after the other.
pub type Operation = Box<dyn Fn(&[f64]) -> Vec<f64>>;

/// Operations that map both surfaces on themselves, without the identity.
pub struct Symmetry(pub Vec<Operation>);

/// A path among its images.
pub struct Images {
    /// Different ones, the path included.
    pub count: usize,
    /// Largest distance of an atom of the path from its image, in bohr.
    pub distance: f64,
}

impl Symmetry {
    /// Rotations and reflections of a molecule at the coordinates `x`. `masses` has one
    /// mass for each coordinate.
    pub fn of_molecule(elements: &[String], masses: &[f64], x: &[f64]) -> Self {
        let masses: Vec<f64> = masses.iter().step_by(3).copied().collect();
        let operations = rearrangements(elements, Some(&masses), x)
            .into_iter()
            .filter(|found| !found.is_identity())
            .map(|found| {
                let masses = masses.clone();
                Box::new(move |path: &[f64]| found.apply(path, Some(&masses))) as Operation
            });
        Self(operations.collect())
    }

    pub fn images(&self, path: &[f64]) -> Images {
        let mut different = vec![path.to_vec()];
        let mut farthest = 0.0_f64;
        for operation in &self.0 {
            let image = operation(path);
            farthest = farthest.max(distance(&image, path));
            if different
                .iter()
                .all(|other| distance(&image, other) > TWO_PATHS)
            {
                different.push(image);
            }
        }
        Images {
            count: different.len(),
            distance: farthest,
        }
    }

    /// The mean of a path and its images, which has the symmetry.
    pub fn mean(&self, path: &[f64]) -> Vec<f64> {
        let mut mean = path.to_vec();
        for operation in &self.0 {
            for (sum, value) in mean.iter_mut().zip(operation(path)) {
                *sum += value;
            }
        }
        let count = (self.0.len() + 1) as f64;
        mean.iter_mut().for_each(|value| *value /= count);
        mean
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One atom above the middle of three others.
    fn pyramid(height: f64) -> Vec<f64> {
        let across = 0.75_f64.sqrt();
        vec![
            0.0,
            0.0,
            height,
            1.8,
            0.0,
            0.0,
            -0.9,
            1.8 * across,
            0.0,
            -0.9,
            -1.8 * across,
            0.0,
        ]
    }

    fn ammonia(height: f64) -> Symmetry {
        let elements = ["N", "H", "H", "H"].map(String::from);
        let masses: Vec<f64> = [14.0, 1.0, 1.0, 1.0]
            .iter()
            .flat_map(|&mass| [mass; 3])
            .collect();
        Symmetry::of_molecule(&elements, &masses, &pyramid(height))
    }

    #[test]
    fn a_structure_has_the_operations_of_its_point_group() {
        // D3h and C3v, without the identity.
        assert_eq!(ammonia(0.0).0.len(), 11);
        assert_eq!(ammonia(0.7).0.len(), 5);
    }

    #[test]
    fn a_path_off_the_plane_has_one_image() {
        let flat = ammonia(0.0);
        let near = flat.images(&[pyramid(0.03), pyramid(0.05)].concat());
        assert_eq!(near.count, 1);
        assert!(near.distance > 0.02 && near.distance < 0.1);
        let path = [pyramid(0.4), pyramid(0.7)].concat();
        let far = flat.images(&path);
        assert_eq!(far.count, 2);
        assert!(far.distance > 0.5);
        let mean = flat.mean(&path);
        for x in mean.chunks_exact(12) {
            let height = x[2] - (x[5] + x[8] + x[11]) / 3.0;
            assert!(height.abs() < 1e-12, "{height}");
        }
        assert_eq!(flat.images(&mean).count, 1);
    }

    #[test]
    fn a_structure_without_symmetry_has_no_images() {
        let elements = ["C", "H", "F", "Cl", "Br"].map(String::from);
        let x = [
            0.0, 0.0, 0.0, 0.0, 0.0, 2.1, 2.4, 0.0, -0.9, -1.6, 2.9, -1.1, -1.7, -3.1, -1.2,
        ];
        let none = Symmetry::of_molecule(&elements, &[1.0; 15], &x);
        let images = none.images(&x);
        assert_eq!((none.0.len(), images.count), (0, 1));
        assert_eq!(images.distance, 0.0);
        assert_eq!(none.mean(&x), x);
    }
}
