//! A periodic cell in coordinates relative to its centre of mass.
//!
//! A cell moves freely as a whole. These directions are free for the orbit,
//! the saddle and the reactant alike and factor out of the rate, which is
//! that of the other `3N − 3` coordinates `y`: `x = x₀ + M^(-1/2) Q y`, with
//! the columns of `Q` orthonormal to each other and to the mass-weighted
//! translations. Every `y` has mass one.

use ndarray::Array2;

use crate::logdet::jacobi_sym;
use crate::pes::{Pes, PesOut};
use crate::GenericPesError;

pub(crate) struct Relative<'a, P> {
    pes: &'a mut P,
    origin: Vec<f64>,
    /// `M^(-1/2) Q`, one row per Cartesian coordinate.
    lift: Vec<f64>,
    dimension: usize,
}

/// Orthonormal columns that span what is orthogonal to `vectors`, which are
/// orthonormal themselves.
pub(crate) fn complement(vectors: &[Vec<f64>], n: usize) -> Result<Array2<f64>, GenericPesError> {
    let mut projector = vec![0.0; n * n];
    for a in 0..n {
        projector[a * n + a] = 1.0;
        for b in 0..n {
            projector[a * n + b] -= vectors.iter().map(|t| t[a] * t[b]).sum::<f64>();
        }
    }
    // Its eigenvalues are one and zero.
    let spectrum = jacobi_sym(&projector, n)?;
    let kept: Vec<usize> = (0..n).filter(|&i| spectrum.eigenvalues[i] > 0.5).collect();
    Ok(Array2::from_shape_fn((n, kept.len()), |(a, i)| {
        spectrum.vectors[a * n + kept[i]]
    }))
}

impl<'a, P: Pes> Relative<'a, P> {
    /// `translations` are the orthonormal mass-weighted ones.
    pub(crate) fn new(
        pes: &'a mut P,
        origin: &[f64],
        masses: &[f64],
        translations: &[Vec<f64>],
    ) -> Result<Self, GenericPesError> {
        let basis = complement(translations, origin.len())?;
        let dimension = basis.ncols();
        if dimension == 0 {
            return Err(GenericPesError::InvalidInput(
                "a periodic cell with a single atom has no relative coordinate".into(),
            ));
        }
        let lift = basis
            .rows()
            .into_iter()
            .zip(masses)
            .flat_map(|(row, mass)| row.into_iter().map(move |q| q / mass.sqrt()))
            .collect();
        Ok(Self {
            pes,
            origin: origin.to_vec(),
            lift,
            dimension,
        })
    }

    pub(crate) fn dimension(&self) -> usize {
        self.dimension
    }

    fn rows(&self) -> impl Iterator<Item = &[f64]> {
        self.lift.chunks_exact(self.dimension)
    }

    /// `Lᵀ v` with `L = M^(-1/2) Q`.
    fn restrict(&self, vector: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dimension];
        for (row, v) in self.rows().zip(vector) {
            for (cell, l) in out.iter_mut().zip(row) {
                *cell += l * v;
            }
        }
        out
    }

    /// `Lᵀ H L` for one geometry.
    pub(crate) fn restrict_hessian(&self, hessian: &[f64]) -> Vec<f64> {
        let full = self.origin.len();
        let mut out = vec![0.0; self.dimension * self.dimension];
        for (row, line) in self.rows().zip(hessian.chunks_exact(full)) {
            let half = self.restrict(line);
            for (l, target) in row.iter().zip(out.chunks_exact_mut(self.dimension)) {
                for (cell, h) in target.iter_mut().zip(&half) {
                    *cell += l * h;
                }
            }
        }
        out
    }
}

impl<P: Pes> Pes for Relative<'_, P> {
    fn evaluate(&mut self, y: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
        let full = self.origin.len();
        let mut x = Vec::with_capacity(n_geom * full);
        for y in y.chunks_exact(n_dof).take(n_geom) {
            x.extend(
                self.origin.iter().zip(self.rows()).map(|(origin, row)| {
                    origin + row.iter().zip(y).map(|(l, y)| l * y).sum::<f64>()
                }),
            );
        }
        let out = self.pes.evaluate(&x, n_geom, full, deriv);
        // A part that is missing or incomplete stays so for the caller to see.
        PesOut {
            energy: out.energy,
            gradient: out
                .gradient
                .chunks_exact(full)
                .flat_map(|g| self.restrict(g))
                .collect(),
            hessian: out
                .hessian
                .chunks_exact(full * full)
                .flat_map(|h| self.restrict_hessian(h))
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{global_translations, RigidFrame, Ring};

    /// `½ xᵀ K x` with a coupling between all coordinates of two atoms that
    /// does not feel a common translation.
    struct Springs;

    fn stiffness(a: usize, b: usize) -> f64 {
        let sign = if (a < 3) == (b < 3) { 1.0 } else { -1.0 };
        let (i, j) = (a % 3, b % 3);
        sign * if i == j { 1.0 + i as f64 } else { 0.25 }
    }

    impl Pes for Springs {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, _deriv: u8) -> PesOut {
            let mut out = PesOut {
                energy: Vec::new(),
                gradient: Vec::new(),
                hessian: Vec::new(),
            };
            for x in x.chunks_exact(n_dof).take(n_geom) {
                let slope: Vec<f64> = (0..n_dof)
                    .map(|a| (0..n_dof).map(|b| stiffness(a, b) * x[b]).sum())
                    .collect();
                out.energy
                    .push(0.5 * slope.iter().zip(x).map(|(s, x)| s * x).sum::<f64>());
                out.gradient.extend(slope);
                out.hessian
                    .extend((0..n_dof * n_dof).map(|i| stiffness(i / n_dof, i % n_dof)));
            }
            out
        }
    }

    fn cell() -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
        let masses = vec![2.0, 2.0, 2.0, 5.0, 5.0, 5.0];
        let origin = vec![0.4, -1.0, 0.2, 1.5, 0.3, -0.6];
        let translations = global_translations(
            &Ring {
                beads: 1,
                dof: 6,
                beta: 1.0,
                masses: masses.clone(),
                x: origin.clone(),
            },
            RigidFrame::Periodic,
        )
        .expect("translations");
        (origin, masses, translations)
    }

    #[test]
    fn derivatives_are_those_of_the_energy_in_the_relative_coordinates() {
        let (origin, masses, translations) = cell();
        let mut pes = Springs;
        let mut relative =
            Relative::new(&mut pes, &origin, &masses, &translations).expect("relative");
        assert_eq!(relative.dimension(), 3);
        let y = [0.3, -0.7, 0.45];
        let here = relative.evaluate(&y, 1, 3, 2);
        // The energy is quadratic: central differences have no truncation error.
        let h = 0.5;
        let energy = |relative: &mut Relative<Springs>, y: [f64; 3]| {
            relative.evaluate(&y, 1, 3, 0).energy[0]
        };
        for i in 0..3 {
            let step = |s: f64| {
                let mut moved = y;
                moved[i] += s * h;
                moved
            };
            let (up, down) = (
                energy(&mut relative, step(1.0)),
                energy(&mut relative, step(-1.0)),
            );
            assert!((here.gradient[i] - (up - down) / (2.0 * h)).abs() < 1.0e-13);
            assert!(
                (here.hessian[i * 4] - (up - 2.0 * here.energy[0] + down) / (h * h)).abs()
                    < 1.0e-13
            );
        }
        // Mass-weighted distances are kept: the reduced mass is 10/7.
        let far = relative.evaluate(&[0.0; 3], 1, 3, 2);
        let trace: f64 = (0..3).map(|i| far.hessian[i * 4]).sum();
        assert!((trace - 6.0 * 7.0 / 10.0).abs() < 1.0e-13, "{trace}");
    }

    #[test]
    fn a_single_atom_has_no_relative_coordinate() {
        let masses = vec![1.0; 3];
        let translations: Vec<Vec<f64>> = (0..3)
            .map(|axis| (0..3).map(|i| f64::from(u8::from(i == axis))).collect())
            .collect();
        let mut pes = Springs;
        let refused = Relative::new(&mut pes, &[0.0; 3], &masses, &translations).err();
        assert!(matches!(refused, Some(GenericPesError::InvalidInput(_))));
    }

    /// Whatever the surface leaves out stays missing.
    #[test]
    fn a_missing_hessian_stays_missing() {
        struct EnergyOnly;
        impl Pes for EnergyOnly {
            fn evaluate(&mut self, _x: &[f64], n: usize, _d: usize, _deriv: u8) -> PesOut {
                PesOut {
                    energy: vec![0.0; n],
                    gradient: Vec::new(),
                    hessian: Vec::new(),
                }
            }
        }
        let (origin, masses, translations) = cell();
        let mut pes = EnergyOnly;
        let mut relative =
            Relative::new(&mut pes, &origin, &masses, &translations).expect("relative");
        let out = relative.evaluate(&[0.0; 6], 2, 3, 2);
        assert_eq!(out.energy.len(), 2);
        assert!(out.gradient.is_empty() && out.hessian.is_empty());
    }
}
