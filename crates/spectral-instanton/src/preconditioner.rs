//! Open-path node-interpolated Hessian preconditioners.
//!
//! The factor is symmetric positive definite after a spectral shift derived
//! from the supplied Hessians. It preconditions a Krylov solve on the right:
//! the minimised residual stays `‖b − A x‖` of the caller's operator. This
//! type is not wired into the cold solver. The cold corrector's right
//! preconditioner is [`crate::bordered::BorderedPreconditioner`], applied by
//! [`rgmin::fgmres`].

use crate::error::{PreconditionerRefusal, SiError, SpdRefusal};
use crate::linalg::{self, SpdFactor};

/// One Hessian sample at a normalized path coordinate in `[0, 1]`.
pub struct HessianSample<'a> {
    /// Normalized path coordinate.
    pub node: f64,
    /// Symmetric row-major Cartesian Hessian.
    pub hessian: &'a [f64],
}

/// A factored node-interpolated Hessian plus open half-orbit kinetic block.
///
/// The matrix is assembled once in bead-major order. Hessian samples are
/// linearly interpolated between the supplied nodes. Nodes include both
/// endpoints of the cold orbit's cosine half-path, so the kinetic term is an
/// open nearest-neighbour Laplacian rather than a periodic spring joining the
/// two distinct endpoints.
///
/// Before adding the positive-semidefinite kinetic term, each interpolated
/// Hessian block is diagonalized and receives the smallest diagonal shift that
/// raises its least eigenvalue to `sqrt(f64::EPSILON)` times the largest
/// sampled spectral radius. The shift is derived from the supplied Hessians.
/// The applied operator remains the caller's operator; this modification only
/// makes its preconditioner safely factorizable.
pub struct NodeHessianPreconditioner {
    dimension: usize,
    factor: SpdFactor,
}

impl NodeHessianPreconditioner {
    /// Assemble and factor the preconditioner.
    ///
    /// Samples must be strictly ordered, include `0` and `1`, and have
    /// `d * d` entries. At least two beads are required because one bead
    /// cannot represent both distinct half-orbit endpoints. Any non-finite
    /// input or unsafe factorization is a typed refusal.
    pub fn new(
        beads: usize,
        masses: &[f64],
        kinetic_scale: f64,
        samples: &[HessianSample<'_>],
    ) -> Result<Self, SiError> {
        let d = masses.len();
        let Some(dimension) = beads.checked_mul(d) else {
            return Err(SiError::preconditioner(PreconditionerRefusal::Dimension));
        };
        let Some(cells) = dimension.checked_mul(dimension) else {
            return Err(SiError::preconditioner(PreconditionerRefusal::Dimension));
        };
        let Some(hessian_cells) = d.checked_mul(d) else {
            return Err(SiError::preconditioner(PreconditionerRefusal::Dimension));
        };
        if beads < 2
            || d == 0
            || samples.len() < 2
            || samples[0].node != 0.0
            || samples[samples.len() - 1].node != 1.0
        {
            return Err(SiError::preconditioner(PreconditionerRefusal::Dimension));
        }
        if !kinetic_scale.is_finite() || masses.iter().any(|mass| !mass.is_finite()) {
            return Err(SiError::preconditioner(PreconditionerRefusal::NonFinite));
        }
        if kinetic_scale < 0.0 {
            return Err(SiError::preconditioner(
                PreconditionerRefusal::NegativeKineticScale,
            ));
        }
        if masses.iter().any(|mass| *mass <= 0.0) {
            return Err(SiError::preconditioner(
                PreconditionerRefusal::NonPositiveMass,
            ));
        }
        for (index, sample) in samples.iter().enumerate() {
            if sample.hessian.len() != hessian_cells {
                return Err(SiError::preconditioner(
                    PreconditionerRefusal::HessianDimension,
                ));
            }
            if !sample.node.is_finite() || sample.hessian.iter().any(|value| !value.is_finite()) {
                return Err(SiError::preconditioner(PreconditionerRefusal::NonFinite));
            }
            if index > 0 && sample.node <= samples[index - 1].node {
                return Err(SiError::preconditioner(PreconditionerRefusal::Dimension));
            }
        }
        let mut blocks = vec![0.0; beads * hessian_cells];
        let mut least_eigenvalues = Vec::with_capacity(beads);
        let mut spectral_radius = 0.0;
        for bead in 0..beads {
            let coordinate = bead as f64 / (beads - 1) as f64;
            let mut upper = 1;
            while samples[upper].node < coordinate {
                upper += 1;
            }
            let lower = upper - 1;
            let span = samples[upper].node - samples[lower].node;
            let fraction = (coordinate - samples[lower].node) / span;
            for row in 0..d {
                for column in 0..d {
                    let lower_value = 0.5
                        * (samples[lower].hessian[row * d + column]
                            + samples[lower].hessian[column * d + row]);
                    let upper_value = 0.5
                        * (samples[upper].hessian[row * d + column]
                            + samples[upper].hessian[column * d + row]);
                    blocks[bead * hessian_cells + row * d + column] =
                        (1.0 - fraction) * lower_value + fraction * upper_value;
                }
            }
            let block = &blocks[bead * hessian_cells..(bead + 1) * hessian_cells];
            let eigenvalues = linalg::eigvalsh_values(block, d)?;
            let Some(least) = eigenvalues.first().copied() else {
                return Err(SiError::preconditioner(PreconditionerRefusal::Dimension));
            };
            least_eigenvalues.push(least);
            for eigenvalue in eigenvalues {
                let magnitude = eigenvalue.abs();
                if spectral_radius < magnitude {
                    spectral_radius = magnitude;
                }
            }
        }
        if !spectral_radius.is_finite() || spectral_radius == 0.0 {
            return Err(SiError::preconditioner(
                PreconditionerRefusal::NotPositiveDefinite,
            ));
        }
        let lower_bound = f64::EPSILON.sqrt() * spectral_radius;
        let mut matrix = vec![0.0; cells];
        for bead in 0..beads {
            let block = &mut blocks[bead * hessian_cells..(bead + 1) * hessian_cells];
            if least_eigenvalues[bead] < lower_bound {
                let shift = lower_bound - least_eigenvalues[bead];
                for coordinate in 0..d {
                    block[coordinate * d + coordinate] += shift;
                }
            }
            for row in 0..d {
                for column in 0..d {
                    matrix[(bead * d + row) * dimension + bead * d + column] =
                        block[row * d + column];
                }
            }
        }
        for bead in 0..(beads - 1) {
            let next = bead + 1;
            for (coordinate, mass) in masses.iter().enumerate() {
                let spring = kinetic_scale * mass;
                let left = bead * d + coordinate;
                let right = next * d + coordinate;
                matrix[left * dimension + left] += spring;
                matrix[right * dimension + right] += spring;
                matrix[left * dimension + right] -= spring;
                matrix[right * dimension + left] -= spring;
            }
        }
        if matrix.iter().any(|value| !value.is_finite()) {
            return Err(SiError::preconditioner(PreconditionerRefusal::NonFinite));
        }
        let factor = linalg::factor_spd(&matrix, dimension).map_err(|error| match error {
            SpdRefusal::NotPositiveDefinite { .. } => {
                SiError::preconditioner(PreconditionerRefusal::NotPositiveDefinite)
            }
            other => SiError::Spd(other),
        })?;
        Ok(Self { dimension, factor })
    }

    /// Number of scalar entries accepted by [`Self::apply`].
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Apply the factored inverse.
    ///
    /// The triangular solve overwrites `output`. `input` and `output` do not
    /// overlap. Nothing is allocated.
    pub fn apply(&self, input: &[f64], output: &mut [f64]) -> Result<(), SiError> {
        if input.len() != self.dimension || output.len() != self.dimension {
            return Err(SiError::preconditioner(PreconditionerRefusal::Dimension));
        }
        if input.iter().any(|value| !value.is_finite()) {
            return Err(SiError::preconditioner(PreconditionerRefusal::NonFinite));
        }
        linalg::solve_spd_into(&self.factor, input, output).map_err(SiError::Spd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_and_kinetic_factor_once_and_solve() -> Result<(), SiError> {
        let first = [2.0, 0.0, 0.0, 4.0];
        let middle = [3.0, 0.0, 0.0, 5.0];
        let last = [4.0, 0.0, 0.0, 6.0];
        let samples = [
            HessianSample {
                node: 0.0,
                hessian: &first,
            },
            HessianSample {
                node: 0.5,
                hessian: &middle,
            },
            HessianSample {
                node: 1.0,
                hessian: &last,
            },
        ];
        let preconditioner = NodeHessianPreconditioner::new(3, &[1.0, 2.0], 7.0, &samples)?;
        let input = vec![1.0; preconditioner.dimension()];
        let mut output = vec![9.0; input.len()];
        preconditioner.apply(&input, &mut output)?;
        // Bead-major inverse of diag(2,4), diag(3,5), diag(4,6) plus open
        // springs 7 and 14. The two coordinates decouple.
        let exact = [
            264.0 / 703.0,
            235.0 / 1108.0,
            239.0 / 703.0,
            223.0 / 1108.0,
            216.0 / 703.0,
            423.0 / 2216.0,
        ];
        for (got, want) in output.iter().zip(exact) {
            let gap = (got - want).abs();
            let bound = 4.0 * f64::EPSILON * want.abs();
            assert!(
                gap <= bound,
                "{got:.17e} against {want:.17e}, gap {gap:.3e}, bound {bound:.3e}"
            );
        }
        let mut again = vec![f64::NAN; input.len()];
        preconditioner.apply(&input, &mut again)?;
        assert_eq!(output, again);
        Ok(())
    }

    #[test]
    fn diagonal_blocks_invert_bit_for_bit() -> Result<(), SiError> {
        let hessian = [4.0];
        let samples = [
            HessianSample {
                node: 0.0,
                hessian: &hessian,
            },
            HessianSample {
                node: 1.0,
                hessian: &hessian,
            },
        ];
        let preconditioner = NodeHessianPreconditioner::new(2, &[1.0], 0.0, &samples)?;
        let mut output = [f64::NAN; 2];
        preconditioner.apply(&[1.0, 1.0], &mut output)?;
        assert_eq!(output, [0.25, 0.25]);
        let mut refused = [7.0, 8.0];
        assert!(matches!(
            preconditioner.apply(&[f64::NAN, 0.0], &mut refused),
            Err(SiError::Preconditioner(PreconditionerRefusal::NonFinite))
        ));
        assert_eq!(refused, [7.0, 8.0]);
        Ok(())
    }

    #[test]
    fn nan_is_typed_and_indefinite_samples_are_modified_to_spd() -> Result<(), SiError> {
        let nan = [f64::NAN];
        let samples = [
            HessianSample {
                node: 0.0,
                hessian: &nan,
            },
            HessianSample {
                node: 1.0,
                hessian: &nan,
            },
        ];
        assert!(matches!(
            NodeHessianPreconditioner::new(2, &[1.0], 1.0, &samples),
            Err(SiError::Preconditioner(PreconditionerRefusal::NonFinite))
        ));

        let negative = [-1.0];
        let samples = [
            HessianSample {
                node: 0.0,
                hessian: &negative,
            },
            HessianSample {
                node: 1.0,
                hessian: &negative,
            },
        ];
        let modified = NodeHessianPreconditioner::new(2, &[1.0], 1.0, &samples)?;
        let mut output = [9.0, 9.0];
        modified.apply(&[1.0, -1.0], &mut output)?;
        // The shift lifts -1 to sqrt(eps). The open spring then puts the
        // antisymmetric mode at 2 + sqrt(eps).
        let scale = 1.0 / (2.0 + f64::EPSILON.sqrt());
        let gap0 = (output[0] - scale).abs();
        let gap1 = (output[1] + scale).abs();
        let bound = f64::EPSILON.sqrt() * scale / 2.0;
        assert!(
            gap0 <= bound && gap1 <= bound,
            "shifted inverse {output:?} against ±{scale:.17e}, gaps {gap0:.3e} {gap1:.3e}, bound {bound:.3e}"
        );
        Ok(())
    }

    #[test]
    fn malformed_hessians_and_non_positive_masses_are_distinct_refusals() {
        let wrong_length = [1.0, 2.0];
        let samples = [
            HessianSample {
                node: 0.0,
                hessian: &wrong_length,
            },
            HessianSample {
                node: 1.0,
                hessian: &wrong_length,
            },
        ];
        assert!(matches!(
            NodeHessianPreconditioner::new(2, &[1.0], 1.0, &samples),
            Err(SiError::Preconditioner(
                PreconditionerRefusal::HessianDimension
            ))
        ));

        let hessian = [1.0];
        let samples = [
            HessianSample {
                node: 0.0,
                hessian: &hessian,
            },
            HessianSample {
                node: 1.0,
                hessian: &hessian,
            },
        ];
        assert!(matches!(
            NodeHessianPreconditioner::new(2, &[-1.0], 1.0, &samples),
            Err(SiError::Preconditioner(
                PreconditionerRefusal::NonPositiveMass
            ))
        ));
        assert!(matches!(
            NodeHessianPreconditioner::new(1, &[1.0], 1.0, &samples),
            Err(SiError::Preconditioner(PreconditionerRefusal::Dimension))
        ));
        assert!(matches!(
            NodeHessianPreconditioner::new(2, &[1.0], -1.0, &samples),
            Err(SiError::Preconditioner(
                PreconditionerRefusal::NegativeKineticScale
            ))
        ));
    }

    /// Right-preconditioned flexible GMRES from rgmin. The node-Hessian factor
    /// and the identity preconditioner each take a fixed product count on this
    /// diagonal operator.
    #[test]
    fn node_hessians_pin_the_stiff_fgmres_product_counts() -> Result<(), SiError> {
        let hessian = [1.0, 0.0, 0.0, 1000.0];
        let samples = [
            HessianSample {
                node: 0.0,
                hessian: &hessian,
            },
            HessianSample {
                node: 1.0,
                hessian: &hessian,
            },
        ];
        let preconditioner = NodeHessianPreconditioner::new(2, &[1.0, 1.0], 0.0, &samples)?;
        fn stiff(v: ndarray::ArrayView1<f64>) -> Result<ndarray::Array1<f64>, SiError> {
            let mut out = v.to_owned();
            out[1] *= 1000.0;
            out[3] *= 1000.0;
            Ok(out)
        }
        let mut config = rgmin::Fgmres::default();
        config.rtol = 1e-12;
        config.restart = 4;
        config.max_products = 40;
        let rhs = ndarray::Array1::from(vec![1.0; 4]);
        let plain = rgmin::fgmres(
            stiff,
            |v: ndarray::ArrayView1<f64>| Ok(v.to_owned()),
            rhs.view(),
            None,
            &config,
            |_| {},
        )?;
        let reduced = rgmin::fgmres(
            stiff,
            |v: ndarray::ArrayView1<f64>| {
                let input: Vec<f64> = v.iter().copied().collect();
                let mut output = vec![0.0; input.len()];
                preconditioner.apply(&input, &mut output)?;
                Ok(ndarray::Array1::from(output))
            },
            rhs.view(),
            None,
            &config,
            |_| {},
        )?;
        assert_eq!(plain.status, rgmin::FgmresStatus::Converged);
        assert_eq!(reduced.status, rgmin::FgmresStatus::Converged);
        assert_eq!(reduced.products, 2);
        assert_eq!(plain.products, 3);
        Ok(())
    }
}
