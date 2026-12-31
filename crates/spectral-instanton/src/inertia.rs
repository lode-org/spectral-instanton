//! Finite-Galerkin inertia from an enclosed Rayleigh matrix.
//!
//! The product callback encloses every component of `A q`, and interval
//! arithmetic encloses the Rayleigh matrix. The norm of that enclosure goes to
//! [`certify_shifted_ldlt_inertia`] of rgmin, which counts the signs of two
//! factorizations shifted by more than every error. Sylvester's law transfers
//! the counts through the verified nonsingular basis.

use maryada::{EnclosureOps, Interval, IntervalOps};
use rgmin::newton::{certify_shifted_ldlt_inertia, ShiftedLdlRefusal};

use crate::error::{InertiaStage, MorseIndexRefusal, SiError};
use crate::pes::EnclosedProduct;

#[derive(Debug, Clone, PartialEq)]
pub enum InertiaFailure {
    EmptyBasis,
    BasisCount {
        expected: usize,
        actual: usize,
    },
    BasisDimension {
        vector: usize,
        expected: usize,
        actual: usize,
    },
    NonFiniteBasis {
        vector: usize,
        component: usize,
    },
    SingularBasis {
        defect: f64,
    },
    ProductDimension {
        product: usize,
        expected: usize,
        actual: usize,
    },
    NonFiniteProduct {
        product: usize,
        component: usize,
    },
    InconsistentSymmetry {
        row: usize,
        column: usize,
    },
    NonFiniteArithmetic {
        stage: InertiaStage,
    },
    Unresolved {
        certified_negative: usize,
        certified_positive: usize,
        unresolved: usize,
        radius: f64,
        dimension: usize,
    },
}

impl From<InertiaFailure> for MorseIndexRefusal {
    fn from(failure: InertiaFailure) -> Self {
        match failure {
            InertiaFailure::EmptyBasis => Self::EmptyBasis,
            InertiaFailure::BasisCount { expected, actual } => {
                Self::BasisCount { expected, actual }
            }
            InertiaFailure::BasisDimension {
                vector,
                expected,
                actual,
            } => Self::BasisDimension {
                vector,
                expected,
                actual,
            },
            InertiaFailure::NonFiniteBasis { vector, component } => {
                Self::NonFiniteBasis { vector, component }
            }
            InertiaFailure::SingularBasis { defect } => Self::SingularBasis { defect },
            InertiaFailure::ProductDimension {
                product,
                expected,
                actual,
            } => Self::ProductDimension {
                product,
                expected,
                actual,
            },
            InertiaFailure::NonFiniteProduct { product, component } => {
                Self::NonFiniteProduct { product, component }
            }
            InertiaFailure::InconsistentSymmetry { row, column } => {
                Self::InconsistentSymmetry { row, column }
            }
            InertiaFailure::NonFiniteArithmetic { stage } => Self::NonFiniteArithmetic { stage },
            InertiaFailure::Unresolved {
                certified_negative,
                certified_positive,
                unresolved,
                radius,
                dimension,
            } => Self::Unresolved {
                certified_negative,
                certified_positive,
                unresolved,
                radius,
                dimension,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InertiaCertificate {
    pub negative: usize,
    pub positive: usize,
    /// Shift that the counts of signs withstand in both directions.
    pub radius: f64,
    pub dimension: usize,
}

fn fail<T>(failure: InertiaFailure) -> Result<T, SiError> {
    Err(SiError::morse_index(failure.into()))
}

fn finite_interval(value: Interval) -> bool {
    !value.is_empty() && value.inf().is_finite() && value.sup().is_finite()
}

fn interval_frobenius(values: &[Interval], stage: InertiaStage) -> Result<f64, SiError> {
    let mut sum = Interval::ZERO;
    for value in values {
        if !finite_interval(*value) {
            return fail(InertiaFailure::NonFiniteArithmetic { stage });
        }
        sum += *value * *value;
        if !finite_interval(sum) {
            return fail(InertiaFailure::NonFiniteArithmetic { stage });
        }
    }
    let norm = sum.sqrt().sup();
    if !norm.is_finite() {
        return fail(InertiaFailure::NonFiniteArithmetic { stage });
    }
    Ok(norm)
}

fn gram_defect_from_basis(basis: &[Vec<f64>], dimension: usize) -> Result<f64, SiError> {
    let mut defect = Vec::with_capacity(dimension * dimension);
    for left in 0..dimension {
        for right in 0..dimension {
            let mut dot = Interval::ZERO;
            for component in 0..dimension {
                let a = basis[left][component];
                let b = basis[right][component];
                if a != 0.0 && b != 0.0 {
                    dot += Interval::new(a, a) * Interval::new(b, b);
                }
            }
            if left == right {
                dot -= Interval::ONE;
            }
            defect.push(dot);
        }
    }
    interval_frobenius(&defect, InertiaStage::BasisGram)
}

fn is_canonical_basis(basis: &[Vec<f64>]) -> bool {
    for (row, values) in basis.iter().enumerate() {
        for (column, value) in values.iter().enumerate() {
            let expected = if row == column { 1.0 } else { 0.0 };
            if *value != expected {
                return false;
            }
        }
    }
    true
}

/// Certify the inertia of a symmetric operator on a complete finite basis.
///
/// `apply(j, q_j)` must enclose the exact-real product `A q_j`. A result is
/// returned only when the sign of every eigenvalue is certain.
pub fn rayleigh_jacobi_weyl_inertia<F>(
    ambient: usize,
    basis: &[Vec<f64>],
    mut apply: F,
) -> Result<InertiaCertificate, SiError>
where
    F: FnMut(usize, &[f64]) -> Result<EnclosedProduct, SiError>,
{
    if ambient == 0 {
        return fail(InertiaFailure::EmptyBasis);
    }
    if basis.len() != ambient {
        return fail(InertiaFailure::BasisCount {
            expected: ambient,
            actual: basis.len(),
        });
    }
    for (vector, values) in basis.iter().enumerate() {
        if values.len() != ambient {
            return fail(InertiaFailure::BasisDimension {
                vector,
                expected: ambient,
                actual: values.len(),
            });
        }
        for (component, value) in values.iter().enumerate() {
            if !value.is_finite() {
                return fail(InertiaFailure::NonFiniteBasis { vector, component });
            }
        }
    }
    let canonical_basis = is_canonical_basis(basis);
    let basis_defect = if canonical_basis {
        0.0
    } else {
        gram_defect_from_basis(basis, ambient)?
    };
    if !basis_defect.is_finite() || basis_defect >= 1.0 {
        return fail(InertiaFailure::SingularBasis {
            defect: basis_defect,
        });
    }

    let mut products = Vec::with_capacity(ambient);
    for (index, vector) in basis.iter().enumerate() {
        let product = apply(index, vector)?;
        if product.value.len() != ambient || product.enclosure.len() != ambient {
            let actual = if product.value.len() != ambient {
                product.value.len()
            } else {
                product.enclosure.len()
            };
            return fail(InertiaFailure::ProductDimension {
                product: index,
                expected: ambient,
                actual,
            });
        }
        for component in 0..ambient {
            let interval = product.enclosure[component];
            if !product.value[component].is_finite()
                || !finite_interval(interval)
                || !interval.contains(product.value[component])
            {
                return fail(InertiaFailure::NonFiniteProduct {
                    product: index,
                    component,
                });
            }
        }
        products.push(product);
    }

    let mut rayleigh = vec![Interval::ZERO; ambient * ambient];
    if canonical_basis {
        for row in 0..ambient {
            for column in 0..ambient {
                rayleigh[row * ambient + column] = products[column].enclosure[row];
            }
        }
    } else {
        for row in 0..ambient {
            for column in 0..ambient {
                let mut value = Interval::ZERO;
                for component in 0..ambient {
                    let coefficient = basis[row][component];
                    if coefficient != 0.0 {
                        value += Interval::new(coefficient, coefficient)
                            * products[column].enclosure[component];
                    }
                }
                if !finite_interval(value) {
                    return fail(InertiaFailure::NonFiniteArithmetic {
                        stage: InertiaStage::RayleighAssembly,
                    });
                }
                rayleigh[row * ambient + column] = value;
            }
        }
    }

    let mut center = vec![0.0; ambient * ambient];
    let mut uncertainty = vec![Interval::ZERO; ambient * ambient];
    for row in 0..ambient {
        for column in row..ambient {
            let shared =
                rayleigh[row * ambient + column].intersection(rayleigh[column * ambient + row]);
            if shared.is_empty() || !finite_interval(shared) {
                return fail(InertiaFailure::InconsistentSymmetry { row, column });
            }
            let midpoint = shared.mid();
            if !midpoint.is_finite() {
                return fail(InertiaFailure::NonFiniteArithmetic {
                    stage: InertiaStage::RayleighAssembly,
                });
            }
            let delta = shared - Interval::new(midpoint, midpoint);
            center[row * ambient + column] = midpoint;
            center[column * ambient + row] = midpoint;
            uncertainty[row * ambient + column] = delta;
            uncertainty[column * ambient + row] = delta;
        }
    }
    let matrix_radius = interval_frobenius(&uncertainty, InertiaStage::RayleighAssembly)?;

    match certify_shifted_ldlt_inertia(&center, ambient, 0.0, matrix_radius) {
        Ok(certificate) => Ok(InertiaCertificate {
            negative: certificate.negative,
            positive: certificate.positive,
            radius: certificate.shift_applied,
            dimension: ambient,
        }),
        Err(ShiftedLdlRefusal::UnresolvedInertia {
            certified_negative,
            certified_positive,
            unresolved,
            shift_applied,
            ..
        }) => fail(InertiaFailure::Unresolved {
            certified_negative,
            certified_positive,
            unresolved,
            radius: shift_applied,
            dimension: ambient,
        }),
        Err(ShiftedLdlRefusal::AmbiguousPivot { shift_applied, .. }) => {
            fail(InertiaFailure::Unresolved {
                certified_negative: 0,
                certified_positive: 0,
                unresolved: ambient,
                radius: shift_applied,
                dimension: ambient,
            })
        }
        Err(_) => fail(InertiaFailure::NonFiniteArithmetic {
            stage: InertiaStage::Radius,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact_columns(matrix: &[f64], dimension: usize) -> Vec<EnclosedProduct> {
        let mut columns = Vec::with_capacity(dimension);
        for column in 0..dimension {
            let mut value = Vec::with_capacity(dimension);
            let mut enclosure = Vec::with_capacity(dimension);
            for row in 0..dimension {
                let entry = matrix[row * dimension + column];
                value.push(entry);
                enclosure.push(Interval::new(entry, entry));
            }
            columns.push(EnclosedProduct { value, enclosure });
        }
        columns
    }

    fn identity(dimension: usize) -> Vec<Vec<f64>> {
        let mut basis = vec![vec![0.0; dimension]; dimension];
        for (index, row) in basis.iter_mut().enumerate() {
            row[index] = 1.0;
        }
        basis
    }

    fn certify_exact(matrix: &[f64], dimension: usize) -> Result<InertiaCertificate, SiError> {
        let columns = exact_columns(matrix, dimension);
        rayleigh_jacobi_weyl_inertia(dimension, &identity(dimension), |column, _| {
            Ok(columns[column].clone())
        })
    }

    #[test]
    fn whole_space_finds_the_barrier_spike() -> Result<(), SiError> {
        let mut matrix = vec![0.0; 16];
        for (index, diagonal) in [-4.0, 1.0, 2.0, -2.0].iter().enumerate() {
            matrix[index * 4 + index] = *diagonal;
        }
        let certificate = certify_exact(&matrix, 4)?;
        assert_eq!(certificate.negative, 2);
        Ok(())
    }

    #[test]
    fn a_minus_ten_with_eight_modes_has_index_three() -> Result<(), SiError> {
        let mut matrix = vec![0.0; 64];
        for mode in 1..=8 {
            matrix[(mode - 1) * 8 + mode - 1] = (mode * mode) as f64 - 10.0;
        }
        let certificate = certify_exact(&matrix, 8)?;
        assert_eq!(certificate.negative, 3);
        Ok(())
    }

    #[test]
    fn injected_second_negative_survives_f32_products() -> Result<(), SiError> {
        let matrix = [
            -3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, -0.125,
        ];
        let mut columns = Vec::new();
        for column in 0..4 {
            let mut value = Vec::new();
            let mut enclosure = Vec::new();
            for row in 0..4 {
                let exact = matrix[row * 4 + column];
                let rounded = (exact as f32) as f64;
                let interval = if exact < rounded {
                    Interval::new(exact, rounded)
                } else {
                    Interval::new(rounded, exact)
                };
                value.push(rounded);
                enclosure.push(interval);
            }
            columns.push(EnclosedProduct { value, enclosure });
        }
        let certificate =
            rayleigh_jacobi_weyl_inertia(4, &identity(4), |column, _| Ok(columns[column].clone()))?;
        assert_eq!(certificate.negative, 2);
        Ok(())
    }

    #[test]
    fn nonfinite_basis_maps_to_its_typed_variant() -> Result<(), SiError> {
        let result = rayleigh_jacobi_weyl_inertia(1, &[vec![f64::NAN]], |_, _| {
            Ok(EnclosedProduct {
                value: vec![1.0],
                enclosure: vec![Interval::ONE],
            })
        });
        match result {
            Err(SiError::MorseIndex(MorseIndexRefusal::NonFiniteBasis {
                vector: 0,
                component: 0,
            })) => Ok(()),
            Err(error) => Err(error),
            Ok(_) => Err(SiError::runtime(
                "non-finite basis returned an inertia certificate",
            )),
        }
    }
}
