//! Rigid translation and rotation symmetry of a free Cartesian molecule.
//!
//! An anchored surface has neither symmetry. A free molecule declares its
//! spatial dimension. The translation count is that dimension. The rotation
//! count is `dim so(d) - dim so(d - k)`, where `k` is the rank of the
//! centred coordinate Gram matrix, so a line in three dimensions has two
//! rotations. A periodic cell keeps the translations and has no rotation.
//! A coincident geometry of two or more atoms, in a dimension that has a
//! rotation, is refused with [`SiError::Degenerate`]. One atom is centred
//! on itself: the translation count is the declared dimension and there is
//! no rotation.

use crate::error::SiError;
use crate::linalg;

/// Translation and rotation symmetry of one geometry.
///
/// Both counts are zero for an anchored surface.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RigidSymmetry {
    pub translations: usize,
    pub rotations: usize,
}

impl RigidSymmetry {
    pub const ANCHORED: Self = Self {
        translations: 0,
        rotations: 0,
    };

    pub fn rigid_modes(self) -> usize {
        self.translations + self.rotations
    }
}

/// Translation count and inertia rank of a free molecule in `spatial_dimension`.
///
/// The coordinate layout must be one block of `spatial_dimension` per atom,
/// with one finite positive mass repeated across the block. The translation
/// count is that dimension. The rotation count is the inertia rank. One atom
/// has that translation count and no rotation. Two or more atoms at one
/// point, in a dimension with a rotation, are [`SiError::Degenerate`].
pub fn cartesian_rigid_symmetry(
    x: &[f64],
    masses: &[f64],
    spatial_dimension: usize,
) -> Result<RigidSymmetry, SiError> {
    derive_rigid_counts(x, masses, spatial_dimension)
}

fn so_dimension(n: usize) -> Result<usize, SiError> {
    if n < 2 {
        return Ok(0);
    }
    n.checked_mul(n - 1)
        .map(|value| value / 2)
        .ok_or_else(|| SiError::runtime("the rotation count overflowed"))
}

fn rotation_count(dimension: usize, span: usize) -> Result<usize, SiError> {
    let ambient = so_dimension(dimension)?;
    let complement = dimension
        .checked_sub(span)
        .ok_or_else(|| SiError::runtime("the coordinate span exceeds the declared dimension"))?;
    let fixed = so_dimension(complement)?;
    ambient
        .checked_sub(fixed)
        .ok_or_else(|| SiError::runtime("the rotation count underflowed"))
}

/// Rank of a centred Gram spectrum.
///
/// A non-finite eigenvalue has no certificate. A negative eigenvalue outside
/// the rounding bar is not a span direction. An eigenvalue equal to the bar
/// is not above it.
fn span_rank(values: &[f64], bar: f64) -> Result<usize, SiError> {
    let mut span = 0usize;
    for value in values {
        if !value.is_finite() {
            return Err(SiError::runtime(
                "the coordinate span does not have a finite certificate",
            ));
        }
        if *value > bar {
            span += 1;
        } else if value.abs() > bar {
            return Err(SiError::runtime(
                "the coordinate gram does not certify a span",
            ));
        }
    }
    Ok(span)
}

/// Translation count and inertia rank for any declared dimension.
///
/// Translations are the declared dimension once the coordinates are one
/// block of it per atom. Rotations are `dim so(d) - dim so(d - k)`, where
/// `k` is the rank of the centred coordinate Gram matrix. One atom has no
/// rotation. A certified span of zero for two or more atoms, in a dimension
/// with a nontrivial rotation group, is coincident and is refused. A span
/// of one is linear: three dimensions then have two rotations, and there
/// [`crate::spectral::molecule_is_linear`] says whether the span is one. The
/// centred spectrum of any other dimension is ranked on
/// [`crate::spectral::moment_floor`], which is first order in epsilon.
fn derive_rigid_counts(
    x: &[f64],
    masses: &[f64],
    spatial_dimension: usize,
) -> Result<RigidSymmetry, SiError> {
    if spatial_dimension == 0 {
        return Err(SiError::value(
            "a free molecule declares a positive spatial dimension",
        ));
    }
    if x.len() != masses.len() || x.is_empty() || x.len() % spatial_dimension != 0 {
        return Err(SiError::value(
            "a free molecule needs one coordinate block per atom",
        ));
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err(SiError::value(
            "a free molecule needs finite Cartesian coordinates",
        ));
    }
    let atoms = x.len() / spatial_dimension;
    let mut total = 0.0;
    let mut com = vec![0.0; spatial_dimension];
    for atom in 0..atoms {
        let mass = masses[spatial_dimension * atom];
        if !mass.is_finite() || !(mass > 0.0) {
            return Err(SiError::value(
                "a free molecule needs one finite positive mass per atom",
            ));
        }
        for axis in 1..spatial_dimension {
            if masses[spatial_dimension * atom + axis] != mass {
                return Err(SiError::value(
                    "a free molecule needs one finite positive mass per atom",
                ));
            }
        }
        total += mass;
        for axis in 0..spatial_dimension {
            let weighted = mass * x[spatial_dimension * atom + axis];
            if !weighted.is_finite() {
                return Err(SiError::value(
                    "a free molecule needs a finite centre of mass",
                ));
            }
            com[axis] += weighted;
        }
    }
    // A positive mass can overflow the sum. `+inf > 0` is true, and dividing
    // the centre by that sum collapses it to the origin, so the Gram is the
    // uncentered one.
    if !(total.is_finite() && total > 0.0) {
        return Err(SiError::value(
            "a free molecule needs a finite positive total mass",
        ));
    }
    for slot in &mut com {
        if !slot.is_finite() {
            return Err(SiError::value(
                "a free molecule needs a finite centre of mass",
            ));
        }
        *slot /= total;
        if !slot.is_finite() {
            return Err(SiError::value(
                "a free molecule needs a finite centre of mass",
            ));
        }
    }
    // One atom is centred on itself, so the Gram span is zero. That is the
    // translation frame, not a coincident geometry.
    if atoms == 1 {
        return Ok(RigidSymmetry {
            translations: spatial_dimension,
            rotations: 0,
        });
    }
    let mut gram = vec![0.0; spatial_dimension * spatial_dimension];
    let mut laboratory = 0.0;
    let mut radius = 0.0;
    for atom in 0..atoms {
        let mass = masses[spatial_dimension * atom];
        let mut centred = vec![0.0; spatial_dimension];
        for axis in 0..spatial_dimension {
            let coordinate = x[spatial_dimension * atom + axis];
            let magnitude = coordinate.abs();
            if magnitude > laboratory {
                laboratory = magnitude;
            }
            centred[axis] = coordinate - com[axis];
            let centred_magnitude = centred[axis].abs();
            if centred_magnitude > radius {
                radius = centred_magnitude;
            }
        }
        for row in 0..spatial_dimension {
            for column in 0..spatial_dimension {
                gram[row * spatial_dimension + column] += mass * centred[row] * centred[column];
            }
        }
    }
    let (values, _) = linalg::eigh(&gram, spatial_dimension)?;
    // Centre first. The shared floor is the centred spectrum's rounding plus
    // the centring error laboratory/radius, first order in epsilon. Scaling
    // the laboratory second moment by epsilon and then by rounding gamma,
    // which is already O(operations · epsilon), is second order and counts a
    // far transverse kink as a third direction.
    let bar = crate::spectral::moment_floor(&values, laboratory, radius)?;
    if !bar.is_finite() || bar < 0.0 {
        return Err(SiError::runtime(
            "the coordinate span does not have a finite certificate",
        ));
    }
    let span = span_rank(&values, bar)?;
    if span == 0 && so_dimension(spatial_dimension)? > 0 {
        return Err(SiError::degenerate());
    }
    let span = match spatial_dimension {
        3 if crate::spectral::molecule_is_linear(x, masses)? => 1,
        3 => span.max(2),
        _ => span,
    };
    Ok(RigidSymmetry {
        translations: spatial_dimension,
        rotations: rotation_count(spatial_dimension, span)?,
    })
}

/// Translations of a periodic cell, and no free rotation.
///
/// The cell frame fixes the orientation, so the inertia rank does not add
/// rotations. The translation count is the declared spatial dimension.
pub fn periodic_rigid_symmetry(
    x: &[f64],
    masses: &[f64],
    spatial_dimension: usize,
) -> Result<RigidSymmetry, SiError> {
    if spatial_dimension == 0 {
        return Err(SiError::value(
            "a periodic cell declares a positive spatial dimension",
        ));
    }
    if x.len() != masses.len() || x.is_empty() || x.len() % spatial_dimension != 0 {
        return Err(SiError::value(
            "a periodic cell needs one coordinate block per atom",
        ));
    }
    if x.iter().any(|value| !value.is_finite()) {
        return Err(SiError::value(
            "a periodic cell needs finite Cartesian coordinates",
        ));
    }
    let atoms = x.len() / spatial_dimension;
    for atom in 0..atoms {
        let mass = masses[spatial_dimension * atom];
        if !mass.is_finite() || !(mass > 0.0) {
            return Err(SiError::value(
                "a periodic cell needs one finite positive mass per atom",
            ));
        }
        for axis in 1..spatial_dimension {
            if masses[spatial_dimension * atom + axis] != mass {
                return Err(SiError::value(
                    "a periodic cell needs one finite positive mass per atom",
                ));
            }
        }
    }
    Ok(RigidSymmetry {
        translations: spatial_dimension,
        rotations: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runtime(err: SiError) -> String {
        match err {
            SiError::Runtime(message) => message,
            other => panic!("expected a runtime refusal, got {other}"),
        }
    }

    #[test]
    fn a_non_finite_eigenvalue_is_not_a_span() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let message = runtime(span_rank(&[value, 4.0], 1.0).expect_err("non-finite"));
            assert!(
                message.contains("finite certificate"),
                "{value} was accepted: {message}"
            );
        }
    }

    #[test]
    fn a_negative_eigenvalue_is_not_counted_as_span() {
        let message = runtime(span_rank(&[-2.0, 0.5], 1.0).expect_err("negative"));
        assert!(
            message.contains("does not certify a span"),
            "a negative eigenvalue was counted: {message}"
        );
        let inside = span_rank(&[-1.0e-18, 2.0], 1.0e-12).expect("inside the bar");
        assert_eq!(
            inside, 1,
            "a negative inside the bar is not a span direction"
        );
    }

    #[test]
    fn an_eigenvalue_equal_to_the_threshold_is_not_span() {
        let span = span_rank(&[1.0, 0.0], 1.0).expect("threshold");
        assert_eq!(span, 0, "the threshold itself is not a certified span");
        let above = span_rank(&[1.0 + f64::EPSILON, 0.0], 1.0).expect("above");
        assert_eq!(above, 1);
    }

    #[test]
    fn an_overflowing_mass_sum_is_refused() {
        let x = [1e-80, 1e-80, 0.0, 0.0, 1e-80, -1e-80, 0.0, 0.0];
        let masses = [1e308; 8];
        let err = cartesian_rigid_symmetry(&x, &masses, 4)
            .expect_err("two masses of 1e308 overflow the total");
        let SiError::Value(message) = err else {
            panic!("expected a value refusal, got {err}");
        };
        assert_eq!(
            message,
            "a free molecule needs a finite positive total mass"
        );
    }

    #[test]
    fn a_non_finite_coordinate_is_refused() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut x = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
            x[3] = value;
            let err =
                cartesian_rigid_symmetry(&x, &[1.0; 6], 3).expect_err("non-finite coordinate");
            let SiError::Value(message) = err else {
                panic!("expected a value refusal, got {err}");
            };
            assert!(
                message.contains("finite Cartesian coordinates"),
                "{value} was not refused as a coordinate: {message}"
            );
        }
    }

    #[test]
    fn coincident_atoms_at_the_origin_are_degenerate() {
        for dimension in [2usize, 3] {
            let n = dimension * 2;
            let err = cartesian_rigid_symmetry(&vec![0.0; n], &vec![1.0; n], dimension)
                .expect_err("origin");
            assert!(
                matches!(err, SiError::Degenerate),
                "dimension {dimension} accepted the origin: {err}"
            );
            assert_eq!(err.to_string(), "the free geometry is coincident");
        }
    }

    #[test]
    fn a_single_atom_is_translations_without_rotation() {
        let three = cartesian_rigid_symmetry(&[1.25, 0.0, 0.0], &[2.0, 2.0, 2.0], 3)
            .expect("one atom in three dimensions");
        assert_eq!(three.translations, 3);
        assert_eq!(three.rotations, 0);
        let two = cartesian_rigid_symmetry(&[1.25, 0.0], &[2.0, 2.0], 2)
            .expect("one atom in two dimensions");
        assert_eq!(two.translations, 2);
        assert_eq!(two.rotations, 0);
    }

    #[test]
    fn coincident_atoms_off_the_origin_are_degenerate() {
        let pair = [1.25, 0.0, 0.0, 1.25, 0.0, 0.0];
        let err = cartesian_rigid_symmetry(&pair, &[2.0; 6], 3).expect_err("pair");
        assert!(
            matches!(err, SiError::Degenerate),
            "a coincident pair was accepted: {err}"
        );
        assert_eq!(err.to_string(), "the free geometry is coincident");
        let plane = [1.25, 0.0, 1.25, 0.0];
        let err = cartesian_rigid_symmetry(&plane, &[2.0; 4], 2).expect_err("plane");
        assert!(
            matches!(err, SiError::Degenerate),
            "a coincident pair in the plane was accepted: {err}"
        );
        assert_eq!(err.to_string(), "the free geometry is coincident");
    }

    #[test]
    fn a_far_transverse_kink_has_two_rotations() {
        let masses = [1.0; 9];
        let offset = 1.0e8;
        let frame = [
            offset,
            0.0,
            0.0,
            offset + 1.0,
            1.0e-6,
            0.0,
            offset + 2.0,
            0.0,
            0.0,
        ];
        assert_linear_rank(&frame, &masses);
        let ulp = offset.next_up() - offset;
        let kink = [
            offset,
            0.0,
            0.0,
            offset + 1.0,
            3.0 * ulp,
            0.0,
            offset + 2.0,
            0.0,
            0.0,
        ];
        assert_linear_rank(&kink, &masses);
        let bent = [
            offset,
            0.0,
            0.0,
            offset + 1.0,
            1.0,
            0.0,
            offset + 0.2,
            0.1,
            1.0,
        ];
        let nonlinear = cartesian_rigid_symmetry(&bent, &masses, 3).expect("bent body");
        assert_eq!(nonlinear.translations, 3);
        assert_eq!(nonlinear.rotations, 3);
        let class = crate::spectral::molecule_is_linear(&bent, &masses).expect("class");
        assert!(!class, "a unit bend at {offset:e} was classified as linear");
    }

    fn assert_linear_rank(frame: &[f64], masses: &[f64]) {
        let class = crate::spectral::molecule_is_linear(frame, masses).expect("class");
        assert!(class, "molecule_is_linear refused a far kink");
        match cartesian_rigid_symmetry(frame, masses, 3) {
            Ok(symmetry) => {
                assert_eq!(symmetry.translations, 3);
                assert_eq!(symmetry.rotations, 2);
            }
            Err(err) => panic!("a linear kink was refused: {err}"),
        }
    }

    #[test]
    fn a_separated_pair_keeps_the_linear_rotation_count() {
        let symmetry =
            cartesian_rigid_symmetry(&[-1.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[1.0; 6], 3).expect("line");
        assert_eq!(symmetry.translations, 3);
        assert_eq!(symmetry.rotations, 2);
    }
}
