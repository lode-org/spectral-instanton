//! What the turning of a molecule changes in the partition function of a reactant from files.
//!
//! The quadratic surface of the reactant turns with the molecule, and the partition function of
//! the rate has harmonic vibrations and a classical turn. The first order beyond both is a closed
//! form. It is no correction, because it can be several times too large where it is not small, but
//! it says which rates have an error from there. A reactant that is almost straight has a part of
//! it in its factor for the bend, and only the rest is an error.

use super::{Channel, Solved};
use crate::anharmonic::{generators, path_sum, Path, PathSettings};
use crate::error::SiError;
use crate::golden_workflow::near_line::NearLine;
use crate::golden_workflow::turning::{Frame, Turning};
use crate::golden_workflow::valence;
use crate::spectral::{molecule_is_linear, ExternalMotion};
use crate::ColdSystem;
use crate::pes::{Pes, PesDeriv};
use rgsafemath_core::{exact_dot_f64, exp_certified};

/// Size of the first order from which a rate is only approximate.
const LARGE: f64 = 0.3;
/// Only the size of the sum counts, so it may change by this much at the finest ring.
const SETTLED: f64 = 5e-3;
const AT_FINEST: f64 = 0.05;
/// Largest number of beads times coordinates.
const LARGEST_RING: usize = 20_000;

/// Size of the first order in `ln k`, 0 for a reactant that has none, or why it is not known.
pub(super) type ReactantTurn = Result<f64, SiError>;

/// The surface with the products of its Hessian, which is a formula.
struct Products<'a>(Turning<'a>);

impl Pes for Products<'_> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.0.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let hessian = self.evaluate(x, 1, x.len(), 2).hessian.unwrap_or_default();
        let rows = hessian.chunks_exact(x.len());
        Ok(rows.map(|row| exact_dot_f64(row, v)).collect())
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }
}

impl Channel<'_> {
    /// Only for files, because engines have the real surface. A quadratic surface without a minimum
    /// has no partition function, and that of a straight reactant has other motions.
    pub(super) fn reactant_turn(&self, beta: f64, near_line: &NearLine) -> ReactantTurn {
        let crossing = &self.molecule.crossing;
        if self.molecule.engines.is_some() {
            return Ok(0.0);
        }
        let (Some(place), Some(frequencies)) =
            (self.quadratic_minimum(), self.internal[0].frequencies())
        else {
            return Ok(0.0);
        };
        let bottom = self.geometry(&place);
        for x in [crossing, &bottom, &self.molecule.minimum] {
            if molecule_is_linear(x, &self.masses)? {
                return Ok(0.0);
            }
        }
        // A frame of its own, so that a turn that is lost here says nothing about the path.
        let frame = Frame::new(crossing, &self.masses, self.split.modes)?;
        let mut surface = Products(Turning {
            frame: &frame,
            ..self.turning(0)
        });
        let system = ColdSystem {
            masses: &self.masses,
            x_ts: &bottom,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let motion = ExternalMotion::Molecule { linear: false };
        let sum = path_sum(
            &mut surface,
            &system,
            beta,
            frequencies.into_iter().fold(0.0, f64::max),
            &generators(&bottom, &self.masses, motion)?,
            &Path::Rest(&bottom),
            &PathSettings {
                largest: LARGEST_RING,
                settled: SETTLED,
                at_finest: Some(AT_FINEST),
                ..PathSettings::default()
            },
        )?;
        let in_rate = near_line.reactant.map_or(0.0, |bend| bend.ln_factor);
        let left = (sum.gamma - in_rate).abs();
        match left.is_finite() {
            true => Ok(left),
            false => Err(SiError::value("it is not a number")),
        }
    }
}

/// Why the turn of the reactant makes a row with this `error` only approximate. The largest of the
/// crossing points counts, because they have one reactant.
pub(super) fn warning<'a>(
    paths: impl Iterator<Item = &'a Solved>,
    error: Option<f64>,
) -> Option<String> {
    let mut largest = 0.0_f64;
    for path in paths {
        match &path.reactant_turn {
            Ok(size) => largest = largest.max(*size),
            Err(reason) => {
                return Some(format!(
                    "the vibrations of the reactant turn the molecule, and what this changes in \
                     its partition function is not known: {reason}"
                ))
            }
        }
    }
    let tips =
        |error: f64| error > valence::LARGEST_ERROR && error - largest <= valence::LARGEST_ERROR;
    (largest >= LARGE || error.is_some_and(tips)).then(|| {
        format!(
            "the vibrations of the reactant turn the molecule. The rate leaves out what this \
             changes in the partition function of the reactant, a factor of {:.1} to first order",
            exp_certified(largest)
        )
    })
}
