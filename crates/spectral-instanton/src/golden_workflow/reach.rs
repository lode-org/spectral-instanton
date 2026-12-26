//! How far the harmonic vibrations and the one coupling of a rate hold.
//!
//! The rate has harmonic vibrations around the minimum and in the crossing, and the coupling
//! at the hop. Both are right when neither the energy nor the coupling departs from this
//! within the thermal width of each vibration. That is looked up on the surfaces themselves.

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64};
use serde::Serialize;

use super::INVERSE_CM;
use crate::error::SiError;
use crate::linalg;
use crate::nonadiabatic_lobatto::{mass_weighted, per_root_mass, row_major, RigidSplit};

/// Largest departure of an energy from the harmonic one over `k_B T`, and largest relative
/// change of the mean square of the coupling, that a rate has without a remark.
const LARGEST_DEPARTURE: f64 = 0.25;

const OTHER_PLACES: &str = "the rate through other minima of the reactant and other crossings \
                            than those of the configuration";

/// The vibration that is least harmonic.
#[derive(Clone, Debug, Serialize)]
pub struct Departure {
    pub wavenumber_cm1: f64,
    /// Mean energy at both ends of the thermal width, minus the harmonic one, over `k_B T`.
    pub excess_over_kt: f64,
}

/// What the rate of a row leaves out.
#[derive(Clone, Debug, Serialize)]
pub struct ReachRecord {
    pub reactant: Option<Departure>,
    pub crossing: Option<Departure>,
    /// Mean square of the coupling over the thermal widths in the crossing, relative to the
    /// square at the crossing point, minus one.
    pub coupling_change: Option<f64>,
    /// Why the rate is approximate, and what no number here covers.
    pub not_covered: Vec<String>,
}

/// Whether a rate needs a remark on `value`. One that is not a number does.
fn far(value: f64) -> bool {
    !(value.abs() <= LARGEST_DEPARTURE)
}

impl ReachRecord {
    pub(super) fn new(
        reactant: Option<Departure>,
        crossing: Option<Departure>,
        coupling_change: f64,
    ) -> Self {
        let mut not_covered = Vec::new();
        for (place, departure) in [
            ("around the minimum of the reactant", &reactant),
            ("in the crossing", &crossing),
        ] {
            if let Some(d) = departure.as_ref().filter(|d| far(d.excess_over_kt)) {
                not_covered.push(format!(
                    "the vibration of {:.0} cm^-1 {place} is not harmonic: at its thermal width \
                     the energy differs by {:.1} k_B T from the harmonic one",
                    d.wavenumber_cm1, d.excess_over_kt
                ));
            }
        }
        if far(coupling_change) {
            not_covered.push(format!(
                "the rate has the coupling at the hop only, and over the thermal widths in the \
                 crossing the mean square of the coupling changes by {:.0} %",
                100.0 * coupling_change
            ));
        }
        not_covered.push(OTHER_PLACES.to_string());
        Self {
            reactant,
            crossing,
            coupling_change: Some(coupling_change),
            not_covered,
        }
    }

    /// The surfaces gave no answer within the thermal widths.
    pub(super) fn unknown(error: &SiError) -> Self {
        Self {
            reactant: None,
            crossing: None,
            coupling_change: None,
            not_covered: vec![
                format!("whether the vibrations are harmonic is not known: {error}"),
                OTHER_PLACES.to_string(),
            ],
        }
    }

    pub(super) fn approximate(&self) -> bool {
        let departures = [&self.reactant, &self.crossing].into_iter().flatten();
        self.coupling_change.is_none_or(far)
            || departures.into_iter().any(|d| far(d.excess_over_kt))
    }
}

/// Vibrations around one geometry of a free molecule.
pub(super) struct Vibrations {
    center: Vec<f64>,
    /// Frequency in atomic units, and the displacement of all coordinates for a step of one in
    /// the mass-weighted coordinate.
    modes: Vec<(f64, Vec<f64>)>,
}

impl Vibrations {
    /// With `normal`, a direction in the coordinates, only the vibrations across it.
    pub fn new(
        center: &[f64],
        hessian: &[f64],
        normal: Option<&[f64]>,
        masses: &[f64],
    ) -> Result<Self, SiError> {
        let split = RigidSplit::new(center, masses, true)?;
        let mut matrix = split.reduce(&mass_weighted(hessian, masses)?);
        let n = matrix.nrows();
        let mut out = None;
        if let Some(normal) = normal {
            let slope = per_root_mass(normal, masses);
            let columns = split.internal.columns().into_iter();
            let mut unit: Vec<f64> = columns
                .map(|column| exact_dot_f64(&column.to_vec(), &slope))
                .collect();
            let size = blue_norm2(&unit);
            unit.iter_mut().for_each(|value| *value /= size);
            let along: Vec<f64> = matrix
                .rows()
                .into_iter()
                .map(|row| exact_dot_f64(&row.to_vec(), &unit))
                .collect();
            let both = exact_dot_f64(&along, &unit);
            for ((i, j), value) in matrix.indexed_iter_mut() {
                *value += both * unit[i] * unit[j] - along[i] * unit[j] - unit[i] * along[j];
            }
            out = Some(unit);
        }
        let (curvatures, vectors) = linalg::eigh(&row_major(&matrix), n)?;
        let mut modes = Vec::with_capacity(n);
        for (k, curvature) in curvatures.iter().enumerate() {
            let mode: Vec<f64> = vectors.iter().skip(k).step_by(n).copied().collect();
            // The vibrations are at right angles to the normal.
            let is_normal = |unit: &Vec<f64>| exact_dot_f64(unit, &mode).powi(2) > 0.5;
            if out.as_ref().is_some_and(is_normal) {
                continue;
            }
            if !(*curvature > 0.0) {
                return Err(SiError::value(
                    "a vibration at the crossing point curves down",
                ));
            }
            let rows = split.internal.rows().into_iter();
            let step = rows
                .zip(masses)
                .map(|(row, mass)| exact_dot_f64(&row.to_vec(), &mode) / mass.sqrt())
                .collect();
            modes.push((curvature.sqrt(), step));
        }
        Ok(Self {
            center: center.to_vec(),
            modes,
        })
    }

    /// The mean of `value` at both ends of the thermal width of each vibration.
    fn at_widths(
        &self,
        beta: f64,
        mut value: impl FnMut(&[f64]) -> Result<f64, SiError>,
    ) -> Result<Vec<f64>, SiError> {
        self.modes
            .iter()
            .map(|(frequency, step)| {
                let width = mean_square(*frequency, beta).sqrt();
                let mut end = |side: f64| {
                    let atoms = self.center.iter().zip(step);
                    value(&atoms.map(|(x, s)| x + side * width * s).collect::<Vec<_>>())
                };
                Ok(0.5 * (end(1.0)? + end(-1.0)?))
            })
            .collect()
    }

    /// The vibration whose energy departs most from the harmonic one.
    pub fn departure(
        &self,
        beta: f64,
        mut energy: impl FnMut(&[f64]) -> Result<f64, SiError>,
    ) -> Result<Option<Departure>, SiError> {
        let rest = energy(&self.center)?;
        let ends = self.at_widths(beta, energy)?;
        let departures = self.modes.iter().zip(ends).map(|((frequency, _), end)| {
            let harmonic = 0.5 * frequency.powi(2) * mean_square(*frequency, beta);
            Departure {
                wavenumber_cm1: frequency / INVERSE_CM,
                excess_over_kt: beta * exact_sum_f64(&[end, -rest, -harmonic]),
            }
        });
        Ok(departures.max_by(|a, b| {
            let size = |d: &Departure| d.excess_over_kt.abs();
            size(a).total_cmp(&size(b))
        }))
    }

    /// Relative change of the mean square of the coupling over all vibrations.
    pub fn coupling_change(
        &self,
        beta: f64,
        mut coupling: impl FnMut(&[f64]) -> Result<f64, SiError>,
    ) -> Result<f64, SiError> {
        let square = coupling(&self.center)?.powi(2);
        let ends = self.at_widths(beta, |x| Ok(coupling(x)?.powi(2)))?;
        let changes: Vec<f64> = ends.iter().map(|end| end / square - 1.0).collect();
        Ok(exact_sum_f64(&changes))
    }
}

/// Mean square of a harmonic vibration with the mass 1.
fn mean_square(frequency: f64, beta: f64) -> f64 {
    0.5 / (frequency * (0.5 * beta * frequency).tanh())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two atoms on a spring, with the crossing along their distance: no vibration is left.
    const MASSES: [f64; 6] = [2000.0, 2000.0, 2000.0, 3000.0, 3000.0, 3000.0];
    const APART: [f64; 6] = [0.0, 0.0, 0.0, 0.0, 0.0, 2.5];

    fn spring(stiffness: f64) -> Vec<f64> {
        let mut hessian = vec![0.0; 36];
        for (row, column, sign) in [(2, 2, 1.0), (5, 5, 1.0), (2, 5, -1.0), (5, 2, -1.0)] {
            hessian[6 * row + column] = sign * stiffness;
        }
        hessian
    }

    #[test]
    fn a_harmonic_vibration_has_no_excess_and_a_quartic_one_has_its_own() {
        let (stiffness, beta) = (0.3, 1000.0);
        let vibrations = Vibrations::new(&APART, &spring(stiffness), None, &MASSES).unwrap();
        let stretch = |x: &[f64]| x[5] - x[2] - 2.5;
        let harmonic = |x: &[f64]| Ok(0.5 * stiffness * stretch(x).powi(2));
        let none = vibrations.departure(beta, harmonic).unwrap().unwrap();
        assert!(none.excess_over_kt.abs() < 1e-9, "{none:?}");
        let quartic = |x: &[f64]| Ok(harmonic(x)? + 2.0 * stretch(x).powi(4));
        let found = vibrations.departure(beta, quartic).unwrap().unwrap();
        let mass = 1200.0_f64;
        let frequency = (stiffness / mass).sqrt();
        let square = mean_square(frequency, beta) / mass;
        let expected = beta * 2.0 * square.powi(2);
        assert!((found.excess_over_kt / expected - 1.0).abs() < 1e-9);
        let change = vibrations
            .coupling_change(beta, |x| Ok(1.0 + 3.0 * stretch(x)))
            .unwrap();
        assert!((change / (9.0 * square) - 1.0).abs() < 1e-9, "{change}");
    }

    #[test]
    fn the_direction_across_the_crossing_is_no_vibration_of_it() {
        let normal = [0.0, 0.0, -1.0, 0.0, 0.0, 1.0];
        let vibrations = Vibrations::new(&APART, &spring(0.3), Some(&normal), &MASSES).unwrap();
        assert!(vibrations.modes.is_empty());
        let none = vibrations.departure(1000.0, |_| Ok(0.0)).unwrap();
        assert!(none.is_none());
        assert!(!ReachRecord::new(none, None, 0.0).approximate());
    }
}
