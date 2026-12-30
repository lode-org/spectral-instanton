//! The lowest level of the two species of a complex, from the complex alone.
//!
//! The two are pulled apart as they are, each is relaxed alone, and the zero-point
//! energies of both are added. An electronic structure program can end up in another
//! state on the way, and then the energy is not that of the two species. So the energy
//! has to follow from the forces along the whole way, and what is left at the end has to
//! fall off as a force between two molecules does.

use super::{
    centre, fits, placed, relax_apart, Body, Calls, Pair, Part, RateConstantConfig, ReactantConfig,
    HARTREE_TO_WAVENUMBER,
};
use crate::units::BOHR_TO_ANGSTROM;
use crate::workflow::Geometry;
use crate::{Pes, Phase, SiError};

/// Largest error of the energy, in hartree, that a stretch of the way may have against
/// the integral over the forces.
const JUMP: f64 = 1.0 / HARTREE_TO_WAVENUMBER;
/// Length in bohr below which a stretch with such an error has a jump in it.
const SHORTEST: f64 = 0.02;
/// Stretches that the way starts with. Each is shorter than the next.
const STRETCHES: usize = 5;
const MOST_POINTS: usize = 200;
/// Slope of the energy at twice the distance over what the doubling changed, in units of
/// the inverse distance: 1 for `1/r`, 4/15 for `1/r⁴` and 5/31 for `1/r⁵`. Forces that
/// fall off faster have nothing left at that distance.
const LONG_RANGE: std::ops::RangeInclusive<f64> = 0.2..=1.15;

/// The level of two species far apart.
#[derive(Clone, Copy, Debug)]
pub(in crate::workflow) struct FreeLevel {
    /// With half the frequencies of both, on the scale of the surface.
    pub energy: f64,
    pub bar: f64,
}

/// Surface calls of [`level_apart`].
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::workflow) struct ApartCalls {
    pub forces: u64,
    pub hvps: u64,
}

/// The level of the two groups `parts` of the atoms of `complex`. `accuracy` is the energy
/// between them that is small enough to stay in the bar.
pub(in crate::workflow) fn level_apart<P: Pes + Send>(
    complex: &Geometry,
    parts: [&[usize]; 2],
    separation_angstrom: Option<f64>,
    accuracy: f64,
    pes: &mut P,
) -> (Result<FreeLevel, SiError>, ApartCalls) {
    let mut calls = Calls::default();
    let level = solve(
        complex,
        parts,
        separation_angstrom,
        accuracy,
        pes,
        &mut calls,
    );
    let calls = ApartCalls {
        forces: calls.forces,
        hvps: calls.hvps,
    };
    (level, calls)
}

fn solve<P: Pes + Send>(
    complex: &Geometry,
    parts: [&[usize]; 2],
    separation_angstrom: Option<f64>,
    accuracy: f64,
    pes: &mut P,
    calls: &mut Calls,
) -> Result<FreeLevel, SiError> {
    pes.set_phase(Phase::Saddle);
    let settings = RateConstantConfig {
        saddle_symmetry_number: None,
        saddle_electronic_degeneracy: None,
        separation_angstrom,
        reactants: parts.map(species).to_vec(),
    };
    let (seeds, mut full, shift) = placed(&settings, complex)?;
    let shift = shift.ok_or_else(|| SiError::runtime("there is one species only"))?;
    let everything: Vec<usize> = (0..complex.symbols.len()).collect();

    let mut whole = Part::new(pes, &full, &everything, calls);
    follow(&mut whole, complex, parts, shift, &full)?;
    let bodies = relax_apart(&settings, &seeds, pes, &mut full, calls)?;
    let mut whole = Part::new(pes, &full, &everything, calls);
    let near = whole.point(&full)?.0;
    let pair = Pair {
        full: &full,
        bodies: parts.into_iter().zip(&bodies).collect(),
        shift,
        farther: fits(&settings, complex, &seeds, 5.0),
    };
    let apart = pair.apart(&mut whole, near, accuracy)?;
    if apart.change.abs() > JUMP && !LONG_RANGE.contains(&apart.slope) {
        return Err(SiError::runtime(format!(
            "the energy changes by {:.0} cm^-1 when the distance of the two is doubled, and the \
             forces there do not explain it. The surface may be in another electronic state, or \
             may not hold that far out",
            apart.change * HARTREE_TO_WAVENUMBER
        )));
    }
    let zero_point = |body: &Body| -> f64 { body.curvatures.iter().map(|c| 0.5 * c.sqrt()).sum() };
    Ok(FreeLevel {
        energy: apart.energy + bodies.iter().map(zero_point).sum::<f64>(),
        bar: apart.bar + bodies.iter().map(|body| body.offset).sum::<f64>(),
    })
}

fn species(atoms: &[usize]) -> ReactantConfig {
    let listed: Vec<String> = atoms.iter().map(usize::to_string).collect();
    ReactantConfig {
        name: format!("the species of the atoms {}", listed.join(", ")),
        atoms: atoms.to_vec(),
        geometry: None,
        symmetry_number: None,
        electronic_degeneracy: None,
    }
}

/// Energy and slope at a distance from the complex.
#[derive(Clone, Copy)]
struct Point {
    at: f64,
    energy: f64,
    slope: f64,
}

/// Go from the complex to the geometry `apart` with both species as they are, and refuse a
/// way on which the energy jumps.
fn follow<P: Pes>(
    whole: &mut Part<'_, P>,
    complex: &Geometry,
    parts: [&[usize]; 2],
    shift: [f64; 3],
    apart: &[f64],
) -> Result<(), SiError> {
    let x = &complex.coordinates_bohr;
    let [from, to] = parts.map(|atoms| {
        let masses = super::take(&complex.masses_au, atoms);
        centre(&super::take(x, atoms), &masses)
    });
    let way = [0, 1, 2].map(|k| shift[k] - (to[k] - from[k]));
    let length = way.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut point = |at: f64| -> Result<Point, SiError> {
        let mut here = apart.to_vec();
        let mut slope = 0.0;
        for atom in parts[1] {
            for k in 0..3 {
                here[3 * atom + k] -= (1.0 - at / length) * way[k];
            }
        }
        let (energy, gradient) = whole.point(&here)?;
        for atom in parts[1] {
            slope += (0..3)
                .map(|k| gradient[3 * atom + k] * way[k] / length)
                .sum::<f64>();
        }
        Ok(Point { at, energy, slope })
    };
    // The energy changes most next to the complex.
    let mut ends = (0..=STRETCHES)
        .rev()
        .map(|k| point(length * (k as f64 / STRETCHES as f64).powi(2)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut points = ends.len();
    while let [.., b, a] = ends[..] {
        let middle = point(0.5 * (a.at + b.at))?;
        points += 1;
        let width = b.at - a.at;
        let off = b.energy - a.energy - width / 6.0 * (a.slope + 4.0 * middle.slope + b.slope);
        // A jump and what the rule leaves can cancel in one of the two.
        let halfway = 0.5 * (a.energy + b.energy) + width / 8.0 * (a.slope - b.slope);
        if off.abs() < JUMP && (middle.energy - halfway).abs() < JUMP {
            ends.pop();
            continue;
        }
        if width < SHORTEST || points == MOST_POINTS {
            return Err(SiError::runtime(format!(
                "the energy jumps by {:.0} cm^-1 where the two are {:.1} angstrom farther apart \
                 than in the complex. The surface may be in another electronic state from there on",
                off * HARTREE_TO_WAVENUMBER,
                a.at * BOHR_TO_ANGSTROM
            )));
        }
        ends.insert(ends.len() - 1, middle);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
