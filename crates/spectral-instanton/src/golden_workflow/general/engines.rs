//! The engines of a molecule for the general method, and the noise of their forces.

use super::learning::{Engine, Given};
use super::rate::none;
use super::sampler::seeded;
use crate::dft::AMU_TO_AU;
use crate::diabatic_states::StatesConfig;
use crate::error::SiError;
use crate::golden_workflow::molecule::SurfacesConfig;
use crate::golden_workflow::{ModelConfig, INVERSE_CM};
use crate::line::straighten;
use crate::potlibc::states::{Part, PotlibcStates};
use crate::workflow::{engine_gate, read_xyz, HvpMethod, FOUR_CALL_STEP_BOHR};

/// Lines on which each state shows its noise, and the way of the atoms between two of the five
/// places of a line, in bohr.
const LINES: usize = 2;
const STEP: f64 = 0.01;
/// Largest noise of a force that a surface is learned from, in hartree/bohr.
const MOST_NOISE: f64 = 1e-3;

pub(super) enum Couplings {
    /// In hartree.
    Constant(f64),
    /// The engine gives it as its third state.
    OfPlaces,
}

/// A molecule with its engines, before the first call for the rate.
pub(super) struct Opened<'a> {
    pub engine: Box<Engine<'a>>,
    pub given: Given,
    pub elements: Vec<String>,
    pub masses_amu: Vec<f64>,
    pub coupling: Couplings,
}

impl Opened<'_> {
    pub fn read(model: &ModelConfig) -> Result<Self, SiError> {
        match model {
            ModelConfig::Molecule {
                masses_amu,
                coupling_cm1,
                surfaces:
                    SurfacesConfig::Rgpot {
                        minimum,
                        crossing,
                        reactant,
                        product,
                    },
                ..
            } => {
                require_atoms(masses_amu)?;
                let minimum = read_xyz(minimum, Some(masses_amu))?;
                let crossing = read_xyz(crossing, Some(masses_amu))?;
                if minimum.symbols != crossing.symbols {
                    return Err(SiError::value(
                        "the minimum and the crossing point need the same atoms in the same order",
                    ));
                }
                let mut states = Vec::new();
                let mut noise = [[0.0; 2]; 2];
                let of_state = [(reactant, &minimum), (product, &crossing)];
                for ((state, at), noise) in of_state.into_iter().zip(&mut noise) {
                    let (mut gate, ..) = engine_gate(
                        &state.engine,
                        &state.config,
                        Some(HvpMethod::FourCall),
                        Some(FOUR_CALL_STEP_BOHR),
                        0.0,
                        false,
                        None,
                        &minimum,
                    )?;
                    let place = &at.coordinates_bohr;
                    *noise = noise_at(|place| gate.one(place), place)?;
                    states.push(gate);
                }
                let engine = move |state: usize, place: &[f64]| states[state].one(place);
                Self::new(
                    Box::new(engine),
                    minimum.symbols,
                    [minimum.coordinates_bohr, crossing.coordinates_bohr],
                    masses_amu,
                    (noise, 2 * LINES * FOURTH.len()),
                    Couplings::Constant(coupling_cm1 * INVERSE_CM),
                )
            }
            ModelConfig::Diabatic {
                masses_amu,
                states: StatesConfig::Potlibc(states),
            } => {
                require_atoms(masses_amu)?;
                let opened = PotlibcStates::open(masses_amu, states)?;
                let reader = opened.reader();
                let engine = move |state: usize, place: &[f64]| {
                    let part = [Part::Reactant, Part::Product, Part::Coupling][state];
                    reader.energy_and_gradient(part, place)
                };
                // A formula has no noise that a rate would show.
                Self::new(
                    Box::new(engine),
                    opened.symbols,
                    [opened.minimum, opened.crossing],
                    masses_amu,
                    ([[0.0; 2]; 2], 0),
                    Couplings::OfPlaces,
                )
            }
            _ => Err(SiError::value(
                "general_method needs a molecule with surfaces from rgpot or with diabatic states \
                 from potlibc",
            )),
        }
    }
}

impl<'a> Opened<'a> {
    fn new(
        engine: Box<Engine<'a>>,
        elements: Vec<String>,
        [mut minimum, mut crossing]: [Vec<f64>; 2],
        masses_amu: &[f64],
        (noise, calls): ([[f64; 2]; 2], usize),
        coupling: Couplings,
    ) -> Result<Self, SiError> {
        for structure in [&mut minimum, &mut crossing] {
            straighten(structure)?;
        }
        Ok(Self {
            engine,
            given: Given {
                masses: masses_amu.iter().map(|mass| mass * AMU_TO_AU).collect(),
                minimum,
                crossing,
                noise,
                has_coupling: matches!(coupling, Couplings::OfPlaces),
                calls,
            },
            elements,
            masses_amu: masses_amu.to_vec(),
            coupling,
        })
    }
}

/// The fourth difference of five values. A smooth function has almost none.
const FOURTH: [f64; 5] = [1.0, -4.0, 6.0, -4.0, 1.0];

/// Standard deviation of the energies and of the forces of one state next to `place`.
fn noise_at(
    mut state: impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError>,
    place: &[f64],
) -> Result<[f64; 2], SiError> {
    /// Way in bohr over which the noise of a force is at least in the energy too. Two energies
    /// alone can agree by chance.
    const WAY: f64 = 0.1;
    let mut signs = seeded(&[5]);
    let mut squares = [0.0; 2];
    for _ in 0..LINES {
        let line: Vec<f64> = place.iter().map(|_| STEP * signs.next()).collect();
        let mut left = vec![0.0; place.len() + 1];
        for (k, share) in FOURTH.iter().enumerate() {
            let at = place
                .iter()
                .zip(&line)
                .map(|(x, step)| x + (k as f64 - 2.0) * step);
            let (energy, gradient) = state(&at.collect::<Vec<_>>())?;
            for (left, value) in left.iter_mut().zip(gradient.into_iter().chain([energy])) {
                *left += share * value;
            }
        }
        let energy = left.pop().unwrap_or_default();
        squares[0] += energy * energy;
        squares[1] += left.iter().map(|part| part * part).sum::<f64>() / place.len() as f64;
    }
    let of_one = FOURTH.iter().map(|share| share * share).sum::<f64>() * LINES as f64;
    let [energy, force] = squares.map(|square| (square / of_one).sqrt());
    if force.is_nan() || force >= MOST_NOISE {
        return Err(none(&format!(
            "the forces of the engine change by {force:.0e} hartree/bohr from one geometry to the \
             next, and a surface can be learned up to {MOST_NOISE:.0e}"
        )));
    }
    Ok([energy.max(WAY * force), force])
}

fn require_atoms(masses_amu: &[f64]) -> Result<(), SiError> {
    match masses_amu.len() {
        3 | 4 => Ok(()),
        atoms => Err(SiError::value(format!(
            "general_method is for three and four atoms, and this molecule has {atoms}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_noise_of_an_engine_is_seen_and_its_curvature_is_not() {
        let place = [0.3, -0.2, 0.9, 1.4, 0.1, -0.7, 2.0, 0.5, 1.1];
        for size in [0.0, 1e-5, 1e-4, 1e-2] {
            let mut signs = seeded(&[9]);
            let found = noise_at(
                |place| {
                    let energy = place.iter().map(|x| 0.1 * (1.1 * x).exp()).sum();
                    let slope = place.iter().map(|x| 0.11 * (1.1 * x).exp());
                    Ok((
                        energy,
                        slope.map(|part| part + size * signs.normal()).collect(),
                    ))
                },
                &place,
            );
            if size > MOST_NOISE {
                assert!(found.err().unwrap().to_string().contains("1e-3"));
            } else {
                let [energy, force] = found.unwrap();
                assert!(
                    (force - size).abs() < 0.5 * size + 1e-8,
                    "{size} gives {force}"
                );
                assert!((0.1 * force..0.1 * force + 1e-8).contains(&energy));
            }
        }
    }
}
