//! Three states of a file, where the outer two couple only to the one between them.
//!
//! The file has the form of that for two states. The energies count from the minimum of the
//! reactant.

use std::fs;
use std::path::{Path, PathBuf};

use rgsafemath_core::{blue_norm2, exact_dot_f64};
use serde::Deserialize;

use super::{
    refined_crossing, refined_minimum, Polynomial, StateEntry, StatesFile, Term, REFINED,
    REFINING_STEPS,
};
use crate::bridge_state::ring::{Smooth, Surface};
use crate::dft::AMU_TO_AU;
use crate::error::SiError;
use crate::linalg;
use crate::lower_adiabatic::Local;
use crate::rearrangements::distance;
use crate::workflow::resolve_path;

/// Two crossings of the outer states that are closer, in bohr, are one.
const SAME_CROSSING: f64 = 1e-6;

/// Where the three states come from.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum BridgedStatesConfig {
    /// Polynomials in the coordinates, from one JSON file.
    Polynomial {
        file: PathBuf,
        /// Name of the state that reacts.
        reactant: String,
        /// Name of the state that both others couple to.
        bridge: String,
        /// Name of the state that is made.
        product: String,
    },
}

impl BridgedStatesConfig {
    /// Takes the relative paths from the directory `base`.
    pub(crate) fn resolve(&mut self, base: &Path) {
        let Self::Polynomial { file, .. } = self;
        resolve_path(base, file);
    }
}

/// Reactant, bridge and product with the two couplings of the bridge.
pub(crate) struct BridgedStates {
    pub coordinates: Vec<String>,
    pub masses_amu: Vec<f64>,
    /// In atomic units.
    pub masses: Vec<f64>,
    /// Names of the reactant, the bridge and the product.
    pub names: [String; 3],
    pub states: [Polynomial; 3],
    /// The couplings of the bridge to the reactant and to the product.
    pub couplings: [Polynomial; 2],
    /// Minimum of the reactant.
    pub minimum: Vec<f64>,
    /// Lowest crossings of the bridge with the reactant and with the product, or where the two
    /// come close when they do not cross.
    pub bridge_crossings: [Vec<f64>; 2],
    /// Crossings of the reactant and the product, the lowest one first.
    pub crossings: Vec<Vec<f64>>,
}

impl BridgedStates {
    pub fn read(masses_amu: &[f64], config: &BridgedStatesConfig) -> Result<Self, SiError> {
        let BridgedStatesConfig::Polynomial {
            file,
            reactant,
            bridge,
            product,
        } = config;
        let text = fs::read_to_string(file)
            .map_err(|error| SiError::runtime(format!("read {}: {error}", file.display())))?;
        let in_file = |error: String| SiError::value(format!("{}: {error}", file.display()));
        let parsed: StatesFile =
            serde_json::from_str(&text).map_err(|error| in_file(error.to_string()))?;
        Self::new(masses_amu, &parsed, [reactant, bridge, product])
            .map_err(|error| in_file(error.to_string()))
    }

    fn new(masses_amu: &[f64], file: &StatesFile, names: [&String; 3]) -> Result<Self, SiError> {
        let coordinates = &file.coordinates;
        let d = coordinates.len();
        let repeated = |mut names: Vec<&String>| {
            names.sort();
            names.windows(2).any(|pair| pair[0] == pair[1])
        };
        if d == 0 || repeated(coordinates.iter().collect()) {
            return Err(SiError::value("the coordinates need names of their own"));
        }
        if masses_amu.len() != d || !masses_amu.iter().all(|m| m.is_finite() && *m > 0.0) {
            return Err(SiError::value(format!(
                "model.masses_amu needs a positive mass for each of the {d} coordinates"
            )));
        }
        let of_file: Vec<&String> = file.states.iter().map(|state| &state.name).collect();
        if of_file.len() != 3 || repeated(of_file) || repeated(names.to_vec()) {
            return Err(SiError::value(
                "a bridge needs three states with names of their own, and the configuration has \
                 to name each of them once",
            ));
        }
        let state = |name: &String| -> Result<(&StateEntry, Polynomial), SiError> {
            let entry = file.states.iter().find(|state| state.name == *name);
            let entry = entry.ok_or_else(|| {
                SiError::value(format!("there is no state with the name `{name}`"))
            })?;
            require_points(&entry.minima_bohr, d, "minima")?;
            let what = format!("the state `{name}`");
            Ok((
                entry,
                Polynomial::read(&entry.energy_hartree, coordinates, &what)?,
            ))
        };
        let [reactant, bridge, product] = names;
        let (own, mut first) = state(reactant)?;
        let (other, mut middle) = state(bridge)?;
        let (_, mut last) = state(product)?;
        let [near] = own.minima_bohr.as_slice() else {
            return Err(SiError::value(format!(
                "the state `{reactant}` reacts and needs one entry in `minima_bohr`"
            )));
        };
        let minimum = refined_minimum(&first, near)?;
        let zero = first.energy(&minimum);
        for state in [&mut first, &mut middle, &mut last] {
            state.terms.push(Term {
                coefficient: -zero,
                powers: vec![],
            });
        }

        let joins = |entry: &super::CouplingEntry, a: &String, b: &String| {
            let [one, two] = &entry.between;
            [one, two] == [a, b] || [two, one] == [a, b]
        };
        if (file.couplings.iter()).any(|entry| joins(entry, reactant, product)) {
            return Err(SiError::value(format!(
                "`{reactant}` and `{product}` have a coupling of their own, and the rate through \
                 the bridge knows no interference with it: leave it out, or give the two states \
                 alone with kind = \"diabatic\""
            )));
        }
        let coupling = |end: &String| {
            let mut own = (file.couplings.iter()).filter(|entry| joins(entry, end, bridge));
            match (own.next(), own.next()) {
                (Some(entry), None) => {
                    require_points(&entry.crossings_bohr, d, "crossings")?;
                    let what = format!("the coupling of `{end}` and `{bridge}`");
                    let energy = Polynomial::read(&entry.energy_hartree, coordinates, &what)?;
                    Ok((energy, &entry.crossings_bohr))
                }
                _ => Err(SiError::value(format!(
                    "`{end}` and `{bridge}` need one coupling between them"
                ))),
            }
        };
        let (to_reactant, near_reactant) = coupling(reactant)?;
        let (to_product, near_product) = coupling(product)?;
        if file.couplings.len() != 2 {
            return Err(SiError::value("the bridge has two couplings"));
        }

        let masses: Vec<f64> = masses_amu.iter().map(|mass| mass * AMU_TO_AU).collect();
        let lowest = |states: [&Polynomial; 2], points: &[Vec<f64>], end: &String| {
            let mut found: Vec<Vec<f64>> = points
                .iter()
                .map(|near| {
                    refined_crossing(states, near, &masses).or_else(|_| {
                        let local = states.map(|state| {
                            |x: &[f64]| Local {
                                energy: state.energy(x),
                                gradient: state.gradient(x),
                                hessian: state.hessian(x),
                            }
                        });
                        closest_approach(local.each_ref(), near, &minimum)
                    })
                })
                .collect::<Result<_, _>>()?;
            let height = |x: &[f64]| states[0].energy(x).max(states[1].energy(x));
            found.sort_by(|a, b| height(a).total_cmp(&height(b)));
            if found.is_empty() {
                return Err(SiError::value(format!(
                    "the coupling of `{end}` and `{bridge}` needs an entry in `crossings_bohr`"
                )));
            }
            Ok(found.swap_remove(0))
        };
        let bridge_crossings = [
            lowest([&first, &middle], near_reactant, reactant)?,
            lowest([&middle, &last], near_product, product)?,
        ];

        // The file has no crossings of the two outer states, so the search starts from every
        // point that it has, and from halfway between two of them.
        let mut starts: Vec<Vec<f64>> = (near_reactant.iter().chain(near_product))
            .chain(&other.minima_bohr)
            .chain(&bridge_crossings)
            .cloned()
            .collect();
        let halfway: Vec<Vec<f64>> = (starts.iter())
            .map(|x| x.iter().zip(&minimum).map(|(a, b)| 0.5 * (a + b)).collect())
            .collect();
        starts.extend(halfway);
        let mut crossings: Vec<Vec<f64>> = Vec::new();
        for near in &starts {
            let Ok(found) = refined_crossing([&first, &last], near, &masses) else {
                continue;
            };
            if first.energy(&found) > 0.0
                && !(crossings.iter()).any(|other| distance(other, &found) < SAME_CROSSING)
            {
                crossings.push(found);
            }
        }
        crossings.sort_by(|a, b| first.energy(a).total_cmp(&first.energy(b)));
        if crossings.is_empty() {
            return Err(SiError::value(format!(
                "no crossing of `{reactant}` and `{product}` above the minimum of `{reactant}` is \
                 found from the points in `crossings_bohr` and `minima_bohr`; an entry of the \
                 bridge in `minima_bohr` is a start of that search too"
            )));
        }
        Ok(Self {
            coordinates: coordinates.clone(),
            masses_amu: masses_amu.to_vec(),
            masses,
            names: names.map(String::clone),
            states: [first, middle, last],
            couplings: [to_reactant, to_product],
            minimum,
            bridge_crossings,
            crossings,
        })
    }

    /// The states in mass-weighted coordinates.
    pub fn mass_weighted(&self) -> [MassWeighted<'_>; 3] {
        self.states.each_ref().map(|state| MassWeighted {
            state,
            roots: self.masses.iter().map(|mass| mass.sqrt()).collect(),
        })
    }
}

/// Largest step of the search in [`closest_approach`] over the distance to the minimum, and the
/// curvature over the largest one that has no step.
const APPROACH: f64 = 0.15;
const FLAT: f64 = 1e-13;

/// Where two states come close that do not cross around `near`: the Newton steps to a crossing
/// without the directions that have no solution. A bridge that stays above the reactant has no
/// crossing with it, and its path in imaginary time still needs a start.
pub(crate) fn closest_approach<S: Fn(&[f64]) -> Local>(
    states: [&S; 2],
    near: &[f64],
    minimum: &[f64],
) -> Result<Vec<f64>, SiError> {
    let d = near.len();
    let n = d + 1;
    let away: Vec<f64> = near.iter().zip(minimum).map(|(a, b)| a - b).collect();
    let longest = APPROACH * blue_norm2(&away).max(SAME_CROSSING);
    let mut x = near.to_vec();
    let mut share = 0.5;
    for _ in 0..REFINING_STEPS {
        let [first, second] = states.map(|state| state(&x));
        let mut matrix = vec![0.0; n * n];
        let mut force = vec![0.0; n];
        for i in 0..d {
            for j in 0..d {
                let k = i * d + j;
                matrix[i * n + j] = (1.0 - share) * first.hessian[k] + share * second.hessian[k];
            }
            let difference = second.gradient[i] - first.gradient[i];
            matrix[i * n + d] = difference;
            matrix[d * n + i] = difference;
            force[i] = (1.0 - share) * first.gradient[i] + share * second.gradient[i];
        }
        force[d] = second.energy - first.energy;
        let (values, vectors) = linalg::eigh(&matrix, n)?;
        let largest = values
            .iter()
            .fold(0.0_f64, |most, value| most.max(value.abs()));
        let mut step = vec![0.0; n];
        for (k, value) in values.iter().enumerate() {
            if value.abs() <= FLAT * largest {
                continue;
            }
            let column: Vec<f64> = vectors.iter().skip(k).step_by(n).copied().collect();
            let along = exact_dot_f64(&column, &force) / value;
            for (slot, part) in step.iter_mut().zip(&column) {
                *slot -= along * part;
            }
        }
        let size = blue_norm2(&step[..d]);
        let part = if size > longest { longest / size } else { 1.0 };
        for (slot, step) in x.iter_mut().zip(&step) {
            *slot += part * step;
        }
        share += part * step[d];
        if !size.is_finite() || !share.is_finite() {
            return Ok(near.to_vec());
        }
        if size <= REFINED * blue_norm2(&x).max(1.0) {
            break;
        }
    }
    Ok(x)
}

fn require_points(points: &[Vec<f64>], d: usize, what: &str) -> Result<(), SiError> {
    let fits = |x: &Vec<f64>| x.len() == d && x.iter().all(|value| value.is_finite());
    if points.iter().all(fits) {
        return Ok(());
    }
    Err(SiError::value(format!(
        "each of the {what} needs {d} finite coordinates"
    )))
}

/// A polynomial in the mass-weighted coordinates.
pub(crate) struct MassWeighted<'a> {
    state: &'a Polynomial,
    /// Square roots of the masses.
    roots: Vec<f64>,
}

impl MassWeighted<'_> {
    pub fn unweighted(&self, y: &[f64]) -> Vec<f64> {
        y.iter()
            .zip(&self.roots)
            .map(|(y, root)| y / root)
            .collect()
    }

    pub fn weighted(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(&self.roots)
            .map(|(x, root)| x * root)
            .collect()
    }

    /// All derivatives of one order, with each set of coordinates calculated once.
    fn derivatives(&self, x: &[f64], order: usize) -> Vec<f64> {
        let d = x.len();
        let mut all = vec![0.0; d.pow(order as u32)];
        for cell in 0..all.len() {
            let mut by = vec![0; order];
            let mut rest = cell;
            for slot in by.iter_mut().rev() {
                *slot = rest % d;
                rest /= d;
            }
            let mut sorted = by.clone();
            sorted.sort_unstable();
            all[cell] = if sorted == by {
                let mass: f64 = by.iter().map(|k| self.roots[*k]).product();
                self.state.sum(x, &by) / mass
            } else {
                all[sorted.iter().fold(0, |place, k| place * d + k)]
            };
        }
        all
    }
}

impl Surface for MassWeighted<'_> {
    fn local(&self, y: &[f64]) -> Local {
        let x = self.unweighted(y);
        Local {
            energy: self.state.energy(&x),
            gradient: self.derivatives(&x, 1),
            hessian: self.derivatives(&x, 2),
        }
    }
}

impl Smooth for MassWeighted<'_> {
    fn higher(&self, y: &[f64]) -> [Vec<f64>; 2] {
        let x = self.unweighted(y);
        [3, 4].map(|order| self.derivatives(&x, order))
    }
}
