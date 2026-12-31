//! Two diabatic states of a potlibc surface with their coupling.
//!
//! The coordinates are those of the atoms, and the molecule is free: a shift or a turn of all
//! atoms changes neither the states nor the coupling. A second derivative is a difference of
//! gradients, because potlibc has no more than those.

use std::collections::VecDeque;
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use ndarray::Array2;
use readcon_core::helpers::symbol_to_atomic_number;
use rgsafemath_core::{blue_norm2, exact_dot_f64};
use serde::Deserialize;

use super::{
    symbol, Atoms, Evaluation, Opened, PotlibcConfig, PotlibcGate, PublishedAtom, Surface,
    SurfaceCharge, SurfaceProcess, MANY_STATES, STATES,
};
use crate::dft::AMU_TO_AU;
use crate::linalg;
use crate::nonadiabatic_lobatto::{mass_weighted, per_root_mass, row_major, RigidSplit};
use crate::workflow::{fourth_order, read_xyz, resolve_path, FOUR_CALL_STEP_BOHR};
use crate::{RgpotGate, SiError};

/// `POTLIBC_CAP_DIABATIC_STATES` of potlibc.h.
const DIABATIC_STATES: u32 = 1 << 4;
/// Newton steps to the minimum or to the crossing.
const REFINING_STEPS: usize = 100;
/// Largest of these steps in bohr.
const LARGEST_STEP: f64 = 0.3;
/// Size of the last step in bohr. The rounding of a surface can hide a smaller one in the
/// direction of a soft vibration.
const REFINED: f64 = 1e-8;
/// Geometries in one message to the process.
const AT_ONCE: usize = 4096;

/// The keys of a table of states with `kind = "potlibc"`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PotlibcStatesConfig {
    /// Identifier in the potlibc catalogue, for example `mch-wl`.
    pub surface: String,
    /// The potlibc shared library. The system's loader finds it when absent.
    #[serde(default)]
    pub library: Option<PathBuf>,
    /// Number of the state that reacts, from 1 on in the order of potlibc.
    pub reactant: usize,
    /// Number of the state that is made.
    pub product: usize,
    /// XYZ file of a point near the minimum of the reactant.
    pub minimum: PathBuf,
    /// XYZ file of a point near the lowest crossing of the two states.
    pub crossing: PathBuf,
    /// Whether three atoms get the sum over their quantum states in place of the instanton.
    #[serde(default = "yes")]
    pub state_sum: bool,
}

fn yes() -> bool {
    true
}

impl PotlibcStatesConfig {
    /// Takes the relative paths from the directory `base`.
    pub(crate) fn resolve(&mut self, base: &Path) {
        let Self {
            library,
            minimum,
            crossing,
            ..
        } = self;
        for path in [Some(minimum), Some(crossing), library.as_mut()] {
            if let Some(path) = path {
                resolve_path(base, path);
            }
        }
    }
}

/// Which part of [`PotlibcStates`] a value belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Reactant = 0,
    Product = 1,
    Coupling = 2,
}

/// One part at one geometry, in atomic units.
#[derive(Clone, Debug)]
pub(crate) struct SecondOrder {
    pub energy: f64,
    pub gradient: Vec<f64>,
    /// Row-major.
    pub hessian: Vec<f64>,
}

/// Two states and their coupling. The energies are those of the source.
///
/// [`Self::reader`] gives a second access to the same process, for a closure that has to be
/// `Send`.
pub(crate) struct PotlibcStates {
    /// The reactant, the product and the coupling, by [`Part`]. Each takes the Cartesian
    /// coordinates of all atoms, which are those of a free molecule.
    pub parts: [PotlibcGate; 3],
    pub symbols: Vec<String>,
    /// Minimum of the reactant.
    pub minimum: Vec<f64>,
    /// Lowest crossing of the two states.
    pub crossing: Vec<f64>,
    /// Of the coordinates, in atomic units.
    pub masses: Vec<f64>,
    pub charge: SurfaceCharge,
    reader: StatesReader,
}

/// Values of the states and of the coupling from the process of a [`PotlibcStates`].
#[derive(Clone)]
pub(crate) struct StatesReader(Arc<Mutex<Recent>>);

impl StatesReader {
    pub fn energy(&self, part: Part, x: &[f64]) -> Result<f64, SiError> {
        Ok(self.energy_and_gradient(part, x)?.0)
    }

    pub fn energy_and_gradient(&self, part: Part, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let mut recent = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        recent.energy_and_gradient(part, x)
    }

    /// The reactant, the product and the coupling at many geometries of `N` coordinates. A value
    /// can be infinite or no number where the surface has none.
    pub fn energies<const N: usize>(&self, many: &[[f64; N]]) -> Result<Vec<[f64; 3]>, SiError> {
        let mut recent = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut found = Vec::with_capacity(many.len());
        for part in many.chunks(AT_ONCE) {
            let count = [part.len() as f64];
            let answer = recent.process.ask(
                MANY_STATES,
                &[&count, part.as_flattened()],
                3 * part.len(),
                "computed its diabatic states",
            )?;
            found.extend(answer.chunks_exact(3).map(|own| [own[0], own[1], own[2]]));
        }
        Ok(found)
    }

    /// `H v` from the gradients at four places along `v`.
    fn product(&self, part: Part, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let length = blue_norm2(v);
        if length == 0.0 {
            return Ok(vec![0.0; x.len()]);
        }
        let along = |step: f64| -> Result<Vec<f64>, SiError> {
            let at = |side: f64| -> Vec<f64> {
                let moved = x.iter().zip(v);
                moved.map(|(x, v)| x + side * step / length * v).collect()
            };
            let (_, plus) = self.energy_and_gradient(part, &at(1.0))?;
            let (_, minus) = self.energy_and_gradient(part, &at(-1.0))?;
            let differences = plus.iter().zip(&minus);
            Ok(differences
                .map(|(a, b)| (a - b) * length / (2.0 * step))
                .collect())
        };
        let near = along(FOUR_CALL_STEP_BOHR)?;
        let far = along(2.0 * FOUR_CALL_STEP_BOHR)?;
        Ok(fourth_order(&near, &far))
    }
}

impl PotlibcStates {
    /// Opens the surface, and moves the points of the two files to the minimum and to the
    /// crossing.
    pub fn read(masses_amu: &[f64], config: &PotlibcStatesConfig) -> Result<Self, SiError> {
        let mut states = Self::open(masses_amu, config)?;
        states.minimum = states.refined_minimum(&states.minimum.clone())?;
        states.crossing = states.refined_crossing(&states.crossing.clone())?;
        Ok(states)
    }

    /// Opens the surface, with the points of the two files as they are.
    pub fn open(masses_amu: &[f64], config: &PotlibcStatesConfig) -> Result<Self, SiError> {
        let minimum = read_xyz(&config.minimum, Some(masses_amu))?;
        let crossing = read_xyz(&config.crossing, Some(masses_amu))?;
        if minimum.symbols != crossing.symbols {
            return Err(SiError::value(
                "the minimum and the crossing point need the same atoms in the same order",
            ));
        }
        let atoms = Atoms {
            symbols: &minimum.symbols,
            coordinates_bohr: &minimum.coordinates_bohr,
        };
        let surface = PotlibcConfig {
            surface: config.surface.clone(),
            library: config.library.clone(),
            charge: None,
        };
        let pair = [config.reactant, config.product];
        let (process, opened) = SurfaceProcess::open(&surface, Some(atoms), Some(pair))?;
        let reader = StatesReader(Arc::new(Mutex::new(Recent {
            process,
            answers: VecDeque::new(),
        })));
        let gate = |part: Part| {
            let reader = reader.clone();
            let differences = reader.clone();
            let evaluation: Evaluation = Box::new(move |x| reader.energy_and_gradient(part, x));
            let mut gate = RgpotGate::new(evaluation);
            gate.set_product(move |x, v| differences.product(part, x, v));
            gate
        };
        let parts = [Part::Reactant, Part::Product, Part::Coupling].map(gate);
        let atoms = masses_amu.iter();
        Ok(Self {
            parts,
            symbols: minimum.symbols,
            minimum: minimum.coordinates_bohr,
            crossing: crossing.coordinates_bohr,
            masses: atoms.flat_map(|mass| [mass * AMU_TO_AU; 3]).collect(),
            charge: opened.charge,
            reader,
        })
    }

    pub fn reader(&self) -> StatesReader {
        self.reader.clone()
    }

    pub fn second_order(&mut self, part: Part, x: &[f64]) -> Result<SecondOrder, SiError> {
        let gate = &mut self.parts[part as usize];
        let (energy, gradient) = gate.one(x)?;
        Ok(SecondOrder {
            energy,
            gradient,
            hessian: gate.checked_hessian(x, FOUR_CALL_STEP_BOHR)?,
        })
    }

    /// One part in the internal directions of `split`, with the mass 1.
    fn internal(
        &mut self,
        part: Part,
        x: &[f64],
        split: &RigidSplit,
    ) -> Result<(f64, Vec<f64>, Array2<f64>), SiError> {
        let local = self.second_order(part, x)?;
        let slope = per_root_mass(&local.gradient, &self.masses);
        let columns = split.internal.columns().into_iter();
        Ok((
            local.energy,
            columns
                .map(|column| exact_dot_f64(&column.to_vec(), &slope))
                .collect(),
            split.reduce(&mass_weighted(&local.hessian, &self.masses)?),
        ))
    }

    /// Minimum of the reactant that Newton steps reach from `near`.
    fn refined_minimum(&mut self, near: &[f64]) -> Result<Vec<f64>, SiError> {
        let mut x = near.to_vec();
        let named = |error: SiError| {
            SiError::value(format!(
                "the minimum of the reactant from `minimum`: {error}"
            ))
        };
        // Away from the minimum a soft bend can curve down, because a straight step of an atom
        // also stretches a bond. The step then goes down all the same.
        self.newton(&mut x, |states, x, split| {
            let (_, gradient, hessian) = states.internal(Part::Reactant, x, split)?;
            let n = gradient.len();
            let (curvatures, modes) = linalg::eigh(&row_major(&hessian), n)?;
            let mut step = vec![0.0; n];
            for (k, curvature) in curvatures.iter().enumerate() {
                let mode: Vec<f64> = modes.iter().skip(k).step_by(n).copied().collect();
                let length = exact_dot_f64(&mode, &gradient) / curvature.abs();
                step.iter_mut()
                    .zip(&mode)
                    .for_each(|(s, m)| *s += length * m);
            }
            Ok(step)
        })
        .map_err(named)?;
        let split = RigidSplit::new(&x, &self.masses, true)?;
        let (_, gradient, hessian) = self.internal(Part::Reactant, &x, &split)?;
        let curvatures = linalg::eigvalsh_values(&row_major(&hessian), gradient.len())?;
        if !curvatures.iter().all(|curvature| *curvature > 0.0) {
            return Err(named(SiError::value(format!(
                "the reactant curves down at {x:?} bohr, where the steps end"
            ))));
        }
        Ok(x)
    }

    /// Crossing of lowest energy that Newton steps reach from `near`.
    fn refined_crossing(&mut self, near: &[f64]) -> Result<Vec<f64>, SiError> {
        let mut x = near.to_vec();
        self.newton(&mut x, |states, x, split| {
            let (reactant, slope, hessian) = states.internal(Part::Reactant, x, split)?;
            let (product, other_slope, other_hessian) = states.internal(Part::Product, x, split)?;
            let n = slope.len();
            let normal: Vec<f64> = other_slope.iter().zip(&slope).map(|(p, r)| p - r).collect();
            // The multiplier that makes the gradient along the seam smallest.
            let share = -exact_dot_f64(&slope, &normal) / exact_dot_f64(&normal, &normal);
            let mut matrix = vec![0.0; (n + 1) * (n + 1)];
            let mut force = vec![0.0; n + 1];
            for i in 0..n {
                for j in 0..n {
                    matrix[i * (n + 1) + j] =
                        (1.0 - share) * hessian[[i, j]] + share * other_hessian[[i, j]];
                }
                matrix[i * (n + 1) + n] = normal[i];
                matrix[n * (n + 1) + i] = normal[i];
                force[i] = (1.0 - share) * slope[i] + share * other_slope[i];
            }
            force[n] = product - reactant;
            let mut step = linalg::solve(&matrix, n + 1, &force)?;
            step.truncate(n);
            Ok(step)
        })
        .map_err(|error| SiError::value(format!("the lowest crossing from `crossing`: {error}")))?;
        Ok(x)
    }

    /// Repeats `x -= step(x)` with the steps in the internal directions, until one is small.
    fn newton(
        &mut self,
        x: &mut [f64],
        step: impl Fn(&mut Self, &[f64], &RigidSplit) -> Result<Vec<f64>, SiError>,
    ) -> Result<(), SiError> {
        for _ in 0..REFINING_STEPS {
            let split = RigidSplit::new(x, &self.masses, true)?;
            let internal = step(self, x, &split)?;
            let rows = split.internal.rows().into_iter();
            let change: Vec<f64> = rows
                .zip(&self.masses)
                .map(|(row, mass)| exact_dot_f64(&row.to_vec(), &internal) / mass.sqrt())
                .collect();
            let size = blue_norm2(&change);
            if !size.is_finite() {
                break;
            }
            let share = (LARGEST_STEP / size).min(1.0);
            x.iter_mut()
                .zip(&change)
                .for_each(|(x, step)| *x -= share * step);
            if size <= REFINED {
                return Ok(());
            }
        }
        Err(SiError::value("the Newton steps do not converge"))
    }
}

/// The process with its last answers. One answer has all three parts, and the differences of
/// one part need the same geometries as those of the others.
struct Recent {
    process: SurfaceProcess,
    answers: VecDeque<(Vec<f64>, Vec<f64>)>,
}

impl Recent {
    fn energy_and_gradient(&mut self, part: Part, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let one = x.len() + 1;
        let known = self.answers.iter().position(|(at, _)| at == x);
        let index = match known {
            Some(index) => index,
            None => {
                let answer =
                    self.process
                        .ask(STATES, &[x], 3 * one, "computed its diabatic states")?;
                // A geometry and one step up and down each coordinate.
                if self.answers.len() > 2 * x.len() {
                    self.answers.pop_front();
                }
                self.answers.push_back((x.to_vec(), answer));
                self.answers.len() - 1
            }
        };
        let own = &self.answers[index].1[part as usize * one..][..one];
        Ok((own[0], own[1..].to_vec()))
    }
}

type StateCount = unsafe extern "C" fn(*const c_void, *mut usize) -> c_int;
type EvaluateStates = unsafe extern "C" fn(
    *mut c_void,
    usize,
    *const f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
) -> c_int;

/// The matrix of the states, inside the child.
pub(super) struct Matrix {
    evaluate: EvaluateStates,
    states: usize,
    /// Rows of the reactant and of the product, from 0 on.
    pair: [usize; 2],
}

impl Surface {
    pub(super) fn open_states(
        config: &PotlibcConfig,
        atoms: Option<Atoms>,
        pair: [usize; 2],
    ) -> Result<(Self, Matrix, Opened), SiError> {
        let (surface, metadata) = Self::load(config, atoms)?;
        let name = &surface.name;
        // SAFETY: the types repeat potlibc.h.
        let calls = unsafe {
            symbol::<StateCount>(&surface.library, "potlibc_get_diabatic_state_count").and_then(
                |count| {
                    symbol::<EvaluateStates>(&surface.library, "potlibc_evaluate_diabatic_states")
                        .map(|evaluate| (count, evaluate))
                },
            )
        };
        let (count, evaluate) = calls.map_err(|_| {
            SiError::runtime(
                "this version of potlibc gives no diabatic states; they need potlibc 0.3.0 or later",
            )
        })?;
        let mut states = 0;
        // SAFETY: the handle is live and `states` lives through the call.
        surface.check(unsafe { count(surface.handle, &mut states) })?;
        if metadata.capabilities & DIABATIC_STATES == 0 || states < 2 {
            return Err(SiError::value(format!(
                "potlibc surface `{name}` is one surface without diabatic states"
            )));
        }
        let [reactant, product] = pair;
        if reactant == product || pair.iter().any(|state| !(1..=states).contains(state)) {
            return Err(SiError::value(format!(
                "potlibc surface `{name}` has the diabatic states 1 to {states}, and the reactant \
                 and the product have to be two of them, not {reactant} and {product}"
            )));
        }
        let atoms = atoms.expect("a caller of the states gives the atoms");
        check_nuclei(name, atoms.symbols, &surface.atoms(&metadata)?).map_err(SiError::Value)?;
        let charge = super::system_charge(name, config.charge, surface.published_charge()?)
            .map_err(SiError::Value)?;
        let matrix = Matrix {
            evaluate,
            states,
            pair: pair.map(|state| state - 1),
        };
        matrix.evaluate(&surface, atoms.coordinates_bohr)?;
        let opened = Opened {
            charge,
            reference: None,
        };
        Ok((surface, matrix, opened))
    }
}

/// Place of the coupling between two rows of a matrix with `states` rows. The elements above
/// the diagonal are in the order 12, 13, ..., 23, ...
fn place_of_coupling(states: usize, [a, b]: [usize; 2]) -> usize {
    let (row, column) = (a.min(b), a.max(b));
    row * (2 * states - row - 1) / 2 + column - row - 1
}

impl Matrix {
    /// The reactant, the product and the coupling at each of the geometries `many`. A geometry
    /// that the surface refuses has no numbers.
    pub(super) fn energies(&self, surface: &Surface, many: &[f64]) -> Vec<f64> {
        let one = surface.probe.len();
        self.energies_at_once(surface, many).unwrap_or_else(|_| {
            many.chunks_exact(one)
                .flat_map(|x| {
                    self.energies_at_once(surface, x)
                        .unwrap_or_else(|_| vec![f64::NAN; 3])
                })
                .collect()
        })
    }

    fn energies_at_once(&self, surface: &Surface, many: &[f64]) -> Result<Vec<f64>, SiError> {
        let (n, count) = (self.states, many.len() / surface.probe.len());
        let couplings = n * (n - 1) / 2;
        let mut energies = vec![0.0; count * n];
        let mut coupling = vec![0.0; count * couplings];
        // SAFETY: as in `evaluate`, for `count` geometries. The header allows no gradients.
        surface.check(unsafe {
            (self.evaluate)(
                surface.handle,
                count,
                many.as_ptr(),
                energies.as_mut_ptr(),
                coupling.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        })?;
        let ([reactant, product], place) = (self.pair, place_of_coupling(n, self.pair));
        Ok((energies
            .chunks_exact(n)
            .zip(coupling.chunks_exact(couplings)))
        .flat_map(|(own, coupling)| [own[reactant], own[product], coupling[place]])
        .collect())
    }

    /// Energy and gradient of the reactant, of the product and of the coupling, in one list.
    pub(super) fn evaluate(&self, surface: &Surface, x: &[f64]) -> Result<Vec<f64>, SiError> {
        let (n, d) = (self.states, x.len());
        let couplings = n * (n - 1) / 2;
        let mut energies = vec![0.0; n];
        let mut coupling = vec![0.0; couplings];
        let mut gradients = vec![0.0; n * d];
        let mut coupling_gradients = vec![0.0; couplings * d];
        // SAFETY: the handle is live, the arrays have the lengths of the header, and the atom
        // count of the surface is that of `x`, which `check_nuclei` has compared.
        surface.check(unsafe {
            (self.evaluate)(
                surface.handle,
                1,
                x.as_ptr(),
                energies.as_mut_ptr(),
                coupling.as_mut_ptr(),
                gradients.as_mut_ptr(),
                coupling_gradients.as_mut_ptr(),
            )
        })?;
        let mut answer = Vec::with_capacity(3 * (d + 1));
        for state in self.pair {
            answer.push(energies[state]);
            answer.extend(&gradients[state * d..][..d]);
        }
        let place = place_of_coupling(n, self.pair);
        answer.push(coupling[place]);
        answer.extend(&coupling_gradients[place * d..][..d]);
        if !answer.iter().all(|value| value.is_finite()) {
            return Err(SiError::runtime(format!(
                "a diabatic state of the potlibc surface `{}` or its gradient is not finite at a \
                 geometry",
                surface.name
            )));
        }
        if answer[1..=d]
            .iter()
            .chain(&answer[d + 2..][..d])
            .all(|slope| *slope == 0.0)
        {
            return Err(SiError::runtime(format!(
                "both diabatic states of the potlibc surface `{}` are flat at a geometry, so it \
                 gives no answer there",
                surface.name
            )));
        }
        Ok(answer)
    }
}

/// Compare the atoms of the geometry with those of the surface. A model atom goes by its label
/// with or without the star.
fn check_nuclei(
    surface: &str,
    symbols: &[String],
    published: &[PublishedAtom],
) -> Result<(), String> {
    let mut labels = Vec::with_capacity(published.len());
    for (index, atom) in published.iter().enumerate() {
        labels.push(match atom {
            PublishedAtom::Element(number) => super::element_list(&[*number]),
            PublishedAtom::Model { label, .. } => label.trim_end_matches('*').to_string(),
            PublishedAtom::Other(what) => {
                return Err(format!(
                    "atom {} of the potlibc surface `{surface}` is {what}, and a rate needs every \
                     atom of the system",
                    index + 1
                ))
            }
        });
    }
    let fits = |symbol: &String, atom: &PublishedAtom| match atom {
        PublishedAtom::Element(number) => symbol_to_atomic_number(symbol) == *number,
        PublishedAtom::Model { label, .. } => {
            symbol.trim_end_matches('*') == label.trim_end_matches('*')
        }
        PublishedAtom::Other(_) => false,
    };
    if symbols.len() == published.len() && symbols.iter().zip(published).all(|(s, a)| fits(s, a)) {
        return Ok(());
    }
    Err(format!(
        "potlibc surface `{surface}` is for the atoms {} in this order, and the geometry has {}",
        labels.join(" "),
        symbols.join(" ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_couplings_are_counted_by_rows() {
        let pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
        for (place, [a, b]) in pairs.into_iter().enumerate() {
            assert_eq!(place_of_coupling(4, [a, b]), place);
            assert_eq!(place_of_coupling(4, [b, a]), place);
        }
        assert_eq!(place_of_coupling(2, [0, 1]), 0);
    }

    #[test]
    fn a_model_atom_goes_by_its_label_and_a_group_is_refused() {
        let symbols =
            |text: &str| -> Vec<String> { text.split_whitespace().map(str::to_string).collect() };
        let model = |label: &str| PublishedAtom::Model {
            label: label.to_string(),
            what: "a model atom".to_string(),
        };
        let atoms = [model("M*"), PublishedAtom::Element(1), model("X*")];
        assert_eq!(check_nuclei("s", &symbols("M H X"), &atoms), Ok(()));
        assert_eq!(check_nuclei("s", &symbols("M* D X*"), &atoms), Ok(()));
        for other in ["H M X", "M H", "Li H F"] {
            let message = check_nuclei("s", &symbols(other), &atoms).unwrap_err();
            assert!(
                message.contains("for the atoms M H X in this order"),
                "{message}"
            );
        }
        let group = [PublishedAtom::Other(
            "the pseudo-atom C* (methyl)".to_string(),
        )];
        let message = check_nuclei("s", &symbols("C"), &group).unwrap_err();
        assert!(message.contains("every atom of the system"), "{message}");
    }
}
