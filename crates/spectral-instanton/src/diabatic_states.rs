//! Two diabatic states and their coupling from a file, for every command that takes them.
//! Those of a potlibc surface come from [`crate::potlibc::states`].
//!
//! One file has the states as polynomials in named coordinates, the minima of each state, and
//! the couplings between them with the crossings where the state can change. The configuration
//! names the state that reacts and the one that is made, see [`StatesConfig`].

pub(crate) mod bridged;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use faer::c64;
use rgsafemath_core::{blue_norm2, exact_sum_f64};
use serde::Deserialize;

use crate::dft::AMU_TO_AU;
use crate::error::SiError;
use crate::linalg;
use crate::lower_adiabatic::Local;
use crate::pes::{Pes, PesDeriv};
use crate::potlibc::PotlibcStatesConfig;
use crate::rearrangements::distance;
use crate::workflow::resolve_path;

/// Newton steps from a point of the file to the minimum or the crossing.
const REFINING_STEPS: usize = 100;
/// Size of the last step, relative to the coordinates or to one bohr.
const REFINED: f64 = 1e-12;
/// Largest difference of two coefficients that are one, relative to their size.
const SAME_COEFFICIENT: f64 = 1e-12;
/// Distance of two points of the file that are one, in bohr.
const SAME_POINT: f64 = 1e-6;
/// Where the states come from.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum StatesConfig {
    /// Polynomials in the coordinates, from one JSON file.
    Polynomial {
        file: PathBuf,
        /// Name of the state that reacts.
        reactant: String,
        /// Name of the state that is made.
        product: String,
    },
    /// Two diabatic states of a surface in potlibc, for a molecule that is free to move and
    /// turn. The masses are those of its atoms.
    Potlibc(PotlibcStatesConfig),
}

impl StatesConfig {
    /// Takes the relative paths from the directory `base`.
    pub(crate) fn resolve(&mut self, base: &Path) {
        match self {
            Self::Polynomial { file, .. } => resolve_path(base, file),
            Self::Potlibc(config) => config.resolve(base),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StatesFile {
    /// Names of the coordinates.
    coordinates: Vec<String>,
    states: Vec<StateEntry>,
    couplings: Vec<CouplingEntry>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StateEntry {
    name: String,
    energy_hartree: Vec<TermEntry>,
    /// Points near the minima. Those of the reactant count.
    #[serde(default)]
    minima_bohr: Vec<Vec<f64>>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CouplingEntry {
    between: [String; 2],
    energy_hartree: Vec<TermEntry>,
    /// Points near the lowest crossings of the two states.
    crossings_bohr: Vec<Vec<f64>>,
}

/// `coefficient` times a power of each named coordinate, in hartree and bohr.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TermEntry {
    coefficient: f64,
    #[serde(default)]
    powers: BTreeMap<String, i32>,
}

/// A polynomial in several coordinates.
#[derive(Clone, Debug)]
pub(crate) struct Polynomial {
    terms: Vec<Term>,
}

#[derive(Clone, Debug)]
struct Term {
    coefficient: f64,
    /// Coordinates and their powers.
    powers: Vec<(usize, i32)>,
}

impl Term {
    fn has(&self, coordinate: usize) -> bool {
        self.powers.iter().any(|(own, _)| *own == coordinate)
    }

    /// Folds the factors of the derivative by the coordinates in `by`, each with its coordinate
    /// and power. `None` for a derivative that is zero.
    fn fold<T>(
        &self,
        by: &[usize],
        start: T,
        times: impl Fn(T, f64, usize, i32) -> T,
    ) -> Option<T> {
        let mut found = 0;
        let mut product = start;
        for &(own, power) in &self.powers {
            let order = by.iter().filter(|k| **k == own).count();
            let falling: i32 = (0..order as i32).map(|k| power - k).product();
            if falling == 0 {
                return None;
            }
            found += order;
            product = times(product, f64::from(falling), own, power - order as i32);
        }
        (found == by.len()).then_some(product)
    }

    /// Derivative by the coordinates in `by`.
    fn derivative(&self, x: &[f64], by: &[usize]) -> f64 {
        let product = self.fold(by, 1.0, |product, factor, own, power| {
            product * (factor * x[own].powi(power))
        });
        product.map_or(0.0, |product| self.coefficient * product)
    }
}

impl Polynomial {
    fn read(entries: &[TermEntry], coordinates: &[String], what: &str) -> Result<Self, SiError> {
        let mut terms = Vec::with_capacity(entries.len());
        for entry in entries {
            if !entry.coefficient.is_finite() {
                return Err(SiError::value(format!(
                    "{what} has a coefficient that is not finite"
                )));
            }
            let mut powers = Vec::with_capacity(entry.powers.len());
            for (name, power) in &entry.powers {
                let place = coordinates
                    .iter()
                    .position(|own| own == name)
                    .ok_or_else(|| {
                        SiError::value(format!(
                            "{what} has a power of `{name}`, which is no coordinate"
                        ))
                    })?;
                if !(0..=LARGEST_POWER).contains(power) {
                    return Err(SiError::value(format!(
                        "{what} has the power {power} of `{name}`, and 0 to {LARGEST_POWER} are \
                         accepted"
                    )));
                }
                if *power > 0 {
                    powers.push((place, *power));
                }
            }
            terms.push(Term {
                coefficient: entry.coefficient,
                powers,
            });
        }
        Ok(Self { terms })
    }

    /// The polynomial with these coefficients of the powers 0, 1, 2, ...
    pub fn in_one_coordinate(coefficients: &[f64]) -> Self {
        let term = |(power, coefficient): (i32, &f64)| Term {
            coefficient: *coefficient,
            powers: if power > 0 { vec![(0, power)] } else { vec![] },
        };
        Self {
            terms: (0..).zip(coefficients).map(term).collect(),
        }
    }

    /// The polynomial with these coefficients, each with its coordinates and their powers.
    #[cfg(test)]
    pub fn of_terms(terms: &[(f64, Vec<(usize, i32)>)]) -> Self {
        let term = |(coefficient, powers): &(f64, Vec<(usize, i32)>)| Term {
            coefficient: *coefficient,
            powers: powers.clone(),
        };
        Self {
            terms: terms.iter().map(term).collect(),
        }
    }

    fn sum(&self, x: &[f64], by: &[usize]) -> f64 {
        let parts = self.terms.iter().map(|term| term.derivative(x, by));
        exact_sum_f64(&parts.collect::<Vec<_>>())
    }

    /// Derivative by the coordinates in `by`, at complex ones.
    pub fn complex(&self, x: &[c64], by: &[usize]) -> c64 {
        let parts = self.terms.iter().filter_map(|term| {
            let start = c64::new(term.coefficient, 0.0);
            term.fold(by, start, |product, factor, own, power| {
                product * x[own].powi(power) * factor
            })
        });
        parts.fold(c64::new(0.0, 0.0), |sum, part| sum + part)
    }

    pub fn energy(&self, x: &[f64]) -> f64 {
        self.sum(x, &[])
    }

    pub fn gradient(&self, x: &[f64]) -> Vec<f64> {
        (0..x.len()).map(|i| self.sum(x, &[i])).collect()
    }

    /// Row-major.
    pub fn hessian(&self, x: &[f64]) -> Vec<f64> {
        let d = x.len();
        (0..d * d).map(|k| self.sum(x, &[k / d, k % d])).collect()
    }

    pub fn local(&self, x: &[f64]) -> Local {
        Local {
            energy: self.energy(x),
            gradient: self.gradient(x),
            hessian: self.hessian(x),
        }
    }

    /// Value and two derivatives in one coordinate.
    pub fn along(&self, x: f64) -> [f64; 3] {
        [&[][..], &[0], &[0, 0]].map(|by| self.sum(&[x], by))
    }

    /// Largest power of all coordinates together in one term.
    pub fn degree(&self) -> i32 {
        let of = |term: &Term| term.powers.iter().map(|(_, power)| *power).sum();
        self.terms.iter().map(of).max().unwrap_or(0)
    }

    /// The polynomial in `s` at the points `origin + s direction`, without the terms that at
    /// `s = scale` are smaller than the part `rounding` of the largest one.
    pub fn on_line(&self, origin: &[f64], direction: &[f64], scale: f64, rounding: f64) -> Self {
        let mut coefficients: Vec<f64> = vec![0.0];
        for term in &self.terms {
            let mut product = vec![term.coefficient];
            for &(place, power) in &term.powers {
                for _ in 0..power {
                    product.push(0.0);
                    for i in (0..product.len()).rev() {
                        let below = if i > 0 { product[i - 1] } else { 0.0 };
                        product[i] = origin[place] * product[i] + direction[place] * below;
                    }
                }
            }
            if product.len() > coefficients.len() {
                coefficients.resize(product.len(), 0.0);
            }
            for (sum, part) in coefficients.iter_mut().zip(product) {
                *sum += part;
            }
        }
        let sizes = (0..).zip(&coefficients);
        let sizes: Vec<f64> = sizes.map(|(k, c)| (c * scale.powi(k)).abs()).collect();
        let smallest = rounding * sizes.iter().copied().fold(0.0, f64::max);
        for (coefficient, size) in coefficients.iter_mut().zip(sizes) {
            if size < smallest {
                *coefficient = 0.0;
            }
        }
        let degree = coefficients.iter().rposition(|c| *c != 0.0);
        coefficients.truncate(degree.unwrap_or(0) + 1);
        Self::in_one_coordinate(&coefficients)
    }

    /// Coefficients of the powers of `q` at the points `origin + directions q`. The matrix is
    /// row-major, with a column for each `q`.
    pub fn turned(&self, origin: &[f64], directions: &[f64]) -> Vec<(Vec<usize>, f64)> {
        let d = origin.len();
        let mut sums: BTreeMap<Vec<usize>, Vec<f64>> = BTreeMap::new();
        for term in &self.terms {
            let mut product = BTreeMap::from([(vec![0; d], term.coefficient)]);
            for &(place, power) in &term.powers {
                for _ in 0..power {
                    let mut next: BTreeMap<Vec<usize>, f64> = BTreeMap::new();
                    for (powers, own) in product {
                        for i in 0..d {
                            let mut higher = powers.clone();
                            higher[i] += 1;
                            *next.entry(higher).or_default() += own * directions[place * d + i];
                        }
                        *next.entry(powers).or_default() += own * origin[place];
                    }
                    product = next;
                }
            }
            for (powers, own) in product {
                sums.entry(powers).or_default().push(own);
            }
        }
        let sums = sums
            .into_iter()
            .map(|(powers, parts)| (powers, exact_sum_f64(&parts)));
        sums.filter(|(_, sum)| *sum != 0.0).collect()
    }

    /// Whether `coordinate` is in no term together with another one.
    fn is_apart(&self, coordinate: usize) -> bool {
        let mut mixed = self.terms.iter().filter(|term| term.powers.len() > 1);
        !mixed.any(|term| term.coefficient != 0.0 && term.has(coordinate))
    }

    /// Coefficients of the powers of `coordinate` alone, from the first one on.
    fn part_of(&self, coordinate: usize) -> Vec<f64> {
        let of_power = |power: i32| {
            let own = self
                .terms
                .iter()
                .filter(|term| term.powers == [(coordinate, power)]);
            exact_sum_f64(&own.map(|term| term.coefficient).collect::<Vec<_>>())
        };
        (1..=LARGEST_POWER).map(of_power).collect()
    }

    /// The terms that have only the coordinates in `kept`, which get the places 0, 1, ...
    fn only_with(&self, kept: &[usize]) -> Self {
        let moved = |term: &Term| {
            let place = |own: usize| kept.iter().position(|k| *k == own);
            let powers = term
                .powers
                .iter()
                .map(|(own, power)| Some((place(*own)?, *power)));
            Some(Term {
                coefficient: term.coefficient,
                powers: powers.collect::<Option<_>>()?,
            })
        };
        Self {
            terms: self.terms.iter().filter_map(moved).collect(),
        }
    }

    /// Degree and leading coefficient in one coordinate.
    pub fn leading(&self) -> (i32, f64) {
        let degree = |term: &Term| term.powers.first().map_or(0, |(_, power)| *power);
        let highest = self.terms.iter().map(degree).max().unwrap_or(0);
        for power in (1..=highest).rev() {
            let own = self.terms.iter().filter(|term| degree(term) == power);
            let coefficient = exact_sum_f64(&own.map(|term| term.coefficient).collect::<Vec<_>>());
            if coefficient != 0.0 {
                return (power, coefficient);
            }
        }
        (0, self.energy(&[0.0]))
    }
}

const LARGEST_POWER: i32 = 20;

/// A state that knows its energy and two derivatives.
pub(crate) trait Surface {
    fn energy(&self, x: &[f64]) -> f64;
    fn gradient(&self, x: &[f64]) -> Vec<f64>;
    /// Row-major.
    fn hessian(&self, x: &[f64]) -> Vec<f64>;
    /// Value and two derivatives in one coordinate.
    fn along(&self, x: f64) -> [f64; 3];
    /// Degree and leading coefficient in one coordinate, for a surface that is a polynomial.
    fn leading(&self) -> Option<(i32, f64)> {
        None
    }
}

impl Surface for Polynomial {
    fn energy(&self, x: &[f64]) -> f64 {
        self.energy(x)
    }

    fn gradient(&self, x: &[f64]) -> Vec<f64> {
        self.gradient(x)
    }

    fn hessian(&self, x: &[f64]) -> Vec<f64> {
        self.hessian(x)
    }

    fn along(&self, x: f64) -> [f64; 3] {
        self.along(x)
    }

    fn leading(&self) -> Option<(i32, f64)> {
        Some(self.leading())
    }
}

impl Pes for Polynomial {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        debug_assert_eq!(xs.len(), n_geom * n_dof);
        let points = || xs.chunks_exact(n_dof);
        PesDeriv {
            energy: points().map(|x| self.energy(x)).collect(),
            gradient: (deriv >= 1).then(|| points().flat_map(|x| self.gradient(x)).collect()),
            hessian: (deriv >= 2).then(|| points().flat_map(|x| self.hessian(x)).collect()),
        }
    }
}

/// Two states and their coupling as a file has them.
#[derive(Clone)]
pub(crate) struct DiabaticStates {
    pub coordinates: Vec<String>,
    pub masses_amu: Vec<f64>,
    /// In atomic units.
    pub masses: Vec<f64>,
    /// Names of the reactant and of the product.
    pub names: [String; 2],
    /// The reactant and the product, with the energies from the minimum of the reactant.
    pub states: [Polynomial; 2],
    pub coupling: Polynomial,
    /// Minimum of the reactant, the first one of the file.
    pub minimum: Vec<f64>,
    /// The other minima of the reactant that the file has.
    pub other_minima: Vec<Vec<f64>>,
    /// Lowest crossings of the two states.
    pub crossings: Vec<Vec<f64>>,
}

impl DiabaticStates {
    /// The states without the coordinates that cancel in the rate at every coupling. Such a one has
    /// the same energy in both states, no term together with another coordinate, and no part in the
    /// coupling. `None` when no coordinate is like that.
    pub fn without_spectators(&self) -> Option<Self> {
        let cancels = |coordinate: usize| {
            let [reactant, product] = self.states.each_ref().map(|own| own.part_of(coordinate));
            let same =
                |(a, b): (f64, f64)| (a - b).abs() <= SAME_COEFFICIENT * a.abs().max(b.abs());
            let states = self.states.iter().all(|own| own.is_apart(coordinate));
            let coupling = self
                .coupling
                .terms
                .iter()
                .filter(|own| own.coefficient != 0.0);
            states
                && reactant.into_iter().zip(product).all(same)
                && !coupling.into_iter().any(|term| term.has(coordinate))
        };
        let (out, kept): (Vec<usize>, Vec<usize>) =
            (0..self.masses.len()).partition(|coordinate| cancels(*coordinate));
        if out.is_empty() || kept.is_empty() {
            return None;
        }
        let at = |values: &[f64]| -> Vec<f64> { kept.iter().map(|k| values[*k]).collect() };
        let mut minima = vec![at(&self.minimum)];
        let mut crossings = Vec::new();
        let places = [
            (&mut minima, &self.other_minima),
            (&mut crossings, &self.crossings),
        ];
        for (own, points) in places {
            for point in points.iter().map(|point| at(point)) {
                if own.iter().all(|other| distance(other, &point) > SAME_POINT) {
                    own.push(point);
                }
            }
        }
        Some(Self {
            coordinates: kept.iter().map(|k| self.coordinates[*k].clone()).collect(),
            masses_amu: at(&self.masses_amu),
            masses: at(&self.masses),
            names: self.names.clone(),
            states: self.states.each_ref().map(|own| own.only_with(&kept)),
            coupling: self.coupling.only_with(&kept),
            minimum: minima.remove(0),
            other_minima: minima,
            crossings,
        })
    }

    /// Reads the file, and moves its points to the minimum and to the crossings.
    pub fn read(masses_amu: &[f64], states: &StatesConfig) -> Result<Self, SiError> {
        let StatesConfig::Polynomial {
            file,
            reactant,
            product,
        } = states
        else {
            return Err(SiError::value(
                "only polynomial states have coordinates of their own",
            ));
        };
        let text = fs::read_to_string(file)
            .map_err(|error| SiError::runtime(format!("read {}: {error}", file.display())))?;
        let parsed: StatesFile = serde_json::from_str(&text)
            .map_err(|error| SiError::value(format!("{}: {error}", file.display())))?;
        Self::new(masses_amu, &parsed, [reactant, product])
            .map_err(|error| SiError::value(format!("{}: {error}", file.display())))
    }

    fn new(masses_amu: &[f64], file: &StatesFile, names: [&String; 2]) -> Result<Self, SiError> {
        let coordinates = &file.coordinates;
        let d = coordinates.len();
        let repeated = |names: &[&String]| {
            let mut sorted = names.to_vec();
            sorted.sort();
            sorted.windows(2).any(|pair| pair[0] == pair[1])
        };
        if d == 0 || repeated(&coordinates.iter().collect::<Vec<_>>()) {
            return Err(SiError::value("the coordinates need names of their own"));
        }
        if masses_amu.len() != d || !masses_amu.iter().all(|m| m.is_finite() && *m > 0.0) {
            return Err(SiError::value(format!(
                "model.masses_amu needs a positive mass for each of the {d} coordinates"
            )));
        }
        if repeated(
            &file
                .states
                .iter()
                .map(|state| &state.name)
                .collect::<Vec<_>>(),
        ) {
            return Err(SiError::value("two states have the same name"));
        }
        if file.states.len() != 2 || names[0] == names[1] {
            return Err(SiError::value(
                "the rate is that of two states, so the file and the configuration have to name \
                 two of them",
            ));
        }
        let points = |points: &[Vec<f64>], what: &str| {
            let fits = |x: &Vec<f64>| x.len() == d && x.iter().all(|value| value.is_finite());
            if points.iter().all(fits) {
                Ok(())
            } else {
                Err(SiError::value(format!(
                    "each of the {what} needs {d} finite coordinates"
                )))
            }
        };
        let state = |name: &String| -> Result<(&StateEntry, Polynomial), SiError> {
            let entry = file.states.iter().find(|state| state.name == *name);
            let entry = entry.ok_or_else(|| {
                SiError::value(format!("there is no state with the name `{name}`"))
            })?;
            points(&entry.minima_bohr, "minima")?;
            let what = format!("the state `{name}`");
            Ok((
                entry,
                Polynomial::read(&entry.energy_hartree, coordinates, &what)?,
            ))
        };
        let (own, mut reactant) = state(names[0])?;
        let (_, mut product) = state(names[1])?;
        if own.minima_bohr.is_empty() {
            return Err(SiError::value(format!(
                "the state `{}` reacts and needs an entry in `minima_bohr`",
                names[0]
            )));
        }
        let mut couplings = file.couplings.iter().filter(|entry| {
            let [a, b] = &entry.between;
            [a, b] == names || [b, a] == names
        });
        let (Some(entry), None) = (couplings.next(), couplings.next()) else {
            return Err(SiError::value(format!(
                "`{}` and `{}` need one coupling between them",
                names[0], names[1]
            )));
        };
        points(&entry.crossings_bohr, "crossings")?;
        if file.couplings.len() != 1 {
            return Err(SiError::value("two states have one coupling"));
        }
        let coupling = Polynomial::read(&entry.energy_hartree, coordinates, "the coupling")?;

        let minima = own.minima_bohr.iter();
        let mut minima = minima
            .map(|near| refined_minimum(&reactant, near))
            .collect::<Result<Vec<_>, _>>()?;
        require_different(&minima, "`minima_bohr` lead to the one minimum")?;
        let other_minima = minima.split_off(1);
        let minimum = minima.remove(0);
        let zero = reactant.energy(&minimum);
        for state in [&mut reactant, &mut product] {
            state.terms.push(Term {
                coefficient: -zero,
                powers: vec![],
            });
        }
        let masses: Vec<f64> = masses_amu.iter().map(|mass| mass * AMU_TO_AU).collect();
        let crossings: Result<Vec<_>, _> = entry
            .crossings_bohr
            .iter()
            .map(|near| refined_crossing([&reactant, &product], near, &masses))
            .collect();
        let crossings = crossings?;
        if crossings.is_empty() {
            return Err(SiError::value(
                "the coupling needs an entry in `crossings_bohr`",
            ));
        }
        require_different(&crossings, "`crossings_bohr` lead to the one crossing")?;
        Ok(Self {
            coordinates: coordinates.clone(),
            masses_amu: masses_amu.to_vec(),
            masses,
            names: names.map(String::clone),
            states: [reactant, product],
            coupling,
            minimum,
            other_minima,
            crossings,
        })
    }
}

fn require_different(points: &[Vec<f64>], what: &str) -> Result<(), SiError> {
    for (i, one) in points.iter().enumerate() {
        let same = |other: &Vec<f64>| distance(one, other) < SAME_POINT;
        if points[..i].iter().any(same) {
            return Err(SiError::value(format!(
                "two entries of {what} at {one:?} bohr"
            )));
        }
    }
    Ok(())
}

/// Minimum that Newton steps reach from `near`.
fn refined_minimum(state: &Polynomial, near: &[f64]) -> Result<Vec<f64>, SiError> {
    let d = near.len();
    let mut x = near.to_vec();
    newton(&mut x, |x| {
        let curvatures = linalg::eigvalsh_values(&state.hessian(x), d)?;
        if !curvatures.iter().all(|curvature| *curvature > 0.0) {
            return Err(SiError::value(format!(
                "the reactant curves down at {x:?} bohr, on the way from the point in \
                 `minima_bohr` to a minimum"
            )));
        }
        linalg::solve(&state.hessian(x), d, &state.gradient(x))
    })?;
    Ok(x)
}

/// Stationary point of the crossing that Newton steps reach from `near`.
fn refined_crossing(
    states: [&Polynomial; 2],
    near: &[f64],
    masses: &[f64],
) -> Result<Vec<f64>, SiError> {
    let d = near.len();
    let gradients = |x: &[f64]| states.map(|state| state.gradient(x));
    // The multiplier that makes the gradient along the seam smallest.
    let share = {
        let [reactant, product] = gradients(near);
        let over = |a: &[f64], b: &[f64]| {
            let parts = a.iter().zip(b).zip(masses).map(|((a, b), m)| a * b / m);
            exact_sum_f64(&parts.collect::<Vec<_>>())
        };
        let difference: Vec<f64> = reactant.iter().zip(&product).map(|(r, p)| r - p).collect();
        over(&reactant, &difference) / over(&difference, &difference)
    };
    let mut point = near.to_vec();
    point.push(share);
    newton(&mut point, |point| {
        let (x, share) = (&point[..d], point[d]);
        let [reactant, product] = gradients(x);
        let hessians = states.map(|state| state.hessian(x));
        let mut matrix = vec![0.0; (d + 1) * (d + 1)];
        let mut force = vec![0.0; d + 1];
        for i in 0..d {
            for j in 0..d {
                let k = i * d + j;
                matrix[i * (d + 1) + j] = (1.0 - share) * hessians[0][k] + share * hessians[1][k];
            }
            let difference = product[i] - reactant[i];
            matrix[i * (d + 1) + d] = difference;
            matrix[d * (d + 1) + i] = difference;
            force[i] = (1.0 - share) * reactant[i] + share * product[i];
        }
        force[d] = states[1].energy(x) - states[0].energy(x);
        linalg::solve(&matrix, d + 1, &force)
    })
    .map_err(|error| {
        SiError::value(format!(
            "the point {near:?} in `crossings_bohr` leads to no lowest crossing: {error}"
        ))
    })?;
    point.truncate(d);
    Ok(point)
}

/// Repeats `x -= step(x)` until the step is small.
fn newton(
    x: &mut [f64],
    step: impl Fn(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<(), SiError> {
    for _ in 0..REFINING_STEPS {
        let change = step(x)?;
        for (value, change) in x.iter_mut().zip(&change) {
            *value -= change;
        }
        let size = blue_norm2(&change);
        if !size.is_finite() {
            break;
        }
        if size <= REFINED * blue_norm2(x).max(1.0) {
            return Ok(());
        }
    }
    Err(SiError::value("the Newton steps do not converge"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_complex_point_continues_the_real_derivatives() {
        // `2 x^3 y - y^2`.
        let sum = Polynomial {
            terms: vec![
                Term {
                    coefficient: 2.0,
                    powers: vec![(0, 3), (1, 1)],
                },
                Term {
                    coefficient: -1.0,
                    powers: vec![(1, 2)],
                },
            ],
        };
        let real = [0.7, -1.3];
        let point = real.map(|x| c64::new(x, 0.0));
        assert!((sum.complex(&point, &[]).re - sum.energy(&real)).abs() < 1e-14);
        assert!((sum.complex(&point, &[0, 1]).re - sum.hessian(&real)[1]).abs() < 1e-14);
        let (x, y) = (c64::new(0.7, 0.4), c64::new(-1.3, 0.2));
        for (by, expected) in [
            (&[][..], x * x * x * y * 2.0 - y * y),
            (&[0][..], x * x * y * 6.0),
            (&[0, 0, 1][..], x * 12.0),
            (&[0, 0, 0, 1][..], c64::new(12.0, 0.0)),
            (&[1, 1, 1][..], c64::new(0.0, 0.0)),
        ] {
            assert!(
                (sum.complex(&[x, y], by) - expected).norm() < 1e-13,
                "{by:?}"
            );
        }
    }

    fn sum(terms: &[(f64, &[(usize, i32)])]) -> Polynomial {
        let term = |(coefficient, powers): &(f64, &[(usize, i32)])| Term {
            coefficient: *coefficient,
            powers: powers.to_vec(),
        };
        Polynomial {
            terms: terms.iter().map(term).collect(),
        }
    }

    /// Two states in `x` and `y`, where `y` has the energy `0.3 y^2` in the reactant.
    fn in_two(product: Polynomial, coupling: Polynomial) -> DiabaticStates {
        DiabaticStates {
            coordinates: vec!["x".to_string(), "y".to_string()],
            masses_amu: vec![1.0, 2.0],
            masses: vec![1836.0, 3672.0],
            names: ["a".to_string(), "b".to_string()],
            states: [sum(&[(0.1, &[(0, 2)]), (0.3, &[(1, 2)])]), product],
            coupling,
            minimum: vec![0.0, 0.0],
            other_minima: Vec::new(),
            crossings: vec![vec![0.4, 0.0], vec![0.4, 0.5]],
        }
    }

    #[test]
    fn a_coordinate_that_is_the_same_in_both_states_is_left_out() {
        let line: &[(usize, i32)] = &[(0, 1)];
        let side: &[(usize, i32)] = &[(1, 2)];
        let constant = || sum(&[(1e-4, &[])]);
        let own = in_two(sum(&[(-0.2, line), (0.3, side), (0.01, &[])]), constant());
        let one = own.without_spectators().unwrap();
        assert_eq!(one.masses, [1836.0]);
        assert_eq!(one.crossings, [[0.4]]);
        assert_eq!(one.states[0].energy(&[0.5]), 0.1 * 0.25);
        assert!((one.states[1].energy(&[0.5]) + 0.09).abs() < 1e-15);
        for (product, coupling) in [
            (sum(&[(-0.2, line), (0.31, side)]), constant()),
            (
                sum(&[(-0.2, line), (0.3, side), (0.1, &[(0, 1), (1, 1)])]),
                constant(),
            ),
            (sum(&[(-0.2, line), (0.3, side)]), sum(&[(1e-4, &[(1, 1)])])),
        ] {
            assert!(in_two(product, coupling).without_spectators().is_none());
        }
    }
}
