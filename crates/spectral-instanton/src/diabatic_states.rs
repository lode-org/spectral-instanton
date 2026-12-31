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
use crate::lower_adiabatic::{width_squared, Local};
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
/// Largest change of a state, over `k_B T`, and of the logarithm of the coupling by the terms of a
/// coordinate that takes almost no part, see [`DiabaticStates::takes_almost_no_part`].
///
/// These terms were at least 0.65 in 800 rows of random models with coupled coordinates, and 0.01 to
/// 0.02 for a vibration whose small term switched the comparison with the exact rate off.
const ALMOST_NO_PART: f64 = 0.3;
/// Parts of the line from a well to a crossing between which these terms are taken.
const LINE_PARTS: usize = 20;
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

    /// The polynomial in the coordinates in `kept`, which get the places 0, 1, ... The others have
    /// their values in `at`.
    fn held(&self, kept: &[usize], at: &[f64]) -> Self {
        let mut sums: BTreeMap<Vec<(usize, i32)>, Vec<f64>> = BTreeMap::new();
        for term in &self.terms {
            let mut coefficient = term.coefficient;
            let mut powers = Vec::new();
            for (own, power) in &term.powers {
                match kept.iter().position(|k| k == own) {
                    Some(place) => powers.push((place, *power)),
                    None => coefficient *= at[*own].powi(*power),
                }
            }
            sums.entry(powers).or_default().push(coefficient);
        }
        let terms = sums.into_iter().map(|(powers, parts)| Term {
            coefficient: exact_sum_f64(&parts),
            powers,
        });
        Self {
            terms: terms.filter(|term| term.coefficient != 0.0).collect(),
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

    /// Farthest place towards `side` where the slope or the bend is zero, for a polynomial in one
    /// coordinate. The slope grows for ever behind it.
    pub fn last_turn(&self, side: f64) -> Option<f64> {
        let mut coefficients = vec![0.0; self.leading().0 as usize + 1];
        for term in &self.terms {
            let power = term.powers.first().map_or(0, |(_, power)| *power as usize);
            if let Some(sum) = coefficients.get_mut(power) {
                *sum += term.coefficient;
            }
        }
        let slope = derivative(&coefficients);
        let turns = [real_roots(&derivative(&slope)), real_roots(&slope)].concat();
        turns
            .into_iter()
            .max_by(|a, b| (side * a).total_cmp(&(side * b)))
    }
}

/// Coefficients of the derivative of a polynomial, from the constant on.
fn derivative(coefficients: &[f64]) -> Vec<f64> {
    let powers = coefficients.iter().enumerate().skip(1);
    powers.map(|(power, c)| power as f64 * c).collect()
}

/// Places where a polynomial with a leading coefficient that is not zero changes its sign, in
/// ascending order. Each lies between two neighbouring ones of the derivative.
fn real_roots(coefficients: &[f64]) -> Vec<f64> {
    let Some((leading, lower)) = coefficients.split_last().filter(|(_, own)| !own.is_empty())
    else {
        return Vec::new();
    };
    let largest = lower
        .iter()
        .map(|c| (c / leading).abs())
        .fold(0.0, f64::max);
    let mut ends = vec![-1.0 - largest];
    ends.extend(real_roots(&derivative(coefficients)));
    ends.push(1.0 + largest);
    let is_positive = |x: f64| coefficients.iter().rev().fold(0.0, |sum, c| sum * x + c) > 0.0;
    let changes = ends
        .windows(2)
        .filter(|ends| is_positive(ends[0]) != is_positive(ends[1]));
    let roots = changes.map(|ends| {
        let [mut low, mut high] = [ends[0], ends[1]];
        loop {
            let middle = 0.5 * (low + high);
            if !(low < middle && middle < high) {
                return middle;
            }
            match is_positive(middle) == is_positive(ends[0]) {
                true => low = middle,
                false => high = middle,
            }
        }
    });
    roots.collect()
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
    /// See [`Polynomial::last_turn`].
    fn last_turn(&self, _side: f64) -> Option<f64> {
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

    fn last_turn(&self, side: f64) -> Option<f64> {
        self.last_turn(side)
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
    /// The states without the coordinates that cancel in the rate at every coupling, see
    /// [`Self::cancels`]. `None` when no coordinate is like that.
    pub fn without_spectators(&self) -> Option<Self> {
        let out: Vec<usize> = (0..self.masses.len())
            .filter(|k| self.cancels(*k))
            .collect();
        self.without(&out, Polynomial::only_with)
    }

    /// Whether `coordinate` cancels in the rate at every coupling. It then has the same energy in
    /// both states, no term together with another coordinate, and no part in the coupling.
    pub fn cancels(&self, coordinate: usize) -> bool {
        let [reactant, product] = self.states.each_ref().map(|own| own.part_of(coordinate));
        let same = |(a, b): (f64, f64)| (a - b).abs() <= SAME_COEFFICIENT * a.abs().max(b.abs());
        let states = self.states.iter().all(|own| own.is_apart(coordinate));
        states && reactant.into_iter().zip(product).all(same) && !self.moves_coupling(coordinate)
    }

    fn moves_coupling(&self, coordinate: usize) -> bool {
        let mut terms = self.coupling.terms.iter();
        terms.any(|term| term.coefficient != 0.0 && term.has(coordinate))
    }

    /// Thermal width of `coordinate` at the minimum of the reactant, in bohr.
    pub fn width(&self, coordinate: usize, beta: f64) -> f64 {
        let curvature = self.states[0].sum(&self.minimum, &[coordinate; 2]);
        let mass = self.masses[coordinate];
        (width_squared(curvature / mass, beta) / mass).sqrt()
    }

    /// Whether the states and the coupling hardly change with `coordinate`, apart from its own
    /// energy in the reactant. It is one thermal width to either side of the minimum here, between
    /// each well of the reactant and each crossing, which have to be within this width.
    pub fn takes_almost_no_part(&self, coordinate: usize, beta: f64) -> bool {
        let center = self.minimum[coordinate];
        let width = self.width(coordinate, beta);
        let near = |point: &Vec<f64>| (point[coordinate] - center).abs() <= width;
        let wells = || std::iter::once(&self.minimum).chain(&self.other_minima);
        if !wells().chain(&self.crossings).all(near) {
            return false;
        }
        let at = |point: &[f64], value: f64| {
            let mut point = point.to_vec();
            point[coordinate] = value;
            point
        };
        let moves_coupling = self.moves_coupling(coordinate);
        [-width, width].into_iter().all(|step| {
            let change = |state: &Polynomial, point: &[f64]| {
                state.energy(&at(point, center + step)) - state.energy(&at(point, center))
            };
            let own = change(&self.states[0], &self.minimum);
            let hardly = |point: &[f64]| {
                let of_state = |state| beta * (change(state, point) - own).abs() <= ALMOST_NO_PART;
                let [here, there] =
                    [center, center + step].map(|value| self.coupling.energy(&at(point, value)));
                self.states.iter().all(of_state)
                    && (!moves_coupling || (there / here).ln().abs() <= ALMOST_NO_PART)
            };
            wells().all(|well| {
                self.crossings.iter().all(|crossing| {
                    (0..=LINE_PARTS).all(|part| {
                        let part = part as f64 / LINE_PARTS as f64;
                        let ends = well.iter().zip(crossing);
                        let point = ends.map(|(a, b)| a + part * (b - a));
                        hardly(&point.collect::<Vec<_>>())
                    })
                })
            })
        })
    }

    /// The states with each coordinate in `out` at its value in `at`. `None` when no coordinate is
    /// in `out`, or all of them.
    pub fn held(&self, out: &[usize], at: &[f64]) -> Result<Option<Self>, SiError> {
        let Some(mut own) = self.without(out, |state, kept| state.held(kept, at)) else {
            return Ok(None);
        };
        let minima = std::iter::once(&mut own.minimum).chain(&mut own.other_minima);
        for minimum in minima {
            *minimum = refined_minimum(&own.states[0], minimum)?;
        }
        take_energies_from(&mut own.states, &own.minimum);
        let [reactant, product] = &own.states;
        for crossing in &mut own.crossings {
            *crossing = refined_crossing([reactant, product], crossing, &own.masses)?;
        }
        Ok(Some(own))
    }

    /// These states without the coordinates in `out`, where `of` makes a polynomial of those that
    /// are kept.
    fn without(
        &self,
        out: &[usize],
        of: impl Fn(&Polynomial, &[usize]) -> Polynomial,
    ) -> Option<Self> {
        let kept = (0..self.masses.len()).filter(|k| !out.contains(k));
        let kept: Vec<usize> = kept.collect();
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
            states: self.states.each_ref().map(|own| of(own, &kept)),
            coupling: of(&self.coupling, &kept),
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
        let (own, reactant) = state(names[0])?;
        let (_, product) = state(names[1])?;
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
        let mut states = [reactant, product];
        take_energies_from(&mut states, &minimum);
        let [reactant, product] = states;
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

/// Moves the zero of both states to the energy of the reactant at `minimum`.
fn take_energies_from(states: &mut [Polynomial; 2], minimum: &[f64]) {
    let zero = states[0].energy(minimum);
    for state in states {
        state.terms.push(Term {
            coefficient: -zero,
            powers: vec![],
        });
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

    #[test]
    fn the_last_turn_is_the_farthest_extremum_or_inflection() {
        // The slope is `(x - 2) (x - 5)`, and the bend is zero at 3.5.
        let two = sum(&[(10.0, &[(0, 1)]), (-3.5, &[(0, 2)]), (1.0 / 3.0, &[(0, 3)])]);
        for (side, expected) in [(1.0, 5.0), (-1.0, 2.0)] {
            assert!((two.last_turn(side).unwrap() - expected).abs() < 1e-12);
        }
        // The slope is `x^2 + 1`, which has no extremum.
        let one = sum(&[(1.0, &[(0, 1)]), (1.0 / 3.0, &[(0, 3)])]);
        assert!(one.last_turn(1.0).unwrap().abs() < 1e-12);
        assert_eq!(sum(&[(3.0, &[]), (-0.1, &[(0, 1)])]).last_turn(1.0), None);
        assert_eq!(sum(&[(3.0, &[])]).last_turn(1.0), None);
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

    /// The width of `y` is 0.29 bohr at 1000 K.
    #[test]
    fn a_small_term_or_a_near_crossing_leaves_a_coordinate_almost_without_a_part() {
        let beta = 315.775;
        let line: &[(usize, i32)] = &[(0, 1)];
        let side: &[(usize, i32)] = &[(1, 2)];
        let mixed: &[(usize, i32)] = &[(0, 1), (1, 2)];
        let states = |mixed_by: f64, coupling: &[(f64, &[(usize, i32)])], crossing: f64| {
            let product = sum(&[(-0.2, line), (0.02, side), (mixed_by, mixed)]);
            DiabaticStates {
                states: [sum(&[(0.1, &[(0, 2)]), (0.02, side)]), product],
                crossings: vec![vec![-1.9, crossing]],
                ..in_two(sum(&[]), sum(coupling))
            }
        };
        let constant: &[(f64, &[(usize, i32)])] = &[(1e-4, &[])];
        let own = states(0.001, constant, 0.0);
        assert!((own.width(1, beta) - 0.29).abs() < 0.01);
        assert!(own.takes_almost_no_part(1, beta) && !own.cancels(1));
        assert!(!own.takes_almost_no_part(0, beta));
        assert!(!states(0.2, constant, 0.0).takes_almost_no_part(1, beta));
        assert!(!states(0.001, constant, 0.5).takes_almost_no_part(1, beta));
        let changing = |slope: f64| states(0.0, &[(1e-4, &[]), (slope, &[(1, 1)])], 0.0);
        assert!(changing(5e-5).takes_almost_no_part(1, beta));
        assert!(!changing(5e-4).takes_almost_no_part(1, beta));

        let at = own.held(&[1], &[0.0, 0.5]).unwrap().unwrap();
        assert_eq!(at.coordinates, ["x"]);
        let slope = 0.2 - 0.001 * 0.25;
        assert!((at.states[1].energy(&[0.3]) + slope * 0.3).abs() < 1e-15);
        assert!((at.crossings[0][0] + slope / 0.1).abs() < 1e-9);
        assert!(own.held(&[0, 1], &[0.0; 2]).unwrap().is_none());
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
