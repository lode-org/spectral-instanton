//! Golden-rule rate of two or three coupled coordinates from the levels of both states.
//!
//! Both states are matrices in one basis, the products of the harmonic vibrations of the reactant
//! at its minimum with a total energy up to a limit. The elements of a polynomial are exact there.
//! The levels `E_i` of the reactant and `F_j` of the product give the correlation function
//! ```text
//! C(s + i t) = sum_ij exp(-(beta - s - i t) E_i) <i|D|j>^2 exp(-(s + i t) F_j),   hbar = 1,
//! k Z = int C(s + i t) dt,
//! ```
//! and the integral ends at the first decay of `C`, as for one coordinate. It holds in both
//! regimes. The whole integral does not depend on `s`, but what the end leaves out does. So the
//! error has the spread over three values of `s`, with the change over the last three bases and
//! the size of `C` at the end.
//!
//! In a product that holds the system `C` comes back later. The rate is that of the first decay all
//! the same, as for one coordinate, and the row says when `C` comes back and how large it is then.

use std::f64::consts::PI;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use ndarray::{Array1, Array2, Axis};
use rgsafemath_core::{exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

use crate::diabatic_states::Polynomial;
use crate::dft::AU_TIME_S;
use crate::error::SiError;
use crate::hpc::lapack_symmetric_eigen;
use crate::linalg;
use crate::nonadiabatic_lobatto::{mass_weighted, row_major};
use crate::workflow::Refusal;

/// Most functions for two and for three coordinates. More take longer than 20 s.
const MOST_FUNCTIONS: [usize; 2] = [1_000, 2_000];
/// Functions of the first basis and the least growth to the next one.
const FIRST: f64 = 37.5;
const GROWTH: f64 = 1.25;
/// Factor between two limits of the energy that are tried.
const LIMIT_STEP: f64 = 1.04;
/// Change of `ln k` over three bases that ends the growth.
const SAME: f64 = 0.005;
/// Part of the error that is always there.
const LEAST_ERROR: f64 = 0.005;
/// Largest error of `ln k` with which a rate is given.
const LARGEST_ERROR: f64 = 0.1;
/// `|C|` over its value at the start below which it has decayed, and the size of a rise before
/// that with which it has come back.
const DIED_OUT: f64 = 1e-2;
const RISEN: f64 = 0.02;
/// `|C|` over its value at the start from which a later return is named.
const RETURNED: f64 = 0.05;
/// Largest relative differences of the time and the size of a return between three bases. `C` comes
/// back from the end of a small basis too, but that takes longer in each larger one.
const SAME_RETURN: [f64; 2] = [0.02, 0.1];
/// Most functions of a basis that is made for the return alone.
const MOST_FOR_RETURN: usize = 1_000;
/// `|C|` below which the search for the smallest one ends.
const GONE: f64 = 1e-9;
/// Step of the time in inverse widths of the energy gap, and how many are taken at once and in all.
const TIME_STEP: f64 = 0.1;
const TIMES: usize = 100;
const MOST_TIMES: usize = 1_200;
/// Weight of a level, relative to the largest one, below which it is left out.
const NO_WEIGHT: [f64; 2] = [1e-17, 1e-19];
/// Largest share of `beta` that is searched for the smallest `C`.
const LAST_SHARE: f64 = 0.997;
const BELOW_THE_MINIMUM: &str =
    "the reactant goes below the minimum of the file, so it has other levels";

/// Terms `c q_1^a q_2^b ...` of a polynomial in the vibrations of the reactant.
type Terms = Vec<(Vec<usize>, f64)>;

/// The states in mass-weighted vibrations around the minimum of the reactant.
struct Vibrations {
    frequencies: Vec<f64>,
    /// Without the harmonic part of the reactant, and without its energy at the minimum.
    states: [Terms; 2],
    coupling: Terms,
}

struct Levels {
    /// Energies above the lowest level of the reactant.
    reactant: Array1<f64>,
    product: Array1<f64>,
    /// Squares of the coupling between them.
    squares: Array2<f64>,
}

/// The integral on one line.
#[derive(Clone, Copy, Debug)]
struct Integral {
    /// `ln k`.
    log: f64,
    /// `|C|` at the end times the width of the time, over the integral.
    rest: f64,
    /// Largest rise of `|C|` over its start before the end.
    rise: f64,
}

/// The first return of `C` after its first decay, where it is largest.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Return {
    time: f64,
    /// `|C|` over that at the start.
    size: f64,
}

/// What a line has: its steepest descent, the smallest `|C|` over that at the start, and the
/// integral, if the function dies out.
#[derive(Clone, Copy, Debug)]
struct OnLine {
    log_descent: f64,
    width: f64,
    smallest: f64,
    integral: Option<Integral>,
}

/// The result of one basis.
#[derive(Clone, Copy, Debug)]
struct InBasis {
    functions: usize,
    line: OnLine,
    /// Difference of `ln k` between the lines.
    spread: f64,
}

/// A rate from the levels and the parts of its error.
#[derive(Clone, Copy, Debug)]
pub(super) struct CoupledRate {
    /// `ln k`.
    pub log: f64,
    functions: usize,
    basis: f64,
    spread: f64,
    rest: f64,
    back: Option<Return>,
}

impl CoupledRate {
    pub fn log_error(&self) -> f64 {
        self.basis + self.spread + self.rest + LEAST_ERROR
    }

    /// When the correlation function comes back, in fs, and its size over that at the start.
    pub fn comes_back(&self) -> Option<(f64, f64)> {
        self.back
            .map(|back| (back.time * AU_TIME_S * 1e15, back.size))
    }
}

/// The rate from the levels of coupled coordinates in a row, with the instanton beside it, or why
/// the row has none.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CoupledLevelsRecord {
    /// `ln k` of the instanton, or of the integral over real time of an inverted crossing, and its
    /// error.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_instanton_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_instanton_rate_error: Option<f64>,
    /// Status and warning that the row would have without the levels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instanton_status: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instanton_warning: Option<String>,
    /// Why there is no rate without the levels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instanton_refusal: Option<Refusal>,
    /// Functions of the largest basis.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub functions: Option<usize>,
    /// Parts of `ln_rate_error`: the largest change over the last three bases, the difference
    /// between three lines of the time, and what is left where the integral ends.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_basis_change: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_line_difference: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rest_at_end: Option<f64>,
    /// When the correlation function comes back after its first decay, and its size over that at
    /// the start. The rate does not have it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_time_fs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_size: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<Refusal>,
}

impl CoupledLevelsRecord {
    pub(super) fn of(rate: &CoupledRate) -> Self {
        Self {
            functions: Some(rate.functions),
            ln_basis_change: Some(rate.basis),
            ln_line_difference: Some(rate.spread),
            rest_at_end: Some(rate.rest),
            return_time_fs: rate.comes_back().map(|(time, _)| time),
            return_size: rate.comes_back().map(|(_, size)| size),
            ..Self::default()
        }
    }

    pub(super) fn refused(error: &SiError) -> Self {
        Self {
            refusal: Some(super::refused(error)),
            ..Self::default()
        }
    }
}

/// `ln k` of the reactant around `minimum`, in atomic units. `crossing` is the energy of the
/// crossing point above the minimum. An error says why the levels give no rate.
pub(super) fn coupled_rate(
    states: [&Polynomial; 2],
    coupling: &Polynomial,
    masses: &[f64],
    minimum: &[f64],
    crossing: f64,
    beta: f64,
) -> Result<CoupledRate, SiError> {
    let most = match masses.len() {
        2 => MOST_FUNCTIONS[0],
        3 => MOST_FUNCTIONS[1],
        _ => {
            return Err(SiError::value(
                "the levels are known for two and three coordinates only",
            ))
        }
    };
    let vibrations = Vibrations::new(states, coupling, masses, minimum)?;
    let mut found: Vec<InBasis> = Vec::new();
    let mut limit = crossing.max(3.0 / beta) + 4.0 / beta;
    let mut least = FIRST;
    loop {
        let functions = vibrations.functions(limit, most);
        if functions.len() > most {
            break;
        }
        if (functions.len() as f64) < least {
            limit *= LIMIT_STEP;
            continue;
        }
        least = GROWTH * functions.len() as f64;
        let levels = vibrations.levels(&functions)?;
        found.push(levels.in_basis(functions.len(), beta));
        if settled(&found) {
            let rate = of_bases(&found)?;
            let back = vibrations.comes_back(levels, limit, functions.len(), beta)?;
            return Ok(CoupledRate { back, ..rate });
        }
    }
    of_bases(&found)
}

/// The last three bases.
fn last_three(found: &[InBasis]) -> Option<[InBasis; 3]> {
    found.last_chunk().copied()
}

/// Whether the last three bases agree on the rate, or on that there is none.
fn settled(found: &[InBasis]) -> bool {
    let Some(three) = last_three(found) else {
        return false;
    };
    let last = three[2].line;
    let within = |of: fn(&OnLine) -> f64, most: f64| {
        three
            .iter()
            .all(|own| (of(&own.line) - of(&last)).abs() < most)
    };
    let rates = three.iter().filter(|own| own.line.integral.is_some());
    match rates.count() {
        0 => within(|own| own.log_descent, 0.2 * SAME) && within(|own| own.smallest.ln(), 0.05),
        3 => basis_change(&three).is_some_and(|change| change < SAME),
        _ => false,
    }
}

fn basis_change(three: &[InBasis; 3]) -> Option<f64> {
    let last = three[2].line.integral?.log;
    three.iter().try_fold(0.0_f64, |most, own| {
        Some(most.max((own.line.integral?.log - last).abs()))
    })
}

/// Whether the last three returns are one.
fn same_return(found: &[Return]) -> Option<Return> {
    let three: &[Return; 3] = found.last_chunk()?;
    let last = three[2];
    let same = |a: f64, b: f64, most: f64| (a - b).abs() < most * b;
    let same = |own: &Return| {
        same(own.time, last.time, SAME_RETURN[0]) && same(own.size, last.size, SAME_RETURN[1])
    };
    three.iter().all(same).then_some(last)
}

fn of_bases(found: &[InBasis]) -> Result<CoupledRate, SiError> {
    let small = || SiError::runtime("the largest basis for the levels is too small");
    let three = last_three(found).ok_or_else(small)?;
    let last = three[2];
    let integral = last.line.integral.ok_or_else(|| {
        SiError::runtime("the correlation function of the levels does not die out")
    })?;
    if integral.rise >= RISEN {
        return Err(SiError::runtime(
            "the correlation function of the levels comes back before it has died out",
        ));
    }
    let rate = CoupledRate {
        log: integral.log,
        functions: last.functions,
        basis: basis_change(&three).ok_or_else(small)?,
        spread: last.spread,
        rest: integral.rest,
        back: None,
    };
    let error = rate.log_error();
    if error <= LARGEST_ERROR {
        return Ok(rate);
    }
    Err(SiError::runtime(format!(
        "the error of ln k from the levels is {error:.2}, and at most {LARGEST_ERROR} is accepted"
    )))
}

impl Vibrations {
    fn new(
        states: [&Polynomial; 2],
        coupling: &Polynomial,
        masses: &[f64],
        minimum: &[f64],
    ) -> Result<Self, SiError> {
        let hessian = row_major(&mass_weighted(&states[0].hessian(minimum), masses)?);
        Self::around(states, coupling, masses, minimum, &hessian)
    }

    /// The vibrations of a quadratic surface with this mass-weighted `hessian` around a `place`. The
    /// energies are above that of the reactant there.
    fn around(
        states: [&Polynomial; 2],
        coupling: &Polynomial,
        masses: &[f64],
        place: &[f64],
        hessian: &[f64],
    ) -> Result<Self, SiError> {
        let d = masses.len();
        let (squares, vectors) = linalg::eigh(hessian, d)?;
        if !squares.iter().all(|square| *square > 0.0) {
            return Err(SiError::value(
                "the minimum of the reactant is flat along a vibration",
            ));
        }
        let entry = |cell: usize| vectors[cell] / masses[cell / d].sqrt();
        let directions: Vec<f64> = (0..d * d).map(entry).collect();
        let bottom = states[0].energy(place);
        let state = |state: &Polynomial| {
            let mut terms = state.turned(place, &directions);
            terms.push((vec![0; d], -bottom));
            for (i, square) in squares.iter().enumerate() {
                let powers = (0..d).map(|j| if j == i { 2 } else { 0 });
                terms.push((powers.collect(), -0.5 * square));
            }
            terms
        };
        Ok(Self {
            states: states.map(state),
            coupling: coupling.turned(place, &directions),
            frequencies: squares.iter().map(|square| square.sqrt()).collect(),
        })
    }

    /// Quanta of the functions with an energy up to `limit` above the lowest one. The count ends
    /// above `most`.
    fn functions(&self, limit: f64, most: usize) -> Vec<Vec<usize>> {
        let mut found: Vec<(Vec<usize>, f64)> = vec![(Vec::new(), 0.0)];
        for frequency in &self.frequencies {
            let mut longer = Vec::new();
            for (quanta, energy) in &found {
                let own = (0..).map(|n| (n, energy + f64::from(n) * frequency));
                for (n, energy) in own.take_while(|(_, energy)| *energy <= limit) {
                    longer.push(([&quanta[..], &[n as usize]].concat(), energy));
                    if longer.len() > most {
                        break;
                    }
                }
            }
            found = longer;
        }
        found.into_iter().map(|(quanta, _)| quanta).collect()
    }

    /// The energies of a state and, in the rows, its levels in the `functions`.
    fn of_state(
        &self,
        state: &Terms,
        functions: &[Vec<usize>],
    ) -> Result<(Array1<f64>, Array2<f64>), SiError> {
        let place = Places::new(&self.frequencies, functions, self.degree());
        self.in_places(&place, state, functions)
    }

    fn in_places(
        &self,
        place: &Places,
        state: &Terms,
        functions: &[Vec<usize>],
    ) -> Result<(Array1<f64>, Array2<f64>), SiError> {
        let mut matrix = place.matrix(functions, state);
        for (k, quanta) in functions.iter().enumerate() {
            let parts = quanta.iter().zip(&self.frequencies);
            let parts: Vec<f64> = parts.map(|(n, w)| w * (*n as f64 + 0.5)).collect();
            matrix[[k, k]] += exact_sum_f64(&parts);
        }
        lapack_symmetric_eigen(matrix)
    }

    fn levels(&self, functions: &[Vec<usize>]) -> Result<Levels, SiError> {
        let place = Places::new(&self.frequencies, functions, self.degree());
        let solve = |state: &Terms| self.in_places(&place, state, functions);
        let (reactant, own) = solve(&self.states[0])?;
        let lowest = reactant[0];
        // No level is below the lowest energy of its surface.
        if lowest.is_nan() || lowest <= 0.0 {
            return Err(SiError::value(BELOW_THE_MINIMUM));
        }
        let (product, other) = solve(&self.states[1])?;
        let constant = self
            .coupling
            .iter()
            .all(|(powers, _)| powers.iter().all(|p| *p == 0));
        let coupled = match constant {
            true => {
                let parts: Vec<f64> = self.coupling.iter().map(|(_, c)| *c).collect();
                own * exact_sum_f64(&parts)
            }
            false => own.dot(&place.matrix(functions, &self.coupling)),
        };
        let mut squares = coupled.dot(&other.t());
        squares.mapv_inplace(|own| own * own);
        Ok(Levels {
            reactant: reactant - lowest,
            product: product - lowest,
            squares,
        })
    }

    /// When `C` comes back after its first decay. The return needs functions that reach the far side
    /// of the product, and the rate does not. So the basis with the `levels` grows on until three of
    /// them have the same return. `None` when they have none or do not agree on it.
    fn comes_back(
        &self,
        mut levels: Levels,
        mut limit: f64,
        functions: usize,
        beta: f64,
    ) -> Result<Option<Return>, SiError> {
        let mut found = Vec::new();
        let mut least = GROWTH * functions as f64;
        loop {
            let Some(back) = levels.comes_back(beta) else {
                return Ok(None);
            };
            found.push(back);
            if let Some(back) = same_return(&found) {
                return Ok(Some(back));
            }
            let functions = loop {
                limit *= LIMIT_STEP;
                let functions = self.functions(limit, MOST_FOR_RETURN);
                if functions.len() > MOST_FOR_RETURN {
                    return Ok(None);
                }
                if functions.len() as f64 >= least {
                    break functions;
                }
            };
            least = GROWTH * functions.len() as f64;
            levels = self.levels(&functions)?;
        }
    }

    fn degree(&self) -> usize {
        let terms = self.states.iter().flatten().chain(&self.coupling);
        let powers = terms.flat_map(|(powers, _)| powers.iter().copied());
        powers.max().unwrap_or(0)
    }
}

/// `<m| q^p |n>` of each vibration.
struct Places {
    /// By the coordinate and the power, each with its row length.
    powers: Vec<Vec<Vec<f64>>>,
    lengths: Vec<usize>,
}

impl Places {
    fn new(frequencies: &[f64], functions: &[Vec<usize>], degree: usize) -> Self {
        let mut lengths = Vec::new();
        let powers = frequencies.iter().enumerate().map(|(i, frequency)| {
            // The products through higher functions are complete with `degree` more of them.
            let most = functions.iter().map(|quanta| quanta[i]).max().unwrap_or(0);
            let n = most + degree + 1;
            lengths.push(n);
            let step = |k: usize| (k as f64 / (2.0 * frequency)).sqrt();
            let mut powers = vec![vec![0.0; n * n]; degree + 1];
            for k in 0..n {
                powers[0][k * n + k] = 1.0;
            }
            for p in 1..=degree {
                let (below, own) = powers.split_at_mut(p);
                let below = &below[p - 1];
                for row in 0..n {
                    for k in 0..n {
                        let left = if k > 0 {
                            below[row * n + k - 1] * step(k)
                        } else {
                            0.0
                        };
                        let right = match k + 1 < n {
                            true => below[row * n + k + 1] * step(k + 1),
                            false => 0.0,
                        };
                        own[0][row * n + k] = left + right;
                    }
                }
            }
            powers
        });
        let powers = powers.collect();
        Self { powers, lengths }
    }

    fn matrix(&self, functions: &[Vec<usize>], terms: &Terms) -> Array2<f64> {
        let n = functions.len();
        let degree = |powers: &Vec<usize>| powers.iter().sum::<usize>();
        let farthest = terms.iter().map(|(powers, _)| degree(powers)).max();
        let farthest = farthest.unwrap_or(0);
        let mut matrix = Array2::zeros((n, n));
        for (k, bra) in functions.iter().enumerate() {
            for (l, ket) in functions.iter().enumerate().take(k + 1) {
                let away = bra
                    .iter()
                    .zip(ket)
                    .map(|(a, b)| a.abs_diff(*b))
                    .sum::<usize>();
                if away > farthest {
                    continue;
                }
                let part = |(powers, coefficient): &(Vec<usize>, f64)| {
                    let factors = powers.iter().enumerate().map(|(i, power)| {
                        self.powers[i][*power][bra[i] * self.lengths[i] + ket[i]]
                    });
                    coefficient * factors.product::<f64>()
                };
                let value: f64 = terms.iter().map(part).sum();
                matrix[[k, l]] = value;
                matrix[[l, k]] = value;
            }
        }
        matrix
    }
}

/// The quadratic surface whose vibrations are the functions for the levels of a reactant.
pub(super) struct Center {
    /// From the minimum of the reactant, mass-weighted.
    pub place: Vec<f64>,
    /// Row-major and mass-weighted.
    pub hessian: Vec<f64>,
}

/// The levels of a reactant in two or three coordinates with their functions.
pub(super) struct ReactantLevels {
    /// Above the minimum, in ascending order and below `top`.
    pub energies: Vec<f64>,
    pub top: f64,
    /// Where the functions have their middle, from the minimum of the reactant and mass-weighted.
    middle: Vec<f64>,
    frequencies: Vec<f64>,
    /// Row-major, with a column for each vibration.
    directions: Vec<f64>,
    functions: Vec<Vec<usize>>,
    /// The levels in the functions, with a column for each level.
    vectors: Mat<f64>,
}

impl ReactantLevels {
    /// The levels below `top` in the functions up to `limit` above the lowest one, but in at most
    /// `most` of them. The functions are the vibrations of `center`, or those of the reactant at its
    /// `minimum`.
    pub fn new(
        reactant: &Polynomial,
        masses: &[f64],
        minimum: &[f64],
        center: Option<&Center>,
        top: f64,
        limit: Option<f64>,
        most: usize,
    ) -> Result<Self, SiError> {
        let (middle, hessian) = match center {
            Some(center) => (center.place.clone(), center.hessian.clone()),
            None => {
                let hessian = row_major(&mass_weighted(&reactant.hessian(minimum), masses)?);
                (vec![0.0; masses.len()], hessian)
            }
        };
        let (_, directions) = linalg::eigh(&hessian, masses.len())?;
        let place = middle.iter().zip(masses).zip(minimum);
        let place: Vec<f64> = place.map(|((q, mass), x)| x + q / mass.sqrt()).collect();
        let own = Vibrations::around([reactant; 2], reactant, masses, &place, &hessian)?;
        let volume: f64 = own.frequencies.iter().product();
        let largest = match masses.len() {
            2 => (2.0 * most as f64 * volume).sqrt(),
            _ => (6.0 * most as f64 * volume).cbrt(),
        };
        let mut limit = limit.map_or(largest, |limit| limit.min(largest));
        let mut functions = own.functions(limit, most);
        while functions.len() > most {
            limit *= 0.98;
            functions = own.functions(limit, most);
        }
        let (energies, vectors) = own.of_state(&own.states[0], &functions)?;
        let above = reactant.energy(&place) - reactant.energy(minimum);
        let energies: Vec<f64> = energies.iter().map(|own| own + above).collect();
        if energies.is_empty() || energies[0].is_nan() || energies[0] <= 0.0 {
            return Err(SiError::value(BELOW_THE_MINIMUM));
        }
        let energies: Vec<f64> = energies.into_iter().take_while(|own| *own < top).collect();
        Ok(Self {
            vectors: Mat::from_fn(functions.len(), energies.len(), |k, n| vectors[[n, k]]),
            energies,
            top,
            middle,
            frequencies: own.frequencies,
            directions,
            functions,
        })
    }

    /// The functions of the levels at `places`, in mass-weighted coordinates from the minimum. A
    /// column for each level. Two coordinates leave the third one zero.
    pub fn at(&self, places: &[[f64; 3]]) -> Mat<f64> {
        let d = self.frequencies.len();
        let most = |i: usize| self.functions.iter().map(|own| own[i]).max().unwrap_or(0);
        let own: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                let along = |place: &[f64; 3]| {
                    let parts = place.iter().take(d).enumerate();
                    parts
                        .map(|(j, x)| (x - self.middle[j]) * self.directions[j * d + i])
                        .sum()
                };
                let values = places.iter().map(along);
                values
                    .flat_map(|q: f64| hermite_functions(q, self.frequencies[i], most(i)))
                    .collect()
            })
            .collect();
        let lengths: Vec<usize> = (0..d).map(|i| most(i) + 1).collect();
        let values = Mat::from_fn(places.len(), self.functions.len(), |j, k| {
            let quanta = self.functions[k].iter().enumerate();
            quanta
                .map(|(i, n)| own[i][j * lengths[i] + n])
                .product::<f64>()
        });
        let mut levels = Mat::zeros(places.len(), self.energies.len());
        let (values, vectors) = (values.as_ref(), self.vectors.as_ref());
        matmul(
            levels.as_mut(),
            Accum::Replace,
            values,
            vectors,
            1.0,
            Par::Seq,
        );
        levels
    }
}

/// The functions of a vibration with 0 to `most` quanta at `q`.
fn hermite_functions(q: f64, frequency: f64, most: usize) -> Vec<f64> {
    let x = frequency.sqrt() * q;
    // The exponential comes last, because it can be zero where a high function is not.
    let mut own = vec![(frequency / PI).powf(0.25)];
    let mut logs = vec![0.0];
    let mut below = 0.0;
    let mut log = 0.0;
    for n in 1..=most {
        let step = 2.0 / n as f64;
        let mut next = step.sqrt() * x * own[n - 1] - (1.0 - 0.5 * step).sqrt() * below;
        below = own[n - 1];
        if next.abs() > 1e100 {
            next *= 1e-100;
            below *= 1e-100;
            log += 100.0 * std::f64::consts::LN_10;
        }
        own.push(next);
        logs.push(log);
    }
    let decay = 0.5 * x * x;
    own.iter()
        .zip(logs)
        .map(|(own, log)| own * exp_certified(log - decay))
        .collect()
}

impl Levels {
    /// `ln C(s)`.
    fn log_at(&self, s: f64, beta: f64) -> f64 {
        let weights = self
            .reactant
            .mapv(|level| exp_certified(-(beta - s) * level));
        let powers = self.product.mapv(|level| -s * level);
        let top = powers.fold(f64::NEG_INFINITY, |a, b| a.max(*b));
        let passed = self
            .squares
            .dot(&powers.mapv(|power| exp_certified(power - top)));
        ln_certified(weights.dot(&passed)) + top
    }

    /// The `s` at which `C` is smallest, or zero where it rises from there on. A finite basis has no
    /// function before zero.
    fn smallest(&self, beta: f64) -> f64 {
        let log_at = |s: f64| self.log_at(s, beta);
        if log_at(1e-3 * beta) > log_at(0.0) {
            return 0.0;
        }
        let (mut low, mut high) = (0.0, LAST_SHARE * beta);
        for _ in 0..30 {
            let third = (high - low) / 3.0;
            match log_at(low + third) < log_at(high - third) {
                true => high -= third,
                false => low += third,
            }
        }
        0.5 * (low + high)
    }

    fn in_basis(&self, functions: usize, beta: f64) -> InBasis {
        let s = self.smallest(beta);
        let middle = self.on_line(s, beta);
        // In units of the time over which the function decays, as a cold reactant has a `beta` that
        // is much longer.
        let away = (0.05 * beta).min(0.25 / middle.width);
        let beside = match away < LAST_SHARE * beta - s {
            true => [s - away, s + away],
            false => [s - 2.0 * away, s - away],
        };
        let [first, second] = beside.map(|s| self.on_line(s, beta).integral);
        let all = first.zip(second).zip(middle.integral);
        let all = all.map(|((first, second), own)| [first, second, own]);
        let least = |of: fn(&Integral) -> f64, all: &[Integral; 3]| {
            all.iter().map(of).fold(f64::INFINITY, f64::min)
        };
        let most = |of: fn(&Integral) -> f64, all: &[Integral; 3]| {
            all.iter().map(of).fold(f64::NEG_INFINITY, f64::max)
        };
        let integral = all.and_then(|all| {
            let best = all.iter().min_by(|a, b| a.rest.total_cmp(&b.rest))?;
            Some(Integral {
                rise: most(|own| own.rise, &all),
                ..*best
            })
        });
        InBasis {
            functions,
            line: OnLine { integral, ..middle },
            spread: all.map_or(0.0, |all| {
                most(|own| own.log, &all) - least(|own| own.log, &all)
            }),
        }
    }

    fn trace(&self, s: f64, beta: f64) -> Trace {
        let partition = self
            .reactant
            .mapv(|level| exp_certified(-beta * level))
            .sum();
        let largest = |of: &Array1<f64>| of.fold(f64::NEG_INFINITY, |a, b| a.max(*b));
        let kept = |of: &Array1<f64>, share: f64| -> Vec<usize> {
            let least = share * largest(of);
            let places = of.iter().enumerate();
            places
                .filter(|(_, own)| **own > least)
                .map(|(i, _)| i)
                .collect()
        };
        let weights = self
            .reactant
            .mapv(|level| exp_certified(-(beta - s) * level));
        let rows = kept(&weights, NO_WEIGHT[0]);
        let weights = weights.select(Axis(0), &rows);
        let powers = self.product.mapv(|level| -s * level);
        let top = largest(&powers);
        let powers = powers.mapv(|power| exp_certified(power - top));
        let squares = self.squares.select(Axis(0), &rows);
        let columns = kept(&(&weights.dot(&squares) * &powers), NO_WEIGHT[1]);
        let mut parts = squares.select(Axis(1), &columns);
        parts *= &powers.select(Axis(0), &columns);
        parts *= &weights.insert_axis(Axis(1));
        let reactant = self.reactant.select(Axis(0), &rows);
        let product = self.product.select(Axis(0), &columns);

        let (by_row, by_column) = (parts.sum_axis(Axis(1)), parts.sum_axis(Axis(0)));
        let start = by_row.sum();
        let mean = (by_row.dot(&reactant) - by_column.dot(&product)) / start;
        let square = |(row, own): (ndarray::ArrayView1<f64>, &f64)| -> f64 {
            let gaps = row.iter().zip(&product);
            gaps.map(|(part, other)| part * (own - other - mean).powi(2))
                .sum()
        };
        let width = (parts.outer_iter().zip(&reactant).map(square).sum::<f64>() / start).sqrt();
        let log_start = ln_certified(start / partition) + top;

        Trace {
            parts,
            reactant,
            product,
            start,
            log_start,
            width,
        }
    }

    /// The integral along `s + i t` to the first smallest `|C|` below [`DIED_OUT`].
    fn on_line(&self, s: f64, beta: f64) -> OnLine {
        let trace = self.trace(s, beta);
        let (log_start, width) = (trace.log_start, trace.width);
        let step = trace.step();
        let (mut real, mut sizes): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        let mut end = None;
        while end.is_none() && sizes.len() < MOST_TIMES {
            trace.go_on(&mut real, &mut sizes);
            end = first_decay(&sizes);
        }
        let smallest = sizes.iter().copied().fold(f64::INFINITY, f64::min);
        let integral = end.and_then(|end| {
            let sum = exact_sum_f64(&real[..=end]) - 0.5 * (real[0] + real[end]);
            let integral = 2.0 * step * sum;
            let mut lowest = f64::INFINITY;
            let rises = sizes[..=end].iter().map(|size| {
                lowest = lowest.min(*size);
                size - lowest
            });
            (integral > 0.0).then(|| Integral {
                log: ln_certified(integral) + log_start,
                rest: sizes[end] / (integral * width),
                rise: rises.fold(0.0, f64::max),
            })
        });
        OnLine {
            log_descent: log_start + 0.5 * ln_certified(2.0 * PI) - ln_certified(width),
            width,
            smallest,
            integral,
        }
    }

    /// The first return on the line where `C` is smallest.
    fn comes_back(&self, beta: f64) -> Option<Return> {
        let trace = self.trace(self.smallest(beta), beta);
        let (mut real, mut sizes) = (Vec::new(), Vec::new());
        while sizes.len() < MOST_TIMES {
            trace.go_on(&mut real, &mut sizes);
            let back = first_decay(&sizes).and_then(|end| first_return(&sizes, end));
            if let Some((place, size)) = back {
                let time = place * trace.step();
                return Some(Return { time, size });
            }
        }
        None
    }
}

/// `C(s + i t)` on one line, with the levels that count.
struct Trace {
    /// Parts of `C` at the start, by the levels of the reactant and of the product.
    parts: Array2<f64>,
    reactant: Array1<f64>,
    product: Array1<f64>,
    start: f64,
    log_start: f64,
    /// Width of the energy gap.
    width: f64,
}

impl Trace {
    fn step(&self) -> f64 {
        TIME_STEP / self.width
    }

    /// Adds the next [`TIMES`] real parts and sizes, over the value at the start.
    fn go_on(&self, real: &mut Vec<f64>, sizes: &mut Vec<f64>) {
        let first = sizes.len();
        let turned = |levels: &Array1<f64>, of: fn(f64) -> f64| {
            Array2::from_shape_fn((TIMES, levels.len()), |(k, i)| {
                of((first + k) as f64 * self.step() * levels[i])
            })
        };
        let [cosines, sines] = [f64::cos, f64::sin];
        let [even, odd] = [cosines, sines].map(|of| turned(&self.reactant, of).dot(&self.parts));
        let [cosine, sine] = [cosines, sines].map(|of| turned(&self.product, of));
        let value = &even * &cosine + &odd * &sine;
        let other = &odd * &cosine - &even * &sine;
        let (value, other) = (value.sum_axis(Axis(1)), other.sum_axis(Axis(1)));
        for (value, other) in value.iter().zip(&other) {
            real.push(value / self.start);
            sizes.push(value.hypot(*other) / self.start);
        }
    }
}

/// Place of the first smallest value below [`DIED_OUT`]. `None` where the values end before it.
fn first_decay(sizes: &[f64]) -> Option<usize> {
    let mut place = sizes.iter().position(|size| *size < DIED_OUT)?;
    while *sizes.get(place + 1)? < sizes[place] && sizes[place] > GONE {
        place += 1;
    }
    Some(place)
}

/// Place and size of the top of the first return above [`RETURNED`] behind `end`, on a parabola
/// through the largest value and its neighbours. `None` where the values end before they have fallen
/// to half of it.
fn first_return(sizes: &[f64], end: usize) -> Option<(f64, f64)> {
    let mut largest = end + sizes[end..].iter().position(|size| *size > RETURNED)?;
    for (place, size) in sizes.iter().enumerate().skip(largest) {
        if *size > sizes[largest] {
            largest = place;
        }
        if *size < 0.5 * sizes[largest] {
            let [before, top, after] = [largest - 1, largest, largest + 1].map(|k| sizes[k]);
            let away = 0.5 * (after - before) / (2.0 * top - before - after);
            return Some((largest as f64 + away, top + 0.25 * away * (after - before)));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden_workflow::correlation::Correlation;

    const MASSES: [f64; 3] = [1_837.0, 3_671.0, 21_875.0];
    /// Hessians in Hartree per square bohr.
    const REACTANT: [[f64; 3]; 3] = [[0.16, 0.05, -0.02], [0.05, 0.3, 0.04], [-0.02, 0.04, 0.5]];
    const PRODUCT: [[f64; 3]; 3] = [[0.1, 0.02, 0.01], [0.02, 0.24, -0.03], [0.01, -0.03, 0.6]];
    const MINIMUM: [f64; 3] = [0.1, -0.2, 0.05];

    /// A quadratic state with an energy and a gradient at [`MINIMUM`].
    fn quadratic(energy: f64, gradient: [f64; 3], hessian: [[f64; 3]; 3]) -> Polynomial {
        let mut terms = vec![(energy, vec![])];
        for i in 0..3 {
            let slope: f64 = (0..3).map(|j| hessian[i][j] * MINIMUM[j]).sum();
            terms.push((gradient[i] - slope, vec![(i, 1)]));
            terms[0].0 += (0.5 * slope - gradient[i]) * MINIMUM[i];
            terms.push((0.5 * hessian[i][i], vec![(i, 2)]));
            for j in 0..i {
                terms.push((hessian[i][j], vec![(j, 1), (i, 1)]));
            }
        }
        Polynomial::of_terms(&terms)
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12 * a.abs().max(1.0), "{a} and {b}");
    }

    #[test]
    fn a_turned_polynomial_has_the_same_energies() {
        let state = Polynomial::of_terms(&[
            (0.3, vec![]),
            (-0.7, vec![(1, 1)]),
            (1.1, vec![(0, 3), (1, 1)]),
            (0.4, vec![(1, 4)]),
        ]);
        let (origin, directions) = ([0.4, -0.3], [0.8, 0.5, -0.6, 1.2]);
        let terms = state.turned(&origin, &directions);
        for q in [[0.0, 0.0], [0.3, -0.9], [-1.1, 0.2]] {
            let x: Vec<f64> = (0..2)
                .map(|i| origin[i] + directions[2 * i] * q[0] + directions[2 * i + 1] * q[1])
                .collect();
            let of = |(powers, own): &(Vec<usize>, f64)| {
                own * q[0].powi(powers[0] as i32) * q[1].powi(powers[1] as i32)
            };
            close(terms.iter().map(of).sum(), state.energy(&x));
        }
    }

    /// The correlation function of quadratic states is known in any number of coordinates.
    #[test]
    fn quadratic_states_have_the_rate_of_their_closed_form() {
        let coupling = Polynomial::of_terms(&[(1.0, vec![])]);
        let reactant = quadratic(0.0, [0.0; 3], REACTANT);
        for (energy, gradient, beta) in [
            (0.02, [-0.09, 0.05, 0.12], 400.0),
            (0.02, [-0.09, 0.05, 0.12], 900.0),
            (-0.045, [-0.05, 0.03, 0.08], 500.0),
        ] {
            let product = quadratic(energy, gradient, PRODUCT);
            let own = coupled_rate(
                [&reactant, &product],
                &coupling,
                &MASSES,
                &MINIMUM,
                0.01,
                beta,
            )
            .unwrap();
            let scaled = |state: &Polynomial| {
                let local = state.local(&MINIMUM);
                let hessian = row_major(&mass_weighted(&local.hessian, &MASSES).unwrap());
                let per_mass = local.gradient.iter().zip(&MASSES);
                let gradient: Vec<f64> = per_mass.map(|(g, mass)| g / mass.sqrt()).collect();
                (local.energy, gradient, hessian)
            };
            let scaled = [scaled(&reactant), scaled(&product)];
            let surfaces = scaled.each_ref().map(|(e, g, h)| (*e, &g[..], &h[..]));
            let exact = Correlation::new(surfaces, beta).unwrap();
            let (squares, _) = linalg::eigh(&scaled[0].2, 3).unwrap();
            let level = |square: &f64| -(2.0 * (0.5 * beta * square.sqrt()).sinh()).ln();
            let partition: f64 = squares.iter().map(level).sum();
            let exact = exact.log_first_pass().unwrap() - partition;
            let away = (own.log - exact).abs();
            assert!(away < own.log_error() && away < 0.01, "{own:?} and {exact}");
        }
    }

    #[test]
    fn the_first_return_is_found_behind_the_first_decay() {
        let size = |k: usize| {
            let top = |at: f64, size: f64| size * (-((k as f64 - at) / 8.0).powi(2)).exp();
            top(0.0, 1.0) + top(70.3, 0.4) + top(120.0, 0.6)
        };
        let sizes: Vec<f64> = (0..200).map(size).collect();
        let end = first_decay(&sizes).unwrap();
        let (place, top) = first_return(&sizes, end).unwrap();
        assert!((place - 70.3).abs() < 0.01 && (top - 0.4).abs() < 1e-3);
        // The top may be higher where the values end.
        assert!(first_return(&sizes[..75], end).is_none());
        let small: Vec<f64> = sizes[..100].iter().map(|size| 0.1 * size).collect();
        assert!(first_return(&small, end).is_none());
    }

    /// `C` comes back from the end of the basis later in each larger one.
    #[test]
    fn a_return_that_moves_with_the_basis_is_none() {
        let of = |times: [f64; 4]| times.map(|time| Return { time, size: 0.9 });
        assert_eq!(same_return(&of([15.1, 15.6, 16.2, 16.8])), None);
        let found = of([15.1, 18.9, 19.0, 19.1]);
        assert_eq!(same_return(&found), Some(found[3]));
        assert_eq!(same_return(&found[2..]), None);
    }

    #[test]
    fn a_reactant_below_its_minimum_has_no_rate() {
        let coupling = Polynomial::of_terms(&[(1.0, vec![])]);
        let mut terms = vec![(0.1, vec![(0, 2)]), (0.1, vec![(1, 2)])];
        let product = Polynomial::of_terms(&[(0.02, vec![]), (-0.1, vec![(0, 1)])]);
        terms.extend([(-0.3, vec![(0, 3)]), (0.2, vec![(0, 4)])]);
        let reactant = Polynomial::of_terms(&terms);
        let masses = [21_875.0; 2];
        let rate = coupled_rate(
            [&reactant, &product],
            &coupling,
            &masses,
            &[0.0; 2],
            0.01,
            1_000.0,
        );
        assert!(rate
            .unwrap_err()
            .to_string()
            .contains("below the minimum of the file"));
    }
}
