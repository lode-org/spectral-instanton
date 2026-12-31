//! Golden-rule rate of a straight molecule of three atoms from the levels of its bonds and bends.
//!
//! The atoms move along the axis, `s_1` and `s_2` being the distances along it, and by `r` across
//! it along the bend of the reactant, all with a constant kinetic energy. Of the energies only the
//! lengths of the bonds and the angle count, so they depend on `q = r^2`. At each pair `s_1, s_2`
//! the bend has a few levels for each of its angular momenta `l`, and with these both states are
//! matrices with the levels `E_i` and `F_j`. The rate for one hartree of coupling is
//! ```text
//! k Z = int sum_ij exp(-(beta - s - i t) E_i) <i|j>^2 exp(-(s + i t) F_j) dt,   hbar = 1,
//! ```
//! up to the first decay of the sum. The turn of the molecule adds the energy of a rotor that has
//! the moment of inertia of each place, and the mean over its energies is the factor of the turn.

use std::collections::HashMap;

use ndarray::{s, Array1, Array2, Axis};
use serde::Serialize;

use super::*;
use crate::hpc::lapack_symmetric_eigen;

/// Energy above the crossing with its zero-point energy up to which the places count, in hartree.
const ROOM: f64 = 0.036;
/// Energy above that up to which a place has levels of the bend, and to which it belongs to the
/// region of a state.
const BENDS_ABOVE: f64 = 0.035;
const REGION_ABOVE: f64 = 0.03;
/// Room of the region that is asked before the energies between its places are known.
const REGION_MARGIN: f64 = 0.015;
/// Levels of the bend at a place, and the fewer ones that show what more would change.
const BENDS: [usize; 2] = [6, 4];
/// Degree of the polynomial in both distances, the lower one that shows its error, and the largest
/// power of the second distance.
const DEGREES: [usize; 2] = [8, 6];
const MOST_OF_SECOND: usize = 6;
/// Distances from the axis at which the states are asked, in widths of the bend of the reactant.
const ACROSS: [f64; 2] = [1.5, 3.0];
/// Least slope by `q` behind the last of them, over that of the reactant at its minimum.
const RISE: f64 = 0.1;
/// Largest energy of the bend at a place.
const HIGHEST_BEND: f64 = 0.3;
/// Functions of the bend, and of the second distance.
const RADIAL: usize = 24;
const SECOND: usize = 10;
/// The first distance reaches from here before the minimum to there behind the crossing, in bohr.
const BEFORE: f64 = 1.0;
const BEHIND: f64 = 3.5;
const SHORTEST: f64 = 0.4;
/// Steps of the scans along both distances.
const SCAN: [f64; 2] = [0.3, 0.06];
/// Points for each half wave of the largest momentum.
const POINTS: f64 = 1.2;
/// Largest angular momentum of the bend, and the part of the partition function that ends the sum.
const MOST_MOMENTA: usize = 60;
const LAST_PART: f64 = 1e-4;
/// Most places of a state. The time grows with their third power, and heavier atoms have more.
const MOST_PLACES: usize = 700;
/// Reactant levels up to this many `k_B T`.
const REACTANT: f64 = 45.0;
/// Width of the bins of the energy gap, in hartree.
const BIN: f64 = 1e-5;
/// Steps of the time in one width of the decay, and the widths between which the integral ends.
const TIME_STEPS: usize = 40;
const ENDS: [f64; 2] = [5.5, 7.0];
/// Energies of the rotor in `k_B T` of the warmest temperature, and the largest factor between the
/// temperatures that share them.
const TURNS: [f64; 4] = [0.0, 0.6, 2.0, 5.0];
const SHARED: f64 = 2.6;
/// Places and weights of the integral with `exp(-x)`.
const LAGUERRE: [[f64; 2]; 5] = [
    [0.263_560_319_718_141, 0.521_755_610_582_809],
    [1.413_403_059_106_517, 0.398_666_811_083_176],
    [3.596_425_771_040_722, 0.075_942_449_681_708],
    [7.085_810_005_858_838, 0.003_611_758_679_922],
    [12.640_800_844_275_783, 0.000_023_369_972_386],
];
/// Part of the error that is always there: the range of the energies and the constant kinetic
/// energy.
const LEAST_ERROR: f64 = 0.05;

/// Energies of the reactant and of the product, from the minimum of the reactant, at the distances
/// along the axis and the square of the one across it.
type Ask<'a> = dyn FnMut(usize, [f64; 3]) -> Result<f64, SiError> + 'a;

/// Three atoms on a line. The first distance is the one that opens.
#[derive(Clone, Debug)]
struct Line {
    masses: [f64; 3],
    minimum: [f64; 2],
    crossing: [f64; 2],
    /// Curvature of the reactant by the bend at its minimum.
    bend: f64,
}

/// The rate at a temperature for a coupling of one hartree, in atomic units.
#[derive(Clone, Copy, Debug)]
struct OfLevels {
    log: f64,
    /// What fewer levels of the bend, a lower degree and another end of the integral change.
    parts: [f64; 3],
}

/// The rate from the levels in a row, with the instanton beside it, or why the row has none.
#[derive(Clone, Debug, Default, Serialize)]
pub struct StraightLevelsRecord {
    /// `ln k` of the instanton and its error.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_instanton_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_instanton_rate_error: Option<f64>,
    /// Status and warning that the row would have without the levels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instanton_status: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instanton_warning: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instanton_refusal: Option<Refusal>,
    /// Energies of both states that the levels of all rows are made of.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energies: Option<usize>,
    /// Parts of `ln_rate_error`: what fewer levels of the bend, a polynomial of a lower degree and
    /// another end of the integral change.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_change_by_bends: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_change_by_degree: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ln_change_by_end: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<Refusal>,
}

impl Line {
    /// Places along the axis from the centre of mass.
    fn places(&self, [first, second]: [f64; 2]) -> [f64; 3] {
        let along = [-first, 0.0, second];
        let mass: f64 = self.masses.iter().sum();
        let centre = exact_dot_f64(&self.masses, &along) / mass;
        along.map(|z| z - centre)
    }

    /// Shift of each atom across the axis along the bend, for a mass-weighted length of one.
    fn across(&self) -> [f64; 3] {
        let roots = self.masses.map(f64::sqrt);
        let places = self.places(self.minimum);
        let turned: [f64; 3] = std::array::from_fn(|i| roots[i] * places[i]);
        let vector: [f64; 3] = std::array::from_fn(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            roots[j] * turned[k] - roots[k] * turned[j]
        });
        let norm = blue_norm2(&vector);
        std::array::from_fn(|i| vector[i] / norm / roots[i])
    }

    /// Inverse masses of both distances.
    fn inverse(&self) -> [[f64; 2]; 2] {
        let [a, b, c] = self.masses.map(|mass| 1.0 / mass);
        [[a + b, -b], [-b, b + c]]
    }

    /// Energy of a rotor that has the energy one at the minimum.
    fn turn(&self, place: [f64; 2]) -> f64 {
        let own = self.places(self.minimum);
        let with =
            |other: [f64; 3]| -> f64 { (0..3).map(|i| self.masses[i] * own[i] * other[i]).sum() };
        (with(own) / with(self.places(place))).powi(2)
    }
}

/// A state along the axis and across it, from a polynomial at each distance from the axis.
#[derive(Clone, Debug)]
struct Surface2 {
    middle: [f64; 2],
    half: [f64; 2],
    powers: Vec<[usize; 2]>,
    /// Coefficients of the energy, and of what the powers one and two of `q` have.
    terms: [Vec<f64>; 3],
}

/// Chebyshev polynomials up to `degree`.
fn chebyshev(x: f64, degree: usize) -> Vec<f64> {
    let mut found = vec![1.0, x];
    for k in 2..=degree {
        found.push(2.0 * x * found[k - 1] - found[k - 2]);
    }
    found
}

fn powers_of(degree: usize) -> Vec<[usize; 2]> {
    let all = (0..=degree).flat_map(|i| (0..=degree - i).map(move |j| [i, j]));
    all.filter(|[_, j]| *j <= MOST_OF_SECOND).collect()
}

/// As many of the rows as they have entries, each the farthest from the span of those before it.
fn farthest_rows(rows: &[Vec<f64>]) -> Result<Vec<usize>, SiError> {
    let count = rows.first().map_or(0, Vec::len);
    let mut left = rows.to_vec();
    let mut picked = Vec::with_capacity(count);
    for _ in 0..count {
        let sizes = left.iter().map(|row| blue_norm2(row));
        let best = sizes.enumerate().max_by(|a, b| a.1.total_cmp(&b.1));
        let (place, size) = best.filter(|(_, size)| *size > 1e-12).ok_or_else(|| {
            SiError::value("the region of a state has too few places for a polynomial")
        })?;
        let unit: Vec<f64> = left[place].iter().map(|x| x / size).collect();
        for row in &mut left {
            let share = exact_dot_f64(row, &unit);
            row.iter_mut().zip(&unit).for_each(|(x, u)| *x -= share * u);
        }
        left[place].iter_mut().for_each(|x| *x = 0.0);
        picked.push(place);
    }
    Ok(picked)
}

impl Surface2 {
    fn row(&self, place: [f64; 2]) -> Vec<f64> {
        let degree = self.powers.iter().flatten().copied().max().unwrap_or(0);
        let [first, second] =
            [0, 1].map(|i| chebyshev((place[i] - self.middle[i]) / self.half[i], degree.max(1)));
        (self.powers.iter())
            .map(|[i, j]| first[*i] * second[*j])
            .collect()
    }

    /// Energy on the axis, and the factors of `q` and `q^2`.
    fn at(&self, place: [f64; 2]) -> [f64; 3] {
        let row = self.row(place);
        self.terms.each_ref().map(|own| exact_dot_f64(own, &row))
    }

    /// The polynomial of `degree` through `values` at some of `places`.
    fn through(
        places: &[[f64; 2]],
        degree: usize,
        mut values: impl FnMut([f64; 2]) -> Result<[f64; 3], SiError>,
    ) -> Result<Self, SiError> {
        let ends = [0, 1].map(|i| {
            let all = places.iter().map(|place| place[i]);
            all.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], x| {
                [low.min(x), high.max(x)]
            })
        });
        let mut own = Self {
            middle: ends.map(|[low, high]| 0.5 * (low + high)),
            half: ends.map(|[low, high]| (0.5 * (high - low)).max(1e-6)),
            powers: powers_of(degree),
            terms: Default::default(),
        };
        let rows: Vec<Vec<f64>> = places.iter().map(|place| own.row(*place)).collect();
        let used = farthest_rows(&rows)?;
        let found: Result<Vec<[f64; 3]>, SiError> =
            used.iter().map(|i| values(places[*i])).collect();
        let found = found?;
        let matrix: Vec<f64> = used.iter().flat_map(|i| rows[*i].clone()).collect();
        for (k, terms) in own.terms.iter_mut().enumerate() {
            let right: Vec<f64> = found.iter().map(|values| values[k]).collect();
            *terms = crate::linalg::solve(&matrix, used.len(), &right)?;
        }
        Ok(own)
    }

    /// The polynomial through energies of `state`.
    fn asked(
        state: usize,
        places: &[[f64; 2]],
        squares: [f64; 2],
        ask: &mut Ask<'_>,
    ) -> Result<Self, SiError> {
        Self::through(places, DEGREES[0], |[first, second]| {
            let mut at = |q: f64| ask(state, [first, second, q]);
            let axis = at(0.0)?;
            let [near, far] = [at(squares[0])?, at(squares[1])?];
            let [near, far] = [(near, squares[0]), (far, squares[1])].map(|(e, q)| (e - axis) / q);
            let bend = (far - near) / (squares[1] - squares[0]);
            Ok([axis, near - bend * squares[0], bend])
        })
    }
}

/// Functions of the harmonic oscillator with the width of `w` at their own places, with `d / dx` and
/// `d^2 / dx^2` with a minus.
fn oscillator(n: usize, w: f64) -> Result<(Vec<f64>, [Array2<f64>; 2]), SiError> {
    let step = |k: usize| (0.5 * k as f64).sqrt();
    let whole = n + 2;
    let mut place = Array2::<f64>::zeros((n, n));
    let mut slope = Array2::<f64>::zeros((whole, whole));
    for k in 1..whole {
        if k < n {
            place[[k, k - 1]] = step(k) / w.sqrt();
            place[[k - 1, k]] = step(k) / w.sqrt();
        }
        slope[[k - 1, k]] = step(k) * w.sqrt();
        slope[[k, k - 1]] = -step(k) * w.sqrt();
    }
    let (places, vectors) = lapack_symmetric_eigen(place)?;
    let bent = -slope.dot(&slope);
    let turned = |of: Array2<f64>| vectors.dot(&of.slice(s![..n, ..n])).dot(&vectors.t());
    Ok((places.to_vec(), [turned(slope), turned(bent)]))
}

/// `d^2 / dx^2` with a minus of functions at equal steps, and `d / dx`.
fn at_equal_steps(n: usize, step: f64) -> [Array2<f64>; 2] {
    let of = |same: f64, other: fn(f64) -> f64| {
        Array2::from_shape_fn((n, n), |(i, j)| {
            let away = i as f64 - j as f64;
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            match i == j {
                true => same,
                false => sign * other(away),
            }
        })
    };
    [
        of(PI * PI / 3.0, |x| 2.0 / (x * x)) / (step * step),
        of(0.0, |x| 1.0 / x) / step,
    ]
}

/// Bend functions of one angular momentum: places in `q`, each function there, and the kinetic
/// energy.
struct Radial {
    squares: Vec<f64>,
    functions: Array2<f64>,
    kinetic: Array2<f64>,
}

impl Radial {
    fn new(momentum: usize, bend: f64) -> Result<Self, SiError> {
        let (n, w) = (2 * RADIAL, bend.sqrt());
        let mut square = Array2::<f64>::zeros((n, n));
        let l = momentum as f64;
        for k in 0..n {
            let own = k as f64;
            square[[k, k]] = (2.0 * own + l + 1.0) / w;
            if k + 1 < n {
                let next = -((own + 1.0) * (own + l + 1.0)).sqrt() / w;
                square[[k, k + 1]] = next;
                square[[k + 1, k]] = next;
            }
        }
        let kept = square.slice(s![..RADIAL, ..RADIAL]);
        let mut kinetic = &kept * (-0.5 * w * w);
        for k in 0..RADIAL {
            kinetic[[k, k]] += w * (2.0 * k as f64 + l + 1.0);
        }
        let (squares, vectors) = lapack_symmetric_eigen(square)?;
        Ok(Self {
            squares: squares.to_vec(),
            functions: vectors.slice(s![.., ..RADIAL]).to_owned(),
            kinetic,
        })
    }
}

/// Places on both distances, and the region of each state among them.
struct Region {
    line: Line,
    places: Vec<[f64; 2]>,
    regions: [Vec<usize>; 2],
    kinetic: [Array2<f64>; 2],
    /// Highest energy with a level, and the lowest one of the product.
    top: f64,
    lowest: f64,
    /// Squares of the distances from the axis that were asked.
    squares: [f64; 2],
    /// By the degree, then by the state.
    surfaces: [[Surface2; 2]; 2],
}

/// Levels of one state for one angular momentum of the bend. The rows of `vectors` have the parts
/// of the bend levels, which are functions of the bend at a place.
struct Levels {
    energies: Array1<f64>,
    at: Vec<usize>,
    bends: Array2<f64>,
    vectors: Array2<f64>,
}

/// How the levels are taken.
#[derive(Clone, Copy)]
struct Taken {
    degree: usize,
    bends: usize,
    /// Energy of the rotor at the minimum.
    turn: f64,
}

/// `ln` of the integral and of the partition function from the energy zero of the surfaces, and how
/// far the end of the integral moves.
type Trace = [f64; 3];

impl Region {
    fn new(line: Line, ask: &mut Ask<'_>) -> Result<Self, SiError> {
        let [[first, between], [_, second]] = line.inverse();
        let bound = |bend: f64| match bend > 0.0 && bend.is_finite() {
            true => Ok(bend),
            false => Err(SiError::value(
                "a bond that has to stay is not bound at the crossing point",
            )),
        };
        // The second bond of both states, each at the first one that it has.
        let mut bond = |state: usize, [own, middle]: [f64; 2]| {
            let step = SCAN[1];
            let mut at = |by: f64| ask(state, [own, middle + by, 0.0]);
            let [low, here, high] = [at(-step)?, at(0.0)?, at(step)?];
            let bend = bound((low + high - 2.0 * here) / (step * step))?;
            let away = 0.5 * (low - high) / step / bend;
            Ok::<_, SiError>((middle + away.clamp(-0.6, 0.6), bend, here))
        };
        let (_, own, _) = bond(0, line.minimum)?;
        let (moved, other, _) = bond(1, line.crossing)?;
        let (_, at_hop, hop) = bond(0, line.crossing)?;
        let width = ((own * other).sqrt() / second).sqrt();
        let middle = 0.5 * (line.minimum[1] + moved);
        let (beside, [slope, bent_second]) = oscillator(SECOND, width)?;
        let top = hop + line.bend.sqrt() + 0.5 * (own * second).sqrt() + ROOM;

        // Both states along the first distance.
        let ends = [
            (line.minimum[0] - BEFORE).max(SHORTEST),
            line.crossing[0] + BEHIND,
        ];
        let steps = ((ends[1] - ends[0]) / SCAN[0]).ceil() as usize;
        let step = (ends[1] - ends[0]) / steps as f64;
        let mut scans: [Vec<f64>; 2] = Default::default();
        let seconds = [line.minimum[1], moved];
        for (state, scan) in scans.iter_mut().enumerate() {
            // From the region outwards, so that no wall is asked far above the top.
            let start = ((line.crossing[0] - ends[0]) / step).round() as usize;
            let mut found = vec![f64::INFINITY; steps + 1];
            for way in [-1_i64, 1] {
                let mut at = start as i64 + i64::from(way > 0);
                while (0..=steps as i64).contains(&at) {
                    let place = ends[0] + at as f64 * step;
                    let energy = ask(state, [place, seconds[state], 0.0])?;
                    found[at as usize] = energy;
                    if energy > top + 2.0 * REGION_ABOVE {
                        break;
                    }
                    at += way;
                }
            }
            *scan = found;
        }
        require_opening(scans[1][steps])?;
        let along = |state: usize, x: f64| {
            let place = ((x - ends[0]) / step).clamp(0.0, steps as f64 - 1e-9);
            let (i, part) = (place as usize, place.fract());
            let [low, high] = [scans[state][i], scans[state][i + 1]];
            match part {
                0.0 => low,
                part => low + part * (high - low),
            }
        };
        let least = |scan: &Vec<f64>| scan.iter().copied().fold(f64::INFINITY, f64::min);
        let lowest = least(&scans[1]).min(0.0);
        let fine = PI / (2.0 * (top - lowest) / first).sqrt() / POINTS;
        let count = ((ends[1] - ends[0]) / fine).ceil() as usize;
        let [bent, turned] = at_equal_steps(count, fine);
        let index: Vec<[usize; 2]> = (0..count)
            .flat_map(|i| (0..SECOND).map(move |j| [i, j]))
            .collect();
        let places: Vec<[f64; 2]> = index
            .iter()
            .map(|[i, j]| [ends[0] + *i as f64 * fine, middle + beside[*j]])
            .collect();
        let bonds = [(line.minimum[1], own.min(at_hop)), (moved, other)];
        let candidates = [0, 1].map(|state: usize| -> Vec<usize> {
            let (rest, bend) = bonds[state];
            let guess = |[x, y]: [f64; 2]| along(state, x) + 0.5 * bend * (y - rest).powi(2);
            let all = places.iter().enumerate();
            all.filter(|(_, place)| guess(**place) < top + REGION_ABOVE + REGION_MARGIN)
                .map(|(i, _)| i)
                .collect()
        });
        let most = candidates[0].len().max(candidates[1].len());
        if most > MOST_PLACES {
            return Err(SiError::value(format!(
                "a state of this molecule needs {most} places for its levels, and at most \
                 {MOST_PLACES} are accepted"
            )));
        }
        let squares = ACROSS.map(|widths| widths * widths / line.bend.sqrt());
        let mut asked = |state: usize| {
            let own: Vec<[f64; 2]> = candidates[state].iter().map(|i| places[*i]).collect();
            Surface2::asked(state, &own, squares, ask)
        };
        let high = [asked(0)?, asked(1)?];
        let regions = [0, 1].map(|state: usize| -> Vec<usize> {
            let own = candidates[state].iter().copied();
            own.filter(|i| high[state].at(places[*i])[0] < top + REGION_ABOVE)
                .collect()
        });
        // The lower degree takes the energies of the higher one, so it asks for none.
        let lower = |state: usize| {
            let own: Vec<[f64; 2]> = regions[state].iter().map(|i| places[*i]).collect();
            Surface2::through(&own, DEGREES[1], |place| Ok(high[state].at(place)))
        };
        let low = [lower(0)?, lower(1)?];
        let surfaces = [high, low];
        let kinetic = regions.each_ref().map(|region| {
            Array2::from_shape_fn((region.len(), region.len()), |(a, b)| {
                let ([i, j], [k, l]) = (index[region[a]], index[region[b]]);
                let mut value = -between * turned[[i, k]] * slope[[j, l]];
                if j == l {
                    value += 0.5 * first * bent[[i, k]];
                }
                if i == k {
                    value += 0.5 * second * bent_second[[j, l]];
                }
                value
            })
        });
        let found = Self {
            line,
            places,
            regions,
            kinetic,
            top,
            lowest,
            squares,
            surfaces,
        };
        found.require_one_minimum(&index)?;
        Ok(found)
    }

    /// The levels have every well of the reactant, and the row is for one.
    fn require_one_minimum(&self, index: &[[usize; 2]]) -> Result<(), SiError> {
        let energies: HashMap<[usize; 2], f64> = (self.regions[0].iter())
            .map(|i| (index[*i], self.surfaces[0][0].at(self.places[*i])[0]))
            .collect();
        let around = |[i, j]: [usize; 2]| {
            let near = |x: usize| x.saturating_sub(1)..=x + 1;
            near(i).flat_map(move |k| near(j).map(move |l| [k, l]))
        };
        let is_lowest = |(place, energy): &(&[usize; 2], &f64)| {
            around(**place).all(|other| energies.get(&other).is_none_or(|e| e >= *energy))
        };
        match energies.iter().filter(is_lowest).count() {
            1 => Ok(()),
            _ => Err(SiError::value(
                "the reactant has more than one minimum below the highest energy of the levels",
            )),
        }
    }

    fn levels(
        &self,
        state: usize,
        radial: &Radial,
        taken: Taken,
    ) -> Result<Option<Levels>, SiError> {
        let surface = &self.surfaces[taken.degree][state];
        let region = &self.regions[state];
        let last = self.squares[1];
        let rise = RISE * self.line.bend;
        let (mut at, mut energies, mut rows) = (Vec::new(), Vec::new(), Vec::new());
        for (a, place) in region.iter().enumerate() {
            let place = self.places[*place];
            let [axis, one, two] = surface.at(place);
            let across = |q: f64| (one + two * q) * q;
            let turn = taken.turn * self.line.turn(place);
            let values = radial.squares.iter().map(|q| {
                let inside = across(q.min(last));
                let value = match *q > last {
                    true => across(*q).max(inside + rise * (q - last)),
                    false => inside,
                };
                value.min(HIGHEST_BEND) + axis + turn
            });
            let values = Array1::from_iter(values).insert_axis(Axis(1));
            let mut matrix = radial.functions.t().dot(&(&radial.functions * &values));
            matrix += &radial.kinetic;
            let (levels, functions) = lapack_symmetric_eigen(matrix)?;
            for (k, energy) in levels.iter().enumerate().take(taken.bends) {
                if *energy < self.top + BENDS_ABOVE {
                    at.push(a);
                    energies.push(*energy);
                    rows.extend(functions.row(k).iter().copied());
                }
            }
        }
        if at.is_empty() {
            return Ok(None);
        }
        let bends = Array2::from_shape_vec((at.len(), RADIAL), rows)
            .map_err(|error| SiError::runtime(error.to_string()))?;
        let mut matrix = bends.dot(&bends.t());
        let kinetic = &self.kinetic[state];
        for ((i, j), value) in matrix.indexed_iter_mut() {
            *value *= kinetic[[at[i], at[j]]];
        }
        for (i, energy) in energies.iter().enumerate() {
            matrix[[i, i]] = energy + kinetic[[at[i], at[i]]];
        }
        let (energies, vectors) = lapack_symmetric_eigen(matrix)?;
        Ok(Some(Levels {
            energies,
            at: at.into_iter().map(|a| region[a]).collect(),
            bends,
            vectors,
        }))
    }

    /// The integral and the partition function at each inverse temperature.
    fn traces(&self, taken: Taken, betas: &[f64]) -> Result<Vec<Trace>, SiError> {
        let warmest = betas.iter().copied().fold(f64::INFINITY, f64::min);
        let mut gaps: Option<Vec<Gaps>> = None;
        let mut partitions = vec![0.0; betas.len()];
        let mut ground = 0.0;
        for momentum in 0..MOST_MOMENTA {
            let radial = Radial::new(momentum, self.line.bend)?;
            let [reactant, product] = [0, 1].map(|state| self.levels(state, &radial, taken));
            let (Some(reactant), Some(product)) = (reactant?, product?) else {
                break;
            };
            let gaps = gaps.get_or_insert_with(|| {
                ground = reactant.energies[0];
                let lowest = product.energies[0].min(self.lowest) - ground - 0.01;
                let highest = REACTANT / warmest;
                vec![Gaps::new(lowest, highest); betas.len()]
            });
            let own = reactant.energies.mapv(|energy| energy - ground);
            let used = own.iter().take_while(|e| **e < REACTANT / warmest).count();
            let squares = overlaps(&reactant, &product, used);
            let ways = if momentum == 0 { 1.0 } else { 2.0 };
            let mut most = 0.0_f64;
            for ((beta, gaps), partition) in betas.iter().zip(gaps).zip(&mut partitions) {
                let part = ways * own.iter().map(|e| (-beta * e).exp()).sum::<f64>();
                *partition += part;
                most = most.max(part / *partition);
                for (row, energy) in squares.outer_iter().zip(&own) {
                    let weight = ways * (-beta * energy).exp();
                    for (square, other) in row.iter().zip(&product.energies) {
                        gaps.add(weight * square, energy - (other - ground));
                    }
                }
            }
            if most < LAST_PART {
                break;
            }
        }
        let gaps = gaps.ok_or_else(|| SiError::value("a state has no level"))?;
        let traces = betas.iter().zip(&gaps).zip(&partitions);
        traces
            .map(|((beta, gaps), partition)| {
                let [log, moved] = gaps.integral(*beta)?;
                let zero = beta * ground;
                Ok([log - zero, ln_certified(*partition) - zero, moved])
            })
            .collect()
    }

    /// The rates at inverse temperatures that are close enough for one set of energies of the
    /// rotor.
    fn rates(&self, betas: &[f64]) -> Result<Vec<OfLevels>, SiError> {
        let warmest = betas.iter().copied().fold(f64::INFINITY, f64::min);
        let taken = |degree, bends, turn| Taken {
            degree,
            bends: BENDS[bends],
            turn: turn / warmest,
        };
        let best = self.traces(taken(0, 0, 0.0), betas)?;
        let lower = self.traces(taken(1, 1, 0.0), betas)?;
        let turning: Result<Vec<Vec<Trace>>, SiError> = (TURNS.iter())
            .map(|turn| self.traces(taken(0, 1, *turn), betas))
            .collect();
        let turning = turning?;
        let ratio = |[one, other, _]: Trace| one - other;
        let rates = betas.iter().enumerate().map(|(i, beta)| {
            let fewer = turning[0][i];
            let places = TURNS.map(|turn| turn * beta / warmest);
            let [passed, all] = [0, 1].map(|k| {
                let values: [f64; 4] = std::array::from_fn(|j| turning[j][i][k] - fewer[k]);
                ln_of_turn(places, values)
            });
            let log = ratio(best[i]);
            OfLevels {
                log: log + passed - all,
                parts: [
                    (ratio(fewer) - log).abs(),
                    (ratio(lower[i]) - ratio(fewer)).abs(),
                    best[i][2],
                ],
            }
        });
        Ok(rates.collect())
    }
}

/// `ln` of the mean of `exp(x + values)` over `exp(-x)`, for values between the places. Behind the
/// last one they go on with the slope of `-x`.
fn ln_of_turn(places: [f64; 4], values: [f64; 4]) -> f64 {
    let last = places[3];
    let sum = LAGUERRE.iter().map(|[x, weight]| {
        let at = x.min(last);
        let value: f64 = (0..4)
            .map(|k| {
                let others = (0..4).filter(|j| *j != k);
                let parts = others.map(|j| (at - places[j]) / (places[k] - places[j]));
                values[k] * parts.product::<f64>()
            })
            .sum();
        weight * exp_certified(x + value - (x - last).max(0.0))
    });
    ln_certified(sum.sum())
}

/// The first decay of the integral is a rate when every level of the reactant can leave the
/// molecule, so `opening`, the energy of the product apart, is below the minimum of the reactant.
fn require_opening(opening: f64) -> Result<(), SiError> {
    match opening < 0.0 {
        true => Ok(()),
        false => Err(SiError::value(
            "the product comes apart above the minimum of the reactant only, so the lowest levels \
             have no rate",
        )),
    }
}

/// Squares of the overlaps of the first `used` levels of the reactant with those of the product.
fn overlaps(reactant: &Levels, product: &Levels, used: usize) -> Array2<f64> {
    let mut there: HashMap<usize, Vec<usize>> = HashMap::new();
    for (k, place) in product.at.iter().enumerate() {
        there.entry(*place).or_default().push(k);
    }
    let mut passed = Array2::<f64>::zeros((reactant.at.len(), product.energies.len()));
    for ((place, own), mut row) in (reactant.at.iter())
        .zip(reactant.bends.outer_iter())
        .zip(passed.outer_iter_mut())
    {
        for k in there.get(place).into_iter().flatten() {
            row.scaled_add(own.dot(&product.bends.row(*k)), &product.vectors.column(*k));
        }
    }
    let mut squares = reactant.vectors.slice(s![..used, ..]).dot(&passed);
    squares.mapv_inplace(|x| x * x);
    squares
}

/// Weights of the energy gaps between a reactant and a product level.
#[derive(Clone)]
struct Gaps {
    lowest: f64,
    /// Weight of each bin, and with the gap.
    bins: Vec<[f64; 2]>,
}

impl Gaps {
    /// For product levels from `lowest` on and reactant levels up to `highest`, above the ground
    /// level.
    fn new(lowest: f64, highest: f64) -> Self {
        let first = -(HIGHEST_BEND + highest + 0.2);
        let count = ((highest - lowest - first) / BIN).ceil() as usize + 2;
        Self {
            lowest: first,
            bins: vec![[0.0; 2]; count],
        }
    }

    fn add(&mut self, weight: f64, gap: f64) {
        let place = ((gap - self.lowest) / BIN).max(0.0) as usize;
        let place = place.min(self.bins.len() - 1);
        self.bins[place][0] += weight;
        self.bins[place][1] += weight * gap;
    }

    /// `ln` of the integral over the time to its first decay, and how far its end moves.
    fn integral(&self, beta: f64) -> Result<[f64; 2], SiError> {
        let known = self.bins.iter().filter(|[weight, _]| *weight > 0.0);
        let known: Vec<[f64; 2]> = known
            .map(|[weight, product]| [weight.ln(), product / weight])
            .collect();
        // `ln`, mean and variance of the gap in the weights at a real time.
        let at = |time: f64| {
            let logs = known.iter().map(|[log, gap]| log + time * gap);
            let largest = logs.clone().fold(f64::NEG_INFINITY, f64::max);
            let (mut sum, mut mean, mut square) = (0.0, 0.0, 0.0);
            for (log, [_, gap]) in logs.zip(&known) {
                let weight = (log - largest).exp();
                sum += weight;
                mean += weight * gap;
                square += weight * gap * gap;
            }
            let mean = mean / sum;
            (largest, mean, square / sum - mean * mean)
        };
        let (mut low, mut high) = (0.0, beta);
        for _ in 0..40 {
            let middle = 0.5 * (low + high);
            match at(middle).1 < 0.0 {
                true => low = middle,
                false => high = middle,
            }
        }
        let time = 0.5 * (low + high);
        let (largest, _, variance) = at(time);
        let step = 1.0 / variance.sqrt() / TIME_STEPS as f64;
        if !(step > 0.0 && step.is_finite()) {
            return Err(SiError::runtime("the levels of both states do not overlap"));
        }
        let parts: Vec<[f64; 2]> = (known.iter())
            .map(|[log, gap]| [(log + time * gap - largest).exp(), *gap])
            .filter(|[weight, _]| *weight > 1e-17)
            .collect();
        let [first, last] = ENDS.map(|end| (end * TIME_STEPS as f64) as usize);
        let mut turns: Vec<[f64; 4]> = (parts.iter())
            .map(|[weight, gap]| [*weight, 0.0, (gap * step).cos(), (gap * step).sin()])
            .collect();
        let mut before: f64 = parts.iter().map(|[weight, _]| weight).sum();
        let (mut whole, mut ends) = (0.0, Vec::with_capacity(last - first));
        for k in 0..last {
            let mut own = 0.0;
            for turn in &mut turns {
                let [x, y, c, s] = *turn;
                turn[0] = x * c - y * s;
                turn[1] = x * s + y * c;
                own += turn[0];
            }
            whole += (before + own) * step;
            before = own;
            if k >= first {
                ends.push(whole);
            }
        }
        let mean = ends.iter().sum::<f64>() / ends.len() as f64;
        let most = ends.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let least = ends.iter().copied().fold(f64::INFINITY, f64::min);
        if mean.is_nan() || mean <= 0.0 {
            return Err(SiError::runtime(
                "the integral over the time has not ended after the first decay",
            ));
        }
        Ok([largest + ln_certified(mean), (most - least) / mean])
    }
}

/// The rates of one molecule at the temperatures of a run.
pub(super) struct StraightLevels {
    rates: Vec<(f64, Result<OfLevels, SiError>)>,
    energies: usize,
}

impl StraightLevels {
    fn new(line: Line, betas: &[f64], ask: &mut Ask<'_>) -> Result<Self, SiError> {
        let mut energies = 0;
        let mut counted = |state: usize, place: [f64; 3]| {
            energies += 1;
            ask(state, place)
        };
        let region = Region::new(line, &mut counted)?;
        let mut left = betas.to_vec();
        left.sort_by(f64::total_cmp);
        let mut rates = Vec::new();
        while let Some(warmest) = left.first().copied() {
            let close = left.iter().take_while(|beta| **beta <= SHARED * warmest);
            let group: Vec<f64> = left.drain(..close.count()).collect();
            match region.rates(&group) {
                Ok(found) => rates.extend(group.into_iter().zip(found.into_iter().map(Ok))),
                Err(error) => {
                    rates.extend(group.into_iter().map(|beta| (beta, Err(error.clone()))));
                }
            }
        }
        Ok(Self { rates, energies })
    }

    fn at(&self, beta: f64) -> Option<Result<OfLevels, SiError>> {
        let own = self.rates.iter().find(|(own, _)| *own == beta)?;
        Some(own.1.clone())
    }
}

/// The axis of three atoms, their order along it and the distances between them. `None` when they
/// are not on a line.
fn on_axis(x: &[f64], order: Option<[usize; 3]>) -> Option<([f64; 3], [usize; 3], [f64; 2])> {
    let atom = |i: usize| [0, 1, 2].map(|k| x[3 * i + k]);
    let between = |i: usize, j: usize| -> [f64; 3] {
        let (a, b) = (atom(i), atom(j));
        std::array::from_fn(|k| b[k] - a[k])
    };
    let pairs = [[0, 1], [0, 2], [1, 2]].map(|[i, j]| (blue_norm2(&between(i, j)), i, j));
    let (_, i, j) = pairs.into_iter().max_by(|a, b| a.0.total_cmp(&b.0))?;
    let order = order.unwrap_or([i, 3 - i - j, j]);
    if 3 - i - j != order[1] {
        return None;
    }
    let whole = between(order[0], order[2]);
    let length = blue_norm2(&whole);
    let bonds = [
        blue_norm2(&between(order[0], order[1])),
        blue_norm2(&between(order[1], order[2])),
    ];
    let is_straight = (bonds[0] + bonds[1] - length).abs() < 1e-5 * length;
    is_straight.then(|| (whole.map(|x| x / length), order, bonds))
}

impl Molecule {
    /// The levels are taken once for all of these.
    pub fn expect_rows_at(&self, temperatures: &[f64]) {
        if let Some(engines) = &self.engines {
            let betas = temperatures.iter().map(|at| 1.0 / (KB_HARTREE * at));
            *engines.betas.borrow_mut() = betas.collect();
        }
    }

    /// `row` with the rate from the levels where they give one.
    pub(super) fn with_levels_of_a_line(
        &self,
        row: GoldenRecord,
        beta: f64,
        coupling: f64,
        calls_before: Option<u64>,
        started: Instant,
    ) -> GoldenRecord {
        // A row above another well has the instanton of one of them.
        let other = self.lower.get().and_then(Option::as_ref);
        if other.is_some_and(|well| well.counts(beta)) {
            return row;
        }
        let Some((energies, found)) = self.straight_levels(beta) else {
            return row;
        };
        let known = self.minimum_error(beta);
        let found = found.and_then(|found| known.clone().map(|_| found));
        let unit = 2.0 * ln_certified(coupling.abs()) - ln_certified(AU_TIME_S);
        // The levels are those of a reactant with one minimum, so no image is a well of its own.
        let more = self.file_error(beta) + self.sharing_error(beta) + known.unwrap_or(0.0);
        // The noise of the row has a minimum that it hides already.
        let noise = row
            .noise_bar
            .map_or(0.0, |noise| noise - self.unsure_minimum(beta));
        let more = [unit, more + noise];
        let warnings = [
            self.found[0].warning("the reactant", "its minimum", beta),
            self.found[1].warning("the crossing point", "the lowest crossing", beta),
            self.minimum_warning(beta),
        ];
        GoldenRecord {
            engine_calls: self.engine_calls_since(calls_before),
            wall_seconds: started.elapsed().as_secs_f64(),
            ..row.with_straight_levels(
                (energies, found),
                more,
                joined(warnings.into_iter().flatten()),
            )
        }
    }

    /// The rate from the levels at the temperature of a row. `None` for all but straight molecules
    /// of three atoms on engines with one coupling, one crossing and the normal regime.
    pub(super) fn straight_levels(&self, beta: f64) -> Option<(usize, Result<[f64; 4], SiError>)> {
        let engines = self.engines.as_ref()?;
        let known = self.elements.len() == 3 && engines.coupling.is_none();
        if !known || self.crossings.kinds.len() != 1 {
            return None;
        }
        if self.crossings.ways(&self.crossings.kinds[0]) != 1.0 || self.shared.is_some() {
            return None;
        }
        let (axis, order, minimum) = on_axis(&self.minimum, None)?;
        let (_, _, crossing) = on_axis(&self.crossing, Some(order))?;
        let masses = coordinate_masses(&self.masses_amu);
        let slopes = self.crossed.each_ref().map(|state| {
            let per_mass = state.gradient.iter().zip(&masses);
            per_mass
                .map(|(g, mass)| g / mass.sqrt())
                .collect::<Vec<f64>>()
        });
        if exact_dot_f64(&slopes[0], &slopes[1]) >= 0.0 {
            return None;
        }
        let mut levels = engines.straight.borrow_mut();
        let has = |levels: &StraightLevels| levels.rates.iter().any(|(own, _)| *own == beta);
        if !matches!(&*levels, Some(Err(_))) && !levels.iter().flatten().any(has) {
            let mut betas = engines.betas.borrow().clone();
            if !betas.contains(&beta) {
                betas = vec![beta];
            }
            let found = self.levels_on(engines, (axis, order), [minimum, crossing], &betas);
            *levels = Some(found);
        }
        match levels.as_ref()? {
            Ok(levels) => {
                let rate = levels.at(beta)?;
                let rate = rate.map(|own| {
                    let [bends, degree, end] = own.parts;
                    [own.log, bends, degree, end]
                });
                Some((levels.energies, rate))
            }
            Err(error) => Some((0, Err(error.clone()))),
        }
    }

    /// Whether three atoms are on a line at the minimum and at the crossing point.
    pub(super) fn is_straight(&self) -> bool {
        let is_line = |x: &[f64]| on_axis(x, None).is_some();
        is_line(&self.minimum) && is_line(&self.crossing)
    }

    /// A product with a minimum has separate levels, and the molecule comes back from them.
    fn require_free_product(&self, engines: &Engines) -> Result<(), SiError> {
        let masses = coordinate_masses(&self.masses_amu);
        match engines.product_holds(&self.crossing, &masses, &mut Cost::default()) {
            true => Err(SiError::value(
                "the product holds the molecule, so its levels are separate and the molecule comes \
                 back",
            )),
            false => Ok(()),
        }
    }

    fn levels_on(
        &self,
        engines: &Engines,
        (axis, mut order): ([f64; 3], [usize; 3]),
        [mut minimum, mut crossing]: [[f64; 2]; 2],
        betas: &[f64],
    ) -> Result<StraightLevels, SiError> {
        self.require_free_product(engines)?;
        let mut axis = axis;
        let longer = [0, 1].map(|i| (crossing[i] - minimum[i]).abs());
        if longer[1] > longer[0] {
            order.reverse();
            minimum.reverse();
            crossing.reverse();
            axis = axis.map(|x| -x);
        }
        let mut line = Line {
            masses: order.map(|i| self.masses_amu[i] * AMU_TO_AU),
            minimum,
            crossing,
            bend: 0.0,
        };
        let shifts = line.across();
        // Any direction across the axis.
        let least = (0..3).min_by(|a, b| axis[*a].abs().total_cmp(&axis[*b].abs()));
        let mut across = [0.0; 3];
        across[least.unwrap_or(0)] = 1.0;
        let along = exact_dot_f64(&across, &axis);
        across = std::array::from_fn(|k| across[k] - along * axis[k]);
        let norm = blue_norm2(&across);
        across = across.map(|x| x / norm);
        let mut bend = [0.0; 9];
        for (i, atom) in order.iter().enumerate() {
            for k in 0..3 {
                bend[3 * atom + k] = shifts[i] * across[k];
            }
        }
        let rows = self.reactant.hessian.chunks(9);
        let pushed: Vec<f64> = rows.map(|row| exact_dot_f64(row, &bend)).collect();
        line.bend = exact_dot_f64(&pushed, &bend);
        if line.bend.is_nan() || line.bend <= 0.0 {
            return Err(SiError::value("the reactant has no force against its bend"));
        }
        let own = line.clone();
        let mut ask = |state: usize, [first, second, square]: [f64; 3]| {
            let places = own.places([first, second]);
            let mut x = [0.0; 9];
            for (i, atom) in order.iter().enumerate() {
                for k in 0..3 {
                    x[3 * atom + k] = places[i] * axis[k] + square.sqrt() * shifts[i] * across[k];
                }
            }
            let (energy, _) = engines.states[state].borrow_mut().one(&x)?;
            Ok(energy - engines.zero)
        };
        let _one_thread = BlasThreadScope::new(1);
        StraightLevels::new(line, betas, &mut ask)
    }
}

impl GoldenRecord {
    /// The row with the rate from the levels where its error is smaller than that of the instanton,
    /// or with the reason why it has the instanton. `log` and the parts of the error are those of
    /// [`Molecule::straight_levels`], and `more` is what the row adds to both.
    pub(super) fn with_straight_levels(
        self,
        (energies, found): (usize, Result<[f64; 4], SiError>),
        more: [f64; 2],
        warning: Option<String>,
    ) -> Self {
        let of_levels = found.and_then(|[own, bends, degree, end]| {
            let log = own + more[0];
            let error = LEAST_ERROR + bends + degree + end + more[1];
            match self.ln_rate_error {
                Some(known) if known < error => Err(SiError::runtime(format!(
                    "ln k from the levels is {log:.3} with an error of {error:.3}, and that of the \
                     instanton has the smaller error"
                ))),
                _ => Ok((log, error, [bends, degree, end])),
            }
        });
        let (log, error, [bends, degree, end]) = match of_levels {
            Ok(found) => found,
            Err(error) => {
                return Self {
                    straight_levels: Some(StraightLevelsRecord {
                        refusal: Some(crate::golden_workflow::refused(&error)),
                        ..StraightLevelsRecord::default()
                    }),
                    ..self
                };
            }
        };
        let rate = exp_certified(log);
        let is_far = error.is_nan() || error > ln_certified(DOUBTFUL_FACTOR);
        // An error that is not known has its reason in `warning`.
        let far = (is_far && error.is_finite()).then(|| {
            format!(
                "the rate from the levels can be wrong by a factor of {:.1}",
                exp_certified(error)
            )
        });
        let beside = StraightLevelsRecord {
            ln_instanton_rate: self.ln_rate,
            ln_instanton_rate_error: self.ln_rate_error,
            instanton_status: Some(self.status),
            instanton_warning: self.warning,
            instanton_refusal: self.refusal,
            energies: Some(energies),
            ln_change_by_bends: Some(bends),
            ln_change_by_degree: Some(degree),
            ln_change_by_end: Some(end),
            refusal: None,
        };
        Self {
            status: if is_far { "approximate" } else { "ok" },
            rate_per_s: Some(rate),
            ln_rate: Some(log),
            ln_rate_error: Some(error).filter(|error| error.is_finite()),
            ln_rate_range: None,
            ratio_to_classical: self.classical_rate_per_s.map(|classical| rate / classical),
            warning: joined(far.into_iter().chain(warning)),
            refusal: None,
            straight_levels: Some(beside),
            ..self
        }
        .with_a_number()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_polynomial_of_two_distances_has_its_own_values_between_the_places() {
        let grid = (0..14).flat_map(|i| (0..9).map(move |j| [i, j]));
        let places: Vec<[f64; 2]> = grid
            .map(|[i, j]| [1.1 + 0.2 * f64::from(i), 1.7 + 0.1 * f64::from(j)])
            .collect();
        let of = |[x, y]: [f64; 2]| {
            let (x, y) = (x - 2.0, y - 2.1);
            [
                0.3 + x * y - 0.2 * x.powi(8) + y.powi(6),
                x.powi(3) * y.powi(5),
                y - x,
            ]
        };
        let mut asked = 0;
        let found = Surface2::through(&places, DEGREES[0], |place| {
            asked += 1;
            Ok(of(place))
        });
        let found = found.unwrap();
        assert_eq!(asked, 42);
        for place in [[1.23, 1.94], [2.71, 2.33], [3.6, 1.75]] {
            for (own, exact) in found.at(place).into_iter().zip(of(place)) {
                assert!((own - exact).abs() < 1e-9, "{place:?}: {own} {exact}");
            }
        }
    }

    /// Gaps with a normal distribution have `2 pi` times its density at zero as their integral.
    #[test]
    fn gaps_of_a_known_distribution_have_its_integral_over_the_time() {
        let (mean, width) = (-0.02_f64, 0.012_f64);
        let mut gaps = Gaps::new(-0.1, 0.0);
        let step = width / 200.0;
        for i in -1400_i32..=1400 {
            let away = f64::from(i) * step;
            let weight = (-0.5 * (away / width).powi(2)).exp() * step;
            gaps.add(weight / (width * (2.0 * PI).sqrt()), mean + away);
        }
        let [log, moved] = gaps.integral(1e3).unwrap();
        let density = -0.5 * (mean / width).powi(2) - (width * (2.0 * PI).sqrt()).ln();
        assert!((log - density - (2.0 * PI).ln()).abs() < 1e-4, "{log}");
        assert!(moved < 1e-4, "{moved}");
    }

    /// The integral of `exp(-(1 + a) x)` is `1 / (1 + a)`.
    #[test]
    fn the_turn_has_the_mean_over_its_energies() {
        for a in [-0.2, 0.0, 0.1] {
            let found = ln_of_turn(TURNS, TURNS.map(|x| -(1.0 + a) * x));
            assert!((found + f64::ln_1p(a)).abs() < 0.02, "{a}: {found}");
        }
    }

    #[test]
    fn three_atoms_on_a_line_have_an_axis_in_any_order() {
        let axis = [0.6, 0.0, 0.8];
        let at = |z: f64| axis.map(|part| 0.3 + z * part);
        let x = [at(0.0), at(-1.5), at(2.0)].concat();
        let (found, order, bonds) = on_axis(&x, None).unwrap();
        assert_eq!(order, [1, 0, 2]);
        assert!((bonds[0] - 1.5).abs() < 1e-12 && (bonds[1] - 2.0).abs() < 1e-12);
        assert!((0..3).all(|k| (found[k] - axis[k]).abs() < 1e-12));
        // The second atom of the file is not in the middle.
        assert!(on_axis(&x, Some([0, 1, 2])).is_none());
        let bent = [at(0.0), at(-1.5), [0.3, 0.1, 2.3]].concat();
        assert!(on_axis(&bent, None).is_none());
    }

    /// The errors are 0.05 and the three changes, and a factor of 1.2 is 0.182.
    #[test]
    fn a_row_has_the_rate_with_the_smaller_error() {
        let model = crate::spin_boson::SpinBoson::debye(4, 67.1, 2.4, 0.0).unwrap();
        let row = |known: Option<f64>, change: f64| {
            let instanton = GoldenRecord {
                ln_rate: Some(3.0),
                ln_rate_error: known,
                ..crate::golden_workflow::row(&model, 300.0, 1e-5)
            };
            let found = Ok([1.0, change, 0.0, 0.0]);
            instanton.with_straight_levels((7, found), [1.0, 0.0], None)
        };
        for (known, change, status, log) in [
            (None, 0.25, "approximate", 2.0),
            (Some(0.4), 0.25, "approximate", 2.0),
            (Some(0.4), 0.1, "ok", 2.0),
            (Some(0.29), 0.25, "", 3.0),
            (Some(0.14), 0.1, "", 3.0),
        ] {
            let row = row(known, change);
            assert_eq!(row.ln_rate, Some(log), "{row:?}");
            let levels = row.straight_levels.as_ref().unwrap();
            let has_levels = log == 2.0;
            assert_eq!(levels.refusal.is_none(), has_levels, "{row:?}");
            let error = if has_levels {
                Some(0.05 + change)
            } else {
                known
            };
            assert!(
                (row.ln_rate_error.unwrap() - error.unwrap()).abs() < 1e-12,
                "{row:?}"
            );
            if has_levels {
                assert_eq!(row.status, status, "{row:?}");
                assert_eq!(row.warning.is_some(), status == "approximate", "{row:?}");
            }
        }
    }
}
