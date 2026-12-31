//! Golden-rule rate of a bent molecule of three atoms from the levels of its bonds and its bend.
//!
//! The atom that leaves is `A`, the one in the middle `B` and the other one `C`. The levels are in
//! the distance `r` of `A` and `B`, the distance `R` of `C` from their centre, and the angle between
//! both. They are contracted twice: the bend at each pair `r, R`, and then `R` with the bend at each
//! `r`. The energies come from a polynomial in both bonds and the angle at `B`. The integral over the
//! time is that of a straight molecule.
//!
//! The angular momentum `J` is classical. Its energy in the frame that turns least against the
//! minimum shifts the levels of both states. For small `J` the integral and the partition function
//! change by `exp(-J^T M J)`, so the mean over all `J` is `det(M)^(-1/2)`, and the ratio of both is the
//! part of the rotation.

use ndarray::{concatenate, s, Array1, Array2, Axis};
use rayon::prelude::*;

use super::straight_levels::{Ask, Gaps, LevelRates, OfLevels, Trace, LARGEST_ERROR, REACTANT};
use super::*;
use crate::family_inversion::Spline;
use crate::golden_workflow::three_atoms::{kinetic, legendre, product};
use crate::hpc::lapack_symmetric_eigen;
use crate::linalg::eigh_of;
use crate::quad::gauss_legendre_rule;

/// Largest mass of the atom that leaves, in u. A lighter one that stays has the second row of
/// [`BASES`].
const LIGHT: f64 = HEAVIER_THAN_TRITIUM;
/// Angles at the minimum for which this was tested, in degrees.
const ANGLES: [f64; 2] = [90.0, 140.0];
/// Energies above the crossing with half of the two softest vibrations. States of `R` and the bend
/// count up to `contracted` above `room`.
#[derive(Clone, Copy)]
struct Basis {
    room: f64,
    contracted: f64,
}
const fn basis(room: f64, contracted: f64) -> Basis {
    Basis { room, contracted }
}
/// The basis that shows the error, the one of the rate, and a larger one for a rate whose error is
/// too large. The second row is for a light atom that stays, which has fewer levels.
const BASES: [[Basis; 3]; 2] = [
    [
        basis(0.016, 0.004),
        basis(0.020, 0.008),
        basis(0.028, 0.015),
    ],
    [
        basis(0.022, 0.008),
        basis(0.028, 0.015),
        basis(0.036, 0.020),
    ],
];
/// Energy above the rate's basis up to which the surfaces are known, and of the wall behind it.
const REGION_ABOVE: f64 = 0.03;
const WALL: f64 = 0.02;
/// Energy of the bend above the other limit up to which it is in the first contraction.
const BENDS_ABOVE: f64 = 0.015;
/// Levels up to this energy above `room` shift with the angular momentum.
const TURNING_ABOVE: f64 = 0.008;
/// Most states of one surface.
const MOST_STATES: usize = 5000;
/// Degrees of the polynomial of the rate and of its check, and places it can choose among.
const DEGREES: [usize; 2] = [8, 6];
const MOST_CHOICES: usize = 5000;
/// Distance from the span of the other places, over the largest one, that a new place has to have.
const LEAST_SHARE: f64 = 1e-8;
/// Energies along each of the three coordinates that show the region, and the largest one there.
const SCAN: usize = 14;
const HIGHEST: f64 = 0.5;
/// Nodes of the angle.
const NODES: usize = 48;
/// `r` from here before the minimum to there behind the crossing, and `R` from here to there behind
/// the bond that stays, in bohr. The bond itself is scanned between two parts of its length.
const SHORTEST: [f64; 2] = [0.4, 0.6];
const BEFORE: f64 = 1.0;
const BEHIND: [f64; 2] = [3.5, 4.0];
const STAYS: [f64; 2] = [0.55, 2.0];
/// Points for each half wave of the largest momentum, and the exponent at which the tail of an
/// oscillator ends.
const POINTS: f64 = 1.2;
const TAIL: f64 = 10.0;

/// The largest distance among three atoms is between the outer ones.
fn middle_of(x: &[f64]) -> usize {
    let away = |i: usize, j: usize| {
        let between: [f64; 3] = std::array::from_fn(|k| x[3 * i + k] - x[3 * j + k]);
        blue_norm2(&between)
    };
    let sides = [away(1, 2), away(0, 2), away(0, 1)];
    let longest = (0..3).max_by(|a, b| sides[*a].total_cmp(&sides[*b]));
    longest.unwrap_or(1)
}

/// Both bonds and the cosine of the angle at the second atom of `order`.
fn bonds_of(x: &[f64], order: [usize; 3]) -> [f64; 3] {
    let from_middle = |i: usize| -> [f64; 3] {
        std::array::from_fn(|k| x[3 * order[i] + k] - x[3 * order[1] + k])
    };
    let [first, second] = [from_middle(0), from_middle(2)];
    let [a, b] = [&first, &second].map(|bond| blue_norm2(bond));
    [a, b, exact_dot_f64(&first, &second) / (a * b)]
}

/// The masses of `A`, `B` and `C`, and both bonds with the cosine at `B`.
#[derive(Clone, Debug)]
struct Triangle {
    masses: [f64; 3],
    minimum: [f64; 3],
    crossing: [f64; 3],
    /// The two softest vibrations of the reactant.
    soft: [f64; 2],
    /// Largest curvature of a state by the bond that breaks and by the one that stays.
    bends: [f64; 2],
}

impl Triangle {
    /// Places in the plane from the centre of mass. The first bond is along the first axis.
    fn places(&self, [first, second, cosine]: [f64; 3]) -> [[f64; 2]; 3] {
        let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
        let all = [[first, 0.0], [0.0; 2], [second * cosine, second * sine]];
        let mass: f64 = self.masses.iter().sum();
        let centre = [0, 1].map(|k| (0..3).map(|i| self.masses[i] * all[i][k]).sum::<f64>() / mass);
        all.map(|own| [own[0] - centre[0], own[1] - centre[1]])
    }

    /// Reduced masses of `r` and `R`.
    fn reduced(&self) -> [f64; 2] {
        let [a, b, c] = self.masses;
        [a * b / (a + b), c * (a + b) / (a + b + c)]
    }

    /// Both bonds and the cosine at `B` for `r`, `R` and the cosine between them.
    fn bonds(&self, [apart, away, cosine]: [f64; 3]) -> [f64; 3] {
        let centre = self.masses[0] / (self.masses[0] + self.masses[1]) * apart;
        let along = centre + away * cosine;
        let across = away * away * (1.0 - cosine * cosine).max(0.0);
        let second = (along * along + across).sqrt();
        [apart, second, (along / second).clamp(-1.0, 1.0)]
    }

    /// Sums over the atoms of mass times two places, one after the other in the frame of the
    /// minimum.
    fn products(&self, own: [[f64; 2]; 3]) -> [[f64; 2]; 2] {
        let rest = self.places(self.minimum);
        let sum = |of: &dyn Fn(usize) -> f64| (0..3).map(|i| self.masses[i] * of(i)).sum::<f64>();
        [0, 1].map(|a| [0, 1].map(|b| sum(&|i| own[i][a] * rest[i][b])))
    }

    /// The energy of `J` is `(m_0 J_x^2 + 2 m_1 J_x J_y + m_2 J_y^2 + m_3 J_z^2) / 2`, with `z` across
    /// the plane. These are the four `m`.
    fn inverse_inertia(&self, bonds: [f64; 3]) -> [f64; 4] {
        let places = self.places(bonds);
        let [[xx, xy], [yx, yy]] = self.products(places);
        let (dot, cross) = (xx + yy, xy - yx);
        let size = dot.hypot(cross);
        let (c, s) = (dot / size, cross / size);
        let turned = places.map(|[x, y]| [c * x - s * y, s * x + c * y]);
        let around = |[[xx, xy], [yx, yy]]: [[f64; 2]; 2]| [[yy, -xy], [-yx, xx]];
        let own = self.products(turned);
        let rest = self.products(self.places(self.minimum));
        let (along, least) = (own[0][0] + own[1][1], rest[0][0] + rest[1][1]);
        let inertia = around(rest);
        let determinant = |m: [[f64; 2]; 2]| m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let mut plane = around(own);
        // This frame has no meaning for a molecule that is almost straight or folded, and no
        // level is there.
        if determinant(plane).abs() < 0.02 * determinant(inertia) {
            plane = inertia.map(|row| row.map(|x| 0.2 * x));
        }
        let by = 1.0 / determinant(plane);
        let inverse = [
            [by * plane[1][1], -by * plane[0][1]],
            [-by * plane[1][0], by * plane[0][0]],
        ];
        let part = |a: usize, b: usize| -> f64 {
            let pairs = [[0, 0], [0, 1], [1, 0], [1, 1]];
            (pairs.iter())
                .map(|&[i, j]| inverse[a][i] * inertia[i][j] * inverse[b][j])
                .sum()
        };
        let across = least / along.max(0.2 * least).powi(2);
        [part(0, 0), part(0, 1), part(1, 1), across]
    }

    /// Three angular momenta along the main axes of the minimum with the energy `energy`, and the
    /// sum of the two in the plane.
    fn momenta(&self, energy: f64) -> [[f64; 3]; 4] {
        let [[xx, xy], [_, yy]] = self.products(self.places(self.minimum));
        let (mean, half) = (0.5 * (xx + yy), 0.5 * (yy - xx));
        let size = half.hypot(xy);
        let angle = 0.5 * (-xy).atan2(half);
        let (sine, cosine) = angle.sin_cos();
        let [high, low] = [mean + size, mean - size].map(|inertia| (2.0 * energy * inertia).sqrt());
        let first = [high * cosine, high * sine, 0.0];
        let second = [-low * sine, low * cosine, 0.0];
        let across = [0.0, 0.0, (2.0 * energy * (xx + yy)).sqrt()];
        let both = std::array::from_fn(|k| first[k] + second[k]);
        [first, second, across, both]
    }
}

/// Places in `r`, `R` and the angle, and what they have of the kinetic energy.
struct Grid {
    counts: [usize; 2],
    lengths: [Vec<f64>; 2],
    /// Both bonds and the angle at `B`, by `r`, then by `R`, then by the angle.
    places: Vec<[f64; 3]>,
    kinetic: [Array2<f64>; 2],
    /// Square of the angular momentum of the bend.
    bend: Array2<f64>,
}

impl Grid {
    fn new(triangle: &Triangle, top: f64, lowest: f64) -> Result<Self, SiError> {
        let reduced = triangle.reduced();
        let [minimum, crossing] = [triangle.minimum, triangle.crossing];
        let ends = [
            [
                (minimum[0] - BEFORE).max(SHORTEST[0]),
                crossing[0] + BEHIND[0],
            ],
            [SHORTEST[1], minimum[1] + BEHIND[1]],
        ];
        let step = |k: usize| {
            let energy = top - [lowest, 0.0][k] + 0.02;
            let free = (2.0 * reduced[k] * energy).sqrt() * POINTS;
            PI / free.max((TAIL * (reduced[k] * triangle.bends[k]).sqrt()).sqrt())
        };
        let steps = [step(0), step(1)];
        let lengths = [0, 1].map(|k| -> Vec<f64> {
            let count = ((ends[k][1] - ends[k][0]) / steps[k]).ceil() as usize;
            (0..count)
                .map(|i| ends[k][0] + i as f64 * steps[k])
                .collect()
        });
        let counts = [lengths[0].len(), lengths[1].len()];
        let rule = gauss_legendre_rule(NODES)?;
        let functions = legendre(0, &rule.nodes, &rule.weights);
        let mut raised = functions.clone();
        for (l, mut row) in raised.outer_iter_mut().enumerate() {
            row *= (l * (l + 1)) as f64;
        }
        let mut places = Vec::with_capacity(counts[0] * counts[1] * NODES);
        for apart in &lengths[0] {
            for away in &lengths[1] {
                for cosine in &rule.nodes {
                    let [first, second, cosine] = triangle.bonds([*apart, *away, *cosine]);
                    places.push([first, second, cosine.acos()]);
                }
            }
        }
        Ok(Self {
            kinetic: [0, 1].map(|k| kinetic(counts[k], steps[k], reduced[k])),
            bend: functions.t().dot(&raised),
            counts,
            lengths,
            places,
        })
    }

    fn index(&self, apart: usize, away: usize) -> usize {
        (apart * self.counts[1] + away) * NODES
    }
}

/// Energies along the three coordinates through a place. From the place outwards the scan ends
/// behind the first one that is too high to count.
fn scan(
    state: usize,
    place: [f64; 3],
    ends: [[f64; 2]; 3],
    ask: &mut Ask<'_>,
) -> Result<(f64, [Spline; 3]), SiError> {
    let mut at = |[first, second, angle]: [f64; 3]| ask(state, [first, second, angle.cos()]);
    let own = at(place)?;
    let highest = own + HIGHEST;
    let mut along = |k: usize| {
        let [from, to] = ends[k];
        let step = (to - from) / (SCAN - 1) as f64;
        let nodes: Vec<f64> = (0..SCAN).map(|i| from + i as f64 * step).collect();
        let mut values = vec![highest; SCAN];
        let start = nodes.partition_point(|x| *x < place[k]);
        let ways: [Vec<usize>; 2] = [(0..start).rev().collect(), (start..SCAN).collect()];
        for way in ways {
            for i in way {
                let mut geometry = place;
                geometry[k] = nodes[i];
                values[i] = at(geometry)?.min(highest);
                if values[i] >= highest {
                    break;
                }
            }
        }
        Spline::new(nodes, values)
    };
    Ok((own, [along(0)?, along(1)?, along(2)?]))
}

/// Products of Chebyshev polynomials with at most this degree in the three coordinates.
fn powers_of(degree: usize) -> Vec<[usize; 3]> {
    let pairs = (0..=degree).flat_map(|i| (0..=degree - i).map(move |j| [i, j]));
    pairs
        .flat_map(|[i, j]| (0..=degree - i - j).map(move |k| [i, j, k]))
        .collect()
}

/// Rows that span all of them, each the farthest from the span of those before it, and a unit
/// vector of that span for each.
fn farthest_rows(mut rows: Array2<f64>) -> (Vec<usize>, Array2<f64>) {
    let count = rows.ncols().min(rows.nrows());
    let (mut picked, mut units) = (Vec::with_capacity(count), Vec::new());
    let mut first = 0.0;
    for _ in 0..count {
        let sizes = rows.outer_iter().map(|row| row.dot(&row).sqrt());
        let best = sizes.enumerate().max_by(|a, b| a.1.total_cmp(&b.1));
        // A coordinate with few places has no more powers than places.
        let Some((place, size)) = best.filter(|(_, size)| *size > LEAST_SHARE * first) else {
            break;
        };
        if picked.is_empty() {
            first = size;
        }
        let unit = rows.row(place).mapv(|x| x / size);
        let shares = rows.dot(&unit);
        for (mut row, share) in rows.outer_iter_mut().zip(shares) {
            row.scaled_add(-share, &unit);
        }
        rows.row_mut(place).fill(0.0);
        picked.push(place);
        units.extend(unit);
    }
    let units = Array2::from_shape_fn((picked.len(), rows.ncols()), |(i, j)| {
        units[i * rows.ncols() + j]
    });
    (picked, units)
}

/// Energies at the places `inside`, from a polynomial through some of them.
fn polynomial(
    places: &[[f64; 3]],
    inside: &[usize],
    degree: usize,
    mut ask: impl FnMut([f64; 3]) -> Result<f64, SiError>,
) -> Result<Vec<f64>, SiError> {
    let ends = [0, 1, 2].map(|k| {
        let all = inside.iter().map(|i| places[*i][k]);
        all.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], x| {
            [low.min(x), high.max(x)]
        })
    });
    let powers = powers_of(degree);
    let row = |place: [f64; 3]| -> Vec<f64> {
        let along: [Vec<f64>; 3] = std::array::from_fn(|k| {
            let [low, high] = ends[k];
            let x = (2.0 * place[k] - low - high) / (high - low).max(1e-9);
            straight_levels::chebyshev(x, degree)
        });
        (powers.iter())
            .map(|[i, j, k]| along[0][*i] * along[1][*j] * along[2][*k])
            .collect()
    };
    let every = (inside.len() / MOST_CHOICES).max(1);
    let choices: Vec<usize> = inside.iter().copied().step_by(every).collect();
    let rows: Vec<f64> = choices.iter().flat_map(|i| row(places[*i])).collect();
    let rows = Array2::from_shape_vec((choices.len(), powers.len()), rows)
        .map_err(|error| SiError::runtime(error.to_string()))?;
    let (used, units) = farthest_rows(rows);
    // Each row has shares of its own unit vector and of those before it only.
    let mut shares: Vec<f64> = Vec::with_capacity(used.len());
    for (i, place) in used.iter().map(|i| places[choices[*i]]).enumerate() {
        let along = units.dot(&Array1::from(row(place)));
        let before: f64 = along.iter().zip(&shares).map(|(x, share)| x * share).sum();
        shares.push((ask(place)? - before) / along[i]);
    }
    let terms = units.t().dot(&Array1::from(shares));
    let value = |i: &usize| {
        let row = row(places[*i]);
        row.iter().zip(&terms).map(|(x, term)| x * term).sum()
    };
    Ok(inside.par_iter().map(value).collect())
}

/// Levels of one state. The functions of `R` and the bend belong to one `r` each.
struct Levels {
    energies: Array1<f64>,
    /// The first function of each `r`, and the end.
    first: Vec<usize>,
    /// A column for each function, with the places of `R` and the angle in it.
    functions: Array2<f64>,
    /// A row for each level.
    vectors: Array2<f64>,
}

/// The part of the surfaces that counts.
struct Region {
    triangle: Triangle,
    grid: Grid,
    /// Energy of the crossing with half of the two softest vibrations.
    top: f64,
    bases: [Basis; 3],
    inside: [Vec<usize>; 2],
    /// By the degree, then by the state. Outside there is a wall.
    surfaces: [[Vec<f64>; 2]; 2],
}

impl Region {
    fn new(triangle: Triangle, ask: &mut Ask<'_>) -> Result<Self, SiError> {
        let bases = BASES[usize::from(triangle.masses[2] < LIGHT * AMU_TO_AU)];
        let as_angle = |[first, second, cosine]: [f64; 3]| [first, second, cosine.acos()];
        let [minimum, crossing] = [triangle.minimum, triangle.crossing].map(as_angle);
        let hop = ask(0, triangle.crossing)?;
        let top = hop + 0.5 * (triangle.soft[0] + triangle.soft[1]) + 0.003;
        let highest = top + bases[1].room;
        let ends = [
            [
                (minimum[0] - BEFORE).max(SHORTEST[0]),
                crossing[0] + BEHIND[0],
            ],
            STAYS.map(|part| part * minimum[1]),
            [0.02, PI],
        ];
        let known = [
            vec![scan(0, minimum, ends, ask)?, scan(0, crossing, ends, ask)?],
            vec![scan(1, crossing, ends, ask)?],
        ];
        let along = &known[1][0].1[0];
        let lowest = (0..SCAN).map(|i| {
            let part = i as f64 / (SCAN - 1) as f64;
            along.eval(ends[0][0] + part * (ends[0][1] - ends[0][0])).0
        });
        let grid = Grid::new(&triangle, highest, lowest.fold(0.0, f64::min))?;
        let inside = known.each_ref().map(|scans| -> Vec<usize> {
            let guess = |place: &[f64; 3]| {
                let sum = |(own, along): &(f64, [Spline; 3])| {
                    let parts = (0..3).map(|k| {
                        let x = place[k].clamp(ends[k][0], ends[k][1]);
                        along[k].eval(x).0 - own
                    });
                    own + parts.sum::<f64>()
                };
                scans.iter().map(sum).fold(f64::INFINITY, f64::min)
            };
            let all = grid.places.iter().enumerate();
            all.filter(|(_, place)| guess(place) < highest + REGION_ABOVE)
                .map(|(i, _)| i)
                .collect()
        });
        let wall = highest + REGION_ABOVE + WALL;
        let mut fitted = |state: usize, degree: usize| {
            let own = &inside[state];
            let asked = |[first, second, angle]: [f64; 3]| ask(state, [first, second, angle.cos()]);
            let values = polynomial(&grid.places, own, degree, asked)?;
            let mut all = vec![wall; grid.places.len()];
            for (i, value) in own.iter().zip(values) {
                all[*i] = value.min(wall);
            }
            Ok::<_, SiError>(all)
        };
        let high = [fitted(0, DEGREES[0])?, fitted(1, DEGREES[0])?];
        let low = [fitted(0, DEGREES[1])?, fitted(1, DEGREES[1])?];
        let found = Self {
            triangle,
            grid,
            top,
            bases,
            inside,
            surfaces: [high, low],
        };
        found.require_shape()?;
        Ok(found)
    }

    /// The reactant is one well, the bond that stays is bound in both states, and the product comes
    /// apart.
    fn require_shape(&self) -> Result<(), SiError> {
        let [apart, away] = self.grid.counts;
        let lowest_at = |state: usize, end: &dyn Fn(usize, usize) -> bool| {
            let energies = &self.surfaces[0][state];
            let own = self.inside[state].iter().filter(|i| {
                let pair = *i / NODES;
                end(pair / away, pair % away)
            });
            own.map(|i| energies[*i]).fold(f64::INFINITY, f64::min)
        };
        let highest = self.top + self.bases[1].room;
        let last_bond = |_: usize, b: usize| b + 1 == away;
        let last_apart = |a: usize, _: usize| a + 1 == apart;
        if [0, 1]
            .iter()
            .any(|state| lowest_at(*state, &last_bond) < highest)
        {
            return Err(SiError::value("a bond that has to stay is not bound"));
        }
        if lowest_at(0, &last_apart) < highest {
            return Err(SiError::value(
                "the reactant comes apart below the highest energy of the levels",
            ));
        }
        straight_levels::require_opening(lowest_at(1, &last_apart))?;
        let energies = &self.surfaces[0][0];
        let near = |x: usize, count: usize| x.saturating_sub(1)..=(x + 1).min(count - 1);
        let is_lowest = |i: &&usize| {
            let (pair, node) = (**i / NODES, **i % NODES);
            let own = energies[**i];
            own < highest
                && near(pair / away, apart).all(|a| {
                    near(pair % away, away).all(|b| {
                        let first = self.grid.index(a, b);
                        near(node, NODES).all(|k| energies[first + k] >= own)
                    })
                })
        };
        match self.inside[0].iter().filter(is_lowest).count() {
            1 => Ok(()),
            _ => Err(SiError::value(
                "the reactant has more than one minimum below the highest energy of the levels",
            )),
        }
    }

    fn levels(&self, state: usize, degree: usize, basis: Basis) -> Result<Levels, SiError> {
        let grid = &self.grid;
        let [apart, away] = grid.counts;
        let energies = &self.surfaces[degree][state];
        let limit = self.top + basis.room + basis.contracted;
        let reduced = self.triangle.reduced();
        let mut has = vec![false; apart * away];
        for i in &self.inside[state] {
            has[i / NODES] = true;
        }
        let at_apart = |a: usize| -> Result<(Vec<f64>, Array2<f64>), SiError> {
            let (mut bends, mut places) = (Vec::new(), Vec::new());
            let mut functions: Vec<f64> = Vec::new();
            for b in (0..away).filter(|b| has[a * away + b]) {
                let turning = 0.5 / (reduced[0] * grid.lengths[0][a].powi(2))
                    + 0.5 / (reduced[1] * grid.lengths[1][b].powi(2));
                let mut h = &grid.bend * turning;
                for (k, energy) in energies[grid.index(a, b)..][..NODES].iter().enumerate() {
                    h[[k, k]] += energy;
                }
                let (values, vectors) = eigh_of(h)?;
                let count = values.partition_point(|e| *e < limit + BENDS_ABOVE);
                for (state, energy) in values.iter().enumerate().take(count) {
                    bends.push(*energy);
                    places.push(b);
                    functions.extend((0..NODES).map(|k| vectors[k * NODES + state]));
                }
            }
            let n = bends.len();
            if n == 0 {
                return Ok((Vec::new(), Array2::zeros((away * NODES, 0))));
            }
            let functions = Array2::from_shape_vec((n, NODES), functions)
                .map_err(|error| SiError::runtime(error.to_string()))?;
            let mut h = functions.dot(&functions.t());
            for ((i, j), value) in h.indexed_iter_mut() {
                *value *= grid.kinetic[1][[places[i], places[j]]];
            }
            for (i, energy) in bends.iter().enumerate() {
                h[[i, i]] += energy;
            }
            let (values, vectors) = eigh_of(h)?;
            let count = values.partition_point(|e| *e < limit);
            let mut out = Array2::zeros((away * NODES, count));
            for (i, b) in places.iter().enumerate() {
                for (k, value) in functions.row(i).iter().enumerate() {
                    let mut row = out.row_mut(b * NODES + k);
                    for (state, entry) in row.iter_mut().enumerate() {
                        *entry += vectors[i * n + state] * value;
                    }
                }
            }
            Ok((values[..count].to_vec(), out))
        };
        let found: Vec<_> = ((0..apart).into_par_iter())
            .map(at_apart)
            .collect::<Result<_, _>>()?;
        let mut first = vec![0];
        let (mut own, mut at) = (Vec::new(), Vec::new());
        for (a, (values, _)) in found.iter().enumerate() {
            own.extend_from_slice(values);
            at.extend(std::iter::repeat_n(a, values.len()));
            first.push(own.len());
        }
        if own.is_empty() {
            return Err(SiError::value("a state has no level"));
        }
        if own.len() > MOST_STATES {
            return Err(SiError::value(format!(
                "a state of this molecule needs {} functions for its levels, and at most \
                 {MOST_STATES} are accepted",
                own.len()
            )));
        }
        let views: Vec<_> = found
            .iter()
            .map(|(_, functions)| functions.view())
            .collect();
        let functions =
            concatenate(Axis(1), &views).map_err(|error| SiError::runtime(error.to_string()))?;
        let mut h = product(&functions, &functions);
        for ((i, j), value) in h.indexed_iter_mut() {
            *value *= grid.kinetic[0][[at[i], at[j]]];
        }
        for (i, energy) in own.iter().enumerate() {
            h[[i, i]] += energy;
        }
        let (energies, vectors) = lapack_symmetric_eigen(h)?;
        Ok(Levels {
            energies,
            first,
            functions,
            vectors,
        })
    }

    /// The levels below the highest energy with that of an angular momentum, which `inertia` has at
    /// every place.
    fn turned(
        &self,
        levels: &Levels,
        inertia: &[[f64; 4]],
        [x, y, z]: [f64; 3],
        highest: f64,
    ) -> Result<Levels, SiError> {
        let count = (levels.energies.iter())
            .take_while(|e| **e < highest)
            .count();
        let kept = levels.vectors.slice(s![..count, ..]).t().to_owned();
        let width = self.grid.counts[1] * NODES;
        let blocks: Vec<Array2<f64>> = (0..self.grid.counts[0])
            .into_par_iter()
            .map(|a| {
                let own = levels.first[a]..levels.first[a + 1];
                let functions = levels.functions.slice(s![.., own.clone()]);
                let mut turning = functions.to_owned();
                let here = &inertia[a * width..][..width];
                for (mut row, m) in turning.outer_iter_mut().zip(here) {
                    row *= 0.5 * (m[0] * x * x + 2.0 * m[1] * x * y + m[2] * y * y + m[3] * z * z);
                }
                (functions.t().dot(&turning)).dot(&kept.slice(s![own, ..]))
            })
            .collect();
        let views: Vec<_> = blocks.iter().map(|block| block.view()).collect();
        let raised =
            concatenate(Axis(0), &views).map_err(|error| SiError::runtime(error.to_string()))?;
        let mut h = product(&kept, &raised);
        for (i, energy) in levels.energies.iter().take(count).enumerate() {
            h[[i, i]] += energy;
        }
        let (energies, vectors) = lapack_symmetric_eigen(h)?;
        Ok(Levels {
            energies,
            first: levels.first.clone(),
            functions: levels.functions.clone(),
            vectors: product(&vectors.t().to_owned(), &kept.t().to_owned()),
        })
    }

    /// The integral and the partition function at each inverse temperature.
    fn traces(
        &self,
        [reactant, other]: [&Levels; 2],
        betas: &[f64],
    ) -> Result<Vec<Trace>, SiError> {
        let warmest = betas.iter().copied().fold(f64::INFINITY, f64::min);
        let highest = REACTANT / warmest;
        let ground = reactant.energies[0];
        let own = reactant.energies.mapv(|energy| energy - ground);
        let used = own.iter().take_while(|e| **e < highest).count();
        let mut both = product(&reactant.functions, &other.functions);
        for (a, own) in reactant.first.windows(2).enumerate() {
            let there = other.first[a]..other.first[a + 1];
            let mut rows = both.slice_mut(s![own[0]..own[1], ..]);
            rows.slice_mut(s![.., ..there.start]).fill(0.0);
            rows.slice_mut(s![.., there.end..]).fill(0.0);
        }
        let left = reactant.vectors.slice(s![..used, ..]).t().to_owned();
        let passed = product(&left, &both).t().to_owned();
        let squares = product(&passed, &other.vectors.t().to_owned()).mapv(|x| x * x);
        let trace = |beta: &f64| {
            let mut gaps = Gaps::new(other.energies[0] - ground - 0.01, highest);
            for (row, energy) in squares.outer_iter().zip(&own) {
                let weight = (-beta * energy).exp();
                for (square, level) in row.iter().zip(&other.energies) {
                    gaps.add(weight * square, energy - (level - ground));
                }
            }
            let [log, moved] = gaps.integral(*beta)?;
            let partition: f64 = own.iter().map(|e| (-beta * e).exp()).sum();
            let zero = beta * ground;
            Ok([log - zero, ln_certified(partition) - zero, moved])
        };
        betas.iter().map(trace).collect()
    }

    fn both(&self, degree: usize, basis: Basis) -> Result<[Levels; 2], SiError> {
        Ok([
            self.levels(0, degree, basis)?,
            self.levels(1, degree, basis)?,
        ])
    }

    /// The part of the rotation in `ln k` for each of `betas`, from levels with small angular
    /// momenta of the size at the warmest one.
    fn turns(
        &self,
        levels: &[Levels; 2],
        still: &[Trace],
        betas: &[f64],
    ) -> Result<Vec<f64>, SiError> {
        let warmest = betas.iter().copied().fold(f64::INFINITY, f64::min);
        let highest = self.top + self.bases[1].room + TURNING_ABOVE;
        let places = self.grid.places.par_iter();
        let inertia: Vec<[f64; 4]> = places
            .map(|[first, second, angle]| {
                (self.triangle).inverse_inertia([*first, *second, angle.cos()])
            })
            .collect();
        let turning: Result<Vec<Vec<Trace>>, SiError> = (self.triangle.momenta(1.0 / warmest))
            .into_iter()
            .map(|momentum| {
                let turned =
                    |state: usize| self.turned(&levels[state], &inertia, momentum, highest);
                let [own, other] = [turned(0)?, turned(1)?];
                self.traces([&own, &other], betas)
            })
            .collect();
        let turning = turning?;
        let mean = |i: usize, which: usize| {
            let by = [0, 1, 2, 3].map(|k| still[i][which] - turning[k][i][which]);
            let mixed = 0.5 * (by[3] - by[0] - by[1]);
            let determinant = by[2] * (by[0] * by[1] - mixed * mixed);
            match determinant > 0.0 && by[2] > 0.0 {
                true => Ok(-0.5 * ln_certified(determinant)),
                false => Err(SiError::runtime(
                    "the levels do not rise with the angular momentum",
                )),
            }
        };
        (0..betas.len())
            .map(|i| Ok(mean(i, 0)? - mean(i, 1)?))
            .collect()
    }

    /// The rates at all inverse temperatures. `groups` have those that are close enough for one size
    /// of the angular momentum.
    fn rates(&self, groups: &[Vec<f64>]) -> Result<Vec<OfLevels>, SiError> {
        let betas = groups.concat();
        let ratio = |[one, other, _]: Trace| one - other;
        let [fewer, own, more] = self.bases;
        let levels = self.both(0, own)?;
        let mut best = self.traces([&levels[0], &levels[1]], &betas)?;
        let (mut turns, mut from) = (Vec::with_capacity(betas.len()), 0);
        for group in groups {
            turns.extend(self.turns(&levels, &best[from..from + group.len()], group)?);
            from += group.len();
        }
        drop(levels);
        let of = |degree: usize, basis: Basis| {
            let levels = self.both(degree, basis)?;
            self.traces([&levels[0], &levels[1]], &betas)
        };
        let (smaller, lower) = (of(0, fewer)?, of(1, fewer)?);
        let rate = |i: usize, best: &[Trace], check: &[Trace]| OfLevels {
            log: ratio(best[i]) + turns[i],
            parts: [
                (ratio(best[i]) - ratio(check[i])).abs(),
                (ratio(lower[i]) - ratio(smaller[i])).abs(),
                best[i][2],
            ],
            rotation: Some(turns[i]),
        };
        let all = |best: &[Trace], check: &[Trace]| -> Vec<OfLevels> {
            (0..betas.len()).map(|i| rate(i, best, check)).collect()
        };
        let found = all(&best, &smaller);
        let is_open = |rate: &OfLevels| {
            rate.error() > LARGEST_ERROR && rate.error() - rate.parts[0] <= LARGEST_ERROR
        };
        if !found.iter().any(is_open) {
            return Ok(found);
        }
        // A larger basis with too many functions leaves the error as it is.
        let Ok(larger) = of(0, more) else {
            return Ok(found);
        };
        let check = std::mem::replace(&mut best, larger);
        Ok(all(&best, &check))
    }
}

impl LevelRates {
    fn of_a_bent_molecule(
        triangle: Triangle,
        betas: &[f64],
        ask: &mut Ask<'_>,
    ) -> Result<Self, SiError> {
        let mut energies = 0;
        let mut counted = |state: usize, place: [f64; 3]| {
            energies += 1;
            ask(state, place)
        };
        let region = Region::new(triangle, &mut counted)?;
        let groups = straight_levels::close_together(betas);
        let found = region.rates(&groups)?;
        let rates = groups.concat().into_iter().zip(found.into_iter().map(Ok));
        Ok(Self {
            rates: rates.collect(),
            energies,
        })
    }
}

impl Molecule {
    /// The order of the atoms of a bent molecule of three, with the light one that leaves first and
    /// the middle one second. `None` for another molecule, and for angles that were not tested.
    fn bent_order(&self) -> Option<[usize; 3]> {
        let middle = middle_of(&self.minimum);
        let is_line = |x: &[f64]| straight_levels::on_axis(x, None).is_some();
        if middle != middle_of(&self.crossing) || is_line(&self.minimum) || is_line(&self.crossing)
        {
            return None;
        }
        let mut order = [(middle + 1) % 3, middle, (middle + 2) % 3];
        let [minimum, crossing] = [&self.minimum, &self.crossing].map(|x| bonds_of(x, order));
        if (crossing[1] - minimum[1]).abs() > (crossing[0] - minimum[0]).abs() {
            order.reverse();
        }
        let angle = minimum[2].acos().to_degrees();
        let is_known = (ANGLES[0]..=ANGLES[1]).contains(&angle);
        (is_known && self.masses_amu[order[0]] < LIGHT).then_some(order)
    }

    /// The rate from the levels at the temperature of a row, for a bent molecule of three atoms with
    /// a light one that leaves. `None` for another molecule.
    pub(super) fn bent_levels(&self, beta: f64) -> Option<(usize, Result<OfLevels, SiError>)> {
        let engines = self.engines_of_three()?;
        let order = self.bent_order()?;
        self.known_levels(&engines.bent, beta, |betas| {
            self.levels_of_a_bent_one(engines, order, betas)
        })
    }

    fn levels_of_a_bent_one(
        &self,
        engines: &Engines,
        order: [usize; 3],
        betas: &[f64],
    ) -> Result<LevelRates, SiError> {
        self.require_free_product(engines)?;
        let [minimum, crossing] = [&self.minimum, &self.crossing].map(|x| bonds_of(x, order));
        let unit = |x: &[f64], from: usize, to: usize| -> [f64; 3] {
            let bond: [f64; 3] = std::array::from_fn(|k| x[3 * to + k] - x[3 * from + k]);
            let length = blue_norm2(&bond);
            bond.map(|part| part / length)
        };
        // Curvature by a bond, whose outer atom alone moves.
        let bend = |state: &State, x: &[f64], outer: usize| -> f64 {
            let along = unit(x, order[1], outer);
            let rows = (0..3).map(|k| {
                let row = &state.hessian[(3 * outer + k) * 9 + 3 * outer..][..3];
                along[k] * exact_dot_f64(row, &along)
            });
            rows.sum()
        };
        let states = [
            (&self.reactant, &self.minimum),
            (&self.crossed[0], &self.crossing),
            (&self.crossed[1], &self.crossing),
        ];
        let first = bend(&self.reactant, &self.minimum, order[0]);
        let second = states.map(|(state, x)| bend(state, x, order[2]));
        let second = second.into_iter().fold(0.0, f64::max);
        let roots: Vec<f64> = (0..9)
            .map(|i| (self.masses_amu[i / 3] * AMU_TO_AU).sqrt())
            .collect();
        let weighted = Array2::from_shape_fn((9, 9), |(i, j)| {
            let both = self.reactant.hessian[9 * i + j] + self.reactant.hessian[9 * j + i];
            0.5 * both / (roots[i] * roots[j])
        });
        let (squares, _) = eigh_of(weighted)?;
        if first.is_nan() || first <= 0.0 || second <= 0.0 || squares[6] <= 0.0 {
            return Err(SiError::value(
                "the reactant has no force against one of its vibrations",
            ));
        }
        let triangle = Triangle {
            masses: order.map(|i| self.masses_amu[i] * AMU_TO_AU),
            minimum,
            crossing,
            soft: [squares[6].sqrt(), squares[7].sqrt()],
            bends: [first, second],
        };
        // The plane of the minimum.
        let along = unit(&self.minimum, order[1], order[0]);
        let other = unit(&self.minimum, order[1], order[2]);
        let share = exact_dot_f64(&along, &other);
        let across: [f64; 3] = std::array::from_fn(|k| other[k] - share * along[k]);
        let length = blue_norm2(&across);
        let own = triangle.clone();
        let mut ask = |state: usize, bonds: [f64; 3]| {
            let mut x = [0.0; 9];
            for (atom, place) in order.iter().zip(own.places(bonds)) {
                for k in 0..3 {
                    x[3 * atom + k] = place[0] * along[k] + place[1] * across[k] / length;
                }
            }
            let (energy, _) = engines.states[state].borrow_mut().one(&x)?;
            Ok(energy - engines.zero)
        };
        LevelRates::of_a_bent_molecule(triangle, betas, &mut ask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water() -> Triangle {
        Triangle {
            masses: [1.008, 15.995, 2.014].map(|mass| mass * AMU_TO_AU),
            minimum: [1.8, 1.9, -0.25],
            crossing: [2.4, 1.9, -0.2],
            soft: [0.007, 0.016],
            bends: [0.5, 0.5],
        }
    }

    #[test]
    fn a_polynomial_of_two_bonds_and_the_angle_has_its_own_values_between_the_places() {
        let of = |[x, y, z]: [f64; 3]| {
            let (x, y, z) = (x - 2.0, y - 2.1, z - 1.8);
            0.3 + x * y * z - 0.2 * x.powi(8) + y.powi(3) * z.powi(5) + z.powi(2)
        };
        let grid = |along: i32| -> Vec<[f64; 3]> {
            let pairs = (0..12).flat_map(|i| (0..10).map(move |j| [i, j]));
            pairs
                .flat_map(|[i, j]| (0..along).map(move |k| [i, j, k].map(f64::from)))
                .map(|[i, j, k]| [1.1 + 0.2 * i, 1.7 + 0.1 * j, 1.2 + 0.12 * k])
                .collect()
        };
        let places = grid(11);
        let inside: Vec<usize> = (0..places.len()).collect();
        let mut asked = 0;
        let found = polynomial(&places, &inside, DEGREES[0], |place| {
            asked += 1;
            Ok(of(place))
        });
        assert_eq!(asked, 165);
        for (place, own) in places.iter().zip(found.unwrap()) {
            let exact = of(*place);
            assert!((own - exact).abs() < 1e-8, "{place:?}: {own} {exact}");
        }
        // Four angles have no fourth power.
        let places = grid(4);
        let inside: Vec<usize> = (0..places.len()).collect();
        let low = |[x, y, z]: [f64; 3]| x.powi(2) * y - z.powi(3);
        let found = polynomial(&places, &inside, DEGREES[0], |place| Ok(low(place)));
        for (place, own) in places.iter().zip(found.unwrap()) {
            assert!((own - low(*place)).abs() < 1e-8, "{place:?}: {own}");
        }
    }

    #[test]
    fn the_bonds_have_the_distance_from_the_centre_of_the_pair() {
        let triangle = water();
        let [apart, away, cosine] = [2.2, 1.7, -0.4];
        let [a, b, c] = triangle.places(triangle.bonds([apart, away, cosine]));
        let [first, second, _] = triangle.masses;
        let centre = [0, 1].map(|k| (first * a[k] + second * b[k]) / (first + second));
        let to = |x: [f64; 2], y: [f64; 2]| [x[0] - y[0], x[1] - y[1]];
        let (along, across) = (to(a, b), to(c, centre));
        let [bond, found] = [along, across].map(|[x, y]| x.hypot(y));
        assert!((bond - apart).abs() < 1e-12 && (found - away).abs() < 1e-12);
        let share = (along[0] * across[0] + along[1] * across[1]) / (bond * found);
        assert!((share - cosine).abs() < 1e-12, "{share}");
    }

    /// Main axes add their energies, and a longer bond turns with less.
    #[test]
    fn the_angular_momenta_have_their_energy_at_the_minimum() {
        let triangle = water();
        let energy = 1e-3;
        let momenta = triangle.momenta(energy);
        let at = |bonds: [f64; 3]| {
            let m = triangle.inverse_inertia(bonds);
            momenta.map(|[x, y, z]| {
                0.5 * (m[0] * x * x + 2.0 * m[1] * x * y + m[2] * y * y + m[3] * z * z)
            })
        };
        let found = at(triangle.minimum);
        for (own, times) in found.into_iter().zip([1.0, 1.0, 1.0, 2.0]) {
            assert!((own - times * energy).abs() < 1e-12, "{found:?}");
        }
        assert!(at(triangle.crossing)[2] < energy);
    }
}
