//! What the harmonic vibrations of a rate with engines leave out of its error.
//!
//! The rate has harmonic vibrations around the minimum of the reactant, and the path has them
//! around itself. The first order in `hbar` after this changes `ln Z` of a molecule at rest by
//!
//! ```text
//! -beta/8 V4 G G + beta/8 (V3 G) W^-2 (V3 G) + 1/12 int V3 V3 G G G + the turn of the molecule,
//! ```
//!
//! with the propagators `G` of the vibrations and of the rotation, as in [`crate::anharmonic`].
//! It is taken twice: at the minimum, and in the crossing at its lowest point, on the mean of
//! both surfaces that is flat there. A vibration that is the same in both states cancels in the
//! difference. That across the crossing has nothing to cancel with and counts in full.
//!
//! The crossing is not flat. The coordinate `z` across it follows the vibrations along it,
//! `z = Z_ab x_a x_b / 2 + Z_abc x_a x_b x_c / 6`, where `Z` comes from the difference of the two
//! surfaces. Without this a soft bend, which moves on an arc, has a large first order at the
//! crossing that is not there. `z` is constant in time, because the difference is zero in its mean
//! over the path and not at each moment. See [`Seam`].
//!
//! In a well with a flat part the first order can be half of the whole change. What the levels
//! along single vibrations add to it is in the error too, see [`levels`].
//!
//! The difference is no correction of the rate, because the path between the two has a part of its
//! own. It is put into the error. Only where wells of the reactant share a crossing point is it both.
//! The top between two wells changes their levels by far more than what the path has of its own, see
//! [`Molecule::first_order_of_shared_wells`].
//!
//! The derivatives come from gradients of the engines and are the same at every temperature. A
//! direction that turns the molecule takes none, because the energy does not change with the turn.
//! The energies along the vibrations go further at a higher temperature.

use ndarray::Array2;

mod levels;

use self::levels::{Added, Curve, Ground};
use super::super::reach::Vibrations;
use super::*;
use crate::anharmonic::{generators, noise_bar, Generator, NOISE_DRAWS};
use crate::node_hessians::random_sign;
use crate::quad::gauss_legendre_rule;
use crate::spectral::molecule_is_linear;

/// Largest share of an `ok` row: a factor of 1.35 in the rate.
pub(super) const LARGEST_SHARE: f64 = 0.3;
/// A first order in `ln Z` of this size says that the change is not small, and not how large it is.
const FIRST_ORDER: f64 = 1.0;
/// Step of the gradients in standard deviations of the lowest level of a vibration. Two steps on
/// each side are taken.
const STEP: f64 = 0.125;
/// Shares of the two surfaces in their difference.
const GAP: [f64; 2] = [1.0, -1.0];
/// Nodes in each part of [`half_period`].
const TIMES: usize = 16;

/// Two directions or three give the same derivative from different gradients.
#[derive(Clone, Copy, Debug)]
enum Way {
    Mean,
    Single,
}

/// First-order parts of `ln Z`: the fourth derivatives, both sums over third derivatives, the turn
/// of the molecule, and the slope of the difference of the surfaces along the crossing. What an arc
/// is in straight coordinates is in the first and not in the two sums, see [`arc`].
type Parts = [f64; 5];

/// What the first order leaves open in `ln k`.
#[derive(Clone, Debug)]
pub(super) struct AnharmonicShare {
    /// What the error of the rate gets.
    pub log_error: f64,
    /// The first order in `ln Z` at the minimum less that at the crossing, for each kind of
    /// crossing point. A rate with it is smaller by this.
    pub first_order: Vec<f64>,
    /// Whether the reactant curves down at the crossing point, along the curved crossing or across
    /// it. The vibrations at the minimum say little about the surface there.
    pub curves_down: bool,
}

impl AnharmonicShare {
    pub fn is_small(&self) -> bool {
        self.log_error < LARGEST_SHARE && !self.curves_down
    }

    /// `has_error` is whether the row has an error, which then contains this one.
    pub fn warning(&self, has_error: bool) -> Option<String> {
        let large = (self.log_error >= LARGEST_SHARE).then(|| {
            format!(
                "the vibrations are not harmonic, which can change the rate by a factor of {:.1}{}",
                exp_certified(self.log_error),
                if has_error {
                    ". The error has this factor"
                } else {
                    ""
                }
            )
        });
        let down = self.curves_down.then(|| {
            "the reactant curves down at the crossing point, where its vibrations at the minimum \
             say little"
                .to_string()
        });
        joined(large.into_iter().chain(down))
    }
}

/// A surface around one geometry, and what it is with other noise in the gradients.
struct Around {
    calm: Expansion,
    noisy: Vec<Expansion>,
    curves: Vec<Curve>,
    start: Vec<f64>,
    masses: Vec<f64>,
    /// How many of the two surfaces there are here, and the share of each in their mean.
    states: usize,
    shares: [f64; 2],
    /// Energy of the engines at the start.
    rest: f64,
}

impl Around {
    fn added(&self, beta: f64, engines: &Engines, cost: &mut Cost) -> Result<Added, SiError> {
        let ground = Ground {
            engines: &engines.states[..self.states],
            start: &self.start,
            masses: &self.masses,
            shares: self.shares,
            rest: self.rest,
            noise: engines.noise_of_an_evaluation(),
        };
        levels::added(&self.curves, beta, &ground, cost)
    }
}

impl Engines {
    /// Noise of an energy and of a component of a force of each surface.
    fn noise_of_an_evaluation(&self) -> [[f64; 2]; 2] {
        match &self.noise {
            Ok(Some(noise)) => [&noise.minimum, &noise.path[1]]
                .map(|noise| [noise.of_an_energy(), noise.of_a_force()]),
            // Without a known noise the row has no error anyway.
            _ => [[0.0; 2]; 2],
        }
    }
}

/// The surfaces around the minimum and around the lowest point of the crossing.
pub(super) struct Anharmonic {
    minimum: Around,
    /// One for each kind of crossing point with masses of its own.
    crossings: Vec<Around>,
}

/// The change of the parts of `ln Z` between two geometries.
fn changed(from: &Expansion, to: &Expansion, beta: f64, way: Way) -> Result<Parts, SiError> {
    let (from, to) = (from.parts(beta, way)?, to.parts(beta, way)?);
    Ok(std::array::from_fn(|part| from[part] - to[part]))
}

impl Anharmonic {
    fn share(
        &self,
        beta: f64,
        engines: &Engines,
        cost: &mut Cost,
    ) -> Result<AnharmonicShare, SiError> {
        let mut log_error = 0.0_f64;
        let mut first_order = Vec::with_capacity(self.crossings.len());
        let at_minimum = self.minimum.added(beta, engines, cost)?;
        for crossing in &self.crossings {
            let change = |way| changed(&self.minimum.calm, &crossing.calm, beta, way);
            let [mean, single] = [change(Way::Mean)?, change(Way::Single)?];
            let whole = exact_sum_f64(&mean);
            // The two gradients that give the same derivative do not agree in full.
            let open = (whole - exact_sum_f64(&single)).abs();
            let mut moved = [0.0; NOISE_DRAWS];
            let draws = self.minimum.noisy.iter().zip(&crossing.noisy);
            for (moved, (from, to)) in moved.iter_mut().zip(draws) {
                *moved = exact_sum_f64(&changed(from, to, beta, Way::Mean)?) - whole;
            }
            let at_crossing = crossing.added(beta, engines, cost)?;
            let levels = at_minimum.log - at_crossing.log;
            let sizes = exact_sum_f64(&mean.map(f64::abs)) + levels.abs();
            // The levels never make the error smaller.
            let share = whole.abs().max((whole + levels).abs()).max(0.5 * sizes);
            let of_levels =
                noise_bar(&[(at_minimum.noise + at_crossing.noise).sqrt(); NOISE_DRAWS]);
            log_error = log_error.max(share + open + noise_bar(&moved) + of_levels);
            first_order.push(whole);
        }
        if !log_error.is_finite() {
            return Err(SiError::runtime("the derivatives have no finite sum"));
        }
        Ok(AnharmonicShare {
            log_error,
            first_order,
            curves_down: self.crossings.iter().any(|crossing| {
                let seam = crossing.calm.seam.as_ref();
                seam.is_some_and(|seam| seam.reactant_curves_down)
            }),
        })
    }
}

/// The gradient in the mass-weighted coordinates after a change of these.
type Slope<'a> = dyn FnMut(&[f64]) -> Result<Vec<f64>, SiError> + 'a;

/// Third and fourth derivatives of a surface at one geometry, between directions of length one in
/// the mass-weighted coordinates: the vibrations first, then the turns.
struct Expansion {
    frequencies: Vec<f64>,
    turns: usize,
    /// `V3(i, j, k)`, as the mean over the gradients that give it and from one of them.
    third: [Vec<f64>; 2],
    /// `V4(i, i, j, j)`, the same two.
    fourth: [Vec<f64>; 2],
    /// How the turn `a` changes along the vibration `k` while the molecule turns about `b`:
    /// `x[(a * turns + b) * vibrations + k]`.
    turning: Vec<f64>,
    /// `V3(i, j, .)` for two vibrations as a vector.
    pairs: Vec<Vec<f64>>,
    /// Only for two surfaces.
    seam: Option<Seam>,
}

/// How the crossing of two surfaces curves away from its plane, and what the mean of both, which
/// is flat at the crossing point, does across it. The indices are those of [`Expansion`], `z` is
/// the direction of the slope of the difference `D` of the surfaces. All of `D` is over the size of
/// that slope.
struct Seam {
    /// `V(z, a)` and `V(z, z)` of the mean.
    slant: Vec<f64>,
    across: f64,
    /// `V3(z, a, b)` of the mean.
    third_across: Vec<f64>,
    /// `Z_ab = -D(a, b)`.
    bend: Vec<f64>,
    /// `D(z, a)` and `D(z, z)`.
    gap_slant: Vec<f64>,
    gap_across: f64,
    /// `D(a, b, b)`, the same two as in [`Expansion::third`], and `D(z, a, a)` for a vibration.
    gap_third: [Vec<f64>; 2],
    gap_third_across: Vec<f64>,
    /// Sum over the turns of how each changes along `z`.
    turning: f64,
    reactant_curves_down: bool,
}

/// Of a term in which a stiff vibration `k` follows two others, the part that an arc has in
/// straight coordinates. A bend on an arc has a fourth derivative there that the sums over third
/// derivatives take back.
fn arc(k: f64, others: [f64; 2]) -> f64 {
    if k > 0.0 {
        (1.0 - others[0] / k * (others[1] / k)).max(0.0)
    } else {
        0.0
    }
}

/// Directions at a geometry and how they turn with the molecule: the vibrations first, then the
/// turns, whose vectors have a length of their own.
struct Frame<'a> {
    modes: &'a [(f64, Vec<f64>)],
    turns: Vec<(Generator, f64)>,
    ways: Vec<Vec<f64>>,
}

impl<'a> Frame<'a> {
    fn new(x: &[f64], masses: &[f64], modes: &'a [(f64, Vec<f64>)]) -> Result<Self, SiError> {
        let turns = turns(x, masses)?;
        let y: Vec<f64> = x.iter().zip(masses).map(|(x, m)| x * m.sqrt()).collect();
        let ways = turns.iter().map(|(turn, _)| turn.at(&y)).collect();
        Ok(Self { modes, turns, ways })
    }

    fn size(&self) -> usize {
        self.modes.len() + self.turns.len()
    }

    fn leg(&self, k: usize) -> &[f64] {
        match k.checked_sub(self.modes.len()) {
            Some(a) => &self.ways[a],
            None => &self.modes[k].1,
        }
    }

    fn length(&self, k: usize) -> f64 {
        k.checked_sub(self.modes.len())
            .map_or(1.0, |a| self.turns[a].1)
    }

    fn turned(&self, a: usize, v: &[f64]) -> Vec<f64> {
        self.turns[a].0.turned(v, 1.0).unwrap_or_default()
    }

    /// The third derivative along the turn `a`, by the derivative of `V(x + e L x) = V(x)`.
    fn with_turn(&self, hessian: &Array2<f64>, a: usize, b: &[f64], c: &[f64]) -> f64 {
        -curvature(hessian, &self.turned(a, b), c) - curvature(hessian, b, &self.turned(a, c))
    }

    /// How the turn `a` changes along `v` while the molecule turns about `b`.
    fn turning(&self, a: usize, b: usize, v: &[f64]) -> f64 {
        exact_dot_f64(&self.ways[a], &self.turned(b, v)) / self.turns[a].1.powi(2)
    }
}

fn curvature(hessian: &Array2<f64>, b: &[f64], c: &[f64]) -> f64 {
    let rows = hessian.rows().into_iter();
    let along: Vec<f64> = rows.map(|row| exact_dot_f64(&row.to_vec(), c)).collect();
    exact_dot_f64(b, &along)
}

/// Times from 0 to half of `beta` with their weights. The parts double in length from one period
/// of the `fastest` vibration on, because its propagator falls within that time at any
/// temperature.
fn half_period(beta: f64, fastest: f64) -> Result<Vec<[f64; 2]>, SiError> {
    let rule = gauss_legendre_rule(TIMES)?;
    let mut end = 0.5 * beta;
    let mut times = Vec::new();
    loop {
        let start = if end * fastest > 1.0 { 0.5 * end } else { 0.0 };
        let half = 0.5 * (end - start);
        let nodes = rule.nodes.iter().zip(&rule.weights);
        times.extend(nodes.map(|(x, weight)| [start + half * (x + 1.0), half * weight]));
        if start == 0.0 {
            return Ok(times);
        }
        end = start;
    }
}

/// The turns about the principal axes of a molecule, each with its length.
fn turns(x: &[f64], masses: &[f64]) -> Result<Vec<(Generator, f64)>, SiError> {
    let linear = molecule_is_linear(x, masses)?;
    let all = generators(x, masses, ExternalMotion::Molecule { linear })?;
    let own: Vec<_> = all.into_iter().filter(|one| one.turn.is_some()).collect();
    let y: Vec<f64> = x.iter().zip(masses).map(|(x, m)| x * m.sqrt()).collect();
    let along: Vec<Vec<f64>> = own.iter().map(|one| one.at(&y)).collect();
    let n = own.len();
    let gram: Vec<f64> = (0..n * n)
        .map(|k| exact_dot_f64(&along[k / n], &along[k % n]))
        .collect();
    let (moments, axes) = linalg::eigh(&gram, n)?;
    let mixed = |of: &dyn Fn(&Generator) -> &[f64], k: usize| -> Vec<f64> {
        let mut sum = vec![0.0; of(&own[0]).len()];
        for (a, one) in own.iter().enumerate() {
            let part = axes[a * n + k];
            (sum.iter_mut().zip(of(one))).for_each(|(sum, value)| *sum += part * value);
        }
        sum
    };
    Ok((0..n)
        .map(|k| {
            let turned = Generator {
                shift: mixed(&|one| &one.shift, k),
                turn: Some(mixed(&|one| one.turn.as_deref().unwrap_or(&[]), k)),
            };
            (turned, moments[k].sqrt())
        })
        .collect())
}

impl Expansion {
    /// `rest` is the gradient without a change.
    fn new(
        x: &[f64],
        masses: &[f64],
        modes: &[(f64, Vec<f64>)],
        hessian: &Array2<f64>,
        rest: &[f64],
        slope: &mut Slope,
    ) -> Result<Self, SiError> {
        let n = modes.len();
        let frame = Frame::new(x, masses, modes)?;
        let size = frame.size();
        // Each vibration as long as its standard deviation in the lowest level.
        let widths: Vec<f64> = modes.iter().map(|(w, _)| 1.0 / (2.0 * w).sqrt()).collect();
        let mut along = |parts: &[usize]| -> Result<[Vec<f64>; 2], SiError> {
            let mut at = |steps: f64| {
                let mut change = vec![0.0; x.len()];
                for k in parts {
                    let length = steps * STEP * widths[*k];
                    (change.iter_mut().zip(&modes[*k].1)).for_each(|(c, part)| *c += length * part);
                }
                slope(&change)
            };
            let [back, less, more, forth] = [at(-2.0)?, at(-1.0)?, at(1.0)?, at(2.0)?];
            let sum = |weights: [f64; 5], over: f64| -> Vec<f64> {
                (0..x.len())
                    .map(|k| {
                        let values = [back[k], less[k], rest[k], more[k], forth[k]];
                        exact_dot_f64(&values, &weights) / over
                    })
                    .collect()
            };
            Ok([
                sum([-1.0, 16.0, -30.0, 16.0, -1.0], 12.0 * STEP.powi(2)),
                sum([-1.0, 2.0, 0.0, -2.0, 1.0], 2.0 * STEP.powi(3)),
            ])
        };
        let own: Vec<[Vec<f64>; 2]> = (0..n).map(|i| along(&[i])).collect::<Result<_, _>>()?;
        let project = |of: &[f64], k: usize| exact_dot_f64(of, &modes[k].1);
        let scaled = |of: &[f64], k: usize| widths[k] * project(of, k);

        // `V3(i, j, ·)` as a vector, and `V4(i, i, j, j)`.
        let mut pairs = vec![Vec::new(); n * n];
        let mut fourth = [vec![0.0; size * size], vec![0.0; size * size]];
        for i in 0..n {
            let square = widths[i].powi(2);
            pairs[i * n + i] = own[i][0].iter().map(|value| value / square).collect();
            let value = scaled(&own[i][1], i) / square.powi(2);
            fourth.iter_mut().for_each(|f| f[i * size + i] = value);
            for j in 0..i {
                let [third, both] = along(&[i, j])?;
                let area = widths[i] * widths[j];
                let mixed: Vec<f64> = (0..x.len())
                    .map(|k| 0.5 * exact_sum_f64(&[third[k], -own[i][0][k], -own[j][0][k]]) / area)
                    .collect();
                pairs[i * n + j] = mixed.clone();
                pairs[j * n + i] = mixed;
                let [iiii, iiij] = [i, j].map(|k| scaled(&own[i][1], k));
                let [jjjj, ijjj] = [j, i].map(|k| scaled(&own[j][1], k));
                let first = exact_sum_f64(&[scaled(&both, i), -iiii, -3.0 * iiij, -ijjj]) / 3.0;
                let second = exact_sum_f64(&[scaled(&both, j), -jjjj, -3.0 * ijjj, -iiij]) / 3.0;
                for (f, value) in fourth.iter_mut().zip([0.5 * (first + second), first]) {
                    f[i * size + j] = value / area.powi(2);
                    f[j * size + i] = value / area.powi(2);
                }
            }
        }

        let (leg, length) = (|k: usize| frame.leg(k), |k: usize| frame.length(k));
        let with_turn = |a: usize, b: &[f64], c: &[f64]| frame.with_turn(hessian, a, b, c);
        let mut third = [vec![0.0; size.pow(3)], vec![0.0; size.pow(3)]];
        for i in 0..size {
            for j in 0..=i {
                for k in 0..=j {
                    let values = match i.checked_sub(n) {
                        Some(a) => [with_turn(a, leg(j), leg(k)); 2],
                        None => {
                            let ways = [(i, j, k), (i, k, j), (j, k, i)];
                            let ways = ways.map(|(a, b, c)| project(&pairs[a * n + b], c));
                            [exact_sum_f64(&ways) / 3.0, ways[0]]
                        }
                    };
                    let lengths = length(i) * length(j) * length(k);
                    for (t, value) in third.iter_mut().zip(values) {
                        for [a, b, c] in [
                            [i, j, k],
                            [i, k, j],
                            [j, i, k],
                            [j, k, i],
                            [k, i, j],
                            [k, j, i],
                        ] {
                            t[(a * size + b) * size + c] = value / lengths;
                        }
                    }
                }
            }
        }
        for (a, way) in frame.ways.iter().enumerate() {
            let twice = frame.turned(a, way);
            for k in 0..size {
                // `V4(g, g, b, b)` with `b` a vibration or another turn.
                let b = leg(k);
                let first = match k.checked_sub(n) {
                    Some(other) => with_turn(other, &twice, b),
                    None => exact_dot_f64(&twice, &pairs[k * n + k]),
                };
                let value = -first - 2.0 * with_turn(a, &frame.turned(a, b), b);
                let value = value / (length(n + a) * length(k)).powi(2);
                for f in &mut fourth {
                    f[(n + a) * size + k] = value;
                    f[k * size + n + a] = value;
                }
            }
        }
        let count = frame.turns.len();
        let mut turning = vec![0.0; count * count * n];
        for a in 0..count {
            for b in 0..count {
                for (k, (_, mode)) in modes.iter().enumerate() {
                    turning[(a * count + b) * n + k] = frame.turning(a, b, mode);
                }
            }
        }
        Ok(Self {
            frequencies: modes.iter().map(|(frequency, _)| *frequency).collect(),
            turns: count,
            third,
            fourth,
            turning,
            seam: None,
            pairs,
        })
    }

    /// Adds the curved crossing with the slope `normal` of the difference of two surfaces. `gap` is
    /// this difference in the same directions, and `reactant` the Hessian of the first surface, of
    /// which the mean has the `share` 1 less that of the second.
    fn with_seam(
        mut self,
        frame: &Frame,
        gap: &Self,
        [mean, difference, reactant]: [&Array2<f64>; 3],
        normal: &[f64],
        share: f64,
    ) -> Result<Self, SiError> {
        let (n, size) = (frame.modes.len(), frame.size());
        let steep = blue_norm2(normal);
        let z: Vec<f64> = normal.iter().map(|value| value / steep).collect();
        let unit = |k: usize| -> Vec<f64> {
            let length = frame.length(k);
            frame.leg(k).iter().map(|value| value / length).collect()
        };
        let units: Vec<Vec<f64>> = (0..size).map(unit).collect();
        let table = |of: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
            (0..size * size)
                .map(|at| of(at / size, at % size))
                .collect()
        };
        let row = |hessian: &Array2<f64>| -> Vec<f64> {
            units
                .iter()
                .map(|unit| curvature(hessian, &z, unit))
                .collect()
        };
        let third_across = |hessian: &Array2<f64>, own: &Self, a: usize, b: usize| -> f64 {
            let turn = [(a, b), (b, a)]
                .into_iter()
                .find_map(|(turn, other)| turn.checked_sub(n).map(|turn| (turn, other)));
            match turn {
                Some((turn, other)) => {
                    frame.with_turn(hessian, turn, &z, &units[other]) / frame.turns[turn].1
                }
                None => exact_dot_f64(&own.pairs[a * n + b], &z),
            }
        };
        let bend = table(&|a, b| -curvature(difference, &units[a], &units[b]) / steep);
        // Along the crossing the energy of the reactant follows its own slope across it.
        let own = |k: usize| if k < n { &units[k] } else { &z };
        let along: Vec<f64> = (0..(n + 1).pow(2))
            .map(|at| {
                let (a, b) = (at / (n + 1), at % (n + 1));
                let follows = if a < n && b < n {
                    share * steep * bend[a * size + b]
                } else {
                    0.0
                };
                curvature(reactant, own(a), own(b)) + follows
            })
            .collect();
        let curvatures = linalg::eigvalsh_values(&along, n + 1)?;
        self.seam = Some(Seam {
            slant: row(mean),
            across: curvature(mean, &z, &z),
            third_across: table(&|a, b| third_across(mean, &self, a, b)),
            gap_slant: row(difference).iter().map(|value| value / steep).collect(),
            gap_across: curvature(difference, &z, &z) / steep,
            gap_third: [0, 1]
                .map(|way| table(&|a, b| gap.third[way][(a * size + b) * size + b] / steep)),
            gap_third_across: (0..n)
                .map(|a| third_across(difference, gap, a, a) / steep)
                .collect(),
            turning: (0..frame.turns.len())
                .map(|a| frame.turning(a, a, &z))
                .sum(),
            bend,
            reactant_curves_down: curvatures.iter().any(|curvature| *curvature < 0.0),
        });
        Ok(self)
    }

    fn parts(&self, beta: f64, way: Way) -> Result<Parts, SiError> {
        let n = self.frequencies.len();
        let size = n + self.turns;
        let width = |k: usize| match self.frequencies.get(k) {
            Some(w) => 0.5 / (w * (0.5 * beta * w).tanh()),
            None => beta / 12.0,
        };
        let widths: Vec<f64> = (0..size).map(width).collect();
        let fastest = self.frequencies.iter().copied().fold(0.0, f64::max);
        let times = half_period(beta, fastest)?;
        let propagator = |k: usize, time: f64| match self.frequencies.get(k) {
            Some(w) => {
                let ends = (-w * time).exp() + (-w * (beta - time)).exp();
                ends / (2.0 * w * -(-beta * w).exp_m1())
            }
            None => beta / 12.0 - 0.5 * time + 0.5 * time * time / beta,
        };
        let over_time: Vec<Vec<f64>> = (0..size)
            .map(|k| times.iter().map(|[time, _]| propagator(k, *time)).collect())
            .collect();
        let (third, fourth) = (&self.third[way as usize], &self.fourth[way as usize]);
        let along: Vec<f64> = (0..size)
            .map(|i| exact_dot_f64(&fourth[i * size..(i + 1) * size], &widths))
            .collect();
        let quartic = -0.125 * beta * exact_dot_f64(&along, &widths);
        let soft: Vec<f64> = self.frequencies.iter().map(|w| 1.0 / (w * w)).collect();
        let frequency = |k: usize| self.frequencies.get(k).copied().unwrap_or(0.0);
        let row = |of: &[f64], a: usize| of[a * size..(a + 1) * size].to_vec();

        // Both sums over third derivatives, and the parts of them that an arc has. The largest of
        // three frequencies is the one that follows.
        let mut pulls: Vec<f64> = (0..n)
            .map(|k| {
                let own: Vec<f64> = (0..size)
                    .map(|i| third[(i * size + i) * size + k])
                    .collect();
                exact_dot_f64(&own, &widths)
            })
            .collect();
        let mut arcs = [0.0; 2];
        for k in 0..n {
            let pull: Vec<f64> = (0..size)
                .map(|i| {
                    let curved = self.seam.as_ref().map_or(0.0, |seam| {
                        seam.slant[k] * seam.bend[i * size + i]
                            + 2.0 * seam.slant[i] * seam.bend[i * size + k]
                    });
                    widths[i] * (third[(i * size + i) * size + k] + curved)
                })
                .collect();
            for i in 0..size {
                for j in 0..size {
                    let part = arc(frequency(k), [frequency(i), frequency(j)]);
                    arcs[0] += 0.125 * beta * soft[k] * part * pull[i] * pull[j];
                }
            }
        }
        // All of these are positive.
        let mut sunset = 0.0;
        // Mean over the time of the product of two propagators.
        let mut together = vec![0.0; size * size];
        for (at, [_, weight]) in times.iter().enumerate() {
            let g: Vec<f64> = over_time.iter().map(|own| own[at]).collect();
            let (mut sum, mut of_arcs) = (0.0, 0.0);
            for (pair, row) in third.chunks_exact(size).enumerate() {
                let (i, j) = (pair / size, pair % size);
                together[pair] += 2.0 / beta * weight * g[i] * g[j];
                for (k, (t, own)) in row.iter().zip(&g).enumerate() {
                    let part = t * t * own * g[i] * g[j];
                    let mut three = [i, j, k].map(frequency);
                    three.sort_by(f64::total_cmp);
                    sum += part;
                    of_arcs += arc(three[2], [three[0], three[1]]) * part;
                }
            }
            sunset += beta / 6.0 * weight * sum;
            arcs[1] += beta / 6.0 * weight * of_arcs;
        }

        // What the coordinate across the crossing adds. It is constant in time, so a coordinate
        // along the crossing meets it with its own mean over the time.
        let (mut slope, mut bent) = (0.0, [0.0; 2]);
        if let Some(seam) = &self.seam {
            let still: Vec<f64> = (0..size)
                .map(|k| soft.get(k).map_or(0.0, |soft| soft / beta))
                .collect();
            let diagonal = |of: &[f64]| (0..size).map(|a| of[a * size + a]).collect::<Vec<_>>();
            let bends = diagonal(&seam.bend);
            let height = exact_dot_f64(&bends, &widths);
            let held: Vec<f64> = seam.slant.iter().zip(&still).map(|(h, g)| h * g).collect();
            let follow: Vec<f64> = (0..size)
                .map(|a| exact_dot_f64(&row(&seam.bend, a), &held))
                .collect();
            for (k, pull) in pulls.iter_mut().enumerate() {
                *pull += seam.slant[k] * height + 2.0 * follow[k];
            }
            let gap_third = &seam.gap_third[way as usize];
            let gap_pull: Vec<f64> = (0..size)
                .map(|a| exact_dot_f64(&row(gap_third, a), &widths))
                .collect();
            let over = |left: &[f64], right: &[f64]| -> f64 {
                let terms = left.iter().zip(right).zip(&together);
                terms.map(|((left, right), both)| left * right * both).sum()
            };
            let square = over(&seam.bend, &seam.bend);
            let loops = exact_sum_f64(&[
                -0.125 * beta * seam.across * height * height,
                -0.25 * beta * height * exact_dot_f64(&diagonal(&seam.third_across), &widths),
                0.5 * beta * exact_dot_f64(&held, &gap_pull),
                0.5 * beta * height * exact_dot_f64(&held, &seam.gap_slant),
            ]);
            let of_third: f64 = (0..size)
                .map(|a| {
                    let own = &third[a * size * size..(a + 1) * size * size];
                    held[a] * over(own, &seam.bend)
                })
                .sum();
            let followed: f64 = follow.iter().zip(&still).map(|(f, g)| f * f * g).sum();
            let gap_held: Vec<f64> = (seam.gap_slant.iter().zip(&still))
                .map(|(c, g)| c * g)
                .collect();
            let crossed = exact_sum_f64(&[
                0.5 * beta * beta * of_third,
                0.25 * beta * beta * exact_dot_f64(&seam.slant, &held) * square,
                0.5 * beta * beta * followed,
                -0.25 * beta * seam.across * square,
                -0.5 * beta * over(&seam.third_across, &seam.bend),
                beta * exact_dot_f64(&follow, &gap_held),
            ]);
            arcs[0] += loops;
            arcs[1] += crossed;
            bent = [loops, crossed];

            // The mean of `-ln` of the slope of the difference across the crossing. A turn does
            // not change it.
            let traces: Vec<f64> = (0..n).map(|k| self.trace(k)).collect();
            let mut terms = vec![-0.5 * seam.gap_across * exact_dot_f64(&bends[..n], &widths[..n])];
            for k in 0..n {
                let c = seam.gap_slant[k];
                terms.push(0.5 * c * pulls[k] * soft[k]);
                terms.push(-0.5 * seam.gap_third_across[k] * widths[k]);
                terms.push(c * c * still[k]);
                terms.push(-traces[k] * c * still[k]);
            }
            slope = exact_sum_f64(&terms);
        }
        let squares: Vec<f64> = pulls.iter().map(|pull| pull * pull).collect();
        let tadpoles = 0.125 * beta * exact_dot_f64(&squares, &soft);

        let turned = |a: usize, b: usize, k: usize| self.turning[(a * self.turns + b) * n + k];
        let mut turn = Vec::new();
        for k in 0..n {
            let trace = self.trace(k);
            turn.push(-0.5 * trace * pulls[k] * soft[k]);
            turn.push(0.5 * trace * trace * soft[k] / beta);
            for a in 0..self.turns {
                for b in 0..self.turns {
                    turn.push(-0.5 * turned(a, b, k) * turned(b, a, k) * soft[k] / beta);
                }
            }
        }
        if let Some(seam) = &self.seam {
            let bends: Vec<f64> = (0..size).map(|a| seam.bend[a * size + a]).collect();
            turn.push(0.5 * seam.turning * exact_dot_f64(&bends, &widths));
        }
        Ok([
            exact_sum_f64(&[quartic, arcs[0], arcs[1]]),
            exact_sum_f64(&[tadpoles, bent[0], -arcs[0]]),
            exact_sum_f64(&[sunset, bent[1], -arcs[1]]),
            exact_sum_f64(&turn),
            slope,
        ])
    }

    /// How the moments of inertia change along a vibration.
    fn trace(&self, k: usize) -> f64 {
        let n = self.frequencies.len();
        let own: Vec<f64> = (0..self.turns)
            .map(|a| self.turning[(a * self.turns + a) * n + k])
            .collect();
        exact_sum_f64(&own)
    }
}

impl Molecule {
    /// What the error of a row has to have for vibrations that are not harmonic. `None` without
    /// engines, for two atoms, whose rate is compared with the exact one, and with a coupling of
    /// its own, where [`Self::reach`] looks at the vibrations.
    pub(super) fn anharmonic_share(
        &self,
        beta: f64,
        cost: &mut Cost,
    ) -> Option<Result<AnharmonicShare, SiError>> {
        let engines = self.engines.as_ref()?;
        if self.modes() < 2 || self.has_coupling() {
            return None;
        }
        let look = || self.expansions(engines, cost);
        let known = engines.anharmonic.get_or_init(look);
        Some(match known {
            Ok(known) => known.share(beta, engines, cost),
            Err(error) => Err(error.clone()),
        })
    }

    /// How much smaller the first order makes the logarithm of the rate through each kind of crossing
    /// point that wells of the reactant share. Zero for all other molecules, where it is no better
    /// than the harmonic rate, and from [`FIRST_ORDER`] on. The error keeps the whole share, because
    /// the first order is not the whole change.
    pub(super) fn first_order_of_shared_wells(&self, share: &AnharmonicShare) -> Vec<f64> {
        let is_shared = self.crossings.wells > 1;
        let counts = |own: f64| is_shared && own.abs() < FIRST_ORDER;
        let of_kinds = share.first_order.iter();
        of_kinds
            .map(|own| if counts(*own) { *own } else { 0.0 })
            .collect()
    }

    fn expansions(&self, engines: &Engines, cost: &mut Cost) -> Result<Anharmonic, SiError> {
        let noise = engines.noise_of_an_evaluation().map(|[_, force]| force);
        let mut around = |x: &[f64], masses: &[f64], states: &[State], shares: [f64; 2]| {
            let surfaces = |_: &[f64]| Ok(states.to_vec());
            let vibrations = Vibrations::new(x, masses, &surfaces)?;
            let hessian_of = |shares: [f64; 2]| {
                let hessian: Vec<f64> = (0..x.len() * x.len())
                    .map(|k| {
                        let parts = states.iter().zip(shares);
                        exact_sum_f64(
                            &parts
                                .map(|(s, share)| share * s.hessian[k])
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect();
                mass_weighted(&hessian, masses)
            };
            let hessian = hessian_of(shares)?;
            let mixed =
                |gradients: &[Vec<f64>], shares: [f64; 2], signs: &mut Option<u64>| -> Vec<f64> {
                    (0..x.len())
                        .map(|k| {
                            let parts = gradients.iter().zip(shares).zip(noise);
                            let parts: Vec<f64> = parts
                                .map(|((g, share), noise)| {
                                    let wrong =
                                        signs.as_mut().map(|state| random_sign(state, noise));
                                    share * (g[k] + wrong.unwrap_or(0.0))
                                })
                                .collect();
                            exact_sum_f64(&parts) / masses[k].sqrt()
                        })
                        .collect()
                };
            let rest: Vec<Vec<f64>> = states.iter().map(|state| state.gradient.clone()).collect();
            let mut known: Vec<Vec<Vec<f64>>> = Vec::new();
            let mut slope = |change: &[f64]| {
                let moved = vibrations.moved(x, change);
                let gradients = (engines.states.iter().take(states.len()))
                    .map(|engine| {
                        cost.gradients += 1;
                        Ok(engine.borrow_mut().one(&moved)?.1)
                    })
                    .collect::<Result<Vec<_>, SiError>>()?;
                known.push(gradients);
                Ok(mixed(&known[known.len() - 1], shares, &mut None))
            };
            let modes = vibrations.modes();
            // The gradients of the mean give the difference of the surfaces too, with the same
            // noise when they are drawn from the same number.
            let again = |shares: [f64; 2],
                         hessian: &Array2<f64>,
                         draw: Option<u64>,
                         known: &[Vec<Vec<f64>>]| {
                let (mut signs, mut calls) = (draw, known.iter());
                let rest = mixed(&rest, shares, &mut signs);
                let mut slope = |_: &[f64]| match calls.next() {
                    Some(gradients) => Ok(mixed(gradients, shares, &mut signs)),
                    None => Err(SiError::runtime("a gradient has not been calculated")),
                };
                Expansion::new(x, masses, modes, hessian, &rest, &mut slope)
            };
            let curved = |own: Expansion, draw: Option<u64>, known: &[Vec<Vec<f64>>]| {
                if states.len() < 2 {
                    return Ok(own);
                }
                let [gap, reactant] = [hessian_of(GAP)?, hessian_of([1.0, 0.0])?];
                let difference = again(GAP, &gap, draw, known)?;
                let normal = mixed(&rest, GAP, &mut None);
                let frame = Frame::new(x, masses, modes)?;
                own.with_seam(
                    &frame,
                    &difference,
                    [&hessian, &gap, &reactant],
                    &normal,
                    shares[1],
                )
            };
            let exact = mixed(&rest, shares, &mut None);
            let calm = Expansion::new(x, masses, modes, &hessian, &exact, &mut slope)?;
            let calm = curved(calm, None, &known)?;
            let draws = if noise == [0.0; 2] {
                0
            } else {
                NOISE_DRAWS as u64
            };
            let noisy = (0..draws)
                .map(|draw| {
                    let draw = Some(draw << 32);
                    curved(again(shares, &hessian, draw, &known)?, draw, &known)
                })
                .collect::<Result<Vec<_>, SiError>>()?;
            let normal = (states.len() > 1).then(|| mixed(&rest, GAP, &mut None));
            let energies = states.iter().zip(shares);
            let energies = energies.map(|(state, share)| share * state.energy);
            Ok::<_, SiError>(Around {
                curves: Curve::all(&calm, modes, normal.as_deref()),
                calm,
                noisy,
                start: x.to_vec(),
                masses: masses.to_vec(),
                states: states.len(),
                shares,
                rest: engines.zero + energies.sum::<f64>(),
            })
        };
        let masses = coordinate_masses(&self.masses_amu);
        let reactant = std::slice::from_ref(&self.reactant);
        let minimum = around(&self.minimum, &masses, reactant, [1.0, 0.0])?;
        let crossings = (self.crossings.kinds.iter())
            .map(|kind| {
                let masses = coordinate_masses(&kind.masses);
                let share = share_of_the_product(&self.crossed, &masses);
                around(&self.crossing, &masses, &self.crossed, [1.0 - share, share])
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Anharmonic { minimum, crossings })
    }
}

/// The part of the product in the mean of both surfaces that is flat at the lowest point of their
/// crossing.
fn share_of_the_product(crossed: &[State; 2], masses: &[f64]) -> f64 {
    let [reactant, product] = crossed.each_ref().map(|state| -> Vec<f64> {
        let parts = state.gradient.iter().zip(masses);
        parts.map(|(g, m)| g / m.sqrt()).collect()
    });
    let normal: Vec<f64> = reactant.iter().zip(&product).map(|(r, p)| r - p).collect();
    exact_dot_f64(&reactant, &normal) / exact_dot_f64(&normal, &normal)
}

#[cfg(test)]
mod tests {
    use super::super::narrow::tests::bond_with;
    use super::*;
    use crate::anharmonic::tests::{at_rest, Springs};
    use crate::pes::Pes;

    fn expansion_of(x: &[f64], atoms: &[f64]) -> Expansion {
        let masses: Vec<f64> = atoms.iter().flat_map(|m| [*m; 3]).collect();
        let d = x.len();
        let mut springs = Springs::at_rest(0.3, x);
        let mut hessian = Vec::new();
        for k in 0..d {
            let unit: Vec<f64> = (0..d).map(|i| f64::from(i == k)).collect();
            hessian.extend(springs.product(x, &unit).unwrap());
        }
        let state = State {
            energy: 0.0,
            gradient: vec![0.0; d],
            hessian,
        };
        let surfaces = |_: &[f64]| Ok(vec![state.clone()]);
        let vibrations = Vibrations::new(x, &masses, &surfaces).unwrap();
        let mut slope = |change: &[f64]| {
            let moved = vibrations.moved(x, change);
            let gradient = springs.evaluate(&moved, 1, d, 1).gradient.unwrap();
            let parts = gradient.iter().zip(&masses);
            Ok(parts.map(|(g, m)| g / m.sqrt()).collect())
        };
        let hessian = mass_weighted(&state.hessian, &masses).unwrap();
        Expansion::new(
            x,
            &masses,
            vibrations.modes(),
            &hessian,
            &vec![0.0; d],
            &mut slope,
        )
        .unwrap()
    }

    #[test]
    fn the_parts_at_a_minimum_are_those_of_a_path_at_rest() {
        let bent = [0.0, 0.0, 0.0, 1.8, 0.0, 0.0, -0.4, 1.7, 0.0];
        let straight = [0.0, 0.0, 0.0, 1.4, 0.0, 0.0];
        for (x, atoms) in [
            (&bent[..], &[29000.0, 1837.0, 1837.0][..]),
            (&straight[..], &[1837.0, 1837.0][..]),
        ] {
            let expansion = expansion_of(x, atoms);
            for beta in [500.0, 2000.0] {
                let known = at_rest(0.3, x, atoms, beta).gamma;
                for way in [Way::Mean, Way::Single] {
                    let own = exact_sum_f64(&expansion.parts(beta, way).unwrap());
                    assert!(
                        (own - known).abs() < 0.01 * known.abs(),
                        "{own} {known} {way:?}"
                    );
                }
            }
        }
    }

    /// Energy of three atoms and its slopes with their two bonds and the cosine of their angle.
    type Shape = fn([f64; 3]) -> (f64, [f64; 3]);

    /// The gradient of a shape. The second atom is the middle one.
    fn slope_of(shape: Shape, x: &[f64]) -> (f64, Vec<f64>) {
        let bond = |end: usize| -> Vec<f64> { (0..3).map(|k| x[end + k] - x[3 + k]).collect() };
        let (a, b) = (bond(0), bond(6));
        let [r, s] = [&a, &b].map(|bond| exact_dot_f64(bond, bond).sqrt());
        let cosine = exact_dot_f64(&a, &b) / (r * s);
        let (energy, [along_r, along_s, turn]) = shape([r, s, cosine]);
        let mut gradient = vec![0.0; 9];
        for k in 0..3 {
            let first = along_r * a[k] / r + turn * (b[k] / (r * s) - cosine * a[k] / (r * r));
            let last = along_s * b[k] / s + turn * (a[k] / (r * s) - cosine * b[k] / (s * s));
            gradient[k] = first;
            gradient[6 + k] = last;
            gradient[3 + k] = -first - last;
        }
        (energy, gradient)
    }

    fn state_of(shape: Shape, x: &[f64]) -> State {
        let step = 1e-4;
        let mut hessian = Vec::new();
        for k in 0..x.len() {
            let at = |steps: f64| {
                let mut moved = x.to_vec();
                moved[k] += steps * step;
                slope_of(shape, &moved).1
            };
            let points = [at(-2.0), at(-1.0), at(1.0), at(2.0)];
            hessian.extend((0..x.len()).map(|i| {
                let values = points.each_ref().map(|point| point[i]);
                exact_dot_f64(&values, &[1.0, -8.0, 8.0, -1.0]) / (12.0 * step)
            }));
        }
        let (energy, gradient) = slope_of(shape, x);
        State {
            energy,
            gradient,
            hessian,
        }
    }

    fn bent_well([r, s, c]: [f64; 3]) -> (f64, [f64; 3]) {
        let [r, s, c] = [r - 3.3, s - 3.6, c + 0.3];
        let energy = 0.06 * r * r + 0.05 * s * s + 0.01 * c * c;
        (energy, [0.12 * r, 0.1 * s, 0.02 * c])
    }

    /// Heavy atoms, whose first order is that of the classical integral over both bonds and the
    /// cosine of the angle, with `delta(D)` in the crossing. The numbers are from that integral at
    /// 20 K, over its harmonic value and times 15, computed without the code of this crate.
    #[test]
    fn a_curved_crossing_has_the_first_order_of_the_integral() {
        let slanted: Shape = |[r, s, c]| {
            let [r, s, c] = [r - 3.3, s - 3.6, c + 0.3];
            let energy = 0.03 - 0.1 * s - 0.04 * r - 0.01 * c + 0.045 * r * r + 0.015 * c * c;
            (energy, [0.09 * r - 0.04, -0.1, 0.03 * c - 0.01])
        };
        let curved: Shape = |[r, s, c]| {
            let [r, s, c] = [r - 3.3, s - 3.6, c + 0.3];
            let energy = 0.03 - 0.1 * s + 0.03 * s * s + 0.05 * s * c - 0.02 * r
                + 0.045 * r * r
                + 0.015 * c * c;
            let slopes = [
                0.09 * r - 0.02,
                0.06 * s + 0.05 * c - 0.1,
                0.05 * s + 0.03 * c,
            ];
            (energy, slopes)
        };
        let along_the_bend: Shape = |[r, s, c]| {
            let [r, s, c] = [r - 3.3, s - 3.6, c + 0.3];
            let energy = 0.03 - 0.1 * s - 0.05 * c + 0.06 * r * r + 0.025 * c * c;
            (energy, [0.12 * r, -0.1, 0.05 * c - 0.05])
        };
        let beta = 1.0 / (KB_HARTREE * 300.0);
        let masses: Vec<f64> = [40.0, 2000.0, 60.0]
            .iter()
            .flat_map(|m| [m * 1e4 * 1822.888_486; 3])
            .collect();
        for (product, [r, s, c], integral) in [
            (
                slanted,
                [3.366_909_373_4, 3.836_302_569_7, -0.212_768_326_2],
                0.000_595,
            ),
            (
                curved,
                [3.339_483_018_8, 3.861_795_447_2, -0.431_655_455_5],
                0.002_256,
            ),
            (
                along_the_bend,
                [3.299_999_992_7, 3.757_980_710_3, -0.016_870_658_3],
                0.003_876,
            ),
        ] {
            let height: f64 = 1.0 - c * c;
            let x = [r, 0.0, 0.0, 0.0, 0.0, 0.0, s * c, s * height.sqrt(), 0.0];
            let shapes = [bent_well as Shape, product];
            let states = shapes.map(|shape| state_of(shape, &x));
            let share = share_of_the_product(&states, &masses);
            let surfaces = |_: &[f64]| Ok(states.to_vec());
            let vibrations = Vibrations::new(&x, &masses, &surfaces).unwrap();
            let modes = vibrations.modes();
            let mean = |shares: [f64; 2]| {
                let sum = |of: &dyn Fn(&State) -> Vec<f64>| -> Vec<f64> {
                    let [first, second] = states.each_ref().map(of);
                    let parts = first.iter().zip(&second);
                    parts.map(|(a, b)| shares[0] * a + shares[1] * b).collect()
                };
                mass_weighted(&sum(&|state| state.hessian.clone()), &masses).unwrap()
            };
            let slope = |x: &[f64], shares: [f64; 2]| -> Vec<f64> {
                let [first, second] = shapes.map(|shape| slope_of(shape, x).1);
                (0..9)
                    .map(|k| (shares[0] * first[k] + shares[1] * second[k]) / masses[k].sqrt())
                    .collect()
            };
            let expansion = |shares: [f64; 2]| {
                let mut moved = |change: &[f64]| Ok(slope(&vibrations.moved(&x, change), shares));
                let rest = slope(&x, shares);
                Expansion::new(&x, &masses, modes, &mean(shares), &rest, &mut moved).unwrap()
            };
            let shares = [1.0 - share, share];
            let frame = Frame::new(&x, &masses, modes).unwrap();
            let hessians = [shares, GAP, [1.0, 0.0]].map(mean);
            let flat = expansion(shares);
            let missed = exact_sum_f64(&flat.parts(beta, Way::Mean).unwrap()) - integral;
            assert!(missed.abs() > 0.002, "{missed}");
            let curved = flat
                .with_seam(
                    &frame,
                    &expansion(GAP),
                    hessians.each_ref(),
                    &slope(&x, GAP),
                    share,
                )
                .unwrap();
            assert!(!curved.seam.as_ref().unwrap().reactant_curves_down);
            for way in [Way::Mean, Way::Single] {
                let parts = curved.parts(beta, way).unwrap();
                let sum = exact_sum_f64(&parts);
                assert!((sum - integral).abs() < 1e-4, "{sum} {integral}: {parts:?}");
            }
        }
    }

    #[test]
    fn the_times_resolve_a_stiff_vibration_in_the_cold() {
        for fastest in [1e-3, 0.02, 1.0] {
            for beta in [10.0, 1e3, 1e5] {
                let times = half_period(beta, fastest).unwrap();
                for rate in [0.1 * fastest, fastest, 3.0 * fastest] {
                    let sum: f64 = times.iter().map(|[t, w]| w * (-rate * t).exp()).sum();
                    let exact = -(-0.5 * beta * rate).exp_m1() / rate;
                    assert!((sum / exact - 1.0).abs() < 1e-12, "{fastest} {beta} {rate}");
                }
            }
        }
    }

    #[test]
    fn an_engine_is_asked_once_and_the_error_has_the_share() {
        let molecule = bond_with(0.0);
        let mut cost = Cost::default();
        let beta = 1.0 / (KB_HARTREE * 300.0);
        let share = molecule.anharmonic_share(beta, &mut cost).unwrap().unwrap();
        // The derivatives of three vibrations at the minimum, and of two on both states in the
        // crossing. The bond with hydrogen alone needs its levels.
        let derivatives = 4 * 6 + 2 * 4 * 3;
        let first = cost.gradients;
        assert!(
            (derivatives + 10..derivatives + 30).contains(&first),
            "{first}"
        );
        let again = molecule.anharmonic_share(0.5 * beta, &mut cost).unwrap();
        assert!(again.unwrap().log_error != share.log_error);
        assert!(cost.gradients - first < 10, "{}", cost.gradients - first);
        let (last, before) = (cost.gradients, share.log_error);
        let same = molecule.anharmonic_share(beta, &mut cost).unwrap().unwrap();
        assert_eq!((cost.gradients, same.log_error), (last, before));
        // The bond with hydrogen is the direction of the hop, and nothing cancels its part.
        assert!(share.log_error > 0.01, "{share:?}");
        let row = molecule.thermal_row(300.0, 10.0 * INVERSE_CM);
        assert!(row.ln_rate_error.unwrap() > share.log_error, "{row:?}");
    }
}
