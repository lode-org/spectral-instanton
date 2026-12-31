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
//! The difference is no correction of the rate, because the path between the two has a part of its
//! own. It is put into the error. The derivatives come from gradients of the engines and are the
//! same at every temperature. A direction that turns the molecule takes none, because the energy
//! does not change with the turn.

use ndarray::Array2;

use super::super::reach::Vibrations;
use super::*;
use crate::anharmonic::{generators, noise_bar, Generator, NOISE_DRAWS};
use crate::node_hessians::random_sign;
use crate::quad::gauss_legendre_rule;
use crate::spectral::molecule_is_linear;

/// Largest share of an `ok` row: a factor of 1.35 in the rate.
pub(super) const LARGEST_SHARE: f64 = 0.3;
/// Step of the gradients in standard deviations of the lowest level of a vibration. Two steps on
/// each side are taken.
const STEP: f64 = 0.125;
/// Nodes in each part of [`half_period`].
const TIMES: usize = 16;

/// Two directions or three give the same derivative from different gradients.
#[derive(Clone, Copy, Debug)]
enum Way {
    Mean,
    Single,
}

/// First-order parts of `ln Z`: the fourth derivatives, both sums over third derivatives, and the
/// turn of the molecule.
type Parts = [f64; 4];

/// What the first order leaves open in `ln k`.
#[derive(Clone, Copy, Debug)]
pub(super) struct AnharmonicShare {
    /// What the error of the rate gets.
    pub log_error: f64,
    /// Whether the reactant curves down along a direction at the crossing point. The vibrations
    /// at the minimum say little about the surface there.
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
}

impl Around {
    fn drawn(&self, noise: Option<usize>) -> &Expansion {
        noise.map_or(&self.calm, |draw| &self.noisy[draw])
    }
}

/// What a sum of the first order leaves open: its size, or half that of its parts where these
/// cancel, with the distance of the two ways and what `draws` of the noise change.
fn left_open(
    draws: usize,
    parts: impl Fn(Option<usize>, Way) -> Result<Parts, SiError>,
) -> Result<f64, SiError> {
    let [mean, single] = [parts(None, Way::Mean)?, parts(None, Way::Single)?];
    let whole = exact_sum_f64(&mean);
    // The two gradients that give the same derivative do not agree in full.
    let open = (whole - exact_sum_f64(&single)).abs();
    let mut moved = [0.0; NOISE_DRAWS];
    for (draw, moved) in moved.iter_mut().enumerate().take(draws) {
        *moved = exact_sum_f64(&parts(Some(draw), Way::Mean)?) - whole;
    }
    let share = whole.abs().max(0.5 * exact_sum_f64(&mean.map(f64::abs)));
    let found = share + open + noise_bar(&moved);
    if !found.is_finite() {
        return Err(SiError::runtime("the derivatives have no finite sum"));
    }
    Ok(found)
}

/// What the first order leaves open of the lowest level.
#[derive(Clone, Copy, Debug)]
pub(super) struct AnharmonicLevel {
    /// In hartree.
    pub energy: f64,
    pub log_weight: f64,
}

/// The surfaces around the minimum and around the lowest point of the crossing.
pub(super) struct Anharmonic {
    minimum: Around,
    /// One for each kind of crossing point with masses of its own.
    crossings: Vec<Around>,
    /// The product around its minimum with the masses of each kind, once the lowest level was its
    /// own.
    products: OnceCell<Result<Vec<Around>, SiError>>,
    curves_down: bool,
}

impl Anharmonic {
    /// `betas` are those of the partition function of the reactant and of the path.
    fn share(&self, betas: [f64; 2]) -> Result<AnharmonicShare, SiError> {
        let mut log_error = 0.0_f64;
        for crossing in &self.crossings {
            log_error = log_error.max(between(&self.minimum, crossing, betas)?);
        }
        Ok(AnharmonicShare {
            log_error,
            curves_down: self.curves_down,
        })
    }

    /// That of the path alone, which `N(E)` has.
    fn of_the_path(&self, beta: f64) -> Result<f64, SiError> {
        let mut log_error = 0.0_f64;
        for crossing in &self.crossings {
            let own = left_open(crossing.noisy.len(), |draw, way| {
                crossing.drawn(draw).parts(beta, way)
            });
            log_error = log_error.max(own?);
        }
        Ok(log_error)
    }
}

/// The change of the parts of `ln Z` from one geometry to another.
fn between(from: &Around, to: &Around, betas: [f64; 2]) -> Result<f64, SiError> {
    left_open(from.noisy.len().min(to.noisy.len()), |draw, way| {
        let from = from.drawn(draw).parts(betas[0], way)?;
        let to = to.drawn(draw).parts(betas[1], way)?;
        Ok(std::array::from_fn(|part| from[part] - to[part]))
    })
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
        let turns = turns(x, masses)?;
        let size = n + turns.len();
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

        let y: Vec<f64> = x.iter().zip(masses).map(|(x, m)| x * m.sqrt()).collect();
        let ways: Vec<Vec<f64>> = turns.iter().map(|(turn, _)| turn.at(&y)).collect();
        let turned = |a: usize, v: &[f64]| turns[a].0.turned(v, 1.0).unwrap_or_default();
        let curvature = |b: &[f64], c: &[f64]| {
            let rows = hessian.rows().into_iter();
            let along: Vec<f64> = rows.map(|row| exact_dot_f64(&row.to_vec(), c)).collect();
            exact_dot_f64(b, &along)
        };
        // One direction less by the derivative of `V(x + e L x) = V(x)`.
        let with_turn = |a: usize, b: &[f64], c: &[f64]| {
            -curvature(&turned(a, b), c) - curvature(b, &turned(a, c))
        };
        let leg = |k: usize| -> &[f64] {
            match k.checked_sub(n) {
                Some(a) => &ways[a],
                None => &modes[k].1,
            }
        };
        let length = |k: usize| k.checked_sub(n).map_or(1.0, |a| turns[a].1);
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
        for (a, way) in ways.iter().enumerate() {
            let twice = turned(a, way);
            for k in 0..size {
                // `V4(g, g, b, b)` with `b` a vibration or another turn.
                let b = leg(k);
                let first = match k.checked_sub(n) {
                    Some(other) => with_turn(other, &twice, b),
                    None => exact_dot_f64(&twice, &pairs[k * n + k]),
                };
                let value = -first - 2.0 * with_turn(a, &turned(a, b), b);
                let value = value / (length(n + a) * length(k)).powi(2);
                for f in &mut fourth {
                    f[(n + a) * size + k] = value;
                    f[k * size + n + a] = value;
                }
            }
        }
        let count = turns.len();
        let mut turning = vec![0.0; count * count * n];
        for a in 0..count {
            for b in 0..count {
                for (k, (_, mode)) in modes.iter().enumerate() {
                    turning[(a * count + b) * n + k] =
                        exact_dot_f64(&ways[a], &turned(b, mode)) / turns[a].1.powi(2);
                }
            }
        }
        Ok(Self {
            frequencies: modes.iter().map(|(frequency, _)| *frequency).collect(),
            turns: count,
            third,
            fourth,
            turning,
        })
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
        let pulls: Vec<f64> = (0..n)
            .map(|k| {
                let own: Vec<f64> = (0..size)
                    .map(|i| third[(i * size + i) * size + k])
                    .collect();
                exact_dot_f64(&own, &widths)
            })
            .collect();
        let soft: Vec<f64> = self.frequencies.iter().map(|w| 1.0 / (w * w)).collect();
        let squares: Vec<f64> = pulls.iter().map(|pull| pull * pull).collect();
        let tadpoles = 0.125 * beta * exact_dot_f64(&squares, &soft);
        // All of these are positive.
        let mut sunset = 0.0;
        for (at, [_, weight]) in times.iter().enumerate() {
            let g: Vec<f64> = over_time.iter().map(|own| own[at]).collect();
            let mut sum = 0.0;
            for (pair, row) in third.chunks_exact(size).enumerate() {
                let row: f64 = row.iter().zip(&g).map(|(t, g)| t * t * g).sum();
                sum += g[pair / size] * g[pair % size] * row;
            }
            sunset += beta / 6.0 * weight * sum;
        }
        let turned = |a: usize, b: usize, k: usize| self.turning[(a * self.turns + b) * n + k];
        let mut turn = Vec::new();
        for k in 0..n {
            let own: Vec<f64> = (0..self.turns).map(|a| turned(a, a, k)).collect();
            let trace = exact_sum_f64(&own);
            turn.push(-0.5 * trace * pulls[k] * soft[k]);
            turn.push(0.5 * trace * trace * soft[k] / beta);
            for a in 0..self.turns {
                for b in 0..self.turns {
                    turn.push(-0.5 * turned(a, b, k) * turned(b, a, k) * soft[k] / beta);
                }
            }
        }
        Ok([quartic, tadpoles, sunset, exact_sum_f64(&turn)])
    }

    /// The parts of the energy of the lowest level of a molecule that does not turn: those of
    /// `-ln Z / beta` in the cold, without the turns.
    fn parts_of_the_lowest_level(&self, way: Way) -> Parts {
        let (n, size) = (self.frequencies.len(), self.frequencies.len() + self.turns);
        let (third, fourth) = (&self.third[way as usize], &self.fourth[way as usize]);
        let half: Vec<f64> = self.frequencies.iter().map(|w| 0.5 / w).collect();
        let (mut quartic, mut tadpoles, mut sunset) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            let own: Vec<f64> = (0..n).map(|k| third[(k * size + k) * size + i]).collect();
            let pull = exact_dot_f64(&own, &half);
            quartic.push(0.125 * half[i] * exact_dot_f64(&fourth[i * size..i * size + n], &half));
            tadpoles.push(-0.125 * (pull / self.frequencies[i]).powi(2));
            for j in 0..n {
                for k in 0..n {
                    let sum = exact_sum_f64(&[i, j, k].map(|one| self.frequencies[one]));
                    let value = third[(i * size + j) * size + k];
                    sunset.push(-value * value * half[i] * half[j] * half[k] / (6.0 * sum));
                }
            }
        }
        [quartic, tadpoles, sunset, Vec::new()].map(|parts| exact_sum_f64(&parts))
    }
}

impl Molecule {
    /// What the error of a row has to have for vibrations that are not harmonic, with the
    /// partition function of the reactant and the path at their own `betas`. `None` without
    /// engines, for two atoms, whose rate is compared with the exact one, and with a coupling of
    /// its own, where [`Self::reach`] looks at the vibrations.
    pub(super) fn anharmonic_share(
        &self,
        betas: [f64; 2],
        cost: &mut Cost,
    ) -> Option<Result<AnharmonicShare, SiError>> {
        let (_, known) = self.anharmonic(cost)?;
        Some(known.and_then(|known| known.share(betas)))
    }

    /// The same for `N(E)`, which has no partition function of the reactant.
    pub(super) fn anharmonic_path(
        &self,
        beta: f64,
        cost: &mut Cost,
    ) -> Option<Result<f64, SiError>> {
        let (_, known) = self.anharmonic(cost)?;
        Some(known.and_then(|known| known.of_the_path(beta)))
    }

    /// The same for the lowest level of the crossing points of one `kind`, which has almost all of
    /// the rate at `beta`. It is that of the state whose lowest level is higher.
    pub(super) fn anharmonic_level(
        &self,
        kind: usize,
        product_is_higher: bool,
        beta: f64,
        cost: &mut Cost,
    ) -> Option<Result<AnharmonicLevel, SiError>> {
        let (engines, known) = self.anharmonic(cost)?;
        Some(known.and_then(|known| {
            let resting = match product_is_higher {
                true => {
                    let products = known
                        .products
                        .get_or_init(|| self.around_the_product(engines, cost));
                    &products.as_ref().map_err(Clone::clone)?[kind]
                }
                false => &known.minimum,
            };
            Ok(AnharmonicLevel {
                energy: left_open(resting.noisy.len(), |draw, way| {
                    Ok(resting.drawn(draw).parts_of_the_lowest_level(way))
                })?,
                log_weight: between(resting, &known.crossings[kind], [beta; 2])?,
            })
        }))
    }

    fn anharmonic(&self, cost: &mut Cost) -> Option<(&Engines, Result<&Anharmonic, SiError>)> {
        let engines = self.engines.as_ref()?;
        if self.modes() < 2 || self.has_coupling() {
            return None;
        }
        let look = || self.expansions(engines, cost);
        let known = engines.anharmonic.get_or_init(look);
        Some((engines, known.as_ref().map_err(Clone::clone)))
    }

    fn expansions(&self, engines: &Engines, cost: &mut Cost) -> Result<Anharmonic, SiError> {
        let masses = coordinate_masses(&self.masses_amu);
        let reactant = std::slice::from_ref(&self.reactant);
        let minimum = engines.around(0, &self.minimum, &masses, reactant, [1.0, 0.0], cost)?;
        let crossings = (self.crossings.kinds.iter())
            .map(|kind| {
                let masses = coordinate_masses(&kind.masses);
                let share = share_of_the_product(&self.crossed, &masses);
                let shares = [1.0 - share, share];
                engines.around(0, &self.crossing, &masses, &self.crossed, shares, cost)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let split = RigidSplit::new(&self.crossing, &masses, true)?;
        let across = split.reduce(&mass_weighted(&self.crossed[0].hessian, &masses)?);
        let curvatures = linalg::eigvalsh_values(&row_major(&across), across.nrows())?;
        Ok(Anharmonic {
            minimum,
            crossings,
            products: OnceCell::new(),
            curves_down: curvatures.iter().any(|curvature| *curvature < 0.0),
        })
    }

    fn around_the_product(
        &self,
        engines: &Engines,
        cost: &mut Cost,
    ) -> Result<Vec<Around>, SiError> {
        let well = engines.product.get().and_then(Option::as_ref);
        let well = well.ok_or_else(|| SiError::runtime("the product has no minimum"))?;
        cost.gradients += 1;
        let (energy, gradient) = engines.states[1].borrow_mut().one(&well.coordinates)?;
        let state = [State {
            energy,
            gradient,
            hessian: well.hessian.clone(),
        }];
        (self.crossings.kinds.iter())
            .map(|kind| {
                let masses = coordinate_masses(&kind.masses);
                engines.around(1, &well.coordinates, &masses, &state, [1.0, 0.0], cost)
            })
            .collect()
    }
}

impl Engines {
    /// The mean of `states` with these `shares` around `x`. They belong to the engines from
    /// `first` on.
    fn around(
        &self,
        first: usize,
        x: &[f64],
        masses: &[f64],
        states: &[State],
        shares: [f64; 2],
        cost: &mut Cost,
    ) -> Result<Around, SiError> {
        let noise = match &self.noise {
            Ok(Some(noise)) => [noise.minimum.of_a_force(), noise.path[1].of_a_force()],
            // Without a known noise the row has no error anyway.
            _ => [0.0; 2],
        };
        let surfaces = |_: &[f64]| Ok(states.to_vec());
        let vibrations = Vibrations::new(x, masses, &surfaces)?;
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
        let hessian = mass_weighted(&hessian, masses)?;
        let mixed = |gradients: &[Vec<f64>], signs: &mut Option<u64>| -> Vec<f64> {
            (0..x.len())
                .map(|k| {
                    let parts = gradients.iter().zip(shares).zip(noise);
                    let parts: Vec<f64> = parts
                        .map(|((g, share), noise)| {
                            let wrong = signs.as_mut().map(|state| random_sign(state, noise));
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
            let gradients = (self.states[first..].iter().take(states.len()))
                .map(|engine| {
                    cost.gradients += 1;
                    Ok(engine.borrow_mut().one(&moved)?.1)
                })
                .collect::<Result<Vec<_>, SiError>>()?;
            known.push(gradients);
            Ok(mixed(&known[known.len() - 1], &mut None))
        };
        let modes = vibrations.modes();
        let exact = mixed(&rest, &mut None);
        let calm = Expansion::new(x, masses, modes, &hessian, &exact, &mut slope)?;
        let draws = if noise == [0.0; 2] {
            0
        } else {
            NOISE_DRAWS as u64
        };
        let noisy = (0..draws)
            .map(|draw| {
                let (mut signs, mut calls) = (Some(draw << 32), known.iter());
                let rest = mixed(&rest, &mut signs);
                let mut again = |_: &[f64]| match calls.next() {
                    Some(gradients) => Ok(mixed(gradients, &mut signs)),
                    None => Err(SiError::runtime("a gradient has not been calculated")),
                };
                Expansion::new(x, masses, modes, &hessian, &rest, &mut again)
            })
            .collect::<Result<Vec<_>, SiError>>()?;
        Ok(Around { calm, noisy })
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

    #[test]
    fn the_lowest_level_is_the_limit_in_the_cold() {
        let bent = [0.0, 0.0, 0.0, 1.8, 0.0, 0.0, -0.4, 1.7, 0.0];
        let whole = expansion_of(&bent, &[29000.0, 1837.0, 1837.0]);
        let (n, size) = (
            whole.frequencies.len(),
            whole.frequencies.len() + whole.turns,
        );
        let still = |of: &[f64], order: u32| -> Vec<f64> {
            let inside = |k: usize| (0..order).all(|place| k / size.pow(place) % size < n);
            (of.iter().enumerate())
                .filter_map(|(k, value)| inside(k).then_some(*value))
                .collect()
        };
        let still = Expansion {
            frequencies: whole.frequencies.clone(),
            turns: 0,
            third: whole.third.each_ref().map(|own| still(own, 3)),
            fourth: whole.fourth.each_ref().map(|own| still(own, 2)),
            turning: Vec::new(),
        };
        let beta = 60.0
            / whole
                .frequencies
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
        for way in [Way::Mean, Way::Single] {
            let limit = still.parts(beta, way).unwrap().map(|part| -part / beta);
            let own = whole.parts_of_the_lowest_level(way);
            for (own, limit) in own.iter().zip(limit) {
                assert!(
                    (own - limit).abs() <= 1e-10 * limit.abs(),
                    "{own} {limit} {way:?}"
                );
            }
            assert!(own[..3].iter().all(|part| part.abs() > 1e-7), "{own:?}");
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
        let share = molecule
            .anharmonic_share([beta; 2], &mut cost)
            .unwrap()
            .unwrap();
        // Three vibrations at the minimum, and two on both states in the crossing.
        assert_eq!(cost.gradients, 4 * 6 + 2 * 4 * 3);
        let again = molecule
            .anharmonic_share([0.5 * beta; 2], &mut cost)
            .unwrap();
        assert!(again.unwrap().log_error != share.log_error);
        assert_eq!(cost.gradients, 48);
        // The bond with hydrogen is the direction of the hop, and nothing cancels its part.
        assert!(share.log_error > 0.01, "{share:?}");
        let row = molecule.thermal_row(300.0, 10.0 * INVERSE_CM);
        assert!(row.ln_rate_error.unwrap() > share.log_error, "{row:?}");
    }

    #[test]
    fn a_row_at_an_energy_and_its_lowest_level_have_the_share() {
        let molecule = bond_with(0.0);
        let coupling = 10.0 * INVERSE_CM;
        let rows = molecule.energy_rows([(9.0, None), (12.0, None)], coupling);
        let mut cost = Cost::default();
        for row in &rows {
            let kelvin = row.stationary_temperature_k.unwrap();
            // The temperature of the reactant's density of states is another one, but it is
            // between these.
            let shares = [0.5, 1.0, 2.0].map(|by| {
                let betas = [by, 1.0].map(|by| by / (KB_HARTREE * kelvin));
                let share = molecule.anharmonic_share(betas, &mut cost);
                share.unwrap().unwrap().log_error
            });
            let least = shares.into_iter().fold(f64::INFINITY, f64::min);
            assert!(least > 0.01, "{shares:?}");
            assert!(row.ln_error.unwrap() > least, "{shares:?} {row:?}");
        }
        let level = &rows[0].lowest_levels.as_ref().unwrap()[0];
        let beta = 1.0 / (KB_HARTREE * 100.0);
        let open = molecule.anharmonic_level(0, false, beta, &mut cost);
        let open = open.unwrap().unwrap().energy / KCAL_MOL;
        assert!(open > 1e-3, "{open}");
        assert!(level.energy_error_kcal_mol.unwrap() >= open, "{level:?}");
        // The rows had asked for every gradient.
        assert_eq!(cost.gradients, 0);
    }

    #[test]
    fn a_higher_level_of_the_product_has_the_vibrations_of_the_product() {
        let molecule = bond_with(0.0);
        let mut cost = Cost::default();
        let beta = 1.0 / (KB_HARTREE * 100.0);
        let level = |molecule: &Molecule, product: bool, cost: &mut Cost| {
            molecule.anharmonic_level(0, product, beta, cost).unwrap()
        };
        let of_the_reactant = level(&molecule, false, &mut cost).unwrap();
        // This product falls without end.
        assert!(level(&molecule, true, &mut cost).is_err());

        // The product gets the surface of the reactant.
        let mut same = bond_with(0.0);
        level(&same, false, &mut cost).unwrap();
        let engines = same.engines.as_mut().unwrap();
        engines.states.swap(0, 1);
        let well = Well {
            coordinates: same.minimum.clone(),
            energy: 0.0,
            hessian: same.reactant.hessian.clone(),
            is_reached: true,
        };
        assert!(engines.product.set(Some(well)).is_ok());
        let of_the_product = level(&same, true, &mut cost).unwrap();
        for [own, known] in [
            [of_the_product.energy, of_the_reactant.energy],
            [of_the_product.log_weight, of_the_reactant.log_weight],
        ] {
            assert!((own - known).abs() < 1e-6 * known, "{own} {known}");
        }
    }
}
