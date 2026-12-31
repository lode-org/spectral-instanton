//! The rate of a molecule of two atoms at a temperature, as the mean over the levels of its bond.
//!
//! With the levels `E_vJ` of the reactant, each `2 J + 1` times, and the rate `k_vJ` of each one by
//! [`super::super::bond::level_rates`],
//! ```text
//! k = sum_vJ (2 J + 1) exp(-beta E_vJ) k_vJ / sum_vJ (2 J + 1) exp(-beta E_vJ).
//! ```
//! Both sums have the real levels, with the rotation that belongs to each and every fluctuation of
//! the hop. An instanton has the leading order of the hop time, and harmonic levels in its
//! partition function.
//!
//! A product that holds the bond has separate levels too. A level of the reactant has no rate to
//! these without a width, and the mean has only what is above the limit of the product. Where the
//! energy of the hop is below this limit, that is the wrong part, and there is no mean, see
//! [`Molecule::bound_at_the_hop`]. Where it is above, the error has what the bound levels can add.

use serde::Serialize;

use super::*;
use crate::golden_workflow::bond::level_rates::{LevelRate, Product, ProductLimit};

/// The levels go up to this many `k_B T` above the crossing and above the limit of the product.
const TOP: f64 = 30.0;
/// Times that the top is raised when the samples show a higher limit.
const RAISES: usize = 3;
/// Share of both sums that ends them.
const SMALL: f64 = 1e-9;
const MOST_MOMENTA: u32 = 20_000;
/// Rates of levels that are left out, over the largest rate of the others or over their estimate.
const MARGIN: f64 = 2.0;
/// Largest factor of an error with which the sum is still better than an instanton.
const WIDEST: f64 = 10.0;
/// Largest factor of an error of a row that is `ok`.
const WIDE: f64 = 2.0;
/// The levels are solved at least this often up to the angular momentum with an energy of `k_B T`.
const SOLVED: f64 = 8.0;
/// Change of `ln k` with half of the solved angular momenta that asks for more of them.
const SAME_MEAN: f64 = 1e-4;
/// How much farther apart the solved angular momenta are for the copies with noise.
const NOISE_STEP: u32 = 4;
/// Angular momenta that the levels between two of them are interpolated from.
const NODES: u32 = 4;
/// Places in a mass-weighted length of one that are told apart.
const PLACES_OF_COUPLING: f64 = 1e8;

/// The instanton beside a rate over the levels, and how many levels the rate has.
#[derive(Clone, Debug, Serialize)]
pub struct LevelMeanRecord {
    /// `ln k` of the instanton.
    pub ln_instanton_rate: Option<f64>,
    pub ln_instanton_rate_error: Option<f64>,
    /// Status that a row with the instanton alone would have.
    pub instanton_status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instanton_warning: Option<String>,
    /// Why there is no instanton.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instanton_refusal: Option<Refusal>,
    pub levels: usize,
    pub highest_angular_momentum: u32,
}

/// The mean over the levels in atomic units, for a coupling of one hartree or for the one that
/// changes along the bond.
struct Mean {
    log: f64,
    error: f64,
    levels: usize,
    highest_momentum: u32,
    /// Distance of the angular momenta that were solved.
    step: u32,
}

/// What two atoms have in place of the instanton.
enum OverLevels {
    Rate {
        mean: Mean,
        /// Part of the error that the noise of the forces makes. Infinite when it is not known.
        noise: Option<f64>,
    },
    /// The instanton stays, and this is why.
    Unknown(String),
    /// The instanton stays, because the product has bound levels where the rate comes from.
    Bound(BoundProduct),
}

/// The sums while they grow. The flux counts from the lowest level that is open, because its
/// weights can be too small for a number otherwise.
#[derive(Default)]
struct Sums {
    partition: Vec<f64>,
    flux: Vec<f64>,
    errors: Vec<f64>,
    /// Weights of what is left out of the partition function and of the flux.
    left_out: [f64; 2],
    fastest: f64,
}

impl Sums {
    fn add(&mut self, weights: [f64; 2], one: &LevelRate, beta: f64) {
        let [weight, open] = weights;
        self.partition.push(weight);
        match one.product {
            Product::Closed => {}
            Product::Open if one.overlap_error.is_finite() => {
                self.fastest = self.fastest.max(one.rate());
                self.flux.push(open * one.rate());
                let moved = one.rate() * beta * one.energy_error;
                self.errors.push(open * (one.rate_error() + moved));
            }
            Product::Open | Product::Failed => self.left_out[1] += open,
        }
    }
}

/// `1 / (1 - exp(-x))`, the sum of a geometric series.
fn series(x: f64) -> f64 {
    -1.0 / (-x.max(f64::MIN_POSITIVE)).exp_m1()
}

/// The levels of a bond at every angular momentum. A long bond has hundreds of these at one
/// temperature, and its levels change little from one to the next.
struct Turning<'a> {
    bond: &'a BondStates,
    /// Those that were solved.
    known: HashMap<u32, Vec<LevelRate>>,
}

impl Turning<'_> {
    fn solved(&mut self, momentum: u32) -> Option<&[LevelRate]> {
        if !self.known.contains_key(&momentum) {
            let turns = f64::from(momentum);
            let levels = self.bond.level_rates(turns * (turns + 1.0))?;
            self.known.insert(momentum, levels);
        }
        self.known.get(&momentum).map(Vec::as_slice)
    }

    /// The levels at `momentum` from those at the multiples of `step`, and the lowest energies of
    /// the ones that only some of these have, because the others are above the samples.
    ///
    /// The energy and the overlap with its sign are smooth in `J (J + 1)`. A level that crosses
    /// the limit of the product is solved at every angular momentum.
    fn levels(&mut self, momentum: u32, step: u32) -> Option<(Vec<LevelRate>, Vec<f64>)> {
        if momentum % step == 0 {
            return Some((self.solved(momentum)?.to_vec(), Vec::new()));
        }
        let first = (momentum / step).saturating_sub(1);
        let nodes: Vec<u32> = (first..first + NODES).map(|k| k * step).collect();
        let mut solved = Vec::with_capacity(nodes.len());
        for node in &nodes {
            solved.push(self.solved(*node)?.to_vec());
        }
        let common = solved.iter().map(Vec::len).min()?;
        let is_smooth = (0..common).all(|number| {
            let product = |levels: &Vec<LevelRate>| levels[number].product;
            let same = product(&solved[0]);
            same != Product::Failed && solved.iter().all(|levels| product(levels) == same)
        });
        if !is_smooth {
            return Some((self.solved(momentum)?.to_vec(), Vec::new()));
        }
        let square = |momentum: u32| f64::from(momentum) * (f64::from(momentum) + 1.0);
        let weights: Vec<f64> = (nodes.iter().enumerate())
            .map(|(i, node)| {
                let others = nodes.iter().enumerate().filter(|(j, _)| *j != i);
                let factor = |(_, other): (usize, &u32)| {
                    (square(momentum) - square(*other)) / (square(*node) - square(*other))
                };
                others.map(factor).product()
            })
            .collect();
        let levels = (0..common).map(|number| {
            let between = |value: &dyn Fn(&LevelRate) -> f64| {
                let values: Vec<f64> = solved.iter().map(|own| value(&own[number])).collect();
                exact_dot_f64(&weights, &values)
            };
            let largest = |value: &dyn Fn(&LevelRate) -> f64| {
                (solved.iter().map(|own| value(&own[number]))).fold(0.0, f64::max)
            };
            let mut level = solved[0][number];
            level.level.energy = between(&|one| one.level.energy);
            level.overlap = between(&|one| one.overlap);
            level.energy_error = largest(&|one| one.energy_error);
            level.overlap_error = largest(&|one| one.overlap_error);
            level
        });
        let most = solved.iter().map(Vec::len).max()?;
        let lowest = |number: usize| {
            let own = solved.iter().filter_map(|levels| levels.get(number));
            (own.map(|one| one.level.energy)).fold(f64::INFINITY, f64::min)
        };
        Some((levels.collect(), (common..most).map(lowest).collect()))
    }
}

/// The mean over all levels of `bond`. `None` when a level is not found, or no level is open.
fn mean_over_levels(bond: &BondStates, beta: f64) -> Option<Mean> {
    let mut turning = Turning {
        bond,
        known: HashMap::new(),
    };
    let thermal = (2.0 * bond.moment_of_inertia() / beta).sqrt();
    let mut step = 1;
    while f64::from(2 * step) * SOLVED <= thermal {
        step *= 2;
    }
    let mut mean = mean_with_step(&mut turning, beta, step)?;
    while step > 1 {
        let coarse = mean_with_step(&mut turning, beta, 2 * step);
        let change = coarse.map_or(f64::INFINITY, |coarse| (coarse.log - mean.log).abs());
        if change <= SAME_MEAN {
            mean.error += change;
            break;
        }
        step /= 2;
        mean = mean_with_step(&mut turning, beta, step)?;
    }
    Some(mean)
}

/// [`mean_over_levels`] with the levels solved at the multiples of `step`.
fn mean_with_step(turning: &mut Turning<'_>, beta: f64, step: u32) -> Option<Mean> {
    let bond = turning.bond;
    let lowest = turning.solved(0)?.first()?.level.energy;
    let first_open = bond
        .product_limit()
        .map_or(lowest, |limit| limit.max(lowest));
    let highest = bond.highest();
    let mut sums = Sums::default();
    let (mut before, mut last) = (lowest, 0);
    for momentum in 0..MOST_MOMENTA {
        let turns = f64::from(momentum);
        let (levels, lost) = turning.levels(momentum, step)?;
        let count = 2.0 * turns + 1.0;
        // Of the partition function, and of the flux.
        let weights = |energy: f64| {
            [lowest, first_open].map(|from| count * exp_certified(-beta * (energy - from)))
        };
        let own = levels.first().map_or(highest, |one| one.level.energy);
        let spacing = match &levels[..] {
            [.., a, b] => b.level.energy - a.level.energy,
            _ => bond.quantum(),
        };
        for one in &levels {
            sums.add(weights(one.level.energy), one, beta);
        }
        for energy in lost {
            for (left_out, weight) in sums.left_out.iter_mut().zip(weights(energy)) {
                *left_out += weight;
            }
        }
        let above = weights(highest).map(|weight| weight * series(beta * spacing));
        // All that a higher angular momentum has, which starts above this one.
        let higher = {
            let raised = (own - before).max(f64::MIN_POSITIVE);
            let from = [own, own.max(first_open)];
            let all = series(beta * raised) * series(beta * spacing);
            [weights(from[0])[0] * all, weights(from[1])[1] * all]
        };
        let [partition, flux] = [&sums.partition, &sums.flux].map(|parts| exact_sum_f64(parts));
        let is_last = levels.is_empty()
            || momentum > 0
                && own > first_open
                && higher[0] < SMALL * partition
                && higher[1] * sums.fastest < SMALL * flux;
        for (left_out, (above, higher)) in sums.left_out.iter_mut().zip(above.iter().zip(higher)) {
            *left_out += above + if is_last { higher } else { 0.0 };
        }
        (before, last) = (own, momentum);
        if is_last {
            break;
        }
    }
    let [partition, flux, errors] =
        [&sums.partition, &sums.flux, &sums.errors].map(|parts| exact_sum_f64(parts));
    let [closed, open] = sums.left_out;
    let error = (errors + MARGIN * sums.fastest * open) / flux + closed / partition;
    (flux > 0.0).then(|| Mean {
        log: ln_certified(flux) - ln_certified(partition) - beta * (first_open - lowest),
        error,
        levels: sums.partition.len(),
        highest_momentum: last,
        step,
    })
}

impl Molecule {
    /// The row of a temperature. Two atoms have the mean over the levels of their bond, with the
    /// instanton beside it.
    pub fn thermal_row(&self, temperature: f64, coupling: f64) -> GoldenRecord {
        self.thermal(temperature, coupling).0
    }

    /// The same with the paths of its instanton.
    pub fn thermal(&self, temperature: f64, coupling: f64) -> (GoldenRecord, Vec<Crossed<'_>>) {
        let started = Instant::now();
        let calls_before = self.engine_calls();
        let row = |check| self.row_of_paths(temperature, coupling, check);
        let beta = 1.0 / (KB_HARTREE * temperature);
        // The quadratic surfaces of files have the exact rate of their own beside the instanton.
        if self.modes() != 1 || self.engines.is_none() {
            let (row, paths) = row(self.modes() != 1);
            let row = row.with_state_sum(self.state_sum(beta), self.straight_and_light(), started);
            return (
                self.with_levels_of_a_line(row, beta, coupling, calls_before, started),
                paths,
            );
        }
        // The instanton says where the hop is. The mean takes many more calls.
        let checked = self.can_be_bound().then(|| row(true));
        let paths = checked.as_ref().map(|(_, paths)| paths);
        let bound = paths.and_then(|paths| self.bound_at_the_hop(beta, paths));
        let mut cost = Cost::default();
        let found = match bound.map(OverLevels::Bound) {
            Some(bound) => bound,
            None => (self.over_levels(beta, &mut cost))
                .unwrap_or_else(|error| OverLevels::Unknown(error.refusal().reason)),
        };
        let with_instanton = |of: &dyn Fn(GoldenRecord) -> GoldenRecord| {
            let (row, paths) = checked.unwrap_or_else(|| row(true));
            let row = GoldenRecord {
                engine_calls: self.engine_calls_since(calls_before),
                ..of(row)
            };
            (row, paths)
        };
        let (mean, noise) = match found {
            OverLevels::Rate { mean, noise } => (mean, noise),
            OverLevels::Unknown(reason) => {
                return with_instanton(&|row| row.without_levels(&reason));
            }
            OverLevels::Bound(bound) => return with_instanton(&|row| row.between_levels(&bound)),
        };
        let (row, mut paths) = row(false);
        // The levels of a lower well on the way to the crossing are in the mean.
        for path in &mut paths {
            path.is_open = false;
        }
        let count = self.crossings.kinds[0].count as f64;
        // One that changes along the bond is in the overlaps.
        let coupling = if self.has_coupling() { 1.0 } else { coupling };
        let log = mean.log + ln_certified(count) + 2.0 * ln_certified(coupling.abs())
            - ln_certified(AU_TIME_S);
        let error = Some(mean.error + self.file_error(beta) + noise.unwrap_or(0.0))
            .filter(|error| error.is_finite());
        let mut warnings: Vec<String> = Vec::new();
        warnings.extend(self.found[0].warning("the reactant", "its minimum", beta));
        warnings.extend(self.found[1].warning("the crossing point", "the lowest crossing", beta));
        match error {
            None => warnings.push(match self.unmeasured_noise() {
                Some(error) => format!(
                    "the noise of the forces of the engine could not be measured, so no error of \
                     the rate can be given and the rate is not confirmed: {error}"
                ),
                None => "the error of the rate is not known".to_string(),
            }),
            Some(error) if error > ln_certified(WIDE) => warnings.push(format!(
                "the rate is approximate: its error bar is a factor of {:.1}",
                exp_certified(error)
            )),
            Some(_) => {}
        }
        let is_doubtful =
            self.is_doubtful(1.0, beta) || error.is_none_or(|error| error > ln_certified(WIDE));
        let rate = exp_certified(log);
        let row = GoldenRecord {
            status: if is_doubtful { "approximate" } else { "ok" },
            ratio_to_classical: (row.classical_rate_per_s)
                .filter(|_| error.is_some())
                .map(|classical| rate / classical),
            rate_per_s: Some(rate),
            ln_rate: Some(log),
            ln_rate_error: error,
            noise_bar: noise.filter(|noise| noise.is_finite()),
            target_met: (row.target_met)
                .map(|_| error.is_some_and(|error| error <= std::f64::consts::LN_2)),
            gradients: Some(row.gradients.unwrap_or(0) + cost.gradients),
            engine_calls: self.engine_calls_since(calls_before),
            warning: joined(warnings),
            refusal: None,
            level_mean: Some(LevelMeanRecord {
                ln_instanton_rate: row.ln_rate,
                ln_instanton_rate_error: row.ln_rate_error,
                instanton_status: row.status,
                instanton_warning: row.warning,
                instanton_refusal: row.refusal,
                levels: mean.levels,
                highest_angular_momentum: mean.highest_momentum,
            }),
            wall_seconds: started.elapsed().as_secs_f64(),
            ..row
        };
        (row.with_a_number(), paths)
    }

    /// Energy of the lowest level of two atoms on their quadratic surface.
    pub(super) fn lowest_of_bond(&self) -> f64 {
        0.5 * self.frequencies[0]
    }

    /// Where the product of two atoms on engines lets their bond go. `None` when it is not known.
    pub(super) fn product_limit(&self) -> Option<ProductLimit> {
        let engines = self.engines.as_ref()?;
        let limit = || self.limit_of(&engines.states[1]);
        *engines.limit.get_or_init(limit)
    }

    /// The same for the state of this engine.
    pub(super) fn limit_of(&self, engine: &RefCell<EngineGate>) -> Option<ProductLimit> {
        let engines = self.engines.as_ref().filter(|_| self.modes() == 1)?;
        let channels = self.channels(Rotation::Without).ok()?;
        let channel = channels.first()?;
        let along = channel.displacement(&[1.0]);
        let mut state = |distance: f64| {
            let geometry = channel.geometry(&[distance]);
            let (value, slope) = engine.borrow_mut().one(&geometry).ok()?;
            Some([value - engines.zero, exact_dot_f64(&slope, &along)])
        };
        ProductLimit::find(&mut state, self.frequencies[0], channel.bond_turning())
    }

    /// Whether a level of the reactant is below the limit of the product.
    fn can_be_bound(&self) -> bool {
        (self.product_limit()).is_some_and(|limit| limit.energy > self.lowest_of_bond())
    }

    /// Two atoms on engines whose product holds their bond at the energy of the hop. That is the
    /// energy of the instanton, or of the lowest level where this one is higher. An instanton
    /// comes back from the product, so it is always above the limit of one that only falls.
    pub(super) fn bound_at(&self, hop: f64) -> Option<BoundProduct> {
        let below = self.product_limit()?.energy - hop.max(self.lowest_of_bond());
        (below > 0.0).then_some(BoundProduct::AtTheHop { below })
    }

    /// [`Self::bound_at`] for the paths of a row. Without one the hop counts at the lowest level,
    /// and the product has to have a well.
    pub(super) fn bound_at_the_hop(
        &self,
        beta: f64,
        paths: &[Crossed<'_>],
    ) -> Option<BoundProduct> {
        let limit = self.product_limit()?;
        let hops = paths.iter().map(|crossed| crossed.path.orbit.energy());
        let has_well = limit.energy - limit.lowest > 1.0 / beta;
        let hop = hops.fold(self.lowest_of_bond(), f64::max);
        self.bound_at(hop).filter(|_| has_well || !paths.is_empty())
    }

    fn over_levels(&self, beta: f64, cost: &mut Cost) -> Result<OverLevels, NoResult> {
        let unknown = |reason: &str| Ok(OverLevels::Unknown(reason.to_string()));
        if self.crossings.kinds.len() != 1 {
            return unknown("the crossings are of more than one kind");
        }
        let channels = self.channels(Rotation::Without)?;
        let channel = &channels[0];
        let Some(bond) = channel.bond_for_mean(beta, cost) else {
            return unknown(
                "the reactant does not hold the bond at its lowest level, or the engine fails on \
                 its way",
            );
        };
        if bond.product_limit().is_some_and(f64::is_infinite) {
            return unknown(
                "the product holds the bond as far as its surface is known, so its levels are \
                 separate",
            );
        }
        let Some(mut mean) = mean_over_levels(&bond, beta) else {
            return unknown("the wave functions of the bond give no rate for any level");
        };
        if self.can_be_bound() {
            let opened = bond.without_outer_wall();
            let all = opened.and_then(|opened| mean_over_levels(&opened, beta));
            let left_out = all.map_or(0.0, |all| (all.log - mean.log).max(0.0));
            if left_out > ln_certified(WIDE) {
                return Ok(OverLevels::Bound(BoundProduct::Mostly));
            }
            mean.error += ln_certified(1.0 + MARGIN * left_out.exp_m1());
        }
        if mean.error.is_nan() || mean.error > ln_certified(WIDEST) {
            return unknown(
                "the hop is so rare that the overlaps of the wave functions are lost in rounding, \
                 or the bond breaks below the levels that carry the rate",
            );
        }
        let noise = channel.noise_of_mean(&bond, beta, &mean);
        Ok(OverLevels::Rate { mean, noise })
    }
}

impl Channel<'_> {
    /// Both states along the bond, up to the levels that a temperature needs, with a coupling that
    /// changes along it.
    fn bond_for_mean(&self, beta: f64, cost: &mut Cost) -> Option<BondStates> {
        let calls = || self.molecule.engines.as_ref().map_or(0, Engines::calls);
        let before = calls();
        let mut states = self.along_bond();
        let coupling = self.coupling_along_bond();
        let mut known = HashMap::new();
        // The surface gives the coupling in the call for the states. The same place can come with
        // another rounding.
        let couplings = RefCell::new(HashMap::new());
        let place = |distance: f64| (distance * PLACES_OF_COUPLING).round() as i64;
        let mut states = |distance: f64| {
            *known.entry(distance.to_bits()).or_insert_with(|| {
                let found = states(distance);
                if let Some(coupling) = &coupling {
                    let there = coupling(distance);
                    couplings.borrow_mut().insert(place(distance), there);
                }
                found
            })
        };
        let above = |energy: f64| energy.max(0.0) + TOP / beta;
        let mut highest = above(self.bond_crossing());
        let mut bond = None;
        for _ in 0..RAISES {
            bond = self.held_on(&mut states, highest);
            let limit = bond.as_ref().and_then(BondStates::product_limit);
            let needed = limit
                .filter(|limit| limit.is_finite())
                .map_or(highest, above);
            // A bond that breaks has no higher levels.
            let breaks = bond.as_ref().is_none_or(|bond| bond.highest() < highest);
            if breaks || needed <= highest * (1.0 + 1e-3) {
                break;
            }
            highest = needed;
        }
        let mut along_bond = |distance: f64| {
            let Some(coupling) = &coupling else {
                return Some([1.0, 0.0]);
            };
            let known = couplings.borrow().get(&place(distance)).copied();
            known.unwrap_or_else(|| coupling(distance))
        };
        let sampled = bond.and_then(|mut bond| {
            bond.sample_with_coupling(&mut states, &mut along_bond)?;
            Some(bond)
        });
        cost.gradients += (calls() - before) as usize;
        sampled
    }

    /// Error of the logarithm of a mean by the noise of the slopes along the bond. `None` for an
    /// engine that knows no noise, and infinite when it was not measured.
    fn noise_of_mean(&self, bond: &BondStates, beta: f64, mean: &Mean) -> Option<f64> {
        let noise = match &self.molecule.engines.as_ref()?.noise {
            Ok(None) => return None,
            Err(_) => return Some(f64::INFINITY),
            Ok(Some(noise)) => noise,
        };
        let size = noise.of_a_force() * blue_norm2(&self.displacement(&[1.0]));
        // A deviation needs fewer digits than the mean, and a long bond has hundreds of levels.
        let step = match mean.step {
            1 => 1,
            step => NOISE_STEP * step,
        };
        let log_of = |bond: &BondStates| {
            let mut turning = Turning {
                bond,
                known: HashMap::new(),
            };
            Some(mean_with_step(&mut turning, beta, step)?.log)
        };
        let Some(own) = log_of(bond) else {
            return Some(f64::INFINITY);
        };
        let mut signs = Signs::new(5);
        let changes: Option<Vec<f64>> = (0..DRAWS)
            .map(|_| {
                let noisy = bond.with_noise(self.molecule.energy_noise(), size, &mut signs);
                Some(log_of(&noisy)? - own)
            })
            .collect();
        Some(changes.map_or(f64::INFINITY, |changes| {
            noise_bar(&[deviation_of(Ok(changes), 1.0)])
        }))
    }
}

/// A product of two atoms that holds their bond where the rate comes from.
pub(super) enum BoundProduct {
    /// Distance of the energy of the hop to the limit of the product, infinite when no limit is
    /// known.
    AtTheHop { below: f64 },
    /// At most of the energies of the rate, though not at that of the instanton.
    Mostly,
}

impl BoundProduct {
    /// Why such a row is never `ok`.
    pub fn warning(&self) -> String {
        let place = match self {
            Self::AtTheHop { below } if below.is_finite() => format!(
                "at the energy of the hop, {:.1} kcal/mol below its limit",
                below / KCAL_MOL
            ),
            Self::AtTheHop { .. } => "at the energy of the hop".to_string(),
            Self::Mostly => "at most of the energies that the rate comes from".to_string(),
        };
        format!(
            "the product holds the bond {place}, so its levels are separate: without a width the \
             rate between bound levels is not defined, and this one is an average over them"
        )
    }
}

impl GoldenRecord {
    /// The row with its instanton where the product holds the bond.
    fn between_levels(self, bound: &BoundProduct) -> Self {
        if self.refusal.is_some() {
            return self;
        }
        Self {
            status: "approximate",
            ln_rate_error: None,
            target_met: self.target_met.map(|_| false),
            warning: joined([bound.warning()].into_iter().chain(self.warning)),
            ..self
        }
    }

    /// The row with its instanton, which can miss the rate of two atoms by any factor without a
    /// sign. Its error holds that only where the line to the hop has an exact rate. An integral over
    /// real time has an error that is estimated against the exact rate, and keeps it.
    fn without_levels(self, reason: &str) -> Self {
        if self.refusal.is_some() {
            return self;
        }
        let no_mean = format!("the mean over the levels of the bond has no result: {reason}");
        let channels = self.channels.iter().flatten();
        let on_line = channels.filter_map(|channel| channel.instanton_over_exact_on_line);
        let (missing, ln_rate_error) = match (&self.time_integral, on_line.count()) {
            (Some(_), _) => (no_mean, self.ln_rate_error),
            (None, 1..) => (
                format!(
                    "the rate is checked on the line to the hop only, where the bond does not \
                     turn, because {no_mean}"
                ),
                self.ln_rate_error,
            ),
            (None, 0) => (
                format!(
                    "the rate is that of an instanton, which can be wrong by any factor for two \
                     atoms, because {no_mean}"
                ),
                None,
            ),
        };
        Self {
            status: "approximate",
            ln_rate_error,
            target_met: (self.target_met).map(|met| met && ln_rate_error.is_some()),
            warning: joined([missing].into_iter().chain(self.warning)),
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two bonds of 60 bohr with a product that is a straight line, and `ln k` for a coupling of
    /// 2 per cm. The exact values come from finite differences on two grids and the Green's
    /// function of the product, with every angular momentum up to 2000.
    #[test]
    fn a_long_bond_has_the_mean_over_all_its_rotations() {
        let rest = 60.0;
        for ([depth, decay, height, slope, amu], exact) in [
            (
                [
                    0.214_096_95,
                    0.764_392_06,
                    0.042_832_37,
                    -0.036_879_42,
                    4.242_609_757_9,
                ],
                [(200.0, 4.541_15), (403.0, 6.693_80), (805.0, 12.057_28)],
            ),
            (
                [
                    0.229_436_1,
                    0.481_866_49,
                    0.076_913_77,
                    -0.042_053_94,
                    2.422_101_669_6,
                ],
                [(200.0, -4.281_63), (403.0, -0.635_54), (805.0, 7.675_95)],
            ),
        ] {
            let root = (0.5 * amu * AMU_TO_AU).sqrt();
            let reactant = |r: f64| {
                let part = (-decay * (r - rest)).exp();
                [
                    depth * (1.0 - part).powi(2),
                    2.0 * depth * decay * part * (1.0 - part),
                ]
            };
            let product = |r: f64| [height + slope * (r - rest), slope];
            let (mut near, mut far) = (rest, rest + 2.0);
            for _ in 0..60 {
                let middle = 0.5 * (near + far);
                if reactant(middle)[0] < product(middle)[0] {
                    near = middle;
                } else {
                    far = middle;
                }
            }
            let omega = decay * (2.0 * depth).sqrt() / root;
            let mut states = |q: f64| {
                let of = |[value, slope]: [f64; 2]| [value, slope / root];
                let r = near + q / root;
                Some([of(reactant(r)), of(product(r))])
            };
            for (kelvin, exact) in exact {
                let beta = 1.0 / (KB_HARTREE * kelvin);
                let highest = reactant(near)[0] + TOP / beta;
                let turning = [root * near, 1.0];
                let mut bond =
                    BondStates::new(&mut states, omega, highest, 0.5 * omega, turning).unwrap();
                bond.sample_for_rates(&mut states);
                let mean = mean_over_levels(&bond, beta).unwrap();
                assert!(mean.step > 1 && mean.highest_momentum > 600);
                let coupling = 2.0 * INVERSE_CM;
                let log = mean.log + 2.0 * coupling.ln() - AU_TIME_S.ln();
                assert!((log - exact).abs() < mean.error, "{kelvin}: {log} {exact}");
                assert!(mean.error < 1e-3, "{kelvin}: {}", mean.error);
            }
        }
    }
}
