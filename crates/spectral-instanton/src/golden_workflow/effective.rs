//! Two states of a molecule as smooth functions in fixed coordinates.
//!
//! The rate on the lower adiabatic surface needs both states at thousands of points, which is
//! too much for an engine. Each state is therefore known to second order at a few places, and
//! [`Expansions`] has these energies, gradients and Hessians and is smooth between them. The
//! coordinates are the vibrations at the crossing point, with the molecule turned onto it, see
//! [`super::turning`]. Every shape of the molecule has one place there with its own energy. Only
//! the change of the inertia on the way is left out.
//!
//! A state that is quadratic is the same everywhere, so a bath of oscillators stays what it is.
//! A coupling that changes with the geometry is a third such function.

use std::cell::RefCell;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64};

use super::molecule::{Channel, Crossed, Molecule, State};
use super::{instanton, ThermalPaths};
use crate::error::SiError;
use crate::fast_modes::{lowest_crossing, minimum_of, Surface};
use crate::golden::DiabaticPair;
use crate::linalg::{self, factor_spd, solve_spd_columns};
use crate::lower_adiabatic::{
    log_of_sinhs, rounding_at, Local, LowerSurface, Raised, TwoStates, LARGEST_ROUNDING,
};
use crate::nonadiabatic_lobatto::{
    lobatto_golden_rule_rate, LobattoGoldenOptions, LobattoGoldenRate, LobattoGoldenSeed,
    ReactantCheck,
};

/// Largest difference between a state and the engine at a place without a Hessian, over
/// `k_B T`. A path that is off by this much along all of it changes a rate by 2 %.
const CLOSE_ENOUGH: f64 = 0.02;
/// Hessians that the search for places can take in one row.
const MOST_NEW_PLACES: usize = 24;
/// Places on each side of a path at which the engine is asked, as parts of the way from the
/// turning point in the time.
const ALONG: [f64; 4] = [0.0, 0.35, 0.6, 0.85];
/// Length of the kernel in bohr. Bonds and angles change over this distance of an atom, whatever
/// its mass is.
const LENGTH: f64 = 1.0;
/// Mean square of the noise of an energy, a gradient and a Hessian over that of the function, in
/// units of the length.
const NOISE: [f64; 3] = [1e-10, 1e-8, 1e-6];
/// Gradient of the action to which the search for a path on these states goes on while it can.
const PATH_TOLERANCE: f64 = 1e-9;
/// The coupling next to the states 0 and 1.
const COUPLING: usize = 2;
/// Anharmonicity below which a state is quadratic, in hartree.
const QUADRATIC: f64 = 1e-12;

/// A function of the mass-weighted internal coordinates with given second-order expansions.
///
/// It is the posterior mean of a Gaussian process whose data are energies, gradients and
/// Hessians and whose prior mean is the expansion at the crossing point. The kernel is
/// `exp(-|x - x'|^2 / (2 l^2))` with the places `x` of all atoms and [`LENGTH`], so each place
/// adds a Gaussian times a quadratic polynomial.
#[derive(Clone)]
struct Expansions {
    centre: Vec<f64>,
    mean: Local,
    scale: Scale,
    parts: Vec<Part>,
}

/// Coordinates in which the distance is that of the atoms in units of [`LENGTH`].
#[derive(Clone)]
struct Scale {
    /// Row-major, one row for each of the mass-weighted coordinates.
    turn: Vec<f64>,
    /// Of the columns of `turn`.
    sizes: Vec<f64>,
}

/// `exp(-|d|^2 / 2) (constant + slope d + d bend d)` with `d` from `place` in a [`Scale`].
#[derive(Clone)]
struct Part {
    place: Vec<f64>,
    constant: f64,
    slope: Vec<f64>,
    /// Row-major.
    bend: Vec<f64>,
}

fn quadratic(centre: &[f64], own: &Local, q: &[f64]) -> Local {
    let n = q.len();
    let d: Vec<f64> = q.iter().zip(centre).map(|(q, c)| q - c).collect();
    let pull: Vec<f64> = own
        .hessian
        .chunks_exact(n)
        .map(|row| exact_dot_f64(row, &d))
        .collect();
    Local {
        energy: exact_sum_f64(&[
            own.energy,
            exact_dot_f64(&own.gradient, &d),
            0.5 * exact_dot_f64(&pull, &d),
        ]),
        gradient: own.gradient.iter().zip(&pull).map(|(g, p)| g + p).collect(),
        hessian: own.hessian.clone(),
    }
}

/// The derivatives up to the second order, as lists of the coordinates that they are by.
fn derivatives(n: usize) -> Vec<Vec<usize>> {
    let mut all = vec![vec![]];
    all.extend((0..n).map(|a| vec![a]));
    all.extend((0..n).flat_map(|a| (a..n).map(move |b| vec![a, b])));
    all
}

/// The probabilists' Hermite polynomial of an order up to four.
fn hermite(order: usize, x: f64) -> f64 {
    let square = x * x;
    match order {
        0 => 1.0,
        1 => x,
        2 => square - 1.0,
        3 => x * (square - 3.0),
        _ => square * (square - 6.0) + 3.0,
    }
}

/// Covariance of the derivative `at` of the process with the derivative `of` at a place that is
/// `-d` away.
fn covariance(d: &[f64], at: &[usize], of: &[usize]) -> f64 {
    let sign = if at.len() % 2 == 0 { 1.0 } else { -1.0 };
    let both = || at.iter().chain(of);
    let mut product = sign;
    for (index, axis) in both().enumerate() {
        if both().take(index).any(|before| before == axis) {
            continue;
        }
        let order = both().filter(|other| *other == axis).count();
        product *= hermite(order, d[*axis]);
    }
    product
}

impl Scale {
    /// `metric` has the squared distances of the atoms in bohr as a row-major form of the
    /// coordinates.
    fn new(metric: &[f64], n: usize) -> Result<Self, SiError> {
        let (squares, turn) = linalg::eigh(metric, n)?;
        if !(squares[0] > 0.0) {
            return Err(SiError::value("a coordinate of the molecule moves no atom"));
        }
        let sizes = squares.iter().map(|square| square.sqrt() / LENGTH);
        Ok(Self {
            turn,
            sizes: sizes.collect(),
        })
    }

    /// `T^T v` for the matrix `T` of the turn, each entry times a power of its size.
    fn inwards(&self, v: &[f64], power: i32) -> Vec<f64> {
        let n = self.sizes.len();
        let entry = |(k, size): (usize, &f64)| {
            let rows = self.turn.chunks_exact(n).zip(v);
            size.powi(power) * rows.map(|(row, v)| row[k] * v).sum::<f64>()
        };
        self.sizes.iter().enumerate().map(entry).collect()
    }

    /// The gradient by the mass-weighted coordinates.
    fn outwards(&self, gradient: &[f64]) -> Vec<f64> {
        let sized: Vec<f64> = gradient
            .iter()
            .zip(&self.sizes)
            .map(|(g, s)| g * s)
            .collect();
        let rows = self.turn.chunks_exact(sized.len());
        rows.map(|row| row.iter().zip(&sized).map(|(t, g)| t * g).sum())
            .collect()
    }

    /// `matrix` with `on` applied to its rows and then to its columns.
    fn both(matrix: &[f64], n: usize, on: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
        let once: Vec<Vec<f64>> = matrix.chunks_exact(n).map(&on).collect();
        let columns = (0..n).map(|k| on(&once.iter().map(|row| row[k]).collect::<Vec<_>>()));
        columns.flatten().collect()
    }
}

impl Expansions {
    /// The first place is that of the prior mean. For `metric` see [`Scale::new`].
    fn new(places: Vec<(Vec<f64>, Local)>, metric: &[f64]) -> Result<Self, SiError> {
        let mut places = places.into_iter();
        let (centre, mean) = places
            .next()
            .ok_or_else(|| SiError::value("a state needs a place where it is known"))?;
        let n = centre.len();
        let scale = Scale::new(metric, n)?;
        let mut at = vec![scale.inwards(&centre, 1)];
        // What the prior mean leaves.
        let mut rests = Vec::new();
        for (q, own) in places {
            let mean = quadratic(&centre, &mean, &q);
            let less = |a: &[f64], b: &[f64]| -> Vec<f64> {
                a.iter().zip(b).map(|(a, b)| a - b).collect()
            };
            let hessian = less(&own.hessian, &mean.hessian);
            rests.push(Local {
                energy: own.energy - mean.energy,
                gradient: scale.inwards(&less(&own.gradient, &mean.gradient), -1),
                hessian: Scale::both(&hessian, n, |row| scale.inwards(row, -1)),
            });
            at.push(scale.inwards(&q, 1));
        }
        let largest = rests.iter().fold(0.0_f64, |most, rest| {
            most.max(rest.energy.abs())
                .max(blue_norm2(&rest.gradient))
                .max(blue_norm2(&rest.hessian))
        });
        let parts = if largest <= QUADRATIC {
            Vec::new()
        } else {
            let weights = fit(&at, &rests)?;
            let own = weights.chunks_exact(derivatives(n).len());
            let parts = at.into_iter().zip(own);
            parts.map(|(place, own)| Part::new(place, own)).collect()
        };
        Ok(Self {
            centre,
            mean,
            scale,
            parts,
        })
    }

    fn at(&self, q: &[f64]) -> Local {
        let n = q.len();
        let mut local = quadratic(&self.centre, &self.mean, q);
        if self.parts.is_empty() {
            return local;
        }
        let place = self.scale.inwards(q, 1);
        let (mut gradient, mut hessian) = (vec![0.0; n], vec![0.0; n * n]);
        for part in &self.parts {
            let d: Vec<f64> = place.iter().zip(&part.place).map(|(a, b)| a - b).collect();
            let bump = (-0.5 * d.iter().map(|d| d * d).sum::<f64>()).exp();
            let pull: Vec<f64> = part
                .bend
                .chunks_exact(n)
                .map(|row| row.iter().zip(&d).map(|(row, d)| row * d).sum())
                .collect();
            let value = part.constant
                + (0..n)
                    .map(|k| d[k] * (part.slope[k] + pull[k]))
                    .sum::<f64>();
            let slope: Vec<f64> = (0..n).map(|k| part.slope[k] + 2.0 * pull[k]).collect();
            local.energy += bump * value;
            for a in 0..n {
                gradient[a] += bump * (slope[a] - d[a] * value);
                for b in 0..n {
                    let own = if a == b { value } else { 0.0 };
                    hessian[a * n + b] += bump
                        * (2.0 * part.bend[a * n + b] - d[a] * slope[b] - slope[a] * d[b]
                            + d[a] * d[b] * value
                            - own);
                }
            }
        }
        let gradient = self.scale.outwards(&gradient);
        let hessian = Scale::both(&hessian, n, |row| self.scale.outwards(row));
        let add = |to: &mut [f64], from: &[f64]| to.iter_mut().zip(from).for_each(|(t, f)| *t += f);
        add(&mut local.gradient, &gradient);
        add(&mut local.hessian, &hessian);
        local
    }
}

impl Part {
    /// From the weights of the derivatives at this place.
    fn new(place: Vec<f64>, weights: &[f64]) -> Self {
        let n = place.len();
        let mut part = Self {
            place,
            constant: 0.0,
            slope: vec![0.0; n],
            bend: vec![0.0; n * n],
        };
        for (of, weight) in derivatives(n).iter().zip(weights) {
            match of[..] {
                [] => part.constant += weight,
                [a] => part.slope[a] += weight,
                [a, b] => {
                    part.bend[a * n + b] += 0.5 * weight;
                    part.bend[b * n + a] += 0.5 * weight;
                    if a == b {
                        part.constant -= weight;
                    }
                }
                _ => {}
            }
        }
        part
    }
}

/// The weights of the derivatives at each place. The first place has the prior mean as its data.
fn fit(places: &[Vec<f64>], rests: &[Local]) -> Result<Vec<f64>, SiError> {
    let n = places[0].len();
    let all = derivatives(n);
    let size = all.len();
    let total = size * places.len();
    let mut matrix = vec![0.0; total * total];
    for (i, at) in places.iter().enumerate() {
        for (j, of) in places.iter().enumerate().take(i + 1) {
            let d: Vec<f64> = at.iter().zip(of).map(|(a, b)| a - b).collect();
            let bump = (-0.5 * d.iter().map(|d| d * d).sum::<f64>()).exp();
            for (row, at) in all.iter().enumerate() {
                for (column, of) in all.iter().enumerate() {
                    let value = bump * covariance(&d, at, of);
                    let [a, b] = [i * size + row, j * size + column];
                    matrix[a * total + b] = value;
                    matrix[b * total + a] = value;
                }
            }
        }
        for (row, at) in all.iter().enumerate() {
            matrix[(i * size + row) * (total + 1)] += NOISE[at.len()];
        }
    }
    let mut data = vec![0.0; size];
    for rest in rests {
        data.extend(all.iter().map(|of| match of[..] {
            [a] => rest.gradient[a],
            [a, b] => rest.hessian[a * n + b],
            _ => rest.energy,
        }));
    }
    let weights = factor_spd(&matrix, total)
        .and_then(|factor| solve_spd_columns(&factor, &data, 1))
        .map_err(|_| {
            SiError::runtime(
                "no smooth function has the energies, gradients and Hessians of the engine",
            )
        })?;
    Ok(weights)
}

/// Places where the engines gave a state to second order, for all rows of a run. The geometries
/// are those of the engines.
#[derive(Default)]
pub(super) struct Places {
    states: RefCell<[Vec<(Vec<f64>, State)>; 2]>,
    /// The coupling where a state has a Hessian. Empty for a coupling that is one number.
    coupling: RefCell<Vec<(Vec<f64>, State)>>,
}

/// What the engines say at one geometry, without Hessians.
struct Seen {
    x: Vec<f64>,
    q: Vec<f64>,
    states: [(f64, Vec<f64>); 2],
    coupling: Option<f64>,
    /// The state of the path, or `None` between both.
    own: Option<usize>,
}

/// The two states of a molecule for one kind of crossing.
pub(super) struct Effective {
    states: [Expansions; 2],
    /// Over its value at the crossing point. `None` when it is one number.
    coupling: Option<Expansions>,
    masses: Vec<f64>,
    pub minimum: Vec<f64>,
    pub crossing: Vec<f64>,
    pub frequencies: Vec<f64>,
    /// Part of the thermal time on the reactant, and the turning points.
    share: f64,
    turning: [Option<Vec<f64>>; 2],
    /// Largest difference from the engine at the places without a Hessian, over `k_B T`.
    pub left: f64,
    /// Energy that the path of the engines has the product higher by, and the crossing there.
    pub raised: f64,
    pub raised_crossing: Vec<f64>,
    /// Places with a Hessian of the reactant and of the product.
    pub places: [usize; 2],
}

fn lost() -> SiError {
    SiError::value(
        "the molecule cannot be turned onto its crossing point, because its atoms are close to a \
         line on the way",
    )
}

impl Places {
    /// Both states for a path of the engines and for these couplings.
    pub fn effective(
        &self,
        molecule: &Molecule,
        crossed: &Crossed<'_>,
        beta: f64,
        couplings: &[f64],
    ) -> Result<Effective, SiError> {
        let channel = &crossed.channel;
        let orbit = &crossed.path.orbit;
        let at = |x: &[f64]| channel.coordinates(x).ok_or_else(lost);
        let turning = [at(orbit.turning_reactant())?, at(orbit.turning_product())?];
        let share = orbit.tau() / beta;
        let hop = at(orbit.hop())?;
        let build = || Effective::new(self, channel, beta, share, &turning, &hop);
        self.start(molecule, orbit.turning_reactant())?;
        if !molecule.has_engines() {
            return build();
        }
        // The energies along the path do not show how the vibrations across it change.
        self.add(molecule, 0, orbit.turning_reactant())?;
        self.add(molecule, 1, orbit.turning_product())?;
        let largest = couplings
            .iter()
            .fold(0.0_f64, |most, value| most.max(*value));
        let look = |x: &[f64], own: Option<usize>| -> Result<Seen, SiError> {
            Ok(Seen {
                x: x.to_vec(),
                q: at(x)?,
                states: [molecule.slope(0, x)?, molecule.slope(1, x)?],
                coupling: molecule.coupling_slope(x)?.map(|(value, _)| value),
                own,
            })
        };
        let mut seen = vec![look(orbit.hop(), None)?];
        for state in [0, 1] {
            let path = orbit.path(state);
            let end = path
                .iter()
                .fold(0.0_f64, |most, (time, _)| most.max(time.abs()));
            for part in ALONG {
                let time = (1.0 - part) * end;
                let nearest = path.iter().min_by(|a, b| {
                    (a.0.abs() - time)
                        .abs()
                        .total_cmp(&(b.0.abs() - time).abs())
                });
                if let Some((_, x)) = nearest {
                    seen.push(look(x, Some(state))?);
                }
            }
        }
        let mut found = build()?;
        let middle: Vec<f64> = found
            .minimum
            .iter()
            .zip(&turning[0])
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        seen.push(look(&channel.geometry(&middle), Some(0))?);
        let fixed = seen.len();
        for new in 0.. {
            // The saddles move with the states.
            seen.truncate(fixed);
            for factor in couplings {
                let ways = [
                    (0.0, &found.crossing),
                    (found.raised, &found.raised_crossing),
                ];
                let ways = if found.raised == 0.0 {
                    &ways[..1]
                } else {
                    &ways[..]
                };
                for (by, crossing) in ways {
                    let surface = LowerSurface {
                        states: &found.raised_by(*by),
                        factor: *factor,
                    };
                    if let Some(q) = surface.saddle(crossing, beta) {
                        seen.push(look(&channel.geometry(&q), None)?);
                    }
                }
            }
            let off = |seen: &Seen, state: usize| found.off(channel, seen, state, beta, largest);
            let mut worst = (0.0, 0, 0);
            for (index, seen) in seen.iter().enumerate() {
                for state in [0, 1] {
                    let off = off(seen, state).ok_or_else(lost)?;
                    if off > worst.0 {
                        worst = (off, index, state);
                    }
                }
                let off = found.coupling_off(seen, self.unit(), beta, largest);
                if off > worst.0 {
                    worst = (off, index, COUPLING);
                }
            }
            let (left, index, state) = worst;
            found.left = left;
            if left <= CLOSE_ENOUGH || new == MOST_NEW_PLACES {
                break;
            }
            if !self.add(molecule, state, &seen[index].x)? {
                break;
            }
            found = build()?;
        }
        Ok(found)
    }

    /// Takes the Hessian of a state at `x`, or returns `false` where it is known.
    fn add(&self, molecule: &Molecule, state: usize, x: &[f64]) -> Result<bool, SiError> {
        if state == COUPLING {
            return self.add_coupling(molecule, x);
        }
        if self.states.borrow()[state]
            .iter()
            .any(|(place, _)| place == x)
        {
            return Ok(false);
        }
        let there = molecule.second_order(state, x)?;
        self.states.borrow_mut()[state].push((x.to_vec(), there));
        // The surface has just calculated it at the same geometries.
        self.add_coupling(molecule, x)?;
        Ok(true)
    }

    fn add_coupling(&self, molecule: &Molecule, x: &[f64]) -> Result<bool, SiError> {
        if self.coupling.borrow().iter().any(|(place, _)| place == x) {
            return Ok(false);
        }
        let Some(there) = molecule.coupling_second_order(x)? else {
            return Ok(false);
        };
        self.coupling.borrow_mut().push((x.to_vec(), there));
        Ok(true)
    }

    /// The coupling at the crossing point, which comes first.
    fn unit(&self) -> f64 {
        self.coupling
            .borrow()
            .first()
            .map_or(1.0, |(_, state)| state.energy)
    }

    /// The crossing point and the minimum of the reactant.
    fn start(&self, molecule: &Molecule, turning_reactant: &[f64]) -> Result<(), SiError> {
        if self.states.borrow()[0].is_empty() {
            let [mut reactant, product] = [0, 1].map(|which| vec![molecule.crossed(which)]);
            if molecule.has_engines() {
                reactant.push(molecule.reactant_below(turning_reactant)?);
            }
            let crossing = reactant[0].0.clone();
            let minimum = reactant.get(1).map(|(x, _)| x.clone());
            *self.states.borrow_mut() = [reactant, product];
            for x in [Some(crossing), minimum].into_iter().flatten() {
                self.add_coupling(molecule, &x)?;
            }
        }
        Ok(())
    }
}

impl Effective {
    fn new(
        places: &Places,
        channel: &Channel<'_>,
        beta: f64,
        share: f64,
        turning: &[Vec<f64>; 2],
        hop: &[f64],
    ) -> Result<Self, SiError> {
        let metric = channel.metric();
        let smooth = |own: &[(Vec<f64>, State)], unit: f64| -> Result<Expansions, SiError> {
            let reduced = own.iter().map(|(x, state)| {
                let (q, mut local) = channel.reduced(x, state)?;
                local.energy /= unit;
                let slopes = local.gradient.iter_mut().chain(&mut local.hessian);
                slopes.for_each(|value| *value /= unit);
                Some((q, local))
            });
            let reduced: Option<Vec<_>> = reduced.collect();
            Expansions::new(reduced.ok_or_else(lost)?, &metric)
        };
        let own = places.coupling.borrow();
        let coupling = if own.is_empty() {
            None
        } else {
            Some(smooth(&own, places.unit())?)
        };
        let places = places.states.borrow();
        let states = [smooth(&places[0], 1.0)?, smooth(&places[1], 1.0)?];
        let masses = vec![1.0; states[0].centre.len()];
        // The second place of the reactant is its minimum.
        let start = match places[0].get(1) {
            Some((x, _)) => channel.coordinates(x).ok_or_else(lost)?,
            None => channel.quadratic_minimum().ok_or_else(|| {
                SiError::value(
                    "the reactant has no minimum on its surface around the crossing point",
                )
            })?,
        };
        let mut found = Self {
            crossing: states[0].centre.clone(),
            states,
            coupling,
            masses,
            minimum: start,
            frequencies: Vec::new(),
            share,
            turning: turning.clone().map(Some),
            left: 0.0,
            raised: channel.product_shift(beta).unwrap_or(0.0),
            raised_crossing: Vec::new(),
            places: [places[0].len(), places[1].len()],
        };
        let (minimum, frequencies, _) = minimum_of(&found, &found.minimum, beta)?;
        let (crossing, _) = lowest_crossing(&found, &found.crossing, beta)?;
        (found.minimum, found.frequencies, found.crossing) = (minimum, frequencies, crossing);
        // The rates count from this minimum, and the smooth state is off by its noise there.
        let lowest = found.states[0].at(&found.minimum).energy;
        found
            .states
            .iter_mut()
            .for_each(|state| state.mean.energy -= lowest);
        found.raised_crossing = if found.raised == 0.0 {
            found.crossing.clone()
        } else {
            // The shift moves the crossing, and the hop of the path is on the moved one.
            lowest_crossing(&found.raised_by(found.raised), hop, beta)?.0
        };
        Ok(found)
    }

    /// By how much a state is off at a geometry, over `k_B T`. A wrong force counts as the
    /// second order of what it does over the width of a free path. A state that the path is not
    /// on counts with its share in the lower surface.
    fn off(
        &self,
        channel: &Channel<'_>,
        seen: &Seen,
        state: usize,
        beta: f64,
        coupling: f64,
    ) -> Option<f64> {
        let here = self.states[state].at(&seen.q);
        let (energy, gradient) = &seen.states[state];
        let gradient = channel.reduced_slope(&seen.x, gradient)?;
        let pull: Vec<f64> = gradient
            .iter()
            .zip(&here.gradient)
            .map(|(a, b)| a - b)
            .collect();
        let width = (beta / 12.0).sqrt();
        let force = 0.5 * (beta * width * blue_norm2(&pull)).powi(2);
        let off = (beta * (energy - here.energy)).abs().max(force);
        let share = match seen.own {
            Some(own) if own != state => {
                let half = 0.5 * (seen.states[1].0 - seen.states[0].0).abs();
                0.5 * (1.0 - half / half.hypot(coupling))
            }
            _ => 1.0,
        };
        Some(share * off)
    }

    /// By how much the coupling is off at a geometry: over `k_B T` with its share in the lower
    /// surface, and at the hop also as the change of the golden rule. `unit` is the coupling at
    /// the crossing point and `largest` that of the row with the strongest one.
    fn coupling_off(&self, seen: &Seen, unit: f64, beta: f64, largest: f64) -> f64 {
        let (Some(coupling), Some(value)) = (&self.coupling, seen.coupling) else {
            return 0.0;
        };
        let value = value / unit;
        let off = (coupling.at(&seen.q).energy - value).abs();
        let half = 0.5 * (seen.states[1].0 - seen.states[0].0).abs();
        let there = largest * value.abs();
        let lower = beta * largest * off * there / half.hypot(there);
        if seen.own.is_none() {
            lower.max(2.0 * off / value.abs())
        } else {
            lower
        }
    }

    fn raised_by(&self, by: f64) -> Raised<'_, Self> {
        Raised { states: self, by }
    }

    /// `ln k` of the golden rule for a coupling of one at the crossing point, with its path. The
    /// product is higher by `by`, also in the rate.
    pub fn golden(&self, by: f64, beta: f64) -> Result<(f64, LobattoGoldenRate), SiError> {
        let path = instanton(&self.raised_by(by), beta, 1.0)?;
        Ok((
            path.log_rate_times_zr + log_of_sinhs(&self.frequencies, beta)?,
            path,
        ))
    }
}

impl TwoStates for Effective {
    fn masses(&self) -> &[f64] {
        &self.masses
    }

    fn state(&self, which: usize, x: &[f64]) -> Local {
        self.states[which].at(x)
    }

    fn coupling(&self, x: &[f64]) -> Local {
        if let Some(coupling) = &self.coupling {
            return coupling.at(x);
        }
        Local {
            energy: 1.0,
            gradient: vec![0.0; x.len()],
            hessian: vec![0.0; x.len() * x.len()],
        }
    }

    /// The states are sums of large terms that cancel. A path cannot be better than the rounding
    /// that this leaves in their energies at the hop.
    fn path_tolerance(&self, beta: f64) -> (f64, Option<f64>) {
        let rounding = beta * rounding_at(self, &self.crossing);
        let tolerance = rounding.clamp(PATH_TOLERANCE, LARGEST_ROUNDING);
        (tolerance, Some(PATH_TOLERANCE))
    }
}

impl ThermalPaths for Raised<'_, Effective> {
    fn options(&self, beta: f64) -> LobattoGoldenOptions {
        let (newton_tolerance, newton_goal) = self.path_tolerance(beta);
        LobattoGoldenOptions {
            reactant_check: ReactantCheck::NoReactant,
            hop_held: true,
            newton_tolerance,
            newton_goal,
            ..LobattoGoldenOptions::default()
        }
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let [reactant, product] = [0, 1].map(|which| Surface {
            states: self,
            which,
        });
        let own = self.states;
        let masses = own.masses.clone();
        let mut pair = DiabaticPair::new(reactant, product, coupling, 1.0, masses, beta)?;
        if let Some(field) = own.coupling.clone() {
            pair = pair.with_coupling_field(move |hop| Ok(coupling * field.at(hop).energy));
        }
        let [turning_reactant, turning_product] = own.turning.clone();
        let crossing = if self.by == 0.0 {
            &own.crossing
        } else {
            &own.raised_crossing
        };
        let seed = LobattoGoldenSeed {
            hop: crossing.clone(),
            tau: own.share * beta,
            reactant: own.minimum.clone(),
            reactant_energy_override: Some(0.0),
            turning_reactant,
            turning_product,
        };
        lobatto_golden_rule_rate(&mut pair, &seed, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bond that bends and stretches with another one, in units of the coordinates.
    fn anharmonic(q: &[f64]) -> Local {
        let [x, y, z] = [q[0], q[1], q[2]];
        let part = (-0.5 * x).exp();
        let (well, slope, bend) = (
            0.1 * (1.0 - part) * (1.0 - part),
            0.1 * part * (1.0 - part),
            0.05 * part * (2.0 * part - 1.0),
        );
        let mixed = 0.02 * (0.3 * y).sin();
        let turned = 0.006 * (0.3 * y).cos();
        Local {
            energy: well + 0.03 * y * y + 0.02 * z * z + mixed * z,
            gradient: vec![slope, 0.06 * y + turned * z, 0.04 * z + mixed],
            hessian: vec![
                bend,
                0.0,
                0.0,
                0.0,
                0.06 - 0.09 * mixed * z,
                turned,
                0.0,
                turned,
                0.04,
            ],
        }
    }

    /// Squared distance of the atoms, which mixes the coordinates.
    const METRIC: [f64; 9] = [0.5, 0.1, 0.0, 0.1, 0.3, 0.05, 0.0, 0.05, 0.2];
    const PLACES: [[f64; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.1, 0.4, -0.3],
        [-0.8, 0.5, 0.2],
        [1.9, -0.2, 0.4],
    ];

    fn through(state: impl Fn(&[f64]) -> Local) -> Expansions {
        let places = PLACES.iter().map(|q| (q.to_vec(), state(q)));
        Expansions::new(places.collect(), &METRIC).unwrap()
    }

    fn all_of(local: &Local) -> Vec<f64> {
        let mut all = vec![local.energy];
        all.extend(&local.gradient);
        all.extend(&local.hessian);
        all
    }

    fn farthest(a: &Local, b: &Local) -> f64 {
        let pairs = all_of(a).into_iter().zip(all_of(b));
        pairs.fold(0.0, |most, (a, b)| most.max((a - b).abs()))
    }

    #[test]
    fn the_places_keep_their_energies_gradients_and_hessians() {
        let state = through(anharmonic);
        for q in &PLACES {
            let left = farthest(&state.at(q), &anharmonic(q));
            assert!(left < 2e-5, "{left}");
        }
        // Between them, where the plain expansion at the first place is off by 0.02.
        let between = [1.5, 0.1, 0.05];
        let first = quadratic(&PLACES[0], &anharmonic(&PLACES[0]), &between).energy;
        let exact = anharmonic(&between).energy;
        assert!((first - exact).abs() > 0.01, "{first} {exact}");
        let found = state.at(&between).energy;
        assert!((found - exact).abs() < 1e-4, "{found} {exact}");
    }

    #[test]
    fn the_derivatives_are_those_of_the_energy() {
        let state = through(anharmonic);
        let q = [0.7, -0.3, 0.6];
        let own = state.at(&q);
        let step = 1e-4;
        for k in 0..3 {
            let [up, down] = [step, -step].map(|step| {
                let mut there = q;
                there[k] += step;
                state.at(&there)
            });
            let slope = (up.energy - down.energy) / (2.0 * step);
            assert!((slope - own.gradient[k]).abs() < 1e-8, "{slope}");
            for l in 0..3 {
                let bend = (up.gradient[l] - down.gradient[l]) / (2.0 * step);
                assert!((bend - own.hessian[k * 3 + l]).abs() < 1e-8, "{bend}");
            }
        }
    }

    #[test]
    fn a_quadratic_state_stays_quadratic() {
        let whole = anharmonic(&[0.0; 3]);
        let state = through(|q| quadratic(&[0.0; 3], &whole, q));
        assert!(state.parts.is_empty());
        let far = [30.0, -20.0, 10.0];
        assert!(farthest(&state.at(&far), &quadratic(&[0.0; 3], &whole, &far)) == 0.0);
    }
}
