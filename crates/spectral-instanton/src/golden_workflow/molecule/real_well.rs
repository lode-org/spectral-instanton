//! The states of the reactant on its real surface.
//!
//! The harmonic density of states of the minimum has quanta that never get smaller. Bonds get
//! softer on the way up, so at an energy near a crossing it was up to 1.5 times too small, and the
//! rate too high. Levels of a real molecule are known for two atoms only. The volume of the phase
//! space at an energy is known for all: with `s` vibrations and `r` rotations in the energy every
//! geometry has the weight `(E - V)^((s + r) / 2 - 1)`. Its ratio to that of the harmonic surface
//! has all couplings of the vibrations, and the harmonic levels keep what is quantum mechanical.
//!
//! The integral goes along rays from the minimum. A ray is a polynomial through the energies and
//! slopes of the engine at a few places. The directions, with both signs of each, are those of a
//! fixed sequence in the scaled vibrations, so two runs have the same digits.

use super::*;
use crate::quad::{gauss_jacobi_rule, QuadratureRule};
use crate::spectral::principal_inertia;

/// Step along a ray over the way to the energy on the harmonic surface. In 20 models of three atoms
/// with coupled bonds it changed the ratio by at most 0.001.
const STEP: f64 = 0.45;
/// A ray that has not reached the energy after this many harmonic ways does not come back.
const LONGEST: f64 = 4.0;
/// Most calls of the engine for one set of rays.
const CALLS: u64 = 512;
/// Pairs of rays that are always there, and the standard error after which no more are needed.
const FEWEST: usize = 16;
const PRECISE: f64 = 0.01;
/// Energies above this share of that of a set of rays take the same set.
const LOWEST_SHARE: f64 = 0.3;
/// Fall of the energy, over the energy of the row, that is another well and no noise.
const FALL: f64 = 5e-3;
/// Weight of a geometry on a barrier over that at the minimum from which on the reactant crosses it.
const SHUT: f64 = 0.1;
/// Distance in bohr of an atom from the plane of its three neighbours that is no pyramid.
const PLANAR: f64 = 0.05;
/// Angle between two geometries of a turn about a bond.
const TURN: f64 = PI / 6.0;
/// What the ratio leaves out of the levels: a constant, and a share of its logarithm. They are
/// chosen and not derived. In 20 models of three atoms with coupled bonds and known levels the
/// ratio had a logarithm of up to 0.2 and left out up to 0.07, and within this in all of them.
const REST: [f64; 2] = [0.03, 1.0 / 3.0];
/// Nodes of the rule along a ray.
const NODES: usize = 32;

/// The density of states of the real surface over that of the harmonic one.
#[derive(Clone, Copy, Debug)]
pub(super) struct RealShare {
    pub log: f64,
    pub error: f64,
}

/// Energies and slopes at even steps from the minimum along one direction. On the harmonic surface
/// the energy is half of the square of the way.
struct Ray {
    step: f64,
    nodes: Vec<[f64; 2]>,
    /// What the step changes in the inertia, over that of the minimum, between the axes of the
    /// rotation.
    turned: Vec<f64>,
}

impl Ray {
    fn energy(&self, way: f64) -> f64 {
        let place = way / self.step;
        let k = (place as usize).min(self.nodes.len() - 2);
        let ([low, rise], [high, slope]) = (self.nodes[k], self.nodes[k + 1]);
        let step = self.step;
        if k == 0 {
            // The minimum has the harmonic curvature too.
            let (left, tilt) = (high - 0.5 * step * step, step * (slope - step));
            let t = place;
            return 0.5 * way * way + t.powi(3) * ((4.0 * left - tilt) + t * (tilt - 3.0 * left));
        }
        let t = place - k as f64;
        let s = 1.0 - t;
        s * s * ((1.0 + 2.0 * t) * low + t * step * rise)
            + t * t * ((3.0 - 2.0 * t) * high - s * step * slope)
    }

    /// Where the energy is reached for the first time, or why there is no such place in one well.
    fn wall(&self, energy: f64, power: f64) -> Result<f64, Unbound> {
        const PARTS: usize = 8;
        let part = self.step / PARTS as f64;
        let (mut before, mut top) = (0.0, 0.0_f64);
        for k in 1..=PARTS * (self.nodes.len() - 1) {
            let way = k as f64 * part;
            let height = self.energy(way);
            if height >= energy {
                let (mut inside, mut outside) = (before, way);
                for _ in 0..50 {
                    let middle = 0.5 * (inside + outside);
                    match self.energy(middle) < energy {
                        true => inside = middle,
                        false => outside = middle,
                    }
                }
                return Ok(0.5 * (inside + outside));
            }
            top = top.max(height);
            if height < top - FALL * energy && is_crossed(top, energy, power) {
                return Err(Unbound::OtherWell);
            }
            before = way;
        }
        Err(Unbound::Open)
    }

    /// The moment of inertia of the whole rotation over that at the minimum: the volume that a
    /// geometry has among all places of the atoms.
    fn turns(&self, way: f64) -> f64 {
        let at = |k: usize, one: f64| one + way * self.turned[k];
        match self.turned.len() {
            4 => (at(0, 1.0) * at(3, 1.0) - at(1, 0.0) * at(2, 0.0)).abs(),
            9 => (at(0, 1.0) * (at(4, 1.0) * at(8, 1.0) - at(5, 0.0) * at(7, 0.0))
                - at(1, 0.0) * (at(3, 0.0) * at(8, 1.0) - at(5, 0.0) * at(6, 0.0))
                + at(2, 0.0) * (at(3, 0.0) * at(7, 0.0) - at(4, 1.0) * at(6, 0.0)))
            .abs(),
            _ => 1.0,
        }
    }
}

/// Whether a barrier of this height leaves the reactant more than [`SHUT`] of its weight.
fn is_crossed(height: f64, energy: f64, power: f64) -> bool {
    height < energy && power * ln_certified(1.0 - height / energy) > ln_certified(SHUT)
}

/// Why the ratio is not that of one well.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Unbound {
    /// The energy falls again behind a barrier.
    OtherWell,
    /// A turn about a bond is almost free.
    Turns,
    /// The energy is not reached on the way out, or the engine fails there.
    Open,
}

impl Unbound {
    pub fn warning(self) -> String {
        let why = match self {
            Self::OtherWell => "the reactant has another well behind a barrier below this energy",
            Self::Turns => "a part of the reactant turns about a bond at this energy",
            Self::Open => {
                "the reactant is not held on all sides at this energy, or the engine fails on the \
                 way"
            }
        };
        format!(
            "{why}, so the density of states is that of the harmonic vibrations at the minimum, and \
             how far it is off is not known"
        )
    }
}

/// The energy and the rotation that a density of states has.
#[derive(Clone)]
pub(super) struct Shell {
    /// Energy above the minimum.
    pub energy: f64,
    /// Whether the energy contains the whole rotation.
    pub is_whole: bool,
    /// Energies of the levels of the rotation at an angular momentum, or zero.
    pub levels: Vec<f64>,
}

/// Rays from the minimum of the reactant, for the energies up to `top`.
pub(super) struct RealWell {
    top: f64,
    /// Both directions of every ray.
    pairs: Vec<[Ray; 2]>,
    /// The vibrations themselves, from the softest one. Another well is often on their way.
    along: Vec<[Ray; 2]>,
    /// Energies on a turn about each bond in both directions, up to the first above `top`, and
    /// whether it is a whole turn.
    turns: Vec<(Vec<f64>, bool)>,
    /// Lowest energy of a geometry between the reactant and its mirror image at one atom.
    between: f64,
    vibrations: usize,
}

/// `s` vibrations scaled to unit frequencies, with a direction of every one of them in the
/// coordinates.
struct Directions<'a> {
    molecule: &'a Molecule,
    masses: Vec<f64>,
    modes: Vec<Vec<f64>>,
    /// Axes of the rotation with the roots of their moments, and the atoms from their centre.
    axes: Vec<([f64; 3], f64)>,
    around: Vec<f64>,
}

impl<'a> Directions<'a> {
    fn new(molecule: &'a Molecule) -> Result<Self, SiError> {
        let masses = coordinate_masses(&molecule.masses_amu);
        let at_minimum = |_: &[f64]| Ok(vec![molecule.reactant.clone()]);
        let vibrations = Vibrations::new(&molecule.minimum, &masses, &at_minimum)?;
        let modes = (vibrations.modes().iter())
            .map(|(frequency, direction)| {
                let parts = direction.iter().zip(&masses);
                parts.map(|(part, m)| part / m.sqrt() / frequency).collect()
            })
            .collect();
        let inertia = principal_inertia(&molecule.minimum, &masses)?;
        let is_linear = molecule_is_linear(&molecule.minimum, &masses)?;
        let mut axes: Vec<_> = (inertia.axes.iter().copied())
            .zip(inertia.moments.iter().map(|moment| moment.sqrt()))
            .collect();
        axes.sort_by(|a, b| a.1.total_cmp(&b.1));
        if is_linear {
            axes.remove(0);
        }
        let mut around = molecule.minimum.clone();
        for k in 0..3 {
            let sum =
                |values: &mut dyn Iterator<Item = f64>| exact_sum_f64(&values.collect::<Vec<_>>());
            let of = |i: usize| 3 * i + k;
            let atoms = masses.len() / 3;
            let mass = sum(&mut (0..atoms).map(|i| masses[of(i)]));
            let center = sum(&mut (0..atoms).map(|i| masses[of(i)] * around[of(i)])) / mass;
            (0..atoms).for_each(|i| around[of(i)] -= center);
        }
        Ok(Self {
            molecule,
            masses,
            modes,
            axes,
            around,
        })
    }

    /// The step of the coordinates for a unit of the way along this direction.
    fn step(&self, direction: &[f64]) -> Vec<f64> {
        let coordinates = 0..self.masses.len();
        coordinates
            .map(|k| {
                let parts = self.modes.iter().zip(direction);
                exact_sum_f64(&parts.map(|(mode, part)| part * mode[k]).collect::<Vec<_>>())
            })
            .collect()
    }

    /// The change of `sum m (r0 . r - r0 r)` by a unit of the way, between the axes of the rotation
    /// and over the moments of the minimum.
    fn turned(&self, step: &[f64]) -> Vec<f64> {
        let along = |atom: &[f64], axis: &[f64; 3]| exact_dot_f64(atom, axis);
        let mut turned = Vec::with_capacity(9);
        for (i, (first, one)) in self.axes.iter().enumerate() {
            for (j, (second, other)) in self.axes.iter().enumerate() {
                let atoms = self.around.chunks(3).zip(step.chunks(3));
                let parts = atoms.zip(self.masses.chunks(3)).map(|((r, s), mass)| {
                    let both = if i == j { exact_dot_f64(r, s) } else { 0.0 };
                    mass[0] * (both - along(r, first) * along(s, second))
                });
                turned.push(exact_sum_f64(&parts.collect::<Vec<_>>()) / (one * other));
            }
        }
        turned
    }

    /// The ray up to the energy `top`, or up to where the engine fails.
    fn ray(&self, direction: &[f64], top: f64, engine: &mut EngineGate, zero: f64) -> Ray {
        let step = self.step(direction);
        let length = STEP * (2.0 * top).sqrt();
        let mut nodes = vec![[0.0; 2]];
        while nodes.len() as f64 * STEP <= LONGEST && nodes.last().is_none_or(|last| last[0] < top)
        {
            let way = nodes.len() as f64 * length;
            let x = self.molecule.minimum.iter().zip(&step);
            let x: Vec<f64> = x.map(|(x, part)| x + way * part).collect();
            let Ok((energy, gradient)) = engine.one(&x) else {
                break;
            };
            nodes.push([energy - zero, exact_dot_f64(&gradient, &step)]);
        }
        Ray {
            step: length,
            nodes,
            turned: self.turned(&step),
        }
    }

    fn pair(&self, direction: &[f64], top: f64, engine: &mut EngineGate, zero: f64) -> [Ray; 2] {
        let back: Vec<f64> = direction.iter().map(|part| -part).collect();
        [direction, &back].map(|direction| self.ray(direction, top, engine, zero))
    }
}

/// Unit vectors in `size` dimensions that fill the sphere evenly from the first one on: the additive
/// sequence with the powers of the root of `x^(size + 1) = x + 1`, moved to the normal distribution.
/// With 3 vibrations the mean over 90 pairs scatters by a third of that of random directions, with 9
/// or more as much as that.
fn directions(size: usize) -> impl Iterator<Item = Vec<f64>> {
    let root = (0..64).fold(2.0_f64, |x, _| {
        rgsafemath_core::pow_certified(1.0 + x, 1.0 / (size + 1) as f64)
    });
    let steps: Vec<f64> = (1..=size).map(|k| root.powi(-(k as i32))).collect();
    (1..).filter_map(move |k| {
        let place = |step: &f64| (0.5 + f64::from(k) * step).fract();
        let direction: Vec<f64> = steps.iter().map(|step| quantile(place(step))).collect();
        let length = blue_norm2(&direction);
        (length > 1e-6).then(|| direction.iter().map(|part| part / length).collect())
    })
}

/// Where the normal distribution has reached this share, within 5e-4.
fn quantile(share: f64) -> f64 {
    // Hastings' approximation, 26.2.23 in Abramowitz and Stegun.
    let t = (-2.0 * rgsafemath_core::ln_certified(share.min(1.0 - share).max(1e-12))).sqrt();
    let above = 2.515517 + t * (0.802853 + t * 0.010328);
    let below = 1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308));
    (t - above / below).copysign(share - 0.5)
}

/// The atoms that hang on `to` when the bond from `from` is cut. `None` for a bond of a ring.
fn behind(bound: &[Vec<usize>], from: usize, to: usize) -> Option<Vec<usize>> {
    let mut found = vec![to];
    let mut next = 0;
    while next < found.len() {
        let here = found[next];
        for &atom in &bound[here] {
            if here == to && atom == from {
                continue;
            }
            if atom == from {
                return None;
            }
            if !found.contains(&atom) {
                found.push(atom);
            }
        }
        next += 1;
    }
    Some(found)
}

/// `x` with these atoms turned about an axis through the atom `center`.
fn turned_about(
    x: &[f64],
    atoms: &[usize],
    center: usize,
    axis: &[f64; 3],
    angle: f64,
) -> Vec<f64> {
    let mut turned = x.to_vec();
    let (sine, cosine) = rgsafemath_core::sincos_certified(angle);
    for &atom in atoms {
        let arm = [0, 1, 2].map(|k| x[3 * atom + k] - x[3 * center + k]);
        let along = exact_dot_f64(&arm, axis);
        let across = cross(axis, &arm);
        for k in 0..3 {
            let part = arm[k] * cosine + across[k] * sine + axis[k] * along * (1.0 - cosine);
            turned[3 * atom + k] = x[3 * center + k] + part;
        }
    }
    turned
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The unit vector along `a`, or `None` for a short one.
fn unit(a: [f64; 3]) -> Option<[f64; 3]> {
    let length = blue_norm2(&a);
    (length > 1e-3).then(|| a.map(|part| part / length))
}

impl RealWell {
    fn new(molecule: &Molecule, engines: &Engines, shell: &Shell) -> Result<Self, SiError> {
        let basis = Directions::new(molecule)?;
        let engine = &mut *engines.states[0].borrow_mut();
        let first = engine.calls();
        let (top, zero) = (shell.energy, engines.zero);
        let mut well = Self {
            top,
            pairs: Vec::new(),
            along: Vec::new(),
            turns: Vec::new(),
            between: f64::INFINITY,
            vibrations: basis.modes.len(),
        };
        well.look_for_turns(molecule, engine, zero, first);
        let size = basis.modes.len();
        for mode in 0..size {
            if engine.calls() - first > CALLS / 4 {
                break;
            }
            let direction: Vec<f64> = (0..size).map(|k| f64::from(k == mode)).collect();
            well.along.push(basis.pair(&direction, top, engine, zero));
        }
        let most = 2 * (LONGEST / STEP) as u64;
        for direction in directions(size) {
            // A surface that is not that of one well needs no better number.
            let is_enough =
                |found: Result<[f64; 2], Unbound>| found.map_or(true, |[_, error]| error < PRECISE);
            let counts = well.pairs.len() >= FEWEST && well.pairs.len() % FEWEST == 0;
            if engine.calls() - first + most > CALLS || counts && is_enough(well.mean(shell)) {
                break;
            }
            let pair = basis.pair(&direction, top, engine, zero);
            well.pairs.push(pair);
        }
        Ok(well)
    }

    /// Turns the part behind every bond around it, makes the angle at every atom with two
    /// neighbours straight, and moves every atom with three into their plane.
    fn look_for_turns(
        &mut self,
        molecule: &Molecule,
        engine: &mut EngineGate,
        zero: f64,
        first: u64,
    ) {
        let x = &molecule.minimum;
        let bound = valence::neighbours(&molecule.elements, x);
        let way = |from: usize, to: usize| [0, 1, 2].map(|k| x[3 * to + k] - x[3 * from + k]);
        let mut energy = |x: &[f64]| {
            engine
                .one(x)
                .map_or(f64::INFINITY, |(energy, _)| energy - zero)
        };
        let mut calls = 0;
        for (middle, ends) in bound.iter().enumerate() {
            if let &[one, other, third] = &ends[..] {
                let plane = unit(cross(&way(one, other), &way(one, third)));
                let Some(plane) = plane else { continue };
                let height = exact_dot_f64(&way(middle, one), &plane);
                if height.abs() > PLANAR {
                    let mut flat = x.clone();
                    (0..3).for_each(|k| flat[3 * middle + k] += height * plane[k]);
                    self.between = self.between.min(energy(&flat));
                    calls += 1;
                }
                continue;
            }
            let &[one, other] = &ends[..] else {
                continue;
            };
            let (a, b) = (unit(way(middle, one)), unit(way(middle, other)));
            let Some((a, b)) = a.zip(b) else { continue };
            let Some(axis) = unit(cross(&a, &b)) else {
                continue;
            };
            if let Some(atoms) = behind(&bound, middle, one) {
                let angle =
                    rgsafemath_core::acos_certified(exact_dot_f64(&a, &b).clamp(-1.0, 1.0)) - PI;
                let straight = energy(&turned_about(x, &atoms, middle, &axis, angle));
                self.between = self.between.min(straight);
                calls += 1;
            }
        }
        for (from, ends) in bound.iter().enumerate() {
            for &to in ends.iter().filter(|to| **to > from) {
                let (Some(front), Some(back)) =
                    (behind(&bound, from, to), behind(&bound, to, from))
                else {
                    continue;
                };
                if front.len() < 2 || back.len() < 2 || calls > CALLS / 4 {
                    continue;
                }
                let Some(axis) = unit(way(from, to)) else {
                    continue;
                };
                let (atoms, center) = if front.len() <= back.len() {
                    (front, to)
                } else {
                    (back, from)
                };
                for sign in [1.0, -1.0] {
                    let mut energies = Vec::new();
                    let steps = (2.0 * PI / TURN).round() as usize - 1;
                    for k in 1..=steps {
                        let angle = sign * k as f64 * TURN;
                        calls += 1;
                        energies.push(energy(&turned_about(x, &atoms, center, &axis, angle)));
                        if energies.last().is_some_and(|last| *last > self.top) {
                            break;
                        }
                    }
                    let is_whole = energies.len() == steps;
                    self.turns.push((energies, is_whole));
                }
            }
        }
        debug_assert!(engine.calls() - first <= CALLS);
    }

    fn power(&self, shell: &Shell) -> f64 {
        let turns = self.pairs.first().map_or(0, |pair| pair[0].turned.len());
        let turns = if turns == 4 { 2 } else { 3 };
        let turns = if shell.is_whole { turns } else { 0 };
        0.5 * (self.vibrations + turns) as f64 - 1.0
    }

    /// Whether the reactant leaves its well at this energy.
    fn is_one_well(&self, energy: f64, power: f64) -> Result<(), Unbound> {
        if is_crossed(self.between, energy, power) {
            return Err(Unbound::OtherWell);
        }
        for (energies, is_whole) in &self.turns {
            let mut top = 0.0_f64;
            for height in energies {
                top = top.max(*height);
                if !is_crossed(top, energy, power) {
                    break;
                }
                if *height < top - FALL * energy {
                    return Err(Unbound::Turns);
                }
            }
            if *is_whole && is_crossed(top, energy, power) {
                return Err(Unbound::Turns);
            }
        }
        for ray in self.along.iter().flatten() {
            ray.wall(energy, power)?;
        }
        Ok(())
    }

    /// The mean ratio of the volumes along the rays, and the standard error of its logarithm.
    fn mean(&self, shell: &Shell) -> Result<[f64; 2], Unbound> {
        let power = self.power(shell);
        self.is_one_well(shell.energy, power)?;
        let rule = gauss_jacobi_rule(NODES, power, self.vibrations as f64 - 1.0);
        let rule = rule.map_err(|_| Unbound::Open)?;
        let energies = shell.levels.iter().map(|level| shell.energy - level);
        let energies: Vec<f64> = energies.filter(|energy| *energy > 0.0).collect();
        let harmonic: Vec<f64> = (energies.iter())
            .map(|energy| {
                let end = (2.0 * energy).sqrt();
                self.volume(&rule, [*energy, power], end, &|way| (0.5 * way * way, 1.0))
            })
            .collect();
        let harmonic = exact_sum_f64(&harmonic);
        let mut shares = Vec::with_capacity(self.pairs.len());
        for pair in &self.pairs {
            let mut parts = Vec::with_capacity(2 * energies.len());
            for ray in pair {
                for energy in &energies {
                    let end = ray.wall(*energy, power)?;
                    parts.push(self.volume(&rule, [*energy, power], end, &|way| {
                        let turns = if shell.is_whole { ray.turns(way) } else { 1.0 };
                        (ray.energy(way), turns)
                    }));
                }
            }
            shares.push(0.5 * exact_sum_f64(&parts) / harmonic);
        }
        let count = shares.len() as f64;
        let mean = exact_sum_f64(&shares) / count;
        let squares: Vec<f64> = shares.iter().map(|share| (share - mean).powi(2)).collect();
        let error = (exact_sum_f64(&squares) / (count * (count - 1.0))).sqrt() / mean;
        match mean > 0.0 && error.is_finite() {
            true => Ok([ln_certified(mean), error]),
            false => Err(Unbound::Open),
        }
    }

    /// The integral of `way^(s - 1) (energy - V)^power` along a ray up to its wall at `end`.
    fn volume(
        &self,
        rule: &QuadratureRule,
        [energy, power]: [f64; 2],
        end: f64,
        at: &dyn Fn(f64) -> (f64, f64),
    ) -> f64 {
        let parts = rule.nodes.iter().zip(&rule.weights).map(|(node, weight)| {
            let (height, turns) = at(0.5 * (1.0 + node) * end);
            weight
                * turns
                * rgsafemath_core::pow_certified((energy - height).max(0.0) / (1.0 - node), power)
        });
        end.powi(self.vibrations as i32) * exact_sum_f64(&parts.collect::<Vec<_>>())
    }
}

impl Molecule {
    /// The ratio of the densities of states of the real surface and of the harmonic one. `None`
    /// without engines and for one vibration, whose levels are known. The rays are made for the
    /// energy `highest` of all rows.
    pub(super) fn real_share(
        &self,
        shell: &Shell,
        highest: f64,
        cost: &mut Cost,
    ) -> Option<Result<RealShare, Unbound>> {
        let engines = self.engines.as_ref()?;
        if self.modes() < 2 {
            return None;
        }
        let mut known = engines.real_well.borrow_mut();
        let covers = |well: &RealWell| {
            shell.energy <= well.top * (1.0 + 1e-9) && shell.energy >= LOWEST_SHARE * well.top
        };
        if !known.as_ref().is_some_and(covers) {
            let top = match shell.energy >= LOWEST_SHARE * highest {
                true => highest.max(shell.energy),
                false => shell.energy,
            };
            let before = engines.states[0].borrow().calls();
            let own = Shell {
                energy: top,
                ..shell.clone()
            };
            *known = RealWell::new(self, engines, &own).ok();
            cost.gradients += (engines.states[0].borrow().calls() - before) as usize;
        }
        let Some(well) = &*known else {
            return Some(Err(Unbound::Open));
        };
        Some(well.mean(shell).map(|[log, error]| RealShare {
            log,
            error: error + REST[0] + REST[1] * log.abs(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::EngineEval;

    const MASSES: [f64; 3] = [15.994_914_62, 1.007_825_03, 11.0];
    const LENGTHS: [f64; 2] = [1.83, 2.6];
    const DEPTH: f64 = 0.17;
    const CROSSED: f64 = 2.4;

    /// An engine with the slopes of this energy by differences.
    fn engine(energy: impl Fn(&[f64]) -> f64 + Send + 'static) -> RefCell<EngineGate> {
        let surface: EngineEval = Box::new(move |x: &[f64]| {
            let slope = (0..x.len()).map(|k| {
                let at = |step: f64| {
                    let mut x = x.to_vec();
                    x[k] += step;
                    energy(&x)
                };
                let [near, far] = [1e-3, 2e-3].map(|h| (at(h) - at(-h)) / (2.0 * h));
                (4.0 * near - far) / 3.0
            });
            Ok((energy(x), slope.collect()))
        });
        RefCell::new(RgpotGate::new(surface))
    }

    /// A molecule with this reactant and a product that falls all along the bond of its first two
    /// atoms, from the length [`CROSSED`] on below the reactant.
    fn molecule(
        elements: &[&str],
        masses: &[f64],
        [minimum, crossing]: [Vec<f64>; 2],
        energy: impl Fn(&[f64]) -> f64 + Clone + Send + 'static,
    ) -> Molecule {
        let reactant = energy.clone();
        let product = move |x: &[f64]| {
            let bond = [0, 1, 2].map(|k| x[3 + k] - x[k]);
            energy(x) - 0.11 * (blue_norm2(&bond) - CROSSED)
        };
        let engines = [engine(reactant), engine(product)];
        let state = |i: usize, x: &[f64]| State::of_engine(&engines[i], x).unwrap();
        let elements: Vec<String> = elements.iter().map(ToString::to_string).collect();
        let bottom = state(0, &minimum);
        let states = [state(0, &crossing), state(1, &crossing)];
        let zero = bottom.energy;
        let engines = Engines::new(engines, zero, 0);
        Molecule::new(
            masses,
            (elements.clone(), minimum, bottom),
            (elements, crossing, states),
            Some(engines),
        )
        .unwrap()
    }

    /// The lengths of the two bonds of the first atom, and the cosine between them.
    fn lengths(x: &[f64]) -> [f64; 3] {
        let arm = |atom: usize| [0, 1, 2].map(|k| x[3 * atom + k] - x[k]);
        let (a, b) = (arm(1), arm(2));
        let [first, second] = [a, b].map(|arm| blue_norm2(&arm));
        [first, second, exact_dot_f64(&a, &b) / (first * second)]
    }

    /// Two bonds, one of them a Morse curve, that take each other along, and an angle.
    fn height([first, second, cosine]: [f64; 3], rest: f64, bend: f64) -> f64 {
        let stretched = 1.0 - (-1.2 * (first - LENGTHS[0])).exp();
        let other = second - LENGTHS[1];
        let turned = match rest > -1.0 {
            true => 0.5 * (cosine - rest).powi(2),
            false => 1.0 + cosine,
        };
        DEPTH * stretched.powi(2) + 0.2 * other * other + 0.03 * stretched * other + bend * turned
    }

    fn three_atoms(rest: f64, bend: f64) -> Molecule {
        let sine = (1.0 - rest * rest).sqrt();
        let place = |[first, second]: [f64; 2]| {
            let (x, y) = (rest * second, sine * second);
            vec![0.0, 0.0, 0.0, first, 0.0, 0.0, x, y, 0.0]
        };
        // The second bond gives way to the first one.
        let stretched = 1.0 - (-1.2 * (CROSSED - LENGTHS[0])).exp();
        let crossing = [CROSSED, LENGTHS[1] - 0.075 * stretched];
        let places = [LENGTHS, crossing].map(place);
        molecule(&["O", "H", "B"], &MASSES, places, move |x| {
            height(lengths(x), rest, bend)
        })
    }

    fn shell(energy: f64, is_whole: bool) -> Shell {
        Shell {
            energy,
            is_whole,
            levels: vec![0.0],
        }
    }

    /// The volume of the phase space with all rotations from the two bonds and the angle, over the
    /// harmonic one at the minimum.
    fn direct(molecule: &Molecule, rest: f64, bend: f64, energy: f64) -> f64 {
        let is_linear = rest == -1.0;
        let power = 2.0;
        let rule = crate::quad::gauss_legendre_rule(200).unwrap();
        let over = |from: f64, to: f64| {
            let half = 0.5 * (to - from);
            let parts = rule.nodes.iter().zip(&rule.weights);
            parts.map(move |(node, weight)| (from + half * (1.0 + node), half * weight))
        };
        let mut sum = 0.0;
        for (first, a) in over(0.8, 5.0) {
            for (second, b) in over(1.6, 3.8) {
                for (cosine, c) in over(-1.0, 1.0) {
                    let left = energy - height([first, second, cosine], rest, bend);
                    if left > 0.0 {
                        sum += a * b * c * (first * second).powi(2) * left.powf(power);
                    }
                }
            }
        }
        let masses = MASSES.map(|mass| mass * AMU_TO_AU);
        let total: f64 = masses.iter().sum();
        let weight = (masses.iter().product::<f64>() / total).powf(1.5);
        let inertia = principal_inertia(&molecule.minimum, &coordinate_masses(&MASSES)).unwrap();
        let mut moments = inertia.moments;
        moments.sort_by(f64::total_cmp);
        // The angles of the rotation and the mass-weighted ball of the vibrations with the weight
        // of its energy: three vibrations, and four with one angle less.
        let turns = match is_linear {
            true => 4.0 * PI * moments[2],
            false => 8.0 * PI * PI * moments.iter().product::<f64>().sqrt(),
        };
        let ball = match is_linear {
            // pi^2 / 2 * (2 E)^2 E^2 * 4 int u^3 (1 - u^2)^2 du
            true => PI * PI / 2.0 * 4.0 * energy.powi(4) * 4.0 / 24.0,
            // 4 pi (2 E)^(3/2) E^2 int u^2 (1 - u^2)^2 du
            false => 4.0 * PI * (2.0 * energy).powf(1.5) * energy.powi(2) * 8.0 / 105.0,
        };
        let frequencies: f64 = molecule.frequencies.iter().product();
        ln_certified(8.0 * PI * PI * weight * sum * frequencies / (turns * ball))
    }

    #[test]
    fn the_ratio_is_that_of_the_whole_phase_space_of_three_atoms() {
        for (rest, bend) in [(-0.25, 0.25), (-1.0, 0.12)] {
            let molecule = three_atoms(rest, bend);
            let straight = rest == -1.0;
            assert_eq!(molecule.modes(), if straight { 4 } else { 3 });
            for energy in [0.02, 0.04] {
                let mut cost = Cost::default();
                let shell = shell(energy, true);
                let found = molecule
                    .real_share(&shell, 0.04, &mut cost)
                    .unwrap()
                    .unwrap();
                let exact = direct(&molecule, rest, bend, energy);
                let scatter = found.error - REST[0] - REST[1] * found.log.abs();
                assert!(exact.abs() > 0.03, "{exact}");
                assert!(
                    (found.log - exact).abs() < scatter + 2e-3,
                    "{rest} {energy}: {} {exact} {scatter}",
                    found.log
                );
                assert!(scatter < 0.05, "{scatter}");
                assert!(cost.gradients as u64 <= CALLS);
            }
        }
    }

    #[test]
    fn two_calculations_have_the_same_digits() {
        let share = || {
            let molecule = three_atoms(-0.25, 0.25);
            let share = molecule.real_share(&shell(0.04, false), 0.04, &mut Cost::default());
            share.unwrap().unwrap()
        };
        let (one, other) = (share(), share());
        assert_eq!(one.log.to_bits(), other.log.to_bits());
        assert_eq!(one.error.to_bits(), other.error.to_bits());
    }

    /// The rays of a row serve the others, except far below, where a step would be a large part of
    /// the well.
    #[test]
    fn energies_next_to_each_other_have_one_set_of_rays() {
        let molecule = three_atoms(-0.25, 0.25);
        let calls = |energy: f64| {
            let mut cost = Cost::default();
            let share = molecule.real_share(&shell(energy, false), 0.04, &mut cost);
            assert!(share.unwrap().is_ok());
            cost.gradients
        };
        assert!(calls(0.03) > 0);
        assert_eq!(calls(0.04), 0);
        assert_eq!(calls(0.02), 0);
        assert!(calls(0.008) > 0);
    }

    #[test]
    fn an_angle_that_becomes_straight_is_another_well() {
        // The straight molecule has 0.028, and behind it the mirror image comes.
        let molecule = three_atoms(-0.25, 0.1);
        let share = |energy: f64| {
            let shell = shell(energy, false);
            let share = molecule.real_share(&shell, 0.04, &mut Cost::default());
            share.unwrap().map(|share| share.log)
        };
        assert!(share(0.02).is_ok());
        assert_eq!(share(0.04).unwrap_err(), Unbound::OtherWell);
    }

    #[test]
    fn an_energy_above_the_limit_of_a_bond_is_not_held() {
        let molecule = three_atoms(-0.25, 0.8);
        let share = |energy: f64| {
            let shell = shell(energy, false);
            let share = molecule.real_share(&shell, energy, &mut Cost::default());
            share.unwrap().map(|share| share.log)
        };
        assert!(share(0.1).is_ok());
        assert_eq!(share(0.2).unwrap_err(), Unbound::Open);
    }

    /// Four atoms in a chain, whose ends turn about the bond in the middle over this barrier.
    fn chain(barrier: f64) -> Molecule {
        let part =
            |x: &[f64], from: usize, to: usize| [0, 1, 2].map(|k| x[3 * to + k] - x[3 * from + k]);
        let energy = move |x: &[f64]| {
            let (a, b, c) = (part(x, 1, 0), part(x, 1, 2), part(x, 2, 3));
            let [la, lb, lc] = [a, b, c].map(|part| blue_norm2(&part));
            let bonds = 0.25 * ((la - 1.8).powi(2) + (lb - 2.7).powi(2) + (lc - 1.8).powi(2));
            let cosines = [
                exact_dot_f64(&a, &b) / (la * lb),
                -exact_dot_f64(&c, &b) / (lb * lc),
            ];
            let angles = cosines.map(|cosine| 0.15 * (cosine + 0.2).powi(2));
            let (one, other) = (unit(cross(&a, &b)).unwrap(), unit(cross(&c, &b)).unwrap());
            let turn = exact_dot_f64(&one, &other).clamp(-1.0, 1.0);
            // The cosine of three times the angle.
            let turn = 0.5 * barrier * (1.0 - turn * (4.0 * turn * turn - 3.0));
            bonds + exact_sum_f64(&angles) + turn
        };
        let sine = 0.96_f64.sqrt();
        let minimum = vec![
            -0.36,
            1.8 * sine,
            0.0,
            0.0,
            0.0,
            0.0,
            2.7,
            0.0,
            0.0,
            3.06,
            1.8 * sine,
            0.0,
        ];
        let masses = [1.007_825_03, 12.0, 12.0, 1.007_825_03];
        let places = [minimum.clone(), minimum];
        molecule(&["H", "C", "C", "H"], &masses, places, energy)
    }

    #[test]
    fn a_turn_over_a_low_barrier_has_no_ratio() {
        let share = |barrier: f64| {
            let molecule = chain(barrier);
            assert_eq!(molecule.modes(), 6);
            let share = molecule.real_share(&shell(0.04, false), 0.04, &mut Cost::default());
            share.unwrap().map(|share| share.log)
        };
        assert_eq!(share(0.003).unwrap_err(), Unbound::Turns);
        assert!(share(0.08).is_ok(), "{:?}", share(0.08));
    }

    /// A rate at an energy has the ratio and at least its error.
    #[test]
    fn a_row_has_the_states_of_the_real_surface() {
        let molecule = three_atoms(-0.25, 0.25);
        let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
        let energy = 0.035 - zero_point;
        let row = molecule.energy_row(energy / KCAL_MOL, None, 10.0 * INVERSE_CM);
        let share = molecule
            .real_share(&shell(0.035, false), 0.035, &mut Cost::default())
            .unwrap()
            .unwrap();
        let states = row.reactant_states_per_kcal_mol;
        let states = states.unwrap_or_else(|| panic!("{:?}", row.refusal));
        let log = ln_certified(states / KCAL_MOL) - vibrational(&molecule, energy);
        assert!((log - share.log).abs() < 1e-12, "{log} {}", share.log);
        assert!(row.ln_error.is_none_or(|error| error > share.error));
        assert!(!row.warning.unwrap_or_default().contains("another well"));
    }

    fn vibrational(molecule: &Molecule, energy: f64) -> f64 {
        crate::golden_workflow::fixed_energy::vibrational_density(&molecule.frequencies, energy)
            .unwrap()
            .log
    }

    #[test]
    fn a_ray_goes_through_the_energies_and_slopes() {
        let (b, c) = (-0.21, 0.04);
        let height = |way: f64| 0.5 * way * way + b * way.powi(3) + c * way.powi(4);
        let slope = |way: f64| way + 3.0 * b * way * way + 4.0 * c * way.powi(3);
        let nodes = (0..5).map(|k| f64::from(k) * 0.4);
        let ray = Ray {
            step: 0.4,
            nodes: nodes.map(|way| [height(way), slope(way)]).collect(),
            turned: vec![0.1, 0.0, 0.0, 0.0, 0.2, 0.05, 0.0, 0.05, -0.1],
        };
        for way in [0.1, 0.39, 0.4, 0.8, 1.6] {
            assert!((ray.energy(way) - height(way)).abs() < 1e-14, "{way}");
        }
        // A cubic piece leaves the fourth power out.
        assert!((ray.energy(1.0) - height(1.0)).abs() < c * 0.4_f64.powi(4) / 16.0 * 1.01);
        let exact = (1.1 * (1.2 * 0.9 - 0.0025) as f64).abs();
        assert!((ray.turns(1.0) - exact).abs() < 1e-14);
        assert!((height(ray.wall(0.3, 0.5).unwrap()) - 0.3).abs() < 1e-4);
        assert_eq!(ray.wall(0.7, 0.5), Err(Unbound::Open));
    }
}
