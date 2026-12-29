//! The floor of the valley from where an orbit turns to what lies beyond.
//!
//! [`super::walk`] measures a Hessian at each station. This path only has to show
//! whether a further hill stands behind the first well and how much action it
//! takes, so it uses forces alone. Each step goes on in the direction of the last
//! one, and everything across that direction relaxes with a Hessian that starts
//! from the one of the saddle and learns from the forces. Two species that have
//! come apart are moved apart.

use super::{apply, clear, dot, normalized, without, Pair, Scale, Walker};
use crate::error::SiError;
use crate::linalg::eigh;
use crate::pes::Pes;
use crate::spectral::ExternalMotion;
use crate::ColdSystem;

const MOST_PLACES: usize = 60;
const MOST_MOVES: usize = 14;
/// How far a place relaxes: roughly, as the path does, or as far as the forces allow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Rest {
    Rough,
    Full,
}
/// Energy in hartree that is left in full, and what noise may leave.
const IN_FULL: [f64; 2] = [1.0e-10, 1.0e-8];
/// Steps in widths of the barrier. The loss from a hill hardly changes up to 0.9.
const STEP: f64 = 0.5;
const SMALLEST_STEP: f64 = 0.06;
/// Growth of the step with the distance of two species.
const FARTHER: f64 = 0.2;
/// Energy that a relaxation may leave, as a part of the barrier.
const RELAXED: f64 = 1.0e-4;
/// What it may leave besides far below the barrier, as a part of the depth under
/// its foot. No orbit has such an energy, and valleys there are often soft.
const DEEP: f64 = 0.01;
/// The same where the force jumps on the floor and never comes to rest.
const RESTLESS: f64 = 10.0;
/// Least curvature across the path, as a part of that of the barrier.
const SOFTEST: f64 = 0.02;
/// Least cosine between two steps.
const TURN: f64 = 0.5;
/// What the potential may still change at a flat end, as a part of the barrier:
/// between species that are apart, and over [`LEVEL`] widths otherwise.
const FLAT: [f64; 2] = [0.01, 0.005];
const LEVEL: f64 = 3.0;
/// Points on the straight line that shows whether a hill lies between two places.
const ON_LINE: usize = 5;

/// A point of the floor at the mass-weighted distance `s` from the first one.
#[derive(Clone, Debug)]
pub(crate) struct Place {
    pub s: f64,
    pub energy: f64,
    pub slope: f64,
    /// Mass-weighted.
    pub q: Vec<f64>,
    gradient: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Ending {
    Flat,
    /// The potential has risen over twice the barrier.
    Wall,
    /// The path was given up where it still goes on.
    Endless,
    /// Where the path could not be followed, and why.
    Lost(String),
}

#[derive(Clone, Debug)]
pub(crate) struct Floor {
    pub places: Vec<Place>,
    pub ending: Ending,
}

impl Floor {
    /// The point at the distance `s` and the unit vector along the path there.
    pub fn at(&self, s: f64) -> (Vec<f64>, Vec<f64>) {
        let last = self.places.len() - 1;
        let next = self
            .places
            .partition_point(|place| place.s < s)
            .clamp(1, last);
        let (from, to) = (&self.places[next - 1], &self.places[next]);
        let share = ((s - from.s) / (to.s - from.s)).clamp(0.0, 1.0);
        let q = (from.q.iter().zip(&to.q)).map(|(a, b)| a + share * (b - a));
        let step = to.q.iter().zip(&from.q).map(|(b, a)| b - a);
        (q.collect(), normalized(step.collect()))
    }

    /// The same on a smooth curve through the places.
    pub fn smooth(&self, s: f64) -> (Vec<f64>, Vec<f64>) {
        let last = self.places.len() - 1;
        let next = (self.places.partition_point(|place| place.s < s)).clamp(1, last);
        let (from, to) = (&self.places[next - 1], &self.places[next]);
        let (width, t) = (
            to.s - from.s,
            ((s - from.s) / (to.s - from.s)).clamp(0.0, 1.0),
        );
        let (before, after) = (self.along(next - 1), self.along(next));
        let r = 1.0 - t;
        let (mut q, mut along) = (Vec::new(), Vec::new());
        for i in 0..from.q.len() {
            let (a, b) = (from.q[i], to.q[i]);
            let (u, v) = (width * before[i], width * after[i]);
            q.push(a + (b - a) * t * t * (3.0 - 2.0 * t) + u * t * r * r - v * t * t * r);
            along.push(6.0 * (b - a) * t * r + u * r * (1.0 - 3.0 * t) + v * t * (3.0 * t - 2.0));
        }
        (q, normalized(along))
    }

    /// Unit vector along the path at a place.
    fn along(&self, at: usize) -> Vec<f64> {
        let end = self.places.len() - 1;
        let (from, to) = (at.saturating_sub(1), (at + 1).min(end));
        let step = (self.places[to].q.iter())
            .zip(&self.places[from].q)
            .map(|(b, a)| b - a);
        normalized(step.collect())
    }
}

/// Height and width of the barrier in energy and mass-weighted length.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Size {
    pub barrier: f64,
    pub width: f64,
}

pub(super) fn walker<'a, P: Pes>(
    pes: &'a mut P,
    system: &'a ColdSystem<'_>,
    motion: ExternalMotion,
    size: Size,
) -> Walker<'a, P> {
    Walker {
        pes,
        masses: system.masses,
        root: system.masses.iter().map(|mass| mass.sqrt()).collect(),
        motion,
        frequencies: Vec::new(),
        scale: Scale {
            level: system.e_ts - size.barrier,
            quantum: size.barrier,
            width: size.width,
        },
    }
}

/// The floor from `start`, where an orbit turns, away from the saddle. Without an
/// orbit it starts at the saddle, along `mode`. `hessian` is that of the saddle.
/// Vectors and matrices are mass-weighted, `start` is not.
pub(crate) fn floor<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    hessian: &[f64],
    start: Option<&[f64]>,
    mode: &[f64],
    size: Size,
) -> Result<Floor, SiError> {
    let mut walker = walker(pes, system, motion, size);
    let weighted = |x: &[f64]| -> Vec<f64> {
        (x.iter().zip(system.masses))
            .map(|(x, mass)| x * mass.sqrt())
            .collect()
    };
    let saddle = weighted(system.x_ts);
    let from = start.map_or_else(|| saddle.clone(), weighted);
    let mut outward = match start {
        Some(_) => from.iter().zip(&saddle).map(|(a, b)| a - b).collect(),
        None => mode.to_vec(),
    };
    clear(&mut outward, &walker.rigid(&from)?);
    walker.floor(from, normalized(outward), hessian.to_vec())
}

/// The highest energy on the straight line between two places, without the ends.
pub(crate) fn between<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    ends: [&[f64]; 2],
    size: Size,
) -> Result<f64, SiError> {
    let mut walker = walker(pes, system, motion, size);
    let mut most = f64::NEG_INFINITY;
    for at in 1..=ON_LINE {
        let share = at as f64 / (ON_LINE + 1) as f64;
        let q: Vec<f64> = (ends[0].iter().zip(ends[1]))
            .map(|(a, b)| a + share * (b - a))
            .collect();
        most = most.max(walker.point(&q)?.0);
    }
    Ok(most)
}

/// Half the sum of the frequencies across the path, the frequencies and the Hessian.
pub(crate) fn across<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    q: &[f64],
    along: &[f64],
    size: Size,
) -> Result<(f64, Vec<f64>, Vec<f64>), SiError> {
    let mut walker = walker(pes, system, motion, size);
    let mut taken = walker.rigid(q)?;
    let mut own = along.to_vec();
    clear(&mut own, &taken);
    taken.push(normalized(own));
    let hessian = walker.hessian(q)?;
    let mut values = eigh(
        &without(&hessian, &taken[taken.len() - 1..], q.len()),
        q.len(),
    )?
    .0;
    // The directions that were taken out have the eigenvalue zero.
    values.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let found: Vec<f64> = (values[taken.len()..].iter())
        .map(|value| value.max(0.0).sqrt())
        .collect();
    Ok((0.5 * found.iter().sum::<f64>(), found, hessian))
}

/// The minimum next to `q` and its energy, from the Hessian of the saddle.
pub(crate) fn minimum<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    hessian: &[f64],
    q: Vec<f64>,
    size: Size,
    goal: Rest,
) -> Result<(Vec<f64>, f64), SiError> {
    let mut walker = walker(pes, system, motion, size);
    let found = walker.rest(q, Held::Nothing, hessian, goal)?;
    Ok((walker.cartesian(&found.q), found.energy))
}

/// Two species in bohr, and which atoms belong to one of them.
type Species = (Vec<f64>, Vec<bool>);

/// The two species at the end `q` of a path at the distance they have there, each
/// relaxed. `None` where they are not apart.
pub(crate) fn rest_apart<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    hessian: &[f64],
    q: Vec<f64>,
    size: Size,
    goal: Rest,
) -> Result<Option<Species>, SiError> {
    let mut walker = walker(pes, system, motion, size);
    let Some(pair) = walker.pair(&q)? else {
        return Ok(None);
    };
    let found = walker.rest(q, Held::Apart(&pair), hessian, goal)?;
    Ok(Some((walker.cartesian(&found.q), pair.first)))
}

/// What a relaxation holds.
#[derive(Clone, Copy)]
enum Held<'a> {
    Nothing,
    /// The position along this direction.
    Plane(&'a [f64]),
    /// The distance from this point. That follows a valley around a sharp bend, but
    /// only downhill: uphill the lowest point of a small sphere lies behind.
    Sphere(&'a [f64]),
    /// The distance of two species, and how each one is turned.
    Apart(&'a Pair),
}

struct Settled {
    q: Vec<f64>,
    energy: f64,
    gradient: Vec<f64>,
}

impl<P: Pes> Walker<'_, P> {
    fn floor(
        &mut self,
        from: Vec<f64>,
        mut outward: Vec<f64>,
        mut hessian: Vec<f64>,
    ) -> Result<Floor, SiError> {
        let size = self.size();
        let relaxed = (RELAXED * size.barrier, MOST_MOVES);
        let top = self.scale.level + size.barrier;
        let first = self.settle(
            from,
            Held::Plane(&outward),
            &mut hessian,
            None,
            0.3 * size.width,
            relaxed,
        )?;
        let mut places = vec![Place {
            s: 0.0,
            energy: first.energy,
            slope: 0.0,
            q: first.q,
            gradient: first.gradient,
        }];
        let mut step = STEP * size.width;
        let mut calm = 0;
        let ending = loop {
            if places.len() == MOST_PLACES {
                break Ending::Endless;
            }
            let here = &places[places.len() - 1];
            // A long bond inside a molecule looks the same, but does not get longer.
            let pair = (self.pair(&here.q)?).filter(|pair| dot(&pair.apart, &outward) > TURN);
            let direction = pair.as_ref().map_or(&outward, |pair: &Pair| &pair.apart);
            let ahead: Vec<f64> = (here.q.iter().zip(direction))
                .map(|(q, v)| q + step * v)
                .collect();
            let known = Some((&here.q[..], &here.gradient[..]));
            let falls = here.slope < 0.0 || places.len() == 1;
            let mut tried = Err(SiError::runtime("the valley turns too sharply"));
            for (held, turn) in [(Held::Plane(direction), TURN), (Held::Sphere(&here.q), 0.0)] {
                if matches!(held, Held::Sphere(_)) && (pair.is_some() || !falls) {
                    break;
                }
                let mut learned = hessian.clone();
                tried = self
                    .settle(
                        ahead.clone(),
                        held,
                        &mut learned,
                        known,
                        0.5 * step,
                        relaxed,
                    )
                    .and_then(|next| {
                        let mut change: Vec<f64> =
                            next.q.iter().zip(&here.q).map(|(a, b)| a - b).collect();
                        clear(&mut change, &self.rigid(&next.q)?);
                        let length = dot(&change, &change).sqrt();
                        let change = normalized(change);
                        if dot(&change, direction) < turn {
                            return Err(SiError::runtime("the valley turns too sharply"));
                        }
                        Ok((next, change, length, learned))
                    });
                if tried.is_ok() {
                    break;
                }
            }
            let (next, change, length, learned) = match tried {
                Ok(next) => next,
                Err(_) if step > 2.0 * SMALLEST_STEP * size.width => {
                    step *= 0.5;
                    continue;
                }
                Err(error) => break Ending::Lost(error.to_string()),
            };
            hessian = learned;
            outward = change;
            let place = Place {
                s: here.s + length,
                energy: next.energy,
                slope: dot(&next.gradient, &outward),
                q: next.q,
                gradient: next.gradient,
            };
            let reach = if pair.is_some() {
                self.span(&place.q)?
            } else {
                0.0
            };
            step = (1.4 * step).min((STEP * size.width).max(FARTHER * reach));
            let (energy, slope) = (place.energy, place.slope);
            places.push(place);
            if energy > top + size.barrier && slope > 0.0 {
                break Ending::Wall;
            }
            // A potential between species falls at least with the third power.
            let still = pair.is_some() && slope.abs() * reach / 3.0 < FLAT[0] * size.barrier;
            calm = if still { calm + 1 } else { 0 };
            if calm == 3 || is_level(&places, size) {
                break Ending::Flat;
            }
        };
        let mut floor = Floor { places, ending };
        for at in 1..floor.places.len() - 1 {
            floor.places[at].slope = dot(&floor.places[at].gradient, &floor.along(at));
        }
        if floor.places.len() > 1 {
            floor.places[0].slope = dot(&floor.places[0].gradient, &floor.along(0));
        }
        Ok(floor)
    }

    /// Mass-weighted distance of two species.
    fn span(&self, q: &[f64]) -> Result<f64, SiError> {
        let rotation = super::rotation_across(&self.cartesian(q), self.masses)?;
        Ok(if rotation > 0.0 {
            (0.5 / rotation).sqrt()
        } else {
            0.0
        })
    }

    fn rest(
        &mut self,
        q: Vec<f64>,
        held: Held<'_>,
        hessian: &[f64],
        goal: Rest,
    ) -> Result<Settled, SiError> {
        let reach = 0.3 * self.scale.width;
        let rough = [RELAXED * self.scale.quantum];
        let goals = match goal {
            Rest::Rough => &rough[..],
            Rest::Full => &IN_FULL,
        };
        let mut last = Err(SiError::runtime("not relaxed"));
        for goal in goals.iter().copied() {
            let mut hessian = hessian.to_vec();
            last = self.settle(q.clone(), held, &mut hessian, None, reach, (goal, 200));
            if last.is_ok() {
                break;
            }
        }
        last
    }

    fn size(&self) -> Size {
        Size {
            barrier: self.scale.quantum,
            width: self.scale.width,
        }
    }

    /// Relax `q` with `held`, or to a minimum where nothing is, in steps of
    /// `reach` at most. `known` is a point next to it with its gradient. It ends
    /// with less than `goal.0` to gain and gives up after `goal.1` steps.
    fn settle(
        &mut self,
        mut q: Vec<f64>,
        held: Held<'_>,
        hessian: &mut [f64],
        known: Option<(&[f64], &[f64])>,
        reach: f64,
        goal: (f64, usize),
    ) -> Result<Settled, SiError> {
        let (d, size) = (q.len(), self.size());
        let softest = SOFTEST * 2.0 * size.barrier / (size.width * size.width);
        let mut last = known.map(|(q, gradient)| (q.to_vec(), gradient.to_vec()));
        let from = |centre: &[f64], q: &[f64]| -> f64 {
            let square = |(q, c): (&f64, &f64)| (q - c).powi(2);
            q.iter().zip(centre).map(square).sum::<f64>().sqrt()
        };
        let radius = match held {
            Held::Sphere(centre) => from(centre, &q),
            _ => 0.0,
        };
        let mut lowest = f64::INFINITY;
        let mut best: Option<(Settled, f64)> = None;
        for _ in 0..goal.1 {
            let (energy, gradient) = self.point(&q)?;
            if let Some((before, slope)) = &last {
                learn(hessian, before, slope, &q, &gradient);
            }
            let mut taken = self.rigid(&q)?;
            let mut bent = 0.0;
            let along = match held {
                Held::Nothing => None,
                Held::Plane(direction) => Some(direction.to_vec()),
                Held::Apart(pair) => Some(pair.apart.clone()),
                Held::Sphere(centre) => Some(q.iter().zip(centre).map(|(q, c)| q - c).collect()),
            };
            if let Some(mut along) = along {
                clear(&mut along, &taken);
                let radius = dot(&along, &along).sqrt();
                let along = normalized(along);
                if matches!(held, Held::Sphere(_)) {
                    bent = -dot(&gradient, &along) / radius;
                }
                taken.push(along);
            }
            if let Held::Apart(pair) = held {
                let turns = self.turns(&q, pair, &taken);
                taken.extend(turns);
            }
            let mut pull = gradient.clone();
            clear(&mut pull, &taken);
            let (values, vectors) = eigh(&without(hessian, &taken, d), d)?;
            let (mut change, mut gain) = (vec![0.0; d], 0.0);
            for (k, value) in values.iter().enumerate() {
                let stiff = (value + bent).abs().max(softest);
                let part: f64 = (0..d).map(|i| vectors[i * d + k] * pull[i]).sum();
                gain += 0.5 * part * part / stiff;
                for (i, change) in change.iter_mut().enumerate() {
                    *change -= part / stiff * vectors[i * d + k];
                }
            }
            let deep = match held {
                Held::Nothing | Held::Apart(_) => 0.0,
                _ => (DEEP * (self.scale.level - energy)).max(0.0),
            };
            if gain < goal.0 + deep {
                return Ok(Settled {
                    q,
                    energy,
                    gradient,
                });
            }
            let length = dot(&change, &change).sqrt();
            // A step that went up was too long for what is known of the Hessian.
            let most = if energy > lowest { 0.3 * reach } else { reach };
            if energy < lowest {
                // With how far it lies below the lowest one before.
                let point = Settled {
                    q: q.clone(),
                    energy,
                    gradient: gradient.clone(),
                };
                best = Some((point, lowest - energy));
                lowest = energy;
            }
            let scale = (most / length).min(1.0);
            last = Some((q.clone(), gradient));
            for (q, change) in q.iter_mut().zip(&change) {
                *q += scale * change;
            }
            if let Held::Sphere(centre) = held {
                let back = radius / from(centre, &q);
                for (q, c) in q.iter_mut().zip(centre) {
                    *q = c + back * (*q - c);
                }
            }
        }
        match best {
            Some((point, fell)) if fell < RESTLESS * goal.0 => Ok(point),
            _ => Err(SiError::runtime("the modes across the path did not relax")),
        }
    }
}

/// The symmetric rank-one update with the forces at two points.
fn learn(hessian: &mut [f64], from: &[f64], before: &[f64], to: &[f64], after: &[f64]) {
    let d = from.len();
    let step: Vec<f64> = to.iter().zip(from).map(|(a, b)| a - b).collect();
    let image = apply(hessian, &step);
    let miss: Vec<f64> = (0..d).map(|i| after[i] - before[i] - image[i]).collect();
    let share = dot(&miss, &step);
    let sizes = (dot(&miss, &miss) * dot(&step, &step)).sqrt();
    if share.abs() > 1.0e-2 * sizes {
        for i in 0..d {
            for j in 0..d {
                hessian[i * d + j] += miss[i] * miss[j] / share;
            }
        }
    }
}

/// Whether the last places lie at one energy over some widths of the barrier.
fn is_level(places: &[Place], size: Size) -> bool {
    let last = &places[places.len() - 1];
    let near: Vec<&Place> = (places.iter().rev())
        .take_while(|place| (place.energy - last.energy).abs() < FLAT[1] * size.barrier)
        .collect();
    near.len() >= 4 && last.s - near[near.len() - 1].s >= LEVEL * size.width
}

#[cfg(test)]
mod tests;
