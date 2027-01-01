//! The correlation function of the real surfaces from paths of quadratic ones.
//!
//! Walkers start as paths of the quadratic surfaces and are brought to the real ones in steps.
//! In each step they get weights, are drawn again by them and move. The mean of the weights is
//! the ratio of the two correlation functions (annealed importance sampling with resampling;
//! Neal, doi:10.1023/A:1008923215028, and Del Moral, Doucet and Jasra,
//! doi:10.1111/j.1467-9868.2006.00553.x). Each group of walkers does this alone, so the
//! groups together show the statistical error.

use std::f64::consts::PI;

use faer::c64;
use rayon::prelude::*;

use super::quadratic::{Coordinate, Frame, Surfaces};
use super::ring::{Paths, Shape};
use crate::golden_workflow::noise::Signs;

/// Smallest effective share of the walkers after one step.
const EFFECTIVE: f64 = 0.6;
/// Most steps from the quadratic to the real surfaces.
const MOST_STEPS: usize = 60;
/// First sizes of the three kinds of moves, and the acceptance that they are brought to.
const SIZES: [f64; 3] = [0.6, 0.8, 0.8];
const ACCEPTED: f64 = 0.35;
/// Paths that are computed together.
const TOGETHER: usize = 64;
/// Logarithm of the weight of a path that does not count.
const NOTHING: f64 = -1e6;
/// How sharply a path belongs to the nearest of several structures.
const SHARP: f64 = 6.0;

/// Which part of a path belongs to one of several structures, by where it is at two beads. The
/// parts of all structures add up to one.
#[derive(Clone, Debug)]
pub(super) struct Share {
    places: Vec<Vec<f64>>,
    scale: f64,
    which: usize,
}

/// Length in bohr that brings the volume between four atoms to the unit of a square.
const OVER_VOLUME: f64 = 1.0;

/// Squares of the distances between the atoms, and for four atoms the volume between them, which
/// has the other sign in the mirror image.
fn squares<T: Coordinate>(place: &[T]) -> Vec<T> {
    let atoms = place.len() / 3;
    let mut out = Vec::with_capacity(atoms * (atoms - 1) / 2);
    for i in 0..atoms {
        for j in i + 1..atoms {
            let apart = [0, 1, 2].map(|k| place[3 * i + k] + place[3 * j + k].times(-1.0));
            let [x, y, z] = apart.map(|part| part * part);
            out.push(x + y + z);
        }
    }
    if atoms == 4 {
        let [a, b, c] =
            [1, 2, 3].map(|i| [0, 1, 2].map(|k| place[3 * i + k] + place[k].times(-1.0)));
        let minor = |i: usize, j: usize| b[i] * c[j] + (b[j] * c[i]).times(-1.0);
        let volume = a[0] * minor(1, 2) + a[1] * minor(2, 0) + a[2] * minor(0, 1);
        out.push(volume.times(1.0 / OVER_VOLUME));
    }
    out
}

impl Share {
    /// One share for each of `structures`, places of atoms in bohr. Paths next to one of `others`
    /// belong to none of them. None for a single structure without others.
    pub fn of(structures: &[Vec<f64>], others: &[Vec<f64>]) -> Vec<Option<Self>> {
        if structures.len() + others.len() < 2 {
            return vec![None; structures.len()];
        }
        let places: Vec<Vec<f64>> = structures
            .iter()
            .chain(others)
            .map(|place| squares(place))
            .collect();
        let mut nearest = f64::INFINITY;
        for (k, a) in places.iter().enumerate() {
            for b in &places[..k] {
                let apart = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
                nearest = nearest.min(apart);
            }
        }
        (0..structures.len())
            .map(|which| {
                Some(Self {
                    places: places.clone(),
                    scale: SHARP / nearest,
                    which,
                })
            })
            .collect()
    }

    fn at<T: Coordinate>(&self, place: &[T]) -> c64 {
        let here = squares(place);
        let near: Vec<c64> = self
            .places
            .iter()
            .map(|there| {
                let apart = here.iter().zip(there).map(|(a, b)| {
                    let apart = a.complex() - c64::new(*b, 0.0);
                    apart * apart
                });
                apart.fold(c64::new(0.0, 0.0), |sum, part| sum - part * self.scale)
            })
            .collect();
        let own = near[self.which];
        let top = near.iter().map(|near| near.re).fold(f64::MIN, f64::max);
        let all = near
            .iter()
            .fold(c64::new(0.0, 0.0), |sum, near| sum + (*near - top).exp());
        (own - top).exp() / all
    }
}

/// Real surfaces, and the quadratic ones from which the paths come.
pub(super) struct Sampler<'a, S> {
    pub surfaces: &'a S,
    pub frame: &'a Frame,
    pub shape: &'a Shape,
    pub share: Option<&'a Share>,
}

/// Number and kind of the walkers.
#[derive(Clone, Copy, Debug)]
pub(super) struct Walkers {
    pub groups: usize,
    /// Walkers of each group.
    pub size: usize,
    /// Rounds of moves after each step.
    pub moves: usize,
    /// More of them on the real surfaces. The walkers then have the weights of these.
    pub last: usize,
}

/// One group of walkers on the real surfaces.
pub(super) struct Group {
    /// Logarithm of the correlation function over that of the quadratic surfaces. Not a number
    /// where the walkers never came to the real surfaces.
    pub log: c64,
    /// Numbers of the walkers.
    pub numbers: Vec<f64>,
    /// Minus the logarithms of the weights on the quadratic surfaces.
    pub first: Vec<f64>,
}

impl<S: Surfaces> Sampler<'_, S> {
    /// Logarithm of the weight on the real surfaces over that on the quadratic ones.
    pub fn log_weights<T: Coordinate>(&self, paths: &Paths<T>, numbers: &[f64]) -> Vec<c64> {
        let chunks = numbers.chunks(TOGETHER * paths.numbers());
        chunks
            .flat_map(|numbers| self.log_weights_of(paths, numbers))
            .collect()
    }

    fn log_weights_of<T: Coordinate>(&self, paths: &Paths<T>, numbers: &[f64]) -> Vec<c64> {
        let d = paths.dimension;
        let points = paths.of(numbers);
        let walkers = points.ncols();
        let [reactant, product] = paths.beads;
        let zero = c64::new(0.0, 0.0);
        let mut out = paths.rest(numbers).unwrap_or_else(|| vec![zero; walkers]);
        let columns: Vec<&[T]> = (0..walkers)
            .map(|k| {
                points
                    .col(k)
                    .try_as_col_major()
                    .expect("whole columns")
                    .as_slice()
            })
            .collect();

        for (state, weights) in paths.weights.iter().enumerate() {
            if weights.is_empty() {
                continue;
            }
            let first = if state == 0 { 0 } else { reactant };
            let mut beads = Vec::with_capacity(walkers * weights.len() * d);
            for path in &columns {
                let closed = path.iter().chain(&path[..d]).copied();
                beads.extend(closed.skip(first * d).take(weights.len() * d));
            }
            let energies = self.frame.energies(self.surfaces, state, &beads);
            let quadratic = &self.shape.states[state];
            let of_walker = energies
                .chunks_exact(weights.len())
                .zip(beads.chunks_exact(weights.len() * d));
            for (out, (energies, beads)) in out.iter_mut().zip(of_walker) {
                for ((energy, bead), weight) in
                    energies.iter().zip(beads.chunks_exact(d)).zip(weights)
                {
                    let more = *energy + quadratic.value(bead).times(-1.0);
                    *out -= (more * *weight).complex();
                }
            }
        }

        let hops = |bead: usize| -> Vec<T> {
            let at = columns.iter().flat_map(|path| &path[bead * d..][..d]);
            self.frame.places(&at.copied().collect::<Vec<T>>())
        };
        let beads = if product > 0 {
            [0, reactant]
        } else {
            [0, reactant / 2]
        };
        if product > 0 {
            for bead in beads {
                let Some(couplings) = T::couplings(self.surfaces, &hops(bead)) else {
                    break;
                };
                for (out, coupling) in out.iter_mut().zip(couplings) {
                    *out += coupling.complex().ln();
                }
            }
        }
        if let Some(share) = self.share {
            let [a, b] = beads.map(hops);
            let place = a.len() / walkers;
            let both = a.chunks_exact(place).zip(b.chunks_exact(place));
            for (out, (a, b)) in out.iter_mut().zip(both) {
                *out += ((share.at(a) + share.at(b)) * 0.5).ln();
            }
        }

        if let Some(turns) = &self.shape.turns {
            let part = 1.0 / (reactant + product) as f64;
            for (out, path) in out.iter_mut().zip(&columns) {
                let mut mean = vec![T::from_real(0.0); d];
                for bead in path.chunks_exact(d) {
                    for (mean, x) in mean.iter_mut().zip(bead) {
                        *mean += x.times(part);
                    }
                }
                let volume = turns.volume_at(&mean);
                *out += if volume.re > 0.0 {
                    volume.ln()
                } else {
                    c64::new(NOTHING, 0.0)
                };
            }
        }
        for out in &mut out {
            if !(out.re.is_finite() && out.im.is_finite()) {
                *out = c64::new(NOTHING, 0.0);
            }
        }
        out
    }

    /// Brings groups of walkers to the real surfaces. The same `seed` gives the same numbers.
    pub fn anneal<T: Coordinate>(
        &self,
        paths: &Paths<T>,
        walkers: Walkers,
        seed: u64,
    ) -> Vec<Group> {
        let groups = (0..walkers.groups as u64).into_par_iter();
        groups
            .map(|group| self.group(paths, walkers, seeded(&[seed, group])))
            .collect()
    }

    fn group<T: Coordinate>(&self, paths: &Paths<T>, walkers: Walkers, mut signs: Signs) -> Group {
        let (size, length) = (walkers.size, paths.numbers());
        let mut numbers: Vec<f64> = (0..size * length).map(|_| signs.normal()).collect();
        let mut logs = self.log_weights(paths, &numbers);
        let first = logs.iter().map(|log| -log.re).collect();
        let mut sizes = SIZES;
        let mut log = 0.0;
        let mut done = 0.0;
        for _ in 0..MOST_STEPS {
            let step = next_step(&logs, 1.0 - done);
            done += step;
            let whole = done >= 1.0 && walkers.last == 0;
            let top = logs.iter().map(|log| log.re).fold(f64::MIN, f64::max);
            let weights: Vec<f64> = logs
                .iter()
                .map(|log| (step * (log.re - top)).exp())
                .collect();
            let sum: f64 = weights.iter().sum();
            log += step * top;
            if whole {
                // The last step has its weights, so the walkers need not move again.
                let mean = mean_phase(&logs, &weights, size as f64);
                let chosen = draw(&weights, sum, &mut signs);
                return Group {
                    log: mean.ln() + log,
                    numbers: rows(&numbers, length, &chosen),
                    first,
                };
            }
            log += (sum / size as f64).ln();
            let chosen = draw(&weights, sum, &mut signs);
            numbers = rows(&numbers, length, &chosen);
            logs = chosen.iter().map(|k| logs[*k]).collect();
            let rounds = walkers.moves + if done >= 1.0 { walkers.last } else { 0 };
            for _ in 0..rounds {
                for (kind, size) in sizes.iter_mut().enumerate() {
                    self.step(paths, kind, size, done, &mut numbers, &mut logs, &mut signs);
                }
            }
            if done >= 1.0 {
                let mean = mean_phase(&logs, &vec![1.0; size], size as f64);
                return Group {
                    log: mean.ln() + log,
                    numbers,
                    first,
                };
            }
        }
        Group {
            log: c64::new(f64::NAN, 0.0),
            numbers,
            first,
        }
    }

    /// One Metropolis move of each walker: of the whole path, of a stretch of it or of its
    /// mean. Each of them leaves the paths of the quadratic surfaces as they are.
    #[allow(clippy::too_many_arguments)]
    fn step<T: Coordinate>(
        &self,
        paths: &Paths<T>,
        kind: usize,
        size: &mut f64,
        share: f64,
        numbers: &mut [f64],
        logs: &mut [c64],
        signs: &mut Signs,
    ) {
        let (length, d) = (paths.numbers(), paths.dimension);
        let beads = length / d;
        let mut moved = numbers.to_vec();
        for walker in moved.chunks_exact_mut(length) {
            let part = (*size * (signs.share() * 1.55 - 1.2).exp()).min(1.0);
            let rest = (1.0 - part * part).sqrt();
            match kind {
                0 => {
                    for number in walker {
                        *number = rest * *number + part * signs.normal();
                    }
                }
                1 => {
                    let count = beads as f64 * (0.05 + 0.55 * signs.share());
                    let first = (signs.share() * beads as f64) as usize;
                    for bead in 0..(count.ceil() as usize).clamp(1, beads) {
                        let bead = (first + bead) % beads;
                        for number in &mut walker[bead * d..][..d] {
                            *number = rest * *number + part * signs.normal();
                        }
                    }
                }
                _ => {
                    for k in 0..d {
                        let numbers = walker.iter().skip(k).step_by(d);
                        let mean = numbers.sum::<f64>() / beads as f64;
                        let new = signs.normal() / (beads as f64).sqrt();
                        let change = (rest - 1.0) * mean + part * new;
                        for number in walker.iter_mut().skip(k).step_by(d) {
                            *number += change;
                        }
                    }
                }
            }
        }
        let new = self.log_weights(paths, &moved);
        let mut accepted = 0;
        for (k, new) in new.into_iter().enumerate() {
            if signs.share().ln() < share * (new.re - logs[k].re) {
                numbers[k * length..][..length].copy_from_slice(&moved[k * length..][..length]);
                logs[k] = new;
                accepted += 1;
            }
        }
        let accepted = f64::from(accepted) / logs.len() as f64;
        *size = (*size * ((accepted - ACCEPTED) * 0.8).exp()).clamp(0.02, 1.0);
    }
}

/// Random numbers that belong to these numbers alone.
pub(super) fn seeded(parts: &[u64]) -> Signs {
    let seed = parts.iter().fold(0_u64, |seed, part| {
        Signs::new(seed ^ part.wrapping_add(1).wrapping_mul(0xd6e8_feb8_6659_fd93)).bits()
    });
    Signs::new(seed)
}

/// The largest step, up to `most`, after which enough walkers still count.
fn next_step(logs: &[c64], most: f64) -> f64 {
    let top = logs.iter().map(|log| log.re).fold(f64::MIN, f64::max);
    let enough = |step: f64| {
        let (mut sum, mut squares) = (0.0, 0.0);
        for log in logs {
            let weight = (step * (log.re - top)).exp();
            sum += weight;
            squares += weight * weight;
        }
        sum * sum / squares >= EFFECTIVE * logs.len() as f64
    };
    if enough(most) {
        return most;
    }
    let (mut low, mut high) = (0.0, most);
    for _ in 0..40 {
        let middle = 0.5 * (low + high);
        if enough(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    f64::max(low, 1e-9)
}

/// Sum of the weights with the phases, over `count`.
fn mean_phase(logs: &[c64], weights: &[f64], count: f64) -> c64 {
    let sum = logs.iter().zip(weights).map(|(log, weight)| {
        let (sin, cos) = (log.im % (2.0 * PI)).sin_cos();
        c64::new(weight * cos, weight * sin)
    });
    sum.fold(c64::new(0.0, 0.0), |sum, part| sum + part) / count
}

/// Draws as many walkers as there are, each as often as its weight says.
fn draw(weights: &[f64], sum: f64, signs: &mut Signs) -> Vec<usize> {
    let count = weights.len();
    let shift = signs.share();
    let mut out = Vec::with_capacity(count);
    let (mut at, mut reached) = (0, weights[0]);
    for k in 0..count {
        let goal = (k as f64 + shift) / count as f64 * sum;
        while reached < goal && at + 1 < count {
            at += 1;
            reached += weights[at];
        }
        out.push(at);
    }
    out
}

fn rows(numbers: &[f64], length: usize, chosen: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(numbers.len());
    for k in chosen {
        out.extend_from_slice(&numbers[k * length..][..length]);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::super::quadratic::Quadratic;
    use super::super::ring::tests::{pair, UNSTABLE};
    use super::*;

    impl Surfaces for Shape {
        fn energies(&self, state: usize, places: &[f64]) -> Vec<f64> {
            let points = places.chunks_exact(self.dimension());
            points
                .map(|point| self.states[state].value(point))
                .collect()
        }

        fn complex_energies(&self, state: usize, places: &[c64]) -> Vec<c64> {
            let points = places.chunks_exact(self.dimension());
            points
                .map(|point| self.states[state].value(point))
                .collect()
        }

        fn couplings(&self, _: &[f64]) -> Option<Vec<f64>> {
            None
        }

        fn complex_couplings(&self, _: &[c64]) -> Option<Vec<c64>> {
            None
        }
    }

    /// A bent frame of four atoms and its mirror image have the same distances.
    #[test]
    fn a_path_belongs_to_one_of_two_mirror_images() {
        let place = |height: f64| {
            let base = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0];
            [&base[..], &[-1.0, -1.0, height]].concat()
        };
        let [above, below] = [1.0, -1.0].map(place);
        let alone = Share::of(from_ref(&above), &[]);
        assert!(alone[0].is_none());
        let shares = Share::of(from_ref(&above), from_ref(&below));
        let [Some(own)] = &shares[..] else {
            panic!("one share for one structure");
        };
        assert!(own.at(&above).re > 0.99);
        assert!(own.at(&below).re < 0.01);
        assert!((own.at(&place(0.0)).re - 0.5).abs() < 1e-12);
    }

    /// Paths of another pair, brought to a pair with a known correlation function.
    #[test]
    fn paths_of_one_pair_have_the_function_of_another() {
        let real = pair(2.0, UNSTABLE, 4.0);
        let mut other = pair(2.0, [0.1, 0.0, 0.0, 0.5], 4.0);
        other.states[0] = other.states[0]
            .towards(
                &Quadratic::new(2.8, faer::Col::zeros(2), faer::Mat::zeros(2, 2)).unwrap(),
                0.1,
            )
            .unwrap();
        let frame = Frame::of_coordinates(&[1.0, 1.0]);
        let (start, width) = other.smallest(1.2).unwrap();
        let beads = [20, 16];
        let paths = other.paths(beads, start).unwrap().unwrap();
        let sampler = Sampler {
            surfaces: &real,
            frame: &frame,
            shape: &other,
            share: None,
        };
        let walkers = Walkers {
            groups: 8,
            size: 2000,
            moves: 4,
            last: 0,
        };
        let mut meaning = paths.meaning();
        for (node, allowed) in [(0.0, 0.02), (1.0, 0.05)] {
            let time = c64::new(start, node / width);
            let groups = if node == 0.0 {
                sampler.anneal(&paths, walkers, 3)
            } else {
                let (paths, next) = other.complex_paths(&paths, time, node, &meaning).unwrap();
                meaning = next;
                sampler.anneal(&paths, walkers, 3)
            };
            let mean = groups
                .iter()
                .fold(c64::new(0.0, 0.0), |sum, group| sum + group.log)
                / 8.0;
            let of = |shape: &Shape| {
                let log = shape.along(start, 1.0, node / width, 2)[1];
                log + shape.log_start(start).unwrap()
            };
            let exact = of(&real) - of(&other);
            let apart = mean - exact;
            assert!(apart.norm() < allowed, "{node}: {mean} and {exact}");
        }
    }
}
