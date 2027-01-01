//! The path over a further hill that takes the least action.
//!
//! The floor of a valley is not the way that a particle tunnels: around a bend it
//! cuts the corner. This relaxes some points across the floor until
//! `2∫√(2(V + Z - E)) ds` is as small as it gets at one energy `E`. Every path is an
//! upper limit of that action, so the smallest one found is the best.
//!
//! The zero-point energy `Z` across comes from the Hessians on the floor. A path with
//! the curvature `κ` weakens the modes across it to `W - 3p²κκᵀ`, with `p` its
//! momentum, and [`Cut::action`] takes that off.

use super::floor::{walker, Floor, Size};
use super::{clear, dot, normalized, without, Walker};
use crate::error::SiError;
use crate::linalg::{eigh, ldl_logabs_inertia, solve};
use crate::pes::Pes;
use crate::spectral::{ExternalMotion, PI};
use crate::ColdSystem;

/// Intervals between the flanks, an even number. [`Cut::action`] compares with half as
/// many.
const PARTS: usize = 14;
/// Points of the integral over an interval.
const POINTS: usize = 30;
const MOST_STEPS: usize = 8;
/// Action in `ħ` that a step may still gain at the end, and where it goes back and forth.
const SETTLED: f64 = 0.03;
const RESTLESS: f64 = 0.3;
/// Least momentum for the stiffness of a point, as a part of the largest.
const SLOWEST: f64 = 0.15;
/// Part of what the curvature takes off the zero-point energy that is not certain. The
/// modes follow a bend with a delay, and then it is less or more by up to a third.
const DELAYED: f64 = 1.0 / 3.0;

/// The Hessians across the floor at three distances, mass-weighted.
pub(crate) type Three = [(f64, Vec<f64>); 3];

/// A path over a hill, relaxed at one energy.
#[derive(Clone, Debug)]
pub(crate) struct Cut {
    pub energy: f64,
    nodes: Vec<Node>,
    /// Lengths between them.
    lengths: Vec<f64>,
    /// Displacement of each node from the floor.
    off: Vec<Vec<f64>>,
    /// Action in `ħ` that the relaxation has left.
    left: f64,
    /// Why this may not be the shortest path.
    pub doubt: Option<&'static str>,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    /// Distance along the floor.
    s: f64,
    value: f64,
    slope: f64,
    /// Square of the curvature, and the frequency in its direction.
    curvature: f64,
    omega: f64,
}

struct Trial {
    q: Vec<Vec<f64>>,
    values: Vec<f64>,
    gradients: Vec<Vec<f64>>,
    momenta: Vec<f64>,
    /// From each node to the next one.
    steps: Vec<Vec<f64>>,
    lengths: Vec<f64>,
    action: f64,
}

impl Cut {
    /// Its action at `energy` and what is not certain of it. `across` is the zero-point
    /// energy at a distance along the floor.
    pub fn action(&self, across: impl Fn(f64) -> f64, energy: f64) -> [f64; 2] {
        let (fine, weaker) = self.integral(&across, energy, 1);
        let (coarse, _) = self.integral(&across, energy, 2);
        let unsure = self.left + (fine - coarse).abs() + DELAYED * weaker;
        [(fine - weaker).max(0.0), unsure]
    }

    /// The action, and what the curvature takes off it, from every `every`-th node.
    fn integral(&self, across: &impl Fn(f64) -> f64, energy: f64, every: usize) -> (f64, f64) {
        let (mut action, mut weaker) = (0.0, 0.0);
        let parts = self.lengths.len() / every;
        for i in 0..parts * POINTS {
            let (part, t) = (i / POINTS, ((i % POINTS) as f64 + 0.5) / POINTS as f64);
            let (from, r) = (part * every, 1.0 - t);
            let (a, b) = (&self.nodes[from], &self.nodes[from + every]);
            let length: f64 = self.lengths[from..from + every].iter().sum();
            let value = a.value * r * r * (1.0 + 2.0 * t)
                + b.value * t * t * (3.0 - 2.0 * t)
                + length * (a.slope * t * r * r - b.slope * t * t * r);
            let square = 2.0 * (value + across(r * a.s + t * b.s) - energy);
            if square <= 0.0 {
                continue;
            }
            let p = square.sqrt();
            let step = length / POINTS as f64;
            action += 2.0 * p * step;
            let omega = r * a.omega + t * b.omega;
            let bent = 3.0 * square * (r * a.curvature + t * b.curvature);
            let kept = (omega * omega - bent).max(0.0).sqrt();
            weaker += (omega - kept) / p * step;
        }
        (action, weaker)
    }

    /// Displacement from the floor at the distance `s` along it.
    fn off(&self, s: f64) -> Vec<f64> {
        let last = self.nodes.len() - 1;
        if s < self.nodes[0].s || s > self.nodes[last].s {
            return vec![0.0; self.off[0].len()];
        }
        let next = (self.nodes.partition_point(|node| node.s < s)).max(1);
        let (a, b) = (self.nodes[next - 1].s, self.nodes[next].s);
        let share = (s - a) / (b - a);
        (self.off[next - 1].iter().zip(&self.off[next]))
            .map(|(a, b)| a + share * (b - a))
            .collect()
    }
}

/// The path over a hill between the distances `flanks` on the floor with the least
/// action at `energy`. It starts from the floor or from the path `near` at another
/// energy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cut<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    size: Size,
    floor: &Floor,
    flanks: [f64; 2],
    across: impl Fn(f64) -> f64,
    hessians: &Three,
    energy: f64,
    near: Option<&Cut>,
) -> Result<Cut, SiError> {
    let mut walker = walker(pes, system, motion, size);
    let [from, to] = flanks;
    let at: Vec<f64> = (0..=PARTS)
        // Dense at the ends, where the momentum starts as a square root.
        .map(|k| {
            from + (to - from)
                * 0.5
                * (1.0 - rgsafemath_core::cos_certified(PI * k as f64 / PARTS as f64))
        })
        .collect();
    let mut start = Vec::new();
    // What a point may not move along: the floor and the motions as a whole.
    let mut held = Vec::new();
    for s in at.iter().copied() {
        let (q, along) = floor.smooth(s);
        let mut taken = walker.rigid(&q)?;
        let mut along = along;
        clear(&mut along, &taken);
        taken.push(normalized(along));
        start.push(q);
        held.push(taken);
    }
    let zero: Vec<f64> = at.iter().map(|s| across(*s)).collect();
    let mut q = start.clone();
    if let Some(near) = near {
        for (k, q) in q.iter_mut().enumerate() {
            let mut off = near.off(at[k]);
            clear(&mut off, &held[k]);
            q.iter_mut().zip(&off).for_each(|(q, off)| *q += off);
        }
    }
    let relax = Relax {
        held: &held,
        zero: &zero,
        hessians: at.iter().map(|s| hessian_at(hessians, *s)).collect(),
        energy,
    };
    let mut now = relax.trial(&mut walker, q)?;
    let (mut left, mut doubt) = (f64::INFINITY, None);
    let mut best: Option<Trial> = None;
    for step in 0..=MOST_STEPS {
        let (change, gain) = relax.newton(&now)?;
        if best.as_ref().is_none_or(|best| now.action <= best.action) {
            left = gain;
        }
        if gain < SETTLED || step == MOST_STEPS {
            left = left.min(gain);
            break;
        }
        let mut share = 1.0;
        let next = loop {
            let q = (now.q.iter().zip(&change))
                .map(|(q, change)| q.iter().zip(change).map(|(q, c)| q + share * c).collect())
                .collect();
            let next = relax.trial(&mut walker, q)?;
            if next.action < now.action + 0.01 || share < 0.1 {
                break next;
            }
            share *= 0.4;
        };
        let before = std::mem::replace(&mut now, next);
        if best.as_ref().is_none_or(|best| before.action < best.action) {
            best = Some(before);
        }
    }
    let last = match best {
        Some(best) if best.action < now.action => {
            left += now.action - best.action;
            best
        }
        _ => now,
    };
    if left > RESTLESS {
        doubt = Some("its path did not settle");
    }
    let mut found = relax.finish(&last, &at, &start)?;
    if doubt.is_none() && relax.splits(&last)? {
        doubt = Some("two paths beside each other are shorter than the one between them");
    }
    found.left = left;
    found.doubt = doubt;
    Ok(found)
}

fn hessian_at(three: &Three, s: f64) -> Vec<f64> {
    let part = usize::from(s > three[1].0);
    let ((a, from), (b, to)) = (&three[part], &three[part + 1]);
    let share = ((s - a) / (b - a)).clamp(0.0, 1.0);
    (from.iter().zip(to))
        .map(|(a, b)| a + share * (b - a))
        .collect()
}

struct Relax<'a> {
    held: &'a [Vec<Vec<f64>>],
    zero: &'a [f64],
    hessians: Vec<Vec<f64>>,
    energy: f64,
}

impl Relax<'_> {
    fn trial<P: Pes>(
        &self,
        walker: &mut Walker<'_, P>,
        q: Vec<Vec<f64>>,
    ) -> Result<Trial, SiError> {
        let (mut values, mut gradients) = (Vec::new(), Vec::new());
        for q in &q {
            let (value, gradient) = walker.point(q)?;
            values.push(value);
            gradients.push(gradient);
        }
        let momenta: Vec<f64> = (values.iter().zip(self.zero))
            .map(|(value, zero)| (2.0 * (value + zero - self.energy)).max(0.0).sqrt())
            .collect();
        let (mut steps, mut lengths, mut action) = (Vec::new(), Vec::new(), 0.0);
        for (k, pair) in q.windows(2).enumerate() {
            let mut step: Vec<f64> = pair[1].iter().zip(&pair[0]).map(|(b, a)| b - a).collect();
            let rigid = self.held[k].len() - 1;
            clear(&mut step, &self.held[k][..rigid]);
            let length = dot(&step, &step).sqrt();
            action += (momenta[k] + momenta[k + 1]) * length;
            steps.push(step);
            lengths.push(length);
        }
        Ok(Trial {
            q,
            values,
            gradients,
            momenta,
            steps,
            lengths,
            action,
        })
    }

    /// Half the length of the path that belongs to a node, twice, over its momentum.
    fn weight(&self, trial: &Trial, k: usize) -> f64 {
        let most = trial.momenta.iter().copied().fold(0.0, f64::max);
        let around: f64 = (trial.lengths.iter().skip(k.saturating_sub(1)))
            .take(if k == 0 { 1 } else { 2 })
            .sum();
        around / trial.momenta[k].max(SLOWEST * most)
    }

    /// The matrix of second derivatives of the action with the curvatures `modes` across.
    fn second(
        &self,
        trial: &Trial,
        modes: impl Fn(usize) -> Result<Vec<f64>, SiError>,
    ) -> Result<Vec<f64>, SiError> {
        let (n, d) = (trial.q.len(), trial.q[0].len());
        let size = n * d;
        let mut out = vec![0.0; size * size];
        let tension: Vec<f64> = (0..n - 1)
            .map(|k| (trial.momenta[k] + trial.momenta[k + 1]) / trial.lengths[k])
            .collect();
        let stiffest = tension.iter().copied().fold(0.0, f64::max);
        let free = |k: usize| {
            let mut free = vec![0.0; d * d];
            (0..d).for_each(|i| free[i * d + i] = 1.0);
            without(&free, &self.held[k], d)
        };
        for k in 0..n {
            let pull =
                tension.get(k).copied().unwrap_or(0.0) + if k > 0 { tension[k - 1] } else { 0.0 };
            // A point where nothing moves yet stays where it is.
            let pull = pull.max(1.0e-3 * stiffest);
            let (weight, modes) = (self.weight(trial, k), modes(k)?);
            for i in 0..d {
                // The held directions stay out of the way with the same stiffness.
                out[(k * d + i) * size + k * d + i] = pull;
                for j in 0..d {
                    out[(k * d + i) * size + k * d + j] += weight * modes[i * d + j];
                }
            }
            if k + 1 < n {
                let (here, next) = (free(k), free(k + 1));
                for i in 0..d {
                    for j in 0..d {
                        let both: f64 = (0..d).map(|l| here[i * d + l] * next[l * d + j]).sum();
                        let value = -tension[k] * both;
                        out[(k * d + i) * size + (k + 1) * d + j] = value;
                        out[((k + 1) * d + j) * size + k * d + i] = value;
                    }
                }
            }
        }
        Ok(out)
    }

    /// The next displacement and what it should gain.
    fn newton(&self, trial: &Trial) -> Result<(Vec<Vec<f64>>, f64), SiError> {
        let (n, d) = (trial.q.len(), trial.q[0].len());
        let mut pull = vec![vec![0.0; d]; n];
        for k in 0..n - 1 {
            let tension = (trial.momenta[k] + trial.momenta[k + 1]) / trial.lengths[k];
            for i in 0..d {
                pull[k][i] += tension * trial.steps[k][i];
                pull[k + 1][i] -= tension * trial.steps[k][i];
            }
        }
        for (k, pull) in pull.iter_mut().enumerate() {
            if trial.momenta[k] > 0.0 {
                let weight = self.weight(trial, k);
                (pull.iter_mut().zip(&trial.gradients[k]))
                    .for_each(|(pull, gradient)| *pull -= weight * gradient);
            }
            clear(pull, &self.held[k]);
        }
        let stiff = |k: usize| -> Result<Vec<f64>, SiError> {
            let (values, vectors) = eigh(&without(&self.hessians[k], &self.held[k], d), d)?;
            let mut out = vec![0.0; d * d];
            for (m, value) in values.iter().enumerate() {
                for i in 0..d {
                    let part = value.abs() * vectors[i * d + m];
                    for j in 0..d {
                        out[i * d + j] += part * vectors[j * d + m];
                    }
                }
            }
            Ok(out)
        };
        let pull = pull.concat();
        let change = solve(&self.second(trial, stiff)?, n * d, &pull)?;
        let gain = 0.5 * dot(&change, &pull);
        Ok((change.chunks_exact(d).map(<[f64]>::to_vec).collect(), gain))
    }

    /// Unit vector along the path at a node, that of the circle through it and the two
    /// nodes beside it.
    fn along(trial: &Trial, k: usize) -> Vec<f64> {
        let last = trial.steps.len() - 1;
        let unit = |k: usize| normalized(trial.steps[k].clone());
        if k > 0 && k <= last {
            let [near, far] = [k - 1, k].map(|k| 1.0 / trial.lengths[k]);
            let both = unit(k - 1).into_iter().zip(unit(k));
            return normalized(both.map(|(a, b)| near * a + far * b).collect());
        }
        let (first, next) = if k == 0 {
            (unit(0), Self::along(trial, 1))
        } else {
            (unit(last), Self::along(trial, last))
        };
        let twice = 2.0 * dot(&first, &next);
        (first.iter().zip(&next))
            .map(|(first, next)| twice * first - next)
            .collect()
    }

    fn finish(&self, trial: &Trial, at: &[f64], start: &[Vec<f64>]) -> Result<Cut, SiError> {
        let (n, d) = (trial.q.len(), trial.q[0].len());
        let along: Vec<Vec<f64>> = (0..n).map(|k| Self::along(trial, k)).collect();
        let mut nodes = Vec::new();
        for k in 0..n {
            let mut node = Node {
                s: at[k],
                value: trial.values[k],
                slope: dot(&trial.gradients[k], &along[k]),
                curvature: 0.0,
                omega: 0.0,
            };
            if k > 0 && k + 1 < n {
                let bend = bend(trial, k);
                node.curvature = dot(&bend, &bend);
                let modes = without(&self.hessians[k], &[along[k].clone()], d);
                let (values, vectors) = eigh(&modes, d)?;
                let parts: Vec<f64> = (0..d)
                    .map(|m| {
                        (0..d)
                            .map(|i| vectors[i * d + m] * bend[i])
                            .sum::<f64>()
                            .powi(2)
                    })
                    .collect();
                // The mean in the first order of the curvature.
                let least = 1.0e-3 * values.iter().copied().fold(0.0, f64::max);
                let inverse: f64 = (values.iter().zip(&parts))
                    .map(|(value, part)| part / value.max(least).sqrt())
                    .sum();
                node.omega = if inverse > 0.0 {
                    node.curvature / inverse
                } else {
                    0.0
                };
            }
            nodes.push(node);
        }
        // Next to its ends the action hardly depends on the path, and its curvature there
        // is noise.
        for at in 0..3 {
            for (at, from) in [(at, 3), (n - 1 - at, n - 4)] {
                (nodes[at].curvature, nodes[at].omega) = (nodes[from].curvature, nodes[from].omega);
            }
        }
        let lengths = (trial.lengths.iter().enumerate())
            .map(|(k, length)| {
                let half = 0.5
                    * rgsafemath_core::acos_certified(
                        dot(&along[k], &along[k + 1]).clamp(-1.0, 1.0),
                    );
                length
                    * if half > 1.0e-6 {
                        half / rgsafemath_core::sin_certified(half)
                    } else {
                        1.0
                    }
            })
            .collect();
        let off = (trial.q.iter().zip(start))
            .map(|(q, start)| q.iter().zip(start).map(|(q, s)| q - s).collect())
            .collect();
        Ok(Cut {
            energy: self.energy,
            nodes,
            lengths,
            off,
            left: 0.0,
            doubt: None,
        })
    }

    /// Whether the path is no minimum, so that a shorter one runs on either side.
    fn splits(&self, trial: &Trial) -> Result<bool, SiError> {
        let (n, d) = (trial.q.len(), trial.q[0].len());
        let modes = |k: usize| -> Result<Vec<f64>, SiError> {
            let mut out = without(&self.hessians[k], &self.held[k], d);
            if k > 0 && k + 1 < n {
                let mut bend = bend(trial, k);
                clear(&mut bend, &self.held[k]);
                let most = 3.0 * trial.momenta[k].powi(2);
                for i in 0..d {
                    for j in 0..d {
                        out[i * d + j] -= most * bend[i] * bend[j];
                    }
                }
            }
            Ok(out)
        };
        Ok(ldl_logabs_inertia(&self.second(trial, modes)?, n * d, 0.0)?.1 > 0)
    }
}

/// The curvature of the path at an inner node, as a vector across it.
fn bend(trial: &Trial, k: usize) -> Vec<f64> {
    let (a, b) = (trial.lengths[k - 1], trial.lengths[k]);
    let mut bend: Vec<f64> = (trial.steps[k - 1].iter().zip(&trial.steps[k]))
        .map(|(before, after)| 2.0 * (after / b - before / a) / (a + b))
        .collect();
    clear(&mut bend, &[Relax::along(trial, k)]);
    bend
}

#[cfg(test)]
mod tests;
