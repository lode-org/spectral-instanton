//! What a further hill behind the well beside the barrier takes off the rate.
//!
//! The rate of an orbit is the one into the well. From there the system leaves
//! over the next hill or comes back. Averaged over the levels that the well traps,
//! barriers in a row pass `N = 1/(1 + e^{W₁} + e^{W₂} + …)` at an energy, with the
//! action `W` of each. The loss is `-ln` of the thermal mean of `N` over that of
//! `1/(1 + e^{W₁})`.
//!
//! `W₁` comes from one orbit: its action gap `F(ρ) = A(ρ-1)²/ρ + (h - A'/A)(ρ-1)`
//! with the modes across, `ln A` linear in `1/ρ`. The energy below the saddle is
//! `D = F'/β_c`, and `W₁ = βD - F`. The hill has `W = 2∫√(2(U - E)) ds` on the floor
//! of the valley, `U` with the zero-point energy across. Above either top the
//! action goes on as that of the parabola.

use super::OwnOrbit;
use crate::error::SiError;
use crate::spectral::PI;

/// Points between two stations of a path.
const FINE: usize = 40;
/// Least rise and fall of a hill, as a part of the barrier.
const LEAST: f64 = 1.0e-3;
const LEVELS: usize = 3000;
/// Largest part of the bar for the mean over the levels: what single levels do
/// against their mean was at most a tenth where it was measured.
const SINGLE_LEVELS: f64 = 0.1;
/// Relative error of the action of a hill. The true path is a little shorter than
/// the floor of the valley.
const SHORTER: f64 = 0.02;

/// The energy along a path, without the modes across it.
#[derive(Clone, Debug)]
pub(crate) struct Profile {
    s: Vec<f64>,
    v: Vec<f64>,
    /// The path ends where the potential is flat.
    flat: bool,
}

/// A maximum with a descent on both sides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Hill {
    pub s: f64,
    pub energy: f64,
    /// Distance of the lowest point in front of it.
    pub well: f64,
    /// Frequency of the parabola at the top.
    omega: f64,
    /// Places in the profile where it begins and ends.
    from: usize,
    to: usize,
    /// Only what lies above counts.
    pub base: f64,
}

/// Zero-point energy across the path along a hill.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Across {
    /// One value.
    Constant(f64),
    /// At three distances.
    Along([(f64, f64); 3], bool),
}

impl Across {
    fn at(&self, s: f64) -> f64 {
        match self {
            Self::Constant(value) => *value,
            Self::Along(three, curved) => {
                let [(a, x), (b, y), (c, z)] = *three;
                let s = s.clamp(a, c);
                if *curved {
                    let term = |at: f64, one: f64, two: f64, value: f64| {
                        value * (s - one) * (s - two) / ((at - one) * (at - two))
                    };
                    term(a, b, c, x) + term(b, a, c, y) + term(c, a, b, z)
                } else if s < b {
                    x + (y - x) * (s - a) / (b - a)
                } else {
                    y + (z - y) * (s - b) / (c - b)
                }
            }
        }
    }
}

impl Profile {
    /// Through the distance, the energy and the slope of each station.
    pub fn new(stations: &[[f64; 3]], flat: bool) -> Self {
        let (mut s, mut v) = (Vec::new(), Vec::new());
        for pair in stations.windows(2) {
            let ([a, low, down], [b, high, up]) = (pair[0], pair[1]);
            let width = b - a;
            for i in 0..FINE {
                let t = i as f64 / FINE as f64;
                let (u, r) = (t * t, 1.0 - t);
                s.push(a + t * width);
                v.push(
                    low * r * r * (1.0 + 2.0 * t)
                        + high * u * (3.0 - 2.0 * t)
                        + width * (down * t * r * r - up * u * r),
                );
            }
        }
        if let Some([last, energy, _]) = stations.last() {
            s.push(*last);
            v.push(*energy);
        }
        Self { s, v, flat }
    }

    /// The hills from the inside out. A rise without a descent is none.
    pub fn hills(&self, barrier: f64) -> Vec<Hill> {
        let least = LEAST * barrier;
        let mut found: Vec<Hill> = Vec::new();
        let (mut low, mut top): (usize, Option<usize>) = (0, None);
        let hill = |from: usize, at: usize| Hill {
            s: self.s[at],
            energy: self.v[at],
            well: self.s[from],
            omega: self.omega(at),
            from,
            to: at,
            base: self.v[from],
        };
        for i in 1..self.v.len() {
            match top {
                None if self.v[i] < self.v[low] => low = i,
                None if self.v[i] > self.v[low] + least => top = Some(i),
                Some(at) if self.v[i] > self.v[at] => top = Some(i),
                Some(at) if self.v[i] < self.v[at] - least => {
                    found.push(hill(low, at));
                    (low, top) = (i, None);
                }
                _ => {}
            }
        }
        let end = self.v.len().saturating_sub(1);
        for k in 0..found.len() {
            let next = found.get(k + 1).map(|next| next.from);
            let to = next.unwrap_or(low);
            found[k].to = if next.is_none() && self.flat { end } else { to };
            let behind = self.v[found[k].to];
            found[k].base = found[k].base.max(behind);
        }
        found
    }

    /// Distances of the lowest points between the hills, also of the last one if the
    /// path rises behind it. A fall that does not end has none.
    pub fn lows(&self, barrier: f64) -> Vec<f64> {
        let hills = self.hills(barrier);
        let mut found: Vec<f64> = hills.iter().map(|hill| hill.well).collect();
        let top = (hills.last()).map_or(0, |last| self.s.partition_point(|s| *s < last.s));
        let low = (top..self.v.len()).min_by(|a, b| self.v[*a].total_cmp(&self.v[*b]));
        if let Some(low) = low {
            let rises = |v: &f64| *v > self.v[low] + LEAST * barrier;
            if self.v[low..].iter().any(rises) {
                found.push(self.s[low]);
            }
        }
        found
    }

    fn omega(&self, at: usize) -> f64 {
        let reach = FINE / 4;
        let (a, b) = (at.saturating_sub(reach), (at + reach).min(self.s.len() - 1));
        let (left, right) = (self.s[at] - self.s[a], self.s[b] - self.s[at]);
        if left <= 0.0 || right <= 0.0 {
            return 0.0;
        }
        let slopes = (self.v[b] - self.v[at]) / right - (self.v[at] - self.v[a]) / left;
        (-2.0 * slopes / (left + right)).max(0.0).sqrt()
    }

    /// Distances where the hill has the energy `energy`, inside and outside.
    pub fn flanks(&self, hill: &Hill, energy: f64) -> [f64; 2] {
        let energy = energy.max(hill.base);
        let top = self.s.partition_point(|s| *s < hill.s);
        let inner = (hill.from..top).rev().find(|i| self.v[*i] <= energy);
        let outer = (top..=hill.to).find(|i| self.v[*i] <= energy);
        [
            self.s[inner.unwrap_or(hill.from)],
            self.s[outer.unwrap_or(hill.to)],
        ]
    }

    /// `2∫√(2(U - E)) ds` over the hill, negative above its top.
    pub fn action(&self, hill: &Hill, across: &Across, energy: f64) -> f64 {
        let top = hill.energy + across.at(hill.s);
        if energy >= top {
            return -2.0 * PI * (energy - top) / hill.omega.max(1.0e-12);
        }
        let ends = [hill.from, hill.to].map(|i| self.s[i]);
        let base = hill.base + across.at(ends[0]).max(across.at(ends[1]));
        let energy = energy.max(base.min(top));
        let speed = |i: usize| {
            (2.0 * (self.v[i] + across.at(self.s[i]) - energy))
                .max(0.0)
                .sqrt()
        };
        (hill.from..hill.to)
            .map(|i| (speed(i) + speed(i + 1)) * (self.s[i + 1] - self.s[i]))
            .sum()
    }

    /// Time of one turn in the well in front of the hill.
    fn period(&self, hill: &Hill, energy: f64) -> f64 {
        let top = self.s.partition_point(|s| *s < hill.s);
        (0..top)
            .filter_map(|i| {
                let speed = (2.0 * (energy - 0.5 * (self.v[i] + self.v[i + 1]))).sqrt();
                (speed > 0.0).then(|| 2.0 * (self.s[i + 1] - self.s[i]) / speed)
            })
            .sum()
    }
}

/// The path on one side with the hills on it and what the modes across do there.
#[derive(Clone, Debug)]
pub(crate) struct Behind<'a> {
    pub profile: &'a Profile,
    pub hills: Vec<(Hill, Across)>,
}

/// What the loss of one rate rests on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Terms {
    /// `1/kT` over `β_c` of the saddle.
    pub ratio: f64,
    pub beta_c: f64,
    /// Energy of the saddle with its zero-point energy.
    pub top: f64,
    /// Lowest level of the reactants, where it is known.
    pub level: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Loss {
    pub loss: f64,
    /// Parts of the bar, see [`LossBar`].
    pub bar: LossBar,
    /// Mean energy below the top of the saddle of what passes both barriers.
    pub depth: f64,
}

/// None is a bound.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LossBar {
    /// The mean over the levels against the single ones.
    pub levels: f64,
    /// The path over the hill.
    pub shape: f64,
    /// The zero-point energy between the Hessians on the hill.
    pub zero_point: f64,
    /// How the action of the barrier goes on away from the energy of the orbit.
    pub barrier: f64,
}

impl LossBar {
    pub fn total(&self) -> f64 {
        self.levels + self.shape + self.zero_point + self.barrier
    }
}

/// The action of the barrier against the energy below its top.
struct Barrier {
    beta_c: f64,
    depth: Vec<f64>,
    action: Vec<f64>,
}

impl Barrier {
    fn of(orbit: &OwnOrbit, ratio: f64, beta_c: f64, steady: bool) -> Self {
        let slope = if steady { 0.0 } else { orbit.slope };
        let across = orbit.h - orbit.slope;
        let farthest = farthest(orbit, ratio);
        let (mut depth, mut action): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
        for i in 0..LEVELS {
            let at = 1.0 + (farthest - 1.0) * i as f64 / (LEVELS - 1) as f64;
            let ln_a = orbit.ln_a - slope * orbit.ratio.powi(2) * (1.0 / at - 1.0 / orbit.ratio);
            let gap = ln_a.exp() * (at - 1.0).powi(2) / at;
            // `d ln A/dρ` times the gap, and the derivative of `(ρ-1)²/ρ`.
            let turned = gap * slope * (orbit.ratio / at).powi(2)
                + ln_a.exp() * (1.0 - 1.0 / (at * at))
                + across;
            let below = turned / beta_c;
            if depth.last().is_some_and(|last| below <= *last) {
                break;
            }
            depth.push(below);
            action.push(at * turned - gap - across * (at - 1.0));
        }
        Self {
            beta_c,
            depth,
            action,
        }
    }

    fn at(&self, depth: f64) -> f64 {
        let next = self.depth.partition_point(|known| *known < depth);
        if next == 0 {
            return self.action[0] + self.beta_c * (depth - self.depth[0]);
        }
        let next = next.min(self.depth.len() - 1).max(1);
        let (a, b) = (self.depth[next - 1], self.depth[next]);
        let share = (depth - a) / (b - a);
        self.action[next - 1] + share * (self.action[next] - self.action[next - 1])
    }

    fn deepest(&self) -> f64 {
        self.depth.last().copied().unwrap_or(0.0)
    }
}

fn ln_one_plus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// `ln(e^a + e^b)`.
fn ln_sum(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

/// `change` acts on the action of each hill.
fn mean(
    barrier: &Barrier,
    behind: &[Behind<'_>],
    terms: Terms,
    change: impl Fn(f64) -> f64,
) -> Result<(f64, [f64; 2]), SiError> {
    let beta = terms.ratio * terms.beta_c;
    let hills = || {
        behind
            .iter()
            .flat_map(|side| side.hills.iter().map(move |hill| (side, hill)))
    };
    let highest = hills()
        .map(|(_, (hill, across))| hill.energy + across.at(hill.s) - terms.top)
        .fold(0.0_f64, f64::max);
    let first = -highest - 14.0 / beta;
    let mut last = barrier.deepest();
    if let Some(level) = terms.level {
        last = last.min(terms.top - level);
    }
    if !(last > first) {
        return Err(SiError::runtime("no energy is left for the further hill"));
    }
    let (mut into, mut over, mut depths) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..LEVELS {
        let depth = first + (last - first) * i as f64 / (LEVELS - 1) as f64;
        let own = barrier.at(depth);
        let mut closed = ln_one_plus(own);
        into.push(beta * depth - closed);
        for (side, (hill, across)) in hills() {
            let action = side.profile.action(hill, across, terms.top - depth);
            closed = ln_sum(closed, change(action));
        }
        over.push(beta * depth - closed);
        depths.push(depth);
    }
    let ln_mean = |values: &[f64]| {
        let most = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        most + values
            .iter()
            .map(|value| (value - most).exp())
            .sum::<f64>()
            .ln()
    };
    let (of_into, of_over) = (ln_mean(&into), ln_mean(&over));
    let weights: Vec<f64> = over.iter().map(|value| (value - of_over).exp()).collect();
    let centre: f64 = weights.iter().zip(&depths).map(|(w, d)| w * d).sum();
    let square: f64 = (weights.iter().zip(&depths))
        .map(|(w, d)| w * (d - centre).powi(2))
        .sum();
    let loss = of_into - of_over;
    if loss.is_finite() {
        Ok((loss, [centre, square.sqrt()]))
    } else {
        Err(SiError::runtime(
            "the loss at the further hill is not finite",
        ))
    }
}

/// The loss without its bar.
pub(crate) fn rough_loss(
    orbit: &OwnOrbit,
    behind: &[Behind<'_>],
    terms: Terms,
) -> Result<f64, SiError> {
    let barrier = Barrier::of(orbit, terms.ratio, terms.beta_c, false);
    Ok(mean(&barrier, behind, terms, |action| action)?.0)
}

/// The loss with its bar. `thermal` is what the heat of the modes across does to
/// the passage of the hill against that of the barrier, in `ln`.
pub(crate) fn loss(
    orbit: &OwnOrbit,
    behind: &[Behind<'_>],
    terms: Terms,
    thermal: f64,
) -> Result<Loss, SiError> {
    let barrier = Barrier::of(orbit, terms.ratio, terms.beta_c, false);
    let steady = Barrier::of(orbit, terms.ratio, terms.beta_c, true);
    let (value, [depth, spread]) = mean(&barrier, behind, terms, |action| action)?;
    let against = |found: Result<(f64, [f64; 2]), SiError>| -> Result<f64, SiError> {
        Ok((found?.0 - value).abs())
    };
    let scaled = |by: f64| move |action: f64| if action > 0.0 { by * action } else { action };
    let straight: Vec<Behind<'_>> = (behind.iter())
        .map(|side| Behind {
            profile: side.profile,
            hills: (side.hills.iter())
                .map(|(hill, across)| {
                    let across = match across {
                        Across::Along(three, _) => Across::Along(*three, false),
                        constant => *constant,
                    };
                    (*hill, across)
                })
                .collect(),
        })
        .collect();
    let shape = against(mean(&barrier, behind, terms, scaled(1.0 - SHORTER)))?.max(against(mean(
        &barrier,
        behind,
        terms,
        scaled(1.0 + SHORTER),
    ))?);
    let mut levels = value.min(SINGLE_LEVELS);
    for side in behind {
        for (hill, _) in &side.hills {
            let period = side.profile.period(hill, terms.top - depth);
            // Levels lie `2π/T` apart, and a mean over fewer of them is no mean.
            let covered = spread * period / (2.0 * PI);
            levels += value.min(1.0) * 2.0 * (-2.0 * (PI * covered).powi(2)).exp();
        }
    }
    Ok(Loss {
        loss: value,
        bar: LossBar {
            levels,
            shape,
            zero_point: against(mean(&barrier, &straight, terms, |action| action))?
                + against(mean(&barrier, behind, terms, |action| action - thermal))?,
            barrier: against(mean(&steady, behind, terms, |action| action))?,
        },
        depth,
    })
}

/// Energy below the top of the saddle and action of the orbit that runs `ratio`
/// times as long as the one at the crossover.
pub(crate) fn place(orbit: &OwnOrbit, ratio: f64, beta_c: f64) -> [f64; 2] {
    let barrier = Barrier::of(orbit, ratio, beta_c, false);
    let farthest = farthest(orbit, ratio);
    let at = (ratio - 1.0).max(0.0) / (farthest - 1.0) * (LEVELS - 1) as f64;
    let at = (at.round() as usize).min(barrier.depth.len() - 1);
    [barrier.depth[at], barrier.action[at]]
}

/// Longest orbit that a barrier is read for.
fn farthest(orbit: &OwnOrbit, ratio: f64) -> f64 {
    1.6 * ratio.max(orbit.ratio).max(1.2)
}

impl OwnOrbit {
    /// Height and width of the symmetric Eckart barrier with this orbit, in energy and
    /// mass-weighted length.
    pub(crate) fn barrier(&self, beta_c: f64) -> [f64; 2] {
        let height = self.ln_a.exp() / beta_c;
        [height, (2.0 * height).sqrt() * beta_c / (2.0 * PI)]
    }
}

#[cfg(test)]
mod tests;
