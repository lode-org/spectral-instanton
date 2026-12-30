//! An orbit that ends in a dip beside the saddle, and the one over the next hill.
//!
//! Where the path rises again right behind the saddle, a small orbit goes from one
//! side of the saddle into the dip and back. It is a solution at every temperature
//! below the crossover, and its rate is that of a reaction which ends in the dip. A
//! dip that is too shallow for a level of its own holds nothing: the atoms tunnel
//! through both hills at once, by an orbit with a much lower action.
//!
//! That orbit starts from the one-dimensional orbit on the line over both hills. The
//! wave on the same line shows what the orbit leaves out.

use crate::cold::{
    cold_ln_kappa_from_uniform, system_motion, ColdDeterminant, ColdOptions, ColdRate, ColdSystem,
};
use crate::error::SiError;
use crate::outer_path::{Beyond, Dip, Line, Scale};
use crate::pes::Pes;
use crate::spectral::PI;
use crate::step_error::Orbit;
use rustfft::num_complex::Complex;

/// Depth of a dip in halves of its own quantum, up to which its lowest level lies
/// clearly above the lower hill.
const HOLDS_NOTHING: f64 = 0.5;
/// The same, from which on it is a well with a level of its own. Between the two the
/// level lies close to the top of the lower hill.
pub(crate) const HOLDS_A_LEVEL: f64 = 1.5;
/// How far the orbit over both hills was from the exact rate of three barriers.
pub(crate) const LEAST_BAR: f64 = 0.3;
/// Largest bar of a rate over both hills.
pub(crate) const MOST_BAR: f64 = 1.0;
/// Target of the orbit in `ln κ`. The bar is ten times as wide at least, and a hill that
/// rises within a small part of the path takes many times the calls at a finer one.
const TARGET: f64 = 0.1 * LEAST_BAR;
/// Part of the length of the orbit at which the displacement from its end is read.
const SHOWS: f64 = 1.0e-2;
/// Growth of the displacement beyond that on a slope, from which on there is a dip.
const LEAST_GROWTH: f64 = 1.0e-3;
/// Points of the line for the orbit and for the wave on it.
const POINTS: usize = 6000;
/// Cosines of the first guess, and of the one after its refusal. A second hill that
/// rises within a small part of the path needs the second.
const COSINES: [usize; 2] = [64, 256];

/// The dip that an orbit ends in, from the orbit alone.
#[derive(Clone, Debug)]
pub(crate) struct Ends {
    /// The end of the orbit, Cartesian.
    pub tip: Vec<f64>,
}

/// How far the energy at the ends of an orbit lies below the saddle. `action` is that of the
/// orbit less that of a rest at the saddle.
pub(crate) fn below_from(
    orbit: &Orbit,
    masses: &[f64],
    beta: f64,
    action: f64,
) -> Result<f64, SiError> {
    Ok((orbit.reduced_action(masses, beta)? - action) / beta)
}

/// Whether the orbit ends in a dip that may be too shallow for a level. `below` gives how
/// far the energy at an end lies below the saddle, and is asked only where the orbit looks
/// like one that ends in a dip. This asks for nothing else on the surface.
///
/// Near the bottom of a dip the orbit leaves its end as `cosh ωτ - 1`. The size and the
/// growth of the displacement at one time give `ω`, and with it the bottom.
pub(crate) fn ends_in_a_dip(
    orbit: &Orbit,
    masses: &[f64],
    beta: f64,
    mut below: impl FnMut(&[f64]) -> Result<f64, SiError>,
) -> Result<Option<Ends>, SiError> {
    let time = |phi: f64| orbit.map.inverse(phi).map(|point| point.theta);
    let at = |theta: f64| -> Result<Vec<f64>, SiError> {
        let (mut low, mut high) = (0.0, PI);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if time(middle)? < theta {
                low = middle;
            } else {
                high = middle;
            }
        }
        Ok(orbit.at_mapped(0.5 * (low + high)))
    };
    let less = |a: &[f64], b: &[f64]| -> Vec<f64> {
        (a.iter().zip(b).zip(masses))
            .map(|((a, b), m)| (a - b) * m.sqrt())
            .collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let ends = [orbit.at_mapped(0.0), orbit.at_mapped(PI)];
    let whole = less(&ends[1], &ends[0]);
    let whole = dot(&whole, &whole).sqrt();
    for (side, end) in ends.iter().enumerate() {
        let from_end = |theta: f64| -> Result<Vec<f64>, SiError> {
            Ok(less(&at(if side == 0 { theta } else { PI - theta })?, end))
        };
        let size = |v: &[f64]| dot(v, v).sqrt();
        let (mut low, mut high) = (0.0, PI);
        for _ in 0..40 {
            let middle = 0.5 * (low + high);
            if size(&from_end(middle)?) < SHOWS * whole {
                low = middle;
            } else {
                high = middle;
            }
        }
        let step = 0.02 * high;
        let [before, near, after] = [
            size(&from_end(high - step)?),
            size(&from_end(high)?),
            size(&from_end((high + step).min(PI))?),
        ];
        // `z coth z` with `z = ωτ/2`. It is one on a slope and less on the side of a hill.
        let growth = 0.25 * high * (after - before) / (step * near);
        if growth <= 1.0 + LEAST_GROWTH {
            continue;
        }
        let (mut low, mut top) = (0.0, growth);
        for _ in 0..60 {
            let z: f64 = 0.5 * (low + top);
            if z / z.tanh() < growth {
                low = z;
            } else {
                top = z;
            }
        }
        let quantum = 2.0 * low * 2.0 * PI / (high * beta);
        let above_bottom = quantum * near / ((2.0 * low).cosh() - 1.0);
        let depth = below(end)? + 0.5 * above_bottom * above_bottom;
        if depth < 0.5 * HOLDS_A_LEVEL * quantum {
            return Ok(Some(Ends { tip: end.clone() }));
        }
    }
    Ok(None)
}

/// The dip and the line over both hills, energies in hartree above the saddle.
#[derive(Clone, Debug)]
pub(crate) struct Hills {
    pub dip_depth: f64,
    /// The lowest level of the harmonic dip, with the modes across the path against
    /// those of the saddle.
    pub level: f64,
    pub next_hill: f64,
    course: Course,
}

/// What lies behind the dip that an orbit ends in.
#[derive(Clone, Debug)]
pub(crate) enum Behind {
    /// A well with a level of its own, or no dip at all: the small orbit stands.
    Well,
    /// The level lies close to the top of the lower hill.
    Resonance {
        depth: f64,
        level: f64,
    },
    Hills(Box<Hills>),
}

/// Look at the dip on the surface, and follow the path over the next hill where the dip
/// holds nothing.
pub(crate) fn look<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    ends: &Ends,
) -> Result<Behind, SiError> {
    let motion = system_motion(system)?;
    let modes = crate::cbe::saddle_modes(pes, system.x_ts, system.masses, motion)?;
    let own = modes
        .values
        .iter()
        .fold(0.0_f64, |least, value| least.min(*value));
    if own >= 0.0 {
        return Err(SiError::runtime("the saddle has no unstable mode"));
    }
    let barrier = (-own).sqrt();
    let across: f64 = (modes.values.iter())
        .filter(|value| **value > 0.0)
        .map(|value| 0.5 * value.sqrt())
        .sum();
    let scale = Scale {
        level: system.e_ts,
        quantum: barrier / (2.0 * PI),
        width: 1.0 / barrier.sqrt(),
    };
    let weighted = |x: &[f64]| -> Vec<f64> {
        x.iter()
            .zip(system.masses)
            .map(|(x, m)| x * m.sqrt())
            .collect()
    };
    let mut beyond = Beyond::new(pes, system, motion, scale);
    let Some(dip) = beyond.dip(&weighted(&ends.tip))? else {
        return Ok(Behind::Well);
    };
    let depth = system.e_ts - dip.energy;
    let half = 0.5 * dip.along + dip.zero_point - across;
    if depth <= 0.0 || depth > HOLDS_A_LEVEL * half {
        return Ok(Behind::Well);
    }
    let level = half - depth;
    if depth > HOLDS_NOTHING * half {
        return Ok(Behind::Resonance { depth, level });
    }
    let saddle = weighted(system.x_ts);
    let mut along = weighted(&modes.mode);
    let towards: f64 = (along.iter().zip(&dip.point).zip(&saddle))
        .map(|((v, a), b)| v * (a - b))
        .sum();
    let size = along.iter().map(|v| v * v).sum::<f64>().sqrt() * -towards.signum();
    along.iter_mut().for_each(|v| *v /= size);
    let course = Course::over(&mut beyond, (&saddle, &along), &dip, system.masses)?;
    let next_hill = course.top_behind(&dip) - system.e_ts;
    Ok(Behind::Hills(Box::new(Hills {
        dip_depth: depth,
        level,
        next_hill,
        course,
    })))
}

/// The rate of the orbit over both hills, and what the wave on their line changes.
pub(crate) struct Crossed {
    pub rate: ColdRate,
    pub wave: f64,
}

impl Hills {
    pub fn rate<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        mut options: ColdOptions<'_>,
        mut observe: impl FnMut(&[f64], usize, crate::chirp::ChirpMap) -> Result<(), SiError>,
    ) -> Result<Crossed, SiError> {
        let energy = self.course.orbit_energy(beta)?;
        let wave = self.course.wave(beta, system.e_ts)?;
        if !(LEAST_BAR + wave.abs() <= MOST_BAR) {
            return Err(SiError::runtime(format!(
                "a wave on the line over both hills changes the rate by {wave:.2}, so an orbit \
                 does not describe it"
            )));
        }
        // The extrapolation in the time step does not converge where the second hill
        // rises within a small part of the path.
        options.determinant = ColdDeterminant::ChirpLogDomain;
        options.ln_kappa_target = options.ln_kappa_target.max(TARGET);
        let mut from = |count: usize| {
            let guess = self.course.cosines(energy, beta, count)?;
            let options = options.reborrow(false);
            cold_ln_kappa_from_uniform(pes, system, beta, options, &guess, count, &mut observe)
        };
        let rate = from(COSINES[0]).or_else(|_| from(COSINES[1]))?;
        Ok(Crossed { rate, wave })
    }
}

/// A line over both hills, with its energies on an even grid.
#[derive(Clone, Debug)]
struct Course {
    /// Lengths of the line at its nodes.
    s: Vec<f64>,
    /// Cartesian coordinates and their derivatives by the length.
    nodes: Vec<[Vec<f64>; 2]>,
    /// Energies on the grid of [`POINTS`] points, and its step.
    grid: Vec<f64>,
    step: f64,
    /// Where the bottom of the dip lies on the grid.
    dip: usize,
}

fn hermite(t: f64, h: f64, [a, b]: [f64; 2], [da, db]: [f64; 2]) -> f64 {
    let (u, w) = (t * t, t * t * t);
    (2.0 * w - 3.0 * u + 1.0) * a
        + (w - 2.0 * u + t) * h * da
        + (3.0 * u - 2.0 * w) * b
        + (w - u) * h * db
}

impl Course {
    fn over<P: Pes>(
        beyond: &mut Beyond<'_, P>,
        (saddle, back): (&[f64], &[f64]),
        dip: &Dip,
        masses: &[f64],
    ) -> Result<Self, SiError> {
        let mut line: Line = beyond.down(saddle.to_vec(), back)?;
        line.points.reverse();
        line.energies.reverse();
        line.gradients.reverse();
        let (top, on) = beyond.top(dip)?;
        let to_the_dip = beyond.straight(saddle, &dip.point)?;
        let bottom = line.points.len() + to_the_dip.points.len() - 1;
        let to_the_top = beyond.straight(&dip.point, &top)?;
        let mut behind = beyond.down(top, &on)?;
        // The top is the last point of the straight line already.
        behind.points.remove(0);
        behind.energies.remove(0);
        behind.gradients.remove(0);
        for part in [to_the_dip, to_the_top, behind] {
            line.points.extend(part.points);
            line.energies.extend(part.energies);
            line.gradients.extend(part.gradients);
        }
        let count = line.points.len();
        let mut s = vec![0.0; count];
        for i in 1..count {
            let step: f64 = (line.points[i].iter().zip(&line.points[i - 1]))
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            s[i] = s[i - 1] + step.sqrt();
        }
        let tangents: Vec<Vec<f64>> = (0..count)
            .map(|i| {
                let slope = |i: usize| -> Vec<f64> {
                    let h = s[i + 1] - s[i];
                    (line.points[i + 1].iter().zip(&line.points[i]))
                        .map(|(a, b)| (a - b) / h)
                        .collect()
                };
                if i == 0 {
                    return slope(0);
                }
                if i + 1 == count {
                    return slope(count - 2);
                }
                let (before, after) = (s[i] - s[i - 1], s[i + 1] - s[i]);
                (slope(i - 1).iter().zip(&slope(i)))
                    .map(|(a, b)| (a * after + b * before) / (before + after))
                    .collect()
            })
            .collect();
        let slopes: Vec<f64> = (tangents.iter().zip(&line.gradients))
            .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a * b).sum())
            .collect();
        let step = s[count - 1] / (POINTS - 1) as f64;
        let mut at = 0;
        let grid = (0..POINTS)
            .map(|i| {
                let x = i as f64 * step;
                while at + 2 < count && s[at + 1] < x {
                    at += 1;
                }
                let h = s[at + 1] - s[at];
                let ends = [line.energies[at], line.energies[at + 1]];
                hermite((x - s[at]) / h, h, ends, [slopes[at], slopes[at + 1]])
            })
            .collect();
        let cartesian =
            |v: &[f64]| -> Vec<f64> { v.iter().zip(masses).map(|(v, m)| v / m.sqrt()).collect() };
        let nodes = (line.points.iter().zip(&tangents))
            .map(|(point, tangent)| [cartesian(point), cartesian(tangent)])
            .collect();
        Ok(Self {
            dip: ((s[bottom] / step).round() as usize).min(POINTS - 1),
            s,
            nodes,
            grid,
            step,
        })
    }

    fn top_behind(&self, dip: &Dip) -> f64 {
        self.grid[self.dip..]
            .iter()
            .copied()
            .fold(dip.energy, f64::max)
    }

    fn energy(&self, s: f64) -> f64 {
        let x = (s / self.step).clamp(0.0, (POINTS - 1) as f64);
        let i = (x as usize).min(POINTS - 2);
        self.grid[i] + (x - i as f64) * (self.grid[i + 1] - self.grid[i])
    }

    fn point(&self, s: f64) -> Vec<f64> {
        let at = self.s[1..self.s.len() - 1].partition_point(|node| *node < s);
        let h = self.s[at + 1] - self.s[at];
        let ([a, da], [b, db]) = (&self.nodes[at], &self.nodes[at + 1]);
        (0..a.len())
            .map(|k| hermite((s - self.s[at]) / h, h, [a[k], b[k]], [da[k], db[k]]))
            .collect()
    }

    /// The outer ends of the forbidden stretch at `energy`.
    fn ends(&self, energy: f64) -> Option<[f64; 2]> {
        let first = self.grid.iter().position(|v| *v > energy)?;
        let last = self.grid.iter().rposition(|v| *v > energy)?;
        if first == 0 || last + 1 == POINTS {
            return None;
        }
        let between = |i: usize| {
            let (a, b) = (self.grid[i], self.grid[i + 1]);
            (i as f64 + (energy - a) / (b - a)) * self.step
        };
        Some([between(first - 1), between(last)])
    }

    /// Times from the first end of the orbit at `energy`, at even angles `a` of
    /// `s = middle - half cos a`, with the lengths.
    fn times(&self, energy: f64, count: usize) -> Option<Vec<[f64; 2]>> {
        let [low, high] = self.ends(energy)?;
        let (middle, half) = (0.5 * (low + high), 0.5 * (high - low));
        let width = PI / count as f64;
        let mut time = 0.0;
        let mut out = vec![[0.0, low]];
        for i in 0..count {
            let angle = (i as f64 + 0.5) * width;
            let s = middle - half * angle.cos();
            let gap = self.energy(s) - energy;
            if gap <= 0.0 {
                // Rounding next to an end. Inside, the dip is below this energy.
                if i > 2 && i + 3 < count {
                    return None;
                }
                continue;
            }
            time += half * angle.sin() * width / (2.0 * gap).sqrt();
            out.push([time, middle - half * ((i + 1) as f64 * width).cos()]);
        }
        Some(out)
    }

    /// Energy of the orbit through both hills with the period `beta` and the lowest
    /// action.
    fn orbit_energy(&self, beta: f64) -> Result<f64, SiError> {
        let floor = self.grid[0].max(self.grid[POINTS - 1]);
        let top = self.grid[self.dip];
        let period = |energy: f64| {
            let times = self.times(energy, 800)?;
            Some(2.0 * times[times.len() - 1][0])
        };
        const ENERGIES: usize = 160;
        let at = |i: usize| floor + (top - floor) * (i as f64 / ENERGIES as f64).powi(2);
        let mut before: Option<(f64, f64)> = None;
        for i in 1..ENERGIES {
            let energy = at(i);
            let Some(now) = period(energy) else {
                before = None;
                continue;
            };
            // The lowest energy with this period has the lowest action.
            if let Some((mut low, _)) = before.filter(|(_, then)| *then > beta && now <= beta) {
                let mut high = energy;
                for _ in 0..50 {
                    let middle = 0.5 * (low + high);
                    if period(middle).is_some_and(|period| period > beta) {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                return Ok(0.5 * (low + high));
            }
            before = Some((energy, now));
        }
        Err(SiError::runtime(
            "the line over both hills has no orbit at this temperature",
        ))
    }

    /// The orbit at `energy` as cosines of the time.
    fn cosines(&self, energy: f64, beta: f64, count: usize) -> Result<Vec<f64>, SiError> {
        let samples = 4 * count;
        let times =
            (self.times(energy, 4000).filter(|times| times.len() > 1)).ok_or_else(|| {
                SiError::runtime("the orbit on the line over both hills cannot be drawn")
            })?;
        let whole = times[times.len() - 1][0];
        debug_assert!((2.0 * whole / beta - 1.0).abs() < 0.1);
        let d = self.nodes[0][0].len();
        let mut out = vec![0.0; count * d];
        let mut at = 0;
        for j in 0..samples {
            let part = (j as f64 + 0.5) / samples as f64;
            let time = part * whole;
            while at + 2 < times.len() && times[at + 1][0] < time {
                at += 1;
            }
            let ([t0, s0], [t1, s1]) = (times[at], times[at + 1]);
            let x = self.point(s0 + (s1 - s0) * (time - t0) / (t1 - t0));
            for k in 0..count {
                let share = if k == 0 { 1.0 } else { 2.0 } / samples as f64;
                let wave = share * (PI * part * k as f64).cos();
                for (out, x) in out[k * d..].iter_mut().zip(&x) {
                    *out += wave * x;
                }
            }
        }
        Ok(out)
    }

    /// `ln` of the thermal transmission of a wave on this line over the one that the
    /// actions between the turning points give.
    fn wave(&self, beta: f64, e_ts: f64) -> Result<f64, SiError> {
        const ENERGIES: usize = 400;
        let floor = self.grid[0].max(self.grid[POINTS - 1]);
        let top = self.grid.iter().copied().fold(floor, f64::max) + 12.0 / beta;
        let step = (top - floor) / ENERGIES as f64;
        let (mut exact, mut classical) = (0.0, 0.0);
        for i in 0..ENERGIES {
            let energy = floor + (i as f64 + 0.5) * step;
            let weight = (-beta * (energy - e_ts)).exp();
            let action: f64 = (self.grid.iter())
                .map(|v| 2.0 * self.step * (2.0 * (v - energy).max(0.0)).sqrt())
                .sum();
            exact += weight * self.transmission(energy);
            classical += weight / (1.0 + action.exp());
        }
        let change = (exact / classical).ln();
        if change.is_finite() {
            Ok(change)
        } else {
            Err(SiError::runtime(
                "the wave on the line over both hills is not finite",
            ))
        }
    }

    /// Transmission of a wave of `energy`, by the rule of Numerov. The potential goes
    /// on as it is at both ends.
    fn transmission(&self, energy: f64) -> f64 {
        let part = self.step * self.step / 12.0;
        let factor = |v: f64| 1.0 - part * 2.0 * (v - energy);
        let turn = |v: f64| ((12.0 - 10.0 * factor(v)) / (2.0 * factor(v))).clamp(-1.0, 1.0);
        let (first, last) = (self.grid[0], self.grid[POINTS - 1]);
        let (enter, leave) = (turn(first).acos(), turn(last).acos());
        let mut ratio = Complex::<f64>::from_polar(1.0, -leave);
        let mut size = 0.0;
        for v in self.grid[1..POINTS - 1].iter().rev() {
            size += ratio.norm().ln();
            let own = factor(*v);
            ratio = (12.0 - 10.0 * own) / own - ratio.inv();
        }
        // `F₀ = ratio F₁` is a wave towards the hills and one back.
        let towards = (Complex::<f64>::new(1.0, 0.0)
            - ratio * Complex::<f64>::from_polar(1.0, -enter))
            / Complex::<f64>::new(0.0, 2.0 * enter.sin());
        (-2.0 * (towards.norm().ln() + size)).exp() * leave.sin() / enter.sin()
    }
}

#[cfg(test)]
pub(crate) mod tests;
