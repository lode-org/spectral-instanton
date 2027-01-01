//! The wave beside the barrier against the semiclassical one.
//!
//! On each side the wave that grows out of the barrier is followed to where the
//! potential is flat. There it is a sine of wave number `k` and amplitude `A`,
//! and the flux through that side is `4 √q(top) / k A²` with `q = 2 (V - E)`.
//! The semiclassical flux is `e^{-2 ∫√q}` up to the turning point. Their ratio
//! is the factor of the side. It is large where a well almost has, or just has,
//! a level at the threshold, small where the wave is reflected, and constant a
//! few quantum energies above.
//!
//! Two molecules meet with every angular momentum `l`, and `l (l + 1)/2I` with
//! the inertia `I` along the path is part of the potential. `N(E)` is the sum
//! over `l` of the product of both sides at the same total energy `E`, which
//! starts at zero for each `l`: next to the saddle the rotation takes a part of
//! `E`, but no pair of molecules has an energy below zero. The semiclassical
//! rate has the same sum with `e^{-W(E - B l (l + 1))}`, `W` the action through
//! the barrier. [`Outside::mean`] is the ratio of the two.

use crate::error::SiError;
use crate::outer_path::{End, Side, Station};

/// Energies of the table, from this part of the quantum energy to this part of
/// the barrier, [`Outside::HIGHEST`]. Where both wells are about to hold a level the
/// flux goes as `1/E` almost to zero, and every decade counts alike.
const LOWEST: f64 = 1.0e-9;
/// Ratio of two energies, below this part of the quantum energy and above.
const SPACING: [f64; 2] = [1.25, 1.055];
const SMALL: f64 = 1.0e-4;
/// Energy, in quantum energies, below which the action goes on as a parabola.
const TURNS_BACK: f64 = 0.3;
/// Steps between two stations.
const STEPS: usize = 8;
/// Largest change of the phase between two energies, so that no level of a well
/// behind a centrifugal barrier is missed.
const PHASE: f64 = 0.25;
const MOST_HALVINGS: usize = 45;
/// `l` go on until a term is this part of the sum.
const LAST_TERM: f64 = 1.0e-4;
const MOST_MOMENTUM: usize = 3000;

/// The potential of one side in short steps.
struct Mesh {
    steps: Vec<Step>,
    /// Energy that the potential goes to, or has where it ends.
    end: f64,
    flat: bool,
    /// `r = √(1/2B)` and `s` at the end.
    radius: f64,
    length: f64,
    /// `B` at the end.
    rotation: f64,
}

struct Step {
    h: f64,
    /// Potential and `B` at the two Gauss points.
    gauss: [[f64; 2]; 2],
    /// The same at both ends and between them.
    nodes: [[f64; 2]; 5],
}

/// Value, first and second derivative at both ends of an interval of length `h`,
/// at the part `t` of it.
fn quintic(from: [f64; 3], to: [f64; 3], h: f64, t: f64) -> f64 {
    let (a, b, c) = (from[0], from[1] * h, 0.5 * from[2] * h * h);
    let rest = [
        to[0] - a - b - c,
        to[1] * h - b - 2.0 * c,
        to[2] * h * h - 2.0 * c,
    ];
    let d = 10.0 * rest[0] - 4.0 * rest[1] + 0.5 * rest[2];
    let e = -15.0 * rest[0] + 7.0 * rest[1] - rest[2];
    let f = 6.0 * rest[0] - 3.0 * rest[1] + 0.5 * rest[2];
    a + t * (b + t * (c + t * (d + t * (e + t * f))))
}

/// Slopes of parabolas through three neighbours.
fn slopes(s: &[f64], y: &[f64]) -> Vec<f64> {
    let last = s.len() - 1;
    (0..s.len())
        .map(|i| {
            let j = i.clamp(1, last - 1);
            let (a, b) = (s[j] - s[j - 1], s[j + 1] - s[j]);
            let (left, right) = ((y[j] - y[j - 1]) / a, (y[j + 1] - y[j]) / b);
            let bend = (right - left) / (a + b);
            left + a * bend + 2.0 * bend * (s[i] - s[j])
        })
        .collect()
}

fn cubic(y: [f64; 2], slope: [f64; 2], h: f64, t: f64) -> f64 {
    let u = 1.0 - t;
    y[0] * u * u * (1.0 + 2.0 * t)
        + y[1] * t * t * (3.0 - 2.0 * t)
        + h * t * u * (slope[0] * u - slope[1] * t)
}

impl Mesh {
    /// `shift` is added to every energy, and `doubt` times what the stations are
    /// known to where the potential is not flat yet. Of what the modes that are
    /// soft beside the barrier take from the zero-point energy, `falls[0]` is
    /// kept, and `falls[1]` of what the others take.
    fn new(side: &Side, shift: f64, doubt: [f64; 2], falls: [f64; 2], fastest: f64) -> Self {
        let stations = &side.stations;
        let s: Vec<f64> = stations.iter().map(|one| one.s).collect();
        let of =
            |read: &dyn Fn(&Station) -> f64| -> Vec<f64> { stations.iter().map(read).collect() };
        let zero =
            of(&|one| one.zero_point + (1.0 - falls[0]) * one.held + (1.0 - falls[1]) * one.dips);
        let turn = of(&|one| one.rotation);
        let open = of(&|one| one.doubt);
        let (zero_slopes, turn_slopes) = (slopes(&s, &zero), slopes(&s, &turn));
        let length = s[s.len() - 1];
        let at = |i: usize, t: f64| -> [f64; 2] {
            let h = s[i + 1] - s[i];
            let ends = [&stations[i], &stations[i + 1]];
            let [from, to] = ends.map(|one| [one.energy, one.slope, one.curvature]);
            let here = (s[i] + t * h) / length;
            let known = open[i] + t * (open[i + 1] - open[i]);
            let energy = quintic(from, to, h, t)
                + cubic(
                    [zero[i], zero[i + 1]],
                    [zero_slopes[i], zero_slopes[i + 1]],
                    h,
                    t,
                )
                + shift
                + (doubt[0] * known + doubt[1]) * (1.0 - here.powi(4));
            let rotation = cubic(
                [turn[i], turn[i + 1]],
                [turn_slopes[i], turn_slopes[i + 1]],
                h,
                t,
            );
            [energy, rotation]
        };
        let mut steps = Vec::new();
        for i in 0..s.len() - 1 {
            let whole = s[i + 1] - s[i];
            let count = STEPS.max((whole * fastest / 0.6).ceil() as usize);
            let part = 1.0 / count as f64;
            for j in 0..count {
                let t = |inner: f64| (j as f64 + inner) * part;
                let off = 0.5 / 3.0_f64.sqrt();
                steps.push(Step {
                    h: whole * part,
                    gauss: [at(i, t(0.5 - off)), at(i, t(0.5 + off))],
                    nodes: std::array::from_fn(|k| at(i, t(0.25 * k as f64))),
                });
            }
        }
        let last = &stations[stations.len() - 1];
        let (end, flat) = match side.end {
            End::Flat(energy) => (energy + shift, true),
            End::Deep => (last.total() + shift, false),
        };
        Self {
            steps,
            end,
            flat,
            radius: if last.rotation > 0.0 {
                (0.5 / last.rotation).sqrt()
            } else {
                0.0
            },
            length,
            rotation: last.rotation,
        }
    }

    fn top(&self) -> f64 {
        self.steps[0].nodes[0][0]
    }

    fn lowest(&self) -> f64 {
        self.steps
            .iter()
            .fold(self.end, |low, step| low.min(step.nodes[2][0]))
    }

    /// `∫√q ds` from the saddle to the first turning point. `momentum` is
    /// `l (l + 1)`.
    fn inside(&self, energy: f64, momentum: f64) -> f64 {
        let mut sum = 0.0;
        for step in &self.steps {
            let q = step.nodes.map(|[v, b]| 2.0 * (v + momentum * b - energy));
            for pair in q.windows(2) {
                let h = 0.25 * step.h;
                let [a, b] = [pair[0], pair[1]];
                if a <= 0.0 {
                    return sum;
                }
                if b <= 0.0 {
                    return sum + 2.0 / 3.0 * h * a * a.sqrt() / (a - b);
                }
                // Exact for a potential that is linear in between.
                let (x, y) = (a.sqrt(), b.sqrt());
                sum += 2.0 / 3.0 * h * (x * x + x * y + y * y) / (x + y);
            }
        }
        sum
    }

    /// `ln` of the flux `4 √q(top) / k A²` at `l`, and the phase of the wave at
    /// the end less that of a free one.
    fn flux(&self, energy: f64, l: usize) -> (f64, f64) {
        let momentum = (l * (l + 1)) as f64;
        let above = if self.flat {
            energy - self.end
        } else {
            energy - self.end - momentum * self.rotation
        };
        if above <= 0.0 {
            return (f64::NEG_INFINITY, 0.0);
        }
        let k = (2.0 * above).sqrt();
        let first = self.steps[0].nodes[0];
        let top = (2.0 * (first[0] + momentum * first[1] - energy))
            .max(0.0)
            .sqrt();
        let (mut wave, mut slope, mut ln, mut turns) = (1.0_f64, top, 0.0, 0usize);
        for step in &self.steps {
            let [a, b] = step
                .gauss
                .map(|[v, turn]| 2.0 * (v + momentum * turn - energy));
            // Fourth order in the length of the step, at every energy.
            let h = step.h;
            let skew = 3.0_f64.sqrt() / 12.0 * h * h * (a - b);
            let mean = 0.5 * h * (a + b);
            let square = skew * skew + h * mean;
            let (even, odd) = if square > 1.0e-12 {
                let root = square.sqrt();
                (
                    rgsafemath_core::cosh_certified(root),
                    rgsafemath_core::sinh_certified(root) / root,
                )
            } else if square < -1.0e-12 {
                let root = (-square).sqrt();
                (
                    rgsafemath_core::cos_certified(root),
                    rgsafemath_core::sin_certified(root) / root,
                )
            } else {
                (1.0 + 0.5 * square, 1.0 + square / 6.0)
            };
            let next = (even + odd * skew) * wave + odd * h * slope;
            slope = odd * mean * wave + (even - odd * skew) * slope;
            turns += usize::from(next * wave < 0.0);
            wave = next;
            let size = wave.abs() + slope.abs() / k;
            if size > 1.0e60 {
                wave /= size;
                slope /= size;
                ln += rgsafemath_core::ln_certified(size);
            }
        }
        let partial = self.flat && l > 0 && self.radius > 0.0;
        let (square, free) = if partial {
            let r = k * self.radius;
            let [[sine, sine_slope], [cosine, cosine_slope]] = free_waves(l, r);
            let of_sine = wave * cosine_slope - slope / k * cosine;
            let of_cosine = sine * slope / k - sine_slope * wave;
            // The Wronskian of the two is -1.
            (of_sine.powi(2) + of_cosine.powi(2), r)
        } else {
            (wave * wave + (slope / k).powi(2), k * self.length)
        };
        let phase = std::f64::consts::PI * turns as f64
            + (rgsafemath_core::atan2_certified(wave, slope / k)).rem_euclid(std::f64::consts::PI)
            - free;
        (
            rgsafemath_core::ln_certified(4.0 * top / (k * square)) - 2.0 * ln,
            phase,
        )
    }
}

/// `x j_l(x)` and `-x y_l(x)` with their derivatives. At `l = 0` they are the
/// sine and the cosine.
fn free_waves(l: usize, x: f64) -> [[f64; 2]; 2] {
    let (mut below, mut cosine) = (
        -rgsafemath_core::sin_certified(x),
        rgsafemath_core::cos_certified(x),
    );
    for n in 0..l {
        // `below` starts as the member at -1.
        let next = (2 * n + 1) as f64 / x * cosine - below;
        below = cosine;
        cosine = next;
        if !cosine.is_finite() || cosine.abs() > 1.0e150 {
            return [[0.0; 2], [1.0e150, -1.0e150]];
        }
    }
    let cosine_slope = below - l as f64 / x * cosine;
    if x > l as f64 {
        let (mut below, mut sine) = (
            rgsafemath_core::cos_certified(x),
            rgsafemath_core::sin_certified(x),
        );
        for n in 0..l {
            let next = (2 * n + 1) as f64 / x * sine - below;
            below = sine;
            sine = next;
        }
        return [[sine, below - l as f64 / x * sine], [cosine, cosine_slope]];
    }
    // Downwards from far above, where the member that falls wins.
    let start = l + 30 + (10.0 * (l as f64).sqrt()) as usize;
    let (mut above, mut here) = (0.0_f64, 1.0e-250_f64);
    let mut kept = [0.0; 2];
    for n in (1..=start).rev() {
        let next = (2 * n + 1) as f64 / x * here - above;
        above = here;
        here = next;
        if here.abs() > 1.0e200 {
            above *= 1.0e-200;
            here *= 1.0e-200;
            kept = kept.map(|value| value * 1.0e-200);
        }
        if n == l + 1 {
            kept[0] = here;
        }
        if n == l {
            kept[1] = here;
        }
    }
    // `here` is the member at 0 and `above` that at 1.
    let one = rgsafemath_core::sin_certified(x) / x - rgsafemath_core::cos_certified(x);
    let scale = if rgsafemath_core::sin_certified(x).abs() > one.abs() {
        rgsafemath_core::sin_certified(x) / here
    } else {
        one / above
    };
    let [sine, before] = kept.map(|value| value * scale);
    [[sine, before - l as f64 / x * sine], [cosine, cosine_slope]]
}

/// The ratio of the exact to the semiclassical `N(E)` as its integral over `E`.
struct Table {
    energies: Vec<f64>,
    sums: Vec<f64>,
}

impl Table {
    fn mean(&self, from: f64, to: f64) -> f64 {
        let last = self.energies.len() - 1;
        let top = self.energies[last];
        let at = |energy: f64| {
            let energy = energy.clamp(0.0, top);
            let i = (self.energies.partition_point(|e| *e <= energy)).clamp(1, last);
            let part = (energy - self.energies[i - 1]) / (self.energies[i] - self.energies[i - 1]);
            self.sums[i - 1] + part * (self.sums[i] - self.sums[i - 1])
        };
        let (from, to) = (from.clamp(0.0, top), to.clamp(0.0, top));
        if to - from > 1.0e-9 * top {
            return (at(to) - at(from)) / (to - from);
        }
        let middle = 0.5 * (from + to);
        let i = (self.energies.partition_point(|e| *e <= middle)).clamp(1, last);
        (self.sums[i] - self.sums[i - 1]) / (self.energies[i] - self.energies[i - 1])
    }
}

/// What the two sides may differ by at the saddle, in quantum energies.
const SAME_TOP: f64 = 1.0e-3;
const VARIANTS: usize = 6;
/// Part of the quantum energy up to which a dip of the zero-point energy changes
/// nothing.
const NO_DIP: f64 = 1.0e-2;
/// What is kept of the wells of the zero-point energy, see [`Mesh::new`].
const BEST: [f64; 2] = [0.0, 1.0];
/// The best value and what else it can be.
pub(crate) type Factors = [f64; VARIANTS];

/// Both sides of the barrier.
pub(crate) struct Outside {
    best: Table,
    /// With the potential beside the barrier raised, and lowered, by what it is
    /// known to, and with the wells that the zero-point energy makes there.
    others: Vec<Table>,
    /// A mode across the path turns soft beside the barrier.
    pub soft: bool,
}

impl Outside {
    /// Largest energy of the table, in heights of the barrier. Above it the wave is
    /// semiclassical down to the well.
    pub const HIGHEST: f64 = 0.8;

    /// `level` is the lowest level of the reactants, on the scale of the
    /// stations.
    pub fn new(sides: [&Side; 2], level: f64, quantum: f64) -> Result<Self, SiError> {
        let ends = sides.map(|side| match side.end {
            End::Flat(energy) => energy,
            End::Deep => f64::NEG_INFINITY,
        });
        // The side of the reactants is the one that ends at their level.
        let [miss, other] = ends.map(|end| level - end);
        let shift = if miss.abs() <= other.abs() {
            miss
        } else {
            other
        };
        if !(shift.abs() < 0.5 * quantum) {
            return Err(SiError::runtime(
                "the path from the saddle does not end at the level of the reactants",
            ));
        }
        let [one, two] = sides.map(|side| {
            let saddle = &side.stations[0];
            [saddle.total(), saddle.held, saddle.dips]
        });
        if (one.iter().zip(two)).any(|(one, two)| (one - two).abs() > SAME_TOP * quantum) {
            return Err(SiError::runtime(
                "the two sides of the path do not have the same barrier",
            ));
        }
        let table = |doubt: f64, falls: [f64; 2]| {
            let doubt = [doubt, doubt * shift.abs()];
            let low = sides.iter().fold(f64::INFINITY, |low, side| {
                let lowest = side.stations.iter().map(Station::total);
                lowest.fold(low, f64::min)
            });
            let top = sides[0].stations[0].total();
            let fastest = (2.0 * (top - low).max(0.0)).sqrt();
            let meshes = sides.map(|side| Mesh::new(side, shift - level, doubt, falls, fastest));
            tabulate(&meshes, quantum)
        };
        let known = shift == 0.0
            && sides
                .iter()
                .all(|side| side.stations.iter().all(|one| one.doubt == 0.0));
        let mut others = Vec::new();
        if !known {
            others.extend([table(1.0, BEST)?, table(-1.0, BEST)?]);
        }
        // One curve along the path has no coupling between the states of a mode
        // across it. Such a well is too deep by what the coupling takes, so the
        // value leaves out that of a mode that goes soft, and keeps the small dip
        // of one that does not. Both go into the bar.
        let most = |read: fn(&Station) -> f64| {
            (sides.iter())
                .flat_map(|side| side.stations.iter().map(read))
                .fold(0.0, f64::max)
        };
        let soft = most(|one| one.held) > 0.0;
        if soft {
            others.extend([table(0.0, [0.5, 1.0])?, table(0.0, [1.0, 1.0])?]);
        }
        if most(|one| one.dips) > NO_DIP * quantum {
            others.push(table(0.0, [0.0, 0.0])?);
        }
        Ok(Self {
            best: table(0.0, BEST)?,
            others,
            soft,
        })
    }

    /// Mean over the energies between `from` and `to` above the level. The first
    /// is the best value, the others show how well it is known.
    pub fn mean(&self, from: f64, to: f64) -> Factors {
        let best = self.best.mean(from, to);
        let mut all = [best; VARIANTS];
        for (one, table) in all[1..].iter_mut().zip(&self.others) {
            *one = table.mean(from, to);
        }
        all
    }
}

/// The action through the barrier and what the rotation adds to it.
struct Action {
    energies: Vec<f64>,
    values: Vec<f64>,
    /// `-dW/dE`, `d²W/dE²` at the lowest of these energies.
    period: f64,
    curvature: f64,
    /// `B` averaged over the path under the barrier, at each energy.
    rotation: Vec<f64>,
}

impl Action {
    fn new(meshes: &[Mesh; 2], energies: &[f64], quantum: f64) -> Self {
        let of = |energy: f64, momentum: f64| {
            2.0 * (meshes[0].inside(energy, momentum) + meshes[1].inside(energy, momentum))
        };
        let lowest = TURNS_BACK * quantum;
        let mut kept = vec![lowest];
        kept.extend(energies.iter().copied().filter(|energy| *energy > lowest));
        let turning = meshes[0].steps[0].nodes[0][1];
        let near = |energy: f64| {
            let step = 0.1 * energy;
            let [low, here, high] = [-step, 0.0, step].map(|by| of(energy + by, 0.0));
            (
                here,
                (low - high) / (2.0 * step),
                (low - 2.0 * here + high) / (step * step),
            )
        };
        let mut rotation = Vec::new();
        let mut values = Vec::new();
        for energy in &kept {
            let (value, period, _) = near(*energy);
            values.push(value);
            rotation.push(if turning > 0.0 {
                let momentum = 0.05 * energy / turning;
                let change = of(*energy, momentum) - of(*energy, -momentum);
                change / (2.0 * momentum * period)
            } else {
                0.0
            });
        }
        let (_, period, curvature) = near(lowest);
        Self {
            energies: kept,
            values,
            period,
            curvature: curvature.max(0.0),
            rotation,
        }
    }

    fn read(&self, energy: f64, of: &[f64]) -> f64 {
        let last = self.energies.len() - 1;
        let i = (self.energies.partition_point(|e| *e <= energy)).clamp(1, last);
        let part = (energy - self.energies[i - 1]) / (self.energies[i] - self.energies[i - 1]);
        of[i - 1] + part.clamp(0.0, 1.0) * (of[i] - of[i - 1])
    }

    fn value(&self, energy: f64) -> f64 {
        let down = self.energies[0] - energy;
        if down > 0.0 {
            return self.values[0] + down * (self.period + 0.5 * self.curvature * down);
        }
        self.read(energy, &self.values)
    }
}

fn tabulate(meshes: &[Mesh; 2], quantum: f64) -> Result<Table, SiError> {
    let top = meshes[0].top();
    let highest = Outside::HIGHEST * top;
    if !(highest > quantum) || meshes.iter().any(|mesh| mesh.lowest() > highest) {
        return Err(SiError::runtime(
            "the barrier is too low for the wave beside it",
        ));
    }
    let mut grid = vec![LOWEST * quantum];
    while grid[grid.len() - 1] < highest {
        let last = grid[grid.len() - 1];
        grid.push(last * SPACING[usize::from(last > SMALL * quantum)]);
    }
    let count = grid.len();
    let action = Action::new(meshes, &grid, quantum);
    let turns = meshes[0].steps[0].nodes[0][1] > 0.0;
    // One `l` stands for the `stride` from it on, with the one in the middle.
    let semiclassical = |l: usize, stride: usize| -> Vec<f64> {
        let middle = l + stride / 2;
        let momentum = (middle * (middle + 1)) as f64;
        (0..count)
            .map(|i| {
                let (from, to) = (if i == 0 { 0.0 } else { grid[i - 1] }, grid[i]);
                let energy = 0.5 * (from + to);
                let rotation = action.read(energy, &action.rotation);
                let own = action.value(energy - momentum * rotation) - action.value(energy);
                weight(l, stride) * rgsafemath_core::exp_certified(-own) * (to - from)
            })
            .collect()
    };
    // Each wave costs more the heavier the two species are, so a sum that cannot end
    // is not begun.
    if turns && !ends(count, semiclassical) {
        return Err(endless());
    }

    // Per cell between two energies: the exact sum and the semiclassical one.
    let mut exact = vec![0.0; count];
    let mut plain = vec![0.0; count];
    let mut l = 0usize;
    let mut stride = 1usize;
    loop {
        let areas = areas(meshes, &grid, l + stride / 2);
        let mut largest = 0.0_f64;
        for (i, own) in semiclassical(l, stride).into_iter().enumerate() {
            let area = weight(l, stride) * areas[i];
            exact[i] += area;
            plain[i] += own;
            largest = largest.max(own / plain[i]);
            if exact[i] > 0.0 {
                largest = largest.max(area / exact[i]);
            }
        }
        l += stride;
        stride = (l / 12).max(1);
        if !turns || largest < LAST_TERM * stride as f64 {
            break;
        }
        if l > MOST_MOMENTUM {
            return Err(endless());
        }
    }
    let mut table = Table {
        energies: vec![0.0],
        sums: vec![0.0],
    };
    for i in 0..count {
        let width = grid[i] - table.energies[i];
        table.energies.push(grid[i]);
        table.sums.push(table.sums[i] + exact[i] / plain[i] * width);
    }
    if table.sums.iter().all(|sum| sum.is_finite()) && table.sums[count] > 0.0 {
        Ok(table)
    } else {
        Err(SiError::runtime(
            "the wave beside the barrier has no finite flux",
        ))
    }
}

fn endless() -> SiError {
    SiError::runtime("the partial waves beside the barrier do not end")
}

/// The number of states of the `stride` angular momenta from `l` on.
fn weight(l: usize, stride: usize) -> f64 {
    (l..l + stride).map(|l| (2 * l + 1) as f64).sum()
}

/// Whether the sum over the terms of `l` and its stride ends by [`MOST_MOMENTUM`] in
/// each of the `count` cells.
fn ends(count: usize, terms: impl Fn(usize, usize) -> Vec<f64>) -> bool {
    let mut sums = vec![0.0; count];
    let (mut l, mut stride) = (0, 1);
    while l <= MOST_MOMENTUM {
        let mut largest = 0.0_f64;
        for (sum, term) in sums.iter_mut().zip(terms(l, stride)) {
            *sum += term;
            largest = largest.max(term / *sum);
        }
        l += stride;
        stride = (l / 12).max(1);
        if largest < LAST_TERM * stride as f64 {
            return true;
        }
    }
    false
}

/// Integral of the flux through both sides over each cell of `grid`, over the
/// semiclassical flux at `l = 0`.
fn areas(meshes: &[Mesh; 2], grid: &[f64], l: usize) -> Vec<f64> {
    let at = |energy: f64| {
        let [one, other] = [meshes[0].flux(energy, l), meshes[1].flux(energy, l)];
        let whole = 2.0 * (meshes[0].inside(energy, 0.0) + meshes[1].inside(energy, 0.0));
        [
            rgsafemath_core::exp_certified(one.0 + other.0 + whole),
            one.1,
            other.1,
        ]
    };
    let mut from = (0.0, [0.0, f64::NAN, f64::NAN]);
    grid.iter()
        .map(|energy| {
            let to = (*energy, at(*energy));
            let area = if from.0 == 0.0 {
                0.5 * to.0 * to.1[0]
            } else {
                resolve(&at, from, to, 0)
            };
            from = to;
            area
        })
        .collect()
}

fn resolve(
    at: &impl Fn(f64) -> [f64; 3],
    from: (f64, [f64; 3]),
    to: (f64, [f64; 3]),
    depth: usize,
) -> f64 {
    let jump = (to.1[1] - from.1[1]).abs().max((to.1[2] - from.1[2]).abs());
    if depth >= MOST_HALVINGS || jump < PHASE || to.0 - from.0 < 1.0e-13 * to.0 {
        return 0.5 * (to.0 - from.0) * (from.1[0] + to.1[0]);
    }
    let middle = 0.5 * (from.0 + to.0);
    let between = (middle, at(middle));
    resolve(at, from, between, depth + 1) + resolve(at, between, to, depth + 1)
}

#[cfg(test)]
mod tests;
