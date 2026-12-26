//! Exact rate of biased wells with an open product, from the decay widths of the reactant.
//!
//! What crosses into an open product never returns, so every level of the reactant decays.
//! With its energy `E_n` and its width `Gamma_n`,
//! ```text
//! k Z_R = sum_n exp(-beta E_n) Gamma_n / hbar.
//! ```
//! A level is an eigenstate of the two coupled states with only outgoing waves in the
//! product. Its width is the flux of these waves, which has no cancellation however small it
//! is. Lengths are in `sqrt(hbar / (m omega))` and energies in `hbar omega`.

use faer::c64;
use rgsafemath_core::{exp_certified, expm1_certified};

use super::flux_side::LARGEST_DRIFT;
use super::scattering::Channels;
use super::{BiasedDoubleHarmonic, PI};
use crate::error::SiError;

/// Distances between the points of the meshes. The error of the finite differences is of
/// second order, and two meshes give its limit.
pub(super) const STEPS: [f64; 3] = [0.024, 0.012, 0.006];

/// Shifts of the end of the potentials for the error of its choice.
const END_SHIFTS: [f64; 2] = [0.5, -0.3];

/// Distance of the left wall from the turning point of the highest level, where its wave
/// function has died out, and the least distance from the well.
const DECAY: f64 = 4.0;
const LEAST_WALL: f64 = 7.0;

/// The levels end this many `1 / beta` above the crossing, plus two quanta.
pub(super) const TAIL: f64 = 14.0;

/// Largest number of levels. More are only needed when it is so hot that most of the rate is
/// from levels above the barrier, which have no width of their own.
pub(super) const MOST_LEVELS: usize = 150;

/// Largest number of inverse iterations for one level.
const MOST_ITERATIONS: usize = 60;

/// Distance of two energies below which they may be the same level, found twice.
const SAME_LEVEL: f64 = 0.05;

/// Output of [`biased_decay_width_rate`] and
/// [`predissociation_width_rate`](super::predissociation_width_rate).
#[derive(Debug, Clone, Copy)]
pub struct DecayWidthRate {
    /// Rate times the reactant partition function.
    pub rate_zr: f64,
    /// Relative change of the rate by the last refinement of the mesh.
    pub mesh_error: f64,
    /// Largest relative change of the rate when the potentials are held constant
    /// `0.5 sqrt(hbar / (m omega))` further out or 0.3 further in.
    pub end_error: f64,
    /// Estimated relative error of the sum over separate levels. A level that decays within
    /// a few vibrations is counted too much, and one that may have been found twice
    /// counts in full.
    pub level_error: f64,
    /// Position beyond which the potentials are constant. For an endothermic reaction it is
    /// on the side of the reactant.
    pub end: f64,
}

impl DecayWidthRate {
    /// Sum of the three errors.
    pub fn error(&self) -> f64 {
        self.mesh_error + self.end_error + self.level_error
    }

    /// Refuse a rate outside the range of numbers, and one with a large error.
    pub(super) fn checked(self) -> Result<Self, SiError> {
        if !self.rate_zr.is_normal() {
            return Err(SiError::value("the rate is outside the range of f64"));
        }
        if !(self.error() <= LARGEST_DRIFT) {
            return Err(SiError::runtime(format!(
                "the rate {:.2e} from the decay widths may be {:.0} % off: {:.0} % from levels that \
                 are wide or found twice, {:.0} % from the position beyond which the potentials are \
                 constant and {:.0} % from the mesh",
                self.rate_zr,
                100.0 * self.error(),
                100.0 * self.level_error,
                100.0 * self.end_error,
                100.0 * self.mesh_error
            )));
        }
        Ok(self)
    }
}

/// Exact rate `k Z_R` of biased wells with an open product: beyond the product minimum of the
/// lower adiabatic surface, both diabatic potentials are held at their values there.
///
/// This is the convention of
/// [`projected_two_channel_flux_side_rate`](super::projected_two_channel_flux_side_rate). In an
/// endothermic reaction the open well would be the higher one and would lose its zero-point
/// energy, which the lowest levels need to react. Such a reaction has the rate of the reverse
/// one times `exp(beta bias)` instead, by detailed balance.
///
/// # Errors
///
/// An inverse temperature or a coupling outside its range, a lower adiabatic surface without
/// two minima, and more than 150 levels. As [`SiError::Runtime`] an error above
/// [`LARGEST_DRIFT`]: the levels are too wide, or the rate depends on the end of the
/// potentials. The second happens at high temperature, where levels also leave on the upper
/// adiabatic surface.
pub fn biased_decay_width_rate(
    model: &BiasedDoubleHarmonic,
    beta: f64,
    delta: f64,
) -> Result<DecayWidthRate, SiError> {
    if ![beta, delta].iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(SiError::value("beta and delta must be positive and finite"));
    }
    let downhill = BiasedDoubleHarmonic {
        bias: model.bias.abs(),
        ..*model
    };
    let channels = Channels::in_units_of(&downhill, model.omega, delta);
    let bias = downhill.bias / channels.energy;
    let beta = beta * channels.energy;
    let (well, coupling) = (channels.well(), channels.coupling);
    let [reactant, product] = [-well, well].map(|x| adiabatic_minimum(well, bias, coupling, x));
    if !(reactant < product - 1e-6 * well) {
        return Err(SiError::value(format!(
            "the lower adiabatic surface has no two minima at a coupling of {delta}"
        )));
    }
    let crossing = well - 0.5 * bias / well;
    let highest = 0.5 * crossing * crossing + TAIL / beta + 2.0;
    if !(highest < MOST_LEVELS as f64) {
        return Err(SiError::value(format!(
            "the rate needs {highest:.0} levels of the reactant, more than {MOST_LEVELS}"
        )));
    }
    let open = |end: f64, step: f64| Mesh::new(&channels, end, highest, step).levels(highest);
    let sum = ThermalSum::new(beta, product, open);
    let found = DecayWidthRate {
        rate_zr: (sum.ln_rate - beta * (-model.bias / channels.energy).max(0.0)).exp()
            * model.omega,
        mesh_error: sum.mesh_error,
        end_error: sum.end_error,
        level_error: sum.level_error,
        end: product * channels.length * if model.bias < 0.0 { -1.0 } else { 1.0 },
    };
    found.checked()
}

/// The thermal sum over the widths and its errors.
pub(super) struct ThermalSum {
    pub(super) ln_rate: f64,
    pub(super) mesh_error: f64,
    pub(super) end_error: f64,
    pub(super) level_error: f64,
}

impl ThermalSum {
    /// From the levels for an end of the potentials and a step of the mesh.
    pub(super) fn new(beta: f64, end: f64, open: impl Fn(f64, f64) -> Vec<Level>) -> Self {
        let found = STEPS.map(|step| open(end, step));
        let scale = found[2]
            .iter()
            .map(|level| level.energy)
            .fold(f64::INFINITY, f64::min);
        let part = |level: &Level| exp_certified(-beta * (level.energy - scale)) * level.width;
        let sum = |levels: &[Level]| levels.iter().map(part).sum::<f64>();
        let limit = |coarse: f64, fine: f64| fine + (fine - coarse) / 3.0;
        let [coarse, middle, fine] = [0, 1, 2].map(|i| sum(&found[i]));
        let (rough, rate) = (limit(coarse, middle), limit(middle, fine));
        let end_error = END_SHIFTS
            .map(|shift| {
                let shifted = [0, 1].map(|i| sum(&open(end + shift, STEPS[i])));
                (limit(shifted[0], shifted[1]) / rough - 1.0).abs()
            })
            .into_iter()
            .fold(0.0, f64::max);
        Self {
            ln_rate: rate.ln() - beta * scale,
            mesh_error: (rough / rate - 1.0).abs(),
            end_error,
            level_error: level_error(&found[2], part) / fine,
        }
    }
}

/// Minimum of the lower adiabatic surface nearest to the well at `start`.
///
/// Its slope is `x - x0 h / hypot(h, D)` with half the difference `h = x x0 + bias / 2` of the
/// diabatic potentials. The second term grows with `x`, so the iteration goes from a well
/// towards the crossing and stops at the first zero.
fn adiabatic_minimum(well: f64, bias: f64, coupling: f64, start: f64) -> f64 {
    let mut x = start;
    for _ in 0..100_000 {
        let half = x * well + 0.5 * bias;
        let next = well * half / half.hypot(coupling);
        if (next - x).abs() <= 1e-14 * well {
            break;
        }
        x = next;
    }
    x
}

/// Relative error of the rate from levels that are not separate, times the rate.
///
/// A particle that tries the barrier once in a period and crosses with the probability `T`
/// has the rate `T omega / 2 pi`, and the width `-ln(1 - T) omega / 2 pi`. The distance between
/// two levels gives the frequency.
pub(super) fn level_error(levels: &[Level], part: impl Fn(&Level) -> f64) -> f64 {
    let error = |(i, level): (usize, &Level)| {
        let twice = |other: &Level| (other.energy - level.energy).abs() < SAME_LEVEL;
        if !level.converged || levels[..i].iter().any(twice) {
            return part(level);
        }
        let exponent = 2.0 * PI * level.width / level.spacing;
        let crossed = if exponent > 0.0 {
            -expm1_certified(-exponent) / exponent
        } else {
            1.0
        };
        part(level) * (1.0 - crossed)
    };
    levels.iter().enumerate().map(error).sum()
}

/// A level of the reactant that decays.
#[derive(Debug, Clone, Copy)]
pub(super) struct Level {
    pub(super) energy: f64,
    pub(super) width: f64,
    /// Distance to the next levels, in units of the frequency.
    pub(super) spacing: f64,
    pub(super) converged: bool,
}

pub(super) type Pair = [c64; 2];

/// The two states on equidistant points, from a wall behind the reactant to the end of the
/// potentials.
pub(super) struct Mesh {
    /// Distance of a point from the reactant well.
    pub(super) from_well: Vec<f64>,
    pub(super) potentials: Vec<[f64; 2]>,
    pub(super) coupling: f64,
    pub(super) step: f64,
    /// Adiabatic energies at the end, and the states as rows.
    channels: [f64; 2],
    states: [[f64; 2]; 2],
}

impl Mesh {
    fn new(channels: &Channels, end: f64, highest: f64, step: f64) -> Self {
        let wall = LEAST_WALL.max((2.0 * highest).sqrt() + DECAY);
        Self::between(channels, -channels.well(), wall, end, step)
    }

    /// Mesh from a wall in the distance `wall` behind the reactant `well` to `end`.
    pub(super) fn between(channels: &Channels, well: f64, wall: f64, end: f64, step: f64) -> Self {
        let length = end - well + wall;
        let points = (length / step).round();
        let step = length / points;
        let from_well: Vec<f64> = (1..=points as usize)
            .map(|i| i as f64 * step - wall)
            .collect();
        let potentials = from_well
            .iter()
            .map(|d| channels.potentials(d + well))
            .collect();
        let (energies, columns) = channels.adiabatic(end);
        Self {
            from_well,
            potentials,
            coupling: channels.coupling,
            step,
            channels: energies,
            states: [0, 1].map(|k| [columns[0][k], columns[1][k]]),
        }
    }

    /// Number of levels of the reactant alone below `energy`, the number of negative pivots.
    pub(super) fn reactant_levels_below(&self, energy: f64) -> usize {
        let unit = 2.0 * self.step * self.step;
        let mut pivot = f64::INFINITY;
        let negative = |[v0, _]: &&[f64; 2]| {
            pivot = 2.0 + unit * (v0 - energy) - 1.0 / pivot;
            pivot < 0.0
        };
        self.potentials.iter().filter(negative).count()
    }

    /// Values of a wave function of this mesh at the points of another one with the same wall.
    pub(super) fn interpolate(&self, wave: &[Pair], other: &Self) -> Vec<Pair> {
        let zero = [c64::new(0.0, 0.0); 2];
        let first = self.from_well[0];
        let at = |d: &f64| {
            // The wall is one step before the first point.
            let place = ((d - first) / self.step + 1.0).max(0.0);
            let i = (place as usize).min(wave.len() - 1);
            let share = (place - i as f64).min(1.0);
            let left = if i == 0 { zero } else { wave[i - 1] };
            let right = wave[i];
            [0, 1].map(|a| left[a] * (1.0 - share) + right[a] * share)
        };
        other.from_well.iter().map(at).collect()
    }

    /// The levels that the harmonic ones of the reactant below `highest` lead to.
    fn levels(&self, highest: f64) -> Vec<Level> {
        let ground = self.from_well.iter().map(|d| (-0.5 * d * d).exp());
        let mut state: Vec<f64> = ground.collect();
        let mut below = vec![0.0; state.len()];
        let mut out = Vec::new();
        for n in 0.. {
            if n as f64 + 0.5 > highest {
                break;
            }
            out.push(self.level(n as f64 + 0.5, &state));
            let (up, down) = (
                (2.0 / (n + 1) as f64).sqrt(),
                (n as f64 / (n + 1) as f64).sqrt(),
            );
            let points = self.from_well.iter().zip(&state).zip(&below);
            let above = points.map(|((d, a), b)| up * d * a - down * b).collect();
            below = std::mem::replace(&mut state, above);
        }
        out
    }

    /// The level that one of the reactant alone leads to, from its energy in the second order of
    /// the coupling.
    fn level(&self, harmonic: f64, state: &[f64]) -> Level {
        let square: f64 = state.iter().map(|a| a * a).sum();
        let shift = state.iter().zip(&self.potentials).map(|(a, [v0, v1])| {
            let gap = v0 - v1;
            a * a * gap.signum() / gap.hypot(2.0 * self.coupling)
        });
        let shift = self.coupling * self.coupling * shift.sum::<f64>() / square;
        let energy = c64::new(harmonic + shift, 0.0);
        let zero = c64::new(0.0, 0.0);
        let wave = state.iter().map(|&a| [c64::new(a, 0.0), zero]).collect();
        self.converge(energy, wave).0
    }

    /// Inverse iteration with the quotient of Rayleigh. The level, its complex energy and its
    /// wave function.
    pub(super) fn converge(&self, start: c64, mut wave: Vec<Pair>) -> (Level, c64, Vec<Pair>) {
        let zero = c64::new(0.0, 0.0);
        let mut energy = start;
        normalize(&mut wave);
        let tolerance = 4.0 * f64::EPSILON / (self.step * self.step);
        let mut converged = false;
        let product = |a: &[Pair], b: &[Pair]| -> c64 {
            let terms = a.iter().zip(b).map(|(a, b)| a[0] * b[0] + a[1] * b[1]);
            terms.fold(zero, |sum, term| sum + term)
        };
        for _ in 0..MOST_ITERATIONS {
            let source = self.weighted(energy, &wave);
            let next = self.solve(energy, &source);
            let square = product(&next, &self.weighted(energy, &next));
            let change = product(&next, &source) / square;
            let size: f64 = next.iter().flatten().map(|a| a.norm_sqr()).sum();
            energy += change;
            wave = next;
            normalize(&mut wave);
            if !(energy.re.is_finite() && energy.im.is_finite()) {
                break;
            }
            // Rounding moves the energy of a wide level by more, because its state is nearly
            // orthogonal to itself.
            if change.norm() * (square.norm() / size).min(1.0) <= tolerance {
                converged = true;
                break;
            }
        }
        let last = wave[wave.len() - 1];
        let real = c64::new(energy.re, 0.0);
        let open = self.channels.iter().zip(&self.states);
        let open = open.filter(|(potential, _)| energy.re > **potential);
        let flux = open.map(|(potential, [a, b])| {
            let amplitude = last[0] * *a + last[1] * *b;
            self.outgoing(real, *potential).im * amplitude.norm_sqr()
        });
        let width = flux.sum::<f64>() / (self.step * self.step);
        let level = Level {
            energy: energy.re,
            width,
            spacing: 1.0,
            converged: converged && width.is_finite(),
        };
        (level, energy, wave)
    }

    /// The derivative of `energy - H` with the energy, times `wave`. The outgoing wave at the end
    /// depends on the energy too, and for a wide level this part is large.
    fn weighted(&self, energy: c64, wave: &[Pair]) -> Vec<Pair> {
        let mut out = wave.to_vec();
        let last = wave[wave.len() - 1];
        let end = out.len() - 1;
        for (potential, [a, b]) in self.channels.iter().zip(&self.states) {
            let factor = self.outgoing(energy, *potential);
            // The two factors are each other's inverse, so their difference is twice the root.
            let slope = -factor / (factor - 1.0 / factor);
            let amplitude = (last[0] * *a + last[1] * *b) * slope;
            out[end][0] += amplitude * *a;
            out[end][1] += amplitude * *b;
        }
        out
    }

    /// Factor from one point to the next of the outgoing or decaying wave behind the end.
    fn outgoing(&self, energy: c64, potential: f64) -> c64 {
        let cosine = 1.0 - (energy - potential) * (self.step * self.step);
        let root = (cosine * cosine - 1.0).sqrt();
        let [one, other] = [cosine + root, cosine - root];
        // Above the potential both have about the size 1, and the outgoing one turns forwards.
        let forwards = if energy.re > potential {
            one.im > other.im
        } else {
            one.norm_sqr() < other.norm_sqr()
        };
        if forwards {
            one
        } else {
            other
        }
    }

    /// Solve `(H - energy) out = wave` up to a factor, by elimination from the reactant to
    /// the product.
    fn solve(&self, energy: c64, wave: &[Pair]) -> Vec<Pair> {
        // In units of the kinetic term between two points.
        let unit = 2.0 * self.step * self.step;
        let coupling = c64::new(unit * self.coupling, 0.0);
        let last = wave.len() - 1;
        let mut inverses = Vec::with_capacity(wave.len());
        let mut sides: Vec<Pair> = Vec::with_capacity(wave.len());
        for (j, (potential, value)) in self.potentials.iter().zip(wave).enumerate() {
            let diagonal = potential.map(|v| (v - energy) * unit + 2.0);
            let mut block = [[diagonal[0], coupling], [coupling, diagonal[1]]];
            let mut side = *value;
            if let (Some(before), Some(from)) = (inverses.last(), sides.last()) {
                let carried = times(before, from);
                for a in 0..2 {
                    side[a] += carried[a];
                    for b in 0..2 {
                        block[a][b] -= before[a][b];
                    }
                }
            }
            if j == last {
                for (state, potential) in self.states.iter().zip(self.channels) {
                    let factor = self.outgoing(energy, potential);
                    for a in 0..2 {
                        for b in 0..2 {
                            block[a][b] -= factor * (state[a] * state[b]);
                        }
                    }
                }
            }
            inverses.push(inverse(&block));
            sides.push(side);
        }
        let mut out = sides;
        for j in (0..=last).rev() {
            if j < last {
                let next = out[j + 1];
                for a in 0..2 {
                    out[j][a] += next[a];
                }
            }
            out[j] = times(&inverses[j], &out[j]);
        }
        for value in out.iter_mut().flatten() {
            *value *= unit;
        }
        out
    }
}

/// Size of the overlap of two states, without complex conjugation as for all states that decay.
pub(super) fn overlap(a: &[Pair], b: &[Pair]) -> f64 {
    let product = |a: &[Pair], b: &[Pair]| -> c64 {
        let terms = a.iter().zip(b).map(|(a, b)| a[0] * b[0] + a[1] * b[1]);
        terms.fold(c64::new(0.0, 0.0), |sum, term| sum + term)
    };
    product(a, b).norm() / (product(a, a).norm() * product(b, b).norm()).sqrt()
}

fn normalize(wave: &mut [Pair]) {
    let square: f64 = wave.iter().flatten().map(|a| a.norm_sqr()).sum();
    let factor = square.sqrt().recip();
    for value in wave.iter_mut().flatten() {
        *value *= factor;
    }
}

fn times(matrix: &[Pair; 2], vector: &Pair) -> Pair {
    matrix.map(|row| row[0] * vector[0] + row[1] * vector[1])
}

fn inverse(m: &[Pair; 2]) -> [Pair; 2] {
    let scale = c64::new(1.0, 0.0) / (m[0][0] * m[1][1] - m[0][1] * m[1][0]);
    [
        [m[1][1] * scale, -m[0][1] * scale],
        [-m[1][0] * scale, m[0][0] * scale],
    ]
}
