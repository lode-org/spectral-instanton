//! Exact rate of a bond that breaks through its crossing, from the decay widths of its levels.
//!
//! The flux-side value of [`exact_predissociation_rate`](super::exact_predissociation_rate) is
//! read at a time at which a wide level is already partly empty. The widths have no time.

use faer::c64;
use rgsafemath_core::{exp_certified, expm1_certified};

use super::decay::{
    level_error, overlap, DecayWidthRate, Level, Mesh, Pair, ThermalSum, MOST_LEVELS, STEPS, TAIL,
};
use super::flux_side::LARGEST_DRIFT;
use super::model::{GeneralizedNaModel, Reduced};
use super::predissociation::Predissociation;
use super::scattering::Channels;
use super::PI;
use crate::error::SiError;

/// The curves end where their first two derivatives are below this, in units of the harmonic
/// frequency and length of the bond.
const FLAT: f64 = 1e-4;

/// Height of both curves above the highest level at the wall behind the bond, and the
/// distance to the wall from there.
const WALL_HEIGHT: f64 = 40.0;
const BEHIND_WALL: f64 = 1.0;

/// Distance between two positions in the searches for the ends, and their largest number.
const SEARCH_STEP: f64 = 0.1;
const MOST_POSITIONS: usize = 5000;

/// First and largest step of the coupling, and the smallest one before a level counts as lost.
const FIRST_STEP: f64 = 0.01;
const LARGEST_STEP: f64 = 0.05;
const SMALLEST_STEP: f64 = 1e-5;

/// Least overlap of a level with itself at the last coupling or on the last mesh.
const LEAST_OVERLAP: f64 = 0.95;

/// Width above which the imaginary part of the energy has no visible rounding error.
const RESOLVED_WIDTH: f64 = 1e-6;

/// A level that is followed.
#[derive(Clone)]
struct Followed {
    level: Level,
    energy: c64,
    wave: Vec<Pair>,
}

/// The levels at a coupling on the way to that of the rate.
struct Stage {
    coupling: f64,
    levels: Vec<Level>,
}

/// The bond in units of its harmonic frequency.
struct Bond<'a> {
    model: &'a Predissociation,
    omega: f64,
    minimum: f64,
    wall: f64,
    highest: f64,
}

impl Bond<'_> {
    fn mesh(&self, coupling: f64, end: f64, step: f64) -> Mesh {
        let channels = Channels::in_units_of(self.model, self.omega, coupling);
        let wall = self.minimum - self.wall;
        Mesh::between(&channels, self.minimum, wall, end, step)
    }

    /// The levels of the bound curve alone. Each has its own number of nodes, so none is missed
    /// or found twice.
    fn uncoupled(&self, end: f64) -> Vec<Followed> {
        let mesh = self.mesh(0.0, end, STEPS[0]);
        let count = mesh.reactant_levels_below(self.highest);
        let level = |n: usize| {
            let (mut low, mut high) = (0.0, self.highest);
            while high - low > 1e-10 * self.highest {
                let middle = 0.5 * (low + high);
                if mesh.reactant_levels_below(middle) > n {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            let one = [c64::new(1.0, 0.0), c64::new(0.0, 0.0)];
            follow(&mesh, c64::new(high, 0.0), vec![one; mesh.from_well.len()])
        };
        (0..count).map(level).collect()
    }

    /// Follow the levels from the uncoupled bond to `coupling`.
    fn stages(&self, coupling: f64, end: f64) -> (Vec<Followed>, Vec<Stage>) {
        let unit = self.model.hbar() * self.omega;
        let mut now = self.uncoupled(end);
        let mut stages = Vec::new();
        let (mut at, mut step) = (0.0, FIRST_STEP * unit);
        while at < coupling && !now.is_empty() {
            let next = if at + step < coupling {
                at + step
            } else {
                coupling
            };
            let mesh = self.mesh(next, end, STEPS[0]);
            let mut moved = Vec::with_capacity(now.len());
            for old in &now {
                // A lost level keeps its last width, and all of it is error.
                if !old.level.converged {
                    moved.push(old.clone());
                    continue;
                }
                let new = follow(&mesh, old.energy, old.wave.clone());
                if !(new.level.converged && overlap(&new.wave, &old.wave) > LEAST_OVERLAP) {
                    break;
                }
                moved.push(new);
            }
            if moved.len() < now.len() {
                if step > SMALLEST_STEP * unit {
                    step *= 0.5;
                    continue;
                }
                now[moved.len()].level.converged = false;
                continue;
            }
            now = moved;
            at = next;
            step = (1.5 * step).min(LARGEST_STEP * unit);
            stages.push(Stage {
                coupling: at,
                levels: spaced(now.iter().map(|one| one.level).collect()),
            });
        }
        (now, stages)
    }
}

fn follow(mesh: &Mesh, start: c64, wave: Vec<Pair>) -> Followed {
    let (mut level, energy, wave) = mesh.converge(start, wave);
    // A wide level has a complex wave number at the end, which its flux leaves out.
    if -2.0 * energy.im > RESOLVED_WIDTH {
        level.width = -2.0 * energy.im;
    }
    Followed {
        level,
        energy,
        wave,
    }
}

/// Give each level the mean distance to its neighbours.
fn spaced(mut levels: Vec<Level>) -> Vec<Level> {
    let energies: Vec<f64> = levels.iter().map(|level| level.energy).collect();
    let last = energies.len().saturating_sub(1);
    for (i, level) in levels.iter_mut().enumerate().filter(|_| last > 0) {
        let (below, above) = (i.saturating_sub(1), (i + 1).min(last));
        let distance = (energies[above] - energies[below]).abs() / (above - below) as f64;
        level.spacing = distance.max(f64::MIN_POSITIVE);
    }
    levels
}

/// Part of the rate that levels count too much because they are wide.
fn excess(levels: &[Level], beta: f64) -> f64 {
    let energies = levels.iter().map(|level| level.energy);
    let scale = energies.fold(f64::INFINITY, f64::min);
    let part = |level: &Level| exp_certified(-beta * (level.energy - scale)) * level.width;
    let sum: f64 = levels.iter().map(part).sum();
    if sum > 0.0 {
        level_error(levels, part) / sum
    } else {
        0.0
    }
}

/// Coupling from which on [`excess`] is above [`LARGEST_DRIFT`].
fn onset(stages: &[Stage], beta: f64) -> Option<f64> {
    let values: Vec<f64> = stages.iter().map(|at| excess(&at.levels, beta)).collect();
    let first = values.iter().position(|&value| value > LARGEST_DRIFT)?;
    let before = first.checked_sub(1);
    let (from, low) = before.map_or((0.0, 0.0), |i| (stages[i].coupling, values[i]));
    let share = (LARGEST_DRIFT - low) / (values[first] - low);
    Some(from + share * (stages[first].coupling - from))
}

/// Exact rate `k Z_R` of the decay of a bond, `sum_n exp(-beta E_n) Gamma_n / hbar` over its
/// levels with the energies `E_n` and widths `Gamma_n`.
///
/// Each level is followed from the bound curve alone to the coupling `delta`. The levels end
/// at the dissociation limit of the bound curve. Energies above it are part of the error.
///
/// # Errors
///
/// An inverse temperature or a coupling outside its range, a bound curve without a minimum or
/// with more than 150 levels, and curves that do not become constant. As
/// [`SiError::Runtime`] an error above [`LARGEST_DRIFT`]. When the levels decay about as fast
/// as they vibrate, a level has no single rate, and the message has the coupling at which this
/// starts.
pub fn predissociation_width_rate(
    model: &Predissociation,
    beta: f64,
    delta: f64,
) -> Result<DecayWidthRate, SiError> {
    let system = Reduced::new(model, beta, delta)?;
    let well = system
        .reactant_well()
        .ok_or_else(|| SiError::value("the bound curve has no minimum"))?;
    let omega = well.frequency / system.time;
    let channels = Channels::in_units_of(model, omega, delta);
    let (length, energy) = (channels.length, channels.energy);
    let scaled = beta * energy;
    let limit = model.dissociation() / energy;
    let crossing = channels.potentials(0.0)[0];
    let highest = limit.min(crossing + TAIL / scaled + 2.0);
    let minimum = model.x_reactant_guess() / length;
    let positions =
        |sign: f64| (1..=MOST_POSITIONS).map(move |i| minimum + sign * SEARCH_STEP * i as f64);
    let closed = |x: f64| {
        let values = channels.potentials(x);
        values.iter().all(|&v| v > highest + WALL_HEIGHT)
    };
    let wall = positions(-1.0)
        .find(|&x| closed(x))
        .ok_or_else(|| SiError::value("the bound curve does not rise behind its minimum"))?
        - BEHIND_WALL;
    let flat = |x: f64| {
        let x = x * length;
        [model.v0_jet(x), model.v1_jet(x)].iter().all(|jet| {
            jet.1.abs() * length < FLAT * energy && jet.2.abs() * length * length < FLAT * energy
        })
    };
    let end = positions(1.0)
        .find(|&x| x > 0.0 && flat(x))
        .ok_or_else(|| SiError::value("the curves do not become constant at a large distance"))?;
    let bond = Bond {
        model,
        omega,
        minimum,
        wall,
        highest,
    };
    let count = bond.mesh(0.0, end, STEPS[0]).reactant_levels_below(highest);
    if count == 0 || count > MOST_LEVELS {
        return Err(SiError::value(format!(
            "the rate needs {count} levels of the bond, not 1 to {MOST_LEVELS}"
        )));
    }
    let (followed, stages) = bond.stages(delta, end);
    let start = bond.mesh(delta, end, STEPS[0]);
    let open = |to: f64, step: f64| {
        let mesh = bond.mesh(delta, to, step);
        let level = |old: &Followed| {
            let guess = start.interpolate(&old.wave, &mesh);
            let new = follow(&mesh, old.energy, guess.clone());
            let mut level = new.level;
            level.converged &= old.level.converged && overlap(&new.wave, &guess) > LEAST_OVERLAP;
            level
        };
        spaced(followed.iter().map(level).collect())
    };
    let sum = ThermalSum::new(scaled, end, open);
    let crossed = |level: &Level| -expm1_certified(-2.0 * PI * level.width / level.spacing);
    let most = stages.last().map_or(0.0, |last| {
        last.levels.iter().map(crossed).fold(0.0, f64::max)
    });
    let above = most * (-scaled * limit - sum.ln_rate).exp() / (2.0 * PI * scaled);
    let found = DecayWidthRate {
        rate_zr: sum.ln_rate.exp() * omega,
        mesh_error: sum.mesh_error,
        end_error: sum.end_error,
        level_error: sum.level_error + above,
        end: end * length,
    };
    if sum.level_error > LARGEST_DRIFT {
        let last = stages.last().map_or(&[][..], |last| &last.levels);
        let kept: Vec<Level> = last.iter().filter(|one| one.converged).copied().collect();
        if kept.len() < last.len() && excess(&kept, scaled) <= LARGEST_DRIFT {
            return Err(SiError::runtime(format!(
                "{} of the {} levels of the bond could not be followed to this coupling, and \
                 {:.0} % of the rate may be wrong",
                last.len() - kept.len(),
                last.len(),
                100.0 * sum.level_error
            )));
        }
        let start = onset(&stages, scaled).unwrap_or(delta);
        return Err(SiError::runtime(format!(
            "the levels of the bond decay about as fast as they vibrate or faster, so there is \
             no single exact rate: with at most one decay in each vibration it is {:.0} % \
             smaller than the sum of the widths. At this temperature this starts at a coupling \
             of about {start:.2e}",
            100.0 * sum.level_error
        )));
    }
    found.checked()
}
