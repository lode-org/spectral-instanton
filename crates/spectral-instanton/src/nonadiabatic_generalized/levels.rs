//! Rate of a cold reactant from its vibrational levels.
//!
//! A path with little energy above the wells stands for one or two levels of the reactant, and
//! an integral over its energy does not give their sum. Every level `n` of the reactant decays into
//! the product with a width, and
//! ```text
//! k Z_R = sum_n Gamma_n exp(-beta E_n) / hbar.
//! ```
//! The product is open: its potential is constant beyond the minimum of the lower adiabatic
//! surface. When the product well is the higher one, its levels react instead. By detailed balance
//! both directions have the same `k Z_R`.
//!
//! `E_n` and `Gamma_n` belong to an eigenstate of both coupled states with an outgoing wave in the
//! product, see [`super::decay`]. It is followed in small steps from the level of the uncoupled
//! reactant to the full coupling, so the rate has every order of the coupling and nothing is fitted.
//!
//! A level that decays within a vibration is no longer separate from its neighbours. It counts at
//! most as one passage in each period, and the distance to that is an error of the rate. Where a
//! strong coupling leaves no level at all, every passage counts, with half of it as the error.
//!
//! A reactant that is open too has the levels of a wide box, which no coupling moves, and those that
//! the coupling pulls below its edge. Its rate has only the second order of the coupling,
//! ```text
//! k Z_R = sum_n Gamma_n G_n exp(-beta E_n) / hbar,
//! Gamma_n = 2 pi Delta^2 |<n | chi(E_n)>|^2,
//! ```
//! with the product wave `chi`, in states that are [`lowered`] in their wells. The growth
//! `G_n = B(d') exp(-W(E_n) / hbar) / (2 pi d exp(-W_0(E_n) / hbar))` is that of [`super::growth`]
//! at the energy of the level, with the action `W` of the closed orbit on the lower adiabatic
//! surface and `W_0` of that on the lowered states. It is 1 for a level above the barrier.

use faer::c64;

use super::bond_decay::spaced;
use super::decay::{trail, Followed, Level as CoupledLevel, Mesh as CoupledMesh};
use super::growth::{graded, half_gaps, lowered, path_rate, Barrier, PathRate, CLOSE_ENERGY_RATIO};
use super::scattering::adiabatic;
use super::model::{GeneralizedNaModel, Reduced};
use super::{
    GeneralizedLobattoOptions, GeneralizedNaRate, GeneralizedNaRefusal, LARGEST_LEVEL_COUPLING,
    LEAST_ENERGY_RATIO, PI, RateWay,
};

/// Distances between the points of the meshes in units of `sqrt(hbar / (m omega))`. The error of
/// the finite differences is of second order, and two meshes give its limit.
const STEPS: [f64; 2] = [0.024, 0.012];

/// Largest step times the wave number of the product.
const LARGEST_PHASE: f64 = 0.15;

/// The levels end this far above the crossing, in units of `1 / beta` and of a quantum.
const TAIL: [f64; 2] = [14.0, 2.0];

/// Exponent of a wave function below which it has died out.
const DIED_OUT: f64 = 20.0;

/// Width of the box for an open reactant, and farthest end of a potential that falls for ever.
const BOX: f64 = 60.0;
const FARTHEST_END: f64 = 80.0;

/// Change of the lower adiabatic surface over one unit of length that does not matter, in quanta and
/// for a speed of one. It grows with the third power of the speed, as the reflection falls.
const FLAT: f64 = 3e-3;

/// The reactant potential is cut at `CUT` quanta above the highest level, and so is the product of
/// an open reactant. The product of a closed one is cut at `HIGH` quanta. The coupling moves a level
/// by its square over the height of the product there, so a low cut would move it too far.
const CUT: f64 = 40.0;
const HIGH: f64 = 1e8;

const MOST_LEVELS: usize = 400;

/// Parts of the error for [`LevelSum::uncertain`], up to a largest one, and for the logarithm of
/// the growth, and the error of the energies and widths.
const UNCERTAIN_ERROR: f64 = 0.5;
const LARGEST_UNCERTAIN_ERROR: f64 = 0.125;
const GROWTH_ERROR: f64 = 0.04;
const LEAST_ERROR: f64 = 0.01;

/// Logarithm of the ratio of two counts of the decays, see [`GeneralizedNaRate::other_counts`], up
/// to which there is one exact rate.
const ONE_RATE: f64 = 0.05;

/// Part of the error for the depth of the lowered well over `1 / beta`, times a quantum over the
/// gap to the other state. The rate was up to 0.8 times the exact one in the cold by about this.
const LOWERING_ERROR: f64 = 0.65;

/// Part of the reaction over the top of the lower surface or close below it from which the levels
/// replace a growth, and between which both are computed.
const LOW_BARRIER: f64 = 0.2;
const CLOSE_LOW_BARRIER: [f64; 2] = [0.1, 0.3];

/// Distance of two complex energies, in quanta, below which they are one level.
const SAME: f64 = 1e-6;

/// A level is no level any more with more decays in each vibration, or with a smaller part of its
/// norm before the top, and the error of what stands for it.
const WIDE: f64 = 4.0;
const LEAST_SHARE: f64 = 0.5;
const LOST_ERROR: f64 = 0.5;

/// Part of the largest term below which a level does not matter.
const NEGLIGIBLE: f64 = 1e-6;

/// The sum over the levels.
#[derive(Debug, Clone, Copy)]
pub(super) struct LevelSum {
    /// `ln` of the rate in reduced units.
    pub(super) ln_rate: f64,
    /// The rate over that with the widths and energies of second order in the coupling.
    pub(super) growth: f64,
    /// Part of the levels above the barrier, plus `exp(-W)` of every other one with its share. A
    /// level counts less where its hop is close to the golden rule, which needs no barrier.
    pub(super) uncertain: f64,
    /// Part of the rate that separate levels do not settle: what their widths add to one passage
    /// in a period, half of what passes where a strong coupling leaves no levels, and energies
    /// above the dissociation of the reactant.
    pub(super) unresolved: f64,
    /// See [`GeneralizedNaRate::other_counts`].
    pub(super) other_counts: Option<[f64; 2]>,
    /// Number of levels with an equal share that the sum stands for.
    pub(super) number: f64,
    /// Coupling in vibrational quanta of the reactant.
    pub(super) quanta: f64,
    /// Whether the sum has only the second order of the coupling and no test at a strong one. This
    /// is an open reactant whose product is no mirror image.
    untested: bool,
    /// Relative errors of an open reactant, by the second order of the energies and widths and by
    /// the lowered wells. The levels of a closed one have every order.
    pub(super) order_errors: [f64; 2],
    /// Relative change of the rate from the last mesh to the limit.
    pub(super) mesh_error: f64,
}

/// The record of a reaction without a rate from a path.
fn without_path(system: &Reduced) -> GeneralizedNaRate {
    GeneralizedNaRate {
        rate_zr: f64::NAN,
        growth: None,
        growth_error: None,
        other_counts: None,
        other_change: None,
        other_way: None,
        levels: None,
        path_refusal: None,
        correction: None,
        correction_left: None,
        c0_total: f64::NAN,
        x_alpha_star: f64::NAN,
        crossing: system.centre(),
        rate_nn: f64::NAN,
        rate_ne_en: f64::NAN,
        rate_ee: f64::NAN,
        frac_nn: f64::NAN,
        frac_ne_en: f64::NAN,
        frac_ee: f64::NAN,
        neglected_fraction: f64::NAN,
        unknown_fraction: f64::NAN,
        action_margin: f64::NAN,
        expansion_change: None,
        energy_ratio: None,
        product_energy_ratio: None,
        next_order: None,
        residual: f64::NAN,
        paths: Vec::new(),
        refused: Vec::new(),
        elems_per_panel: 0,
        mesh_error: None,
        position_error: None,
        surface_change: None,
        time_error: 0.0,
        theory_error: 0.0,
        return_excess: None,
        pot_evals: 0,
        hess_evals: 0,
        quad_nodes_per_instanton: 0,
    }
}

/// `None` without a well for the reactant, without a barrier on the lower surface and with more
/// than [`MOST_LEVELS`] levels.
pub(super) fn level_sum(system: &Reduced, rule: &[(f64, f64)]) -> Option<LevelSum> {
    let barriers = [true, false].map(|weak| Barrier::new(*system, weak, rule));
    let [Some(weak), Some(strong)] = barriers else {
        return None;
    };
    let range = Range::new(system, &strong)?;
    if !range.open {
        return range.followed_sum(&strong);
    }
    let weak = weak.with_lowered_wells();
    let [coarse, fine] = STEPS.map(|step| range.sum(system, [&weak, &strong], step));
    let (coarse, fine) = (coarse?, fine?);
    let change = (fine.ln_rate - coarse.ln_rate) / 3.0;
    Some(LevelSum {
        ln_rate: fine.ln_rate + change,
        mesh_error: change.abs(),
        ..fine
    })
}

/// Reactant and product potential of the direction in which the reaction runs downhill, as
/// functions of the distance from the crossing towards the product.
struct Range<'a> {
    system: &'a Reduced<'a>,
    /// -1 when the product reacts.
    side: f64,
    /// Energy of a quantum of the well.
    quantum: f64,
    /// Energy of the highest level.
    highest: f64,
    /// First and last place of the mesh, and the one beyond which the product is constant.
    wall: f64,
    last: f64,
    end: f64,
    /// Whether the wall stands in a potential that has no end.
    open: bool,
    /// Of the reactant and of the product of this direction.
    half_gaps: [f64; 2],
    fastest: f64,
}

/// One level of the reactant.
struct Level {
    energy: f64,
    wave: Vec<f64>,
}

struct Mesh {
    step: f64,
    reactant: Vec<f64>,
    product: Vec<f64>,
}

impl<'a> Range<'a> {
    fn new(system: &'a Reduced<'a>, barrier: &Barrier) -> Option<Self> {
        let [left, right] = system.wells;
        let value = |state: usize, x: f64| system.states(x)[state][0];
        let crossing = value(0, 0.0);
        let [_, slope, stiffness] = system.states(right)[1];
        let closed = value(1, right + (right - left)) > crossing;
        let well = stiffness > 0.0 && slope.abs() < 1e-6 * stiffness * system.span();
        let uphill = well && closed && value(1, right) > value(0, left);
        let mut half_gaps = half_gaps(system);
        let (side, place, quantum) = if uphill {
            half_gaps.reverse();
            (-1.0, -right, stiffness.sqrt())
        } else {
            let well = system.reactant_well()?;
            (1.0, left, well.frequency)
        };
        let length = quantum.sqrt().recip();
        let mut out = Self {
            system,
            side,
            quantum,
            highest: crossing + TAIL[0] + TAIL[1] * quantum,
            wall: place,
            last: 0.0,
            end: f64::INFINITY,
            open: false,
            half_gaps,
            fastest: 0.0,
        };
        let step = 0.05 * length;
        let decay = |x: f64| step * (2.0 * (out.potentials(x)[0] - out.highest).max(0.0)).sqrt();
        let died_out = |from: f64, step: f64, most: f64| {
            let steps = (most * length / step.abs()) as usize;
            let mut exponent = 0.0;
            (1..=steps).map(|i| from + i as f64 * step).find(|&x| {
                exponent += decay(x);
                exponent > DIED_OUT
            })
        };
        let wall = died_out(place, -step, BOX);
        let last = died_out(0.0, step, FARTHEST_END).unwrap_or(FARTHEST_END * length);
        // On its way down to a product without a well, a strong coupling can leave a dent in the
        // lower surface at the crossing. The product does not end there. The equal wells that are open
        // have their minimum at the edge of the flat part, where `well` is false.
        let ends = well || wall.is_none();
        let end = barrier.minimum(side).filter(|_| ends).map(|x| side * x);
        let lower = |x: f64| adiabatic(out.potentials(x), system.coupling).0[0];
        let slowest = barrier.lowest(-side) + 0.5 * quantum;
        let flat = |x: &f64| {
            let speed = (2.0 * (slowest - lower(*x)).max(0.0) / quantum).sqrt();
            let change = (lower(*x) - lower(x + length)) / quantum;
            change.abs() < FLAT * speed.powi(3)
        };
        let flat_from = end.unwrap_or_else(|| {
            let mut places = (1..(FARTHEST_END / 0.5) as usize).map(|i| 0.5 * i as f64 * length);
            places.find(flat).unwrap_or(FARTHEST_END * length)
        });
        out.open = wall.is_none();
        out.wall = wall.unwrap_or(place - BOX * length);
        out.last = last.max(flat_from + 2.0 * step);
        out.end = end.unwrap_or(f64::INFINITY);
        let lowest = out.potentials(out.end.min(out.last))[1];
        out.fastest = (2.0 * (crossing - lowest).max(0.0)).sqrt();
        Some(out)
    }

    fn potentials(&self, x: f64) -> [f64; 2] {
        let [a, b] = self.system.states(self.side * x);
        let [own, other] = if self.side > 0.0 { [a, b] } else { [b, a] };
        if self.open {
            let coupling = self.system.coupling;
            return [
                lowered(own, other, self.half_gaps[0], coupling)[0],
                lowered(other, own, self.half_gaps[1], coupling)[0],
            ];
        }
        [own[0], other[0]]
    }

    fn mesh(&self, step: f64, last: f64) -> Mesh {
        let step = (step / self.quantum.sqrt()).min(step / STEPS[0] * LARGEST_PHASE / self.fastest);
        let points = ((last - self.wall) / step).round();
        let step = (last - self.wall) / points;
        let cut = self.highest + CUT * self.quantum;
        let high = if self.open { cut } else { HIGH * self.quantum };
        let place = |i: usize| self.wall + i as f64 * step;
        let on_mesh = |cut: f64, value: &dyn Fn(f64) -> f64| {
            (1..=points as usize)
                .map(|i| value(place(i)).min(cut))
                .collect()
        };
        Mesh {
            step,
            reactant: on_mesh(cut, &|x| self.potentials(x)[0]),
            product: on_mesh(high, &|x| self.potentials(x.min(self.end))[1]),
        }
    }

    /// Relative error of the rate by the energies of the levels in lowered wells.
    fn lowering_error(&self) -> f64 {
        if !self.open {
            return 0.0;
        }
        let half_gap = self.half_gaps[0];
        let depth = rgsafemath_core::hypot_certified(half_gap, self.system.coupling) - half_gap;
        LOWERING_ERROR * depth * self.quantum / (2.0 * half_gap)
    }

    /// The two coupled states on the points of `mesh`.
    fn coupled(&self, mesh: &Mesh, coupling: f64) -> CoupledMesh {
        let from_wall = (1..=mesh.reactant.len()).map(|i| i as f64 * mesh.step);
        let potentials = mesh.reactant.iter().zip(&mesh.product);
        CoupledMesh::new_on(
            from_wall.collect(),
            potentials.map(|(own, other)| [*own, *other]).collect(),
            coupling,
            mesh.step,
        )
    }

    /// The width of one decay in each vibration.
    fn once(&self) -> f64 {
        self.quantum / (2.0 * PI)
    }

    /// The sum over the levels of a well in both coupled states.
    ///
    /// Each level is followed from the uncoupled reactant to the full coupling. Above the top of the
    /// lower surface a strong coupling leaves no levels, only waves on their way out, and what is
    /// followed there has no meaning. Such a level comes in its distance to the one below it and
    /// passes every time.
    ///
    /// Levels above the dissociation of the reactant are no levels. What comes from there is in
    /// [`LevelSum::unresolved`].
    fn followed_sum(&self, strong: &Barrier) -> Option<LevelSum> {
        let coupling = self.system.coupling;
        // Behind the end of the product the reactant stays as it is too. It would close the way out
        // on the lower surface if it went on.
        let [coarse, fine] = STEPS.map(|step| self.mesh(step, self.end.min(self.last)));
        let own = coarse.levels(self.highest)?;
        let limit = coarse.reactant.last().copied()?.min(self.highest);
        let meshes = |coupling: f64| self.coupled(&coarse, coupling);
        let coupled = meshes(coupling);
        let before_the_top = ((self.side * strong.top - self.wall) / coarse.step) as usize;
        let below = || own.iter().filter(|level| level.energy < limit);
        let mut found: Vec<Followed> = Vec::new();
        // Largest term so far, and the number of levels since the last one that counts.
        let (mut largest, mut idle) = (0.0_f64, 0);
        let mut likeliest = 0.0_f64;
        let mut last = 0.0;
        for level in below() {
            let start = Followed {
                level: CoupledLevel {
                    energy: level.energy,
                    width: 0.0,
                    spacing: self.quantum,
                    converged: true,
                },
                energy: c64::new(level.energy, 0.0),
                wave: (level.wave.iter())
                    .map(|&a| [c64::new(a, 0.0), c64::new(0.0, 0.0)])
                    .collect(),
            };
            let widest = 2.0 * WIDE * self.once();
            let mut now = trail(meshes, start, coupling, self.quantum, widest);
            let near = |other: &Followed| (other.energy - now.energy).norm() < SAME * self.quantum;
            now.level.converged &= now.level.width < WIDE * self.once()
                && coupled.share(&now, before_the_top) > LEAST_SHARE
                && !found.iter().any(near);
            if !now.level.converged {
                now.level.energy = found.last()?.level.energy + level.energy - last;
            }
            last = level.energy;
            let zero = found.first().unwrap_or(&now).level.energy;
            let term = rgsafemath_core::exp_certified(zero - now.level.energy);
            let passed = if now.level.converged {
                (now.level.width / self.once()).min(1.0)
            } else {
                1.0
            };
            likeliest = likeliest.max(passed);
            largest = largest.max(term * passed);
            idle = if term < NEGLIGIBLE * largest {
                idle + 1
            } else {
                0
            };
            found.push(now);
            if idle == 2 {
                break;
            }
        }
        let zero = found.first()?.level.energy;
        let rough: Vec<CoupledLevel> = found.iter().map(|one| one.level).collect();
        let kept: Vec<Followed> =
            (found.iter().filter(|one| one.level.converged).cloned()).collect();
        let mut finer = (self.coupled(&coarse, coupling))
            .refined(&kept, &self.coupled(&fine, coupling), self.quantum)
            .into_iter();
        let refined = rough.iter().map(|&old| {
            let new = finer.by_ref().take(usize::from(old.converged)).next();
            new.filter(|new| new.converged).unwrap_or(old)
        });
        let parts = LevelParts::new(refined.collect(), strong, zero);
        let rough = LevelParts::new(rough, strong, zero);
        let change = rgsafemath_core::ln_certified(parts.rate / rough.rate) / 3.0;
        let golden: f64 = below()
            .map(|level| coarse.width(level) * rgsafemath_core::exp_certified(zero - level.energy))
            .sum();
        // Nothing above the dissociation passes more often than the levels do.
        let above = if limit < self.highest {
            likeliest * rgsafemath_core::exp_certified(zero - limit) / (2.0 * PI)
        } else {
            0.0
        };
        let rate = parts.rate;
        (rate > 0.0 && rate.is_finite()).then(|| LevelSum {
            ln_rate: rgsafemath_core::ln_certified(rate) - zero + change,
            growth: rough.rate / (golden * coupling * coupling),
            uncertain: parts.uncertain / rate,
            unresolved: parts.unresolved(above),
            other_counts: Some(parts.other_counts()),
            number: rate * rate / parts.squares,
            quanta: coupling / self.quantum,
            untested: false,
            order_errors: [0.0; 2],
            mesh_error: change.abs(),
        })
    }

    /// The sum over the levels of a wide box, from their second order in the coupling.
    fn sum(&self, system: &Reduced, barriers: [&Barrier; 2], step: f64) -> Option<LevelSum> {
        let mesh = self.mesh(step, self.last);
        let levels = mesh.levels(self.highest)?;
        let [weak, strong] = barriers;
        let square = system.coupling * system.coupling;
        // Of the energies, so that no exponential leaves the range of `f64`.
        let zero = levels.first()?.energy;
        let mut sums = [0.0; 3];
        let mut golden = 0.0;
        for level in &levels {
            let width = square * mesh.width(level);
            let growth = rgsafemath_core::exp_certified(
                strong.ln_passage(level.energy) - weak.ln_passage(level.energy),
            );
            let uncertain = above_the_top(strong, level.energy);
            let part = width * growth * rgsafemath_core::exp_certified(zero - level.energy);
            golden += width * rgsafemath_core::exp_certified(zero - level.energy);
            let values = [1.0, uncertain, part];
            for (sum, value) in sums.iter_mut().zip(values) {
                *sum += part * value;
            }
        }
        let [rate, uncertain, squares] = sums;
        (rate > 0.0 && rate.is_finite()).then(|| LevelSum {
            ln_rate: rgsafemath_core::ln_certified(rate) - zero,
            growth: rate / golden,
            uncertain: uncertain / rate,
            unresolved: 0.0,
            other_counts: None,
            number: rate * rate / squares,
            quanta: system.coupling / self.quantum,
            untested: !system.model.is_symmetric(),
            order_errors: [
                GROWTH_ERROR * rgsafemath_core::ln_certified(rate / golden).abs(),
                self.lowering_error(),
            ],
            mesh_error: 0.0,
        })
    }
}

/// Part of a level that reacts over the top of the lower surface or close below it, less where
/// its hop is close to the golden rule, which needs no barrier.
fn above_the_top(strong: &Barrier, energy: f64) -> f64 {
    let over = if energy < strong.height {
        rgsafemath_core::exp_certified(-strong.action(energy))
    } else {
        1.0
    };
    over * strong.strength(energy)
}

/// Sums over the parts of the levels in the rate.
#[derive(Default)]
struct LevelParts {
    rate: f64,
    uncertain: f64,
    /// What the rate loses when a wide level reacts with `1 - exp(-Gamma / once)` in a period, and
    /// what it wins with its whole width.
    fewer: f64,
    more: f64,
    /// Error by the energies without levels.
    lost: f64,
    squares: f64,
}

impl LevelParts {
    /// See [`GeneralizedNaRate::other_counts`].
    fn other_counts(&self) -> [f64; 2] {
        [-self.fewer, self.more].map(|change| rgsafemath_core::ln1p_certified(change / self.rate))
    }

    /// See [`LevelSum::unresolved`]. `above` is the part above the dissociation.
    fn unresolved(&self, above: f64) -> f64 {
        let widths =
            (self.fewer / self.rate).max(rgsafemath_core::ln1p_certified(self.more / self.rate));
        widths + (self.lost + above) / self.rate
    }

    /// A level tries the barrier once in a period and passes with the probability `T`, so its
    /// width is `-ln(1 - T)` over the period. In a bath it reacts `T` times. A wide level counts once
    /// in a period, and its error reaches both of these.
    fn new(levels: Vec<CoupledLevel>, strong: &Barrier, zero: f64) -> Self {
        let mut out = Self::default();
        for level in spaced(levels) {
            let weight = rgsafemath_core::exp_certified(zero - level.energy);
            let once = level.spacing / (2.0 * PI);
            let width = if level.converged {
                let width = level.width.min(once);
                out.fewer +=
                    (width + rgsafemath_core::expm1_certified(-level.width / once) * once) * weight;
                out.more += (level.width - width) * weight;
                width
            } else {
                // Without levels the energies on both sides count too, up to the next one.
                let all = rgsafemath_core::sinh_certified(0.5 * level.spacing) / PI;
                out.lost += LOST_ERROR * all * weight;
                all
            };
            let part = width * weight;
            out.rate += part;
            out.squares += part * part;
            out.uncertain += part * above_the_top(strong, level.energy);
        }
        out
    }
}

/// Rate of a two-state model for any diabatic coupling `delta`.
///
/// There are three ways to it, see [`GeneralizedNaRate::way`]:
///
/// - The golden rule of the solver times its growth with the coupling, a ratio of two rates of
///   one orbit each. It holds while the reaction over the top of the lower adiabatic surface is at
///   most a fifth of the rate, and without the levels up to [`LARGEST_UNCERTAIN_GROWTH`].
/// - The rate of a dividing surface, [`super::lobatto_generalized_na_rate`], where this does not
///   hold.
/// - The sum over the decays of the levels of the reactant, where the path of the first two has an
///   energy of less than [`LEAST_ENERGY_RATIO`] above both the reactant and the product. An
///   integral over its energy is 0.6 to 1.4 times this sum there. It also replaces a growth over a
///   low barrier at any energy, and stands in for paths without a rate where its own estimated
///   error is below 1. Above [`LARGEST_LEVEL_COUPLING`] it does none of these for an open reactant
///   whose product is not its mirror image, and only the rate of a dividing surface stays in its
///   place.
///
/// Close to the limits between them two ways are computed, and their difference is
/// [`GeneralizedNaRate::other_change`]. A given position of the dividing surface always has the
/// rate of this surface.
///
/// # Errors
///
/// As for [`super::lobatto_generalized_na_rate`], when no other way holds either, and
/// [`GeneralizedNaRefusal::StrongLevels`] where only the strength of the coupling keeps the levels
/// from it.
pub fn any_coupling_na_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    opts: &GeneralizedLobattoOptions,
) -> Result<GeneralizedNaRate, GeneralizedNaRefusal> {
    let PathRate {
        rate: found,
        uncertain,
    } = path_rate(model, beta, delta, opts);
    let clear = |energy: f64| energy >= CLOSE_ENERGY_RATIO[1] && uncertain <= CLOSE_LOW_BARRIER[0];
    let holds = match &found {
        Ok(rate) => rate.path_energy().is_none_or(clear),
        Err(refusal) => matches!(refusal, GeneralizedNaRefusal::Invalid(_)),
    };
    if holds || !opts.xa_grid.is_empty() {
        return found;
    }
    let system = Reduced::new(model, beta, delta)?;
    let Some(sum) = level_sum(&system, &graded()?) else {
        return found;
    };
    match found {
        Ok(mut path) => {
            let Some(mut levels) = sum.rate(&system, Some(&path)) else {
                return Ok(path);
            };
            let energy = path.path_energy().unwrap_or(0.0);
            if energy >= LEAST_ENERGY_RATIO && uncertain <= LOW_BARRIER {
                if !sum.is_too_strong() {
                    path.compare(&levels);
                }
                return Ok(path);
            }
            if sum.is_too_strong() {
                return match path.way() {
                    RateWay::Surface => Ok(path),
                    _ => Err(sum.refusal(None)),
                };
            }
            if energy >= CLOSE_ENERGY_RATIO[0] && uncertain <= CLOSE_LOW_BARRIER[1] {
                levels.compare(&path);
            }
            Ok(levels)
        }
        Err(refusal) => {
            let holds = sum.all_errors() < 1.0;
            let Some(mut rate) = holds.then(|| sum.rate(&system, None)).flatten() else {
                return Err(refusal);
            };
            if sum.is_too_strong() {
                return Err(sum.refusal(Some(refusal)));
            }
            rate.path_refusal = Some(Box::new(refusal));
            Ok(rate)
        }
    }
}

impl LevelSum {
    /// Whether the second order of the coupling is too little for the energies and widths.
    fn is_too_strong(&self) -> bool {
        self.quanta > LARGEST_LEVEL_COUPLING && self.untested
    }

    fn refusal(&self, path: Option<GeneralizedNaRefusal>) -> GeneralizedNaRefusal {
        GeneralizedNaRefusal::StrongLevels {
            quanta: self.quanta,
            path: path.map(Box::new),
        }
    }

    fn near_the_top(&self) -> f64 {
        (UNCERTAIN_ERROR * self.uncertain).min(LARGEST_UNCERTAIN_ERROR)
    }

    /// The sum of all parts of the error. It decides whether the levels stand in for a path without
    /// a rate, because a smaller error says nothing new about a coupling that is too strong.
    fn all_errors(&self) -> f64 {
        let orders: f64 = self.order_errors.iter().sum();
        self.near_the_top() + self.unresolved + orders + LEAST_ERROR
    }

    /// Estimated relative error without that of the mesh.
    pub(super) fn error(&self) -> f64 {
        let near_the_top = self.near_the_top();
        let [order, lowering] = self.order_errors;
        let parts = match self.other_counts {
            // Such levels are followed at the full coupling, also over the top.
            Some([fewer, more]) if more - fewer <= ONE_RATE => self.unresolved.max(more - fewer),
            Some(_) => near_the_top + self.unresolved,
            None if self.untested => near_the_top + order + lowering,
            // The three have one cause, the coupling close to the crossing.
            None => near_the_top.max(order).max(lowering),
        };
        parts + LEAST_ERROR
    }

    /// The sum as a rate, with what is known of the `path` that it replaces.
    pub(super) fn rate(
        &self,
        system: &Reduced,
        path: Option<&GeneralizedNaRate>,
    ) -> Option<GeneralizedNaRate> {
        let rate_zr = rgsafemath_core::exp_certified(
            self.ln_rate - rgsafemath_core::ln_certified(system.time),
        );
        if !rate_zr.is_normal() {
            return None;
        }
        let mut out = path.cloned().unwrap_or_else(|| without_path(system));
        let ratio = rate_zr / out.rate_zr;
        for part in [&mut out.rate_nn, &mut out.rate_ne_en, &mut out.rate_ee] {
            *part *= ratio;
        }
        let error = self.error();
        Some(GeneralizedNaRate {
            rate_zr,
            growth: Some(self.growth),
            growth_error: Some(error),
            levels: Some(self.number),
            other_counts: self.other_counts,
            theory_error: error,
            time_error: 0.0,
            mesh_error: Some(self.mesh_error),
            // These are errors of the path.
            other_change: None,
            other_way: None,
            correction: None,
            correction_left: None,
            position_error: None,
            surface_change: None,
            expansion_change: None,
            next_order: None,
            return_excess: None,
            ..out
        })
    }
}

/// `H` in units of `1 / (2 step^2)` has -1 beside its diagonal, with this on it.
fn diagonal(potential: f64, energy: f64, step: f64) -> f64 {
    2.0 + 2.0 * step * step * (potential - energy)
}

/// Pivot that is no zero.
fn pivot(value: f64) -> f64 {
    if value.abs() < 1e-150 {
        1e-150
    } else {
        value
    }
}

impl Mesh {
    /// Number of levels below an energy: the negative pivots of the elimination.
    fn count(&self, energy: f64) -> usize {
        let mut last = f64::INFINITY;
        let negative = self.reactant.iter().filter(|&&potential| {
            last = pivot(diagonal(potential, energy, self.step) - 1.0 / last);
            last < 0.0
        });
        negative.count()
    }

    fn levels(&self, highest: f64) -> Option<Vec<Level>> {
        let count = self.count(highest);
        if count == 0 || count > MOST_LEVELS {
            return None;
        }
        let lowest = self.reactant.iter().copied().fold(f64::INFINITY, f64::min);
        let mut from = lowest;
        let level = |n: usize| {
            let (mut low, mut high) = (from, highest);
            loop {
                let middle = 0.5 * (low + high);
                if middle <= low || middle >= high || high - low < 1e-13 * (high - lowest) {
                    break;
                }
                if self.count(middle) > n {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            from = low;
            Level {
                energy: high,
                wave: self.wave(high),
            }
        };
        Some((0..count).map(level).collect())
    }

    /// Normalized wave function of a level, from both ends to the place where the two
    /// eliminations fit best.
    fn wave(&self, energy: f64) -> Vec<f64> {
        let points = self.reactant.len();
        let diagonals: Vec<f64> = self
            .reactant
            .iter()
            .map(|&potential| diagonal(potential, energy, self.step))
            .collect();
        let eliminate = |last: &mut f64, value: f64| {
            *last = pivot(value - 1.0 / *last);
            Some(*last)
        };
        let up: Vec<f64> = diagonals
            .iter()
            .copied()
            .scan(f64::INFINITY, eliminate)
            .collect();
        let mut down: Vec<f64> = diagonals
            .iter()
            .rev()
            .copied()
            .scan(f64::INFINITY, eliminate)
            .collect();
        down.reverse();
        let rest = |i: &usize| (up[*i] + down[*i] - diagonals[*i]).abs();
        let place = (0..points)
            .min_by(|a, b| rest(a).total_cmp(&rest(b)))
            .unwrap_or(0);
        let mut wave = vec![0.0; points];
        wave[place] = 1.0;
        for i in (0..place).rev() {
            wave[i] = wave[i + 1] / up[i];
        }
        for i in place + 1..points {
            wave[i] = wave[i - 1] / down[i];
        }
        let square: f64 = wave.iter().map(|a| a * a).sum();
        let factor = (square * self.step).sqrt().recip();
        wave.iter_mut().for_each(|a| *a *= factor);
        wave
    }

    /// Width of a level by the golden rule over the square of the coupling.
    fn width(&self, level: &Level) -> f64 {
        let (points, step) = (self.product.len(), self.step);
        let end = self.product[points - 1];
        let turn = 0.5 * diagonal(end, level.energy, step);
        if turn >= 1.0 {
            return 0.0;
        }
        // Outward from the wall. The wave grows below the product potential, and the overlap
        // is scaled with it.
        let (mut before, mut wave, mut overlap) = (0.0, 1.0, 0.0);
        for (i, (&potential, own)) in self.product.iter().zip(&level.wave).enumerate() {
            overlap += own * wave;
            if i + 1 == points {
                break;
            }
            let next = diagonal(potential, level.energy, step) * wave - before;
            (before, wave) = (wave, next);
            if wave.abs() > 1e150 {
                for value in [&mut before, &mut wave, &mut overlap] {
                    *value *= 1e-150;
                }
            }
        }
        let sine = (1.0 - turn * turn).sqrt();
        let amplitude =
            (before * before + wave * wave - 2.0 * before * wave * turn) / (sine * sine);
        4.0 * (overlap * step).powi(2) * step / (sine * amplitude)
    }
}

#[cfg(test)]
mod tests {
    use super::super::growth::graded;
    use super::*;
    use crate::nonadiabatic_generalized::{BiasedDoubleHarmonic, PI};

    const WALL: f64 = -8.0;
    const FLOOR: f64 = -0.3;

    /// A harmonic level above a constant product potential with a hard wall.
    fn harmonic_above_free_waves() -> Mesh {
        let points = 1600;
        let step = -2.0 * WALL / f64::from(points);
        let place = |i: i32| WALL + f64::from(i) * step;
        Mesh {
            step,
            reactant: (1..=points).map(|i| 0.5 * place(i).powi(2)).collect(),
            product: vec![FLOOR; points as usize],
        }
    }

    /// The same width from the overlap of a Gaussian and a sine.
    fn width_of_the_gaussian(wave_number: f64) -> f64 {
        let sine = (wave_number * WALL).sin();
        8.0 * PI.sqrt() / wave_number * (sine * (-0.5 * wave_number * wave_number).exp()).powi(2)
    }

    #[test]
    fn a_harmonic_level_has_its_width_in_free_waves() {
        let mesh = harmonic_above_free_waves();
        let levels = mesh.levels(3.0).unwrap();
        assert_eq!(levels.len(), 3);
        for (n, level) in levels.iter().enumerate() {
            assert!(
                (level.energy - 0.5 - n as f64).abs() < 2e-4,
                "{}",
                level.energy
            );
        }
        let expected = width_of_the_gaussian((2.0 * (0.5 - FLOOR)).sqrt());
        let found = mesh.width(&levels[0]);
        assert!((found / expected - 1.0).abs() < 1e-3, "{found} {expected}");
    }

    fn biased(bias: f64) -> BiasedDoubleHarmonic {
        BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0: 3.0,
            bias,
        }
    }

    fn sum(bias: f64, beta: f64, coupling: f64) -> LevelSum {
        let model = biased(bias);
        let system = Reduced::new(&model, beta, coupling).unwrap();
        level_sum(&system, &graded().unwrap()).unwrap()
    }

    /// The product reacts when its well is the higher one, with the same rate times the partition
    /// function.
    #[test]
    fn both_directions_have_one_rate() {
        let (beta, bias) = (10.0, 0.3);
        let [down, up] = [bias, -bias].map(|bias| sum(bias, beta, 0.1).ln_rate);
        let shift = (down - up).abs();
        assert!((shift - beta * bias).abs() < 1e-9, "{down} {up}");
    }

    #[test]
    fn a_cold_reactant_has_one_level_and_a_warm_one_has_more() {
        let [cold, warm] = [20.0, 3.0].map(|beta| sum(0.3, beta, 0.1));
        assert!(cold.number < 1.05 && warm.number > 1.5, "{cold:?} {warm:?}");
        assert!(cold.uncertain < warm.uncertain, "{cold:?} {warm:?}");
        assert!(cold.mesh_error < 1e-3 && warm.mesh_error < 1e-3);
    }

    #[test]
    fn the_growth_of_the_levels_starts_at_one() {
        let growths = [1e-4, 0.03, 0.1, 0.3].map(|coupling| sum(0.3, 10.0, coupling).growth);
        assert!((growths[0] - 1.0).abs() < 1e-4, "{growths:?}");
        assert!(
            growths.windows(2).all(|pair| pair[0] < pair[1]),
            "{growths:?}"
        );
    }
}
