//! How far the harmonic vibrations, the one coupling and the one path of a rate hold.
//!
//! The rate has harmonic vibrations around the minimum and in the crossing, and the coupling
//! at the hop. Both are right when neither the energy nor the coupling departs from this
//! within the thermal width of each vibration. That is looked up on the surfaces themselves.
//! One path also needs a product that has states at the energies of the crossing.

mod free_bend;

pub use free_bend::FreeBend;
use ndarray::Array2;
use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, ln_certified};
use serde::Serialize;

use super::molecule::State;
use super::INVERSE_CM;
use crate::error::SiError;
use crate::linalg;
use crate::nonadiabatic_lobatto::{mass_weighted, per_root_mass, row_major, RigidSplit};

/// Largest departure of an energy from the harmonic one over `k_B T`, and largest error of the
/// logarithm of the rate from the coupling, that a rate has without a remark.
const LARGEST_DEPARTURE: f64 = 0.25;

/// How far the center of the hops can be from the hop of the path, in thermal widths. With this
/// and [`HARMONIC_ERROR`] the error covers 95 % of the distances to the exact first pass, and
/// 98 % within a factor of 1.5, for random couplings on seven random changes of the two stretches
/// of `mch-wl` that had no part in the choice of the two numbers.
const HOP_SHIFT: f64 = 0.5;
/// Error of the logarithm of the rate from vibrations that are not harmonic along the path. It
/// was up to 0.38 with one coupling everywhere, and the energies at the thermal widths did not
/// show it.
const HARMONIC_ERROR: f64 = 0.4;

/// Steps along a valley to the thermal width of a vibration.
const VALLEY_STEPS: usize = 12;
/// Newton corrections back to the floor of the valley after each step.
const CORRECTIONS: usize = 3;
/// Largest last correction in units of the step.
const VALLEY_TOLERANCE: f64 = 0.05;
/// A vibration takes along those with a curvature above this many times its own.
const STIFFER: f64 = 4.0;

const OTHER_PLACES: &str = "the rate through other minima of the reactant and other crossings \
                            than those of the configuration";

/// The vibration that is least harmonic.
#[derive(Clone, Debug, Serialize)]
pub struct Departure {
    pub wavenumber_cm1: f64,
    /// Mean energy at both ends of the thermal width along the floor of its valley, minus the
    /// harmonic one, over `k_B T`. Null when the valley ends before.
    pub excess_over_kt: Option<f64>,
}

/// How the coupling changes around the hop.
#[derive(Clone, Debug, Serialize)]
pub struct CouplingChange {
    /// The vibration in the crossing that changes the coupling most. Null in a crossing without
    /// vibrations.
    pub wavenumber_cm1: Option<f64>,
    /// Coupling at the two ends of its thermal width over the one at the hop. A negative number
    /// has a zero of the coupling between the end and the hop.
    pub ratios: Option<[f64; 2]>,
    /// Error of the logarithm of the rate because it has the coupling at the hop only. Null when
    /// it is not known.
    pub ln_error: f64,
}

impl CouplingChange {
    /// `vibrations` have their wavenumbers and the couplings at both ends of their thermal widths.
    /// Without these the valley of the vibration ends before, and the error is not known.
    fn new(center: f64, vibrations: &[(f64, Option<Sides>)], across: Sides) -> Self {
        let sides = vibrations
            .iter()
            .map(|(_, ends)| ends.unwrap_or([f64::NAN; 2]));
        let ln_error = coupling_error(center, &sides.collect::<Vec<_>>(), across);
        let alone = |ends: Sides| coupling_error(center, &[ends], [0.0; 2]);
        let most = vibrations
            .iter()
            .filter_map(|(wavenumber, ends)| ends.map(|ends| (*wavenumber, ends)))
            .max_by(|(_, a), (_, b)| alone(*a).total_cmp(&alone(*b)));
        Self {
            wavenumber_cm1: most.map(|(wavenumber, _)| wavenumber),
            ratios: most.map(|(_, ends)| ends),
            ln_error,
        }
    }
}

/// Coupling at the two ends of the thermal width of one direction.
type Sides = [f64; 2];

/// Error of the logarithm of a rate that has the coupling at the hop only. All couplings are
/// over the one at the hop: at the `center` of the crossing, at the `sides` of each vibration,
/// and at those of the direction across the crossing.
///
/// The mean square of the coupling is taken over the thermal widths, with a line across the
/// crossing and a parabola along each vibration. The hops do not have their center where the
/// path has its hop, so the largest value within [`HOP_SHIFT`] counts. The slope of the coupling
/// stays in it, and a coupling with a zero near by is not taken as constant because it is as
/// large on both sides.
fn coupling_error(center: f64, sides: &[Sides], across: Sides) -> f64 {
    let half = |[back, forth]: &Sides| 0.5 * (forth - back);
    let slopes: Vec<f64> = sides.iter().chain([&across]).map(half).collect();
    let curves: Vec<f64> = sides
        .iter()
        .map(|[back, forth]| 0.5 * (forth + back) - center)
        .chain([0.0])
        .collect();
    let steepest = blue_norm2(&slopes);
    let mut ways: Vec<Vec<f64>> = (0..slopes.len())
        .map(|k| (0..slopes.len()).map(|i| f64::from(i == k)).collect())
        .collect();
    if steepest > 0.0 {
        ways.push(slopes.iter().map(|slope| slope / steepest).collect());
    }
    let spread = 2.0 * exact_dot_f64(&curves, &curves);
    let log_mean_square = |way: &[f64], shift: f64| {
        let mut mean = vec![center];
        let mut moved = Vec::with_capacity(slopes.len());
        for ((slope, curve), part) in slopes.iter().zip(&curves).zip(way) {
            let step = shift * part;
            mean.extend([slope * step, curve * (1.0 + step.powi(2))]);
            moved.push(slope + 2.0 * curve * step);
        }
        ln_certified(exact_sum_f64(&mean).powi(2) + exact_dot_f64(&moved, &moved) + spread)
    };
    ways.iter()
        .flat_map(|way| [HOP_SHIFT, -HOP_SHIFT].map(|shift| log_mean_square(way, shift).abs()))
        .fold(
            0.0,
            |most: f64, next| if next.is_nan() { next } else { most.max(next) },
        )
}

/// What the rate of a row leaves out.
#[derive(Clone, Debug, Serialize)]
pub struct ReachRecord {
    pub reactant: Option<Departure>,
    #[serde(skip)]
    pub(super) reactant_of_sum: Option<Departure>,
    pub crossing: Option<Departure>,
    pub coupling: Option<CouplingChange>,
    /// The integral over the softest bend of a linear crossing, which the rates of the row have
    /// in place of the harmonic bend. Null without such a bend or without the integral.
    pub bend: Option<FreeBend>,
    /// Lowest vibrational level of the product minus the one in the crossing, over `k_B T`.
    /// Null when the product has no minimum below the crossing point.
    pub product_level_over_kt: Option<f64>,
    /// What the first pass leaves out of the logarithm of the rate at the crossing: the change of
    /// the coupling around the hop, and vibrations that are not harmonic. Null when it is not
    /// known. This is not the error of the rate, see [`Self::error_of_the_rate`].
    pub ln_error: Option<f64>,
    /// Why the rate is approximate, and what no number here covers.
    pub not_covered: Vec<String>,
    #[serde(skip)]
    pub(super) approximate: bool,
}

/// Whether a rate needs a remark on `value`. One that is not a number does.
fn far(value: f64) -> bool {
    !(value.abs() <= LARGEST_DEPARTURE)
}

impl Departure {
    /// The least harmonic one of some vibrations, each with a mark that does not count here.
    pub(super) fn largest<'a>(of: impl Iterator<Item = (&'a Self, bool)>) -> Option<Self> {
        let size = |own: &Self| own.excess_over_kt.map_or(f64::INFINITY, f64::abs);
        let larger = |a: &&Self, b: &&Self| size(b).total_cmp(&size(a));
        of.map(|(own, _)| own).min_by(larger).cloned()
    }

    fn remark(&self, place: &str) -> Option<String> {
        let is = match self.excess_over_kt {
            None => "its valley ends within its thermal width".to_string(),
            Some(excess) if far(excess) => format!(
                "at its thermal width the energy is {:.1} k_B T {} the harmonic one",
                excess.abs(),
                if excess < 0.0 { "below" } else { "above" }
            ),
            Some(_) => return None,
        };
        let wavenumber = self.wavenumber_cm1;
        Some(format!(
            "the vibration of {wavenumber:.0} cm^-1 {place} is not harmonic: {is}"
        ))
    }
}

/// Largest departures within the thermal widths around the minimum and in the crossing.
#[derive(Default)]
pub(super) struct Around {
    pub reactant: Option<Departure>,
    /// The same without the bend that a sum over quantum states has in an integral.
    pub reactant_of_sum: Option<Departure>,
    pub crossing: Option<Departure>,
    pub coupling: Option<CouplingChange>,
}

/// Whether the least harmonic vibration departs so little that [`HARMONIC_ERROR`] was tested for
/// it.
fn is_harmonic(departure: &Option<Departure>) -> bool {
    departure
        .as_ref()
        .is_none_or(|found| found.excess_over_kt.is_some_and(|excess| !far(excess)))
}

impl ReachRecord {
    /// `around` is what the surfaces say within the thermal widths. Without an answer from there
    /// the other parts still hold.
    pub(super) fn new(
        around: Result<Around, SiError>,
        bend: Result<Option<FreeBend>, SiError>,
        product_level_over_kt: Option<f64>,
    ) -> Self {
        let mut not_covered = Vec::new();
        let Around {
            reactant,
            reactant_of_sum,
            crossing,
            coupling,
        } = around.unwrap_or_else(|error| {
            not_covered.push(format!(
                "whether the vibrations are harmonic is not known: {error}"
            ));
            Around::default()
        });
        let around = "around the minimum of the reactant";
        for (place, departure) in [(around, &reactant), ("in the crossing", &crossing)] {
            not_covered.extend(departure.as_ref().and_then(|found| found.remark(place)));
        }
        if let Err(error) = &bend {
            not_covered.push(format!(
                "the bend in the crossing is harmonic in the rate, because its integral failed: {error}"
            ));
        }
        if let Some(change) = coupling.as_ref().filter(|c| far(c.ln_error)) {
            let mut remark = "the rate has the coupling at the hop only".to_string();
            if let (Some(wavenumber), Some([one, other])) = (change.wavenumber_cm1, change.ratios) {
                remark += &format!(
                    ": at the thermal width of the vibration of {wavenumber:.0} cm^-1 in the \
                     crossing the coupling is {one:.2} and {other:.2} times as large"
                );
            }
            remark += &match change.ln_error {
                error if error.is_finite() => format!(". This can change ln k by {error:.1}"),
                _ => ". By how much this can change the rate is not known".to_string(),
            };
            not_covered.push(remark);
        }
        if let Some(level) = product_level_over_kt.filter(|level| *level > 0.0) {
            not_covered.push(format!(
                "the lowest level of the product is {level:.1} k_B T above the lowest one in the \
                 crossing, so the rate goes through single levels of the product, which a path \
                 does not resolve. By how much this can change the rate is not known"
            ));
        }
        let ln_error = coupling
            .as_ref()
            .map(|change| change.ln_error + HARMONIC_ERROR)
            .filter(|error| error.is_finite() && is_harmonic(&crossing));
        let approximate = !not_covered.is_empty();
        not_covered.push(OTHER_PLACES.to_string());
        Self {
            reactant,
            reactant_of_sum,
            crossing,
            coupling,
            bend: bend.unwrap_or(None),
            product_level_over_kt,
            ln_error,
            not_covered,
            approximate,
        }
    }

    /// What the error of a rate has to have besides that of its path, for a molecule that does not
    /// come back. `None` when a vibration of the reactant is not harmonic either.
    pub(super) fn error_of_the_rate(&self) -> Option<f64> {
        self.ln_error.filter(|_| is_harmonic(&self.reactant))
    }
}

/// The states whose lowest point the vibrations belong to: one around a minimum, and two around
/// the lowest point of their crossing.
type Surfaces<'a> = dyn Fn(&[f64]) -> Result<Vec<State>, SiError> + 'a;

type Coupling<'a> = dyn Fn(&[f64]) -> Result<f64, SiError> + 'a;

/// Vibrations around one geometry of a free molecule.
pub(super) struct Vibrations<'a> {
    center: Vec<f64>,
    masses: &'a [f64],
    surfaces: &'a Surfaces<'a>,
    rest: f64,
    /// Frequency in atomic units, and the direction in the mass-weighted coordinates.
    modes: Vec<(f64, Vec<f64>)>,
    /// The same for the first state across the crossing of two. The frequency there is that of
    /// the curvature without its sign.
    across: Option<(f64, Vec<f64>)>,
}

/// One geometry in its internal directions, with the mass 1.
struct Local {
    split: RigidSplit,
    energy: f64,
    gradient: Vec<f64>,
    hessian: Array2<f64>,
    /// Slope and value of the difference of two states.
    gap: Option<(Vec<f64>, f64)>,
    /// Curvature of the first of two states along that slope.
    across: Option<f64>,
}

impl Local {
    /// Of two states it has the mean that is lowest at the lowest point of the crossing.
    fn new(x: &[f64], masses: &[f64], surfaces: &Surfaces) -> Result<Self, SiError> {
        let split = RigidSplit::new(x, masses, true)?;
        let states = surfaces(x)?;
        let slopes: Vec<Vec<f64>> = states
            .iter()
            .map(|state| inside(&split, &per_root_mass(&state.gradient, masses)))
            .collect();
        let mut hessian = split.reduce(&mass_weighted(&states[0].hessian, masses)?);
        let mut gradient = slopes[0].clone();
        let (mut gap, mut across) = (None, None);
        if let ([_, slope], [first, second]) = (slopes.as_slice(), states.as_slice()) {
            let normal: Vec<f64> = slope.iter().zip(&gradient).map(|(p, r)| p - r).collect();
            let share = -exact_dot_f64(&gradient, &normal) / exact_dot_f64(&normal, &normal);
            let bent: Vec<f64> = hessian
                .rows()
                .into_iter()
                .map(|row| exact_dot_f64(&row.to_vec(), &normal))
                .collect();
            across = Some(exact_dot_f64(&bent, &normal) / exact_dot_f64(&normal, &normal));
            let other = split.reduce(&mass_weighted(&second.hessian, masses)?);
            hessian = &hessian * (1.0 - share) + &other * share;
            add(&mut gradient, share, &normal);
            gap = Some((normal, second.energy - first.energy));
        }
        Ok(Self {
            split,
            energy: states[0].energy,
            gradient,
            hessian,
            gap,
            across,
        })
    }

    /// The step to the lowest point in the plane across `along`, and on the crossing. The atoms
    /// move only where the curvature is above `softest`.
    fn correction(&self, along: &[f64], softest: f64) -> Result<Vec<f64>, SiError> {
        let n = self.gradient.len();
        let mut across: Array2<f64> = Array2::eye(n);
        let mut leave_out = |direction: &[f64]| {
            let size = blue_norm2(direction);
            for ((i, j), value) in across.indexed_iter_mut() {
                *value -= direction[i] / size * direction[j] / size;
            }
        };
        let along = inside(&self.split, along);
        leave_out(&along);
        let mut step = vec![0.0; n];
        if let Some((slope, value)) = &self.gap {
            let mut normal = slope.clone();
            let share = exact_dot_f64(slope, &along) / exact_dot_f64(&along, &along);
            add(&mut normal, -share, &along);
            add(&mut step, -value / exact_dot_f64(&normal, slope), &normal);
            leave_out(&normal);
        }
        let matrix = across.dot(&self.hessian).dot(&across);
        let (curvatures, modes) = linalg::eigh(&row_major(&matrix), n)?;
        for (k, curvature) in curvatures.iter().enumerate() {
            if *curvature > softest {
                let mode: Vec<f64> = modes.iter().skip(k).step_by(n).copied().collect();
                let length = exact_dot_f64(&mode, &self.gradient) / curvature;
                add(&mut step, -length, &mode);
            }
        }
        let rows = self.split.internal.rows().into_iter();
        Ok(rows
            .map(|row| exact_dot_f64(&row.to_vec(), &step))
            .collect())
    }
}

/// The internal components of a direction in the mass-weighted coordinates.
fn inside(split: &RigidSplit, direction: &[f64]) -> Vec<f64> {
    let columns = split.internal.columns().into_iter();
    columns
        .map(|column| exact_dot_f64(&column.to_vec(), direction))
        .collect()
}

fn add(to: &mut [f64], factor: f64, step: &[f64]) {
    to.iter_mut()
        .zip(step)
        .for_each(|(value, step)| *value += factor * step);
}

impl<'a> Vibrations<'a> {
    pub fn new(
        center: &[f64],
        masses: &'a [f64],
        surfaces: &'a Surfaces<'a>,
    ) -> Result<Self, SiError> {
        let Local {
            split,
            energy,
            hessian: mut matrix,
            gap,
            across,
            ..
        } = Local::new(center, masses, surfaces)?;
        let n = matrix.nrows();
        let normal = gap.map(|(mut normal, _)| {
            let size = blue_norm2(&normal);
            normal.iter_mut().for_each(|value| *value /= size);
            normal
        });
        if let Some(unit) = &normal {
            let rows = matrix.rows().into_iter();
            let along: Vec<f64> = rows.map(|row| exact_dot_f64(&row.to_vec(), unit)).collect();
            let both = exact_dot_f64(&along, unit);
            for ((i, j), value) in matrix.indexed_iter_mut() {
                *value += both * unit[i] * unit[j] - along[i] * unit[j] - unit[i] * along[j];
            }
        }
        let (curvatures, vectors) = linalg::eigh(&row_major(&matrix), n)?;
        let mut modes = Vec::with_capacity(n);
        for (k, curvature) in curvatures.iter().enumerate() {
            let mode: Vec<f64> = vectors.iter().skip(k).step_by(n).copied().collect();
            // The vibrations are at right angles to the normal.
            let is_normal = |unit: &Vec<f64>| exact_dot_f64(unit, &mode).powi(2) > 0.5;
            if normal.as_ref().is_some_and(is_normal) {
                continue;
            }
            if !(*curvature > 0.0) {
                return Err(SiError::value("the energy curves down along a vibration"));
            }
            let rows = split.internal.rows().into_iter();
            let direction = rows.map(|row| exact_dot_f64(&row.to_vec(), &mode));
            modes.push((curvature.sqrt(), direction.collect()));
        }
        let across = normal.zip(across).map(|(unit, curvature)| {
            let rows = split.internal.rows().into_iter();
            let direction = rows.map(|row| exact_dot_f64(&row.to_vec(), &unit));
            (curvature.abs().sqrt(), direction.collect())
        });
        Ok(Self {
            center: center.to_vec(),
            masses,
            surfaces,
            rest: energy,
            modes,
            across,
        })
    }

    /// The geometry and the energy after the way `length` in the mass-weighted coordinates,
    /// along the floor of the valley that a vibration starts in. A bend so turns the atoms and
    /// does not stretch their bonds, which a straight step does. None when the valley ends.
    fn along_valley(
        &self,
        frequency: f64,
        direction: &[f64],
        length: f64,
    ) -> Result<Option<(Vec<f64>, f64)>, SiError> {
        let step = length / VALLEY_STEPS as f64;
        let softest = STIFFER * frequency.powi(2);
        let mut along = direction.to_vec();
        let mut x = self.center.clone();
        for _ in 0..VALLEY_STEPS {
            let held = |_: &Local| Ok(along.clone());
            let Some(change) = self.valley_step(&x, &along, step, softest, &held)? else {
                return Ok(None);
            };
            x = self.moved(&x, &change);
            let size = blue_norm2(&change);
            along = change.iter().map(|part| part / size).collect();
        }
        let energy = (self.surfaces)(&x)?[0].energy;
        Ok(Some((x, energy)))
    }

    /// The geometry after a change of the mass-weighted coordinates.
    pub fn moved(&self, x: &[f64], change: &[f64]) -> Vec<f64> {
        let steps = x.iter().zip(change).zip(self.masses);
        steps.map(|((x, c), mass)| x + c / mass.sqrt()).collect()
    }

    /// The change of the mass-weighted coordinates in one step along the floor of a valley. The
    /// floor is the lowest place across the direction that `valley` finds. None when the valley
    /// ends.
    fn valley_step(
        &self,
        x: &[f64],
        along: &[f64],
        step: f64,
        softest: f64,
        valley: &dyn Fn(&Local) -> Result<Vec<f64>, SiError>,
    ) -> Result<Option<Vec<f64>>, SiError> {
        let mut change: Vec<f64> = along.iter().map(|part| step * part).collect();
        let mut left = f64::INFINITY;
        for _ in 0..CORRECTIONS {
            let local = Local::new(&self.moved(x, &change), self.masses, self.surfaces)?;
            let next = local.correction(&valley(&local)?, softest)?;
            left = blue_norm2(&next);
            add(&mut change, 1.0, &next);
        }
        Ok((left <= VALLEY_TOLERANCE * step).then_some(change))
    }

    /// How far the energy along each vibration departs from the harmonic one, the softest first, and
    /// how `coupling` changes from its value at the `hop`. The softest ones up to `covered` are left
    /// out.
    pub fn look(
        &self,
        beta: f64,
        hop: Option<(&Coupling, f64)>,
        covered: usize,
    ) -> Result<(Vec<Departure>, Option<CouplingChange>), SiError> {
        let mut departures = Vec::with_capacity(self.modes.len());
        let mut sides = Vec::with_capacity(self.modes.len());
        let ratio =
            |x: &[f64]| hop.map(|(coupling, at_hop)| coupling(x).map(|value| value / at_hop));
        let center = ratio(&self.center).transpose()?;
        for (frequency, direction) in self.modes.iter().skip(covered) {
            let wavenumber_cm1 = frequency / INVERSE_CM;
            let square = mean_square(*frequency, beta);
            let back: Vec<f64> = direction.iter().map(|part| -part).collect();
            let mut ends = Vec::with_capacity(2);
            for way in [direction, &back] {
                ends.extend(self.along_valley(*frequency, way, square.sqrt())?);
            }
            let excess = match ends.as_slice() {
                [(_, one), (_, two)] => {
                    let harmonic = 0.5 * frequency.powi(2) * square;
                    Some(beta * exact_sum_f64(&[0.5 * one, 0.5 * two, -self.rest, -harmonic]))
                }
                _ => None,
            };
            departures.push(Departure {
                wavenumber_cm1,
                excess_over_kt: excess,
            });
            let found = match ends.as_slice() {
                [(first, _), (second, _)] => ratio(first).zip(ratio(second)),
                _ => None,
            };
            let found = found.map(|(one, other)| Ok::<_, SiError>([one?, other?]));
            sides.push((wavenumber_cm1, found.transpose()?));
        }
        let Some(center) = center else {
            return Ok((departures, None));
        };
        let mut across = [0.0; 2];
        if let Some((frequency, direction)) = &self.across {
            let width = mean_square(*frequency, beta).sqrt();
            for (value, length) in across.iter_mut().zip([-width, width]) {
                let step: Vec<f64> = direction.iter().map(|part| length * part).collect();
                *value = match ratio(&self.moved(&self.center, &step)) {
                    Some(there) if width.is_finite() => there?,
                    _ => f64::NAN,
                };
            }
        }
        Ok((
            departures,
            Some(CouplingChange::new(center, &sides, across)),
        ))
    }

    /// The frequency and the direction of each vibration.
    pub fn modes(&self) -> &[(f64, Vec<f64>)] {
        &self.modes
    }

    /// Which vibrations are the bends of three atoms, whose number is `count`. A bend changes the
    /// lengths of the two shorter distances least.
    pub fn bends(&self, count: usize) -> Vec<bool> {
        let mut marks = vec![false; self.modes.len()];
        if self.center.len() != 9 {
            return marks;
        }
        let apart =
            |of: &[f64], [i, j]: [usize; 2]| [0, 1, 2].map(|k| of[3 * j + k] - of[3 * i + k]);
        let mut pairs = [[0, 1], [0, 2], [1, 2]].map(|pair| {
            let line = apart(&self.center, pair);
            (blue_norm2(&line), pair, line)
        });
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let change_of_bonds = |direction: &[f64]| {
            let own = direction.iter().zip(self.masses);
            let moved: Vec<f64> = own.map(|(part, mass)| part / mass.sqrt()).collect();
            let of_bonds = [0, 1].map(|bond| {
                let (length, pair, line) = &pairs[bond];
                exact_dot_f64(line, &apart(&moved, *pair)) / length
            });
            blue_norm2(&of_bonds) / blue_norm2(&moved)
        };
        let mut order: Vec<(f64, usize)> = (self.modes.iter().enumerate())
            .map(|(k, (_, direction))| (change_of_bonds(direction), k))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, k) in order.into_iter().take(count) {
            marks[k] = true;
        }
        marks
    }

    /// Energy of the lowest level: that at the center with half a quantum of each vibration.
    pub fn lowest_level(&self) -> f64 {
        let halves = self.modes.iter().map(|(frequency, _)| 0.5 * frequency);
        exact_sum_f64(&std::iter::once(self.rest).chain(halves).collect::<Vec<_>>())
    }
}

/// Mean square of a harmonic vibration with the mass 1.
pub(super) fn mean_square(frequency: f64, beta: f64) -> f64 {
    0.5 / (frequency * rgsafemath_core::tanh_certified(0.5 * beta * frequency))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// An energy with its derivatives as differences.
    pub(in crate::golden_workflow) fn state(energy: &dyn Fn(&[f64]) -> f64, x: &[f64]) -> State {
        let step = 1e-3;
        let d = x.len();
        let at = |moves: &[(usize, f64)]| {
            let mut y = x.to_vec();
            moves.iter().for_each(|(i, by)| y[*i] += by * step);
            energy(&y)
        };
        let slope = |i| (at(&[(i, 1.0)]) - at(&[(i, -1.0)])) / (2.0 * step);
        let second = |i, j| {
            let sides = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)];
            let sum: f64 = sides
                .map(|(a, b)| a * b * at(&[(i, a), (j, b)]))
                .iter()
                .sum();
            sum / (4.0 * step * step)
        };
        State {
            energy: energy(x),
            gradient: (0..d).map(slope).collect(),
            hessian: (0..d * d).map(|k| second(k / d, k % d)).collect(),
        }
    }

    fn stretch(x: &[f64]) -> f64 {
        x[5] - x[2] - 2.5
    }

    const PAIR: [f64; 6] = [2000.0, 2000.0, 2000.0, 3000.0, 3000.0, 3000.0];
    const APART: [f64; 6] = [0.0, 0.0, 0.0, 0.0, 0.0, 2.5];

    #[test]
    fn a_harmonic_vibration_has_no_excess_and_a_quartic_one_has_its_own() {
        let (stiffness, beta) = (0.3, 1000.0);
        let square = mean_square((stiffness / 1200.0_f64).sqrt(), beta) / 1200.0;
        for quartic in [0.0, 2.0] {
            let energy =
                |x: &[f64]| 0.5 * stiffness * stretch(x).powi(2) + quartic * stretch(x).powi(4);
            let surfaces = |x: &[f64]| Ok(vec![state(&energy, x)]);
            let vibrations = Vibrations::new(&APART, &PAIR, &surfaces).unwrap();
            let coupling = |x: &[f64]| Ok(1.0 + 3.0 * stretch(x));
            let (found, change) = vibrations.look(beta, Some((&coupling, 1.0)), 0).unwrap();
            let found = found[0].excess_over_kt.unwrap();
            let expected = beta * quartic * square.powi(2);
            assert!((found - expected).abs() < 1e-3, "{found} {expected}");
            let (change, slope) = (change.unwrap(), 3.0 * square.sqrt());
            let expected =
                rgsafemath_core::ln_certified((1.0 + 0.5 * slope).powi(2) + slope.powi(2));
            assert!((change.ln_error - expected).abs() < 1e-5, "{change:?}");
            let ends = change.ratios.unwrap().map(|ratio| (ratio - 1.0).abs());
            assert!(
                ends.iter().all(|end| (end - slope).abs() < 1e-5),
                "{change:?}"
            );
        }
    }

    /// A coupling with a zero within the thermal width has nearly the same mean square at both
    /// ends as at the hop.
    #[test]
    fn a_coupling_with_a_zero_near_by_is_not_taken_as_constant() {
        assert_eq!(coupling_error(1.0, &[[1.0, 1.0]], [1.0; 2]), 0.0);
        let sides = [-0.05, 1.41];
        let mean_square: f64 = 0.5 * (sides[0] * sides[0] + sides[1] * sides[1]);
        assert!((mean_square - 1.0).abs() < 0.01);
        let error = coupling_error(1.0, &[sides], [0.0; 2]);
        assert!(error > LARGEST_DEPARTURE, "{error}");
        // The same change across the crossing or shared by two vibrations counts as much.
        let line = coupling_error(1.0, &[[0.4, 1.6]], [0.0; 2]);
        let across = coupling_error(1.0, &[], [0.4, 1.6]);
        let part = 0.6 * 0.5_f64.sqrt();
        let shared = coupling_error(1.0, &[[1.0 - part, 1.0 + part]; 2], [0.0; 2]);
        assert!((line - across).abs() < 1e-12 && (line - shared).abs() < 1e-12);
        assert!(coupling_error(1.0, &[], [f64::NAN; 2]).is_nan());
    }

    /// A vibration without a coupling at its thermal width can be the one with the zero.
    #[test]
    fn a_valley_that_ends_leaves_the_error_of_the_coupling_unknown() {
        let mut vibrations = vec![(800.0, Some([0.9, 1.1])), (1300.0, Some([0.4, 1.6]))];
        let whole = CouplingChange::new(1.0, &vibrations, [0.0; 2]);
        assert!(whole.ln_error > 0.0);
        for (place, wavenumber) in [(0, 60.0), (3, 2000.0)] {
            vibrations.insert(place, (wavenumber, None));
            let open = CouplingChange::new(1.0, &vibrations, [0.0; 2]);
            assert!(open.ln_error.is_nan());
            assert!(serde_json::to_value(&open).unwrap()["ln_error"].is_null());
            assert_eq!(open.ratios, whole.ratios);
            assert_eq!(
                (open.wavenumber_cm1, open.ratios),
                (Some(1300.0), Some([0.4, 1.6]))
            );
        }
    }

    /// The error of a row has the part of the coupling and of the vibrations, and is not known
    /// when a valley ends before.
    #[test]
    fn a_row_has_no_error_where_a_vibration_is_not_harmonic() {
        let record = |excess_over_kt, ln_error| {
            let around = Around {
                crossing: Some(Departure {
                    wavenumber_cm1: 800.0,
                    excess_over_kt,
                }),
                coupling: Some(CouplingChange {
                    wavenumber_cm1: None,
                    ratios: None,
                    ln_error,
                }),
                ..Around::default()
            };
            ReachRecord::new(Ok(around), Ok(None), None)
        };
        let calm = record(Some(0.0), 0.1);
        assert_eq!(calm.ln_error, Some(0.1 + HARMONIC_ERROR));
        assert_eq!(calm.error_of_the_rate(), calm.ln_error);
        assert!(!calm.approximate);
        assert!(record(Some(0.0), 0.5).approximate);
        for excess_over_kt in [None, Some(3.0), Some(-3.0)] {
            assert_eq!(record(excess_over_kt, 0.1).ln_error, None);
            let reactant = Some(Departure {
                wavenumber_cm1: 85.0,
                excess_over_kt,
            });
            let open = ReachRecord {
                reactant,
                ..calm.clone()
            };
            assert!(open.ln_error.is_some() && open.error_of_the_rate().is_none());
        }
        assert_eq!(record(Some(0.0), f64::NAN).ln_error, None);
        assert!(record(Some(0.0), f64::NAN).not_covered[0].contains("not known"));
    }

    #[test]
    fn the_direction_across_the_crossing_is_no_vibration_of_it() {
        let reactant = |x: &[f64]| 0.15 * (stretch(x) + 0.5).powi(2);
        let product = |x: &[f64]| 0.15 * (stretch(x) - 0.5).powi(2);
        let surfaces = |x: &[f64]| Ok(vec![state(&reactant, x), state(&product, x)]);
        let vibrations = Vibrations::new(&APART, &PAIR, &surfaces).unwrap();
        let found = vibrations.look(1000.0, None, 0).unwrap();
        assert!(found.0.is_empty());
        assert!((vibrations.lowest_level() - 0.0375).abs() < 1e-9);
        let around = Around {
            coupling: found.1,
            ..Around::default()
        };
        assert!(!ReachRecord::new(Ok(around), Ok(None), None).approximate);
        let level = |over_kt: f64| {
            ReachRecord::new(Ok(Around::default()), Ok(None), Some(over_kt)).approximate
        };
        assert!(!level(-1.0) && level(1.0));
    }

    /// The rate has the integral over the bend also when the surfaces end within the thermal
    /// width of another vibration.
    #[test]
    fn a_bend_with_an_integral_stays_without_the_other_vibrations() {
        let bend = FreeBend {
            wavenumber_cm1: 80.0,
            ln_factor: -1.5,
            ln_error: 1e-3,
        };
        let failed = Err(SiError::value("the surface ends here"));
        let record = ReachRecord::new(failed, Ok(Some(bend)), Some(-1.0));
        assert_eq!(record.bend.unwrap().ln_factor, -1.5);
        assert_eq!(record.product_level_over_kt, Some(-1.0));
        assert!(record.approximate && record.not_covered[0].contains("the surface ends here"));
    }

    /// The two bond lengths of three atoms, and the angle between the bonds.
    pub(in crate::golden_workflow) fn angle_and_bonds(x: &[f64]) -> ([f64; 2], f64) {
        let bond = |i: usize| [0, 1, 2].map(|k| x[i + 3 + k] - x[i + k]);
        let (a, b) = (bond(0), bond(3));
        let across = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let angle = rgsafemath_core::atan2_certified(blue_norm2(&across), exact_dot_f64(&a, &b));
        ([blue_norm2(&a), blue_norm2(&b)], angle)
    }

    /// Three atoms in a row with stiff bonds and an energy that is the square of the angle.
    #[test]
    fn a_wide_bend_turns_the_atoms_and_does_not_stretch_the_bonds() {
        let masses = [2e5, 2e5, 2e5, 2e5, 2e5, 2e5, 1800.0, 1800.0, 1800.0];
        let row = [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 5.0];
        let (stiffness, beta) = (1.5e-3, 1000.0);
        let energy = |x: &[f64]| {
            let ([a, b], angle) = angle_and_bonds(x);
            0.2 * ((a - 3.0).powi(2) + (b - 2.0).powi(2)) + 0.5 * stiffness * angle.powi(2)
        };
        let surfaces = |x: &[f64]| Ok(vec![state(&energy, x)]);
        let vibrations = Vibrations::new(&row, &masses, &surfaces).unwrap();
        assert_eq!(vibrations.bends(2), [true, true, false, false]);
        let (frequency, direction) = &vibrations.modes[0];
        let width = mean_square(*frequency, beta).sqrt();
        let (end, _) = vibrations
            .along_valley(*frequency, direction, width)
            .unwrap()
            .unwrap();
        let ([a, b], angle) = angle_and_bonds(&end);
        assert!((0.7..1.0).contains(&angle), "{angle}");
        assert!((a - 3.0).abs() < 0.01 && (b - 2.0).abs() < 0.01, "{a} {b}");
        let (found, _) = vibrations.look(beta, None, 0).unwrap();
        let found = Departure::largest(found.iter().map(|own| (own, true))).unwrap();
        assert!(!far(found.excess_over_kt.unwrap()), "{found:?}");
    }
}
