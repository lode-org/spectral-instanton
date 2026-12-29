//! The rate over a further hill behind the well beside the barrier.
//!
//! An orbit gives the rate into the well where it turns. Where that well is no
//! end of the reaction, the system has to leave it over the next hill or it comes
//! back. This looks for such a hill on both sides, once for all temperatures, and
//! takes its loss off the recommended rates.

use std::time::Instant;

use serde::Serialize;

use super::crossover::{self, counted, UniformCalls};
use super::{
    effective_temperature, symmetry, Formula, Geometry, RateRecord, Recommendation,
    SurfaceSnapshot, WorkflowConfig, WorkflowReport, ANGSTROM_TO_BOHR,
};
use crate::cbe::SaddleModes;
use crate::cold::system_motion;
use crate::held::FreeCoordinates;
use crate::outer_path::floor::{across, between, floor, minimum, Ending, Floor, Size};
use crate::uniform_rate::hills::{loss, place, rough_loss, Across, Behind, Hill, Loss, Profile, Terms};
use crate::{ColdSystem, OwnOrbit, Pes, SiError, KB_DEFAULT};

/// Loss below which a hill is left out.
const VISIBLE: f64 = 1.0e-3;
/// What the zero-point energy may lift a hill by before a Hessian is spent on it,
/// as a part of the barrier.
const LIFTED: f64 = 0.25;
/// `β/β_c` from which on the orbit is long enough to give the way outwards.
const LONG: f64 = 1.15;
/// Largest distance of an atom in bohr and of the energy in hartree between two
/// equal structures, and the ones from which on they differ.
const SAME: [f64; 2] = [1.0e-2, 1.0e-5];
const OTHER: [f64; 2] = [0.1, 1.0e-4];
/// Least `βω` of a mode for the heat in it.
const SOFTEST: f64 = 0.1;

const KEY: &str = "well_is_end";
const FIRST_ORDER: &str = "the recommended rate is the one over a further hill, and the first order \
                           belongs to the rate into the well before it. So there is no corrected rate";
const COLLISIONS: &str = "if collisions take the energy out first";

/// The search for a hill on both sides of the barrier.
#[derive(Clone, Debug, Default, Serialize)]
pub struct HillSearch {
    /// Points of the path on the side of each entry of `orbit.turning_points`.
    pub stations: [usize; 2],
    /// Where each path ended: `flat`, `wall` or `lost`.
    pub ends: [Option<&'static str>; 2],
    /// Its calls are among those of `crossover.evaluations` too.
    pub evaluations: UniformCalls,
    /// Why a side was not searched or not to its end. A hill there is not known.
    pub refusal: Option<String>,
}

impl HillSearch {
    /// Say that the path on this side does not show whether there is a hill.
    fn lose(&mut self, side: usize, reason: &str) -> &'static str {
        let lost = format!(
            "the valley behind the well on side {side} could not be followed to its end: \
             {reason}. A further hill there is not known, and it would lower the rate"
        );
        self.refusal = Some(match self.refusal.take() {
            Some(other) => format!("{other}. Also, {lost}"),
            None => lost,
        });
        "lost"
    }
}

/// The rate of a row into the well beside the barrier and over the hill behind it.
#[derive(Clone, Debug, Serialize)]
pub struct HillSummary {
    /// Which one is `recommended`: `into-well` or `over-further-hill`.
    pub recommended: &'static str,
    pub into_well: WellRate,
    pub over_further_hill: WellRate,
    /// `into_well.ln_kappa` minus that over the hill.
    pub loss: f64,
    pub bar: HillBar,
    pub hills: Vec<HillRecord>,
    /// Which rate this is, and when the other one is right.
    pub note: String,
    /// The recommendation without the hill.
    #[serde(skip)]
    before: Option<Recommendation>,
}

impl HillSummary {
    pub(super) fn is_into_well(&self) -> bool {
        self.before.is_none()
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct WellRate {
    pub formula: Formula,
    pub ln_kappa: f64,
    pub bar: Option<f64>,
}

/// Parts that the loss adds to the bar.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct HillBar {
    pub levels: f64,
    pub shape: f64,
    pub zero_point: f64,
    pub barrier: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct HillRecord {
    /// Entry of `orbit.turning_points` on whose side it lies.
    pub side: usize,
    /// Height of its top against the saddle, without zero-point energies.
    pub height_hartree: f64,
    /// Its action in `ħ` at the energy of the orbit, and that of the barrier.
    pub action: f64,
    pub barrier_action: f64,
    /// The well in front of it is an end of the reaction.
    pub well_is_end: bool,
}

pub(super) const CSV_COLUMNS: [&str; 6] = [
    "further_hill_recommended",
    "further_hill_loss",
    "further_hill_bar",
    "further_hill_into_well_ln_kappa",
    "further_hill_ln_kappa",
    "further_hill_note",
];

pub(super) fn cells(row: &RateRecord) -> [String; CSV_COLUMNS.len()] {
    let Some(hill) = &row.further_hill else {
        return Default::default();
    };
    let number = |value| super::optional(Some(value));
    let bar = &hill.bar;
    [
        hill.recommended.to_string(),
        number(hill.loss),
        number(bar.levels + bar.shape + bar.zero_point + bar.barrier),
        number(hill.into_well.ln_kappa),
        number(hill.over_further_hill.ln_kappa),
        hill.note.clone(),
    ]
}

pub(super) fn validate(config: &WorkflowConfig) -> Result<(), SiError> {
    if config.well_is_end.is_some() && !crossover::is_asked(config) {
        return Err(SiError::value(
            "well_is_end needs uniform = true: without it no rate is recommended",
        ));
    }
    Ok(())
}

/// The row as it was before the hill, where one was counted.
pub(super) fn into_well(row: &RateRecord) -> Option<RateRecord> {
    let best = row.recommended.as_ref()?;
    if best.formula != Formula::OverFurtherHill {
        return None;
    }
    let mut before = row.clone();
    before.recommended = before.further_hill.take()?.before;
    Some(before)
}

/// The formula of the row without the hill.
pub(super) fn formula(row: &RateRecord) -> Option<Formula> {
    let best = row.recommended.as_ref()?;
    let into = (row.further_hill.as_ref()).and_then(|hill| hill.before.as_ref());
    Some(into.map_or(best.formula, |into| into.formula))
}

/// A hill with what its Hessians gave.
struct Known {
    side: usize,
    hill: Hill,
    across: Across,
    /// Frequencies across the path at its top.
    top: Vec<f64>,
    end: Verdict,
}

/// Whether the well in front of a hill is an end of the reaction.
#[derive(Clone, Debug, PartialEq)]
enum Verdict {
    /// Because of this.
    End(String),
    /// Because of this.
    Intermediate(String),
    /// Because of this.
    Open(String),
}

/// What the path and the hills on it need of the run.
struct Search<'a> {
    config: &'a WorkflowConfig,
    geometry: &'a Geometry,
    system: &'a ColdSystem<'a>,
    /// The one reactant of `[rate_constant]`, in bohr.
    reactant: Option<&'a [f64]>,
    saddle: &'a SaddleModes,
    /// Mass-weighted.
    hessian: Vec<f64>,
    beta_c: f64,
    size: Size,
    /// The energies near the reactant level already have the wave over all hills.
    wave: bool,
}

/// Where the coldest orbit turns on both sides, or the saddle.
struct Start {
    ratio: f64,
    own: OwnOrbit,
    turns: Option<[Vec<f64>; 2]>,
}

/// Take what a further hill sends back off the recommended rate of each row.
#[allow(clippy::too_many_arguments)]
pub(super) fn attach<P: Pes>(
    config: &WorkflowConfig,
    geometry: &Geometry,
    pes: &mut P,
    system: &ColdSystem<'_>,
    free: Option<&FreeCoordinates>,
    reactant: Option<&[f64]>,
    report: &mut WorkflowReport,
    mut monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    // The surrogate is an expansion about the saddle, and one of a formula has no wells.
    if matches!(config.pes.kind(), "eckart" | "gpridge") {
        return;
    }
    let Some(crossover) = &mut report.crossover else {
        return;
    };
    let (Some(saddle), Some(kelvin)) = (crossover.saddle.take(), crossover.temperature_k) else {
        return;
    };
    let beta_c = 1.0 / (KB_DEFAULT * effective_temperature(config, kelvin));
    let Some(start) = start(config, free, beta_c, &report.results) else {
        return;
    };
    let started = Instant::now();
    let mut search = HillSearch::default();
    let repeats = config.system.periodic || geometry.periodic_axes.contains(&true);
    if repeats && config.well_is_end != Some(false) {
        search.refusal = Some(format!(
            "in a periodic cell the wells beside the barrier count as ends of the reaction, and no \
             hill behind them was looked for. {KEY} = false does it"
        ));
        crossover.further_hill = Some(search);
        return;
    }
    let [barrier, width] = start.own.barrier(beta_c);
    let of_run = Search {
        config,
        geometry,
        system,
        reactant,
        hessian: hessian(&saddle, system.masses.len()),
        saddle: &saddle,
        beta_c,
        size: Size { barrier, width },
        wave: (crossover.path.as_ref()).is_some_and(|path| path.refusal.is_none()),
    };
    let (found, calls) = counted(pes, &mut monitor, |pes| {
        of_run.hills(pes, &start, &report.results, &mut search)
    });
    search.evaluations = calls;
    match found {
        Ok((profiles, hills)) => {
            for row in &mut report.results {
                of_run.apply(row, &profiles, &hills, &mut search);
            }
        }
        Err(error) => search.refusal = Some(error.to_string()),
    }
    if let Some(crossover) = &mut report.crossover {
        crossover.count(calls);
        crossover.wall_seconds += started.elapsed().as_secs_f64();
        crossover.further_hill = Some(search);
    }
}

fn hessian(saddle: &SaddleModes, d: usize) -> Vec<f64> {
    let mut hessian = vec![0.0; d * d];
    for (value, mode) in saddle.values.iter().zip(&saddle.vectors) {
        for i in 0..d {
            for j in 0..d {
                hessian[i * d + j] += value * mode[i] * mode[j];
            }
        }
    }
    hessian
}

/// The orbit whose action stands for the barrier in this row.
fn orbit_of(row: &RateRecord) -> Option<OwnOrbit> {
    row.recommended.as_ref()?;
    let bent = matches!(
        formula(row),
        Some(
            Formula::BendIntegrated
                | Formula::UniformBendIntegrated
                | Formula::BendIntegratedFromReactantLevel
        )
    );
    let of_bend = row.bend.as_ref().and_then(|bend| bend.own);
    let near = row.uniform.as_ref().and_then(|uniform| uniform.near);
    if bent {
        of_bend.or(near)
    } else {
        near.or(of_bend)
    }
}

fn start(
    config: &WorkflowConfig,
    free: Option<&FreeCoordinates>,
    beta_c: f64,
    rows: &[RateRecord],
) -> Option<Start> {
    let ratio =
        |row: &RateRecord| 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    let coldest = |turns: bool| {
        (rows.iter())
            .filter(|row| !turns || row.orbit.turning_points.is_some())
            .filter_map(|row| Some((ratio(row) / beta_c, orbit_of(row)?, row)))
            .max_by(|a, b| a.0.total_cmp(&b.0))
    };
    let (at, own, _) = coldest(false)?;
    let turns = coldest(true).filter(|(ratio, ..)| *ratio >= LONG);
    let turns = turns.and_then(|(_, _, row)| row.orbit.turning_points.as_ref());
    Some(Start {
        ratio: at,
        own,
        turns: turns.map(|turns| {
            [0, 1].map(|side| {
                let x: Vec<f64> = (turns[side].iter().flatten())
                    .map(|x| x * ANGSTROM_TO_BOHR)
                    .collect();
                free.map_or(x.clone(), |free| free.displacement(&x))
            })
        }),
    })
}

impl Search<'_> {
    fn zero_point(&self) -> f64 {
        0.5 * self.frequencies().sum::<f64>()
    }

    fn frequencies(&self) -> impl Iterator<Item = f64> + '_ {
        (self.saddle.values.iter())
            .filter(|curvature| **curvature > 0.0)
            .map(|curvature| curvature.sqrt())
    }

    fn terms(&self, row: &RateRecord) -> Terms {
        let kelvin = effective_temperature(self.config, row.temperature_k);
        Terms {
            ratio: 1.0 / (KB_DEFAULT * kelvin * self.beta_c),
            beta_c: self.beta_c,
            top: self.system.e_ts + self.zero_point(),
            level: row.reactant_level.as_ref().map(|level| level.level_hartree),
        }
    }

    /// The potential on both sides and the hills that some row feels.
    fn hills<P: Pes>(
        &self,
        pes: &mut P,
        start: &Start,
        rows: &[RateRecord],
        search: &mut HillSearch,
    ) -> Result<(Vec<Profile>, Vec<Known>), SiError> {
        let motion = system_motion(self.system)?;
        let mode: Vec<f64> = (self.saddle.mode.iter().zip(self.system.masses))
            .map(|(v, mass)| v * mass.sqrt())
            .collect();
        let (mut profiles, mut known) = (Vec::new(), Vec::new());
        for side in 0..2 {
            let sign = if side == 0 { 1.0 } else { -1.0 };
            let mode: Vec<f64> = mode.iter().map(|v| sign * v).collect();
            let from = start.turns.as_ref().map(|turns| &turns[side][..]);
            let (system, size) = (self.system, self.size);
            let path = floor(pes, system, motion, &self.hessian, from, &mode, size);
            let path = path.unwrap_or_else(|error| Floor {
                places: Vec::new(),
                ending: Ending::Lost(error.to_string()),
            });
            search.stations[side] = path.places.len();
            search.ends[side] = Some(match &path.ending {
                Ending::Flat => "flat",
                Ending::Wall => "wall",
                Ending::Lost(reason) => search.lose(side, reason),
            });
            let stations: Vec<[f64; 3]> = (path.places.iter())
                .map(|place| [place.s, place.energy, place.slope])
                .collect();
            let profile = Profile::new(&stations, path.ending == Ending::Flat);
            for hill in profile.hills(size.barrier) {
                if !self.is_felt(&profile, hill, rows) {
                    continue;
                }
                if !self.separates(pes, &path, &profile, &hill)? {
                    let reason = "it climbed a slope and came back into the same well";
                    search.ends[side] = Some(search.lose(side, reason));
                    break;
                }
                let deepest = place(&start.own, start.ratio, self.beta_c)[0];
                let (across, top) = self.modes(pes, &path, &profile, &hill, deepest)?;
                let end = self.verdict(pes, &path, &hill, &known, side);
                known.push(Known {
                    side,
                    hill,
                    across,
                    top,
                    end,
                });
            }
            profiles.push(profile);
        }
        Ok((profiles, known))
    }

    /// Whether the hill takes something off the rate of a row if it is a little
    /// higher. A row without a loss says why in [`Self::apply`], and the others go on.
    fn is_felt(&self, profile: &Profile, hill: Hill, rows: &[RateRecord]) -> bool {
        let lifted = Across::Constant(self.zero_point() + LIFTED * self.size.barrier);
        let behind = [Behind {
            profile,
            hills: vec![(hill, lifted)],
        }];
        rows.iter().any(|row| {
            orbit_of(row).is_some_and(|own| {
                rough_loss(&own, &behind, self.terms(row)).map_or(true, |loss| loss >= VISIBLE)
            })
        })
    }

    /// Whether the hill stands between its flanks. Every line from one side of a hill
    /// to the other crosses its ridge, which is nowhere lower than its pass. A path
    /// that climbs the wall of a well and slides back has the same profile.
    fn separates<P: Pes>(
        &self,
        pes: &mut P,
        path: &Floor,
        profile: &Profile,
        hill: &Hill,
    ) -> Result<bool, SiError> {
        let rise = hill.energy - hill.base;
        let [inner, outer] = (profile.flanks(hill, hill.base + 0.5 * rise)).map(|s| path.at(s).0);
        let motion = system_motion(self.system)?;
        let most = between(pes, self.system, motion, [&inner, &outer], self.size)?;
        Ok(most > hill.base + 0.75 * rise)
    }

    /// Zero-point energy across the path along a hill, from its top and from both
    /// flanks at the energy of the coldest orbit, `deepest` below the saddle. And
    /// the frequencies at the top.
    fn modes<P: Pes>(
        &self,
        pes: &mut P,
        path: &Floor,
        profile: &Profile,
        hill: &Hill,
        deepest: f64,
    ) -> Result<(Across, Vec<f64>), SiError> {
        let motion = system_motion(self.system)?;
        // Not so close to the top that a curve through the three means nothing.
        let energy =
            (self.system.e_ts - deepest).min(hill.energy - 0.3 * (hill.energy - hill.base));
        let [inner, outer] = profile.flanks(hill, energy);
        let mut top = Vec::new();
        let mut three = [(0.0, 0.0); 3];
        for (entry, s) in three.iter_mut().zip([inner, hill.s, outer]) {
            let (q, along) = path.at(s);
            let (value, found) = across(pes, self.system, motion, &q, &along, self.size)?;
            if s == hill.s {
                top = found;
            }
            *entry = (s, value);
        }
        Ok((Across::Along(three, true), top))
    }

    /// Whether the well in front of `hill` ends the reaction. A well behind one
    /// that does is behind the end.
    fn verdict<P: Pes>(
        &self,
        pes: &mut P,
        path: &Floor,
        hill: &Hill,
        known: &[Known],
        side: usize,
    ) -> Verdict {
        if let Some(end) = self.config.well_is_end {
            let because = format!("{KEY} = {end} says so");
            return if end {
                Verdict::End(because)
            } else {
                Verdict::Intermediate(because)
            };
        }
        let nearer = known.iter().rev().find(|known| known.side == side);
        if let Some(end @ Verdict::End(_)) = nearer.map(|known| &known.end) {
            return end.clone();
        }
        let Some(reactants) = &self.config.rate_constant else {
            return Verdict::Open("the input gives no reactant to compare the well with".into());
        };
        if reactants.reactants.len() > 1 {
            let because = "the reactants of rate_constant are separate molecules";
            return Verdict::Intermediate(because.into());
        }
        let Some(reactant) = self.reactant else {
            return Verdict::Open("the reactant of rate_constant was not found".into());
        };
        match self.compared(pes, path, hill, reactant) {
            Ok(verdict) => verdict,
            Err(error) => Verdict::Open(format!(
                "the well could not be compared with the reactant of rate_constant: {error}"
            )),
        }
    }

    fn compared<P: Pes>(
        &self,
        pes: &mut P,
        path: &Floor,
        hill: &Hill,
        reactant: &[f64],
    ) -> Result<Verdict, SiError> {
        let motion = system_motion(self.system)?;
        let (q, _) = path.at(hill.well);
        let (system, size) = (self.system, self.size);
        let (well, energy) = minimum(pes, system, motion, &self.hessian, q, size)?;
        let apart = (energy - pes.settled(reactant)?.0).abs();
        let distance = symmetry::distance(self.geometry, &well, reactant);
        let far = distance.is_none_or(|distance| distance > OTHER[0]);
        Ok(if apart > OTHER[1] || far {
            Verdict::Intermediate("the reactant of rate_constant is another minimum".into())
        } else if apart <= SAME[1] && distance.is_some_and(|distance| distance <= SAME[0]) {
            Verdict::End("the well holds the reactant of rate_constant".into())
        } else {
            Verdict::Open(
                "the well is close to the reactant of rate_constant and not equal to it".into(),
            )
        })
    }

    fn apply(
        &self,
        row: &mut RateRecord,
        profiles: &[Profile],
        hills: &[Known],
        search: &mut HillSearch,
    ) {
        let (Some(own), Some(best)) = (orbit_of(row), row.recommended.clone()) else {
            return;
        };
        let counted: Vec<&Known> = (hills.iter())
            .filter(|known| !matches!(known.end, Verdict::End(_)))
            .collect();
        let all: Vec<&Known> = hills.iter().collect();
        let mut found = None;
        for (group, over) in [(&counted, true), (&all, false)] {
            match self.loss(row, &own, profiles, group) {
                Ok(loss) if loss.loss >= VISIBLE => {
                    found = Some((loss, over));
                    break;
                }
                Ok(_) => {}
                Err(error) => {
                    search.refusal = Some(format!("{} K: {error}", row.temperature_k));
                    return;
                }
            }
        }
        let Some((loss, over)) = found else { return };
        let from_level = matches!(
            best.formula,
            Formula::FromReactantLevel | Formula::BendIntegratedFromReactantLevel
        );
        if self.wave && from_level {
            return;
        }
        let terms = self.terms(row);
        let [depth, action] = place(&own, terms.ratio, terms.beta_c);
        let records = (hills.iter())
            .map(|known| HillRecord {
                side: known.side,
                height_hartree: known.hill.energy - self.system.e_ts,
                action: profiles[known.side].action(&known.hill, &known.across, terms.top - depth),
                barrier_action: action,
                well_is_end: matches!(known.end, Verdict::End(_)),
            })
            .collect();
        let total = loss.bar.total();
        let why = |wanted: bool| {
            (hills.iter())
                .map(|known| &known.end)
                .find_map(|end| match end {
                    Verdict::End(why) if !wanted => Some((why.as_str(), true)),
                    Verdict::Intermediate(why) if wanted => Some((why.as_str(), true)),
                    Verdict::Open(why) if wanted => Some((why.as_str(), false)),
                    _ => None,
                })
                .unwrap_or(("", true))
        };
        let other = if over {
            best.ln_kappa
        } else {
            best.ln_kappa - loss.loss
        };
        let (because, sure) = why(over);
        let note = if over {
            let key = if sure && self.config.well_is_end.is_some() {
                String::new()
            } else {
                format!(". {KEY} = true gives that one")
            };
            format!(
                "this rate is the one over the barrier and over a further hill behind the well \
                 beside it, because {because}. The rate into the well has ln kappa = {other:.2} \
                 and is the right one {COLLISIONS}{key}"
            )
        } else {
            format!(
                "this rate is into the well beside the barrier and not over the further hill \
                 behind it, because {because}. Over both, ln kappa would be {other:.2}"
            )
        };
        let summary = HillSummary {
            recommended: if over {
                Formula::OverFurtherHill.name()
            } else {
                "into-well"
            },
            into_well: WellRate {
                formula: best.formula,
                ln_kappa: best.ln_kappa,
                bar: best.bar,
            },
            over_further_hill: WellRate {
                formula: Formula::OverFurtherHill,
                ln_kappa: best.ln_kappa - loss.loss,
                bar: best.bar.map(|bar| bar + total),
            },
            loss: loss.loss,
            bar: HillBar {
                levels: loss.bar.levels,
                shape: loss.bar.shape,
                zero_point: loss.bar.zero_point,
                barrier: loss.bar.barrier,
            },
            hills: records,
            note,
            before: over.then(|| best.clone()),
        };
        if over {
            row.recommended = Some(Recommendation {
                formula: Formula::OverFurtherHill,
                ln_kappa: summary.over_further_hill.ln_kappa,
                bar: summary.over_further_hill.bar,
                reason: format!(
                    "the well beside the barrier leads on over a further hill, which takes {:.2} \
                     off the {} rate into the well. That one was the choice because {}",
                    loss.loss,
                    best.formula.name(),
                    best.reason
                ),
                zero_point_push: best.zero_point_push,
                numerical: best.numerical,
            });
            row.warn(&summary.note);
            if let Some(first_order) = &mut row.anharmonic {
                first_order.leave_out(FIRST_ORDER);
            }
        }
        row.further_hill = Some(summary);
    }

    fn loss(
        &self,
        row: &RateRecord,
        own: &OwnOrbit,
        profiles: &[Profile],
        hills: &[&Known],
    ) -> Result<Loss, SiError> {
        if hills.is_empty() {
            return Ok(Loss::default());
        }
        let behind: Vec<Behind<'_>> = (profiles.iter().enumerate())
            .map(|(side, profile)| Behind {
                profile,
                hills: (hills.iter())
                    .filter(|known| known.side == side)
                    .map(|known| (known.hill, known.across))
                    .collect(),
            })
            .collect();
        let terms = self.terms(row);
        let beta = terms.ratio * terms.beta_c;
        let heat = |omega: f64| -(-(-(beta * omega).max(SOFTEST)).exp()).ln_1p();
        let of_saddle: f64 = self.frequencies().map(heat).sum();
        let thermal = (hills.iter())
            .map(|known| known.top.iter().copied().map(heat).sum::<f64>() - of_saddle)
            .fold(0.0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
        loss(own, &behind, terms, thermal)
    }
}

#[cfg(test)]
mod tests;
