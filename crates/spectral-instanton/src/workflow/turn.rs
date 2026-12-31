//! The turn of a part of the molecule that a soft mode of the saddle is.
//!
//! The plain rate has every mode across the path as a harmonic vibration. A soft one
//! that turns a group about a bond is not that: its atoms move on arcs, over several
//! wells. On models with an exact rate half of the plain rates were outside their error
//! bars there, and none of the rates integrated over the turn. The mode alone does not show
//! it, because the first order can be small where the rate is wrong. So the run looks for
//! such a mode at the saddle and integrates over it without being asked.

use std::fmt;

use serde::de::{value::MapAccessDeserializer, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use super::coupling::LARGEST;
use super::crossover::{counted, Formula, UniformCalls};
use super::{
    row_is_refused, surface_takes_bend, RateRecord, RotationSummary, SurfaceSnapshot,
    WorkflowCommand, WorkflowConfig, WorkflowReport, RateFormula, UNCERTAIN,
};
use crate::rotation::find::{find, find_all, FoundTurn};
use crate::rotation::pair::coupling_of_turns;
use crate::rotation::{Rotation, RotationBar, RotationRate, RotationSettings};
use crate::step_error::Orbit;
use crate::{ColdOptions, ColdSystem, Pes, KB_DEFAULT};

const AU_TO_CM1: f64 = 219_474.631_363_2;

/// The key `internal_rotation` of the configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InternalRotation {
    /// Integrate over this rotation.
    Named(Rotation),
    /// Whether to integrate over a turn that the run finds itself. Default: yes.
    Found(bool),
}

impl<'de> Deserialize<'de> for InternalRotation {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        struct Either;
        impl<'de> Visitor<'de> for Either {
            type Value = InternalRotation;
            fn expecting(&self, out: &mut fmt::Formatter) -> fmt::Result {
                out.write_str("true, false or a table with axis, rotor and frame")
            }
            fn visit_bool<E>(self, on: bool) -> Result<Self::Value, E> {
                Ok(InternalRotation::Found(on))
            }
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                Rotation::deserialize(MapAccessDeserializer::new(map)).map(InternalRotation::Named)
            }
        }
        from.deserialize_any(Either)
    }
}

/// A mode of the saddle that is a turn, or one of several turns that share their modes.
#[derive(Clone, Debug, Serialize)]
pub struct SoftTurn {
    #[serde(flatten)]
    pub rotation: Rotation,
    /// Square of the overlap of the mode with the rigid turn. Among several turns that of
    /// all modes softer than the barrier together.
    pub overlap_squared: f64,
    pub wavenumber_cm1: f64,
    /// Whether the run integrates over it below the crossover temperature.
    pub integrated: bool,
    pub evaluations: UniformCalls,
}

impl WorkflowConfig {
    /// The rotation that the configuration names.
    pub(super) fn named_turn(&self) -> Option<&Rotation> {
        match &self.internal_rotation {
            Some(InternalRotation::Named(rotation)) => Some(rotation),
            _ => None,
        }
    }

    /// The rotation that the run integrates over.
    pub(super) fn turn(&self) -> Option<&Rotation> {
        let found = self.soft_turn.as_ref().filter(|turn| turn.integrated);
        let named = self.named_turn();
        // Among several turns its groups leave out what the others move.
        let first = (self.soft_turns.first())
            .filter(|turn| turn.integrated)
            .filter(|turn| named.is_none_or(|named| is_on(named, &turn.rotation)));
        (first.map(|turn| &turn.rotation))
            .or(named)
            .or(found.map(|turn| &turn.rotation))
    }

    /// The rotation that a rate has harmonic unless it is integrated over it.
    pub(super) fn any_turn(&self) -> Option<&Rotation> {
        let found = self.soft_turn.as_ref().or(self.soft_turns.first());
        self.named_turn().or(found.map(|turn| &turn.rotation))
    }
}

/// Whether both turns are about the same two atoms.
fn is_on(one: &Rotation, other: &Rotation) -> bool {
    other.axis.iter().all(|atom| one.axis.contains(atom))
}

/// Look for a turn at the saddle and give the configuration that knows it.
pub(super) fn look<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) -> Option<WorkflowConfig> {
    let looks = report.command == WorkflowCommand::Rate
        && system.molecule
        && !system.periodic
        && surface_takes_bend(&config.pes)
        && monitor(pes).failure.is_none();
    if !looks {
        return None;
    }
    let (found, evaluations) = counted(pes, monitor, |pes| {
        let motion = crate::cold::system_motion(system)?;
        let modes = crate::cbe::saddle_modes(pes, system.x_ts, system.masses, motion)?;
        let one = match config.named_turn() {
            Some(_) => None,
            None => find(system.x_ts, system.masses, &modes)?,
        };
        let first = config
            .named_turn()
            .or(one.as_ref().map(|one| &one.rotation));
        let all = find_all(system.x_ts, system.masses, &modes, first)?;
        Ok((one, all))
    });
    let (one, all) = found.unwrap_or_else(|error| {
        eprintln!("spectral-instanton: no turn was looked for at the saddle: {error}");
        (None, Vec::new())
    });
    // A bend that is asked for by name is integrated in place of the turn.
    let off = config.internal_rotation == Some(InternalRotation::Found(false));
    let integrates = !off && config.bend_integral != Some(true);
    let of = |found: FoundTurn, integrated: bool| SoftTurn {
        rotation: found.rotation,
        overlap_squared: found.overlap,
        wavenumber_cm1: found.curvature.sqrt() * AU_TO_CM1,
        integrated,
        evaluations,
    };
    let all = if all.len() > 1 { all } else { Vec::new() };
    // The bend of the atom that crosses can look like a turn too. It gives way to the turns.
    let first = |one: FoundTurn| match all.first() {
        None => Some(one),
        Some(own) => is_on(&one.rotation, &own.rotation).then(|| FoundTurn {
            rotation: own.rotation.clone(),
            ..one
        }),
    };
    let one = one.and_then(first).map(|one| of(one, integrates));
    let all: Vec<SoftTurn> = all.into_iter().map(|own| of(own, integrates)).collect();
    if one.is_none() && all.is_empty() {
        return None;
    }
    report.soft_turn = one.clone();
    report.soft_turns = all.clone();
    Some(WorkflowConfig {
        soft_turn: one,
        soft_turns: all,
        ..config.clone()
    })
}

/// What the integral over one of several turns gave in a row. See
/// [`super::RotationSummary::turns`].
#[derive(Clone, Debug, Serialize)]
pub struct TurnIntegral {
    #[serde(flatten)]
    pub rotation: Rotation,
    /// Whether the rate of the row holds it.
    pub integrated: bool,
    /// Change of `ln κ` from the integral over this turn alone, and its bar without the
    /// part of the Gaussian rate.
    pub change: Option<f64>,
    pub bar: Option<f64>,
    pub symmetry_number: Option<usize>,
    pub action_range: Option<f64>,
    pub exchange: Option<f64>,
    pub angles: Option<usize>,
    pub beads: Option<[usize; 2]>,
    pub refusal: Option<String>,
}

impl TurnIntegral {
    fn of(rotation: &Rotation, rate: Result<&RotationRate, String>) -> Self {
        let known = rate.as_ref().ok().copied();
        let bar = |rate: &RotationRate| rate.bar.total() - rate.bar.gaussian;
        Self {
            rotation: rotation.clone(),
            integrated: false,
            change: known.map(|rate| rate.log_kappa - rate.gaussian),
            bar: known.map(bar),
            symmetry_number: known.map(|rate| rate.symmetry),
            action_range: known.map(|rate| rate.action_range),
            exchange: known.map(|rate| rate.exchange),
            angles: known.map(|rate| rate.angles),
            beads: known.map(|rate| rate.beads),
            refusal: rate.err(),
        }
    }
}

/// The integrals over the turns of a row beside the first one, and what the coupling
/// between the turns does to their sum.
pub(super) struct Further {
    turns: Vec<TurnIntegral>,
    bars: RotationBar,
    coupling: Option<f64>,
}

/// Integrate over each further turn by itself, from the same orbit and Gaussian rate as
/// `first`, which takes the calls.
pub(super) fn further<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    temperature: f64,
    orbit: &Orbit,
    options: &dyn Fn() -> ColdOptions<'static>,
    first: &mut RotationRate,
) -> Option<Further> {
    let own = config.turn()?;
    if config.soft_turns.is_empty() {
        return None;
    }
    let mut out = Further {
        turns: vec![TurnIntegral::of(own, Ok(first))],
        bars: RotationBar {
            gaussian: 0.0,
            beads: 0.0,
            angle: 0.0,
            coordinate: 0.0,
            winding: 0.0,
        },
        coupling: None,
    };
    out.turns[0].integrated = true;
    let others = config.soft_turns.iter().map(|turn| &turn.rotation);
    let others: Vec<&Rotation> = others.filter(|turn| *turn != own).collect();
    let unstable = || "the orbit from the saddle is unstable against a turn".to_string();
    let mut all_known = true;
    for turn in &others {
        let rate = if first.turned.is_some() || !all_known {
            // One turn that stays harmonic takes the `ok` already.
            Err(if first.turned.is_some() {
                unstable()
            } else {
                "another turn was refused".to_string()
            })
        } else {
            crate::rotation::integrate_over_rotation(
                pes,
                system,
                temperature,
                turn,
                &RotationSettings::default(),
                orbit,
                Some((first.gaussian, first.gaussian_bar)),
                options(),
                |_| {},
            )
            .map_err(|error| error.to_string())
            .and_then(|rate| match rate.turned {
                Some(_) => Err(unstable()),
                None => Ok(rate),
            })
        };
        match &rate {
            Ok(rate) => {
                first.forces += rate.forces;
                first.hvps += rate.hvps;
                out.bars.beads += rate.bar.beads;
                out.bars.angle += rate.bar.angle;
                out.bars.coordinate += rate.bar.coordinate;
                out.bars.winding += rate.bar.winding;
            }
            Err(_) => all_known = false,
        }
        out.turns
            .push(TurnIntegral::of(turn, rate.as_ref().map_err(String::clone)));
    }
    if !all_known {
        return Some(out);
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let turns: Vec<&Rotation> = std::iter::once(own).chain(others).collect();
    let mut sum = 0.0;
    for (k, one) in turns.iter().enumerate() {
        for other in &turns[..k] {
            match coupling_of_turns(pes, system, beta, [other, one], orbit) {
                Ok((error, forces)) => {
                    sum += error.abs();
                    first.forces += forces;
                }
                Err(error) => {
                    out.refuse(&format!(
                        "its coupling to the other turn is unknown: {error}"
                    ));
                    return Some(out);
                }
            }
        }
    }
    out.coupling = Some(sum);
    if sum > LARGEST {
        out.refuse(&format!(
            "the coupling between the turns moves the sum of their integrals by {sum:.3} in ln \
             kappa, more than {LARGEST}"
        ));
    }
    Some(out)
}

impl Further {
    fn refuse(&mut self, why: &str) {
        for turn in &mut self.turns[1..] {
            turn.refusal.get_or_insert_with(|| why.to_string());
        }
    }

    /// Put the integrals beside the one of the first turn, and their changes into the rate
    /// of the row where none was refused.
    pub(super) fn add_to(mut self, summary: &mut RotationSummary) {
        if summary.refusal.is_some() {
            return;
        }
        if self.turns.iter().all(|turn| turn.refusal.is_none()) {
            let change: f64 = self.turns[1..].iter().filter_map(|turn| turn.change).sum();
            self.turns
                .iter_mut()
                .for_each(|turn| turn.integrated = true);
            let coupling = self.coupling.unwrap_or(0.0);
            let own = &mut summary.integrated;
            own.ln_kappa = own.ln_kappa.map(|value| value + change);
            let add = |to: &mut Option<f64>, part: f64| *to = to.map(|own| own + part);
            add(&mut own.bar.total, self.bars.total() + coupling);
            add(&mut own.bar.beads, self.bars.beads);
            add(&mut own.bar.angle, self.bars.angle);
            add(&mut own.bar.coordinate, self.bars.coordinate);
            add(&mut own.bar.winding, self.bars.winding);
            own.bar.coupling = Some(coupling);
            add_factor(&mut summary.integrated_over_gaussian, change);
        }
        summary.coupling = self.coupling;
        summary.turns = self.turns;
    }
}

fn add_factor(to: &mut Option<f64>, change: f64) {
    *to = to.map(|own| own * change.exp());
}

/// The turns that the integral of a row holds, or would hold.
pub(super) fn held<'a>(config: &'a WorkflowConfig, row: &'a RateRecord) -> Vec<&'a Rotation> {
    match &row.internal_rotation {
        Some(own) if !own.turns.is_empty() => (own.turns.iter())
            .filter(|turn| turn.integrated)
            .map(|turn| &turn.rotation)
            .collect(),
        _ => config.turn().into_iter().collect(),
    }
}

/// Take the `ok` from the rates that have one of several turns as a harmonic vibration.
pub(super) fn charge(config: &WorkflowConfig, report: &mut WorkflowReport) {
    if report.soft_turns.is_empty() {
        return;
    }
    for row in &mut report.results {
        if row_is_refused(row.status, row.refusal.is_some()) {
            continue;
        }
        let Some(text) = left_harmonic(config, &report.soft_turns, row) else {
            continue;
        };
        row.warn(&text);
        if row.status == "ok" {
            row.status = UNCERTAIN;
        }
    }
}

/// Which of the turns the rate of the row has as harmonic vibrations.
fn left_harmonic(config: &WorkflowConfig, turns: &[SoftTurn], row: &RateRecord) -> Option<String> {
    let over_turn = match &row.recommended {
        Some(best) => matches!(
            best.formula,
            Formula::RotationIntegrated | Formula::UniformRotationIntegrated
        ),
        None => row.formula == Some(RateFormula::RotationIntegrated),
    };
    let held = if over_turn {
        held(config, row)
    } else {
        Vec::new()
    };
    let left: Vec<&Rotation> = (turns.iter())
        .map(|turn| &turn.rotation)
        .filter(|turn| !held.contains(turn))
        .collect();
    if left.is_empty() {
        return None;
    }
    let names = |turns: &[&Rotation]| {
        let names: Vec<_> = turns.iter().map(|turn| name(turn)).collect();
        names.join(", and ")
    };
    let why = (row.internal_rotation.as_ref())
        .and_then(|own| own.turns.iter().find_map(|turn| turn.refusal.clone()))
        .map_or(String::new(), |why| format!(", because {why}"));
    let held = match held.is_empty() {
        true => String::new(),
        false => format!(". It is integrated over {} only{why}", names(&held)),
    };
    Some(format!(
        "this rate is uncertain: the saddle has {} soft turns, and it has {} as harmonic. As a \
         harmonic vibration a turn is wrong by an unknown amount, which the bar does not \
         contain{held}",
        turns.len(),
        names(&left)
    ))
}

/// Which atoms turn, counted from zero as in the configuration.
pub(super) fn name(rotation: &Rotation) -> String {
    let list = |atoms: &[usize]| match atoms {
        [atom] => format!("atom {atom}"),
        _ => {
            let atoms: Vec<_> = atoms.iter().map(usize::to_string).collect();
            format!("atoms {}", atoms.join(", "))
        }
    };
    format!(
        "the turn of {} against {} about the line from atom {} to atom {} (counted from 0)",
        list(&rotation.rotor),
        list(&rotation.frame),
        rotation.axis[0],
        rotation.axis[1]
    )
}

/// The table of the configuration that names the turn.
pub(super) fn table(rotation: &Rotation) -> String {
    let Rotation { axis, rotor, frame } = rotation;
    format!("internal_rotation = {{ axis = {axis:?}, rotor = {rotor:?}, frame = {frame:?} }}")
}

/// The line of the text report about the turn.
pub(super) fn note(turn: &SoftTurn) -> String {
    let what = if turn.integrated {
        "Below the crossover temperature the rate is integrated over it. internal_rotation = false \
         turns that off"
    } else {
        "The rate is not integrated over it, because the configuration says so"
    };
    format!(
        "A soft vibration of the saddle, {:.0} cm-1, is {}. {what}.",
        turn.wavenumber_cm1,
        name(&turn.rotation)
    )
}

/// The line of the text report about several turns.
pub(super) fn note_of_all(turns: &[SoftTurn]) -> Option<String> {
    let names: Vec<_> = (turns.iter())
        .map(|turn| format!("{} ({:.0} cm-1)", name(&turn.rotation), turn.wavenumber_cm1))
        .collect();
    (!names.is_empty()).then(|| {
        format!(
            "The saddle has {} soft turns: {}. A rate that is not integrated over all of them is \
             uncertain.",
            names.len(),
            names.join(", and ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(line: &str) -> Result<WorkflowConfig, toml::de::Error> {
        toml::from_str(&format!(
            "temperatures = [60.0]\n{line}\n[system]\nname = \"turn\"\nmolecule = true\n[pes]\n\
             kind = \"cbe\"\nlibrary = \"libcbe.so\"\n"
        ))
    }

    fn rotation() -> Rotation {
        Rotation {
            axis: [1, 5],
            rotor: vec![6],
            frame: vec![2, 3, 4],
        }
    }

    fn with_found(line: &str, integrated: bool) -> WorkflowConfig {
        let mut config = config(line).expect("a configuration");
        config.soft_turn = Some(SoftTurn {
            rotation: rotation(),
            overlap_squared: 1.0,
            wavenumber_cm1: 31.0,
            integrated,
            evaluations: UniformCalls::default(),
        });
        config
    }

    #[test]
    fn the_key_takes_a_word_or_a_table() {
        let read = |line: &str| config(line).expect("a configuration").internal_rotation;
        assert_eq!(read(""), None);
        let off = Some(InternalRotation::Found(false));
        assert_eq!(read("internal_rotation = false"), off);
        let table = table(&rotation());
        assert_eq!(read(&table), Some(InternalRotation::Named(rotation())));
        let error = config("internal_rotation = 3").expect_err("a number");
        assert!(
            error.to_string().contains("true, false or a table"),
            "{error}"
        );
        let error = config("internal_rotation = { axis = [1, 5] }").expect_err("half a table");
        assert!(error.to_string().contains("rotor"), "{error}");
    }

    #[test]
    fn a_turn_that_is_found_is_integrated_in_place_of_the_bend() {
        let bare = config("").expect("a configuration");
        assert!(bare.turn().is_none() && bare.any_turn().is_none());
        assert!(super::super::integrates_bend(&bare));
        let on = with_found("", true);
        assert_eq!(on.turn(), Some(&rotation()));
        assert!(on.named_turn().is_none() && !super::super::integrates_bend(&on));
        let off = with_found("internal_rotation = false", false);
        assert!(off.turn().is_none() && super::super::integrates_bend(&off));
        assert_eq!(off.any_turn(), Some(&rotation()));
    }

    #[test]
    fn a_rate_is_ok_with_two_turns_only_where_it_is_integrated_over_both() {
        let turn = |rotor: usize, integrated: bool| SoftTurn {
            rotation: Rotation {
                axis: [0, rotor - 3],
                rotor: vec![rotor],
                frame: vec![2, 3],
            },
            overlap_squared: 1.0,
            wavenumber_cm1: 120.0,
            integrated,
            evaluations: UniformCalls::default(),
        };
        let mut row = RateRecord {
            formula: Some(RateFormula::Gaussian),
            ..RateRecord::default()
        };
        let turns = [turn(4, true), turn(5, true)];
        let mut config = config("").expect("a configuration");
        config.soft_turns = turns.to_vec();
        assert_eq!(config.turn(), Some(&turns[0].rotation));
        let text = left_harmonic(&config, &turns, &row).expect("both are left");
        assert!(
            text.contains("2 soft turns") && !text.contains("integrated over"),
            "{text}"
        );
        assert!(text.contains(&name(&turns[0].rotation)), "{text}");
        assert!(text.contains(&name(&turns[1].rotation)), "{text}");

        // A row above the crossover has no integral, and one below it has those that it held.
        row.formula = Some(RateFormula::RotationIntegrated);
        let part = |turn: &SoftTurn, change: f64, refusal: Option<&str>| TurnIntegral {
            change: Some(change),
            bar: Some(0.03),
            refusal: refusal.map(str::to_string),
            ..TurnIntegral::of(&turn.rotation, Err(String::new()))
        };
        let further = |refusal: Option<&str>| Further {
            turns: vec![part(&turns[0], 0.5, None), part(&turns[1], 0.7, refusal)],
            bars: RotationBar {
                gaussian: 0.0,
                beads: 0.01,
                angle: 0.02,
                coordinate: 0.0,
                winding: 0.0,
            },
            coupling: Some(0.1),
        };
        let mut summary = RotationSummary::default();
        summary.integrated.ln_kappa = Some(3.0);
        summary.integrated.bar.total = Some(0.05);
        summary.integrated.bar.beads = Some(0.01);
        summary.integrated_over_gaussian = Some(0.5_f64.exp());

        let mut refused = summary.clone();
        let mut left = further(Some("the ring was lost"));
        left.turns[0].integrated = true;
        left.add_to(&mut refused);
        assert_eq!(refused.integrated.ln_kappa, Some(3.0));
        assert_eq!(refused.integrated.bar.total, Some(0.05));
        row.internal_rotation = Some(refused);
        let text = left_harmonic(&config, &turns, &row).expect("one is left");
        let (left, held) = text.split_once("integrated over").expect("both are named");
        assert!(left.contains(&name(&turns[1].rotation)), "{text}");
        assert!(held.contains(&name(&turns[0].rotation)), "{text}");
        assert!(held.contains("because the ring was lost"), "{text}");

        further(None).add_to(&mut summary);
        let close = |a: Option<f64>, b: f64| (a.expect("a number") - b).abs() < 1e-12;
        assert!(close(summary.integrated.ln_kappa, 3.7));
        assert!(close(summary.integrated.bar.total, 0.18));
        assert!(close(summary.integrated.bar.beads, 0.02));
        assert!(close(summary.integrated.bar.coupling, 0.1));
        assert!(close(summary.integrated_over_gaussian, 1.2_f64.exp()));
        row.internal_rotation = Some(summary);
        assert!(left_harmonic(&config, &turns, &row).is_none());
    }
}
