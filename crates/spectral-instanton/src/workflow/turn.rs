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

use super::crossover::{counted, Formula, UniformCalls};
use super::{
    row_is_refused, surface_takes_bend, RateRecord, SurfaceSnapshot, WorkflowCommand,
    WorkflowConfig, WorkflowReport, RateFormula, UNCERTAIN,
};
use crate::rotation::find::{find, find_all, FoundTurn};
use crate::rotation::Rotation;
use crate::{ColdSystem, Pes};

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
        self.named_turn().or(found.map(|turn| &turn.rotation))
    }

    /// The rotation that a rate has harmonic unless it is integrated over it.
    pub(super) fn any_turn(&self) -> Option<&Rotation> {
        let found = self.soft_turn.as_ref().map(|turn| &turn.rotation);
        self.named_turn().or(found)
    }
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
    let one = one.map(|one| of(one, integrates));
    let named = config.named_turn();
    let chosen = named.or(one
        .as_ref()
        .filter(|one| one.integrated)
        .map(|one| &one.rotation));
    let all: Vec<SoftTurn> = (all.into_iter())
        .map(|turn| {
            let integrated = Some(&turn.rotation) == chosen;
            of(turn, integrated)
        })
        .collect();
    // One turn is that of `one`, or the run has no name for it.
    let all = if all.len() > 1 { all } else { Vec::new() };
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

/// Take the `ok` from the rates that have one of several turns as a harmonic vibration.
pub(super) fn charge(report: &mut WorkflowReport) {
    if report.soft_turns.is_empty() {
        return;
    }
    for row in &mut report.results {
        if row_is_refused(row.status, row.refusal.is_some()) {
            continue;
        }
        let Some(text) = left_harmonic(&report.soft_turns, row) else {
            continue;
        };
        row.warn(&text);
        if row.status == "ok" {
            row.status = UNCERTAIN;
        }
    }
}

/// Which of the turns the rate of the row has as harmonic vibrations.
fn left_harmonic(turns: &[SoftTurn], row: &RateRecord) -> Option<String> {
    let over_turn = match &row.recommended {
        Some(best) => matches!(
            best.formula,
            Formula::RotationIntegrated | Formula::UniformRotationIntegrated
        ),
        None => row.formula == Some(RateFormula::RotationIntegrated),
    };
    let (held, left): (Vec<_>, Vec<_>) =
        (turns.iter()).partition(|turn| over_turn && turn.integrated);
    if left.is_empty() {
        return None;
    }
    let names = |turns: &[&SoftTurn]| {
        let names: Vec<_> = turns.iter().map(|turn| name(&turn.rotation)).collect();
        names.join(", and ")
    };
    let held = match held.is_empty() {
        true => String::new(),
        false => format!(". It is integrated over {}", names(&held)),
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
    fn a_rate_with_one_of_two_turns_as_a_vibration_is_not_ok() {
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
        let turns = [turn(4, true), turn(5, false)];
        let text = left_harmonic(&turns, &row).expect("both are left");
        assert!(
            text.contains("2 soft turns") && !text.contains("integrated over"),
            "{text}"
        );
        assert!(text.contains(&name(&turns[0].rotation)), "{text}");
        assert!(text.contains(&name(&turns[1].rotation)), "{text}");

        row.formula = Some(RateFormula::RotationIntegrated);
        let text = left_harmonic(&turns, &row).expect("one is left");
        let (left, held) = text.split_once("integrated over").expect("both are named");
        assert!(left.contains(&name(&turns[1].rotation)), "{text}");
        assert!(held.contains(&name(&turns[0].rotation)), "{text}");
        assert!(left_harmonic(&[turn(4, true), turn(5, true)], &row).is_none());
    }
}
