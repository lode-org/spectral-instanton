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

use super::crossover::{counted, UniformCalls};
use super::{surface_takes_bend, SurfaceSnapshot, WorkflowCommand, WorkflowConfig, WorkflowReport};
use crate::rotation::find::find;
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

/// A mode of the saddle that is a turn.
#[derive(Clone, Debug, Serialize)]
pub struct SoftTurn {
    #[serde(flatten)]
    pub rotation: Rotation,
    /// Square of the overlap of the mode with the rigid turn.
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
        && config.named_turn().is_none()
        && monitor(pes).failure.is_none();
    if !looks {
        return None;
    }
    let (found, evaluations) = counted(pes, monitor, |pes| {
        let motion = crate::cold::system_motion(system)?;
        let modes = crate::cbe::saddle_modes(pes, system.x_ts, system.masses, motion)?;
        find(system.x_ts, system.masses, &modes)
    });
    let found = found.unwrap_or_else(|error| {
        eprintln!("spectral-instanton: no turn was looked for at the saddle: {error}");
        None
    })?;
    // A bend that is asked for by name is integrated in place of the turn.
    let off = config.internal_rotation == Some(InternalRotation::Found(false));
    let turn = SoftTurn {
        rotation: found.rotation,
        overlap_squared: found.overlap,
        wavenumber_cm1: found.curvature.sqrt() * AU_TO_CM1,
        integrated: !off && config.bend_integral != Some(true),
        evaluations,
    };
    report.soft_turn = Some(turn.clone());
    Some(WorkflowConfig {
        soft_turn: Some(turn),
        ..config.clone()
    })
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
}
