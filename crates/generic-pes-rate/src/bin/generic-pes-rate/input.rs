//! The input file.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use clap::ValueEnum;
use generic_pes_rate::{masses_from_dalton, RigidFrame, Station, AMU_AU};
use serde::{Deserialize, Serialize};

/// Version of the keys of the input and of the fields of the report.
pub const SCHEMA_VERSION: u32 = 1;

/// Where the built-in barrier has come down to nothing, in units of its width.
const FAR: f64 = 40.0;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    #[serde(default = "schema_version")]
    schema_version: u32,
    /// Kelvin. The command line may have them instead.
    #[serde(default)]
    pub temperatures: Vec<f64>,
    pub system: System,
    pub pes: Potential,
    #[serde(default)]
    pub output: Output,
}

fn schema_version() -> u32 {
    SCHEMA_VERSION
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct System {
    pub name: String,
    /// Dalton, one for each coordinate or, in a [`Frame`] of atoms, for each
    /// atom.
    masses_amu: Vec<f64>,
}

/// Hartree and bohr.
#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Potential {
    /// `barrier sech²(x/width)` in one coordinate.
    Eckart { barrier: f64, width: f64 },
    /// A program that is asked for energies, gradients and Hessians.
    Command {
        command: Vec<String>,
        saddle: Vec<f64>,
        minima: Vec<Vec<f64>>,
        #[serde(default)]
        frame: Frame,
        /// The longest time in seconds that may pass without a line of an
        /// answer.
        #[serde(default = "one_day_s")]
        timeout_s: f64,
    },
}

/// Leaves room for electronic structure that takes many hours a geometry.
fn one_day_s() -> f64 {
    86_400.0
}

/// The names of a [`RigidFrame`].
#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Frame {
    #[default]
    Internal,
    Periodic,
    Molecule,
    LinearMolecule,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    #[serde(default)]
    pub format: Format,
    /// Relative to the directory of the input file.
    pub path: Option<PathBuf>,
}

#[derive(Clone, Copy, Default, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    #[default]
    Json,
    Csv,
}

impl Input {
    pub fn read(path: &Path) -> Result<Self, Box<dyn Error>> {
        let named = |error: &dyn Error| format!("{}: {error}", path.display());
        let text = fs::read_to_string(path).map_err(|error| named(&error))?;
        let input: Self = toml::from_str(&text).map_err(|error| named(&error))?;
        if input.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "{}: schema_version is {}, and this program reads {SCHEMA_VERSION}",
                path.display(),
                input.schema_version
            )
            .into());
        }
        Ok(input)
    }

    /// The saddle, the minima and the rigid motions of the surface.
    pub fn stations(&self) -> Result<(Station, Vec<Station>, RigidFrame), String> {
        let (saddle, minima, frame) = match &self.pes {
            Potential::Eckart { width, .. } => {
                (vec![0.0], vec![vec![-FAR * width]], Frame::Internal)
            }
            Potential::Command {
                saddle,
                minima,
                frame,
                ..
            } => (saddle.clone(), minima.clone(), *frame),
        };
        let dalton = &self.system.masses_amu;
        let masses = match frame {
            Frame::Internal => dalton.iter().map(|mass| mass * AMU_AU).collect(),
            _ => masses_from_dalton(dalton),
        };
        if masses.len() != saddle.len() {
            return Err(format!(
                "system.masses_amu has {} masses for {} coordinates; it needs one for each coordinate, or one for each atom if pes.frame is not internal",
                dalton.len(),
                saddle.len()
            ));
        }
        let station = |x| Station {
            x,
            masses: masses.clone(),
        };
        let frame = match frame {
            Frame::Internal => RigidFrame::Internal,
            Frame::Periodic => RigidFrame::Periodic,
            Frame::Molecule => RigidFrame::Molecule { linear: false },
            Frame::LinearMolecule => RigidFrame::Molecule { linear: true },
        };
        Ok((
            station(saddle),
            minima.into_iter().map(station).collect(),
            frame,
        ))
    }
}

/// The directory of a file, `.` for a bare name.
pub fn directory_of(path: &Path) -> &Path {
    match path.parent() {
        Some(directory) if !directory.as_os_str().is_empty() => directory,
        _ => Path::new("."),
    }
}
