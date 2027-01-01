//! `generic-pes-rate INPUT`: instanton rates on a built-in barrier or on a
//! surface that another program computes.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

mod input;
mod report;
mod surface;

use std::error::Error;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use generic_pes_rate::rate_sweep;

use input::{directory_of, Format, Input};
use report::Report;
use surface::Surface;

/// The input cannot be used or the report cannot be written. The status of a
/// wrong option is the same.
const REFUSED: u8 = 2;
/// There is a report, without a rate in it.
const EVERY_ROW_REFUSED: u8 = 3;

const EXIT_STATUS: &str = "Exit status:
  0  the report has a rate for one temperature or more
  2  the input was refused or the report could not be written
  3  every temperature was refused, and the report says why";

/// Instanton rates with error bars on a surface named by an input file.
#[derive(Parser)]
#[command(version, after_help = EXIT_STATUS)]
struct Arguments {
    /// TOML file with the masses, the surface and the temperatures.
    input: PathBuf,
    /// Temperatures in place of those of the input file.
    #[arg(long, value_name = "KELVIN", value_delimiter = ',')]
    temperatures: Option<Vec<f64>>,
    /// Format of the report in place of that of the input file.
    #[arg(long, value_enum)]
    format: Option<Format>,
    /// File for the report in place of that of the input file, '-' for
    /// standard output.
    #[arg(long, value_name = "PATH")]
    output: Option<PathBuf>,
}

fn main() -> ExitCode {
    match run(Arguments::parse()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("generic-pes-rate: every temperature was refused");
            ExitCode::from(EVERY_ROW_REFUSED)
        }
        Err(error) => {
            eprintln!("generic-pes-rate: {error}");
            ExitCode::from(REFUSED)
        }
    }
}

/// Writes the report and tells whether there is a rate in it.
fn run(arguments: Arguments) -> Result<bool, Box<dyn Error>> {
    let input = Input::read(&arguments.input)?;
    let directory = directory_of(&arguments.input);
    let format = arguments.format.unwrap_or(input.output.format);
    let destination = match (arguments.output, &input.output.path) {
        (Some(path), _) => file(path),
        (None, Some(path)) => file(path.clone()).map(|path| directory.join(path)),
        (None, None) => None,
    };
    if let Some(path) = &destination {
        // Said before the calculation instead of after it.
        let parent = directory_of(path);
        if !parent.is_dir() {
            return Err(format!("{} is not a directory for the report", parent.display()).into());
        }
    }
    let temperatures = arguments
        .temperatures
        .as_deref()
        .unwrap_or(&input.temperatures);
    if temperatures.is_empty() {
        return Err("no temperatures, neither in the input file nor on the command line".into());
    }

    let (saddle, minima, frame) = input.stations()?;
    let mut surface = Surface::new(&input.pes, directory)?;
    let sweep = rate_sweep(&mut surface, &saddle, &minima, temperatures, frame)
        .map_err(|error| surface.explain(error))?;
    let report = Report::new(&input, sweep, &surface);
    let text = report.render(format)?;
    match &destination {
        Some(path) => {
            fs::write(path, text).map_err(|error| format!("{}: {error}", path.display()))?;
        }
        None => io::stdout().write_all(text.as_bytes())?,
    }
    Ok(report.has_rate())
}

/// A path other than `-`.
fn file(path: PathBuf) -> Option<PathBuf> {
    Some(path).filter(|path| path != Path::new("-"))
}
