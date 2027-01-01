//! Benchmarks of the golden-rule and nonadiabatic rates.
//!
//! Every suite writes one JSON file with the numbers that it computed.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

mod convergence;
mod corner_cutting;
mod crossover;
mod molecular;
mod orca;
mod output;
mod predissociation;
mod published;
mod surfaces;
mod symmetry;

type BenchError = Box<dyn std::error::Error + Send + Sync>;

/// Benchmarks of the golden-rule and nonadiabatic rates.
#[derive(Debug, Parser)]
#[command(name = "si-c1-bench", version)]
struct Cli {
    /// Directory of the results.
    #[arg(long, global = true, default_value = ".")]
    out_dir: PathBuf,
    #[command(subcommand)]
    suite: Suite,
}

#[derive(Debug, Subcommand)]
enum Suite {
    /// Predissociation in one dimension: convergence of three discretizations.
    B1a,
    /// Prefactors at low temperature, and corner cutting in two dimensions.
    B1b,
    /// Double harmonic oscillator from weak to strong coupling.
    B2,
    /// Temperature ladder of a molecule on ORCA surfaces.
    B3(Box<molecular::LadderArgs>),
}

fn run(cli: &Cli) -> Result<(), BenchError> {
    std::fs::create_dir_all(&cli.out_dir)
        .map_err(|error| format!("{}: {error}", cli.out_dir.display()))?;
    match &cli.suite {
        Suite::B1a => predissociation::run(&cli.out_dir),
        Suite::B1b => corner_cutting::run(&cli.out_dir),
        Suite::B2 => crossover::run(&cli.out_dir),
        Suite::B3(args) => molecular::run(args, &cli.out_dir),
    }
}

fn main() -> ExitCode {
    match run(&Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("si-c1-bench: {error}");
            ExitCode::FAILURE
        }
    }
}
