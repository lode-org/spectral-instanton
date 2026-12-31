#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use spectral_instanton::workflow::{
    execute, write_or_print, OutputFormat, WorkflowCommand, WorkflowConfig,
};

#[derive(Parser)]
#[command(
    name = "spectral-instanton",
    version,
    about = "Configuration-driven spectral instanton rates"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compute ln kappa for the configured temperatures.
    Rate(Arguments),
    /// Solve and summarize the first configured temperature's orbit.
    Orbit(Arguments),
    /// Evaluate every configured temperature as a scan.
    Scan(Arguments),
}

#[derive(clap::Args)]
struct Arguments {
    /// Per-system TOML configuration.
    config: PathBuf,
    /// Override the output format in the configuration.
    #[arg(long, value_enum)]
    format: Option<Format>,
    /// Override the output path; use '-' for stdout.
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Json,
    Csv,
}

impl From<Format> for OutputFormat {
    fn from(value: Format) -> Self {
        match value {
            Format::Json => Self::Json,
            Format::Csv => Self::Csv,
        }
    }
}

/// Exit status when the report was written but every row in it is a refusal.
const EVERY_ROW_REFUSED: i32 = 3;

/// Run one command and write its report. `Ok(false)` means every row was
/// refused, so no temperature produced a rate.
fn run(
    command: WorkflowCommand,
    arguments: Arguments,
) -> Result<bool, spectral_instanton::SiError> {
    let config = WorkflowConfig::from_path(&arguments.config)?;
    let configured = config.output.as_ref();
    let format = arguments
        .format
        .map(Into::into)
        .or_else(|| configured.map(|output| output.format))
        .unwrap_or(OutputFormat::Json);
    let output = match arguments.output.as_deref() {
        Some(path) if path == Path::new("-") => None,
        Some(path) => Some(path),
        None => configured
            .and_then(|value| value.path.as_deref())
            .filter(|path| *path != Path::new("-")),
    };
    let report = execute(&config, command)?;
    write_or_print(&report, format, output)?;
    Ok(report.results.iter().any(|row| row.refusal.is_none()))
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Rate(arguments) => run(WorkflowCommand::Rate, arguments),
        Command::Orbit(arguments) => run(WorkflowCommand::Orbit, arguments),
        Command::Scan(arguments) => run(WorkflowCommand::Scan, arguments),
    };
    match result {
        Ok(true) => {}
        Ok(false) => {
            eprintln!("spectral-instanton: every configured temperature was refused");
            std::process::exit(EVERY_ROW_REFUSED);
        }
        Err(error) => {
            eprintln!("spectral-instanton refusal: {error}");
            std::process::exit(2);
        }
    }
}
