use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use spectral_instanton::any_coupling_workflow::{self, AnyCouplingConfig};
use spectral_instanton::golden_workflow::{self, GoldenConfig};
use spectral_instanton::workflow::{
    execute, write_or_print, OutputConfig, OutputFormat, WorkflowCommand, WorkflowConfig,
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
    /// Golden-rule rate of a two-state model, at weak coupling only.
    ///
    /// Compares the instanton with the exact golden-rule rate of the same model and with
    /// classical (Marcus) theory. All three are of second order in the diabatic
    /// coupling. They do not hold at strong coupling, and the command does not check how
    /// strong the coupling is.
    GoldenRule(Arguments),
    /// Rate of a one-coordinate two-state model at any coupling, beside the exact rate.
    ///
    /// The model is a double well, with or without a bias, or a bound state that crosses a repulsive one.
    ///
    /// Holds from weak to strong coupling while the lower adiabatic surface keeps a clear
    /// barrier, at a temperature that is neither close to the crossover nor low. A row is
    /// refused when the quantum fluctuations around the path would change the rate by more
    /// than about 20 %, because the wells are not harmonic over them or because the path is at
    /// the wrong imaginary time. A biased double well has no exact rate beside it, only its
    /// golden rule, and is often refused at medium and strong coupling.
    ///
    /// The rate is up to 30 % too large just below the temperature at which it is refused as
    /// too close to the crossover. It is too small at low temperature, and a row has a
    /// warning when the energy of the path is below 1.8 times the zero-point energy of the
    /// reactant. The reported mesh error does not show this, so compare the rate with the
    /// exact one in the same row, where there is one.
    AnyCoupling(Arguments),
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

/// Format and path of the report. The command line comes before the configuration.
fn destination<'a>(
    arguments: &'a Arguments,
    configured: Option<&'a OutputConfig>,
) -> (OutputFormat, Option<&'a Path>) {
    let format = arguments
        .format
        .map(Into::into)
        .or_else(|| configured.map(|output| output.format))
        .unwrap_or(OutputFormat::Json);
    let path = arguments
        .output
        .as_deref()
        .or_else(|| configured.and_then(|output| output.path.as_deref()))
        .filter(|path| *path != Path::new("-"));
    (format, path)
}

/// Run one command and write its report. `Ok(false)` means every row was
/// refused, so no temperature produced a rate.
fn run(
    command: WorkflowCommand,
    arguments: Arguments,
) -> Result<bool, spectral_instanton::SiError> {
    let config = WorkflowConfig::from_path(&arguments.config)?;
    let (format, output) = destination(&arguments, config.output.as_ref());
    let report = execute(&config, command)?;
    write_or_print(&report, format, output)?;
    Ok(report.results.iter().any(|row| row.refusal.is_none()))
}

fn run_golden_rule(arguments: Arguments) -> Result<bool, spectral_instanton::SiError> {
    let config = GoldenConfig::from_path(&arguments.config)?;
    let (format, output) = destination(&arguments, config.output.as_ref());
    let report = golden_workflow::execute(&config)?;
    golden_workflow::write_or_print(&report, format, output)?;
    Ok(report.results.iter().any(|row| row.refusal.is_none()))
}

fn run_any_coupling(arguments: Arguments) -> Result<bool, spectral_instanton::SiError> {
    let config = AnyCouplingConfig::from_path(&arguments.config)?;
    let (format, output) = destination(&arguments, config.output.as_ref());
    let report = any_coupling_workflow::execute(&config)?;
    any_coupling_workflow::write_or_print(&report, format, output)?;
    Ok(report.results.iter().any(|row| row.refusal.is_none()))
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Rate(arguments) => run(WorkflowCommand::Rate, arguments),
        Command::Orbit(arguments) => run(WorkflowCommand::Orbit, arguments),
        Command::Scan(arguments) => run(WorkflowCommand::Scan, arguments),
        Command::GoldenRule(arguments) => run_golden_rule(arguments),
        Command::AnyCoupling(arguments) => run_any_coupling(arguments),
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
