use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use spectral_instanton::any_coupling_workflow::{self, AnyCouplingConfig};
use spectral_instanton::golden_workflow::any_coupling::{self, JoinedConfig};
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
    /// Compute ln kappa, and rate constants when reactants are given, for the
    /// configured temperatures.
    Rate(RateArguments),
    /// Solve and summarize the first configured temperature's orbit.
    Orbit(OrbitArguments),
    /// Evaluate every configured temperature as a scan.
    Scan(RateArguments),
    /// Golden-rule rate of a two-state model, at weak coupling only.
    ///
    /// Compares the instanton with the exact golden-rule rate of the same model, at the
    /// configured temperatures also with classical (Marcus) theory, or at fixed energies. A
    /// crossing point with its frequencies also has the rate of Landau and Zener. The two
    /// states can also couple through a third one, with the model `bridge`.
    /// All of them are of second order in the diabatic coupling. They do not hold at strong coupling, and the command does not check how
    /// strong the coupling is.
    GoldenRule(Arguments),
    /// Rate of a two-state model at any coupling.
    ///
    /// For a bath of harmonic modes or diabatic states from a file, with any number of
    /// coordinates, the rate joins the golden rule with the rate on the lower adiabatic
    /// surface. The report has both limits and an estimate of the error that includes the
    /// theory. A row without one of the limits is refused, as in the inverted regime or with
    /// less than 2 k_B T of a barrier left.
    ///
    /// A model with one coordinate has the exact rate beside it. It is a double well, with or without a bias, or a bound state that crosses a repulsive one.
    ///
    /// Its rate holds from weak to strong coupling while the lower adiabatic surface keeps a clear
    /// barrier, at a temperature that is neither close to the crossover nor low. A row is
    /// refused when the quantum fluctuations around the path would change the rate by more
    /// than about 20 %, because the wells are not harmonic over them or because the path is at
    /// the wrong imaginary time. It is also refused when the next order of the integral over
    /// time is larger than the rate. A biased double well has no exact rate beside it, only its
    /// golden rule, and is often refused at medium and strong coupling.
    ///
    /// The rate is up to 30 % too large just below the temperature at which it is refused as
    /// too close to the crossover. It is up to 40 % too small at low temperature, and a row
    /// has a warning when the path has little energy above both the reactant and the product, or
    /// when this next order is above 20 % of the rate. The reported mesh error does not show
    /// this, so compare the rate with the exact one in the same row, where there is one.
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
    #[arg(skip)]
    orbit_file: Option<PathBuf>,
    #[arg(skip)]
    orbit_corpus: Option<PathBuf>,
}

#[derive(clap::Args)]
struct RateArguments {
    #[command(flatten)]
    common: Arguments,
    /// Append the orbit of every rated temperature to this readcon-db corpus, one
    /// trajectory each. Overrides orbit_corpus in the configuration.
    #[arg(long, value_name = "DIRECTORY")]
    orbit_corpus: Option<PathBuf>,
}

impl From<RateArguments> for Arguments {
    fn from(arguments: RateArguments) -> Self {
        Self {
            orbit_corpus: arguments.orbit_corpus,
            ..arguments.common
        }
    }
}

#[derive(clap::Args)]
struct OrbitArguments {
    #[command(flatten)]
    common: Arguments,
    /// Write the orbit to this CON trajectory, with its energies and forces.
    /// Overrides orbit_file in the configuration.
    #[arg(long, value_name = "PATH")]
    orbit_file: Option<PathBuf>,
    /// Append the orbit to this readcon-db corpus as one trajectory. Overrides
    /// orbit_corpus in the configuration.
    #[arg(long, value_name = "DIRECTORY")]
    orbit_corpus: Option<PathBuf>,
}

impl From<OrbitArguments> for Arguments {
    fn from(arguments: OrbitArguments) -> Self {
        Self {
            orbit_file: arguments.orbit_file,
            orbit_corpus: arguments.orbit_corpus,
            ..arguments.common
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Json,
    Csv,
    Text,
}

impl From<Format> for OutputFormat {
    fn from(value: Format) -> Self {
        match value {
            Format::Json => Self::Json,
            Format::Csv => Self::Csv,
            Format::Text => Self::Text,
        }
    }
}

/// Exit status when the report was written but no row in it is `ok`.
const NO_ROW_AS_ASKED: i32 = 3;

/// Whether two paths name one file, which may not exist yet.
fn same_file(first: &Path, second: &Path) -> bool {
    let resolve = |path: &Path| {
        std::fs::canonicalize(path).ok().or_else(|| {
            let directory = match path.parent()? {
                parent if parent.as_os_str().is_empty() => Path::new("."),
                parent => parent,
            };
            Some(
                std::fs::canonicalize(directory)
                    .ok()?
                    .join(path.file_name()?),
            )
        })
    };
    first == second
        || resolve(first).is_some_and(|path| Some(path) == resolve(second))
        || hard_links(first, second)
}

#[cfg(unix)]
fn hard_links(first: &Path, second: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let identity = |path: &Path| {
        let data = std::fs::metadata(path).ok()?;
        Some((data.dev(), data.ino()))
    };
    identity(first).is_some_and(|file| Some(file) == identity(second))
}

#[cfg(not(unix))]
fn hard_links(_: &Path, _: &Path) -> bool {
    false
}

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

/// Run one command and write its report. `Ok(false)` means that no temperature has the
/// rate that was asked for: each was refused, or is less accurate than
/// `strictness = "certified"`.
fn run(
    command: WorkflowCommand,
    mut arguments: Arguments,
) -> Result<bool, spectral_instanton::SiError> {
    let mut config = WorkflowConfig::from_path(&arguments.config)?;
    if let Some(path) = arguments.orbit_file.take() {
        config.set_orbit_file(path);
    }
    if let Some(path) = arguments.orbit_corpus.take() {
        config.set_orbit_corpus(path);
    }
    let (format, output) = destination(&arguments, config.output.as_ref());
    let orbit_file = config.orbit_file(command);
    let orbit_corpus = config.orbit_corpus();
    let different_files = || {
        let same = |first: Option<&Path>, second: Option<&Path>| matches!((first, second), (Some(first), Some(second)) if same_file(first, second));
        if same(output, orbit_file) {
            return Err(spectral_instanton::SiError::value(
                "the report and the orbit file need different paths",
            ));
        }
        if same(output, orbit_corpus) || same(orbit_file, orbit_corpus) {
            return Err(spectral_instanton::SiError::value(
                "the corpus of orbits needs a path of its own",
            ));
        }
        Ok(())
    };
    different_files()?;
    let report = execute(&config, command)?;
    write_or_print(&report, format, output)?;
    let accepted = report.results.iter().any(|row| row.refusal.is_none());
    if accepted {
        // A link to a file that did not exist before the report was written shows only now.
        different_files()?;
        spectral_instanton::write_orbit_file(&config, command, &report)?;
        let stored = spectral_instanton::write_orbit_corpus(&config, &report)?;
        let rated = report.results.iter().filter(|row| row.refusal.is_none());
        for kelvin in rated.map(|row| row.temperature_k) {
            if orbit_corpus.is_some() && stored.iter().all(|orbit| orbit.temperature_k != kelvin) {
                eprintln!("spectral-instanton: the rate at {kelvin} K has no orbit for the corpus");
            }
        }
        if report.results.iter().all(|row| row.status != "ok") {
            eprintln!("spectral-instanton: no configured temperature reached the accuracy that was asked for with a known error");
            std::process::exit(NO_ROW_AS_ASKED);
        }
    }
    Ok(report.results.iter().any(|row| row.status == "ok"))
}

/// Before the calculation, for a command whose report has no text form.
fn refuse_text(
    arguments: &Arguments,
    configured: Option<&OutputConfig>,
) -> Result<(), spectral_instanton::SiError> {
    destination(arguments, configured)
        .0
        .without_text()
        .map(drop)
}

fn run_golden_rule(arguments: Arguments) -> Result<bool, spectral_instanton::SiError> {
    let config = GoldenConfig::from_path(&arguments.config)?;
    refuse_text(&arguments, config.output.as_ref())?;
    let (format, output) = destination(&arguments, config.output.as_ref());
    let report = golden_workflow::execute(&config)?;
    golden_workflow::write_or_print(&report, format, output)?;
    if let Some(warning) = report
        .crossing_point
        .as_ref()
        .and_then(|crossing| crossing.mass_warning.as_ref())
    {
        eprintln!("spectral-instanton warning: {warning}");
    }
    Ok(!report.every_row_refused())
}

fn run_any_coupling(arguments: Arguments) -> Result<bool, spectral_instanton::SiError> {
    if JoinedConfig::is_in(&arguments.config)? {
        return run_joined(arguments);
    }
    let config = AnyCouplingConfig::from_path(&arguments.config)?;
    refuse_text(&arguments, config.output.as_ref())?;
    let (format, output) = destination(&arguments, config.output.as_ref());
    let report = any_coupling_workflow::execute(&config)?;
    any_coupling_workflow::write_or_print(&report, format, output)?;
    Ok(report.results.iter().any(|row| row.refusal.is_none()))
}

/// The command for a model with many coordinates.
fn run_joined(arguments: Arguments) -> Result<bool, spectral_instanton::SiError> {
    let config = JoinedConfig::from_path(&arguments.config)?;
    refuse_text(&arguments, config.output.as_ref())?;
    let (format, output) = destination(&arguments, config.output.as_ref());
    let report = any_coupling::execute(&config)?;
    any_coupling::write_or_print(&report, format, output)?;
    Ok(report.results.iter().any(|row| row.refusal.is_none()))
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Rate(arguments) => run(WorkflowCommand::Rate, arguments.into()),
        Command::Orbit(arguments) => run(WorkflowCommand::Orbit, arguments.into()),
        Command::Scan(arguments) => run(WorkflowCommand::Scan, arguments.into()),
        Command::GoldenRule(arguments) => run_golden_rule(arguments),
        Command::AnyCoupling(arguments) => run_any_coupling(arguments),
    };
    match result {
        Ok(true) => {}
        Ok(false) => {
            eprintln!(
                "spectral-instanton: every configured temperature or energy was refused, is noise-limited, is uncertain or has an unfinished bend"
            );
            std::process::exit(NO_ROW_AS_ASKED);
        }
        Err(error) => {
            eprintln!("spectral-instanton refusal: {error}");
            std::process::exit(2);
        }
    }
}
