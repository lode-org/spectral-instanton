use std::path::Path;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::workflow::{execute, render, OutputFormat, WorkflowCommand, WorkflowConfig};
use crate::{write_orbit_corpus, write_orbit_file};

fn parse_command(value: &str) -> PyResult<WorkflowCommand> {
    match value {
        "rate" => Ok(WorkflowCommand::Rate),
        "orbit" => Ok(WorkflowCommand::Orbit),
        "scan" => Ok(WorkflowCommand::Scan),
        other => Err(PyValueError::new_err(format!(
            "unknown command {other:?}; expected rate, orbit, or scan"
        ))),
    }
}

fn parse_format(value: &str) -> PyResult<OutputFormat> {
    match value {
        "json" => Ok(OutputFormat::Json),
        "csv" => Ok(OutputFormat::Csv),
        "text" => Ok(OutputFormat::Text),
        other => Err(PyValueError::new_err(format!(
            "unknown format {other:?}; expected json, csv or text"
        ))),
    }
}

/// Run the same TOML workflow as the command-line interface.
#[pyfunction(signature = (config, command = "rate", format = "json"))]
fn run(config: &str, command: &str, format: &str) -> PyResult<String> {
    let command = parse_command(command)?;
    let format = parse_format(format)?;
    WorkflowConfig::from_path(Path::new(config))
        .and_then(|config| {
            let report = execute(&config, command)?;
            write_orbit_file(&config, command, &report)?;
            write_orbit_corpus(&config, &report)?;
            render(&report, format)
        })
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pymodule]
fn spectral_instanton(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(run, module)?)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
