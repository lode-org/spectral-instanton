//! Serial head-to-head of exact quantum transmission and stable shooting.
//!
//! From the crossover temperature on there is no orbit. The row then holds the
//! exact rate alone.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use spectral_instanton::{cold_eckart_rate, exact_eckart_rate, shooting_eckart_rate, Eckart, SiError};

/// Summary columns of the shooting rate and of its error, before `samples`.
const ORBIT_COLUMNS: usize = 17;
/// Summary columns of the cold rate, after `threads`.
const COLD_COLUMNS: usize = 21;

fn argument(name: &str) -> Option<String> {
    let args: Vec<String> = env::args().collect();
    args.iter()
        .position(|item| item == name)
        .and_then(|index| args.get(index + 1).cloned())
}

fn required(name: &str) -> Result<String, SiError> {
    argument(name).ok_or_else(|| SiError::runtime(format!("{name} is required")))
}

fn quantiles(mut values: Vec<f64>) -> Result<(f64, f64), SiError> {
    if values.len() < 6 {
        return Err(SiError::value("at least six timing samples"));
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let median = if n % 2 == 0 {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    } else {
        values[n / 2]
    };
    let lower = &values[..n / 2];
    let upper = if n % 2 == 0 {
        &values[n / 2..]
    } else {
        &values[n / 2 + 1..]
    };
    let half_median = |slice: &[f64]| -> f64 {
        let width = slice.len();
        if width % 2 == 0 {
            0.5 * (slice[width / 2 - 1] + slice[width / 2])
        } else {
            slice[width / 2]
        }
    };
    Ok((median, half_median(upper) - half_median(lower)))
}

fn run() -> Result<(), SiError> {
    let samples: usize = required("--samples")?
        .parse()
        .map_err(|_| SiError::runtime("--samples is not a whole number"))?;
    if samples < 6 {
        return Err(SiError::value("at least six samples"));
    }
    let mut temperatures = Vec::new();
    for text in required("--temperatures")?.split(',') {
        let temperature: f64 = text
            .trim()
            .parse()
            .map_err(|_| SiError::runtime("--temperatures contains a non-number"))?;
        if !(temperature > 0.0) {
            return Err(SiError::value("positive benchmark temperature"));
        }
        temperatures.push(temperature);
    }
    if temperatures.is_empty() {
        return Err(SiError::value("at least one benchmark temperature"));
    }
    let opacity: f64 = required("--opacity")?
        .parse()
        .map_err(|_| SiError::runtime("--opacity is not a number"))?;
    let crossover: f64 = required("--crossover")?
        .parse()
        .map_err(|_| SiError::runtime("--crossover is not a number"))?;
    let summary_path = required("--summary-csv")?;
    let samples_path = required("--samples-csv")?;
    let barrier = Eckart::from_opacity(opacity, crossover)?;

    let mut summary = String::from(
        "temperature_K,exact_ln_kappa,exact_bar,exact_energy_evaluations,exact_panels,exact_upper_scaled_energy,exact_wall_median_s,exact_wall_iqr_s,shooting_ln_kappa,shooting_bar,qtst_ln_kappa,qtst_bar,longitudinal_conversion,energy_saddle_conversion,shooting_action,shooting_log_det,shooting_phase,shooting_forces,shooting_hvps,shooting_products,shooting_nodes,shooting_wall_median_s,shooting_wall_iqr_s,shooting_minus_exact,relative_log_error,samples,threads,cold_ln_kappa,cold_bar,cold_qtst_ln_kappa,cold_qtst_bar,cold_longitudinal_conversion,cold_energy_saddle_conversion,cold_action,cold_log_det,cold_phase,cold_forces,cold_hvps,cold_cosines,cold_rungs,cold_rejected,cold_newton_steps,cold_determinant_levels,cold_determinant_panels,cold_wall_median_s,cold_wall_iqr_s,cold_minus_exact,cold_relative_log_error\n",
    );
    let mut sample_rows = String::from(
        "temperature_K,sample,exact_wall_s,shooting_wall_s,cold_wall_s,exact_ln_kappa,shooting_ln_kappa,cold_ln_kappa,shooting_forces,shooting_hvps,cold_forces,cold_hvps\n",
    );
    for temperature in &temperatures {
        if *temperature >= crossover {
            let mut walls = Vec::with_capacity(samples);
            let mut rates = Vec::with_capacity(samples);
            for sample in 0..samples {
                let started = Instant::now();
                let exact = exact_eckart_rate(&barrier, *temperature)?;
                let wall = started.elapsed().as_secs_f64();
                walls.push(wall);
                sample_rows.push_str(&format!(
                    "{temperature:.16e},{sample},{wall:.16e},,,{:.16e},,,,,,\n",
                    exact.log_kappa
                ));
                rates.push(exact);
            }
            let exact = &rates[0];
            let (median, iqr) = quantiles(walls)?;
            summary.push_str(&format!(
                "{temperature:.16e},{:.16e},{:.16e},{},{},{:.16e},{median:.16e},{iqr:.16e}{},{samples},1{}\n",
                exact.log_kappa,
                exact.bar,
                exact.energy_evaluations,
                exact.panels,
                exact.upper_scaled_energy,
                ",".repeat(ORBIT_COLUMNS),
                ",".repeat(COLD_COLUMNS),
            ));
            continue;
        }
        let mut exact_walls = Vec::with_capacity(samples);
        let mut shooting_walls = Vec::with_capacity(samples);
        let mut cold_walls = Vec::with_capacity(samples);
        let mut exact_rows = Vec::with_capacity(samples);
        let mut shooting_rows = Vec::with_capacity(samples);
        let mut cold_rows = Vec::with_capacity(samples);
        for sample in 0..samples {
            let started = Instant::now();
            let exact = exact_eckart_rate(&barrier, *temperature)?;
            let exact_wall = started.elapsed().as_secs_f64();
            let exact_log_kappa = exact.log_kappa;
            exact_walls.push(exact_wall);
            exact_rows.push(exact);

            let started = Instant::now();
            let shooting = shooting_eckart_rate(&barrier, *temperature)?;
            let shooting_wall = started.elapsed().as_secs_f64();
            shooting_walls.push(shooting_wall);

            let started = Instant::now();
            let cold = cold_eckart_rate(&barrier, *temperature)?;
            let cold_wall = started.elapsed().as_secs_f64();
            cold_walls.push(cold_wall);
            sample_rows.push_str(&format!(
                "{temperature:.16e},{sample},{exact_wall:.16e},{shooting_wall:.16e},{cold_wall:.16e},{:.16e},{:.16e},{:.16e},{},{},{},{}\n",
                exact_log_kappa,
                shooting.log_kappa,
                cold.log_kappa,
                shooting.forces,
                shooting.hvps,
                cold.forces,
                cold.hvps,
            ));
            shooting_rows.push(shooting);
            cold_rows.push(cold);
        }
        let exact = exact_rows
            .first()
            .ok_or_else(|| SiError::runtime("the exact benchmark produced no sample"))?;
        let shooting = shooting_rows
            .first()
            .ok_or_else(|| SiError::runtime("the shooting benchmark produced no sample"))?;
        let cold = cold_rows
            .first()
            .ok_or_else(|| SiError::runtime("the cold benchmark produced no sample"))?;
        for row in exact_rows.iter().skip(1) {
            if row.log_kappa.to_bits() != exact.log_kappa.to_bits()
                || row.bar.to_bits() != exact.bar.to_bits()
                || row.energy_evaluations != exact.energy_evaluations
            {
                return Err(SiError::runtime(
                    "the exact benchmark was not arithmetically reproducible",
                ));
            }
        }
        for row in shooting_rows.iter().skip(1) {
            if row.log_kappa.to_bits() != shooting.log_kappa.to_bits()
                || row.bar.to_bits() != shooting.bar.to_bits()
                || row.qtst_log_kappa.to_bits() != shooting.qtst_log_kappa.to_bits()
                || row.longitudinal_conversion.to_bits()
                    != shooting.longitudinal_conversion.to_bits()
                || row.energy_saddle_conversion.to_bits()
                    != shooting.energy_saddle_conversion.to_bits()
                || row.forces != shooting.forces
                || row.hvps != shooting.hvps
            {
                return Err(SiError::runtime(
                    "the shooting benchmark was not arithmetically reproducible",
                ));
            }
        }
        for row in cold_rows.iter().skip(1) {
            if row.log_kappa.to_bits() != cold.log_kappa.to_bits()
                || row.bar.to_bits() != cold.bar.to_bits()
                || row.qtst_log_kappa.to_bits() != cold.qtst_log_kappa.to_bits()
                || row.longitudinal_conversion.to_bits() != cold.longitudinal_conversion.to_bits()
                || row.energy_saddle_conversion.to_bits() != cold.energy_saddle_conversion.to_bits()
                || row.forces != cold.forces
                || row.hvps != cold.hvps
            {
                return Err(SiError::runtime(
                    "the cold benchmark was not arithmetically reproducible",
                ));
            }
        }
        let (exact_median, exact_iqr) = quantiles(exact_walls)?;
        let (shooting_median, shooting_iqr) = quantiles(shooting_walls)?;
        let (cold_median, cold_iqr) = quantiles(cold_walls)?;
        let gap = shooting.log_kappa - exact.log_kappa;
        let relative = gap.abs() / exact.log_kappa.abs();
        summary.push_str(&format!(
            "{temperature:.16e},{:.16e},{:.16e},{},{},{:.16e},{exact_median:.16e},{exact_iqr:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{},{},{},{},{shooting_median:.16e},{shooting_iqr:.16e},{gap:.16e},{relative:.16e},{samples},1",
            exact.log_kappa,
            exact.bar,
            exact.energy_evaluations,
            exact.panels,
            exact.upper_scaled_energy,
            shooting.log_kappa,
            shooting.bar,
            shooting.qtst_log_kappa,
            shooting.qtst_bar,
            shooting.longitudinal_conversion,
            shooting.energy_saddle_conversion,
            shooting.action,
            shooting.log_det,
            shooting.phase,
            shooting.forces,
            shooting.hvps,
            shooting.products,
            shooting.nodes,
        ));
        let cold_gap = cold.log_kappa - exact.log_kappa;
        let cold_relative = cold_gap.abs() / exact.log_kappa.abs();
        summary.push_str(&format!(
            ",{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{:.16e},{},{},{},{},{},{},{},{},{cold_median:.16e},{cold_iqr:.16e},{cold_gap:.16e},{cold_relative:.16e}\n",
            cold.log_kappa,
            cold.bar,
            cold.qtst_log_kappa,
            cold.qtst_bar,
            cold.longitudinal_conversion,
            cold.energy_saddle_conversion,
            cold.action,
            cold.log_det,
            cold.phase,
            cold.forces,
            cold.hvps,
            cold.cosines,
            cold.rungs,
            cold.rejected,
            cold.newton_steps,
            cold.determinant_levels,
            cold.determinant_panels,
        ));
    }
    fs::write(Path::new(&summary_path), summary)
        .map_err(|error| SiError::runtime(format!("write {summary_path}: {error}")))?;
    fs::write(Path::new(&samples_path), sample_rows)
        .map_err(|error| SiError::runtime(format!("write {samples_path}: {error}")))?;
    Ok(())
}

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[
            "--crossover",
            "--opacity",
            "--samples",
            "--samples-csv",
            "--summary-csv",
            "--temperatures",
        ],
        switches: &[],
        positional: false,
    });
    if let Err(error) = run() {
        eprintln!("quantum Eckart benchmark: {error}");
        std::process::exit(1);
    }
}
