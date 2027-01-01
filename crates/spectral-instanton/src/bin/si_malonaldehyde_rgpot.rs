//! Malonaldehyde validation driver for rgpot's generic XTB engine.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

#[path = "common/cpmd.rs"]
mod cpmd;

use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cpmd::{atomic_number, load_f64, read_con, Con, AMU_TO_AU};
use rgpot_core::engine::{EnginePotential, EngineRequest};
use spectral_instanton::units::{ANGSTROM_TO_BOHR, EV_TO_HARTREE};
use spectral_instanton::{
    cold_ln_kappa, cold_ln_kappa_with_curvature, cold_ln_kappa_with_preconditioner,
    cold_ln_kappa_with_symmetry, ColdCurvature, ColdOptions, ColdPreconditioner, ColdSystem,
    LN_KAPPA_CERTIFICATION_BAR, NodalUpdate, QuarterSymmetry, RgpotGate, SiError, KB_DEFAULT,
};

const ARCHIVE_KAPPA_100K: f64 = 726.298_992_530_546;
const ARCHIVE_LN_KAPPA_100K: f64 = 6.587_961_766_090_75;
const ARCHIVE_TEMPERATURE_K: f64 = 100.0;
const RICHARDSON_STEP_BOHR: f64 = 5.0e-3;
const TEMPERATURES_K: [f64; 3] = [250.0, 200.0, 150.0];
const GENERIC_ROTATION: [[f64; 3]; 3] = [
    [-2.0 / 3.0, 2.0 / 15.0, 11.0 / 15.0],
    [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0],
    [1.0 / 3.0, 14.0 / 15.0, 2.0 / 15.0],
];

struct Station {
    coordinates: Vec<f64>,
    atomic_numbers: Vec<i32>,
    masses: Vec<f64>,
}

struct EngineHost {
    atomic_numbers: Vec<i32>,
    cell: [f64; 9],
    force_calls: u64,
    hvps: u64,
    hessian_calls: u64,
    analytic: bool,
    richardson_step: f64,
    engine: Option<EnginePotential>,
}

impl EngineHost {
    fn one(&mut self, coordinates: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let mut positions = vec![0.0; coordinates.len()];
        rotate_to_engine(coordinates, &mut positions)?;
        let request = EngineRequest {
            positions: &positions,
            atomic_numbers: &self.atomic_numbers,
            box_matrix: &self.cell,
        };
        let result = self
            .engine
            .as_mut()
            .ok_or_else(|| SiError::runtime("rgpot engine is not loaded"))?
            .force(&request)
            .map_err(|error| SiError::runtime(format!("rgpot engine force: {error}")))?;
        self.force_calls += 1;
        require_finite(result.energy, "rgpot energy")?;
        require_finite_slice(&result.forces, "rgpot force")?;
        let mut gradient = vec![0.0; coordinates.len()];
        for (source, target) in result
            .forces
            .chunks_exact(3)
            .zip(gradient.chunks_exact_mut(3))
        {
            for column in 0..3 {
                let force = finite_sum(
                    (0..3).map(|row| GENERIC_ROTATION[row][column] * source[row]),
                    "malonaldehyde rotated force",
                )?;
                target[column] = require_finite(
                    -force * EV_TO_HARTREE / ANGSTROM_TO_BOHR,
                    "malonaldehyde gradient",
                )?;
            }
        }
        let energy = require_finite(result.energy * EV_TO_HARTREE, "malonaldehyde energy")?;
        Ok((energy, gradient))
    }

    fn product(&mut self, x: &[f64], direction: &[f64]) -> Result<Vec<f64>, SiError> {
        if self.analytic {
            return self.analytic_product(x, direction);
        }
        self.richardson_product(x, direction)
    }

    /// `H v` from `rgpot_engine_hvp`. The direction is rotated and scaled into
    /// the engine frame, and the product is rotated back to host bohr.
    fn analytic_product(&mut self, x: &[f64], direction: &[f64]) -> Result<Vec<f64>, SiError> {
        if x.len() != direction.len() {
            return Err(SiError::value("malonaldehyde HVP dimensions disagree"));
        }
        let length = direction_norm(direction)?;
        if length == 0.0 {
            return Ok(vec![0.0; x.len()]);
        }
        let mut positions = vec![0.0; x.len()];
        let mut direction_engine = vec![0.0; direction.len()];
        rotate_to_engine(x, &mut positions)?;
        rotate_to_engine(direction, &mut direction_engine)?;
        let request = EngineRequest {
            positions: &positions,
            atomic_numbers: &self.atomic_numbers,
            box_matrix: &self.cell,
        };
        let product = self
            .engine
            .as_mut()
            .ok_or_else(|| SiError::runtime("rgpot engine is not loaded"))?
            .hvp(&request, &direction_engine)
            .map_err(|error| SiError::runtime(format!("rgpot engine hvp: {error}")))?;
        self.hvps += 1;
        let mut host = vec![0.0; x.len()];
        rotate_hessian_product_to_host(&product, &mut host)?;
        Ok(host)
    }

    fn richardson_product(&mut self, x: &[f64], direction: &[f64]) -> Result<Vec<f64>, SiError> {
        let Some((plus, minus, scale)) = normalized_stencil(x, direction, self.richardson_step)?
        else {
            return Ok(vec![0.0; x.len()]);
        };
        let Some((wide_plus, wide_minus, wide_scale)) =
            normalized_stencil(x, direction, 2.0 * self.richardson_step)?
        else {
            return Ok(vec![0.0; x.len()]);
        };
        let (_, plus_gradient) = self.one(&plus)?;
        let (_, minus_gradient) = self.one(&minus)?;
        let (_, wide_plus_gradient) = self.one(&wide_plus)?;
        let (_, wide_minus_gradient) = self.one(&wide_minus)?;
        self.hvps += 1;
        let mut product = Vec::with_capacity(plus_gradient.len());
        for ((plus_value, minus_value), (wide_plus_value, wide_minus_value)) in plus_gradient
            .iter()
            .zip(minus_gradient)
            .zip(wide_plus_gradient.iter().zip(wide_minus_gradient))
        {
            let narrow = require_finite(
                (plus_value - minus_value) * scale,
                "malonaldehyde narrow difference",
            )?;
            let wide = require_finite(
                (wide_plus_value - wide_minus_value) * wide_scale,
                "malonaldehyde wide difference",
            )?;
            product.push(require_finite(
                (4.0 * narrow - wide) / 3.0,
                "malonaldehyde HVP",
            )?);
        }
        Ok(product)
    }
}

fn require_finite(value: f64, what: &'static str) -> Result<f64, SiError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SiError::value(format!("{what} is not finite")))
    }
}

fn require_finite_slice(values: &[f64], what: &'static str) -> Result<(), SiError> {
    for value in values {
        require_finite(*value, what)?;
    }
    Ok(())
}

fn finite_sum(terms: impl IntoIterator<Item = f64>, what: &'static str) -> Result<f64, SiError> {
    let mut sum = 0.0;
    for term in terms {
        sum += require_finite(term, what)?;
        require_finite(sum, what)?;
    }
    Ok(sum)
}

fn normalized_stencil(
    x: &[f64],
    direction: &[f64],
    step: f64,
) -> Result<Option<(Vec<f64>, Vec<f64>, f64)>, SiError> {
    if x.len() != direction.len() {
        return Err(SiError::value("malonaldehyde HVP dimensions disagree"));
    }
    require_finite(step, "malonaldehyde HVP step")?;
    if !(step > 0.0) {
        return Err(SiError::value("malonaldehyde HVP step is not positive"));
    }
    require_finite_slice(x, "malonaldehyde HVP geometry")?;
    let length = direction_norm(direction)?;
    if length == 0.0 {
        return Ok(None);
    }
    let mut plus = Vec::with_capacity(x.len());
    let mut minus = Vec::with_capacity(x.len());
    for (value, vector) in x.iter().zip(direction) {
        plus.push(require_finite(
            value + step * vector / length,
            "malonaldehyde HVP stencil",
        )?);
        minus.push(require_finite(
            value - step * vector / length,
            "malonaldehyde HVP stencil",
        )?);
    }
    let scale = require_finite(length / (2.0 * step), "malonaldehyde HVP scale")?;
    Ok(Some((plus, minus, scale)))
}

fn direction_norm(direction: &[f64]) -> Result<f64, SiError> {
    let mut length = 0.0_f64;
    for component in direction {
        length = rgsafemath_core::hypot_certified(length, *component);
        require_finite(length, "malonaldehyde HVP direction norm")?;
    }
    Ok(length)
}

/// Host Cartesian bohr to the engine frame: `x_eng = R x / a`.
fn rotate_to_engine(host: &[f64], engine: &mut [f64]) -> Result<(), SiError> {
    require_finite_slice(host, "malonaldehyde geometry")?;
    for (source, target) in host.chunks_exact(3).zip(engine.chunks_exact_mut(3)) {
        for row in 0..3 {
            let rotated = finite_sum(
                (0..3).map(|column| GENERIC_ROTATION[row][column] * source[column]),
                "malonaldehyde rotated geometry",
            )?;
            target[row] = require_finite(rotated / ANGSTROM_TO_BOHR, "malonaldehyde position")?;
        }
    }
    Ok(())
}

/// Engine Hessian-vector product back to host bohr.
///
/// `v_eng = R v / a` already carries one factor of `1/a`, so
/// `H v = R^T (H_eng v_eng) * e / a`.
fn rotate_hessian_product_to_host(engine: &[f64], host: &mut [f64]) -> Result<(), SiError> {
    require_finite_slice(engine, "rgpot Hessian product")?;
    for (source, target) in engine.chunks_exact(3).zip(host.chunks_exact_mut(3)) {
        for column in 0..3 {
            let mixed = finite_sum(
                (0..3).map(|row| GENERIC_ROTATION[row][column] * source[row]),
                "malonaldehyde rotated Hessian product",
            )?;
            target[column] = require_finite(
                mixed * EV_TO_HARTREE / ANGSTROM_TO_BOHR,
                "malonaldehyde HVP",
            )?;
        }
    }
    Ok(())
}

/// Nominal solver bar, half-step solver bar, and `|ln κ(h) − ln κ(h/2)|`.
///
/// The sum has to be finite and at most the certification bar. A refused or
/// non-finite half-step is an infinite half-step bar, so the sum is unbounded.
/// An analytic product has no half-step: that bar and the sensitivity are zero.
fn certified_bar(solver_bar: f64, half_bar: f64, sensitivity: f64) -> Result<f64, SiError> {
    let bar = solver_bar + half_bar + sensitivity;
    if !solver_bar.is_finite()
        || !half_bar.is_finite()
        || !sensitivity.is_finite()
        || solver_bar < 0.0
        || half_bar < 0.0
        || sensitivity < 0.0
        || !(bar <= LN_KAPPA_CERTIFICATION_BAR)
    {
        return Err(SiError::runtime(format!(
            "ln kappa bar {bar:.6e} exceeds certification bar {LN_KAPPA_CERTIFICATION_BAR:.6e}"
        )));
    }
    Ok(bar)
}

/// A batch evaluation cannot return [`SiError`]. [`RgpotGate::evaluate`] stores
/// that error and fills the batch with finite zeros. Those zeros pass a
/// finiteness check, so a cold `Ok` is still a refusal when the latch is set.
/// The latched error wins over both `Ok` and a later solver error.
fn promote_latched<F, T>(gate: &mut RgpotGate<F>, result: Result<T, SiError>) -> Result<T, SiError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError>,
{
    if let Some(error) = gate.take_failure() {
        return Err(error);
    }
    result
}

/// Load a new engine and drop cached geometries so one solve does not inherit
/// the previous solve's SCC history or force cache. `step` is the Richardson
/// length for the solve that follows.
fn reset_surface(
    host: &Mutex<EngineHost>,
    gate: &mut RgpotGate<impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError>>,
    engine_path: &Path,
    config: &[u8],
    step: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    {
        let mut guard = host
            .lock()
            .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
        guard.engine = None;
    }
    let engine = unsafe { EnginePotential::load(engine_path, config) }
        .map_err(|error| format!("rgpot engine reload: {error}"))?;
    let caps = engine
        .caps()
        .map_err(|error| format!("rgpot engine caps: {error}"))?;
    {
        let mut guard = host
            .lock()
            .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
        if caps.analytic_hvp != guard.analytic {
            return Err("reloaded engine curvature does not match the first engine".into());
        }
        guard.engine = Some(engine);
        guard.richardson_step = step;
    }
    gate.clear_geometry_cache();
    Ok(())
}

fn station(frame: &Con) -> Station {
    let coordinates = frame
        .positions_a
        .iter()
        .map(|value| value * ANGSTROM_TO_BOHR)
        .collect();
    let atomic_numbers = frame
        .symbols
        .iter()
        .map(|symbol| atomic_number(symbol))
        .collect();
    let mut masses = Vec::with_capacity(3 * frame.symbols.len());
    for value in &frame.masses_amu {
        let mass = value * AMU_TO_AU;
        masses.extend_from_slice(&[mass, mass, mass]);
    }
    Station {
        coordinates,
        atomic_numbers,
        masses,
    }
}

fn dense_hessian(
    gate: &mut RgpotGate<impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError>>,
    coordinates: &[f64],
) -> Result<Vec<f64>, SiError> {
    let dimensions = coordinates.len();
    let mut hessian = vec![0.0; dimensions * dimensions];
    for column in 0..dimensions {
        let mut direction = vec![0.0; dimensions];
        direction[column] = 1.0;
        let product = gate.hvp(coordinates, &direction)?;
        for row in 0..dimensions {
            hessian[row * dimensions + column] = product[row];
        }
    }
    Ok(hessian)
}

fn max_abs_difference(left: &[f64], right: &[f64]) -> Result<f64, SiError> {
    if left.len() != right.len() {
        return Err(SiError::value("reference and calculated arrays disagree"));
    }
    finite_max_abs(
        left.iter().zip(right).map(|(a, b)| a - b),
        "Hessian difference",
    )
}

fn finite_max_abs(
    values: impl IntoIterator<Item = f64>,
    what: &'static str,
) -> Result<f64, SiError> {
    let mut maximum = 0.0_f64;
    for value in values {
        if !value.is_finite() {
            return Err(SiError::runtime(format!("{what} is not finite")));
        }
        let magnitude = value.abs();
        if magnitude > maximum {
            maximum = magnitude;
        }
    }
    Ok(maximum)
}

fn parse_temperature_as(
    text: &str,
    not_a_number: &'static str,
    out_of_range: &'static str,
) -> Result<f64, SiError> {
    let temperature = text
        .parse::<f64>()
        .map_err(|_| SiError::value(not_a_number))?;
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(SiError::value(out_of_range));
    }
    Ok(temperature)
}

fn parse_temperature(text: &str) -> Result<f64, SiError> {
    parse_temperature_as(
        text,
        "--temperature is a number of kelvin",
        "--temperature is a finite positive number of kelvin",
    )
}

fn parse_positional_temperature(text: &str) -> Result<f64, SiError> {
    parse_temperature_as(
        text,
        "temperature must be a number",
        "temperature must be positive and finite",
    )
}

fn at_archive_temperature(temperature: f64) -> bool {
    temperature == ARCHIVE_TEMPERATURE_K
}

/// The comparison with the archived 100 K result, as the trailing fields of a
/// result line. Empty at any other temperature, where the archive has no
/// result to compare with.
fn referee_fields(temperature: f64, log_kappa: f64) -> String {
    if !at_archive_temperature(temperature) {
        return String::new();
    }
    format!(
        " referee_ln_kappa={ARCHIVE_LN_KAPPA_100K:.15} referee_gap={:.9e}",
        (log_kappa - ARCHIVE_LN_KAPPA_100K).abs()
    )
}

/// The Morse index of the orbit, as a field of a result line. Printed away
/// from the archived temperature only, where the archive has no index to
/// compare with.
fn morse_index_field(temperature: f64, index: usize) -> String {
    if at_archive_temperature(temperature) {
        return String::new();
    }
    format!(" morse_index={index}")
}

/// The Newton step count of the orbit solve, as a trailing field of a result
/// line printed away from the archived temperature only.
fn newton_steps_field(temperature: f64, steps: usize) -> String {
    if at_archive_temperature(temperature) {
        return String::new();
    }
    format!(" newton_steps={steps}")
}

#[derive(Debug)]
struct Arguments {
    engine: PathBuf,
    config: PathBuf,
    archive: Option<PathBuf>,
    route: String,
    temperature: f64,
    preconditioner: ColdPreconditioner,
    schedule: Option<NodalUpdate>,
}

fn parse_arguments() -> Result<Arguments, SiError> {
    parse_arguments_from(env::args().skip(1))
}

fn parse_arguments_from(mut args: impl Iterator<Item = String>) -> Result<Arguments, SiError> {
    const USAGE: &str = "usage: si-malonaldehyde-rgpot ENGINE CONFIG [ARCHIVE_ROOT|-] \
         [half|auto|both|transfer] [TEMPERATURE_K] [--temperature KELVIN] \
         [--preconditioner saddle|nodal] [--schedule products|powell|bofill]";
    let mut positional = Vec::new();
    let mut temperature = ARCHIVE_TEMPERATURE_K;
    let mut temperature_flag = false;
    let mut preconditioner = ColdPreconditioner::Saddle;
    let mut schedule: Option<NodalUpdate> = None;
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--temperature" => {
                let value = args.next().ok_or_else(|| SiError::value(USAGE))?;
                temperature = parse_temperature(&value)?;
                temperature_flag = true;
            }
            "--preconditioner" => {
                let value = args.next().ok_or_else(|| SiError::value(USAGE))?;
                preconditioner = match value.as_str() {
                    "saddle" => ColdPreconditioner::Saddle,
                    "nodal" => ColdPreconditioner::NodalHessian,
                    _ => return Err(SiError::value("--preconditioner is saddle or nodal")),
                };
            }
            "--schedule" => {
                let value = args.next().ok_or_else(|| SiError::value(USAGE))?;
                schedule = match value.as_str() {
                    "products" => None,
                    "powell" => Some(NodalUpdate::Powell),
                    "bofill" => Some(NodalUpdate::Bofill),
                    _ => return Err(SiError::value("--schedule is products, powell, or bofill")),
                };
            }
            _ => positional.push(argument),
        }
    }
    let mut positional = positional.into_iter();
    let engine = positional.next().ok_or_else(|| SiError::value(USAGE))?;
    let config = positional
        .next()
        .ok_or_else(|| SiError::value("missing rgpot engine config"))?;
    let archive = positional.next().filter(|argument| argument != "-");
    let (mut route, route_given) = match positional.next() {
        Some(route) => (route, true),
        None => ("both".to_owned(), false),
    };
    if !matches!(route.as_str(), "half" | "auto" | "both" | "transfer") {
        return Err(SiError::value(
            "route must be half, auto, both, or transfer",
        ));
    }
    if route == "transfer" && temperature_flag {
        return Err(SiError::value("transfer uses 250 K, 200 K and 150 K"));
    }
    if schedule.is_some() {
        if !route_given {
            route = "half".to_owned();
        } else if route != "half" {
            return Err(SiError::value("a secant schedule has only the half route"));
        }
        if preconditioner != ColdPreconditioner::Saddle {
            return Err(SiError::value(
                "a secant schedule uses the saddle preconditioner",
            ));
        }
    }
    if preconditioner != ColdPreconditioner::Saddle && route != "half" {
        return Err(SiError::value(
            "a preconditioner other than saddle applies to the half route only",
        ));
    }
    if let Some(value) = positional.next() {
        if route == "transfer" {
            return Err(SiError::value("transfer uses 250 K, 200 K and 150 K"));
        }
        if temperature_flag {
            return Err(SiError::value(
                "the temperature is given by --temperature or as the fifth argument, not both",
            ));
        }
        temperature = parse_positional_temperature(&value)?;
    }
    if positional.next().is_some() {
        return Err(SiError::value("unexpected argument"));
    }
    Ok(Arguments {
        engine: PathBuf::from(engine),
        config: PathBuf::from(config),
        archive: archive.map(PathBuf::from),
        route,
        temperature,
        preconditioner,
        schedule,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &["--preconditioner", "--temperature", "--schedule"],
        switches: &[],
        positional: true,
    });
    let Arguments {
        engine: engine_path,
        config: config_path,
        archive,
        route,
        temperature,
        preconditioner,
        schedule,
    } = parse_arguments()?;
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let minimum = station(&read_con(
        &manifest.join("testdata/malonaldehyde_minimum.con"),
    )?);
    let saddle = station(&read_con(
        &manifest.join("testdata/malonaldehyde_saddle.con"),
    )?);
    if minimum.atomic_numbers != saddle.atomic_numbers {
        return Err("minimum and saddle species disagree".into());
    }
    let config = std::fs::read(config_path)?;
    let engine = unsafe { EnginePotential::load(&engine_path, &config) }?;
    let caps = engine
        .caps()
        .map_err(|error| format!("rgpot engine caps: {error}"))?;
    let analytic = caps.analytic_hvp;
    println!(
        "curvature={} step_bohr={RICHARDSON_STEP_BOHR:.6e}",
        if analytic {
            "analytic_hvp"
        } else {
            "richardson"
        }
    );
    let host = Arc::new(Mutex::new(EngineHost {
        atomic_numbers: saddle.atomic_numbers.clone(),
        cell: [0.0; 9],
        force_calls: 0,
        hvps: 0,
        hessian_calls: 0,
        analytic,
        richardson_step: RICHARDSON_STEP_BOHR,
        engine: Some(engine),
    }));
    let force_host = Arc::clone(&host);
    let mut gate = RgpotGate::new(move |coordinates: &[f64]| {
        force_host
            .lock()
            .map_err(|_| SiError::runtime("rgpot force lock poisoned"))?
            .one(coordinates)
    });
    let product_host = Arc::clone(&host);
    gate.set_product(move |coordinates: &[f64], direction: &[f64]| {
        product_host
            .lock()
            .map_err(|_| SiError::runtime("rgpot HVP lock poisoned"))?
            .product(coordinates, direction)
    });
    if analytic {
        let hessian_host = Arc::clone(&host);
        gate.set_hessian(move |coordinates| {
            let mut guard = hessian_host
                .lock()
                .map_err(|_| SiError::runtime("rgpot Hessian lock poisoned"))?;
            let n = coordinates.len();
            let mut hessian = vec![0.0; n * n];
            for column in 0..n {
                let mut direction = vec![0.0; n];
                direction[column] = 1.0;
                let product = guard.analytic_product(coordinates, &direction)?;
                for row in 0..n {
                    hessian[row * n + column] = product[row];
                }
            }
            Ok(hessian)
        });
    }

    let (minimum_energy, minimum_gradient) = gate.one(&minimum.coordinates)?;
    let (saddle_energy, saddle_gradient) = gate.one(&saddle.coordinates)?;
    println!("minimum_energy_ha={minimum_energy:.15}");
    println!("saddle_energy_ha={saddle_energy:.15}");
    println!(
        "minimum_gradient_max_ha_bohr={:.9e}",
        finite_max_abs(minimum_gradient.iter().copied(), "minimum gradient")?
    );
    println!(
        "saddle_gradient_max_ha_bohr={:.9e}",
        finite_max_abs(saddle_gradient.iter().copied(), "saddle gradient")?
    );
    if let Some(archive) = archive {
        let minimum_hessian = dense_hessian(&mut gate, &minimum.coordinates)?;
        let saddle_hessian = dense_hessian(&mut gate, &saddle.coordinates)?;
        let minimum_reference = load_f64(&archive.join("data/minimum_hessian_ha_bohr2.f64"));
        let saddle_reference = load_f64(&archive.join("data/saddle_hessian_ha_bohr2.f64"));
        println!(
            "minimum_hessian_max_error={:.9e}",
            max_abs_difference(&minimum_hessian, &minimum_reference)?
        );
        println!(
            "saddle_hessian_max_error={:.9e}",
            max_abs_difference(&saddle_hessian, &saddle_reference)?
        );
        let mut guard = host
            .lock()
            .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
        guard.hessian_calls += 2;
    } else {
        println!("archive_hessian_comparison=skipped");
    }
    {
        let guard = host
            .lock()
            .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
        println!(
            "station_forces={} station_hvps={} station_hessian_calls={}",
            guard.force_calls, guard.hvps, guard.hessian_calls
        );
    }
    let system = ColdSystem {
        masses: &saddle.masses,
        x_ts: &saddle.coordinates,
        e_ts: saddle_energy,
        molecule: true,
        periodic: false,
    };
    if route == "transfer" {
        let mut refused = Vec::new();
        for temperature in TEMPERATURES_K {
            reset_surface(
                &host,
                &mut gate,
                &engine_path,
                &config,
                RICHARDSON_STEP_BOHR,
            )?;
            let (before_forces, before_hvps, before_hessians) = {
                let guard = host
                    .lock()
                    .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
                (
                    guard.force_calls,
                    guard.hvps,
                    guard.hessian_calls + gate.hessians(),
                )
            };
            let started = Instant::now();
            let rate = cold_ln_kappa(&mut gate, &system, 1.0 / (KB_DEFAULT * temperature));
            let rate = promote_latched(&mut gate, rate);
            let wall_s = started.elapsed().as_secs_f64();
            let (forces, hvp_calls, hessian_calls, analytic) = {
                let guard = host
                    .lock()
                    .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
                (
                    guard.force_calls - before_forces,
                    guard.hvps - before_hvps,
                    guard.hessian_calls + gate.hessians() - before_hessians,
                    guard.analytic,
                )
            };
            let curvature = if analytic {
                "analytic_hvp"
            } else {
                "richardson"
            };
            let rate = match rate {
                Ok(rate) => rate,
                Err(err) => {
                    println!(
                        "temperature_k={temperature:.0} ln_kappa=refused curvature={curvature} \
                         step_bohr={RICHARDSON_STEP_BOHR:.6e} forces={forces} \
                         hessian_calls={hessian_calls} hvp_calls={hvp_calls} wall_s={wall_s:.3} \
                         refusal={err}"
                    );
                    refused.push(format!("{temperature:.0} K: {err}"));
                    continue;
                }
            };
            let (
                sensitivity,
                half_bar,
                sensitivity_forces,
                sensitivity_hvps,
                sensitivity_hessians,
                sensitivity_wall_s,
                sensitivity_refusal,
            ) = if analytic {
                (0.0, 0.0, 0, 0, 0, 0.0, None)
            } else {
                reset_surface(
                    &host,
                    &mut gate,
                    &engine_path,
                    &config,
                    0.5 * RICHARDSON_STEP_BOHR,
                )?;
                let (half_before_forces, half_before_hvps, half_before_hessians) = {
                    let guard = host
                        .lock()
                        .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
                    (
                        guard.force_calls,
                        guard.hvps,
                        guard.hessian_calls + gate.hessians(),
                    )
                };
                let half_started = Instant::now();
                let half = cold_ln_kappa(&mut gate, &system, 1.0 / (KB_DEFAULT * temperature));
                let half = promote_latched(&mut gate, half);
                let half_wall = half_started.elapsed().as_secs_f64();
                let (half_forces, half_hvps, half_hessians) = {
                    let mut guard = host
                        .lock()
                        .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
                    guard.richardson_step = RICHARDSON_STEP_BOHR;
                    (
                        guard.force_calls - half_before_forces,
                        guard.hvps - half_before_hvps,
                        guard.hessian_calls + gate.hessians() - half_before_hessians,
                    )
                };
                match half {
                    Ok(half_rate) => (
                        (rate.log_kappa - half_rate.log_kappa).abs(),
                        half_rate.bar,
                        half_forces,
                        half_hvps,
                        half_hessians,
                        half_wall,
                        None,
                    ),
                    Err(err) => (
                        f64::INFINITY,
                        f64::INFINITY,
                        half_forces,
                        half_hvps,
                        half_hessians,
                        half_wall,
                        Some(err.to_string()),
                    ),
                }
            };
            let half_step = 0.5 * RICHARDSON_STEP_BOHR;
            match certified_bar(rate.bar, half_bar, sensitivity) {
                Ok(bar) => println!(
                    "temperature_k={temperature:.0} ln_kappa={:.16} solver_bar={:.6e} \
                     half_bar={half_bar:.6e} sensitivity={sensitivity:.6e} bar={bar:.6e} \
                     curvature={curvature} \
                     step_bohr={RICHARDSON_STEP_BOHR:.6e} sensitivity_step_bohr={half_step:.6e} \
                     forces={forces} hessian_calls={hessian_calls} hvp_calls={hvp_calls} \
                     sensitivity_forces={sensitivity_forces} \
                     sensitivity_hessian_calls={sensitivity_hessians} \
                     sensitivity_hvp_calls={sensitivity_hvps} wall_s={wall_s:.3} \
                     sensitivity_wall_s={sensitivity_wall_s:.3} refusal=none newton_steps={}",
                    rate.log_kappa, rate.bar, rate.newton_steps
                ),
                Err(err) => {
                    let because = match &sensitivity_refusal {
                        Some(inner) => format!(
                            "the Richardson step sensitivity at {half_step:.6e} bohr was refused: {inner}; {err}"
                        ),
                        None => err.to_string(),
                    };
                    let combined = rate.bar + half_bar + sensitivity;
                    println!(
                        "temperature_k={temperature:.0} ln_kappa={:.16} solver_bar={:.6e} \
                         half_bar={half_bar:.6e} sensitivity={sensitivity:.6e} \
                         bar={combined:.6e} curvature={curvature} \
                         step_bohr={RICHARDSON_STEP_BOHR:.6e} sensitivity_step_bohr={half_step:.6e} \
                         forces={forces} hessian_calls={hessian_calls} hvp_calls={hvp_calls} \
                         sensitivity_forces={sensitivity_forces} \
                         sensitivity_hessian_calls={sensitivity_hessians} \
                         sensitivity_hvp_calls={sensitivity_hvps} wall_s={wall_s:.3} \
                         sensitivity_wall_s={sensitivity_wall_s:.3} newton_steps={} refusal={because}",
                        rate.log_kappa, rate.bar, rate.newton_steps
                    );
                    refused.push(format!("{temperature:.0} K: {because}"));
                }
            }
        }
        if !refused.is_empty() {
            return Err(SiError::runtime(format!(
                "a requested temperature was refused: {}",
                refused.join("; ")
            ))
            .into());
        }
        return Ok(());
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    if let Some(update) = schedule {
        let before = {
            let guard = host
                .lock()
                .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
            (guard.force_calls, guard.hvps)
        };
        let rate = cold_ln_kappa_with_curvature(
            &mut gate,
            &system,
            beta,
            ColdOptions::default(),
            ColdCurvature::Secant(update),
        );
        let after = host
            .lock()
            .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
        println!(
            "cold_force_calls={} cold_hvps={}",
            after.force_calls - before.0,
            after.hvps - before.1
        );
        match rate {
            Ok(secant) => {
                let rate = &secant.rate;
                println!(
                    "temperature_k={temperature} schedule={update:?} status=ok ln_kappa={:.15} \
                     bar={:.9e} hill_tail={:.3e} curvature_spread={:.3e} hill_resolution={:.3e} \
                     index={} newton_steps={} hill_nq={} hill_modes={} secant_applied={} \
                     secant_skipped={}",
                    rate.log_kappa,
                    rate.bar,
                    secant.hill_tail,
                    secant.curvature_spread,
                    secant.hill_resolution,
                    rate.index_one_count,
                    rate.newton_steps,
                    rate.det_panels,
                    rate.det_levels,
                    secant.secant_applied,
                    secant.secant_skipped
                );
                if at_archive_temperature(temperature) {
                    println!(
                        "archive_ln_kappa={ARCHIVE_LN_KAPPA_100K:.15} archive_gap={:.9e}",
                        (rate.log_kappa - ARCHIVE_LN_KAPPA_100K).abs()
                    );
                }
            }
            Err(error) => println!(
                "temperature_k={temperature} schedule={update:?} status=refused error={}",
                error.to_string().replace(' ', "_")
            ),
        }
        return Ok(());
    }
    if matches!(route.as_str(), "half" | "both") {
        let before = {
            let guard = host
                .lock()
                .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
            (guard.force_calls, guard.hvps)
        };
        let rate = cold_ln_kappa_with_preconditioner(
            &mut gate,
            &system,
            beta,
            ColdOptions::default(),
            preconditioner,
        );
        let rate = promote_latched(&mut gate, rate);
        let after = host
            .lock()
            .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
        println!(
            "cold_force_calls={} cold_hvps={}",
            after.force_calls - before.0,
            after.hvps - before.1
        );
        match rate {
            Ok(rate) => {
                println!(
                    "temperature_k={temperature} preconditioner={preconditioner:?} symmetry=half \
                     status=ok{} ln_kappa={:.15} log_kappa_bits={:016x} bar={:.9e} det_hvps={} \
                     newton_steps={} orbit_hvps={} hvps={} forces={} k_count={} rungs={} rejected={}",
                    morse_index_field(temperature, rate.index_one_count),
                    rate.log_kappa,
                    rate.log_kappa.to_bits(),
                    rate.bar,
                    rate.det_hvps,
                    rate.newton_steps,
                    rate.orbit_hvps,
                    rate.hvps,
                    rate.forces,
                    rate.k_count,
                    rate.rungs,
                    rate.rejected
                );
                if at_archive_temperature(temperature) {
                    let kappa = rgsafemath_core::exp_certified(rate.log_kappa);
                    println!(
                        "kappa={kappa:.12} archive={ARCHIVE_KAPPA_100K:.12} \
                         absolute_error={:.9e} referee_ln_kappa={ARCHIVE_LN_KAPPA_100K:.15} \
                         referee_gap={:.9e}",
                        (kappa - ARCHIVE_KAPPA_100K).abs(),
                        (rate.log_kappa - ARCHIVE_LN_KAPPA_100K).abs()
                    );
                }
            }
            Err(error) => println!(
                "temperature_k={temperature} preconditioner={preconditioner:?} symmetry=half \
                 status=refused error={}",
                error.to_string().replace(' ', "_")
            ),
        }
    }
    if matches!(route.as_str(), "auto" | "both") {
        let before_auto = {
            let guard = host
                .lock()
                .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
            (guard.force_calls, guard.hvps)
        };
        let reflected = cold_ln_kappa_with_symmetry(
            &mut gate,
            &system,
            beta,
            ColdOptions::default(),
            QuarterSymmetry::Auto,
        );
        let reflected = promote_latched(&mut gate, reflected);
        let after_auto = host
            .lock()
            .map_err(|_| SiError::runtime("rgpot count lock poisoned"))?;
        println!(
            "auto_force_calls={} auto_hvps={}",
            after_auto.force_calls - before_auto.0,
            after_auto.hvps - before_auto.1
        );
        match reflected {
            Ok(rate) => println!(
                "temperature_k={temperature} symmetry=auto status=ok{} ln_kappa={:.15} \
                 bar={:.9e} det_hvps={}{}{}",
                morse_index_field(temperature, rate.index_one_count),
                rate.log_kappa,
                rate.bar,
                rate.det_hvps,
                newton_steps_field(temperature, rate.newton_steps),
                referee_fields(temperature, rate.log_kappa)
            ),
            Err(error) => println!(
                "temperature_k={temperature} symmetry=auto status=refused error={}",
                error.to_string().replace(' ', "_")
            ),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        at_archive_temperature, certified_bar, max_abs_difference, morse_index_field,
        newton_steps_field, normalized_stencil, parse_arguments_from, parse_positional_temperature,
        parse_temperature, promote_latched, referee_fields, rotate_hessian_product_to_host,
        rotate_to_engine, ARCHIVE_LN_KAPPA_100K, ARCHIVE_TEMPERATURE_K, GENERIC_ROTATION,
    };
    use spectral_instanton::units::{ANGSTROM_TO_BOHR, EV_TO_HARTREE};
    use spectral_instanton::{ColdPreconditioner, NodalUpdate};

    fn parsed(line: &str) -> Result<super::Arguments, SiError> {
        parse_arguments_from(line.split_whitespace().map(str::to_owned))
    }
    use spectral_instanton::{Pes, RgpotGate, SiError};

    #[test]
    fn a_latched_rgpot_failure_refuses_a_finite_placeholder_rate() {
        let mut gate = RgpotGate::new(|_x: &[f64]| Err(SiError::runtime("typed engine failure")));
        let got = gate.evaluate(&[1.0, 2.0], 1, 2, 1);
        assert_eq!(got.energy, vec![0.0]);
        assert_eq!(got.gradient, Some(vec![0.0, 0.0]));
        assert!(got
            .energy
            .iter()
            .chain(got.gradient.iter().flatten())
            .all(|value| value.is_finite()));
        match promote_latched(&mut gate, Ok(())) {
            Err(SiError::Runtime(message)) => {
                assert!(message.contains("typed engine failure"), "{message}");
            }
            other => panic!("a latched failure was accepted: {other:?}"),
        }
        assert!(gate.take_failure().is_none());

        let mut quiet = RgpotGate::new(|x: &[f64]| Ok((1.0, vec![0.0; x.len()])));
        assert!(matches!(promote_latched(&mut quiet, Ok(())), Ok(())));
        assert!(matches!(
            promote_latched(
                &mut quiet,
                Err::<(), _>(SiError::value("Hessian step is not positive"))
            ),
            Err(SiError::Value(message)) if message.contains("Hessian step")
        ));

        let mut latched =
            RgpotGate::new(|_x: &[f64]| Err(SiError::runtime("typed engine failure")));
        let _ = latched.evaluate(&[0.0], 1, 1, 0);
        assert!(matches!(
            promote_latched(
                &mut latched,
                Err::<(), _>(SiError::value("later solver error"))
            ),
            Err(SiError::Runtime(message)) if message.contains("typed engine failure")
        ));
    }

    #[test]
    fn a_temperature_that_is_not_finite_and_positive_is_refused() {
        for text in [
            "NaN", "nan", "-NaN", "inf", "-inf", "infinity", "0", "-0", "0.0", "-1", "-300.5",
            "hot", "", "1e999",
        ] {
            assert!(
                matches!(parse_temperature(text), Err(SiError::Value(_))),
                "{text:?} was not refused"
            );
        }
        for (text, expected) in [("100", 100.0), ("2.5e2", 250.0), ("5e-324", 5e-324)] {
            assert!(
                matches!(parse_temperature(text), Ok(value) if value == expected),
                "{text:?}"
            );
        }
    }

    #[test]
    fn the_archive_comparison_is_printed_at_the_archive_temperature_only() {
        assert_eq!(
            referee_fields(ARCHIVE_TEMPERATURE_K, ARCHIVE_LN_KAPPA_100K),
            " referee_ln_kappa=6.587961766090750 referee_gap=0.000000000e0"
        );
        let off = referee_fields(ARCHIVE_TEMPERATURE_K, ARCHIVE_LN_KAPPA_100K + 0.25);
        assert_eq!(
            off,
            format!(
                " referee_ln_kappa=6.587961766090750 referee_gap={:.9e}",
                (ARCHIVE_LN_KAPPA_100K + 0.25 - ARCHIVE_LN_KAPPA_100K).abs()
            )
        );
        for temperature in [
            250.0,
            200.0,
            150.0,
            99.999_999_999,
            100.000_000_001,
            f64::NAN,
        ] {
            assert!(!at_archive_temperature(temperature), "{temperature}");
            assert_eq!(referee_fields(temperature, ARCHIVE_LN_KAPPA_100K), "");
        }
        assert!(at_archive_temperature(ARCHIVE_TEMPERATURE_K));
    }

    #[test]
    fn the_positional_temperature_is_refused_unless_finite_and_positive() {
        for text in [
            "NaN", "nan", "-NaN", "inf", "-inf", "infinity", "0", "-0", "0.0", "-1", "-300.5",
            "hot", "", "1e999",
        ] {
            assert!(
                matches!(parse_positional_temperature(text), Err(SiError::Value(_))),
                "{text:?} was not refused"
            );
        }
        for (text, expected) in [("100", 100.0), ("150", 150.0), ("5e-324", 5e-324)] {
            assert!(
                matches!(parse_positional_temperature(text), Ok(value) if value == expected),
                "{text:?}"
            );
        }
    }

    #[test]
    fn the_morse_index_and_newton_steps_are_printed_off_the_archive_temperature_only() {
        assert_eq!(morse_index_field(ARCHIVE_TEMPERATURE_K, 1), "");
        assert_eq!(newton_steps_field(ARCHIVE_TEMPERATURE_K, 7), "");
        for temperature in [250.0, 200.0, 150.0, 99.999_999_999, f64::NAN] {
            assert_eq!(morse_index_field(temperature, 1), " morse_index=1");
            assert_eq!(newton_steps_field(temperature, 7), " newton_steps=7");
        }
    }

    #[test]
    fn the_temperature_is_read_from_the_fifth_argument_or_the_flag_and_not_both() {
        let default = parsed("engine config").unwrap();
        assert_eq!(default.temperature, ARCHIVE_TEMPERATURE_K);
        assert_eq!(default.route, "both");
        let positional = parsed("engine config - half 150").unwrap();
        assert_eq!(positional.temperature, 150.0);
        assert_eq!(positional.route, "half");
        assert!(positional.archive.is_none());
        let flagged = parsed("engine config - half --temperature 250").unwrap();
        assert_eq!(flagged.temperature, 250.0);
        let flag_first = parsed("--temperature 200 engine config - auto").unwrap();
        assert_eq!(flag_first.temperature, 200.0);
        assert_eq!(flag_first.route, "auto");
        for line in [
            "engine config - half 150 --temperature 150",
            "engine config - half --temperature 150 150",
        ] {
            assert!(matches!(parsed(line), Err(SiError::Value(_))), "{line}");
        }
    }

    #[test]
    fn a_bad_positional_temperature_or_a_sixth_argument_is_refused() {
        for text in ["NaN", "inf", "0", "-100", "hot"] {
            let line = format!("engine config - half {text}");
            assert!(matches!(parsed(&line), Err(SiError::Value(_))), "{line}");
        }
        for line in [
            "engine config - half 150 extra",
            "engine config - sideways",
            "engine",
            "",
        ] {
            assert!(matches!(parsed(line), Err(SiError::Value(_))), "{line:?}");
        }
    }

    #[test]
    fn the_nodal_preconditioner_is_accepted_with_the_half_route_only() {
        let nodal = parsed("engine config - half --preconditioner nodal").unwrap();
        assert_eq!(nodal.preconditioner, ColdPreconditioner::NodalHessian);
        let saddle = parsed("engine config - auto --preconditioner saddle").unwrap();
        assert_eq!(saddle.preconditioner, ColdPreconditioner::Saddle);
        for (line, sentence) in [
            (
                "engine config - auto --preconditioner nodal",
                "a preconditioner other than saddle applies to the half route only",
            ),
            (
                "engine config - both --preconditioner nodal",
                "a preconditioner other than saddle applies to the half route only",
            ),
            (
                "engine config - half --preconditioner jacobi",
                "--preconditioner is saddle or nodal",
            ),
            (
                "engine config - half --preconditioner",
                "usage: si-malonaldehyde-rgpot ENGINE CONFIG [ARCHIVE_ROOT|-] \
         [half|auto|both|transfer] [TEMPERATURE_K] [--temperature KELVIN] \
         [--preconditioner saddle|nodal] [--schedule products|powell|bofill]",
            ),
        ] {
            match parsed(line) {
                Err(SiError::Value(message)) => assert_eq!(message, sentence, "{line}"),
                other => panic!("{line} returned {other:?}"),
            }
        }
    }

    #[test]
    fn the_driver_note_names_the_schedule_flag() {
        let note = include_str!("../../../../docs/measurements/malonaldehyde-rgpot.md");
        assert!(
            note.contains("`--schedule products|powell|bofill`"),
            "malonaldehyde-rgpot.md does not document --schedule products|powell|bofill"
        );
    }

    #[test]
    fn the_secant_schedule_is_accepted_on_the_half_route_only() {
        let powell = parsed("engine config - half --schedule powell").unwrap();
        assert_eq!(powell.schedule, Some(NodalUpdate::Powell));
        let bofill = parsed("--schedule bofill engine config -").unwrap();
        assert_eq!(bofill.route, "half");
        assert_eq!(bofill.schedule, Some(NodalUpdate::Bofill));
        let products = parsed("engine config - half --schedule products").unwrap();
        assert!(products.schedule.is_none());
        for (line, sentence) in [
            (
                "engine config - auto --schedule powell",
                "a secant schedule has only the half route",
            ),
            (
                "engine config - both --schedule bofill",
                "a secant schedule has only the half route",
            ),
            (
                "engine config - half --schedule sr1",
                "--schedule is products, powell, or bofill",
            ),
            (
                "engine config - half --schedule",
                "usage: si-malonaldehyde-rgpot ENGINE CONFIG [ARCHIVE_ROOT|-] \
         [half|auto|both|transfer] [TEMPERATURE_K] [--temperature KELVIN] \
         [--preconditioner saddle|nodal] [--schedule products|powell|bofill]",
            ),
            (
                "engine config - half --schedule powell --preconditioner nodal",
                "a secant schedule uses the saddle preconditioner",
            ),
        ] {
            match parsed(line) {
                Err(SiError::Value(message)) => assert_eq!(message, sentence, "{line}"),
                other => panic!("{line} returned {other:?}"),
            }
        }
    }

    #[test]
    fn stencil_normalizes_direction_and_restores_linearity_scale() {
        let x = [1.0, -2.0];
        let (plus, minus, scale) = normalized_stencil(&x, &[3.0, 4.0], 0.01)
            .expect("valid stencil")
            .expect("nonzero direction");
        let (scaled_plus, scaled_minus, scaled_scale) = normalized_stencil(&x, &[6.0, 8.0], 0.01)
            .expect("valid scaled stencil")
            .expect("nonzero scaled direction");
        assert_eq!(plus, scaled_plus);
        assert_eq!(minus, scaled_minus);
        assert_eq!(scaled_scale, 2.0 * scale);
        let mut displacement = 0.0_f64;
        for (value, centre) in plus.iter().zip(x) {
            let gap = value - centre;
            assert!(gap.is_finite());
            displacement = displacement.hypot(gap);
            assert!(displacement.is_finite());
        }
        assert!((displacement - 0.01).abs() <= 8.0 * f64::EPSILON);
    }

    #[test]
    fn an_exact_zero_direction_is_the_only_skipped_stencil() {
        let x = [1.0, -2.0];
        let tiny = [0.25 * f64::EPSILON, 0.0];
        assert!(normalized_stencil(&x, &tiny, 0.01)
            .expect("tiny direction")
            .is_some());
        assert!(normalized_stencil(&x, &[0.0, 0.0], 0.01)
            .expect("exact zero")
            .is_none());
        assert!(normalized_stencil(&x, &[f64::NAN, 0.0], 0.01).is_err());
    }

    #[test]
    fn stencil_refuses_a_non_finite_direction() {
        let x = [1.0, -2.0];
        let direction = [f64::NAN, 0.0];
        assert!(matches!(
            normalized_stencil(&x, &direction, 0.01),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            normalized_stencil(&x, &[1.0, f64::INFINITY], 0.01),
            Err(SiError::Value(_))
        ));
        assert!(matches!(
            normalized_stencil(&[f64::NAN, 0.0], &[1.0, 0.0], 0.01),
            Err(SiError::Value(_))
        ));
    }

    #[test]
    fn generic_frame_is_a_proper_rotation() {
        for left in 0..3 {
            for right in 0..3 {
                let mut dot = 0.0_f64;
                for column in 0..3 {
                    let term = GENERIC_ROTATION[left][column] * GENERIC_ROTATION[right][column];
                    assert!(term.is_finite());
                    dot += term;
                    assert!(dot.is_finite());
                }
                let expected = if left == right { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() <= 8.0 * f64::EPSILON);
            }
        }
        let determinant = GENERIC_ROTATION[0][0]
            * (GENERIC_ROTATION[1][1] * GENERIC_ROTATION[2][2]
                - GENERIC_ROTATION[1][2] * GENERIC_ROTATION[2][1])
            - GENERIC_ROTATION[0][1]
                * (GENERIC_ROTATION[1][0] * GENERIC_ROTATION[2][2]
                    - GENERIC_ROTATION[1][2] * GENERIC_ROTATION[2][0])
            + GENERIC_ROTATION[0][2]
                * (GENERIC_ROTATION[1][0] * GENERIC_ROTATION[2][1]
                    - GENERIC_ROTATION[1][1] * GENERIC_ROTATION[2][0]);
        assert!(determinant.is_finite());
        assert!((determinant - 1.0).abs() <= 8.0 * f64::EPSILON);
    }

    #[test]
    fn curvature_bar_includes_the_half_step_bar() {
        let accepted = certified_bar(5.0e-5, 1.0e-6, 1.0e-6).expect("sum inside the bar");
        assert!((accepted - 5.2e-5).abs() <= 1.0e-18);
        let revealed = certified_bar(1.0e-6, 9.0e-5, 0.0).expect("half-step bar is counted");
        assert!((revealed - 9.1e-5).abs() <= 1.0e-18);
        let on_the_bar = certified_bar(1.0e-4, 0.0, 0.0).expect("the bar itself is accepted");
        assert!((on_the_bar - 1.0e-4).abs() <= 1.0e-18);
        let refused = certified_bar(1.0e-6, 9.0e-5, 2.0e-5).expect_err("sum past the bar");
        assert!(refused.to_string().contains("exceeds certification bar"));
        assert!(certified_bar(5.0e-5, 0.0, 1.273e-4).is_err());
        assert!(certified_bar(-1.0e-8, 0.0, 0.0).is_err());
        assert!(certified_bar(f64::NAN, 0.0, 0.0).is_err());
        assert!(certified_bar(1.0e-6, f64::NAN, 0.0).is_err());
        assert!(certified_bar(1.0e-6, f64::INFINITY, 0.0).is_err());
        assert!(certified_bar(0.0, 0.0, f64::INFINITY).is_err());
    }

    #[test]
    fn a_non_finite_archive_difference_is_an_error() {
        let err = max_abs_difference(&[1.0], &[f64::NAN]).expect_err("NaN comparison");
        assert!(err.to_string().contains("not finite"));
    }

    #[test]
    fn analytic_frame_maps_an_isotropic_hessian() {
        let curvature = 2.5;
        let direction = [0.2, -0.4, 0.1, 0.0, 0.3, -0.2];
        let mut direction_engine = vec![0.0; direction.len()];
        rotate_to_engine(&direction, &mut direction_engine).expect("finite direction");
        let scale = curvature * ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR / EV_TO_HARTREE;
        let product_engine: Vec<f64> = direction_engine.iter().map(|value| scale * value).collect();
        let mut host = vec![0.0; direction.len()];
        rotate_hessian_product_to_host(&product_engine, &mut host).expect("finite product");
        for (got, component) in host.iter().zip(direction) {
            assert!((got - curvature * component).abs() <= 1.0e-9);
        }
    }

    #[test]
    fn the_transfer_route_uses_the_three_fixed_temperatures() {
        let transfer = parsed("engine config - transfer").unwrap();
        assert_eq!(transfer.route, "transfer");
        assert!(transfer.archive.is_none());
        assert_eq!(transfer.temperature, ARCHIVE_TEMPERATURE_K);
        for line in [
            "engine config - transfer 250",
            "engine config - transfer --temperature 250",
            "--temperature 250 engine config - transfer",
            "engine config archive transfer --preconditioner nodal",
        ] {
            assert!(matches!(parsed(line), Err(SiError::Value(_))), "{line}");
        }
    }
}
