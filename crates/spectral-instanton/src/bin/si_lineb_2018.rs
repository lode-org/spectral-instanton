//! Serial fixed-energy LI-NEB benchmark.
//!
//! This is a deliberately literal implementation of Ásgeirsson, Arnaldsson,
//! and Jónsson, J. Chem. Phys. 148, 102334 (2018).  Ten LI-NEB images are
//! optimized by rginstanton's host-stepped global VPO.  A cubic representation
//! of the converged path, parallel force, and finite-difference Hessians is
//! used for inverted-potential dynamics and the HQTST Eq. (6) score.
//!
//! Examples:
//! ```text
//! si_lineb_2018 coupled --budget 200000 --target 150:11.45:1e-2
//! si_lineb_2018 cbe --cbe build/libcbe.so \
//!   --saddle testdata/cbe_saddle_x.f64 --budget 200000 \
//!   --target 300:2.2734061:1e-4
//! ```
//! A target is `temperature_K:reference_ln_kappa:reference_uncertainty`.
//! The uncertainty controls the bracket inversion stop.  There is no
//! iteration, step, or wall-time limit: the force budget is the sole work
//! limit.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ndarray::{Array1, Array2, ArrayView2};
use rginstanton::{
    fixed_energy_mep_seed, FixedEnergySeed, LineNebConfig, LineNebSession, LineNebStatus,
};
use rgsaddle::{BandSurface, SaddleError, Spline};
use spectral_instanton::{
    cbe_masses, coupled_masses, CbePes, CoupledWell, Pes, RgpotGate, SiError,
    AMU_IN_ELECTRON_MASSES, BOHR_PER_ANGSTROM, HARTREE_PER_EV, HESS_STEP, KB_DEFAULT,
};

const METHOD: &str =
    "our reimplementation of the 2018 method (Asgeirsson, Arnaldsson and Jonsson, JCP 148, 102334)";
const IMAGES: usize = 10;
// Fixed global-VPO step in the mass-scaled LI coordinate, and the physical
// atomic-unit step used only for the subsequent inverted-potential dynamics.
const LINE_NEB_TIME_STEP: f64 = 0.1;
const DYNAMICS_TIME_STEP: f64 = 0.1;

fn paper_controls() -> (f64, f64, f64) {
    let conversion = AMU_IN_ELECTRON_MASSES.sqrt() * BOHR_PER_ANGSTROM;
    (
        20.0 / conversion.powi(2),
        1000.0 / (HARTREE_PER_EV * conversion),
        0.01 / conversion,
    )
}

type GateCallback = Box<dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send + 'static>;

#[derive(Clone)]
struct ForceBudget {
    limit: u64,
    used: Arc<AtomicU64>,
    exhausted: Arc<AtomicBool>,
}

impl ForceBudget {
    fn new(limit: u64) -> Self {
        Self {
            limit,
            used: Arc::new(AtomicU64::new(0)),
            exhausted: Arc::new(AtomicBool::new(false)),
        }
    }

    fn charge(&self) -> Result<(), SiError> {
        let mut observed = self.used.load(Ordering::Relaxed);
        loop {
            if observed >= self.limit {
                self.exhausted.store(true, Ordering::Relaxed);
                return Err(SiError::runtime("force-call budget exhausted"));
            }
            match self.used.compare_exchange_weak(
                observed,
                observed + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(next) => observed = next,
            }
        }
    }

    fn used(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }

    fn exhausted(&self) -> bool {
        self.exhausted.load(Ordering::Relaxed)
    }
}

#[derive(Clone, Copy)]
enum EvaluationPhase {
    Seed,
    Optimization,
    PathPreparation,
    Rate,
}

struct GatedSurface {
    phase: Arc<Mutex<EvaluationPhase>>,
    ledger: spectral_instanton::SurfaceLedger,
    gate: Mutex<RgpotGate<GateCallback>>,
    budget: ForceBudget,
}

impl GatedSurface {
    fn new(mut raw: GateCallback, limit: u64) -> Self {
        let phase = Arc::new(Mutex::new(EvaluationPhase::Seed));
        let ledger = spectral_instanton::SurfaceLedger::default();
        let active_phase = phase.clone();
        let physical = ledger.clone();
        let counted: GateCallback = Box::new(move |x| {
            let value = raw(x)?;
            let phase = *active_phase
                .lock()
                .map_err(|_| SiError::runtime("evaluation phase lock poisoned"))?;
            match phase {
                EvaluationPhase::Seed => physical.gradient_row(spectral_instanton::Phase::Saddle),
                EvaluationPhase::Optimization => {
                    physical.gradient_row(spectral_instanton::Phase::Orbit)
                }
                EvaluationPhase::PathPreparation => physical.preparation_gradient_row(),
                EvaluationPhase::Rate => physical.gradient_row(spectral_instanton::Phase::Hill),
            }
            Ok(value)
        });
        let budget = ForceBudget::new(limit);
        Self {
            phase,
            ledger,
            gate: Mutex::new(RgpotGate::new(counted)),
            budget,
        }
    }

    fn phase(&self, phase: EvaluationPhase) {
        if let Ok(mut guard) = self.phase.lock() {
            *guard = phase;
        }
    }

    /// An energy probe used only to locate a turning point.  It still passes
    /// through RgpotGate, but is not a force call in the competitor metric.
    fn one(&self, x: &[f64]) -> Result<(f64, Vec<f64>), String> {
        self.gate
            .lock()
            .map_err(|_| "rgpot gate lock poisoned".to_string())?
            .one(x)
            .map_err(|error| error.to_string())
    }

    fn gradient(&self, x: &[f64]) -> Result<(f64, Vec<f64>), String> {
        self.budget.charge().map_err(|error| error.to_string())?;
        self.one(x)
    }

    fn hessian(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        let d = x.len();
        let mut hessian = vec![0.0; d * d];
        for column in 0..d {
            let mut plus = x.to_vec();
            let mut minus = x.to_vec();
            plus[column] += HESS_STEP;
            minus[column] -= HESS_STEP;
            let (_, gradient_plus) = self.gradient(&plus)?;
            let (_, gradient_minus) = self.gradient(&minus)?;
            for row in 0..d {
                hessian[row * d + column] =
                    (gradient_plus[row] - gradient_minus[row]) / (2.0 * HESS_STEP);
            }
        }
        for row in 0..d {
            for column in row + 1..d {
                let mean = 0.5 * (hessian[row * d + column] + hessian[column * d + row]);
                hessian[row * d + column] = mean;
                hessian[column * d + row] = mean;
            }
        }
        Ok(hessian)
    }

    fn calls(&self) -> u64 {
        self.budget.used()
    }
}

impl Drop for GatedSurface {
    fn drop(&mut self) {
        eprintln!("surface_ledger={}", self.ledger.json());
    }
}

impl BandSurface for GatedSurface {
    fn eval(
        &self,
        positions: ArrayView2<'_, f64>,
        energies: &mut Array1<f64>,
        gradients: &mut Array2<f64>,
    ) -> Result<(), SaddleError> {
        for (row_index, row) in positions.outer_iter().enumerate() {
            let x = row
                .as_slice()
                .ok_or_else(|| SaddleError::Shape("LI-NEB row is not contiguous".into()))?;
            let (energy, gradient) = self.gradient(x).map_err(SaddleError::Solver)?;
            if gradient.len() != positions.ncols() {
                return Err(SaddleError::Shape(
                    "rgpot gradient does not match the LI-NEB row".into(),
                ));
            }
            energies[row_index] = energy;
            for (column, value) in gradient.into_iter().enumerate() {
                gradients[(row_index, column)] = value;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Target {
    temperature: f64,
    reference: f64,
    uncertainty: f64,
}

#[derive(Clone)]
struct CompletedPath {
    energy: f64,
    temperature: f64,
    period: f64,
    ln_kappa: Option<f64>,
    replicas: Option<usize>,
    action: f64,
    positions: Array2<f64>,
    splines: PathSplines,
}

struct Args {
    system: String,
    budget: u64,
    targets: Vec<Target>,
    cbe: Option<PathBuf>,
    saddle: Option<PathBuf>,
}

fn value_after(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn parse_target(text: &str) -> Result<Target, String> {
    let fields: Vec<&str> = text.split(':').collect();
    if fields.len() != 3 {
        return Err(format!(
            "target `{text}` must be temperature_K:reference_ln_kappa:reference_uncertainty"
        ));
    }
    let temperature = fields[0]
        .parse::<f64>()
        .map_err(|_| format!("invalid target temperature `{}`", fields[0]))?;
    let reference = fields[1]
        .parse::<f64>()
        .map_err(|_| format!("invalid target reference `{}`", fields[1]))?;
    let uncertainty = fields[2]
        .parse::<f64>()
        .map_err(|_| format!("invalid target uncertainty `{}`", fields[2]))?;
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err("target temperature must be positive and finite".into());
    }
    if !reference.is_finite() {
        return Err("target reference must be finite".into());
    }
    if !(uncertainty.is_finite() && uncertainty > 0.0) {
        return Err("target uncertainty must be positive and finite".into());
    }
    Ok(Target {
        temperature,
        reference,
        uncertainty,
    })
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let system = argv
        .first()
        .cloned()
        .ok_or_else(|| "first argument must be `coupled` or `cbe`".to_string())?;
    if system != "coupled" && system != "cbe" {
        return Err(format!("unknown system `{system}`"));
    }
    let budget = value_after(&argv, "--budget")
        .ok_or_else(|| "--budget FORCE_CALLS is required".to_string())?
        .parse::<u64>()
        .map_err(|_| "--budget must be an integer".to_string())?;
    if budget == 0 {
        return Err("--budget must be positive".into());
    }
    let mut targets = Vec::new();
    for (index, arg) in argv.iter().enumerate() {
        if arg == "--target" {
            let text = argv
                .get(index + 1)
                .ok_or_else(|| "--target needs a value".to_string())?;
            targets.push(parse_target(text)?);
        }
    }
    if targets.is_empty() {
        return Err("at least one --target T:LN_KAPPA:UNCERTAINTY is required".into());
    }
    let cbe = value_after(&argv, "--cbe").map(PathBuf::from);
    let saddle = value_after(&argv, "--saddle").map(PathBuf::from);
    if system == "cbe" && (cbe.is_none() || saddle.is_none()) {
        return Err("cbe requires --cbe LIBCBE_SO and --saddle SADDLE_F64".into());
    }
    Ok(Args {
        system,
        budget,
        targets,
        cbe,
        saddle,
    })
}

fn load_f64(path: &Path) -> Result<Vec<f64>, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    if bytes.len() % std::mem::size_of::<f64>() != 0 {
        return Err(format!(
            "{} is not a whole number of f64 values",
            path.display()
        ));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| {
            f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ])
        })
        .collect())
}

fn make_coupled(limit: u64) -> (GatedSurface, Vec<f64>, Vec<f64>) {
    let mut well = CoupledWell::new(1.0);
    let callback: GateCallback = Box::new(move |x| {
        let result = well.evaluate(x, 1, x.len(), 1);
        let energy = *result
            .energy
            .first()
            .ok_or_else(|| SiError::runtime("coupled-well energy is missing"))?;
        let gradient = result
            .gradient
            .ok_or_else(|| SiError::runtime("coupled-well gradient is missing"))?;
        Ok((energy, gradient))
    });
    (
        GatedSurface::new(callback, limit),
        coupled_masses(),
        vec![0.0, 0.0],
    )
}

fn make_cbe(
    library: &Path,
    saddle: &Path,
    limit: u64,
) -> Result<(GatedSurface, Vec<f64>, Vec<f64>), String> {
    let x_ts = load_f64(saddle)?;
    if x_ts.len() != 18 {
        return Err(format!(
            "CBE saddle has {} coordinates, expected 18",
            x_ts.len()
        ));
    }
    let mut cbe = CbePes::open(library).map_err(|error| error.to_string())?;
    let callback: GateCallback = Box::new(move |x| {
        let result = cbe.evaluate(x, 1, x.len(), 1);
        let energy = *result
            .energy
            .first()
            .ok_or_else(|| SiError::runtime("CBE energy is missing"))?;
        let gradient = result
            .gradient
            .ok_or_else(|| SiError::runtime("CBE gradient is missing"))?;
        Ok((energy, gradient))
    });
    Ok((GatedSurface::new(callback, limit), cbe_masses(), x_ts))
}

fn eigensymmetric(
    matrix: &[f64],
    n: usize,
    eigenvectors: bool,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if eigenvectors {
        spectral_instanton::eigh(matrix, n).map_err(|err| err.to_string())
    } else {
        let values =
            spectral_instanton::eigvalsh_values(matrix, n).map_err(|err| err.to_string())?;
        Ok((values, Vec::new()))
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn norm(vector: &[f64]) -> f64 {
    dot(vector, vector).sqrt()
}

/// Smallest part of a coordinate axis outside the columns that adds a column. A
/// smaller one is mostly their rounding. The largest is above `1/√d`.
const SMALLEST_PART: f64 = 1e-3;

fn orthonormalize(candidate: &mut [f64], columns: &[Vec<f64>], least: f64) -> bool {
    for column in columns {
        let overlap = dot(candidate, column);
        for (value, basis) in candidate.iter_mut().zip(column) {
            *value -= overlap * basis;
        }
    }
    let length = norm(candidate);
    if !(length.is_finite() && length > least) {
        return false;
    }
    for value in candidate {
        *value /= length;
    }
    true
}

/// Columns spanning the non-rigid mass-weighted chart.  The two-coordinate
/// proton well has no external rigid coordinates.  CBE removes the three
/// translations and three rotations before Eq. (7), leaving N=12.
fn internal_basis(
    geometry: &[f64],
    masses: &[f64],
    motion: spectral_instanton::ExternalMotion,
) -> Result<Vec<Vec<f64>>, String> {
    let d = geometry.len();
    if d != masses.len() {
        return Err("geometry/mass length mismatch".into());
    }
    let atoms = spectral_instanton::frame_atoms(motion, d).map_err(|error| error.to_string())?;
    let modes = spectral_instanton::rigid_modes(motion, atoms);
    if modes.count() == 0 {
        return Ok((0..d)
            .map(|index| {
                let mut column = vec![0.0; d];
                column[index] = 1.0;
                column
            })
            .collect());
    }
    let mut total_mass = 0.0;
    let mut center = [0.0; 3];
    for atom in 0..atoms {
        let mass = masses[3 * atom];
        total_mass += mass;
        for axis in 0..3 {
            center[axis] += mass * geometry[3 * atom + axis];
        }
    }
    for value in &mut center {
        *value /= total_mass;
    }
    let mut rigid = Vec::<Vec<f64>>::new();
    let roundoff = f64::EPSILON * d as f64;
    for axis in 0..modes.translations {
        let mut translation = vec![0.0; d];
        for atom in 0..atoms {
            translation[3 * atom + axis] = masses[3 * atom + axis].sqrt();
        }
        if orthonormalize(&mut translation, &rigid, roundoff) {
            rigid.push(translation);
        }
    }
    let axes = spectral_instanton::rotation_axes(geometry, masses, modes.rotations)
        .map_err(|err| err.to_string())?;
    for e in &axes {
        let mut rotation = vec![0.0; d];
        for atom in 0..atoms {
            let relative = [
                geometry[3 * atom] - center[0],
                geometry[3 * atom + 1] - center[1],
                geometry[3 * atom + 2] - center[2],
            ];
            let cross = [
                e[1] * relative[2] - e[2] * relative[1],
                e[2] * relative[0] - e[0] * relative[2],
                e[0] * relative[1] - e[1] * relative[0],
            ];
            for component in 0..3 {
                rotation[3 * atom + component] =
                    masses[3 * atom + component].sqrt() * cross[component];
            }
        }
        if orthonormalize(&mut rotation, &rigid, roundoff) {
            rigid.push(rotation);
        }
    }
    let mut internal = Vec::<Vec<f64>>::new();
    for coordinate in 0..d {
        let mut candidate = vec![0.0; d];
        candidate[coordinate] = 1.0;
        for column in &rigid {
            let overlap = dot(&candidate, column);
            for (value, basis) in candidate.iter_mut().zip(column) {
                *value -= overlap * basis;
            }
        }
        if orthonormalize(&mut candidate, &internal, SMALLEST_PART) {
            internal.push(candidate);
        }
    }
    if internal.len() + rigid.len() != d {
        return Err("rigid/internal mass-weighted basis lost rank".into());
    }
    Ok(internal)
}

fn reduced_hessian(
    hessian: &[f64],
    masses: &[f64],
    basis: &[Vec<f64>],
) -> Result<Vec<f64>, String> {
    let d = masses.len();
    let n = basis.len();
    if hessian.len() != d * d {
        return Err("Cartesian Hessian has the wrong size".into());
    }
    let mut reduced = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..n {
            let mut value = 0.0;
            for i in 0..d {
                for j in 0..d {
                    value += basis[a][i] * hessian[i * d + j] * basis[b][j]
                        / (masses[i] * masses[j]).sqrt();
                }
            }
            reduced[a * n + b] = value;
        }
    }
    Ok(reduced)
}

struct SaddleData {
    energy: f64,
    basis: Vec<Vec<f64>>,
    mode: Vec<f64>,
    crossover: f64,
    eigenvalues: Vec<f64>,
}

fn saddle_data(
    surface: &GatedSurface,
    saddle: &[f64],
    masses: &[f64],
    motion: spectral_instanton::ExternalMotion,
) -> Result<SaddleData, String> {
    let (top, _) = surface.one(saddle)?;
    let hessian = surface.hessian(saddle)?;
    let basis = internal_basis(saddle, masses, motion)?;
    let reduced = reduced_hessian(&hessian, masses, &basis)?;
    let (eigenvalues, eigenvectors) = eigensymmetric(&reduced, basis.len(), true)?;
    let unstable = eigenvalues
        .first()
        .copied()
        .ok_or_else(|| "saddle has no internal modes".to_string())?;
    if !(unstable < 0.0) {
        return Err("saddle Hessian has no unstable internal mode".into());
    }
    let mut mode = vec![0.0; saddle.len()];
    for internal in 0..basis.len() {
        let coefficient = eigenvectors[internal * basis.len()];
        for coordinate in 0..saddle.len() {
            mode[coordinate] +=
                basis[internal][coordinate] * coefficient / masses[coordinate].sqrt();
        }
    }
    let mass_norm = mode
        .iter()
        .zip(masses)
        .map(|(value, mass)| mass * value * value)
        .sum::<f64>()
        .sqrt();
    for value in &mut mode {
        *value /= mass_norm;
    }
    let crossover = (-unstable).sqrt() / (2.0 * std::f64::consts::PI * KB_DEFAULT);
    Ok(SaddleData {
        energy: top,
        basis,
        mode,
        crossover,
        eigenvalues,
    })
}

fn initial_path(
    surface: &GatedSurface,
    saddle: &[f64],
    mode: &[f64],
    masses: &[f64],
    energy: f64,
) -> Result<Array2<f64>, String> {
    let top = surface.one(saddle)?.0;
    let remaining = surface.budget.limit.saturating_sub(surface.calls()) as usize;
    fixed_energy_mep_seed(
        surface,
        Array1::from_vec(saddle.to_vec()).view(),
        Array1::from_vec(mode.to_vec()).view(),
        Array1::from_vec(masses.to_vec()).view(),
        FixedEnergySeed::default()
            .with_saddle_energy(top)
            .with_target_energy(energy)
            .with_images(IMAGES)
            .with_max_evaluations(remaining),
    )
    .map_err(|error| error.to_string())
}

fn nearest_seed(completed: &[CompletedPath], energy: f64) -> Option<Array2<f64>> {
    completed
        .iter()
        .min_by(|left, right| {
            (left.energy - energy)
                .abs()
                .total_cmp(&(right.energy - energy).abs())
        })
        .map(|path| path.positions.clone())
}

fn project_endpoint_to_energy(
    surface: &GatedSurface,
    endpoint: &[f64],
    energy: f64,
) -> Result<Vec<f64>, String> {
    let (value, gradient) = surface.one(endpoint)?;
    let gradient_norm = norm(&gradient);
    if !(gradient_norm > 0.0) {
        return Err("LI-NEB endpoint has no energy-normal direction".into());
    }
    let sign = if value > energy { -1.0 } else { 1.0 };
    let direction: Vec<f64> = gradient
        .iter()
        .map(|component| sign * component / gradient_norm)
        .collect();
    let scale = endpoint
        .iter()
        .map(|component| component.abs())
        .fold(1.0_f64, f64::max);
    let mut upper = scale.sqrt() * f64::EPSILON.sqrt();
    let start_high = value >= energy;
    loop {
        let trial: Vec<f64> = endpoint
            .iter()
            .zip(&direction)
            .map(|(coordinate, component)| coordinate + upper * component)
            .collect();
        if (surface.one(&trial)?.0 >= energy) != start_high {
            break;
        }
        upper += upper;
    }
    let mut lower = 0.0;
    loop {
        let middle = lower + 0.5 * (upper - lower);
        if middle == lower || middle == upper {
            break;
        }
        let trial: Vec<f64> = endpoint
            .iter()
            .zip(&direction)
            .map(|(coordinate, component)| coordinate + middle * component)
            .collect();
        if (surface.one(&trial)?.0 >= energy) == start_high {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    let high_side = if start_high { lower } else { upper };
    Ok(endpoint
        .iter()
        .zip(&direction)
        .map(|(coordinate, component)| coordinate + high_side * component)
        .collect())
}

fn optimize_path(
    surface: &GatedSurface,
    masses: &[f64],
    saddle: &[f64],
    mode: &[f64],
    energy: f64,
    completed: &[CompletedPath],
) -> Result<(Array2<f64>, f64), String> {
    surface.phase(EvaluationPhase::Seed);
    let positions = match nearest_seed(completed, energy) {
        Some(seed) => seed,
        None => initial_path(surface, saddle, mode, masses, energy)?,
    };
    let (spring_k, endpoint_kappa, force_tol) = paper_controls();
    let config = LineNebConfig::default()
        .with_spring_k(spring_k)
        .with_endpoint_kappa(endpoint_kappa)
        .with_force_tol(force_tol)
        .with_energy(energy)
        .with_masses(Array1::from_vec(masses.to_vec()))
        .with_time_step(LINE_NEB_TIME_STEP)
        .with_reduced_planck(1.0);
    surface.phase(EvaluationPhase::Optimization);
    let mut session = LineNebSession::new(config, positions).map_err(|error| error.to_string())?;
    loop {
        let report = session.step(surface).map_err(|error| error.to_string())?;
        if report.status == LineNebStatus::Converged {
            surface.phase(EvaluationPhase::PathPreparation);
            let mut positions = session.positions();
            for image in [0, positions.nrows() - 1] {
                let projected = project_endpoint_to_energy(
                    surface,
                    positions
                        .row(image)
                        .as_slice()
                        .ok_or_else(|| "LI-NEB endpoint row is not contiguous".to_string())?,
                    energy,
                )?;
                positions
                    .row_mut(image)
                    .assign(&Array1::from_vec(projected));
            }
            return Ok((positions, report.action));
        }
    }
}

#[derive(Clone)]
struct NaturalCubic(Spline);

type CubicSample = (Vec<f64>, Vec<f64>, Vec<f64>);

impl NaturalCubic {
    fn new(knots: Vec<f64>, rows: Vec<Vec<f64>>) -> Result<Self, SaddleError> {
        let nrows = rows.len();
        let ncols = rows.first().map_or(0, Vec::len);
        let mut values = Array2::zeros((nrows, ncols));
        for (i, row) in rows.into_iter().enumerate() {
            if row.len() != ncols {
                return Err(SaddleError::Shape(
                    "cubic interpolation rows must have one common nonzero width".into(),
                ));
            }
            values.row_mut(i).assign(&Array1::from_vec(row));
        }
        Ok(Self(Spline::natural(&knots, &values)?))
    }

    fn knots(&self) -> &[f64] {
        self.0.knots()
    }

    fn sample(&self, at: f64) -> Result<CubicSample, SaddleError> {
        let s = self.0.sample(at)?;
        Ok((s.value.to_vec(), s.first.to_vec(), s.second.to_vec()))
    }
}

#[derive(Clone)]
struct PathSplines {
    coordinate: NaturalCubic,
    parallel_force: NaturalCubic,
}

fn build_path_splines(
    surface: &GatedSurface,
    positions: &Array2<f64>,
    masses: &[f64],
) -> Result<PathSplines, String> {
    let sqrt_mass: Vec<f64> = masses.iter().map(|mass| mass.sqrt()).collect();
    let mut coordinate = Vec::with_capacity(IMAGES);
    let mut gradient = Vec::with_capacity(IMAGES);
    for row in positions.outer_iter() {
        let x = row
            .as_slice()
            .ok_or_else(|| "path row is not contiguous".to_string())?;
        let (_, g) = surface.gradient(x)?;
        coordinate.push(
            x.iter()
                .zip(&sqrt_mass)
                .map(|(value, mass)| value * mass)
                .collect::<Vec<_>>(),
        );
        gradient.push(g);
    }
    let mut knots = vec![0.0; IMAGES];
    for image in 1..IMAGES {
        let segment: Vec<f64> = coordinate[image]
            .iter()
            .zip(&coordinate[image - 1])
            .map(|(right, left)| right - left)
            .collect();
        knots[image] = knots[image - 1] + norm(&segment);
    }
    let total = knots[IMAGES - 1];
    for value in &mut knots {
        *value /= total;
    }
    let coordinate_spline =
        NaturalCubic::new(knots.clone(), coordinate).map_err(|error| error.to_string())?;
    let mut parallel = Vec::with_capacity(IMAGES);
    for image in 0..IMAGES {
        let (_, tangent, _) = coordinate_spline
            .sample(knots[image])
            .map_err(|error| error.to_string())?;
        let tangent_norm = norm(&tangent);
        let force = gradient[image]
            .iter()
            .zip(&sqrt_mass)
            .zip(&tangent)
            .map(|((g, mass), direction)| -g * direction / mass)
            .sum::<f64>()
            / tangent_norm;
        parallel.push(vec![force]);
    }
    Ok(PathSplines {
        coordinate: coordinate_spline,
        parallel_force: NaturalCubic::new(knots, parallel).map_err(|error| error.to_string())?,
    })
}

#[derive(Clone, Copy)]
struct TrajectoryPoint {
    time: f64,
    s: f64,
    velocity: f64,
}

fn acceleration(splines: &PathSplines, s: f64, velocity: f64) -> Result<f64, String> {
    let (_, tangent, curvature) = splines
        .coordinate
        .sample(s)
        .map_err(|error| error.to_string())?;
    let force = splines
        .parallel_force
        .sample(s)
        .map_err(|error| error.to_string())?
        .0[0];
    let metric = dot(&tangent, &tangent);
    if !(metric.is_finite() && metric > 0.0) {
        return Err("path spline has a singular metric".into());
    }
    // Constrained dynamics on -V in the normalized path coordinate.
    Ok((-force * metric.sqrt() - dot(&tangent, &curvature) * velocity * velocity) / metric)
}

fn half_trajectory(splines: &PathSplines) -> Result<Vec<TrajectoryPoint>, String> {
    let mut trajectory = vec![TrajectoryPoint {
        time: 0.0,
        s: 0.0,
        velocity: 0.0,
    }];
    loop {
        let current = trajectory
            .last()
            .copied()
            .ok_or_else(|| "empty trajectory".to_string())?;
        let a0 = acceleration(splines, current.s, current.velocity)?;
        let proposed_s = current.s
            + DYNAMICS_TIME_STEP * current.velocity
            + 0.5 * DYNAMICS_TIME_STEP.powi(2) * a0;
        let predicted_velocity = current.velocity + DYNAMICS_TIME_STEP * a0;
        let a1 = acceleration(splines, proposed_s.min(1.0), predicted_velocity)?;
        let proposed_velocity = current.velocity + 0.5 * DYNAMICS_TIME_STEP * (a0 + a1);
        let next_time = current.time + DYNAMICS_TIME_STEP;
        if proposed_s >= 1.0 {
            let ds = proposed_s - current.s;
            let fraction = (1.0 - current.s) / ds;
            trajectory.push(TrajectoryPoint {
                time: current.time + fraction * DYNAMICS_TIME_STEP,
                s: 1.0,
                velocity: current.velocity + fraction * (proposed_velocity - current.velocity),
            });
            return Ok(trajectory);
        }
        if current.velocity > 0.0 && proposed_velocity <= 0.0 {
            let fraction = current.velocity / (current.velocity - proposed_velocity);
            trajectory.push(TrajectoryPoint {
                time: current.time + fraction * DYNAMICS_TIME_STEP,
                s: current.s + fraction * (proposed_s - current.s),
                velocity: 0.0,
            });
            return Ok(trajectory);
        }
        if !(proposed_s > current.s
            && proposed_s.is_finite()
            && proposed_velocity.is_finite()
            && next_time.is_finite())
        {
            return Err(format!(
                "inverted-potential trajectory stopped at s={:.17e}, v={:.17e}, a={:.17e}",
                current.s, current.velocity, a0
            ));
        }
        trajectory.push(TrajectoryPoint {
            time: next_time,
            s: proposed_s,
            velocity: proposed_velocity,
        });
    }
}

fn s_at_time(trajectory: &[TrajectoryPoint], time: f64) -> f64 {
    let index = match trajectory.binary_search_by(|point| point.time.total_cmp(&time)) {
        Ok(index) => return trajectory[index].s,
        Err(index) => index.saturating_sub(1).min(trajectory.len() - 2),
    };
    let left = trajectory[index];
    let right = trajectory[index + 1];
    let h = right.time - left.time;
    let u = (time - left.time) / h;
    // Cubic Hermite time interpolation uses both endpoint velocities.
    let h00 = 2.0 * u.powi(3) - 3.0 * u.powi(2) + 1.0;
    let h10 = u.powi(3) - 2.0 * u.powi(2) + u;
    let h01 = -2.0 * u.powi(3) + 3.0 * u.powi(2);
    let h11 = u.powi(3) - u.powi(2);
    h00 * left.s + h10 * h * left.velocity + h01 * right.s + h11 * h * right.velocity
}

fn path_period(splines: &PathSplines) -> Result<f64, String> {
    let trajectory = half_trajectory(splines)?;
    Ok(2.0
        * trajectory
            .last()
            .ok_or_else(|| "empty trajectory".to_string())?
            .time)
}

fn hessian_spline(
    surface: &GatedSurface,
    positions: &Array2<f64>,
    knots: &[f64],
) -> Result<NaturalCubic, String> {
    let mut hessians = Vec::with_capacity(IMAGES);
    for row in positions.outer_iter() {
        let x = row
            .as_slice()
            .ok_or_else(|| "path row is not contiguous".to_string())?;
        hessians.push(surface.hessian(x)?);
    }
    NaturalCubic::new(knots.to_vec(), hessians).map_err(|error| error.to_string())
}

#[cfg(test)]
fn eq6_ring_product(eigenvalues: &[f64], replicas: usize, zero: usize) -> f64 {
    (replicas as f64).ln()
        - 0.5
            * eigenvalues
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != zero)
                .map(|(_, value)| value.abs().ln())
                .sum::<f64>()
}

fn inverse_logdet_symmetric(matrix: &[f64], n: usize) -> Result<(Vec<f64>, f64), String> {
    let (values, vectors) = eigensymmetric(matrix, n, true)?;
    let mut inverse = vec![0.0; n * n];
    let mut logdet = 0.0;
    for (mode, value) in values.iter().copied().enumerate() {
        if value == 0.0 {
            return Err("open ring block is singular".into());
        }
        logdet += value.abs().ln();
        for row in 0..n {
            for column in 0..n {
                inverse[row * n + column] +=
                    vectors[row * n + mode] * vectors[column * n + mode] / value;
            }
        }
    }
    Ok((inverse, logdet))
}

fn left_multiply(matrix: &[f64], rows: usize, right: &[f64], columns: usize) -> Vec<f64> {
    let mut product = vec![0.0; rows * columns];
    for row in 0..rows {
        for inner in 0..rows {
            let coefficient = matrix[row * rows + inner];
            for column in 0..columns {
                product[row * columns + column] += coefficient * right[inner * columns + column];
            }
        }
    }
    product
}

fn logabsdet(matrix: Vec<f64>, n: usize) -> Result<f64, String> {
    spectral_instanton::lu_logabs(&matrix, n).map_err(|err| err.to_string())
}

/// Log absolute product of the NP-1 ring eigenvalues.
///
/// The open block-tridiagonal ring is eliminated in O(P N^3). The two
/// periodic corner blocks are a symmetric rank-2N update. The normalized
/// time-translation vector is imposed as the final row and column of the
/// bordered matrix, whose determinant is exactly the product on the
/// orthogonal NP-1 subspace even when finite-P sampling makes that vector
/// only an approximate null vector.
fn ring_log_pseudodeterminant(
    mut diagonal: Vec<Vec<f64>>,
    zero: &[f64],
    n: usize,
) -> Result<(f64, f64), String> {
    let replicas = diagonal.len();
    if replicas < 3
        || diagonal.iter().any(|block| block.len() != n * n)
        || zero.len() != replicas * n
    {
        return Err("ring pseudodeterminant shape mismatch".into());
    }
    let chain_rank = 2 * n + 1;
    let rank = chain_rank + 1;
    let mut logdet_open = 0.0;
    for bead in 0..replicas {
        if bead > 0 {
            let (left, right) = diagonal.split_at_mut(bead);
            for (value, correction) in right[0].iter_mut().zip(&left[bead - 1]) {
                *value -= correction;
            }
        }
        let (inverse, logdet) = inverse_logdet_symmetric(&diagonal[bead], n)?;
        diagonal[bead] = inverse;
        logdet_open += logdet;
    }

    let mut border = vec![0.0; rank * rank];
    for coordinate in 0..n {
        border[coordinate * rank + n + coordinate] = -1.0;
        border[(n + coordinate) * rank + coordinate] = -1.0;
    }
    let zero_column = 2 * n;
    let border_column = zero_column + 1;
    border[zero_column * rank + zero_column] = 1.0;
    border[zero_column * rank + border_column] = 1.0;
    border[border_column * rank + zero_column] = 1.0;
    border[border_column * rank + border_column] = 1.0;
    for column in 0..chain_rank {
        let mut solved = vec![0.0; replicas * n];
        if column < n {
            solved[column] = 1.0;
        } else if column < 2 * n {
            solved[(replicas - 1) * n + column - n] = 1.0;
        } else {
            solved.copy_from_slice(zero);
        }
        for bead in 1..replicas {
            let previous = solved[(bead - 1) * n..bead * n].to_vec();
            let correction = left_multiply(&diagonal[bead - 1], n, &previous, 1);
            for row in 0..n {
                solved[bead * n + row] += correction[row];
            }
        }
        for bead in 0..replicas {
            let block = solved[bead * n..(bead + 1) * n].to_vec();
            let value = left_multiply(&diagonal[bead], n, &block, 1);
            solved[bead * n..(bead + 1) * n].copy_from_slice(&value);
        }
        for bead in (0..replicas - 1).rev() {
            let next = solved[(bead + 1) * n..(bead + 2) * n].to_vec();
            let correction = left_multiply(&diagonal[bead], n, &next, 1);
            for row in 0..n {
                solved[bead * n + row] += correction[row];
            }
        }
        for row in 0..chain_rank {
            let value = if row < n {
                solved[row]
            } else if row < 2 * n {
                solved[(replicas - 1) * n + row - n]
            } else {
                zero.iter()
                    .enumerate()
                    .map(|(index, component)| component * solved[index])
                    .sum()
            };
            border[row * rank + column] += value;
        }
    }
    for row in 0..rank {
        for column in row + 1..rank {
            let mean = 0.5 * (border[row * rank + column] + border[column * rank + row]);
            border[row * rank + column] = mean;
            border[column * rank + row] = mean;
        }
    }
    let logdet_lu = logabsdet(border.clone(), rank)?;
    let (border_values, _) = eigensymmetric(&border, rank, false)?;
    let logdet_eigen: f64 = border_values.iter().map(|value| value.abs().ln()).sum();
    Ok((logdet_open + logdet_lu, logdet_open + logdet_eigen))
}

fn replica_time(bead: usize, replicas: usize, period: f64) -> f64 {
    bead as f64 * period / replicas as f64
}

fn score_replicas(
    path: &CompletedPath,
    trajectory: &[TrajectoryPoint],
    hessian: &NaturalCubic,
    masses: &[f64],
    basis: &[Vec<f64>],
    saddle_values: &[f64],
    replicas: usize,
) -> Result<(f64, f64), String> {
    let half_period = 0.5 * path.period;
    let beta_p = path.period / replicas as f64;
    let n = basis.len();
    let mut diagonal = Vec::with_capacity(replicas);
    let mut ring_q = Vec::with_capacity(replicas);
    for bead in 0..replicas {
        let time = replica_time(bead, replicas, path.period);
        let half_time = if time <= half_period {
            time
        } else {
            path.period - time
        };
        // The return branch retraces the same path from right to left.
        let s = s_at_time(trajectory, half_time);
        let q = path
            .splines
            .coordinate
            .sample(s)
            .map_err(|error| error.to_string())?
            .0;
        ring_q.push(q);
        let cartesian_hessian = hessian.sample(s).map_err(|error| error.to_string())?.0;
        let block = reduced_hessian(&cartesian_hessian, masses, basis)?;
        let mut ring_block = vec![0.0; n * n];
        for a in 0..n {
            for b in 0..n {
                ring_block[a * n + b] = beta_p * beta_p * block[a * n + b];
            }
            ring_block[a * n + a] += 2.0;
        }
        diagonal.push(ring_block);
    }
    let mut zero = vec![0.0; replicas * n];
    for bead in 0..replicas {
        let previous = (bead + replicas - 1) % replicas;
        let next = (bead + 1) % replicas;
        let tangent: Vec<f64> = ring_q[next]
            .iter()
            .zip(&ring_q[previous])
            .map(|(right, left)| right - left)
            .collect();
        for mode in 0..n {
            zero[bead * n + mode] = dot(&basis[mode], &tangent);
        }
    }
    let zero_norm = norm(&zero);
    if !(zero_norm > 0.0) {
        return Err("Eq. (7) time-translation vector vanished".into());
    }
    for value in &mut zero {
        *value /= zero_norm;
    }
    // Eq. (7): lambda=(beta_P hbar omega)^2 is dimensionless.  Eq. (6)
    // contains exactly NP-1 factors after the time-translation zero mode.
    let (ring_lu, ring_eigen) = ring_log_pseudodeterminant(diagonal, &zero, n)?;
    let mut b_n = 0.0;
    for bead in 0..replicas {
        let next = (bead + 1) % replicas;
        for coordinate in 0..masses.len() {
            let difference = ring_q[next][coordinate] - ring_q[bead][coordinate];
            b_n += difference * difference;
        }
    }
    let phase = (2.0 * std::f64::consts::PI * b_n * replicas as f64 / path.period).ln() * 0.5;
    let mut saddle_sinh = 0.0;
    for value in saddle_values.iter().copied().filter(|value| *value > 0.0) {
        let argument = 0.5 * path.period * value.sqrt();
        saddle_sinh += if argument > 0.0 {
            spectral_instanton::log_two_sinh(argument).map_err(|error| error.to_string())?
        } else {
            return Err("positive saddle mode vanished at machine precision".into());
        };
    }
    let common = (replicas as f64).ln() + phase + saddle_sinh - path.action;
    let ln_kappa = (common - 0.5 * ring_lu, common - 0.5 * ring_eigen);
    if !ln_kappa.0.is_finite() || !ln_kappa.1.is_finite() {
        return Err("HQTST score is not finite".into());
    }
    Ok(ln_kappa)
}

fn score_path(
    surface: &GatedSurface,
    path: &mut CompletedPath,
    masses: &[f64],
    basis: &[Vec<f64>],
    saddle_values: &[f64],
    uncertainty: f64,
) -> Result<(), String> {
    // Exactly ten full central-FD Hessians are built once, after T(E)
    // inversion has selected this path.
    surface.phase(EvaluationPhase::Rate);
    let hessian = hessian_spline(surface, &path.positions, path.splines.coordinate.knots())?;
    let trajectory = half_trajectory(&path.splines)?;
    // Four is the smallest periodic ring whose centered time-translation
    // vector is nonzero. The midpoint ring has a leading P^-2 error, so its
    // continuum value is obtained by Richardson cancellation of that term.
    // Doubling continues until successive extrapolates meet the requested
    // ln(kappa) uncertainty; there is no P cap.
    let mut replicas = 4_usize;
    let mut previous_raw = [None::<f64>; 2];
    let mut previous_extrapolate = [None::<f64>; 2];
    loop {
        let current = score_replicas(
            path,
            &trajectory,
            &hessian,
            masses,
            basis,
            saddle_values,
            replicas,
        )?;
        for (method, value) in [current.0, current.1].into_iter().enumerate() {
            if let Some(coarser) = previous_raw[method] {
                let extrapolate = value + (value - coarser) / 3.0;
                if previous_extrapolate[method]
                    .is_some_and(|old| (extrapolate - old).abs() <= uncertainty)
                {
                    path.ln_kappa = Some(extrapolate);
                    path.replicas = Some(replicas);
                    return Ok(());
                }
                previous_extrapolate[method] = Some(extrapolate);
            }
            previous_raw[method] = Some(value);
        }
        replicas = replicas
            .checked_mul(2)
            .ok_or_else(|| "replica refinement overflowed usize".to_string())?;
    }
}

fn inversion_error(low: &CompletedPath, high: &CompletedPath, target_temperature: f64) -> f64 {
    let slope = (high.action - low.action) / (high.temperature - low.temperature);
    let nearest = if (low.temperature - target_temperature).abs()
        <= (high.temperature - target_temperature).abs()
    {
        low
    } else {
        high
    };
    slope.abs() * (nearest.temperature - target_temperature).abs()
}

fn converge_candidate(
    surface: &GatedSurface,
    masses: &[f64],
    saddle: &[f64],
    mode: &[f64],
    top: f64,
    energy: f64,
    completed: &[CompletedPath],
) -> Result<CompletedPath, String> {
    let (positions, half_action) = optimize_path(surface, masses, saddle, mode, energy, completed)?;
    surface.phase(EvaluationPhase::PathPreparation);
    let splines = build_path_splines(surface, &positions, masses)?;
    let period = path_period(&splines)?;
    let temperature = 1.0 / (KB_DEFAULT * period);
    Ok(CompletedPath {
        energy,
        temperature,
        period,
        ln_kappa: None,
        replicas: None,
        action: 2.0 * half_action + (energy - top) * period,
        positions,
        splines,
    })
}

/// Secant proposal, restricted by false position once two temperatures
/// bracket the request.  There is deliberately no fixed energy lattice.
fn propose_energy(points: &[(f64, f64)], target: f64) -> Result<f64, String> {
    if points.len() < 2 {
        return Err("temperature inversion needs two energy/temperature points".into());
    }
    let mut ordered = points.to_vec();
    ordered.sort_by(|left, right| left.1.total_cmp(&right.1));
    let pair = ordered
        .windows(2)
        .find(|pair| pair[0].1 <= target && target <= pair[1].1)
        .map(|pair| (pair[0], pair[1]))
        .or_else(|| {
            ordered.sort_by(|left, right| {
                (left.1 - target).abs().total_cmp(&(right.1 - target).abs())
            });
            Some((ordered[0], ordered[1]))
        })
        .ok_or_else(|| "temperature proposal pair is missing".to_string())?;
    let ((energy_a, temperature_a), (energy_b, temperature_b)) = pair;
    let denominator = temperature_b - temperature_a;
    if denominator == 0.0 {
        return Err("temperature secant has zero slope".into());
    }
    let proposal = energy_a + (target - temperature_a) * (energy_b - energy_a) / denominator;
    if !proposal.is_finite() {
        return Err("temperature secant produced a non-finite energy".into());
    }
    Ok(proposal)
}

fn target_bracket<'a>(
    paths: &'a [CompletedPath],
    target: f64,
) -> Option<(&'a CompletedPath, &'a CompletedPath)> {
    let low = paths
        .iter()
        .filter(|path| path.temperature <= target)
        .max_by(|left, right| left.temperature.total_cmp(&right.temperature))?;
    let high = paths
        .iter()
        .filter(|path| path.temperature >= target)
        .min_by(|left, right| left.temperature.total_cmp(&right.temperature))?;
    Some((low, high))
}

fn run_target(
    system: &str,
    limit: u64,
    target: Target,
    cbe: Option<&Path>,
    saddle_file: Option<&Path>,
) {
    let started = Instant::now();
    let built = if system == "coupled" {
        Ok(make_coupled(limit))
    } else {
        match (cbe, saddle_file) {
            (Some(lib), Some(saddle)) => make_cbe(lib, saddle, limit),
            _ => Err("CBE system requires both library and saddle paths".to_string()),
        }
    };
    let (surface, masses, saddle) = match built {
        Ok(value) => value,
        Err(error) => {
            emit(
                system,
                target,
                None,
                started.elapsed().as_secs_f64(),
                "error",
                None,
                Some(&error),
            );
            return;
        }
    };
    let motion = if system == "coupled" {
        spectral_instanton::ExternalMotion::None
    } else {
        spectral_instanton::ExternalMotion::Molecule { linear: false }
    };
    let setup = saddle_data(&surface, &saddle, &masses, motion);
    let saddle_data = match setup {
        Ok(value) => value,
        Err(error) => {
            let outcome = if surface.budget.exhausted() {
                "budget_loss"
            } else {
                "error"
            };
            emit(
                system,
                target,
                Some(&surface),
                started.elapsed().as_secs_f64(),
                outcome,
                None,
                Some(&error),
            );
            return;
        }
    };
    if target.temperature >= saddle_data.crossover {
        emit(
            system,
            target,
            Some(&surface),
            started.elapsed().as_secs_f64(),
            "error",
            None,
            Some("target is not below the saddle crossover temperature"),
        );
        return;
    }
    let mut completed = Vec::<CompletedPath>::new();
    let mut proposal_points = vec![(saddle_data.energy, saddle_data.crossover)];
    let mut energy = saddle_data.energy - 0.05 * HARTREE_PER_EV;
    let result: Result<CompletedPath, String> = loop {
        if proposal_points
            .iter()
            .any(|(known, _)| energy.to_bits() == known.to_bits())
        {
            break completed
                .iter()
                .min_by(|left, right| {
                    (left.temperature - target.temperature)
                        .abs()
                        .total_cmp(&(right.temperature - target.temperature).abs())
                })
                .cloned()
                .ok_or_else(|| "energy proposal repeated before a path converged".to_string());
        }
        let got = match converge_candidate(
            &surface,
            &masses,
            &saddle,
            &saddle_data.mode,
            saddle_data.energy,
            energy,
            &completed,
        ) {
            Ok(value) => value,
            Err(error) => break Err(error),
        };
        proposal_points.push((got.energy, got.temperature));
        let temperature_roundoff = f64::EPSILON * target.temperature.abs();
        if (got.temperature - target.temperature).abs() <= temperature_roundoff {
            break Ok(got);
        }
        completed.push(got);
        if let Some((low, high)) = target_bracket(&completed, target.temperature) {
            let error = inversion_error(low, high, target.temperature);
            // The canonical action is the exponential part of ln(kappa);
            // its local secant converts temperature mismatch to the requested
            // ln(kappa) uncertainty without introducing a temperature literal.
            if error <= target.uncertainty {
                let nearest = if (low.temperature - target.temperature).abs()
                    <= (high.temperature - target.temperature).abs()
                {
                    low.clone()
                } else {
                    high.clone()
                };
                break Ok(nearest);
            }
        }
        energy = match propose_energy(&proposal_points, target.temperature) {
            Ok(value) => value,
            Err(error) => break Err(error),
        };
    };
    let best = completed
        .iter()
        .min_by(|left, right| {
            (left.temperature - target.temperature)
                .abs()
                .total_cmp(&(right.temperature - target.temperature).abs())
        })
        .cloned();
    match result {
        Ok(mut path) => {
            if let Err(error) = score_path(
                &surface,
                &mut path,
                &masses,
                &saddle_data.basis,
                &saddle_data.eigenvalues,
                target.uncertainty,
            ) {
                emit(
                    system,
                    target,
                    Some(&surface),
                    started.elapsed().as_secs_f64(),
                    if surface.budget.exhausted() {
                        "budget_loss"
                    } else {
                        "error"
                    },
                    Some(&path),
                    Some(&error),
                );
                return;
            }
            let reached = path
                .ln_kappa
                .is_some_and(|value| (value - target.reference).abs() <= target.uncertainty);
            emit(
                system,
                target,
                Some(&surface),
                started.elapsed().as_secs_f64(),
                if reached {
                    "reached_target"
                } else {
                    "completed_outside_target"
                },
                Some(&path),
                None,
            );
        }
        Err(error) => emit(
            system,
            target,
            Some(&surface),
            started.elapsed().as_secs_f64(),
            if surface.budget.exhausted() {
                "budget_loss"
            } else {
                "error"
            },
            best.as_ref(),
            Some(&error),
        ),
    }
}

fn json_string(text: &str) -> String {
    let mut output = String::with_capacity(text.len() + 2);
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            value if value.is_control() => {
                output.push_str(&format!("\\u{:04x}", value as u32));
            }
            value => output.push(value),
        }
    }
    output.push('"');
    output
}

fn path_json(path: &CompletedPath) -> String {
    let mut positions = String::from("[");
    for (image, row) in path.positions.outer_iter().enumerate() {
        if image > 0 {
            positions.push(',');
        }
        positions.push('[');
        for (coordinate, value) in row.iter().enumerate() {
            if coordinate > 0 {
                positions.push(',');
            }
            positions.push_str(&format!("{value:.17e}"));
        }
        positions.push(']');
    }
    positions.push(']');
    let ln_kappa = path
        .ln_kappa
        .map(|value| format!("{value:.17e}"))
        .unwrap_or_else(|| "null".into());
    let replicas = path
        .replicas
        .map(|value| value.to_string())
        .unwrap_or_else(|| "null".into());
    format!(
        "{{\"energy_hartree\":{:.17e},\"temperature_K\":{:.17e},\"ln_kappa\":{},\"action\":{:.17e},\"replicas\":{},\"images\":{positions}}}",
        path.energy, path.temperature, ln_kappa, path.action, replicas,
    )
}

fn emit(
    system: &str,
    target: Target,
    surface: Option<&GatedSurface>,
    wall_seconds: f64,
    outcome: &str,
    best: Option<&CompletedPath>,
    error: Option<&str>,
) {
    let calls = surface.map_or(0, GatedSurface::calls);
    let counts = surface
        .map(|s| s.ledger.json())
        .unwrap_or_else(|| "null".into());
    let best_json = best.map(path_json).unwrap_or_else(|| "null".into());
    let ln_kappa = best
        .and_then(|path| path.ln_kappa)
        .map(|value| format!("{value:.17e}"))
        .unwrap_or_else(|| "null".into());
    let error_json = error.map(json_string).unwrap_or_else(|| "null".into());
    println!(
        "{{\"method\":{},\"system\":{},\"target_temperature_K\":{:.17e},\"reference_ln_kappa\":{:.17e},\"reference_uncertainty\":{:.17e},\"ln_kappa\":{},\"evaluation_counts\":{counts},\"force_calls\":{},\"wall_seconds\":{:.9},\"outcome\":{},\"reached_target\":{},\"budget_loss\":{},\"best_completed_path\":{},\"error\":{}}}",
        json_string(METHOD),
        json_string(system),
        target.temperature,
        target.reference,
        target.uncertainty,
        ln_kappa,
        calls,
        wall_seconds,
        json_string(outcome),
        if outcome == "reached_target" { "true" } else { "false" },
        if outcome == "budget_loss" { "true" } else { "false" },
        best_json,
        error_json,
    );
}

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &["--budget", "--cbe", "--saddle", "--target"],
        switches: &[],
        positional: true,
    });
    let args = match parse_args() {
        Ok(args) => args,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(2);
        }
    };
    for target in args.targets {
        run_target(
            &args.system,
            args.budget,
            target,
            args.cbe.as_deref(),
            args.saddle.as_deref(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_controls_use_the_absolute_mass_scaled_chart() {
        let conversion = AMU_IN_ELECTRON_MASSES.sqrt() * BOHR_PER_ANGSTROM;
        let (spring, kappa, tolerance) = paper_controls();
        assert_eq!(spring, 20.0 / conversion.powi(2));
        assert_eq!(kappa, 1000.0 / (HARTREE_PER_EV * conversion));
        assert_eq!(tolerance, 0.01 / conversion);
    }

    #[test]
    fn eq6_uses_the_dimensionless_np_minus_one_product() {
        // P=2, N=1: one translation zero and one ring eigenvalue four.
        // ln(P)-ln(sqrt(4)) is exactly zero.
        let raw = eq6_ring_product(&[0.0, 4.0], 2, 0);
        assert_eq!(raw, 0.0);

        let eigenvalues = [0.0, 0.25, 4.0, 9.0];
        let expected = (4.0_f64).ln() - 0.5 * (0.25_f64 * 4.0 * 9.0).ln();
        let got = eq6_ring_product(&eigenvalues, 4, 0);
        let roundoff = f64::EPSILON * expected.abs().max(1.0) * eigenvalues.len() as f64;
        assert!((got - expected).abs() <= roundoff);
    }

    #[test]
    fn replicas_start_at_the_published_zero_time() {
        assert_eq!(replica_time(0, 8, 4.0), 0.0);
        assert_eq!(replica_time(1, 8, 4.0), 0.5);
        assert_eq!(replica_time(7, 8, 4.0), 3.5);
    }

    #[test]
    fn block_ring_determinant_matches_dense_bordering() {
        let replicas = 4;
        let diagonal = vec![vec![3.0], vec![3.5], vec![4.0], vec![4.5]];
        let mut zero = vec![1.0, -1.0, 1.0, -1.0];
        let length = norm(&zero);
        for value in &mut zero {
            *value /= length;
        }
        let got = ring_log_pseudodeterminant(diagonal.clone(), &zero, 1).unwrap();
        let bordered = replicas + 1;
        let mut dense = vec![0.0; bordered * bordered];
        for bead in 0..replicas {
            dense[bead * bordered + bead] = diagonal[bead][0];
            dense[bead * bordered + (bead + 1) % replicas] -= 1.0;
            dense[bead * bordered + (bead + replicas - 1) % replicas] -= 1.0;
            dense[bead * bordered + replicas] = zero[bead];
            dense[replicas * bordered + bead] = zero[bead];
        }
        let (values, _) = eigensymmetric(&dense, bordered, false).unwrap();
        let expected: f64 = values.iter().map(|value| value.abs().ln()).sum();
        let roundoff = f64::EPSILON * expected.abs().max(1.0) * 256.0;
        assert!((got.0 - expected).abs() <= roundoff, "{} {expected}", got.0);
        assert!((got.1 - expected).abs() <= roundoff, "{} {expected}", got.1);
    }

    #[test]
    fn energy_proposal_is_false_position_inside_a_bracket() {
        let proposal = propose_energy(&[(0.0, 100.0), (1.0, 300.0)], 200.0).unwrap();
        assert_eq!(proposal, 0.5);
    }

    #[test]
    fn energy_proposal_extrapolates_by_secant_before_bracketing() {
        let proposal = propose_energy(&[(1.0, 300.0), (0.8, 200.0)], 100.0).unwrap();
        let roundoff = f64::EPSILON * proposal.abs().max(1.0);
        assert!((proposal - 0.6).abs() <= roundoff);
    }

    #[test]
    fn force_metric_counts_rows_and_fd_displacements_even_on_gate_hits() {
        let callback: GateCallback = Box::new(|x| {
            Ok((
                x.iter().map(|value| value * value).sum(),
                x.iter().map(|value| 2.0 * value).collect(),
            ))
        });
        let surface = GatedSurface::new(callback, 100);
        let positions = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 1.0, 2.0]).unwrap();
        let mut energies = Array1::zeros(2);
        let mut gradients = Array2::zeros((2, 2));
        surface
            .eval(positions.view(), &mut energies, &mut gradients)
            .unwrap();
        surface
            .eval(positions.view(), &mut energies, &mut gradients)
            .unwrap();
        assert_eq!(surface.calls(), 4);

        surface.hessian(&[1.0, 2.0]).unwrap();
        surface.hessian(&[1.0, 2.0]).unwrap();
        assert_eq!(surface.calls(), 12);
    }
}
