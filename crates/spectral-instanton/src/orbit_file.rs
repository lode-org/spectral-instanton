//! The trajectory file of an instanton orbit.
//!
//! `spectral-instanton orbit --orbit-file PATH` writes the half period of the orbit as a
//! CON trajectory: one frame per node, evenly spaced in imaginary time, each with its
//! energy and forces. The first frame also names the temperature, the number of cosines,
//! the energy zero and the residual, in the `spectral_orbit` record (version 1) that
//! `chemparseplot.parse.spectral_instanton.read_orbit` and `rgpycrumbs instanton
//! audit-orbit` read.
//!
//! That format describes the path as an ordinary cosine series in imaginary time. The
//! solver may use a chirped time and an envelope, so the path is re-expanded here and the
//! surface is evaluated again at the nodes of the file.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use readcon_core::iterators::ConFrameIterator;
use readcon_core::types::{ConFrame, ConFrameBuilder};
use readcon_core::writer::write_frames_to_vec;
use serde_json::{json, Value};

use crate::chirp::{cosine_coefficients, cosine_series, ChirpMap};
use crate::units::{BOHR_TO_ANGSTROM, HARTREE_TO_EV};
use crate::workflow::{
    OutputConfig, OutputFormat, PesConfig, WorkflowCommand, WorkflowConfig, WorkflowReport,
};
use crate::{dct, CbeLnKappa, ColdMap, ColdRate, Pes, SiError, AMU, KB_DEFAULT};

/// Half-period intervals of the coarsest file.
const MIN_PANELS: usize = 64;
/// Half-period intervals after which an orbit is refused.
const MAX_PANELS: usize = 4096;
/// Largest sum of dropped cosine amplitudes, in bohr. Readers accept a series that misses
/// its nodes by 1e-8 bohr.
const TAIL_BOHR: f64 = 1.0e-9;
/// The nodes are fine enough when the action of the file is this close to the solver's.
const ACTION_TARGET: f64 = 1.0e-7;
/// They are also fine enough when doubling them changes the action by less than this.
const ACTION_SETTLED: f64 = 1.0e-8;
/// An action further than this from the solver's is not the same orbit.
const ACTION_LIMIT: f64 = 1.0e-6;
/// Empty space on each side of a molecule that has no cell, in ångström.
const MARGIN_ANGSTROM: f64 = 5.0;

/// A path `x(τ) = Σ c_k basis_k(φ(2πτ/β))` with its Euclidean action.
pub(crate) struct CosineOrbit<'a> {
    /// `(k_count, d)`, row-major, in bohr.
    pub coeff: &'a [f64],
    pub k_count: usize,
    pub map: ChirpMap,
    /// Action minus `β` times the saddle energy, in `ħ`.
    pub action: f64,
    /// Mass-weighted residual of the solver, in `hartree^{1/2}`.
    pub residual: f64,
}

impl<'a> CosineOrbit<'a> {
    pub fn from_cold(rate: &'a ColdRate) -> Result<Self, SiError> {
        Ok(Self {
            coeff: &rate.coeff,
            k_count: rate.k_count,
            map: ChirpMap::from_parts(
                rate.map == ColdMap::Plain,
                rate.theta_star,
                rate.sigma,
                rate.amplitude_mode,
                rate.amplitude,
            )?,
            action: rate.action,
            residual: rate.residual_norm,
        })
    }

    pub fn from_uniform(rate: &'a CbeLnKappa) -> Result<Self, SiError> {
        let last = rate
            .newton
            .last()
            .ok_or_else(|| SiError::runtime("the uniform orbit has no Newton step"))?;
        Ok(Self {
            coeff: &rate.coeff,
            k_count: rate.k_count,
            map: ChirpMap::plain(0.5 * PI)?,
            action: rate.action,
            residual: last.residual_norm,
        })
    }
}

/// What the file says about the atoms, beside their path.
pub(crate) struct OrbitAtoms<'a> {
    pub symbols: &'a [String],
    /// One mass per coordinate, in electron masses.
    pub masses_au: &'a [f64],
    /// One flag per coordinate that the solver does not move.
    pub fixed: &'a [bool],
    /// The saddle geometry. A `.con` file also gives the atom ids and the cell.
    pub source: Option<&'a Path>,
}

/// The frames of an orbit file, ready to write.
#[derive(Clone, Debug)]
pub struct OrbitFile {
    frames: Vec<ConFrame>,
}

/// The orbit of one rated row of a report, kept for the corpus of orbits.
#[derive(Clone, Debug)]
pub struct RowOrbit {
    /// Index of the row in [`WorkflowReport::results`].
    pub row: usize,
    /// Temperature of that row, in kelvin.
    pub temperature_k: f64,
    pub orbit: OrbitFile,
}

/// One trajectory that [`write_orbit_corpus`] appended.
#[derive(Clone, Debug, PartialEq)]
pub struct CorpusTrajectory {
    /// Identifier of the trajectory in the corpus.
    pub trajectory: u64,
    /// Temperature of its row, in kelvin.
    pub temperature_k: f64,
    /// Number of its frames.
    pub frames: u32,
}

/// The orbit on `panels + 1` evenly spaced nodes of the half period, in atomic units.
struct Nodes {
    panels: usize,
    cosines: usize,
    /// `(panels + 1, d)`.
    positions: Vec<f64>,
    energies: Vec<f64>,
    gradients: Vec<f64>,
}

/// A cosine series in imaginary time, short enough for a reader to recover from its nodes.
struct PlainSeries {
    /// `(cosines, d)`, row-major, in bohr.
    coeff: Vec<f64>,
    cosines: usize,
    panels: usize,
}

impl PlainSeries {
    /// Re-expand `orbit` on the coarsest nodes that hold its cosines twice over.
    fn of(orbit: &CosineOrbit<'_>, d: usize) -> Result<Self, SiError> {
        let mut panels = MIN_PANELS;
        while panels <= MAX_PANELS {
            let mut samples = vec![0.0; (panels + 1) * d];
            for (node, sample) in samples.chunks_exact_mut(d).enumerate() {
                let phi = orbit.map.forward(PI * node as f64 / panels as f64)?;
                let position = cosine_series(orbit.coeff, orbit.k_count, d, orbit.map, phi, 0);
                sample.copy_from_slice(&position);
            }
            let mut coeff = cosine_coefficients(&samples, panels, d, panels)?;
            let mut tail = 0.0;
            let mut cosines = panels;
            while cosines > 1 {
                let row = &coeff[(cosines - 1) * d..cosines * d];
                tail += row.iter().fold(0.0_f64, |a, c| a.max(c.abs()));
                if tail > TAIL_BOHR {
                    break;
                }
                cosines -= 1;
            }
            if 2 * cosines <= panels {
                coeff.truncate(cosines * d);
                return Ok(Self {
                    coeff,
                    cosines,
                    panels,
                });
            }
            panels *= 2;
        }
        Err(SiError::coarse(format!(
            "the orbit needs more than {} cosines in imaginary time, so it has no orbit file",
            MAX_PANELS / 2
        )))
    }

    /// `∫₀^β ½ Σ m ẋ² dτ`, which the cosines give exactly.
    fn kinetic_action(&self, masses: &[f64], beta: f64) -> f64 {
        let sum: f64 = self
            .coeff
            .chunks_exact(masses.len())
            .enumerate()
            .map(|(k, row)| {
                let squares: f64 = row.iter().zip(masses).map(|(c, m)| m * c * c).sum();
                (k * k) as f64 * squares
            })
            .sum();
        PI * PI / beta * sum
    }
}

/// Evaluate the surface on nodes that reproduce the action of the solver.
fn evaluate_nodes<P: Pes>(
    pes: &mut P,
    masses: &[f64],
    saddle_energy: f64,
    beta: f64,
    orbit: &CosineOrbit<'_>,
) -> Result<(Nodes, u64), SiError> {
    let d = masses.len();
    let series = PlainSeries::of(orbit, d)?;
    let kinetic = series.kinetic_action(masses, beta);
    let mut panels = series.panels;
    let mut evaluated = 0;
    let mut coarser: Option<(Nodes, f64)> = None;
    loop {
        let positions = dct::cc_synthesize(&series.coeff, series.cosines, d, panels)?;
        // Every even node was a node of the coarser grid.
        let is_new = |node: usize| coarser.is_none() || node % 2 == 1;
        let new: Vec<usize> = (0..=panels).filter(|&node| is_new(node)).collect();
        let points: Vec<f64> = new
            .iter()
            .flat_map(|&node| &positions[node * d..(node + 1) * d])
            .copied()
            .collect();
        let values = pes.try_evaluate(&points, new.len(), d, 1)?;
        let gradient = values.gradient.unwrap_or_default();
        if values.energy.len() != new.len()
            || gradient.len() != points.len()
            || !values.energy.iter().chain(&gradient).all(|v| v.is_finite())
        {
            return Err(SiError::runtime(
                "the surface returned no finite energy and gradient on the nodes of the orbit file",
            ));
        }
        evaluated += new.len() as u64;
        let mut energies = vec![0.0; panels + 1];
        let mut gradients = vec![0.0; (panels + 1) * d];
        if let Some((nodes, _)) = &coarser {
            for (node, energy) in nodes.energies.iter().enumerate() {
                energies[2 * node] = *energy;
                gradients[2 * node * d..(2 * node + 1) * d]
                    .copy_from_slice(&nodes.gradients[node * d..(node + 1) * d]);
            }
        }
        for (row, &node) in new.iter().enumerate() {
            energies[node] = values.energy[row];
            gradients[node * d..(node + 1) * d].copy_from_slice(&gradient[row * d..(row + 1) * d]);
        }
        let ends = 0.5 * (energies[0] + energies[panels]) - saddle_energy;
        let inner: f64 = energies[1..panels].iter().map(|e| e - saddle_energy).sum();
        let action = kinetic + beta / panels as f64 * (ends + inner);
        let settled = coarser
            .as_ref()
            .is_some_and(|(_, previous)| (action - previous).abs() <= ACTION_SETTLED);
        let nodes = Nodes {
            panels,
            cosines: series.cosines,
            positions,
            energies,
            gradients,
        };
        let distance = (action - orbit.action).abs();
        if distance <= ACTION_TARGET || settled || panels >= MAX_PANELS {
            if distance <= ACTION_LIMIT {
                return Ok((nodes, evaluated));
            }
            return Err(SiError::coarse(format!(
                "the orbit file would give the action {action:.9} and the solver has {:.9}",
                orbit.action
            )));
        }
        coarser = Some((nodes, action));
        panels *= 2;
    }
}

/// Atom ids, cell and boundary conditions of the frames.
struct Setting {
    ids: Vec<u64>,
    lengths: [f64; 3],
    angles: [f64; 3],
    metadata: BTreeMap<String, Value>,
}

impl Setting {
    /// An `.xyz` geometry has no cell. Its file gets an open box around the whole orbit.
    fn new(source: Option<&Path>, positions: &[f64]) -> Result<Self, SiError> {
        let is_con = source
            .and_then(Path::extension)
            .is_some_and(|extension| extension.eq_ignore_ascii_case("con"));
        if let Some(path) = source.filter(|_| is_con) {
            return Self::from_con(path);
        }
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for value in positions {
            low = low.min(*value);
            high = high.max(*value);
        }
        let edge = 2.0 * ((high - low) * BOHR_TO_ANGSTROM + MARGIN_ANGSTROM).ceil();
        Ok(Self {
            ids: (0..).take(positions.len()).collect(),
            lengths: [edge; 3],
            angles: [90.0; 3],
            metadata: BTreeMap::from([("pbc".to_string(), json!([false, false, false]))]),
        })
    }

    fn from_con(path: &Path) -> Result<Self, SiError> {
        let refuse = |error: String| SiError::value(format!("{}: {error}", path.display()));
        let text = fs::read_to_string(path).map_err(|error| refuse(error.to_string()))?;
        let frame = ConFrameIterator::new(&text)
            .next()
            .ok_or_else(|| refuse("no CON frame".to_string()))?
            .map_err(|error| refuse(error.to_string()))?;
        let mut metadata = BTreeMap::new();
        if let Some(vectors) = frame.header.lattice_vectors() {
            metadata.insert("lattice_vectors".to_string(), json!(vectors));
        }
        if let Some(pbc) = frame.header.pbc() {
            metadata.insert("pbc".to_string(), json!(pbc));
        }
        Ok(Self {
            ids: frame.atom_data.iter().map(|atom| atom.atom_id).collect(),
            lengths: frame.header.boxl,
            angles: frame.header.angles,
            metadata,
        })
    }
}

impl OrbitFile {
    /// Sample `orbit` at `temperature` (in kelvin, with the CODATA 2018 constant). Returns
    /// the file and the number of gradients it took.
    pub(crate) fn sample<P: Pes>(
        pes: &mut P,
        atoms: &OrbitAtoms<'_>,
        saddle_energy: f64,
        temperature: f64,
        orbit: &CosineOrbit<'_>,
    ) -> Result<(Self, u64), SiError> {
        let d = atoms.masses_au.len();
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let (nodes, evaluated) = evaluate_nodes(pes, atoms.masses_au, saddle_energy, beta, orbit)?;
        let setting = Setting::new(atoms.source, &nodes.positions)?;
        let record = json!({
            "version": 1,
            "status": "converged",
            "nodes": nodes.panels + 1,
            "cosines": nodes.cosines,
            "basis": "cosine",
            "coefficient_unit": "angstrom",
            "reference_energy_eV": saddle_energy * HARTREE_TO_EV,
            "action_over_hbar": orbit.action,
            "residual": {
                "value": orbit.residual,
                "norm": "largest mass-weighted component in the cosine basis of the solver",
                "unit": "hartree**0.5",
            },
            "fluctuation_nodes": null,
            "producer": concat!("spectral-instanton ", env!("CARGO_PKG_VERSION")),
        });
        let refuse = |error: String| SiError::value(format!("orbit file: {error}"));
        let force_unit = HARTREE_TO_EV / BOHR_TO_ANGSTROM;
        let mut frames = Vec::with_capacity(nodes.panels + 1);
        for node in 0..=nodes.panels {
            let mut metadata = setting.metadata.clone();
            metadata.insert("temperature_K".to_string(), json!(temperature));
            metadata.insert(
                "tau_over_beta".to_string(),
                json!(0.5 * node as f64 / nodes.panels as f64),
            );
            if node == 0 {
                metadata.insert("spectral_orbit".to_string(), record.clone());
            }
            let mut builder = ConFrameBuilder::new(setting.lengths, setting.angles);
            builder.metadata(metadata);
            builder
                .set_units(json!({"length": "angstrom", "energy": "eV", "mass": "amu"}))
                .map_err(|error| refuse(error.to_string()))?;
            builder.set_energy(nodes.energies[node] * HARTREE_TO_EV);
            builder.set_frame_index(node as u64);
            let positions = nodes.positions[node * d..(node + 1) * d].chunks_exact(3);
            let gradients = nodes.gradients[node * d..(node + 1) * d].chunks_exact(3);
            for (atom, (x, g)) in positions.zip(gradients).enumerate() {
                builder
                    .add_atom(
                        &atoms.symbols[atom],
                        x[0] * BOHR_TO_ANGSTROM,
                        x[1] * BOHR_TO_ANGSTROM,
                        x[2] * BOHR_TO_ANGSTROM,
                        [0, 1, 2].map(|axis| atoms.fixed[3 * atom + axis]),
                        setting.ids[atom],
                        atoms.masses_au[3 * atom] / AMU,
                    )
                    .with_force([-g[0] * force_unit, -g[1] * force_unit, -g[2] * force_unit]);
            }
            frames.push(builder.build().map_err(|error| refuse(error.to_string()))?);
        }
        Ok((Self { frames }, evaluated))
    }

    /// The nodes, from `τ = 0` to `β/2`.
    pub fn frames(&self) -> &[ConFrame] {
        &self.frames
    }

    /// Write the trajectory with every number at full precision.
    pub fn write(&self, path: &Path) -> Result<(), SiError> {
        let refuse = |error: String| SiError::runtime(format!("write {}: {error}", path.display()));
        let bytes = write_frames_to_vec(&self.frames).map_err(|error| refuse(error.to_string()))?;
        fs::write(path, bytes).map_err(|error| refuse(error.to_string()))
    }
}

impl WorkflowConfig {
    /// The orbit file that `command` writes. Only `orbit` writes one.
    pub fn orbit_file(&self, command: WorkflowCommand) -> Option<&Path> {
        self.output
            .as_ref()
            .filter(|_| command == WorkflowCommand::Orbit)
            .and_then(|output| output.orbit_file.as_deref())
    }

    /// The corpus that the orbits of a run are appended to.
    pub fn orbit_corpus(&self) -> Option<&Path> {
        self.output
            .as_ref()
            .and_then(|output| output.orbit_corpus.as_deref())
    }

    fn output_mut(&mut self) -> &mut OutputConfig {
        self.output.get_or_insert(OutputConfig {
            format: OutputFormat::Json,
            path: None,
            orbit_file: None,
            orbit_corpus: None,
        })
    }

    /// Replace `[output].orbit_file`.
    pub fn set_orbit_file(&mut self, path: PathBuf) {
        self.output_mut().orbit_file = Some(path);
    }

    /// Replace `[output].orbit_corpus`.
    pub fn set_orbit_corpus(&mut self, path: PathBuf) {
        self.output_mut().orbit_corpus = Some(path);
    }
}

/// Refuse, before the solve, a request for an orbit file or a corpus of orbits that this
/// system or this build cannot write.
pub(crate) fn check_request(
    config: &WorkflowConfig,
    command: WorkflowCommand,
) -> Result<(), SiError> {
    let toy = matches!(config.pes, PesConfig::Eckart { .. } | PesConfig::Proton);
    if let Some(path) = config.orbit_file(command) {
        if toy {
            return Err(SiError::value(
                "an orbit file holds atoms, and the analytic toy systems have none",
            ));
        }
        if path == Path::new("-") {
            return Err(SiError::value(
                "the orbit file needs a path; standard output carries the report",
            ));
        }
    }
    if let Some(path) = config.orbit_corpus() {
        if cfg!(not(feature = "orbit-corpus")) {
            return Err(SiError::value(
                "this build writes no corpus of orbits; build it with the orbit-corpus feature",
            ));
        }
        if toy {
            return Err(SiError::value(
                "a corpus of orbits holds atoms, and the analytic toy systems have none",
            ));
        }
        if path == Path::new("-") {
            return Err(SiError::value(
                "the corpus of orbits needs a directory; standard output carries the report",
            ));
        }
    }
    Ok(())
}

/// CON stores one mass per element symbol.
pub(crate) fn check_masses(atoms: &OrbitAtoms<'_>) -> Result<(), SiError> {
    let mut masses: BTreeMap<&str, f64> = BTreeMap::new();
    for (symbol, mass) in atoms.symbols.iter().zip(atoms.masses_au.chunks_exact(3)) {
        let first = *masses.entry(symbol).or_insert(mass[0]);
        if (first - mass[0]).abs() > ConFrameBuilder::TYPE_MASS_ABS_TOL * AMU {
            return Err(SiError::value(format!(
                "an orbit file stores one mass per element symbol, and {symbol} has two: {} and {} Da. Give an isotope its own symbol, such as D",
                first / AMU,
                mass[0] / AMU
            )));
        }
    }
    Ok(())
}

/// Write the orbit file that `config` asks for. A run with no rate writes none.
pub fn write_orbit_file(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    report: &WorkflowReport,
) -> Result<(), SiError> {
    let Some(path) = config.orbit_file(command) else {
        return Ok(());
    };
    if report.results.iter().all(|row| row.refusal.is_some()) {
        return Ok(());
    }
    report
        .orbit_file
        .as_ref()
        .ok_or_else(|| {
            SiError::runtime(format!(
                "{} was not written: this route gives a rate and keeps no orbit",
                path.display()
            ))
        })?
        .write(path)
}

#[cfg(feature = "orbit-corpus")]
fn corpus_error(path: &Path, error: readcon_db::Error) -> SiError {
    SiError::runtime(format!("corpus of orbits {}: {error}", path.display()))
}

/// Open the corpus at `path`, or create it.
#[cfg(feature = "orbit-corpus")]
pub(crate) fn open_corpus(path: &Path) -> Result<readcon_db::ConCorpus, SiError> {
    readcon_db::ConCorpus::open(path).map_err(|error| corpus_error(path, error))
}

/// Append each orbit to the corpus at `path` as one trajectory, numbered after the last
/// trajectory there. `orbits` gives the temperature in kelvin, the orbit and the report
/// of each.
#[cfg(feature = "orbit-corpus")]
fn append_orbits(
    path: &Path,
    source: &str,
    orbits: &[(f64, &OrbitFile, Value)],
) -> Result<Vec<CorpusTrajectory>, SiError> {
    let failed = |error| corpus_error(path, error);
    let corpus = open_corpus(path)?;
    let last = || {
        let keys = corpus.list_frame_keys().map_err(failed)?;
        Ok::<_, SiError>(keys.iter().map(|key| key.traj_id).max().unwrap_or(0))
    };
    let mut trajectory = last()?;
    let mut written = Vec::with_capacity(orbits.len());
    for (temperature_k, orbit, report) in orbits {
        trajectory += 1;
        let frames = loop {
            match corpus.append_trajectory_frames(trajectory, orbit.frames(), source) {
                // Another run can append between the look at the corpus and this one.
                Err(readcon_db::Error::TrajExists(..)) => trajectory = last()?.max(trajectory) + 1,
                appended => break appended.map_err(failed)?,
            }
        };
        corpus
            .set_trajectory_metadata(trajectory, json!({ "spectral_rate_report": report }))
            .map_err(failed)?;
        written.push(CorpusTrajectory {
            trajectory,
            temperature_k: *temperature_k,
            frames,
        });
    }
    corpus.close();
    Ok(written)
}

/// Append the orbits of `report` to the corpus that `config` names.
///
/// Each rated row whose orbit the run kept becomes one trajectory, numbered after the
/// last trajectory of the corpus. The metadata of the trajectory is the object
/// `{"spectral_rate_report": ...}` with a copy of the report that has this row alone in
/// `results`. A row whose rate comes from the uniform formula alone has no orbit. A
/// configuration that names no corpus appends nothing, and neither does a run with no rate.
#[cfg(feature = "orbit-corpus")]
pub fn write_orbit_corpus(
    config: &WorkflowConfig,
    report: &WorkflowReport,
) -> Result<Vec<CorpusTrajectory>, SiError> {
    let Some(path) = config.orbit_corpus() else {
        return Ok(Vec::new());
    };
    if report.results.iter().all(|row| row.refusal.is_some()) {
        return Ok(Vec::new());
    }
    if report.orbits.is_empty() {
        return Err(SiError::runtime(format!(
            "{} got no orbit: no rate of this run keeps one",
            path.display()
        )));
    }
    let whole = serde_json::to_value(report)
        .map_err(|error| SiError::runtime(format!("the report as JSON: {error}")))?;
    let source = format!(
        "spectral-instanton {} {}",
        env!("CARGO_PKG_VERSION"),
        whole["command"].as_str().unwrap_or("run")
    );
    let mut orbits = Vec::with_capacity(report.orbits.len());
    for kept in &report.orbits {
        let row = report
            .results
            .get(kept.row)
            .filter(|row| row.temperature_k == kept.temperature_k)
            .ok_or_else(|| {
                SiError::runtime(format!(
                    "the orbit at {} K has no row in the report",
                    kept.temperature_k
                ))
            })?;
        let mut one = whole.clone();
        one["results"] = Value::Array(vec![whole["results"][kept.row].clone()]);
        orbits.push((row.temperature_k, &kept.orbit, one));
    }
    append_orbits(path, &source, &orbits)
}

/// A build without the `orbit-corpus` feature appends nothing: [`check_request`] refuses
/// the request before the run.
#[cfg(not(feature = "orbit-corpus"))]
pub fn write_orbit_corpus(
    _config: &WorkflowConfig,
    _report: &WorkflowReport,
) -> Result<Vec<CorpusTrajectory>, SiError> {
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AmplitudeMode, PesDeriv};

    const BETA: f64 = 900.0;
    const SADDLE: f64 = 0.02;
    const WIDTH: f64 = 0.004;

    /// `V = Σ ½ k x² + a exp(-((x - 0.7)/w)²)` on three atoms. The bump is narrow, so it needs
    /// more nodes than the path does.
    struct Springs {
        bump: f64,
    }

    impl Pes for Springs {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, _: u8) -> PesDeriv {
            let (k, w) = (1.0e-3, WIDTH);
            let bump = |v: f64| self.bump * (-((v - 0.7) / w).powi(2)).exp();
            let energy = xs
                .chunks_exact(d)
                .map(|x| x.iter().map(|v| 0.5 * k * v * v + bump(*v)).sum::<f64>());
            PesDeriv {
                energy: energy.take(n).collect(),
                gradient: Some(
                    xs.iter()
                        .map(|v| k * v - 2.0 * (v - 0.7) / (w * w) * bump(*v))
                        .collect(),
                ),
                hessian: None,
            }
        }
    }

    fn masses() -> Vec<f64> {
        [1.0, 12.0, 1.0].iter().flat_map(|m| [m * AMU; 3]).collect()
    }

    fn series(modes: usize) -> Vec<f64> {
        (0..modes * 9)
            .map(|i| (0.7 * i as f64).sin() * 0.3_f64.powi((i / 9) as i32))
            .collect()
    }

    /// The action of an ordinary cosine series on the harmonic springs, in closed form.
    fn harmonic_action(coeff: &[f64]) -> f64 {
        let mut action = -BETA * SADDLE;
        for (k, row) in coeff.chunks_exact(9).enumerate() {
            for (c, m) in row.iter().zip(masses()) {
                let mean = if k == 0 { 1.0 } else { 0.5 };
                action += BETA * 0.5e-3 * mean * c * c;
                action += PI * PI / BETA * m * (k * k) as f64 * c * c;
            }
        }
        action
    }

    fn sample(
        coeff: &[f64],
        map: ChirpMap,
        action: f64,
        bump: f64,
    ) -> Result<(OrbitFile, u64), SiError> {
        let symbols = ["H", "C", "H"].map(String::from);
        OrbitFile::sample(
            &mut Springs { bump },
            &OrbitAtoms {
                symbols: &symbols,
                masses_au: &masses(),
                fixed: &[false; 9],
                source: None,
            },
            SADDLE,
            1.0 / (KB_DEFAULT * BETA),
            &CosineOrbit {
                coeff,
                k_count: coeff.len() / 9,
                map,
                action,
                residual: 1.0e-12,
            },
        )
    }

    fn record(file: &OrbitFile) -> Value {
        file.frames()[0]
            .header
            .metadata
            .get("spectral_orbit")
            .unwrap()
            .clone()
    }

    #[cfg(feature = "orbit-corpus")]
    #[test]
    fn a_corpus_takes_each_orbit_as_a_trajectory_with_its_report() {
        use readcon_db::{ConCorpus, FrameKey};

        let orbit = |modes: usize| {
            let coeff = series(modes);
            let map = ChirpMap::plain(1.0).unwrap();
            sample(&coeff, map, harmonic_action(&coeff), 0.0).unwrap().0
        };
        let (warm, cold) = (orbit(4), orbit(6));
        let report = |kelvin: f64| json!({ "results": [{ "temperature_k": kelvin }] });
        let rows = [(300.0, &warm, report(300.0)), (250.0, &cold, report(250.0))];
        let directory = std::env::temp_dir().join(format!("orbit-corpus-{}", std::process::id()));
        let first = append_orbits(&directory, "test", &rows).unwrap();
        let second = append_orbits(&directory, "test", &rows[1..]).unwrap();
        assert_eq!(
            first.iter().map(|t| t.trajectory).collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(second[0].trajectory, 3);
        assert_eq!(second[0].temperature_k, 250.0);

        // The numbers 4 and 5 are taken, and no frame says so.
        let corpus = ConCorpus::open(&directory).unwrap();
        for taken in [4, 5] {
            corpus.append_trajectory_frames(taken, &[], "test").unwrap();
        }
        corpus.close();
        let third = append_orbits(&directory, "test", &rows).unwrap();
        assert_eq!(
            third.iter().map(|t| t.trajectory).collect::<Vec<_>>(),
            [6, 7]
        );

        let corpus = ConCorpus::open_readonly(&directory).unwrap();
        for (written, (kelvin, orbit, report)) in first.iter().zip(&rows) {
            assert_eq!(written.temperature_k, *kelvin);
            assert_eq!(written.frames as usize, orbit.frames().len());
            let metadata = corpus
                .trajectory_metadata(written.trajectory)
                .unwrap()
                .unwrap();
            assert_eq!(metadata["spectral_rate_report"], *report);
            let text = corpus
                .get_frame_text(FrameKey {
                    traj_id: written.trajectory,
                    frame_idx: 0,
                })
                .unwrap();
            let stored = ConFrameIterator::new(&text).next().unwrap().unwrap();
            let kept = stored.header.metadata.get("spectral_orbit").unwrap();
            assert_eq!(kept["cosines"], record(orbit)["cosines"]);
            assert_eq!(kept["nodes"], record(orbit)["nodes"]);
        }
        corpus.close();
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn the_file_holds_the_path_the_forces_and_the_units() {
        let coeff = series(6);
        let action = harmonic_action(&coeff);
        let map = ChirpMap::plain(1.0).unwrap();
        let (file, evaluated) = sample(&coeff, map, action, 0.0).unwrap();
        assert_eq!(file.frames().len(), 65);
        assert_eq!(evaluated, 65);
        assert_eq!(record(&file)["cosines"], 6);

        let directory = std::env::temp_dir().join(format!("orbit-file-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join("orbit.con");
        file.write(&path).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        fs::remove_dir_all(&directory).unwrap();
        let frames: Vec<ConFrame> = ConFrameIterator::new(&text).map(Result::unwrap).collect();
        assert_eq!(frames.len(), 65);
        for (node, frame) in frames.iter().enumerate() {
            let header = &frame.header;
            let number = |key: &str| header.metadata.get(key).unwrap().as_f64().unwrap();
            assert_eq!(number("tau_over_beta"), node as f64 / 128.0);
            assert!((KB_DEFAULT * number("temperature_K") * BETA - 1.0).abs() < 1.0e-14);
            assert_eq!(header.pbc(), Some([false; 3]));
            let theta = PI * node as f64 / 64.0;
            for (row, atom) in frame.atom_data.iter().enumerate() {
                let id = atom.atom_id as usize;
                assert_eq!(&*atom.symbol, ["H", "C", "H"][id]);
                assert!((frame.masses.get_f64(row) - [1.0, 12.0, 1.0][id]).abs() < 1.0e-12);
                for axis in 0..3 {
                    let x: f64 = (0..6)
                        .map(|k| coeff[9 * k + 3 * id + axis] * (k as f64 * theta).cos())
                        .sum();
                    let found = frame.positions.as_f64_row(row)[axis];
                    assert!((found - x * BOHR_TO_ANGSTROM).abs() < 1.0e-12);
                    let force = -1.0e-3 * x * HARTREE_TO_EV / BOHR_TO_ANGSTROM;
                    assert!((atom.force().unwrap()[axis] - force).abs() < 1.0e-12);
                }
            }
        }
    }

    #[test]
    fn a_chirped_series_becomes_an_ordinary_one() {
        let coeff = series(6);
        let action = harmonic_action(&coeff);
        let plain = ChirpMap::plain(1.0).unwrap();
        let chirp = ChirpMap::new(1.1, 0.6)
            .unwrap()
            .with_amplitude(AmplitudeMode::Envelope, 0.2)
            .unwrap();
        let grid = crate::chirp::ChirpGrid::new(chirp, BETA, 256).unwrap();
        // `reproject` keeps the mode count, so expand on many modes.
        let mut padded = coeff.clone();
        padded.resize(100 * 9, 0.0);
        let chirped = crate::chirp::reproject(&padded, 100, 9, &plain, &grid).unwrap();
        let (file, _) = sample(&chirped, chirp, action, 0.0).unwrap();
        let (expected, _) = sample(&coeff, plain, action, 0.0).unwrap();
        assert_eq!(record(&file)["cosines"], record(&expected)["cosines"]);
        for (a, b) in file.frames().iter().zip(expected.frames()) {
            for row in 0..3 {
                for axis in 0..3 {
                    let gap = a.positions.as_f64_row(row)[axis] - b.positions.as_f64_row(row)[axis];
                    assert!(gap.abs() < 1.0e-8, "{gap:e}");
                }
            }
        }
    }

    #[test]
    fn a_narrow_feature_of_the_surface_gets_more_nodes() {
        let coeff = series(6);
        let bump = 1.0e-3;
        let theta: Vec<f64> = (0..=2048).map(|t| PI * t as f64 / 2048.0).collect();
        let path = crate::spectral::cosine_at(&coeff, 6, 9, &theta);
        let extra: f64 = (0..=2048)
            .map(|t| {
                let weight = if t % 2048 == 0 { 0.5 } else { 1.0 };
                let row = &path[9 * t..9 * (t + 1)];
                weight
                    * row
                        .iter()
                        .map(|v| (-((v - 0.7) / WIDTH).powi(2)).exp())
                        .sum::<f64>()
            })
            .sum();
        let action = harmonic_action(&coeff) + BETA * bump * extra / 2048.0;
        let map = ChirpMap::plain(1.0).unwrap();
        let (file, evaluated) = sample(&coeff, map, action, bump).unwrap();
        let nodes = file.frames().len();
        assert!(nodes > 65, "{nodes}");
        assert_eq!(evaluated, nodes as u64);
        // The nodes of the coarser grids keep their own energies.
        let refined = crate::spectral::cosine_at(&coeff, 6, 9, &[PI * 3.0 / (nodes - 1) as f64]);
        let expected = Springs { bump }.evaluate(&refined, 1, 9, 1).energy[0] * HARTREE_TO_EV;
        assert!((file.frames()[3].header.energy().unwrap() - expected).abs() < 1.0e-12);
        let half = crate::spectral::cosine_at(&coeff, 6, 9, &[PI / 2.0]);
        let expected = Springs { bump }.evaluate(&half, 1, 9, 1).energy[0] * HARTREE_TO_EV;
        let middle = &file.frames()[(nodes - 1) / 2];
        assert!((middle.header.energy().unwrap() - expected).abs() < 1.0e-12);
    }

    #[test]
    fn an_orbit_with_another_action_is_refused() {
        let coeff = series(6);
        let action = harmonic_action(&coeff);
        let map = ChirpMap::plain(1.0).unwrap();
        let error = sample(&coeff, map, action + 1.0e-4, 0.0).unwrap_err();
        assert!(error.to_string().contains("the solver has"), "{error}");
    }

    #[test]
    fn a_con_geometry_gives_ids_and_cell() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/malonaldehyde_saddle.con");
        let setting = Setting::new(Some(&path), &[]).unwrap();
        assert_eq!(setting.ids, (0..9).collect::<Vec<u64>>());
        assert_eq!(setting.lengths, [100.0; 3]);
        assert!(setting.metadata.is_empty());
    }

    #[test]
    fn one_symbol_with_two_masses_is_refused() {
        let masses = [1.0, 2.0].map(|m| [m * AMU; 3]).concat();
        let check = |symbols: [&str; 2]| {
            check_masses(&OrbitAtoms {
                symbols: &symbols.map(String::from),
                masses_au: &masses,
                fixed: &[false; 6],
                source: None,
            })
        };
        assert!(check(["H", "D"]).is_ok());
        let error = check(["H", "H"]).unwrap_err();
        assert!(error.to_string().contains("H has two"), "{error}");
    }
}
