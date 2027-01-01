//! Shared pieces of the CPMD hosts: eOn .con frames, units, rgpot's CPMD
//! potential through gpridge's engine ABI, and a Slurm array oracle that
//! spreads one batch of geometries over the cluster.
#![allow(dead_code)]
use std::ffi::{c_char, c_int, c_long, c_void, CStr};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};
use std::{error::Error, fmt};

use libloading::Library;
use minimage::Cell;
use readcon_core::error::ParseError;
use readcon_core::helpers::symbol_to_atomic_number;
use readcon_core::iterators::ConFrameIterator;
use readcon_core::storage_dtype::ElementKind;
use readcon_core::types::{ConFrame, ConFrameBuilder};
use readcon_core::writer::{write_frames_to_vec, WriteError};
use spectral_instanton::{box_cell, con_box, SiError};

pub const BOHR_PER_ANGSTROM: f64 = spectral_instanton::units::ANGSTROM_TO_BOHR;
pub const HARTREE_PER_EV: f64 = spectral_instanton::units::EV_TO_HARTREE;
// Pending rgpot #190/#192: DALTON_IN_ELECTRON_MASSES and ATOMIC_UNIT_OF_TIME_S are not exported by rgpot 4.1.1.
pub const AMU_TO_AU: f64 = 1822.8885;
pub const AU_TIME_S: f64 = 2.4188843265857e-17;
const ORACLE_ATTEMPTS: usize = 3;

#[derive(Debug)]
pub enum ConError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Parse(ParseError),
    NoFrame {
        path: PathBuf,
    },
    UnsupportedPositionStorage {
        kind: ElementKind,
    },
    PartialFixedMask {
        atom: usize,
        mask: [bool; 3],
    },
    MissingComponentMass {
        symbol: String,
    },
    MissingAtom {
        symbol: &'static str,
    },
    MissingNitrogen,
    Cell(minimage::Error),
    CellVectors(SiError),
}

impl fmt::Display for ConError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Parse(source) => write!(f, "CON parse: {source}"),
            Self::NoFrame { path } => write!(f, "{}: no CON frame", path.display()),
            Self::UnsupportedPositionStorage { kind } => {
                write!(
                    f,
                    "CPMD requires float64 positions, found {}",
                    kind.as_str()
                )
            }
            Self::PartialFixedMask { atom, mask } => {
                write!(f, "atom {atom} has unsupported partial fixed mask {mask:?}")
            }
            Self::MissingComponentMass { symbol } => {
                write!(f, "component {symbol} has no atom mass")
            }
            Self::MissingAtom { symbol } => write!(f, "reaction coordinate requires {symbol}"),
            Self::MissingNitrogen => write!(f, "reaction coordinate requires nitrogen"),
            Self::Cell(source) => write!(f, "invalid CON cell: {source}"),
            Self::CellVectors(source) => write!(f, "{source}"),
        }
    }
}

impl Error for ConError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Parse(source) => Some(source),
            Self::Cell(source) => Some(source),
            _ => None,
        }
    }
}

impl From<ParseError> for ConError {
    fn from(source: ParseError) -> Self {
        Self::Parse(source)
    }
}

impl From<minimage::Error> for ConError {
    fn from(source: minimage::Error) -> Self {
        Self::Cell(source)
    }
}

pub fn atomic_number(symbol: &str) -> c_int {
    symbol_to_atomic_number(symbol) as c_int
}

/// One eOn .con frame.
#[derive(Clone)]
pub struct Con {
    pub box_a: [f64; 3],
    pub angles_deg: [f64; 3],
    pub symbols: Vec<String>,
    pub positions_a: Vec<f64>,
    pub fixed: Vec<[bool; 3]>,
    pub masses_amu: Vec<f64>,
}

impl Con {
    pub fn mobile_atoms(&self) -> Result<Vec<usize>, ConError> {
        let mut mobile = Vec::new();
        for (atom, &mask) in self.fixed.iter().enumerate() {
            match mask {
                [false, false, false] => mobile.push(atom),
                [true, true, true] => {}
                _ => return Err(ConError::PartialFixedMask { atom, mask }),
            }
        }
        Ok(mobile)
    }
}

fn frame_to_con(frame: ConFrame) -> Result<Con, ConError> {
    let kind = frame.positions.kind();
    if kind != ElementKind::Float64 {
        return Err(ConError::UnsupportedPositionStorage { kind });
    }
    let mut positions_a = Vec::with_capacity(3 * frame.atom_data.len());
    for atom in 0..frame.positions.nrows() {
        positions_a.extend_from_slice(&frame.positions.as_f64_row(atom));
    }
    let symbols = frame
        .atom_data
        .iter()
        .map(|atom| atom.symbol.to_string())
        .collect();
    let fixed = frame.atom_data.iter().map(|atom| atom.fixed()).collect();
    let masses_amu = (0..frame.atom_data.len())
        .map(|atom| frame.masses.get_f64(atom))
        .collect();
    let (box_a, angles_deg) = con_box(&frame.header).map_err(ConError::CellVectors)?;
    box_cell(box_a, angles_deg).map_err(ConError::CellVectors)?;
    Ok(Con {
        box_a,
        angles_deg,
        symbols,
        positions_a,
        fixed,
        masses_amu,
    })
}

fn parse_con_frames(text: &str) -> Result<Vec<Con>, ConError> {
    ConFrameIterator::new(text)
        .map(|parsed| frame_to_con(parsed?))
        .collect()
}

pub fn read_con(path: &Path) -> Result<Con, ConError> {
    let text = fs::read_to_string(path).map_err(|source| ConError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut frames = ConFrameIterator::new(&text);
    match frames.next() {
        Some(frame) => frame_to_con(frame?),
        None => Err(ConError::NoFrame {
            path: path.to_path_buf(),
        }),
    }
}

/// Every frame of a multi-frame .con file, such as an eOn band.
pub fn read_con_frames(path: &Path) -> Result<Vec<Con>, ConError> {
    let text = fs::read_to_string(path).map_err(|source| ConError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_con_frames(&text)
}

/// One frame in the order `ConFrameWriter` emits.
///
/// Component order is first-seen order of symbol and mass. Atom ids stay the
/// indices of `con`. A later parse groups by that order and keeps the ids,
/// masses, and per-axis masks. Isotopes of one symbol are types of their own. A
/// mass of zero next to another mass of that symbol is
/// `ParseError::MassMismatch`.
fn con_frame(con: &Con, header: &str) -> Result<ConFrame, ConError> {
    let mut builder = ConFrameBuilder::new(con.box_a, con.angles_deg);
    builder.prebox_header(header);
    for (index, symbol) in con.symbols.iter().enumerate() {
        builder.add_atom(
            symbol,
            con.positions_a[3 * index],
            con.positions_a[3 * index + 1],
            con.positions_a[3 * index + 2],
            con.fixed[index],
            index as u64,
            con.masses_amu[index],
        );
    }
    Ok(builder.build()?)
}

pub fn write_con(path: &Path, con: &Con, header: &str) -> Result<(), ConError> {
    let frame = con_frame(con, header)?;
    let bytes = match write_frames_to_vec(std::slice::from_ref(&frame)) {
        Ok(bytes) => bytes,
        Err(WriteError::Format(source)) => return Err(ConError::Parse(source)),
        Err(WriteError::Io(source)) => {
            return Err(ConError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    fs::write(path, bytes).map_err(|source| ConError::Io {
        path: path.to_path_buf(),
        source,
    })
}

pub fn load_f64(path: &Path) -> Vec<f64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    bytes
        .chunks(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub fn save_f64(path: &Path, v: &[f64]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(v.len() * 8);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    fs::write(path, bytes)
}

/// x = d(N-H) - d(O-H) with the minimum image, N the nitrogen nearest to H.
pub fn reaction_coordinate(f: &Con) -> Result<f64, ConError> {
    let cell = Cell::from_con_box(f.box_a, f.angles_deg)?;
    let h = f
        .symbols
        .iter()
        .position(|s| s == "H")
        .ok_or(ConError::MissingAtom { symbol: "hydrogen" })?;
    let o = f
        .symbols
        .iter()
        .position(|s| s == "O")
        .ok_or(ConError::MissingAtom { symbol: "oxygen" })?;
    let dist = |a: usize, b: usize| -> f64 {
        let p = [
            f.positions_a[3 * b],
            f.positions_a[3 * b + 1],
            f.positions_a[3 * b + 2],
        ];
        let q = [
            f.positions_a[3 * a],
            f.positions_a[3 * a + 1],
            f.positions_a[3 * a + 2],
        ];
        cell.dist2_euclidean(p, q).sqrt()
    };
    let mut best = f64::INFINITY;
    for (i, s) in f.symbols.iter().enumerate() {
        if s == "N" {
            best = best.min(dist(i, h));
        }
    }
    if !best.is_finite() {
        return Err(ConError::MissingNitrogen);
    }
    Ok(best - dist(o, h))
}

type EngineCreate = unsafe extern "C" fn(*const c_void, usize, *mut c_char, usize) -> *mut c_void;
type EngineDestroy = unsafe extern "C" fn(*mut c_void);
type EngineForce = unsafe extern "C" fn(
    *mut c_void,
    c_long,
    *const f64,
    *const c_int,
    *mut f64,
    *mut f64,
    *mut f64,
    *const f64,
    *const c_void,
    *mut c_void,
) -> c_int;

/// rgpot's CPMD potential through gpridge's engine ABI. Full frames in
/// Angstrom in, energy in eV and forces in eV/Angstrom out.
pub struct CpmdEngine {
    _lib: Library,
    pot: *mut c_void,
    destroy: EngineDestroy,
    force: EngineForce,
    pub calls: u64,
}

impl CpmdEngine {
    pub fn open(engine: &Path, params: &Path) -> Self {
        let lib = unsafe { Library::new(engine) }
            .unwrap_or_else(|e| panic!("engine {}: {e}", engine.display()));
        let create: EngineCreate = unsafe {
            *lib.get::<EngineCreate>(b"rgpot_engine_create\0")
                .expect("rgpot_engine_create")
        };
        let destroy: EngineDestroy = unsafe {
            *lib.get::<EngineDestroy>(b"rgpot_engine_destroy\0")
                .expect("rgpot_engine_destroy")
        };
        let force: EngineForce = unsafe {
            *lib.get::<EngineForce>(b"rgpot_engine_force\0")
                .expect("rgpot_engine_force")
        };
        let blob = fs::read(params).unwrap_or_else(|e| panic!("params {}: {e}", params.display()));
        let mut err = vec![0 as c_char; 1024];
        let pot = unsafe {
            create(
                blob.as_ptr() as *const c_void,
                blob.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if pot.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            panic!("rgpot_engine_create: {msg}");
        }
        Self {
            _lib: lib,
            pot,
            destroy,
            force,
            calls: 0,
        }
    }

    /// Energy (eV) and forces (eV/Angstrom, 3N) of one full frame. A cell that
    /// is none is refused before the engine is called.
    pub fn force(&mut self, frame: &Con) -> Result<(f64, Vec<f64>), ConError> {
        let n = frame.symbols.len();
        let atomic_nrs: Vec<c_int> = frame.symbols.iter().map(|s| atomic_number(s)).collect();
        let box9 = box_cell(frame.box_a, frame.angles_deg).map_err(ConError::CellVectors)?;
        let mut forces = vec![0.0; 3 * n];
        let mut energy = 0.0;
        let rc = unsafe {
            (self.force)(
                self.pot,
                n as c_long,
                frame.positions_a.as_ptr(),
                atomic_nrs.as_ptr(),
                forces.as_mut_ptr(),
                &mut energy,
                std::ptr::null_mut(),
                box9.as_ptr(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            panic!(
                "rgpot_engine_force returned {rc} on call {}",
                self.calls + 1
            );
        }
        self.calls += 1;
        Ok((energy, forces))
    }
}

impl Drop for CpmdEngine {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.pot) };
    }
}

/// A result file of si-cpmd-point: energy in eV, then one force row per atom in eV/Angstrom.
pub fn write_point_result(path: &Path, energy_ev: f64, forces: &[f64]) {
    let mut s = format!("{energy_ev:.12}\n");
    for row in forces.chunks(3) {
        s.push_str(&format!("{:.12} {:.12} {:.12}\n", row[0], row[1], row[2]));
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, s).unwrap_or_else(|e| panic!("write {}: {e}", tmp.display()));
    fs::rename(&tmp, path).unwrap_or_else(|e| panic!("rename {}: {e}", path.display()));
}

pub fn read_point_result(path: &Path, n_atoms: usize) -> Option<(f64, Vec<f64>)> {
    let text = fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    let energy: f64 = lines.next()?.trim().parse().ok()?;
    let mut forces = Vec::with_capacity(3 * n_atoms);
    for l in lines {
        for v in l.split_whitespace() {
            forces.push(v.parse().ok()?);
        }
    }
    if forces.len() != 3 * n_atoms {
        return None;
    }
    Some((energy, forces))
}

/// Where a batch of full frames is evaluated.
pub enum Oracle {
    /// In this process; every MPI rank runs the host and the engine call is the collective.
    InProcess(CpmdEngine),
    /// One Slurm array job per batch; each task runs si-cpmd-point on one frame.
    Slurm(SlurmBatch),
    #[cfg(test)]
    Test { calls: u64 },
    /// Force on the first coordinate is `-p³` in eV/Å. The central difference
    /// of that cubic is `3p² + h²` and therefore changes with the step.
    #[cfg(test)]
    Cubic { calls: u64 },
}

#[derive(Debug, PartialEq, Eq)]
pub enum OracleError {
    Frame(String),
    MissingResults { batch: u64, tasks: Vec<usize> },
}

impl fmt::Display for OracleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Frame(error) => write!(f, "{error}"),
            Self::MissingResults { batch, tasks } => {
                write!(
                    f,
                    "batch {batch} has no result after {ORACLE_ATTEMPTS} attempts for tasks {tasks:?}"
                )
            }
        }
    }
}

impl Error for OracleError {}

fn complete_oracle_results(
    batch: u64,
    results: Vec<Option<(f64, Vec<f64>)>>,
) -> Result<Vec<(f64, Vec<f64>)>, OracleError> {
    let tasks: Vec<usize> = results
        .iter()
        .enumerate()
        .filter_map(|(index, result)| result.is_none().then_some(index))
        .collect();
    if !tasks.is_empty() {
        return Err(OracleError::MissingResults { batch, tasks });
    }
    Ok(results.into_iter().flatten().collect())
}

/// Slurm array oracle. `template` is the body of the task script with the
/// placeholders @FRAME@ and @RESULT@ replaced per task; the host adds the
/// SBATCH header from `header`.
pub struct SlurmBatch {
    pub header: String,
    pub template: String,
    pub root: PathBuf,
    pub throttle: usize,
    /// Largest array submitted at once; the account's submit limit counts
    /// every array task as a job, so a batch is cut into sequential arrays.
    pub max_array: usize,
    /// Geometries one array task evaluates in sequence in one CPMD process.
    /// Above one, each SCF starts from the orbitals of the task's previous
    /// point (rgpot keeps one cpmdc session per engine); a batch is cut into
    /// contiguous runs, so neighbouring geometries (a Hessian stencil, the
    /// nodes of an orbit) share a task.
    pub points_per_task: usize,
    pub batches: u64,
    pub tasks: u64,
    pub log: Option<fs::File>,
}

impl SlurmBatch {
    pub fn evaluate(&mut self, frames: &[Con]) -> Result<Vec<(f64, Vec<f64>)>, OracleError> {
        let n = frames.len();
        self.batches += 1;
        let dir = self.root.join(format!("batch-{:05}", self.batches));
        fs::create_dir_all(&dir).expect("batch dir");
        for (i, f) in frames.iter().enumerate() {
            if let Err(error) = write_con(
                &dir.join(format!("geom-{i}.con")),
                f,
                &format!("batch {} task {i}", self.batches),
            ) {
                eprintln!("CON error: {error}");
                std::process::exit(2);
            }
        }
        let t0 = Instant::now();
        let n_atoms = frames[0].symbols.len();
        let per = self.points_per_task.max(1);
        let mut results: Vec<Option<(f64, Vec<f64>)>> = vec![None; n];
        let mut missing: Vec<usize> = (0..n).collect();
        let chunk = self.max_array.max(1);
        for attempt in 0..ORACLE_ATTEMPTS {
            // The missing geometries in contiguous runs of `per`; each run is
            // one array task. Array indices restart at zero in every chunk and
            // each task reads its geometries from a list file, so a batch of
            // any size stays under the cluster's MaxArraySize.
            let groups: Vec<Vec<usize>> = missing.chunks(per).map(|g| g.to_vec()).collect();
            for (c, chunk_groups) in groups.chunks(chunk).enumerate() {
                for (t, g) in chunk_groups.iter().enumerate() {
                    let lines: String = g
                        .iter()
                        .map(|i| {
                            format!(
                                "{} {}\n",
                                dir.join(format!("geom-{i}.con")).display(),
                                dir.join(format!("result-{i}.txt")).display()
                            )
                        })
                        .collect();
                    fs::write(dir.join(format!("list-a{attempt}-c{c}-t{t}.list")), lines)
                        .expect("write task list");
                }
                let frame_ph = format!(
                    "{}/list-a{attempt}-c{c}-t${{SLURM_ARRAY_TASK_ID}}.list",
                    dir.display()
                );
                let body = self
                    .template
                    .replace("@FRAME@", &frame_ph)
                    .replace("@RESULT@", "-");
                let chunk_script = format!(
                    "#!/usr/bin/env bash\n{}\n#SBATCH --output={}/task-a{attempt}-c{c}-%a.out\n#SBATCH --array=0-{}%{}\nset -uo pipefail\n{}\n",
                    self.header,
                    dir.display(),
                    chunk_groups.len() - 1,
                    self.throttle.max(1),
                    body
                );
                let script_path = dir.join(format!("tasks-a{attempt}-c{c}.sbatch"));
                fs::write(&script_path, &chunk_script).expect("write sbatch");
                // A refused submission (the account's submit limit, shared
                // with other hosts) is retried every minute, for up to a day.
                let mut out;
                let mut waited = 0u64;
                loop {
                    out = Command::new("sbatch")
                        .arg("--wait")
                        .arg("--parsable")
                        .arg(&script_path)
                        .output()
                        .expect("sbatch");
                    let job = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    if !job.is_empty() || waited >= 86_400 {
                        break;
                    }
                    let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                    // Only the account's submit limit clears by waiting; any
                    // other refusal is a malformed script and is reported.
                    if !err.contains("AssocMaxSubmitJobLimit") && !err.contains("QOSMaxSubmitJob") {
                        eprintln!(
                            "sbatch refused chunk {c} of batch {}: {err}; not retrying",
                            self.batches
                        );
                        break;
                    }
                    if waited == 0 {
                        eprintln!(
                            "sbatch refused chunk {c} of batch {}: {err}; retrying every minute",
                            self.batches
                        );
                    }
                    std::thread::sleep(Duration::from_secs(60));
                    waited += 60;
                }
                let job = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if waited > 0 && !job.is_empty() {
                    eprintln!(
                        "chunk {c} of batch {} accepted after {waited} s",
                        self.batches
                    );
                }
                if let Some(f) = &mut self.log {
                    let _ = writeln!(
                        f,
                        "{{\"batch\":{},\"job\":\"{job}\",\"tasks\":{n},\"points_per_task\":{per},\"chunk\":{c},\"chunk_tasks\":{},\"attempt\":{attempt},\"wall_s\":{:.1},\"rc\":{}}}",
                        self.batches,
                        chunk_groups.len(),
                        t0.elapsed().as_secs_f64(),
                        out.status.code().unwrap_or(-1)
                    );
                }
            }
            missing.clear();
            for i in 0..n {
                if results[i].is_none() {
                    match read_point_result(&dir.join(format!("result-{i}.txt")), n_atoms) {
                        Some(r) => results[i] = Some(r),
                        None => missing.push(i),
                    }
                }
            }
            if let Some(f) = &mut self.log {
                let _ = writeln!(
                    f,
                    "{{\"batch\":{},\"tasks\":{n},\"missing\":{},\"attempt\":{attempt},\"wall_s\":{:.1}}}",
                    self.batches,
                    missing.len(),
                    t0.elapsed().as_secs_f64()
                );
            }
            if missing.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_secs(5));
        }
        self.tasks += n as u64;
        complete_oracle_results(self.batches, results)
    }
}

impl Oracle {
    pub fn evaluate(&mut self, frames: &[Con]) -> Result<Vec<(f64, Vec<f64>)>, OracleError> {
        match self {
            Oracle::InProcess(e) => frames
                .iter()
                .map(|f| e.force(f))
                .collect::<Result<_, _>>()
                .map_err(|error| OracleError::Frame(error.to_string())),
            Oracle::Slurm(s) => s.evaluate(frames),
            #[cfg(test)]
            Oracle::Test { calls } => {
                *calls += frames.len() as u64;
                Ok(frames
                    .iter()
                    .map(|frame| (frame.positions_a[0], vec![0.0; frame.positions_a.len()]))
                    .collect())
            }
            #[cfg(test)]
            Oracle::Cubic { calls } => {
                *calls += frames.len() as u64;
                Ok(frames
                    .iter()
                    .map(|frame| {
                        let position = frame.positions_a[0];
                        let mut forces = vec![0.0; frame.positions_a.len()];
                        forces[0] = -position * position * position;
                        (0.25 * position * position * position * position, forces)
                    })
                    .collect())
            }
        }
    }

    pub fn calls(&self) -> u64 {
        match self {
            Oracle::InProcess(e) => e.calls,
            Oracle::Slurm(s) => s.tasks,
            #[cfg(test)]
            Oracle::Test { calls } => *calls,
            #[cfg(test)]
            Oracle::Cubic { calls } => *calls,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const SPEC1: &str = "frame\nfree text\n10 11 12\n90 90 90\n0 0\n0 0\n2\n1 2\n14.0067 1.007825\nN\nCoordinates of Component 1\n1 2 3 1 0\nH\nCoordinates of Component 2\n9 2 3 0 1\n2 2 3 0 2\n";
    const PARTIAL_V2: &str = "frame\n{\"con_spec_version\":2}\n10 11 12\n90 90 90\n0 0\n0 0\n1\n1\n1.007825\nH\nCoordinates of Component 1\n1 2 3 1 0\n";
    const FLOAT32_V3: &str = "frame\n{\"con_spec_version\":3,\"units\":{\"length\":\"angstrom\",\"energy\":\"eV\"},\"storage_dtypes\":{\"positions\":\"float32\"}}\n10 11 12\n90 90 90\n0 0\n0 0\n1\n1\n1.007825\nH\nCoordinates of Component 1\n1 2 3 0 0\n";

    fn reaction_frame(
        angles_deg: [f64; 3],
        nitrogen: [f64; 3],
        oxygen: [f64; 3],
        hydrogen: [f64; 3],
    ) -> Con {
        Con {
            box_a: [10.0, 10.0, 10.0],
            angles_deg,
            symbols: vec!["N".into(), "O".into(), "H".into()],
            positions_a: [nitrogen, oxygen, hydrogen].into_iter().flatten().collect(),
            fixed: vec![[false; 3]; 3],
            masses_amu: vec![14.0067, 15.9999, 1.007825],
        }
    }

    #[test]
    fn spec1_reader_preserves_component_order_coordinates_and_constraints() -> Result<(), ConError>
    {
        let con = parse_con_frames(SPEC1)?.remove(0);
        assert_eq!(con.box_a, [10.0, 11.0, 12.0]);
        assert_eq!(con.symbols, ["N", "H", "H"]);
        assert_eq!(
            con.positions_a,
            [1.0, 2.0, 3.0, 9.0, 2.0, 3.0, 2.0, 2.0, 3.0]
        );
        assert_eq!(con.fixed, [[true; 3], [false; 3], [false; 3]]);
        assert_eq!(con.masses_amu, [14.0067, 1.007825, 1.007825]);
        Ok(())
    }

    #[test]
    fn canonical_reader_preserves_partial_fixed_axes() -> Result<(), ConError> {
        let con = parse_con_frames(PARTIAL_V2)?.remove(0);
        assert_eq!(con.box_a, [10.0, 11.0, 12.0]);
        assert_eq!(con.angles_deg, [90.0; 3]);
        assert_eq!(con.fixed, [[true, false, false]]);
        assert!(matches!(
            con.mobile_atoms(),
            Err(ConError::PartialFixedMask {
                atom: 0,
                mask: [true, false, false]
            })
        ));
        Ok(())
    }

    #[test]
    fn float32_positions_are_a_typed_refusal() {
        assert!(matches!(
            parse_con_frames(FLOAT32_V3),
            Err(ConError::UnsupportedPositionStorage {
                kind: ElementKind::Float32
            })
        ));
    }

    #[test]
    fn canonical_reader_keeps_every_frame() -> Result<(), ConError> {
        let text = format!("{SPEC1}{SPEC1}");
        let frames = parse_con_frames(&text)?;
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].positions_a, frames[1].positions_a);
        Ok(())
    }

    #[test]
    fn reaction_coordinate_wraps_across_multiple_images() -> Result<(), ConError> {
        let con = reaction_frame([90.0; 3], [25.0, 0.0, 0.0], [35.0, 0.0, 0.0], [0.0; 3]);
        let value = reaction_coordinate(&con)?;
        assert!(value.abs() <= f64::EPSILON, "{value}");
        Ok(())
    }

    #[test]
    fn reaction_coordinate_honours_triclinic_angles() -> Result<(), ConError> {
        let con = reaction_frame(
            [90.0, 90.0, 60.0],
            [5.0, 75.0_f64.sqrt(), 0.0],
            [3.0, 0.0, 0.0],
            [0.0; 3],
        );
        let value = reaction_coordinate(&con)?;
        assert!((value + 3.0).abs() <= 32.0 * f64::EPSILON, "{value}");
        Ok(())
    }

    #[test]
    fn a_cell_that_is_none_is_refused_where_the_file_is_read() {
        for (cell, named) in [
            ("10 11 12\n90 90 200", "10, 11, 12 and angles 90, 90, 200"),
            ("10 11 12\n60 60 120", "10, 11, 12 and angles 60, 60, 120"),
            ("10 -11 12\n90 90 90", "10, -11, 12 and angles 90, 90, 90"),
        ] {
            let text = SPEC1.replace("10 11 12\n90 90 90", cell);
            let Err(error) = parse_con_frames(&text) else {
                panic!("{cell:?} was read");
            };
            assert!(error.to_string().contains(named), "{error}");
        }
        // An axis of length zero does not repeat.
        let open = SPEC1.replace("10 11 12", "10 11 0");
        assert!(parse_con_frames(&open).is_ok());
    }

    #[test]
    fn missing_reaction_atom_is_a_typed_refusal() {
        let mut con = reaction_frame([90.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0; 3]);
        con.symbols[2] = "C".into();
        assert!(matches!(
            reaction_coordinate(&con),
            Err(ConError::MissingAtom { symbol: "hydrogen" })
        ));
    }

    const BATCH_FRAME: &str = include_str!("goldens/golden-batch.con");
    const GROUPED_FRAME: &str = include_str!("goldens/golden-grouped.con");
    const SADDLE_FRAME: &str = include_str!("goldens/golden-saddle.con");
    const LEGACY_FRAME: &str = include_str!("goldens/golden-legacy-v1.con");

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("si-con-{name}-{}", std::process::id()));
            match fs::create_dir_all(&path) {
                Ok(()) => Self(path),
                Err(err) => panic!("scratch {}: {err}", path.display()),
            }
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct PathEnv {
        old: String,
    }

    impl PathEnv {
        fn prepend(bin: &Path, atoms: &str) -> Self {
            let old = match std::env::var("PATH") {
                Ok(path) => path,
                Err(err) => panic!("PATH: {err}"),
            };
            unsafe {
                std::env::set_var("PATH", format!("{}:{old}", bin.display()));
                std::env::set_var("SI_STUB_NATOMS", atoms);
            }
            Self { old }
        }
    }

    impl Drop for PathEnv {
        fn drop(&mut self) {
            unsafe {
                std::env::set_var("PATH", &self.old);
                std::env::remove_var("SI_STUB_NATOMS");
            }
        }
    }

    fn read_text(path: &Path) -> Result<String, ConError> {
        fs::read_to_string(path).map_err(|source| ConError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    fn interleaved() -> Con {
        Con {
            box_a: [18.123456789012345, 20.0, 0.000000123456789],
            angles_deg: [90.0; 3],
            symbols: vec!["H".into(), "N".into(), "H".into(), "O".into(), "Si".into()],
            positions_a: vec![
                0.1,
                -0.0,
                1e-12,
                9.8,
                1.007825,
                14.0067,
                1.2345678901234567,
                -std::f64::consts::PI,
                12.0,
                1e-8,
                90.0,
                28.0855,
                7.5,
                8.5,
                9.5,
            ],
            fixed: vec![[true; 3], [false; 3], [false; 3], [true; 3], [false; 3]],
            masses_amu: vec![1.007825, 14.0067, 1.007825, 15.9999, 28.0855],
        }
    }

    fn grouped() -> Con {
        Con {
            box_a: [10.0, 11.0, 12.0],
            angles_deg: [90.0; 3],
            symbols: vec!["N".into(), "O".into(), "H".into()],
            positions_a: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            fixed: vec![[true; 3], [false; 3], [false; 3]],
            masses_amu: vec![14.0067, 15.9999, 1.007825],
        }
    }

    fn component_order(con: &Con) -> Vec<String> {
        let mut order = Vec::new();
        for symbol in &con.symbols {
            if !order.iter().any(|seen| seen == symbol) {
                order.push(symbol.clone());
            }
        }
        order
    }

    fn first_frame(text: &str) -> ConFrame {
        let mut frames = ConFrameIterator::new(text);
        let frame = match frames.next() {
            Some(Ok(frame)) => frame,
            Some(Err(err)) => panic!("parse: {err}"),
            None => panic!("no frame"),
        };
        match frames.next() {
            None => frame,
            Some(Ok(_)) => panic!("extra frame"),
            Some(Err(err)) => panic!("parse: {err}"),
        }
    }

    fn assert_same_bits(left: &[f64], right: &[f64]) {
        assert_eq!(left.len(), right.len());
        for (index, (got, expect)) in left.iter().zip(right).enumerate() {
            assert_eq!(
                got.to_bits(),
                expect.to_bits(),
                "value {index}: {got} {expect}"
            );
        }
    }

    fn assert_written_frame(text: &str, con: &Con) {
        let frame = first_frame(text);
        let order = component_order(con);
        let mut symbols = Vec::new();
        let mut positions = Vec::new();
        let mut masks = Vec::new();
        let mut ids = Vec::new();
        let mut masses = Vec::new();
        let mut counts = Vec::new();
        for symbol in &order {
            let mut count = 0usize;
            for (index, got) in con.symbols.iter().enumerate() {
                if got == symbol {
                    symbols.push(got.clone());
                    positions.extend_from_slice(&con.positions_a[3 * index..3 * index + 3]);
                    masks.push(con.fixed[index]);
                    ids.push(index as u64);
                    masses.push(con.masses_amu[index]);
                    count += 1;
                }
            }
            counts.push(count);
        }
        assert_eq!(frame.header.natms_per_type, counts);
        assert_same_bits(&frame.header.masses_per_type, &{
            let mut type_masses = Vec::new();
            for symbol in &order {
                let index = match con.symbols.iter().position(|got| got == symbol) {
                    Some(index) => index,
                    None => panic!("missing {symbol}"),
                };
                type_masses.push(con.masses_amu[index]);
            }
            type_masses
        });
        assert_same_bits(&frame.header.boxl, &con.box_a);
        assert_same_bits(&frame.header.angles, &con.angles_deg);
        let got_symbols: Vec<String> = frame
            .atom_data
            .iter()
            .map(|atom| atom.symbol.to_string())
            .collect();
        assert_eq!(got_symbols, symbols);
        let mut got_positions = Vec::new();
        for row in 0..frame.positions.nrows() {
            got_positions.extend_from_slice(&frame.positions.as_f64_row(row));
        }
        assert_same_bits(&got_positions, &positions);
        let got_masks: Vec<[bool; 3]> = frame.atom_data.iter().map(|atom| atom.fixed()).collect();
        assert_eq!(got_masks, masks);
        let got_ids: Vec<u64> = frame.atom_data.iter().map(|atom| atom.atom_id).collect();
        assert_eq!(got_ids, ids);
        let got_masses: Vec<f64> = (0..frame.atom_data.len())
            .map(|atom| frame.masses.get_f64(atom))
            .collect();
        assert_same_bits(&got_masses, &masses);
    }

    fn assert_rewrite(text: &str) {
        let frame = first_frame(text);
        let again = match write_frames_to_vec(std::slice::from_ref(&frame)) {
            Ok(bytes) => bytes,
            Err(err) => panic!("rewrite: {err}"),
        };
        assert_eq!(again, text.as_bytes());
    }

    fn assert_host_match(got: &Con, expect: &Con) {
        assert_eq!(got.symbols, expect.symbols);
        assert_eq!(got.fixed, expect.fixed);
        assert_same_bits(&got.box_a, &expect.box_a);
        assert_same_bits(&got.angles_deg, &expect.angles_deg);
        assert_same_bits(&got.positions_a, &expect.positions_a);
        assert_same_bits(&got.masses_amu, &expect.masses_amu);
    }

    fn grouped_from(con: &Con) -> Con {
        let order = component_order(con);
        let mut symbols = Vec::new();
        let mut positions_a = Vec::new();
        let mut fixed = Vec::new();
        let mut masses_amu = Vec::new();
        for symbol in &order {
            for (index, got) in con.symbols.iter().enumerate() {
                if got == symbol {
                    symbols.push(got.clone());
                    positions_a.extend_from_slice(&con.positions_a[3 * index..3 * index + 3]);
                    fixed.push(con.fixed[index]);
                    masses_amu.push(con.masses_amu[index]);
                }
            }
        }
        Con {
            box_a: con.box_a,
            angles_deg: con.angles_deg,
            symbols,
            positions_a,
            fixed,
            masses_amu,
        }
    }

    #[test]
    fn canonical_writer_matches_job_frame_goldens() -> Result<(), ConError> {
        let dir = Scratch::new("golden");
        let batch = dir.0.join("batch.con");
        write_con(&batch, &interleaved(), "batch 1 task 0")?;
        let batch_text = read_text(&batch)?;
        assert_eq!(batch_text, BATCH_FRAME);
        assert_written_frame(&batch_text, &interleaved());
        assert_rewrite(&batch_text);

        let grouped_path = dir.0.join("grouped.con");
        write_con(&grouped_path, &grouped(), "batch 2 task 4")?;
        let grouped_text = read_text(&grouped_path)?;
        assert_eq!(grouped_text, GROUPED_FRAME);
        assert_written_frame(&grouped_text, &grouped());
        assert_rewrite(&grouped_text);

        let saddle = dir.0.join("saddle_refined.con");
        write_con(
            &saddle,
            &interleaved(),
            "refined saddle E=-123.4567890123 Ha",
        )?;
        let saddle_text = read_text(&saddle)?;
        assert_eq!(saddle_text, SADDLE_FRAME);
        assert_written_frame(&saddle_text, &interleaved());
        assert_rewrite(&saddle_text);
        Ok(())
    }

    /// `SlurmBatch::evaluate` writes the geometries, and `read_con` is what
    /// `si-cpmd-point` uses on those files and on an old `{:.17}` batch.
    #[test]
    fn slurm_batch_and_legacy_directories_parse_through_read_con() -> Result<(), ConError> {
        let dir = Scratch::new("slurm");
        let bin = dir.0.join("bin");
        fs::create_dir_all(&bin).map_err(|source| ConError::Io {
            path: bin.clone(),
            source,
        })?;
        let stub = bin.join("sbatch");
        fs::write(
            &stub,
            "#!/bin/sh\nscript=\nfor arg in \"$@\"; do script=$arg; done\ndir=$(dirname \"$script\")\nn=${SI_STUB_NATOMS:?}\nfor list in \"$dir\"/list-*.list; do\n  while read -r _geom result; do\n    {\n      printf '0.000000000000\\n'\n      i=0\n      while [ \"$i\" -lt \"$n\" ]; do\n        printf '0.000000000000 0.000000000000 0.000000000000\\n'\n        i=$((i + 1))\n      done\n    } > \"$result\"\n  done < \"$list\"\ndone\nprintf '42\\n'\n",
        )
        .map_err(|source| ConError::Io {
            path: stub.clone(),
            source,
        })?;
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).map_err(|source| {
            ConError::Io {
                path: stub.clone(),
                source,
            }
        })?;
        let _path = PathEnv::prepend(&bin, "5");
        let mut batch = SlurmBatch {
            header: "#SBATCH --job-name=con-writer".into(),
            template: "true\n".into(),
            root: dir.0.clone(),
            throttle: 1,
            max_array: 4,
            points_per_task: 1,
            batches: 0,
            tasks: 0,
            log: None,
        };
        let frames = [interleaved(), interleaved()];
        let results = batch.evaluate(&frames).expect("complete stub oracle batch");
        assert_eq!(results.len(), frames.len());
        assert_eq!(batch.tasks, frames.len() as u64);
        let grouped = grouped_from(&interleaved());
        for index in 0..frames.len() {
            let geom = dir.0.join("batch-00001").join(format!("geom-{index}.con"));
            let text = read_text(&geom)?;
            assert_written_frame(&text, &frames[index]);
            assert_rewrite(&text);
            assert_host_match(&read_con(&geom)?, &grouped);
        }
        let old = dir.0.join("old-batch");
        fs::create_dir_all(&old).map_err(|source| ConError::Io {
            path: old.clone(),
            source,
        })?;
        let legacy_path = old.join("geom-0.con");
        fs::write(&legacy_path, LEGACY_FRAME).map_err(|source| ConError::Io {
            path: legacy_path.clone(),
            source,
        })?;
        assert_written_frame(LEGACY_FRAME, &interleaved());
        assert_host_match(&read_con(&legacy_path)?, &grouped);
        Ok(())
    }

    #[test]
    fn missing_oracle_frames_are_a_typed_error() {
        let error = complete_oracle_results(17, vec![Some((1.0, vec![2.0])), None, None])
            .expect_err("partial oracle batch must fail");
        assert_eq!(
            error,
            OracleError::MissingResults {
                batch: 17,
                tasks: vec![1, 2],
            }
        );
    }

    #[test]
    fn partial_mask_and_triclinic_angles_round_trip() -> Result<(), ConError> {
        let dir = Scratch::new("axes");
        let partial = Con {
            box_a: [10.0, 11.0, 12.0],
            angles_deg: [90.0; 3],
            symbols: vec!["H".into()],
            positions_a: vec![1.0, 2.0, 3.0],
            fixed: vec![[true, false, false]],
            masses_amu: vec![1.007825],
        };
        let partial_path = dir.0.join("partial.con");
        write_con(&partial_path, &partial, "partial mask")?;
        let partial_text = read_text(&partial_path)?;
        assert_written_frame(&partial_text, &partial);
        assert_rewrite(&partial_text);
        assert_host_match(&read_con(&partial_path)?, &partial);

        let triclinic = Con {
            box_a: [10.0, 10.0, 10.0],
            angles_deg: [90.0, 90.0, 60.0],
            symbols: vec!["N".into(), "O".into(), "H".into()],
            positions_a: vec![5.0, 75.0_f64.sqrt(), 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            fixed: vec![[false; 3]; 3],
            masses_amu: vec![14.0067, 15.9999, 1.007825],
        };
        let tri_path = dir.0.join("triclinic.con");
        write_con(&tri_path, &triclinic, "triclinic")?;
        let tri_text = read_text(&tri_path)?;
        assert_written_frame(&tri_text, &triclinic);
        assert_rewrite(&tri_text);
        assert_host_match(&read_con(&tri_path)?, &triclinic);
        Ok(())
    }

    #[test]
    fn isotopes_keep_their_masses_and_a_missing_mass_is_a_typed_refusal() -> Result<(), ConError> {
        let mut con = grouped();
        con.symbols.push("H".into());
        con.positions_a.extend_from_slice(&[0.0, 0.0, 0.0]);
        con.fixed.push([false; 3]);
        con.masses_amu.push(2.0);
        let dir = Scratch::new("isotopes");
        let path = dir.0.join("isotopes.con");
        write_con(&path, &con, "masses")?;
        assert_host_match(&read_con(&path)?, &con);
        *con.masses_amu.last_mut().unwrap() = 0.0;
        assert!(matches!(
            write_con(&path, &con, "masses"),
            Err(ConError::Parse(ParseError::MassMismatch { .. }))
        ));
        Ok(())
    }
}
