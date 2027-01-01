//! Energies, gradients and Hessians of ORCA calculations.
//!
//! Every result is kept in a file named after the geometry, so an interrupted
//! ladder goes on where it stopped.

use std::collections::HashSet;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use spectral_instanton::units::ANGSTROM_TO_BOHR;
use spectral_instanton::{Pes, PesDeriv, SiError, SurfaceCalls};

use crate::output::write_atomic;

/// Method of all calculations.
pub const METHOD: &str = "B3LYP def2-TZVPPD TightSCF";
/// Largest difference in bohr between two descriptions of the same geometry.
pub const SAME_GEOMETRY: f64 = 1e-4;
/// Electron masses in a dalton.
const DALTON: f64 = 1_822.888_486_209;

/// Result of one calculation in atomic units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrcaPoint {
    pub energy: f64,
    pub gradient: Vec<f64>,
    /// Row-major, empty when it was not calculated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hessian: Vec<f64>,
}

impl OrcaPoint {
    /// Whether this is a complete result of `task` for `n` coordinates.
    fn answers(&self, task: Task, n: usize) -> bool {
        let entries = match task {
            Task::Gradient => 0,
            Task::Hessian => n * n,
        };
        self.gradient.len() == n
            && self.hessian.len() == entries
            && self.energy.is_finite()
            && self
                .gradient
                .iter()
                .chain(&self.hessian)
                .all(|v| v.is_finite())
    }
}

/// Kind of calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    /// Energy and gradient.
    Gradient,
    /// Energy, gradient and Hessian.
    Hessian,
}

/// What the calculations of one kind may use.
#[derive(Debug, Clone, Copy)]
pub struct Resources {
    /// Processes of one calculation.
    pub processes: usize,
    /// Megabytes of one process.
    pub memory: usize,
    /// Calculations at the same time.
    pub concurrent: usize,
}

/// The program and its directories.
#[derive(Debug)]
pub struct Orca {
    pub program: PathBuf,
    /// Directories of the calculations. A directory stays when its calculation
    /// failed or its result could not be kept.
    pub scratch: PathBuf,
    /// Results by geometry.
    pub cache: PathBuf,
    pub gradient: Resources,
    pub hessian: Resources,
}

impl Orca {
    fn resources(&self, task: Task) -> Resources {
        match task {
            Task::Gradient => self.gradient,
            Task::Hessian => self.hessian,
        }
    }

    /// Runs an input to its normal end.
    fn run(&self, input: &Path) -> Result<(), SiError> {
        let output = input.with_extension("out");
        let ended = Command::new(&self.program)
            .arg(input)
            .current_dir(input.parent().unwrap_or(&self.scratch))
            .stdout(File::create(&output).map_err(|error| failure(&output, error))?)
            .output()
            .map_err(|error| failure(&self.program, error))?;
        if !ended.status.success() {
            return Err(SiError::runtime(format!(
                "{} ended with {}: {}",
                output.display(),
                ended.status,
                String::from_utf8_lossy(&ended.stderr).trim()
            )));
        }
        read_output(&output, |_| Some(()))
    }
}

/// Points of one surface in the order in which they were asked for.
#[derive(Debug, Default)]
struct Record {
    names: HashSet<String>,
    points: Vec<(Vec<f64>, OrcaPoint)>,
}

/// One spin state of a molecule.
#[derive(Debug, Clone)]
pub struct OrcaSurface {
    orca: Arc<Orca>,
    /// Name of the state in the cache.
    name: String,
    elements: Vec<String>,
    multiplicity: u32,
    /// Added to the energies of ORCA.
    shift: f64,
    /// Orbitals that start the self-consistent field.
    orbitals: Option<PathBuf>,
    record: Arc<Mutex<Record>>,
}

impl OrcaSurface {
    /// The surface of `anchor`, which is its first point.
    pub fn new(
        orca: &Arc<Orca>,
        name: String,
        multiplicity: u32,
        shift: f64,
        anchor: &Anchor,
    ) -> Self {
        let surface = Self {
            orca: Arc::clone(orca),
            name,
            elements: anchor.elements.clone(),
            multiplicity,
            shift,
            orbitals: anchor.orbitals.clone(),
            record: Arc::default(),
        };
        surface.remember(Task::Hessian, &anchor.coordinates, &anchor.point);
        surface
    }

    fn record(&self) -> MutexGuard<'_, Record> {
        self.record.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Distinct points so far, oldest first.
    pub fn points(&self) -> Vec<(Vec<f64>, OrcaPoint)> {
        self.record().points.clone()
    }

    /// Number of these points without and with a Hessian.
    pub fn calls(&self) -> SurfaceCalls {
        let record = self.record();
        let hessians = record
            .points
            .iter()
            .filter(|(_, point)| !point.hessian.is_empty())
            .count();
        SurfaceCalls {
            gradients: record.points.len() - hessians,
            hessians,
        }
    }

    /// First line of the input. It is a part of the name of the result.
    fn method(&self, task: Task) -> String {
        let reference = if self.multiplicity == 1 { "RKS" } else { "UKS" };
        let task = match task {
            Task::Gradient => "EnGrad",
            Task::Hessian => "EnGrad Freq",
        };
        format!("! {reference} {METHOD} {task}")
    }

    /// Name of the result at a geometry, which counts to `1e-10` bohr.
    fn result_name(&self, task: Task, x: &[f64]) -> String {
        let (mut first, mut second) = (0xcbf2_9ce4_8422_2325_u64, 0x0100_0000_01b3_u64);
        let mut mix = |bytes: &[u8]| {
            for &byte in bytes {
                first = (first ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                second = second.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(byte);
            }
        };
        let charge = 0_i32;
        mix(self.method(task).as_bytes());
        mix(&charge.to_le_bytes());
        mix(&self.multiplicity.to_le_bytes());
        for value in x {
            mix(&((value * 1e10).round() as i64).to_le_bytes());
        }
        let kind = match task {
            Task::Gradient => "",
            Task::Hessian => "freq_",
        };
        format!("{kind}{}_{first:016x}{second:016x}", self.name)
    }

    fn input(&self, task: Task, x: &[f64]) -> String {
        let resources = self.orca.resources(task);
        let mut text = self.method(task) + "\n";
        if self.orbitals.is_some() {
            text += "! MORead\n%moinp \"seed.gbw\"\n";
        }
        text += &format!(
            "%pal nprocs {} end\n%maxcore {}\n* xyz 0 {}\n",
            resources.processes, resources.memory, self.multiplicity
        );
        for (element, r) in self.elements.iter().zip(x.chunks_exact(3)) {
            text += &format!("{element:<3}");
            for value in r {
                text += &format!(" {:18.12}", value / ANGSTROM_TO_BOHR);
            }
            text += "\n";
        }
        text + "*\n"
    }

    /// Runs ORCA in a new directory, which comes back with the result.
    fn calculate(&self, task: Task, x: &[f64]) -> Result<(OrcaPoint, PathBuf), SiError> {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
        let run = format!("{}_{}_{serial}", self.name, std::process::id());
        let directory = self.orca.scratch.join(run);
        fs::create_dir_all(&directory).map_err(|error| failure(&directory, error))?;
        if let Some(orbitals) = &self.orbitals {
            fs::copy(orbitals, directory.join("seed.gbw"))
                .map_err(|error| failure(orbitals, error))?;
        }
        let stem = match task {
            Task::Gradient => "gradient",
            Task::Hessian => "hessian",
        };
        let input = directory.join(format!("{stem}.inp"));
        fs::write(&input, self.input(task, x)).map_err(|error| failure(&input, error))?;
        self.orca.run(&input)?;

        let result = directory.join(format!("{stem}.engrad"));
        let EnGrad {
            energy,
            gradient,
            coordinates,
        } = read(&result, parse_engrad)?;
        let mut hessian = Vec::new();
        let mut geometries = vec![coordinates];
        if task == Task::Hessian {
            let file = read(&directory.join(format!("{stem}.hess")), parse_hess)?;
            hessian = file.hessian;
            geometries.push(file.coordinates);
        }
        let point = OrcaPoint {
            energy,
            gradient,
            hessian,
        };
        // A Hessian file has its origin at the centre of mass.
        let same = geometries
            .iter()
            .all(|found| gap_after_translation(found, x) < SAME_GEOMETRY);
        if !same || !point.answers(task, x.len()) {
            return Err(SiError::runtime(format!(
                "{} is not a result for the geometry of its input",
                result.display()
            )));
        }
        Ok((point, directory))
    }

    /// Result from the cache, or from ORCA when it is not there.
    fn result(&self, task: Task, x: &[f64]) -> Result<OrcaPoint, SiError> {
        let file = self.orca.cache.join(self.result_name(task, x) + ".json");
        let kept = fs::read(&file)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<OrcaPoint>(&bytes).ok())
            .filter(|point| point.answers(task, x.len()));
        if let Some(point) = kept {
            return Ok(point);
        }
        let (point, directory) = self.calculate(task, x)?;
        let bytes = serde_json::to_vec(&point).map_err(|error| failure(&file, error))?;
        write_atomic(&file, &bytes).map_err(|error| failure(&file, error))?;
        fs::remove_dir_all(&directory).map_err(|error| failure(&directory, error))?;
        Ok(point)
    }

    /// Records a result and gives it the zero of energy of this surface.
    fn remember(&self, task: Task, x: &[f64], point: &OrcaPoint) -> OrcaPoint {
        let point = OrcaPoint {
            energy: point.energy + self.shift,
            ..point.clone()
        };
        let mut record = self.record();
        if record.names.insert(self.result_name(task, x)) {
            record.points.push((x.to_vec(), point.clone()));
        }
        point
    }
}

/// Results of a batch, which may have points of several surfaces.
///
/// The points of a surface are recorded in the order of the batch and not in the
/// order in which the calculations end, because a fit depends on the order of
/// its data.
pub fn evaluate(batch: &[(&OrcaSurface, &[f64])], task: Task) -> Result<Vec<OrcaPoint>, SiError> {
    let Some((first, _)) = batch.first() else {
        return Ok(Vec::new());
    };
    let threads = first.orca.resources(task).concurrent.clamp(1, batch.len());
    let results: Vec<OrcaPoint> = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| SiError::runtime(format!("threads for ORCA: {error}")))?
        .install(|| {
            batch
                .par_iter()
                .with_max_len(1)
                .map(|(surface, x)| surface.result(task, x))
                .collect::<Result<_, _>>()
        })?;
    Ok(batch
        .iter()
        .zip(&results)
        .map(|((surface, x), point)| surface.remember(task, x, point))
        .collect())
}

impl Pes for OrcaSurface {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.try_evaluate(xs, n_geom, n_dof, deriv)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        if deriv >= 2 {
            return Err(SiError::runtime(
                "a solver asked ORCA for Hessians, which are calculated only at chosen points",
            ));
        }
        let batch: Vec<_> = xs
            .chunks_exact(n_dof)
            .take(n_geom)
            .map(|x| (&*self, x))
            .collect();
        let points = evaluate(&batch, Task::Gradient)?;
        Ok(PesDeriv {
            energy: points.iter().map(|point| point.energy).collect(),
            gradient: (deriv >= 1).then(|| {
                points
                    .into_iter()
                    .flat_map(|point| point.gradient)
                    .collect()
            }),
            hessian: None,
        })
    }

    fn spatial_dimension(&self) -> Option<usize> {
        Some(3)
    }
}

/// A minimum, or one state at a crossing point.
#[derive(Debug, Clone)]
pub struct Anchor {
    pub elements: Vec<String>,
    /// Mass of every coordinate in electron masses.
    pub masses: Vec<f64>,
    pub coordinates: Vec<f64>,
    pub point: OrcaPoint,
    pub orbitals: Option<PathBuf>,
}

impl Anchor {
    /// Reads the files `stem.*` of a frequency calculation from the first
    /// directory that has its Hessian.
    pub fn load(directories: &[PathBuf], stem: &str) -> Result<Self, SiError> {
        let path = find(directories, &format!("{stem}.hess"))?;
        let HessFile {
            elements,
            masses,
            coordinates,
            hessian,
        } = read(&path, parse_hess)?;
        let gradient_file = path.with_extension("engrad");
        let file = read(&gradient_file, parse_engrad)?;
        let gap = gap_after_translation(&file.coordinates, &coordinates);
        if gap >= SAME_GEOMETRY {
            return Err(SiError::value(format!(
                "{} and {} differ by {gap:.1e} bohr",
                gradient_file.display(),
                path.display()
            )));
        }
        let point = OrcaPoint {
            energy: file.energy,
            gradient: file.gradient,
            hessian,
        };
        if !point.answers(Task::Hessian, coordinates.len()) {
            return Err(SiError::value(format!(
                "{} is not complete",
                path.display()
            )));
        }
        Ok(Self {
            elements,
            masses,
            coordinates,
            point,
            orbitals: Some(path.with_extension("gbw")).filter(|orbitals| orbitals.is_file()),
        })
    }

    /// Moves the molecule onto `reference` with the best mass-weighted rotation
    /// and turns its gradient and Hessian with it.
    pub fn align(&mut self, reference: &[f64]) {
        let n = reference.len();
        // Four points without mass, the origin and the unit vectors, show the
        // rotation.
        let probes = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut moved = [&self.coordinates[..], &probes].concat();
        let masses: Vec<f64> = self
            .masses
            .iter()
            .step_by(3)
            .copied()
            .chain([0.0; 4])
            .collect();
        rgmin::align_rigid(
            &mut moved,
            &[reference, &probes].concat(),
            Some(&masses),
            [false; 3],
        );
        let shown = moved.split_off(n);
        let rotation: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| shown[3 * (j + 1) + i] - shown[i]));
        let turn = |vector: &[f64]| -> Vec<f64> {
            vector
                .chunks_exact(3)
                .flat_map(|r| rotation.map(|row| row[0] * r[0] + row[1] * r[1] + row[2] * r[2]))
                .collect()
        };
        // Turning the rows and transposing, done twice, gives `R H R^T`.
        for _ in 0..2 {
            let rows: Vec<Vec<f64>> = self.point.hessian.chunks_exact(n).map(turn).collect();
            self.point.hessian = (0..n * n).map(|k| rows[k % n][k / n]).collect();
        }
        self.point.gradient = turn(&self.point.gradient);
        self.coordinates = moved;
    }
}

/// Spin-orbit coupling of the lowest triplet and singlet in wavenumbers: the root
/// of the summed squares over the three components of the triplet.
pub fn spin_orbit_coupling(directories: &[PathBuf], name: &str) -> Result<f64, SiError> {
    read_output(&find(directories, name)?, parse_coupling)
}

fn parse_coupling(text: &str) -> Option<f64> {
    let (_, table) = text.split_once("CALCULATED SOCME BETWEEN TRIPLETS AND SINGLETS")?;
    let row = table
        .lines()
        .map(|line| numbers(&line.replace(['(', ')', ','], " ")))
        .skip_while(Option::is_none)
        .map_while(|row| row)
        .find(|row| row.len() == 8 && row[..2] == [1.0, 0.0])?;
    let square: f64 = row[2..].iter().map(|value| value * value).sum();
    (square > 0.0).then(|| square.sqrt())
}

fn failure(path: &Path, error: impl std::fmt::Display) -> SiError {
    SiError::runtime(format!("{}: {error}", path.display()))
}

fn find(directories: &[PathBuf], name: &str) -> Result<PathBuf, SiError> {
    directories
        .iter()
        .map(|directory| directory.join(name))
        .find(|path| path.is_file())
        .ok_or_else(|| SiError::value(format!("{name} is in none of the directories")))
}

/// Reads a file. `parse` gives `None` where the text is not what it expects.
fn read<T>(path: &Path, parse: impl FnOnce(&str) -> Option<T>) -> Result<T, SiError> {
    let text = fs::read_to_string(path).map_err(|error| failure(path, error))?;
    parse(&text).ok_or_else(|| failure(path, "unexpected text or end of the file"))
}

/// Reads an output file that has to show a normal end.
fn read_output<T>(path: &Path, parse: impl FnOnce(&str) -> Option<T>) -> Result<T, SiError> {
    read(path, |text| {
        text.contains("ORCA TERMINATED NORMALLY")
            .then(|| parse(text))
            .flatten()
    })
}

/// Numbers of a line, `None` when there are none or other words between them.
fn numbers(line: &str) -> Option<Vec<f64>> {
    line.split_whitespace()
        .map(|word| word.parse().ok())
        .collect::<Option<Vec<f64>>>()
        .filter(|found| !found.is_empty())
}

struct EnGrad {
    energy: f64,
    gradient: Vec<f64>,
    coordinates: Vec<f64>,
}

fn parse_engrad(text: &str) -> Option<EnGrad> {
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'));
    let atoms: usize = lines.next()?.parse().ok()?;
    let energy = lines.next()?.parse().ok()?;
    let gradient = (0..3 * atoms)
        .map(|_| lines.next()?.parse().ok())
        .collect::<Option<_>>()?;
    let mut coordinates = Vec::new();
    for _ in 0..atoms {
        coordinates.extend_from_slice(numbers(lines.next()?)?.get(1..4)?);
    }
    Some(EnGrad {
        energy,
        gradient,
        coordinates,
    })
}

struct HessFile {
    elements: Vec<String>,
    masses: Vec<f64>,
    coordinates: Vec<f64>,
    hessian: Vec<f64>,
}

/// Lines after the name of a section.
fn section<'a>(text: &'a str, name: &str) -> Option<impl Iterator<Item = &'a str>> {
    let mut lines = text.lines().map(str::trim);
    lines.find(|line| *line == name)?;
    Some(lines)
}

fn parse_hess(text: &str) -> Option<HessFile> {
    let mut lines = section(text, "$hessian")?;
    let n: usize = lines.next()?.parse().ok()?;
    let mut raw = vec![0.0; n * n];
    let mut known = 0;
    while known < n {
        let columns: Vec<usize> = lines
            .next()?
            .split_whitespace()
            .map(|word| word.parse().ok())
            .collect::<Option<_>>()?;
        if !columns.iter().copied().eq(known..known + columns.len()) || columns.is_empty() {
            return None;
        }
        for row in 0..n {
            let values = numbers(lines.next()?)?;
            if values.len() != columns.len() + 1 || values[0] != row as f64 {
                return None;
            }
            for (column, value) in columns.iter().zip(&values[1..]) {
                *raw.get_mut(row * n + column)? = *value;
            }
        }
        known += columns.len();
    }

    let mut lines = section(text, "$atoms")?;
    let atoms: usize = lines.next()?.parse().ok()?;
    let (mut elements, mut masses, mut coordinates) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..atoms {
        let (element, rest) = lines.next()?.split_once(char::is_whitespace)?;
        let values = numbers(rest)?;
        elements.push(element.to_string());
        masses.extend([values[0] * DALTON; 3]);
        coordinates.extend_from_slice(values.get(1..4)?);
    }
    (n == 3 * atoms).then(|| HessFile {
        elements,
        masses,
        coordinates,
        hessian: (0..n * n)
            .map(|k| 0.5 * (raw[k] + raw[(k % n) * n + k / n]))
            .collect(),
    })
}

/// Largest difference in a coordinate of two geometries when one of them may be
/// translated.
pub fn gap_after_translation(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    (0..3)
        .map(|axis| {
            let (low, high) = a
                .iter()
                .zip(b)
                .skip(axis)
                .step_by(3)
                .map(|(p, q)| p - q)
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), shift| {
                    (low.min(shift), high.max(shift))
                });
            high - low
        })
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anchor() -> Anchor {
        let coordinates = vec![
            0.2, 1.1, -0.5, -1.4, 0.3, 0.8, 0.7, -0.9, 1.3, 1.5, 0.4, -0.6,
        ];
        let n = coordinates.len();
        let entry = |i: usize, j: usize| (0.13 * (i + 1) as f64 + 0.07 * (j + 1) as f64).sin();
        Anchor {
            elements: ["C", "O", "H", "Br"].map(String::from).to_vec(),
            masses: [12.0, 16.0, 1.0, 79.9]
                .into_iter()
                .flat_map(|mass| [mass * DALTON; 3])
                .collect(),
            coordinates,
            point: OrcaPoint {
                energy: -100.0,
                gradient: (0..n).map(|i| 0.05 * (1.7 * i as f64).cos()).collect(),
                hessian: (0..n * n)
                    .map(|k| entry(k / n, k % n) + entry(k % n, k / n))
                    .collect(),
            },
            orbitals: None,
        }
    }

    fn surface(name: &str, multiplicity: u32) -> OrcaSurface {
        let one = Resources {
            processes: 6,
            memory: 700,
            concurrent: 3,
        };
        let orca = Orca {
            program: "orca".into(),
            scratch: PathBuf::new(),
            cache: PathBuf::new(),
            gradient: one,
            hessian: Resources {
                processes: 12,
                ..one
            },
        };
        OrcaSurface::new(&Arc::new(orca), name.into(), multiplicity, 0.5, &anchor())
    }

    #[test]
    fn alignment_undoes_a_rotation() {
        let target = anchor();
        let (c, s) = (0.6, 0.8);
        // A quarter turn about x after a turn about z, and a translation.
        let rotation = [[c, -s, 0.0], [0.0, 0.0, -1.0], [s, c, 0.0]];
        let turn = |vector: &[f64]| -> Vec<f64> {
            vector
                .chunks_exact(3)
                .flat_map(|r| rotation.map(|row| row[0] * r[0] + row[1] * r[1] + row[2] * r[2]))
                .collect()
        };
        let n = target.coordinates.len();
        let mut moved = target.clone();
        moved.coordinates = turn(&target.coordinates);
        for r in moved.coordinates.chunks_exact_mut(3) {
            (r[0], r[1], r[2]) = (r[0] + 2.5, r[1] - 3.1, r[2] + 1.7);
        }
        moved.point.gradient = turn(&target.point.gradient);
        let rows: Vec<Vec<f64>> = target.point.hessian.chunks_exact(n).map(turn).collect();
        let columns: Vec<f64> = (0..n * n).map(|k| rows[k % n][k / n]).collect();
        let rows: Vec<Vec<f64>> = columns.chunks_exact(n).map(turn).collect();
        moved.point.hessian = (0..n * n).map(|k| rows[k % n][k / n]).collect();

        moved.align(&target.coordinates);
        for (got, want) in [
            (&moved.coordinates, &target.coordinates),
            (&moved.point.gradient, &target.point.gradient),
            (&moved.point.hessian, &target.point.hessian),
        ] {
            assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    }

    #[test]
    fn names_of_results_do_not_change() {
        let x = [0.1, -0.2, 0.3, 1.25, -2.5, 3.75];
        assert_eq!(
            surface("housane_unshifted_T", 3).result_name(Task::Gradient, &x),
            "housane_unshifted_T_24d43a7d9601c56e7860ad0af2e4b1a2"
        );
        assert_eq!(
            surface("housane_unshifted_S", 1).result_name(Task::Hessian, &x),
            "freq_housane_unshifted_S_521e1ddde5824aa562ed79fef573fc97"
        );
    }

    #[test]
    fn input_starts_from_the_orbitals_of_the_anchor() {
        let mut state = surface("t", 3);
        state.orbitals = Some("anchor.gbw".into());
        state.elements.truncate(2);
        let x: Vec<f64> = [1.0, 0.0, -1.0, 0.5, 2.0, 0.0]
            .map(|value| value * ANGSTROM_TO_BOHR)
            .to_vec();
        assert_eq!(
            state.input(Task::Hessian, &x),
            "! UKS B3LYP def2-TZVPPD TightSCF EnGrad Freq\n! MORead\n%moinp \"seed.gbw\"\n\
             %pal nprocs 12 end\n%maxcore 700\n* xyz 0 3\n\
             C       1.000000000000     0.000000000000    -1.000000000000\n\
             O       0.500000000000     2.000000000000     0.000000000000\n*\n"
        );
    }

    #[test]
    fn result_files_are_read_and_incomplete_ones_refused() {
        let engrad = "#\n# Number of atoms\n#\n 2\n#\n# Energy\n#\n   -1.5\n#\n# Gradient\n#\n\
                      0.1\n0.2\n0.3\n-0.1\n-0.2\n-0.3\n#\n# Atoms\n#\n   1   0.0 0.0 0.7\n   8   0.0 0.0 -0.7\n";
        let file = parse_engrad(engrad).unwrap();
        assert_eq!((file.energy, file.gradient[4]), (-1.5, -0.2));
        assert_eq!(file.coordinates, [0.0, 0.0, 0.7, 0.0, 0.0, -0.7]);
        let short: String = engrad
            .lines()
            .take(15)
            .map(|line| format!("{line}\n"))
            .collect();
        assert!(parse_engrad(&short).is_none());

        let mut hess = String::from("\n$orca_hessian_file\n\n$hessian\n6\n");
        for columns in [0..5, 5..6] {
            hess += &columns.clone().map(|c| format!(" {c}")).collect::<String>();
            hess += "\n";
            for row in 0..6 {
                hess += &format!("{row}");
                for column in columns.clone() {
                    hess += &format!(" {:.3E}", (10 * row + column) as f64);
                }
                hess += "\n";
            }
        }
        hess += "\n$vibrational_frequencies\n6\n0 0.0\n\n$atoms\n2\n\
                 H  1.00800  0.0 0.0 1.4\n O  15.99900  0.0 0.0 0.0\n";
        let file = parse_hess(&hess).unwrap();
        assert_eq!(file.elements, ["H", "O"]);
        assert_eq!(file.masses[5], 15.999 * DALTON);
        // The mean of the entries (2, 5) and (5, 2).
        assert_eq!(file.hessian[2 * 6 + 5], 0.5 * (25.0 + 52.0));
        assert!(parse_hess(hess.split_once("5 5").unwrap().0).is_none());

        // The two files have different origins.
        let engrad = [0.0, 0.0, 0.7, 0.0, 0.0, -0.7];
        assert!(gap_after_translation(&engrad, &file.coordinates) < 1e-15);
        assert!(gap_after_translation(&engrad, &[0.0, 0.1, 0.7, 0.0, 0.0, -0.7]) > 0.09);
    }

    #[test]
    fn coupling_adds_the_three_components() {
        let table = "CALCULATED SOCME BETWEEN TRIPLETS AND SINGLETS\n-----\n\
                     Root  <T|HSO|S>  (Re,Im) cm-1\nT  S  Z  X  Y\n-----\n\
                     1 0 ( 0.00 , 1.00) ( 0.00 , 2.00) ( -0.00 , -2.00)\n\
                     1 1 ( 0.00 , 9.00) ( 0.00 , 9.00) ( -0.00 , 9.00)\n\n";
        assert_eq!(parse_coupling(table), Some(3.0));
        assert_eq!(parse_coupling("no table"), None);
    }

    #[test]
    fn a_batch_is_recorded_in_its_own_order() {
        let cache = std::env::temp_dir().join(format!("c1-orca-{}", std::process::id()));
        fs::create_dir_all(&cache).unwrap();
        let mut state = surface("t", 3);
        let orca = Arc::get_mut(&mut state.orca).unwrap();
        orca.cache = cache.clone();
        let start = anchor();
        let geometries: Vec<Vec<f64>> = (0..7).map(|k| vec![f64::from(k); 12]).collect();
        for (k, x) in geometries.iter().enumerate() {
            let point = OrcaPoint {
                energy: k as f64,
                gradient: vec![0.0; 12],
                hessian: Vec::new(),
            };
            let name = state.result_name(Task::Gradient, x) + ".json";
            write_atomic(&cache.join(name), &serde_json::to_vec(&point).unwrap()).unwrap();
        }
        let xs = geometries.concat();
        let found = state.try_evaluate(&xs, 7, 12, 1).unwrap();
        let again = state.try_evaluate(&xs, 7, 12, 1).unwrap();
        fs::remove_dir_all(&cache).unwrap();
        // The shift of the surface is 0.5.
        let energies: Vec<f64> = (0..7).map(|k| f64::from(k) + 0.5).collect();
        assert_eq!(found.energy, energies);
        assert_eq!(again.energy, energies);
        let points = state.points();
        assert_eq!(points[0].0, start.coordinates);
        assert_eq!(points[0].1.energy, start.point.energy + 0.5);
        assert!(points[1..].iter().map(|(x, _)| x).eq(&geometries));
        let calls = SurfaceCalls {
            gradients: 7,
            hessians: 1,
        };
        assert_eq!(state.calls(), calls);
    }

    #[test]
    fn a_calculation_leaves_its_result_and_a_failed_one_its_files() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!("c1-orca-run-{}", std::process::id()));
        let program = root.join("orca");
        let mut state = surface("t", 3);
        let orca = Arc::get_mut(&mut state.orca).unwrap();
        orca.program = program.clone();
        orca.scratch = root.join("scratch");
        orca.cache = root.join("cache");
        for directory in [&orca.scratch, &orca.cache] {
            fs::create_dir_all(directory).unwrap();
        }
        let install = |script: &str| {
            fs::write(&program, format!("#!/bin/sh\n{script}\n")).unwrap();
            fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
        };
        let runs = || fs::read_dir(root.join("scratch")).unwrap().count();
        let x = anchor().coordinates;
        let moved: String = x.chunks_exact(3).fold(String::new(), |rows, r| {
            rows + &format!("1 {} {} {}\n", r[0] + 1.0, r[1], r[2])
        });
        let answer = format!("4\n-7.25\n{}{moved}", "0.5\n".repeat(12));

        install(&format!(
            "cat > \"${{1%.inp}}.engrad\" <<END\n{answer}END\necho ORCA TERMINATED NORMALLY"
        ));
        let point = evaluate(&[(&state, &x)], Task::Gradient).unwrap().remove(0);
        assert_eq!((point.energy, point.gradient), (-6.75, vec![0.5; 12]));
        assert_eq!(runs(), 0);

        install("exit 3");
        assert_eq!(
            evaluate(&[(&state, &x)], Task::Gradient).unwrap()[0].energy,
            -6.75
        );
        assert!(evaluate(&[(&state, &x)], Task::Hessian).is_err());
        assert_eq!(runs(), 1);

        // The answer to another geometry is not taken.
        install(&format!(
            "cat > \"${{1%.inp}}.engrad\" <<END\n{answer}END\necho ORCA TERMINATED NORMALLY"
        ));
        let elsewhere: Vec<f64> = x.iter().map(|value| 1.1 * value).collect();
        assert!(evaluate(&[(&state, &elsewhere)], Task::Gradient).is_err());
        assert_eq!((runs(), state.calls().gradients), (2, 1));

        // Nor is a good answer lost that the cache cannot take.
        fs::remove_dir_all(root.join("cache")).unwrap();
        assert!(evaluate(&[(&state, &x)], Task::Gradient).is_err());
        assert_eq!(runs(), 3);
        fs::remove_dir_all(&root).unwrap();
    }
}
