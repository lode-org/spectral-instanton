//! Surfaces of the potlibc catalogue, named in the configuration.
//!
//! potlibc publishes the elements of a surface, their order, and an analytic
//! Hessian-vector product, all in atomic units. The rgpot engine for potlibc
//! passes on neither the elements nor the reason of a pseudo-atom, so this
//! module calls the potlibc C interface itself.
//!
//! A surface is Fortran that may end its process with `STOP`, whose exit status
//! can be zero, and that may write to standard output. It therefore runs in a
//! child process. When the child ends, the calculation gets an error that says
//! how, and the report on standard output stays intact.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use readcon_core::helpers::{atomic_number_to_symbol, symbol_to_atomic_number};
use serde::Deserialize;

use crate::{RgpotGate, SiError};

/// The name under which the system's loader knows potlibc.
const LIBRARY: &str = "libpotlibc.so.0";
const PLUGIN_DIRECTORY: &str = "POTLIBC_PLUGIN_DIR";
const CLOSEST_NAMES: usize = 5;
/// Energies at the input geometry and this far from it, in bohr, must differ.
const PROBE_STEP_BOHR: f64 = 0.05;

const ENERGY_FORCES_PRODUCTS: u32 = 0b111;
const INVALID_SURFACE_ID: c_int = 2;
const SURFACE_UNAVAILABLE: c_int = 3;
const UNSUPPORTED: c_int = 10;
const ATOM_COUNT_REQUIRED: c_int = 11;

/// The ions of the potlibc catalogue. potlibc publishes no charge, only the
/// name and the reference of a surface; every other surface is of a neutral
/// system.
const IONS: [(&str, i32); 4] = [
    ("h3pluskbnn", 1),
    ("h3pluskbnnd", 1),
    ("h3plusuno", 1),
    ("h3plusunod", 1),
];

/// The keys of `[pes]` with `kind = "potlibc"`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PotlibcConfig {
    /// Identifier in the potlibc catalogue, for example `ch52008`.
    pub surface: String,
    /// The potlibc shared library. The system's loader finds it when absent.
    #[serde(default)]
    pub library: Option<PathBuf>,
    /// Total charge of the system.
    #[serde(default)]
    pub charge: i32,
}

type Evaluation = Box<dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send>;
pub(crate) type PotlibcGate = RgpotGate<Evaluation>;

/// Open the surface and refuse one that does not describe the given atoms.
pub(crate) fn potlibc_gate(
    config: &PotlibcConfig,
    symbols: &[String],
    coordinates_bohr: &[f64],
) -> Result<(PotlibcGate, SurfaceHandle), SiError> {
    let surface = SurfaceProcess::open(config, symbols, coordinates_bohr)?;
    let handle = SurfaceHandle(Arc::new(Mutex::new(surface)));
    let forces = handle.clone();
    let products = handle.clone();
    let evaluation: Evaluation = Box::new(move |x| forces.lock().energy_and_gradient(x));
    let mut gate = RgpotGate::new(evaluation);
    gate.set_product(move |x, v| products.lock().product(x, v));
    Ok((gate, handle))
}

/// The surface behind a gate, for the failures that the solver does not report.
#[derive(Clone)]
pub(crate) struct SurfaceHandle(Arc<Mutex<SurfaceProcess>>);

impl SurfaceHandle {
    fn lock(&self) -> MutexGuard<'_, SurfaceProcess> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The first failure since the last call. A surface whose process ended
    /// keeps reporting it.
    pub(crate) fn take_failure(&self) -> Option<SiError> {
        let mut surface = self.lock();
        let failure = surface.failure.take();
        failure.or_else(|| surface.ended.clone().map(SiError::Runtime))
    }
}

const FORCES: u8 = 1;
const PRODUCT: u8 = 2;

const ANSWER: u8 = 0;
const INVALID_INPUT: u8 = 1;
const FAILURE: u8 = 2;

/// The parent's end of the process that runs the surface.
struct SurfaceProcess {
    name: String,
    pid: libc::pid_t,
    pipe: UnixStream,
    ended: Option<String>,
    failure: Option<SiError>,
}

/// One fork at a time: a child that inherits the other end of an earlier pipe
/// would hide that the earlier child has ended.
static FORK: Mutex<()> = Mutex::new(());

impl SurfaceProcess {
    fn open(
        config: &PotlibcConfig,
        symbols: &[String],
        coordinates_bohr: &[f64],
    ) -> Result<Self, SiError> {
        let start = |error: io::Error| {
            SiError::runtime(format!("start the process of a potlibc surface: {error}"))
        };
        let forking = FORK.lock().unwrap_or_else(PoisonError::into_inner);
        let (pipe, child_pipe) = UnixStream::pair().map_err(start)?;
        // SAFETY: the child runs `serve` and leaves through `_exit`, so no
        // destructor of the parent's state runs twice.
        let pid = unsafe { libc::fork() };
        if pid == 0 {
            drop(pipe);
            let served = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                serve(child_pipe, config, symbols, coordinates_bohr)
            }));
            // SAFETY: `_exit` has no precondition.
            unsafe { libc::_exit(c_int::from(!matches!(served, Ok(Ok(()))))) }
        }
        if pid < 0 {
            return Err(start(io::Error::last_os_error()));
        }
        drop(child_pipe);
        drop(forking);
        let mut surface = Self {
            name: config.surface.clone(),
            pid,
            pipe,
            ended: None,
            failure: None,
        };
        surface.receive(0, "was opened")?;
        Ok(surface)
    }

    fn energy_and_gradient(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let mut answer = self.ask(FORCES, &[x], x.len() + 1, "computed forces")?;
        let gradient = answer.split_off(1);
        Ok((answer[0], gradient))
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        if v.iter().all(|component| *component == 0.0) {
            return Ok(vec![0.0; x.len()]);
        }
        self.ask(
            PRODUCT,
            &[x, v],
            x.len(),
            "computed a Hessian-vector product",
        )
    }

    fn ask(
        &mut self,
        request: u8,
        arrays: &[&[f64]],
        length: usize,
        doing: &str,
    ) -> Result<Vec<f64>, SiError> {
        let answer = match &self.ended {
            Some(reason) => Err(SiError::runtime(reason.clone())),
            None => {
                let mut message = vec![request];
                for array in arrays {
                    message.extend(array.iter().flat_map(|value| value.to_ne_bytes()));
                }
                // A child that has ended shows in the answer that never comes.
                let _ = self.pipe.write_all(&message);
                self.receive(length, doing)
            }
        };
        if let Err(error) = &answer {
            self.failure.get_or_insert_with(|| error.clone());
        }
        answer
    }

    fn receive(&mut self, length: usize, doing: &str) -> Result<Vec<f64>, SiError> {
        let Ok((tag, payload)) = read_message(&mut self.pipe) else {
            let reason = format!(
                "the potlibc surface `{}` stopped the program while it {doing} ({}); its last \
                 words, if any, are on standard error",
                self.name,
                exit_reason(self.pid)
            );
            self.pid = 0;
            self.ended = Some(reason.clone());
            return Err(SiError::runtime(reason));
        };
        if tag != ANSWER {
            let text = String::from_utf8_lossy(&payload).into_owned();
            return Err(match tag {
                INVALID_INPUT => SiError::value(text),
                _ => SiError::runtime(text),
            });
        }
        let values = doubles(&payload);
        if values.len() != length {
            return Err(SiError::runtime(format!(
                "the process of the potlibc surface `{}` gave {} numbers in place of {length}",
                self.name,
                values.len()
            )));
        }
        Ok(values)
    }
}

impl Drop for SurfaceProcess {
    fn drop(&mut self) {
        if self.pid > 0 {
            // SAFETY: `pid` is a child that has not been waited for.
            unsafe {
                libc::kill(self.pid, libc::SIGKILL);
                libc::waitpid(self.pid, std::ptr::null_mut(), 0);
            }
        }
    }
}

fn exit_reason(pid: libc::pid_t) -> String {
    let mut status = 0;
    // SAFETY: `pid` is a child that has not been waited for.
    while unsafe { libc::waitpid(pid, &mut status, 0) } != pid {
        if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            return "its exit status is not known".to_string();
        }
    }
    if libc::WIFSIGNALED(status) {
        format!("signal {}", libc::WTERMSIG(status))
    } else {
        format!("exit status {}", libc::WEXITSTATUS(status))
    }
}

fn doubles(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(8)
        .map(|chunk| f64::from_ne_bytes(chunk.try_into().expect("eight bytes")))
        .collect()
}

fn read_message(pipe: &mut UnixStream) -> io::Result<(u8, Vec<u8>)> {
    let mut head = [0; 9];
    pipe.read_exact(&mut head)?;
    let length = u64::from_ne_bytes(head[1..].try_into().expect("eight bytes"));
    let mut payload = vec![0; length as usize];
    pipe.read_exact(&mut payload)?;
    Ok((head[0], payload))
}

fn write_message(pipe: &mut UnixStream, answer: &Result<Vec<f64>, SiError>) -> io::Result<()> {
    let (tag, payload) = match answer {
        Ok(values) => (
            ANSWER,
            values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        ),
        Err(SiError::Value(text)) => (INVALID_INPUT, text.clone().into_bytes()),
        Err(error) => (FAILURE, error.to_string().into_bytes()),
    };
    let mut message = vec![tag];
    message.extend((payload.len() as u64).to_ne_bytes());
    message.extend(payload);
    pipe.write_all(&message)
}

/// The child: open the surface, say whether that worked, then answer requests
/// until the parent closes its end.
fn serve(
    mut pipe: UnixStream,
    config: &PotlibcConfig,
    symbols: &[String],
    coordinates_bohr: &[f64],
) -> io::Result<()> {
    // SAFETY: both descriptors belong to the process.
    unsafe { libc::dup2(2, 1) };
    let surface = match Surface::open(config, symbols, coordinates_bohr) {
        Ok(surface) => surface,
        Err(error) => return write_message(&mut pipe, &Err(error)),
    };
    write_message(&mut pipe, &Ok(Vec::new()))?;
    let bytes = 8 * coordinates_bohr.len();
    let mut request = [0];
    let mut arrays = vec![0; 2 * bytes];
    while pipe.read(&mut request)? == 1 {
        let answer = if request[0] == FORCES {
            pipe.read_exact(&mut arrays[..bytes])?;
            surface
                .energy_and_gradient(&doubles(&arrays[..bytes]))
                .map(|(energy, gradient)| [vec![energy], gradient].concat())
        } else {
            pipe.read_exact(&mut arrays)?;
            surface.product(&doubles(&arrays[..bytes]), &doubles(&arrays[bytes..]))
        };
        write_message(&mut pipe, &answer)?;
    }
    Ok(())
}

#[repr(C)]
struct Metadata {
    surface_id: *const c_char,
    atom_count: usize,
    atomic_numbers: *const c_int,
    reference_geometry: *const f64,
    atom_ordering: *const c_char,
    length_unit: *const c_char,
    energy_unit: *const c_char,
    force_unit: *const c_char,
    capabilities: u32,
}

/// `potlibc_atom`, which potlibc has together with `potlibc_get_atom`.
#[repr(C)]
struct AtomDescription {
    label: *const c_char,
    description: *const c_char,
    atomic_number: c_int,
    kind: c_int,
    mass: f64,
    mass_source: c_int,
    mass_reference: *const c_char,
}

type Create = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type CreateSized = unsafe extern "C" fn(*const c_char, usize, *mut *mut c_void) -> c_int;
type GetMetadata = unsafe extern "C" fn(*const c_void, *mut Metadata) -> c_int;
type GetAtom = unsafe extern "C" fn(*const c_void, usize, *mut AtomDescription) -> c_int;
type Evaluate = unsafe extern "C" fn(*mut c_void, usize, *const f64, *mut f64, *mut f64) -> c_int;
type Product = unsafe extern "C" fn(*mut c_void, usize, *const f64, *const f64, *mut f64) -> c_int;
type StatusString = unsafe extern "C" fn(c_int) -> *const c_char;

/// The loaded surface, inside the child. The child's exit releases it.
struct Surface {
    name: String,
    library: libloading::Library,
    handle: *mut c_void,
    evaluate: Evaluate,
    product: Product,
    probe: Vec<f64>,
}

/// # Safety
/// `text` is null or a NUL-terminated string.
unsafe fn text(text: *const c_char) -> String {
    if text.is_null() {
        return String::new();
    }
    // SAFETY: the caller's contract.
    unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned()
}

/// # Safety
/// `T` is the type of the function `name` in potlibc's header.
unsafe fn symbol<T: Copy>(library: &libloading::Library, name: &str) -> Result<T, SiError> {
    // SAFETY: the caller's contract.
    unsafe { library.get::<T>(name.as_bytes()) }
        .map(|symbol| *symbol)
        .map_err(|error| SiError::runtime(format!("potlibc has no {name}: {error}")))
}

impl Surface {
    fn open(
        config: &PotlibcConfig,
        symbols: &[String],
        coordinates_bohr: &[f64],
    ) -> Result<Self, SiError> {
        let name = config.surface.as_str();
        let path = config.library.as_deref().unwrap_or(Path::new(LIBRARY));
        // SAFETY: loading runs the library's constructors, which is what the
        // configuration asks for.
        let library = unsafe { libloading::Library::new(path) }.map_err(|error| {
            SiError::runtime(format!(
                "load potlibc: {error}; set pes.library to the path of libpotlibc.so"
            ))
        })?;
        // SAFETY: the types repeat potlibc.h.
        let (create, create_sized, get_metadata, evaluate, product) = unsafe {
            (
                symbol::<Create>(&library, "potlibc_create")?,
                symbol::<CreateSized>(&library, "potlibc_create_sized")?,
                symbol::<GetMetadata>(&library, "potlibc_get_metadata")?,
                symbol::<Evaluate>(&library, "potlibc_evaluate")?,
                symbol::<Product>(&library, "potlibc_hessian_vector_product")?,
            )
        };
        let id = CString::new(name)
            .map_err(|_| SiError::value("pes.surface contains a NUL character"))?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: `id` and `handle` live through both calls.
        let mut status = unsafe { create(id.as_ptr(), &mut handle) };
        if status == ATOM_COUNT_REQUIRED {
            // SAFETY: as above.
            status = unsafe { create_sized(id.as_ptr(), symbols.len(), &mut handle) };
        }
        let surface = Self {
            name: name.to_string(),
            library,
            handle,
            evaluate,
            product,
            probe: probe_direction(coordinates_bohr.len()),
        };
        if status == INVALID_SURFACE_ID || status == SURFACE_UNAVAILABLE {
            return Err(surface.unavailable());
        }
        surface.check(status)?;

        let mut metadata = std::mem::MaybeUninit::<Metadata>::zeroed();
        // SAFETY: `handle` is live and `metadata` has the header's layout.
        surface.check(unsafe { get_metadata(surface.handle, metadata.as_mut_ptr()) })?;
        // SAFETY: all-zero is a valid value and potlibc has filled it.
        let metadata = unsafe { metadata.assume_init() };
        surface.check_interface(&metadata)?;
        check_atoms(name, symbols, &surface.atoms(&metadata)?)
            .and_then(|()| check_charge(name, config.charge))
            .map_err(SiError::Value)?;
        surface.check_not_constant(coordinates_bohr)?;
        Ok(surface)
    }

    fn check(&self, status: c_int) -> Result<(), SiError> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: the type repeats potlibc.h, and the string is static.
        let reason = unsafe {
            symbol::<StatusString>(&self.library, "potlibc_status_string")
                .map(|describe| text(describe(status)))
        }
        .unwrap_or_else(|_| format!("status {status}"));
        Err(SiError::runtime(format!(
            "potlibc surface `{}`: {reason}",
            self.name
        )))
    }

    fn check_interface(&self, metadata: &Metadata) -> Result<(), SiError> {
        // SAFETY: potlibc keeps its strings until the handle is destroyed.
        let units = unsafe {
            [
                text(metadata.length_unit),
                text(metadata.energy_unit),
                text(metadata.force_unit),
            ]
        };
        if units != ["bohr", "hartree", "hartree/bohr"] {
            return Err(SiError::runtime(format!(
                "potlibc surface `{}` is in units of {}, not in atomic units",
                self.name,
                units.join(", ")
            )));
        }
        if metadata.capabilities & ENERGY_FORCES_PRODUCTS != ENERGY_FORCES_PRODUCTS {
            return Err(SiError::runtime(format!(
                "potlibc surface `{}` does not give energies, forces and Hessian-vector products",
                self.name
            )));
        }
        Ok(())
    }

    fn atoms(&self, metadata: &Metadata) -> Result<Vec<PublishedAtom>, SiError> {
        // SAFETY: potlibc publishes `atom_count` atomic numbers.
        let numbers =
            unsafe { std::slice::from_raw_parts(metadata.atomic_numbers, metadata.atom_count) };
        // SAFETY: the type repeats potlibc.h.
        let get_atom = unsafe { symbol::<GetAtom>(&self.library, "potlibc_get_atom") }.ok();
        let mut atoms = Vec::with_capacity(numbers.len());
        for (index, &number) in numbers.iter().enumerate() {
            let Some(get_atom) = get_atom else {
                atoms.push(PublishedAtom::from_number(number));
                continue;
            };
            let mut atom = std::mem::MaybeUninit::<AtomDescription>::zeroed();
            // SAFETY: `handle` is live and `atom` has the header's layout.
            let status = unsafe { get_atom(self.handle, index, atom.as_mut_ptr()) };
            if status == UNSUPPORTED {
                atoms.push(PublishedAtom::Other(
                    "an atom whose element potlibc does not know".to_string(),
                ));
                continue;
            }
            self.check(status)?;
            // SAFETY: all-zero is a valid value and potlibc has filled it.
            let atom = unsafe { atom.assume_init() };
            atoms.push(if atom.kind == 0 {
                PublishedAtom::from_number(atom.atomic_number)
            } else {
                // SAFETY: potlibc keeps its strings until the handle is destroyed.
                let (label, meaning) = unsafe { (text(atom.label), text(atom.description)) };
                PublishedAtom::Other(format!("the pseudo-atom {label} ({meaning})"))
            });
        }
        Ok(atoms)
    }

    /// Refuse a surface whose energy does not depend on the geometry.
    fn check_not_constant(&self, x: &[f64]) -> Result<(), SiError> {
        let mut energies = [0.0; 3];
        for (energy, step) in energies.iter_mut().zip([0.0, 1.0, -1.0]) {
            let point: Vec<f64> = x
                .iter()
                .zip(&self.probe)
                .map(|(x, direction)| x + step * PROBE_STEP_BOHR * direction)
                .collect();
            *energy = self.energy_and_gradient(&point)?.0;
        }
        if energies.iter().all(|energy| *energy == energies[0]) {
            return Err(SiError::runtime(format!(
                "potlibc surface `{}` gives the energy {} hartree at the input geometry and at two \
                 geometries beside it, so it does not describe this system",
                self.name, energies[0]
            )));
        }
        Ok(())
    }

    fn energy_and_gradient(&self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let mut energy = 0.0;
        let mut forces = vec![0.0; x.len()];
        // SAFETY: the handle is live, and the atom count of the surface is that
        // of `x`, which `check_atoms` has compared.
        let status = unsafe {
            (self.evaluate)(self.handle, 1, x.as_ptr(), &mut energy, forces.as_mut_ptr())
        };
        self.check(status)?;
        self.refuse_nothing("force", x, &forces)?;
        Ok((energy, forces.iter().map(|force| -force).collect()))
    }

    fn product(&self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let product = self.raw_product(x, v)?;
        self.refuse_nothing("Hessian-vector product", x, &product)?;
        Ok(product)
    }

    fn raw_product(&self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let mut product = vec![0.0; x.len()];
        // SAFETY: as in `energy_and_gradient`; `v` is as long as `x`.
        let status =
            unsafe { (self.product)(self.handle, 1, x.as_ptr(), v.as_ptr(), product.as_mut_ptr()) };
        self.check(status)?;
        Ok(product)
    }

    /// Refuse an answer of exact zeros unless the surface is curved there. The
    /// force at a stationary point and the product with a translation can be
    /// zero; the product with a direction without symmetry cannot.
    fn refuse_nothing(&self, what: &str, x: &[f64], answer: &[f64]) -> Result<(), SiError> {
        if answer.iter().any(|component| *component != 0.0)
            || self
                .raw_product(x, &self.probe)?
                .iter()
                .any(|component| *component != 0.0)
        {
            return Ok(());
        }
        Err(SiError::runtime(format!(
            "potlibc surface `{}` returns zero for the {what} and for the curvature at a geometry, \
             so it gives no answer there",
            self.name
        )))
    }

    /// Why there is no surface of this name: its plugin does not load, or the
    /// name is wrong, and then the closest ones.
    fn unavailable(&self) -> SiError {
        let directories = self.plugin_directories();
        let file = format!("libpotlibc-{}.so", self.name);
        for path in directories.iter().map(|directory| directory.join(&file)) {
            if path.is_file() {
                // SAFETY: potlibc has just tried to load the same file.
                let reason = match unsafe { libloading::Library::new(&path) } {
                    Ok(_) => format!("set {PLUGIN_DIRECTORY} to its directory"),
                    Err(error) => error.to_string(),
                };
                return SiError::runtime(format!(
                    "potlibc cannot open {}: {reason}",
                    path.display()
                ));
            }
        }
        let names = surface_names(&directories);
        if names.is_empty() {
            let places: Vec<_> = directories
                .iter()
                .map(|directory| directory.display().to_string())
                .collect();
            return SiError::runtime(format!(
                "potlibc has no surface `{}`, and there is no surface at all in {}; set \
                 {PLUGIN_DIRECTORY} to the directory of the libpotlibc-*.so files",
                self.name,
                places.join(" or ")
            ));
        }
        SiError::value(format!(
            "potlibc has no surface `{}`; the closest of its {} names are {}",
            self.name,
            names.len(),
            closest_names(&self.name, &names).join(", ")
        ))
    }

    /// Where potlibc keeps its surfaces: the directory in the environment, or
    /// the one that an installation has beside the library.
    fn plugin_directories(&self) -> Vec<PathBuf> {
        if let Some(directory) = std::env::var_os(PLUGIN_DIRECTORY) {
            return vec![PathBuf::from(directory)];
        }
        let mut image = std::mem::MaybeUninit::<libc::Dl_info>::zeroed();
        // SAFETY: `evaluate` is an address inside the loaded library.
        let library = unsafe {
            if libc::dladdr(self.evaluate as *const c_void, image.as_mut_ptr()) == 0 {
                return Vec::new();
            }
            CStr::from_ptr(image.assume_init().dli_fname)
        };
        let library = Path::new(std::ffi::OsStr::from_bytes(library.to_bytes()));
        let directory = library.parent().unwrap_or(Path::new("."));
        vec![directory.join("potlibc"), directory.to_path_buf()]
    }
}

/// A unit vector that no symmetry of a molecule maps to zero.
fn probe_direction(length: usize) -> Vec<f64> {
    let direction: Vec<f64> = (0..length).map(|i| (1.0 + 2.3 * i as f64).sin()).collect();
    let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
    direction.iter().map(|value| value / norm).collect()
}

/// What potlibc says about one atom of a surface.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PublishedAtom {
    Element(u64),
    Other(String),
}

impl PublishedAtom {
    fn from_number(number: c_int) -> Self {
        match u64::try_from(number) {
            Ok(number) if number > 0 => Self::Element(number),
            _ => Self::Other(
                "an atom without an element, which is a pseudo-atom or one that potlibc does not know"
                    .to_string(),
            ),
        }
    }
}

fn element_list(numbers: &[u64]) -> String {
    let symbols: Vec<_> = numbers
        .iter()
        .map(|&z| atomic_number_to_symbol(z))
        .collect();
    symbols.join(" ")
}

fn check_atoms(
    surface: &str,
    symbols: &[String],
    published: &[PublishedAtom],
) -> Result<(), String> {
    let mut expected = Vec::with_capacity(published.len());
    let mut others: Vec<(&str, Vec<String>)> = Vec::new();
    for (index, atom) in published.iter().enumerate() {
        match atom {
            PublishedAtom::Element(number) => expected.push(*number),
            PublishedAtom::Other(what) => {
                let position = (index + 1).to_string();
                match others.iter_mut().find(|(other, _)| other == what) {
                    Some((_, positions)) => positions.push(position),
                    None => others.push((what, vec![position])),
                }
            }
        }
    }
    if !others.is_empty() {
        let others: Vec<_> = others
            .iter()
            .map(|(what, positions)| {
                let plural = if positions.len() > 1 { "s" } else { "" };
                format!("position{plural} {}: {what}", positions.join(", "))
            })
            .collect();
        return Err(format!(
            "potlibc surface `{surface}` is not made of elements alone, and a rate needs \
             every atom of the system; {}",
            others.join("; ")
        ));
    }
    let mut found = Vec::with_capacity(symbols.len());
    for (index, symbol) in symbols.iter().enumerate() {
        match symbol_to_atomic_number(symbol) {
            0 => {
                return Err(format!(
                    "atom {} of system.geometry has the unknown element symbol `{symbol}`",
                    index + 1
                ))
            }
            number => found.push(number),
        }
    }
    if found == expected {
        return Ok(());
    }
    let sorted = |numbers: &[u64]| {
        let mut numbers = numbers.to_vec();
        numbers.sort_unstable();
        numbers
    };
    let problem = if sorted(&found) == sorted(&expected) {
        "in this order; put the atoms of system.geometry, and their masses, in the same order"
    } else {
        "and system.geometry has other atoms"
    };
    Err(format!(
        "potlibc surface `{surface}` is for the atoms {} {problem}. The geometry has {}",
        element_list(&expected),
        symbols.join(" ")
    ))
}

fn check_charge(surface: &str, charge: i32) -> Result<(), String> {
    let expected = IONS
        .iter()
        .find(|(name, _)| *name == surface)
        .map_or(0, |(_, charge)| *charge);
    if charge == expected {
        return Ok(());
    }
    Err(format!(
        "potlibc surface `{surface}` is for a system of charge {expected}, and pes.charge is \
         {charge}"
    ))
}

fn surface_names(directories: &[PathBuf]) -> Vec<String> {
    let mut names: Vec<String> = directories
        .iter()
        .filter_map(|directory| std::fs::read_dir(directory).ok())
        .flatten()
        .filter_map(|entry| {
            let file = entry.ok()?.file_name();
            let name = file.to_str()?.strip_prefix("libpotlibc-")?;
            Some(name.strip_suffix(".so")?.to_string())
        })
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}

fn closest_names(wrong: &str, names: &[String]) -> Vec<String> {
    let wrong = wrong.to_ascii_lowercase();
    let mut ranked: Vec<_> = names
        .iter()
        .map(|name| (strsim::damerau_levenshtein(&wrong, name), name))
        .collect();
    ranked.sort_unstable();
    ranked
        .into_iter()
        .take(CLOSEST_NAMES)
        .map(|(_, name)| name.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbols(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_string).collect()
    }

    fn elements(numbers: &[u64]) -> Vec<PublishedAtom> {
        numbers.iter().map(|&z| PublishedAtom::Element(z)).collect()
    }

    #[test]
    fn matching_atoms_pass_and_isotope_symbols_count_as_hydrogen() {
        let published = elements(&[1, 6, 1]);
        assert_eq!(check_atoms("s", &symbols("H C H"), &published), Ok(()));
        assert_eq!(check_atoms("s", &symbols("D C T"), &published), Ok(()));
    }

    #[test]
    fn another_order_and_other_atoms_have_their_own_messages() {
        let published = elements(&[1, 6, 1]);
        let order = check_atoms("s", &symbols("C H H"), &published).unwrap_err();
        assert!(
            order.contains("for the atoms H C H in this order"),
            "{order}"
        );
        assert!(order.ends_with("The geometry has C H H"), "{order}");
        for other in ["H C", "H C H H", "H N H"] {
            let message = check_atoms("s", &symbols(other), &published).unwrap_err();
            assert!(message.contains("has other atoms"), "{message}");
        }
        let unknown = check_atoms("s", &symbols("H Xx H"), &published).unwrap_err();
        assert!(unknown.contains("unknown element symbol `Xx`"), "{unknown}");
    }

    #[test]
    fn an_atom_that_is_no_element_is_refused_before_the_comparison() {
        for number in [0, -1] {
            let published = [
                PublishedAtom::Element(1),
                PublishedAtom::from_number(number),
            ];
            let message = check_atoms("s", &symbols("H Xx"), &published).unwrap_err();
            assert!(
                message.contains("position 2: an atom without an element"),
                "{message}"
            );
        }
    }

    #[test]
    fn the_charge_must_be_that_of_the_surface() {
        assert_eq!(check_charge("ch52008", 0), Ok(()));
        assert_eq!(check_charge("h3plusuno", 1), Ok(()));
        assert!(check_charge("ch52008", 1).unwrap_err().contains("charge 0"));
        assert!(check_charge("h3plusuno", 0)
            .unwrap_err()
            .contains("charge 1"));
    }

    #[test]
    fn the_closest_names_come_first_and_ignore_case() {
        let names = symbols("ch4oh2014 ch52008 ch5j1 h3lsth o3-1-1ap oh2 zzz");
        assert_eq!(closest_names("CH5_2008", &names)[0], "ch52008");
        assert_eq!(closest_names("ch52080", &names)[0], "ch52008");
        assert_eq!(closest_names("x", &names).len(), CLOSEST_NAMES);
    }

    #[test]
    fn the_probe_is_no_translation_and_has_no_zero_component() {
        let probe = probe_direction(18);
        assert!(probe.iter().all(|component| component.abs() > 1.0e-4));
        assert!((probe.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1.0e-14);
        assert!((probe[0] - probe[3]).abs() > 1.0e-2);
    }
}
