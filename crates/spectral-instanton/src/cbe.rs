//! H + CH4 on the CBE surface (`cbe_eval` from the i-PI 3.3.1 driver).
//!
//! The gradient is the NDER=1 Cartesian gradient. `H v` is the forward-mode
//! dual of that gradient along `v`, not a finite-difference probe.
//!
//! Every handle shares one loaded library image, and `cbe_init` runs POTLIB's
//! `PREPOT`, which rescales Fortran COMMON-block constants in place. A second
//! initialisation under a live handle therefore corrupts the surface of both.
//! [`CbePes::open`] refuses with [`SiError::SurfaceInUse`] while another handle
//! is live; dropping that handle unloads the library, so the next open starts
//! from a fresh image.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use readcon_core::helpers::symbol_to_atomic_number;

use crate::counter::CallCounter;
use crate::energy_fit;
use crate::linalg::dot;
use crate::error::SiError;
use crate::hill;
use crate::newton::NewtonIterate;
use crate::orbit::{self, Instanton};
use crate::orbit_response::{orbit_response, HillSamples, OrbitResponse, SIGN_OPEN};
use crate::pes::{CallTally, DirectionalProduct, Pes, PesDeriv, Phase};
use crate::spectral::{self, KB_DEFAULT};
use rgsafemath_core::exp_certified;

#[cfg(test)]
pub(crate) struct PoisonTolerantMutex<T>(std::sync::Mutex<T>);

#[cfg(test)]
impl<T> PoisonTolerantMutex<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self(std::sync::Mutex::new(value))
    }

    pub(crate) fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, T>> {
        Ok(self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()))
    }
}

#[cfg(test)]
pub(crate) static CBE_TEST_LOCK: PoisonTolerantMutex<()> = PoisonTolerantMutex::new(());

/// Holds [`CBE_TEST_LOCK`] for a test that opens libcbe, of which a process
/// may hold one handle, or that changes the BLAS thread count, which belongs
/// to the whole process. The lock guards no data, so a panic in another
/// holder does not invalidate it.
#[cfg(test)]
pub(crate) fn cbe_test_guard() -> std::sync::MutexGuard<'static, ()> {
    CBE_TEST_LOCK.lock().expect("CBE test lock")
}

// Pending rgpot #190/#192: DALTON_IN_ELECTRON_MASSES is not exported by rgpot 3.8.0.
pub const AMU: f64 = 1822.8885;
pub const HESS_STEP: f64 = 1e-5;

/// Modes the CBE Hill ratio drops: the phase mode plus the free nonlinear rotor
/// of H+CH4 (`ATOM_AMU.len()` atoms).
pub const HILL_REMOVE: usize = spectral::rigid_modes(
    spectral::ExternalMotion::Molecule { linear: false },
    ATOM_AMU.len(),
)
.with_phase();
const ATOM_AMU: [f64; 6] = [1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794];
/// The atoms of the surface in its own order. libcbe has no call that states them, so this
/// repeats `INDEXES`, `nnc` and `nnb` of `cbe-surface/pot/ch52008.f`.
const ATOM_SYMBOLS: [&str; 6] = ["H", "C", "H", "H", "H", "H"];
const CARBON: usize = 1;
/// The hydrogen that comes in. The surface treats the other four alike.
const INCOMING: usize = 5;
/// How much farther from the carbon another hydrogen must be to count as the one that comes
/// in. Geometries with two hydrogens at the same distance up to rounding stay valid.
const INCOMING_MARGIN_BOHR: f64 = 0.1;

/// Refuse a geometry whose atoms are not in the order of the surface.
///
/// The surface takes coordinates alone. In another order it returns finite numbers for a
/// different geometry, and the solve then fails far from the cause.
pub(crate) fn check_atoms(symbols: &[String], x: &[f64]) -> Result<(), SiError> {
    let refusal = |problem: String| {
        Err(SiError::value(format!(
            "the CBE surface is for the atoms {} in this order, where atom {} is the hydrogen \
             that comes in; {problem}. Put the atoms of system.geometry, and their masses, in \
             that order",
            ATOM_SYMBOLS.join(" "),
            INCOMING + 1
        )))
    };
    let same_elements = symbols.len() == ATOM_SYMBOLS.len()
        && symbols.iter().zip(ATOM_SYMBOLS).all(|(given, expected)| {
            symbol_to_atomic_number(given) == symbol_to_atomic_number(expected)
        });
    if !same_elements {
        return refusal(format!("the geometry has {}", symbols.join(" ")));
    }
    let from_carbon = |atom: usize| {
        (0..3)
            .map(|axis| (x[3 * atom + axis] - x[3 * CARBON + axis]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let farthest = (0..ATOM_SYMBOLS.len())
        .max_by(|&a, &b| from_carbon(a).total_cmp(&from_carbon(b)))
        .expect("the surface has atoms");
    if from_carbon(farthest) > from_carbon(INCOMING) + INCOMING_MARGIN_BOHR {
        return refusal(format!(
            "in the geometry atom {} is the hydrogen farthest from the carbon",
            farthest + 1
        ));
    }
    Ok(())
}

pub fn masses() -> Vec<f64> {
    let mut m = Vec::with_capacity(18);
    for a in ATOM_AMU {
        let au = a * AMU;
        m.push(au);
        m.push(au);
        m.push(au);
    }
    m
}

type CbeJet = unsafe extern "C" fn(
    i32,
    *const f64,
    *const f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut i64,
    *mut f64,
);

type CbeProducts =
    unsafe extern "C" fn(i32, i32, *const f64, *const f64, *mut f64, *mut i64, *mut f64);

/// Fewest directions at a geometry that share an evaluation of the potential. It
/// has room for 18 and costs as much with fewer, about two single products.
const SHARED_DIRECTIONS: usize = 3;

/// Products along several directions at one place, one after another.
#[derive(Default)]
pub(crate) struct Products {
    pub(crate) values: Vec<f64>,
    /// Operations behind each of them.
    ops: u64,
    /// The scale of each one's roundoff bar.
    scales: Vec<f64>,
}

/// Products at one geometry that [`Pes::expect_products`] announced.
struct Announced {
    directions: Vec<f64>,
    products: Products,
    /// How many of them were not asked for yet.
    left: usize,
}

impl Announced {
    /// The place of the direction `v` among those at this geometry.
    fn find(&self, v: &[f64]) -> Option<usize> {
        let mut directions = self.directions.chunks_exact(v.len());
        directions.position(|direction| same_bits(direction, v))
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

static LIVE: AtomicBool = AtomicBool::new(false);

/// Environment variable naming the H + CH4 surface library.
pub const CBE_LIBRARY_ENV: &str = "SPECTRAL_INSTANTON_CBE_LIB";

/// The library the `cbe-surface` feature built, when that feature is on.
const CBE_LIBRARY_BUILT: Option<&str> = option_env!("SPECTRAL_INSTANTON_CBE_BUILT");

/// Find the H + CH4 surface library at run time.
///
/// The surface is not part of a default build. The first of these that
/// exists is used:
///
/// 1. the path in the `SPECTRAL_INSTANTON_CBE_LIB` environment variable (if
///    the variable is set and the file is missing, that is an error and
///    nothing else is tried);
/// 2. the library built by the `cbe-surface` cargo feature, when the crate
///    was compiled with it and that build directory still exists;
/// 3. `build/libcbe.so` under the working directory or any directory above
///    it, which is where the repository's own build command puts it;
/// 4. `libcbe.so` beside the running executable.
///
/// # Errors
///
/// A runtime error that lists the places searched and how to build the
/// library.
pub fn locate_cbe_library() -> Result<std::path::PathBuf, SiError> {
    use std::path::PathBuf;
    if let Some(named) = std::env::var_os(CBE_LIBRARY_ENV) {
        let path = PathBuf::from(named);
        return if path.is_file() {
            Ok(path)
        } else {
            Err(SiError::runtime(format!(
                "{CBE_LIBRARY_ENV} names {}, which is not a file",
                path.display()
            )))
        };
    }
    if let Some(built) = CBE_LIBRARY_BUILT.map(PathBuf::from) {
        if built.is_file() {
            return Ok(built);
        }
    }
    if let Ok(start) = std::env::current_dir() {
        for directory in start.ancestors() {
            let candidate = directory.join("build").join("libcbe.so");
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    if let Some(beside) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|directory| directory.join("libcbe.so")))
    {
        if beside.is_file() {
            return Ok(beside);
        }
    }
    Err(SiError::runtime(format!(
        "the H + CH4 surface library libcbe.so was not found. Set {CBE_LIBRARY_ENV} to its path, \
         put it at build/libcbe.so under the working directory, or build the crate with \
         `--features cbe-surface` (needs python3 and gfortran)"
    )))
}

/// The process's claim on libcbe, released when the handle drops.
struct Claim;

impl Claim {
    fn take() -> Result<Self, SiError> {
        LIVE.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Claim)
            .map_err(|_| SiError::SurfaceInUse {
                surface: std::borrow::Cow::Borrowed("libcbe"),
            })
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        LIVE.store(false, Ordering::Release);
    }
}

pub struct CbePes {
    eval: unsafe extern "C" fn(i32, *const f64, *mut f64, *mut f64, i32),
    hvp: unsafe extern "C" fn(i32, *const f64, *const f64, *mut f64, *mut i64, *mut f64),
    jet: Option<CbeJet>,
    /// `None` for a library that was built before the symbol existed.
    products: Option<CbeProducts>,
    /// Announced products by the bits of their geometry.
    announced: HashMap<Vec<u64>, Announced>,
    ops: Cell<u64>,
    scale: Cell<f64>,
    _lib: libloading::Library,
    // Declared after `_lib`, so the library unloads before the claim is released.
    _claim: Claim,
}

impl CbePes {
    /// Cartesian dimension required by this registered surface.
    pub fn dimension(&self) -> usize {
        masses().len()
    }

    /// Load and initialise the library [`locate_cbe_library`] finds.
    ///
    /// # Errors
    ///
    /// The lookup error when no library is found, otherwise as [`Self::open`].
    pub fn open_located() -> Result<Self, SiError> {
        Self::open(&locate_cbe_library()?)
    }

    /// Load and initialise libcbe at `path`.
    ///
    /// # Errors
    ///
    /// [`SiError::SurfaceInUse`] while another `CbePes` is live in this
    /// process; a runtime error when the library or a symbol does not load.
    pub fn open(path: &std::path::Path) -> Result<Self, SiError> {
        let claim = Claim::take()?;
        let lib = unsafe { libloading::Library::new(path) }
            .map_err(|e| SiError::runtime(format!("libcbe: {e}")))?;
        let init: libloading::Symbol<unsafe extern "C" fn()> = unsafe { lib.get(b"cbe_init\0") }
            .map_err(|e| SiError::runtime(format!("cbe_init: {e}")))?;
        let eval: libloading::Symbol<
            unsafe extern "C" fn(i32, *const f64, *mut f64, *mut f64, i32),
        > = unsafe { lib.get(b"cbe_eval\0") }
            .map_err(|e| SiError::runtime(format!("cbe_eval: {e}")))?;
        let hvp_init: libloading::Symbol<unsafe extern "C" fn()> =
            unsafe { lib.get(b"cbe_hvp_init\0") }
                .map_err(|e| SiError::runtime(format!("cbe_hvp_init: {e}")))?;
        let hvp: libloading::Symbol<
            unsafe extern "C" fn(i32, *const f64, *const f64, *mut f64, *mut i64, *mut f64),
        > = unsafe { lib.get(b"cbe_hvp\0") }
            .map_err(|e| SiError::runtime(format!("cbe_hvp: {e}")))?;
        let jet = unsafe { lib.get::<CbeJet>(c"cbe_jet".to_bytes_with_nul()) }
            .ok()
            .map(|symbol| *symbol);
        let products = unsafe { lib.get::<CbeProducts>(c"cbe_products".to_bytes_with_nul()) }
            .ok()
            .map(|symbol| *symbol);
        let products_init =
            unsafe { lib.get::<unsafe extern "C" fn()>(c"cbe_products_init".to_bytes_with_nul()) }
                .ok()
                .map(|symbol| *symbol);
        let fortran_flush = unsafe {
            lib.get::<unsafe extern "C" fn(*const i32)>(c"_gfortran_flush_i4".to_bytes_with_nul())
        }
        .ok()
        .map(|symbol| *symbol);
        let init_fn = *init;
        let hvp_init = *hvp_init;
        let eval = *eval;
        let hvp = *hvp;
        unsafe {
            let null = libc::open(
                b"/dev/null\0".as_ptr() as *const libc::c_char,
                libc::O_WRONLY,
            );
            let s1 = libc::dup(1);
            let s2 = libc::dup(2);
            libc::dup2(null, 1);
            libc::dup2(null, 2);
            init_fn();
            hvp_init();
            if let Some(init) = products_init {
                init();
            }
            if let Some(flush) = fortran_flush {
                let stdout_unit = 6_i32;
                flush(&stdout_unit);
            }
            libc::fflush(std::ptr::null_mut());
            libc::dup2(s1, 1);
            libc::dup2(s2, 2);
            libc::close(s1);
            libc::close(s2);
            libc::close(null);
        }
        Ok(Self {
            eval,
            hvp,
            jet,
            products,
            announced: HashMap::new(),
            ops: Cell::new(0),
            scale: Cell::new(0.0),
            _lib: lib,
            _claim: claim,
        })
    }

    /// `H v` from the forward-mode jet of the analytic gradient.
    ///
    /// The roundoff bar is `ops * eps * scale`, with `ops` the dual
    /// operations in the evaluation and `scale` the larger of `|H v|` and
    /// `|g|`.
    pub fn directional(&self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let width = 6 * 3;
        if x.len() != v.len() || x.is_empty() || x.len() % width != 0 {
            return Err(SiError::value("CBE product length"));
        }
        let n = x.len() / width;
        let mut hv = vec![0.0; x.len()];
        let mut cubic = vec![0.0; x.len()];
        let mut quartic = vec![0.0; x.len()];
        let mut ops = 0i64;
        let mut scale = 0.0;
        let Some(jet) = self.jet else {
            let value = self.product(x, v)?;
            return Ok(DirectionalProduct {
                value,
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: self.ops.get(),
                scale: self.scale.get(),
            });
        };
        unsafe {
            jet(
                n as i32,
                x.as_ptr(),
                v.as_ptr(),
                hv.as_mut_ptr(),
                cubic.as_mut_ptr(),
                quartic.as_mut_ptr(),
                &mut ops,
                &mut scale,
            );
        }
        if ops < 0 {
            return Err(SiError::runtime("CBE product operation count wrapped"));
        }
        let ops = ops as u64;
        self.ops.set(ops);
        self.scale.set(scale);
        let product = DirectionalProduct {
            value: hv,
            cubic,
            quartic,
            ops,
            scale,
        };
        static PRINTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !PRINTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let bar = product.roundoff();
            eprintln!("hvp roundoff {ops} * eps * {scale:.6e} = {bar:.6e}");
        }
        Ok(product)
    }

    pub fn product(&self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let width = 6 * 3;
        if x.len() != v.len() || x.is_empty() || x.len() % width != 0 {
            return Err(SiError::value("CBE product length"));
        }
        let mut value = vec![0.0; x.len()];
        let mut ops = 0i64;
        let mut scale = 0.0;
        unsafe {
            (self.hvp)(
                (x.len() / width) as i32,
                x.as_ptr(),
                v.as_ptr(),
                value.as_mut_ptr(),
                &mut ops,
                &mut scale,
            );
        }
        if ops < 0 {
            return Err(SiError::runtime("CBE product operation count wrapped"));
        }
        self.ops.set(ops as u64);
        self.scale.set(scale);
        Ok(value)
    }

    /// [`Self::product`] along each of `directions`, with the same bits. One
    /// evaluation of the potential takes 18 of them, which share its values and
    /// its elementary functions.
    pub(crate) fn products_along(
        &self,
        x: &[f64],
        directions: &[f64],
    ) -> Result<Products, SiError> {
        let width = 6 * 3;
        if x.is_empty() || x.len() % width != 0 || directions.len() % x.len() != 0 {
            return Err(SiError::value("CBE product length"));
        }
        let count = directions.len() / x.len();
        let mut found = Products::default();
        let Some(products) = self.products.filter(|_| count >= SHARED_DIRECTIONS) else {
            for v in directions.chunks_exact(x.len()) {
                found.values.extend(self.product(x, v)?);
                found.ops = self.ops.get();
                found.scales.push(self.scale.get());
            }
            return Ok(found);
        };
        found.values.resize(directions.len(), 0.0);
        found.scales.resize(count, 0.0);
        let mut ops = 0i64;
        unsafe {
            products(
                (x.len() / width) as i32,
                count as i32,
                x.as_ptr(),
                directions.as_ptr(),
                found.values.as_mut_ptr(),
                &mut ops,
                found.scales.as_mut_ptr(),
            );
        }
        found.ops = u64::try_from(ops)
            .map_err(|_| SiError::runtime("CBE product operation count wrapped"))?;
        Ok(found)
    }

    /// The product along `v` at `x` if it was announced.
    fn announced_product(&mut self, x: &[f64], v: &[f64]) -> Option<Vec<f64>> {
        if self.announced.is_empty() || x.len() != v.len() {
            return None;
        }
        let place = bits(x);
        let found = self.announced.get_mut(&place)?;
        let index = found.find(v)?;
        let value = found.products.values[index * x.len()..][..x.len()].to_vec();
        self.ops.set(found.products.ops);
        self.scale.set(found.products.scales[index]);
        found.left -= 1;
        if found.left == 0 {
            self.announced.remove(&place);
        }
        Some(value)
    }

    pub fn roundoff(&self) -> f64 {
        self.ops.get() as f64 * f64::EPSILON * self.scale.get()
    }

    /// Why a batch of `n` geometries in `xs` cannot be passed to `cbe_eval`.
    ///
    /// The Fortran routine reads `18 n` values from `xs` and returns no
    /// status, so a short buffer would be read past its end.
    fn batch_shape(xs: &[f64], n: usize, n_dof: usize) -> Result<(), SiError> {
        if n_dof != 18 {
            return Err(SiError::value(format!(
                "CBE is 18 Cartesian coordinates, not {n_dof}"
            )));
        }
        match n.checked_mul(18) {
            Some(cells) if cells == xs.len() && i32::try_from(n).is_ok() => Ok(()),
            _ => Err(SiError::value(format!(
                "CBE batch of {n} geometries needs {} coordinates, got {}",
                n.saturating_mul(18),
                xs.len()
            ))),
        }
    }

    fn eval_mode(&self, xs: &[f64], n: usize, mode: i32) -> (Vec<f64>, Vec<f64>) {
        if let Err(refusal) = Self::batch_shape(xs, n, 18) {
            panic!("{refusal}");
        }
        let mut e = vec![0.0; n];
        let mut g = vec![0.0; n * 18];
        unsafe {
            (self.eval)(n as i32, xs.as_ptr(), e.as_mut_ptr(), g.as_mut_ptr(), mode);
        }
        (e, g)
    }
}

impl Pes for CbePes {
    fn spatial_dimension(&self) -> Option<usize> {
        Some(3)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        match self.announced_product(x, v) {
            Some(value) => Ok(value),
            None => CbePes::product(self, x, v),
        }
    }

    /// The directions at one geometry go through the potential together. The
    /// answers wait for their [`Pes::product`] calls until the next
    /// announcement. One that asks for a part of them, as that of a single
    /// geometry among many does, keeps them all.
    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        if self.products.is_none() {
            return false;
        }
        let mut wanted: HashMap<Vec<u64>, (Vec<f64>, Vec<f64>)> = HashMap::new();
        for (x, v) in pairs.filter(|(x, v)| x.len() == v.len()) {
            let place = wanted.entry(bits(&x)).or_insert((x, Vec::new()));
            place.1.extend(v);
        }
        wanted.retain(|_, (x, directions)| directions.len() >= SHARED_DIRECTIONS * x.len());
        let shares = !wanted.is_empty();
        let repeats = wanted.iter().all(|(place, (x, directions))| {
            let known = self.announced.get(place);
            let mut directions = directions.chunks_exact(x.len());
            known.is_some_and(|known| directions.all(|v| known.find(v).is_some()))
        });
        if !repeats {
            let worked_out = wanted
                .into_iter()
                .filter_map(|(place, (x, directions))| {
                    // A refused one is left for `product` to refuse.
                    let products = self.products_along(&x, &directions).ok()?;
                    let left = products.scales.len();
                    let announced = Announced {
                        directions,
                        products,
                        left,
                    };
                    Some((place, announced))
                })
                .collect();
            self.announced = worked_out;
        }
        shares
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        CbePes::directional(self, x, v)
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        Self::batch_shape(xs, n_geom, n_dof)?;
        Ok(self.evaluate(xs, n_geom, n_dof, deriv))
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        let _ = orbit;
        Err(SiError::uncertified(
            crate::error::Uncertified::MissingBound(crate::error::MissingBound::CbeBernsteinHvp),
        ))
    }

    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, 18, "CBE is 18 Cartesian coordinates");
        if deriv < 1 {
            let (e, _) = self.eval_mode(xs, n_geom, 0);
            return PesDeriv {
                energy: e,
                gradient: None,
                hessian: None,
            };
        }
        let (energy, gradient) = self.eval_mode(xs, n_geom, 1);
        PesDeriv {
            energy,
            gradient: Some(gradient),
            hessian: None,
        }
    }
}

#[non_exhaustive]
pub struct CbeFactor {
    pub instanton: Instanton,
    pub kappa: f64,
    pub log_kappa: f64,
    pub action: f64,
    pub phase: f64,
    pub b_int: f64,
    pub raw: f64,
    /// Absolute third-order Hill tail retained by the selected mode window,
    /// and the charge of `orbit_response`. The action's share, the tolerance
    /// of the orbit solve, is not in it.
    pub bar: f64,
    /// What the remaining error of the orbit does to the determinant, the
    /// phase and the rotation.
    pub orbit_response: OrbitResponse,
    pub modes: usize,
    pub nq: usize,
    pub calls: CallCounter,
}

/// Spectral tunneling factor at `temperature` kelvin, the path in bench_cbe_fast.py.
/// Most negative mass-weighted curvature, and every vibrational eigenvalue.
///
/// Eckart translations and rotations are removed by projecting them out of
/// the directional product, not by deleting the smallest eigenvalues of a
/// partial spectrum. Lanczos that stops on an invariant subspace continues
/// in the orthogonal complement until the vibrational space is spanned, so
/// a degenerate pair orthogonal to the first axis is two eigenvalues.
/// The Hessian is not stored.
fn unstable_direction<P: Pes>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    motion: spectral::ExternalMotion,
) -> Result<(Vec<f64>, Vec<f64>, u64), SiError> {
    let modes = saddle_modes(pes, x, masses, motion)?;
    Ok((modes.mode, modes.values, modes.products))
}

/// The saddle's vibrations from [`unstable_direction`]'s Lanczos, with the
/// Ritz vectors kept.
#[derive(Debug, Clone)]
pub(crate) struct SaddleModes {
    /// Cartesian unit vector along the most negative curvature.
    pub mode: Vec<f64>,
    /// Mass-weighted curvatures of the Eckart complement.
    pub values: Vec<f64>,
    /// Mass-weighted orthonormal eigenvectors, one per entry of `values`.
    pub vectors: Vec<Vec<f64>>,
    pub products: u64,
    /// Weyl radius of `values` about the spectrum of the projected exact
    /// Hessian: the surface's reported product roundoff, the measured coupling
    /// between Lanczos blocks, and a backward-error allowance for the
    /// arithmetic. `None` when the products carry no roundoff report.
    pub enclosure: Option<f64>,
}

/// `γ_n = n u/(1 − n u)`, the relative bound of `n` rounded operations.
pub(crate) fn rounding_gamma(operations: usize) -> Result<f64, SiError> {
    let nu = operations as f64 * f64::EPSILON;
    if !nu.is_finite() || nu >= 1.0 {
        return Err(SiError::runtime(
            "the rounding operation count is too large for γ_n",
        ));
    }
    Ok(nu / (1.0 - nu))
}

/// `motion` asks for the Eckart projection of a free molecule, or for the
/// three translations of a periodic cell. A coordinate count divisible by
/// three is not that: a non-Cartesian surface has no rigid zero modes.
pub(crate) fn saddle_modes<P: Pes>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    motion: spectral::ExternalMotion,
) -> Result<SaddleModes, SiError> {
    let d = x.len();
    if d != masses.len() || d == 0 {
        return Err(SiError::value("unstable direction length"));
    }
    let (q, _, _) = spectral::projection_basis(x, masses, motion)?;
    let rank = if q.is_empty() { 0 } else { q.len() / d };
    saddle_modes_locked(pes, x, masses, q, rank)
}

/// Vibrations of `x` with the rigid modes of `symmetry` removed.
///
/// A positive rotation count with three translations selects the Eckart
/// kernel, whose width is those translations plus the rotations that clear
/// the inertia floor, including the two rotations of a linear molecule.
/// Any other translation count with a positive rotation count is
/// [`SiError::Value`]: that kernel is three-dimensional. A translation-only
/// symmetry removes that many Cartesian translations, whatever the total
/// number of coordinates is.
pub(crate) fn saddle_modes_for_symmetry<P: Pes>(
    pes: &mut P,
    x: &[f64],
    masses: &[f64],
    symmetry: crate::rigid::RigidSymmetry,
) -> Result<SaddleModes, SiError> {
    let d = x.len();
    if d != masses.len() || d == 0 {
        return Err(SiError::value("unstable direction length"));
    }
    let (eckart, rank) = if symmetry.rotations > 0 {
        // The Eckart projector in this crate is the three-dimensional kernel.
        // Two translations and one rotation are a planar rigid body, and
        // that kernel is the wrong operator for them.
        if symmetry.translations != 3 {
            return Err(SiError::value(
                "the Eckart kernel is a three-dimensional molecule",
            ));
        }
        let (q, _, _) = spectral::eckart_basis(x, masses)?;
        let rank = if q.is_empty() { 0 } else { q.len() / d };
        (q, rank)
    } else if symmetry.translations == 0 {
        (Vec::new(), 0)
    } else {
        translation_lock(masses, symmetry.translations)?
    };
    saddle_modes_locked(pes, x, masses, eckart, rank)
}

/// The spectrum of the Eckart complement. The surface is a trait object, so one
/// compiled copy serves all surfaces.
fn saddle_modes_locked(
    pes: &mut dyn Pes,
    x: &[f64],
    masses: &[f64],
    eckart: Vec<f64>,
    rank: usize,
) -> Result<SaddleModes, SiError> {
    let d = x.len();
    let target = match d.checked_sub(rank) {
        Some(target) if target > 0 => target,
        _ => {
            return Err(SiError::runtime(
                "the Eckart projection left no vibrational direction",
            ))
        }
    };
    let mut locked: Vec<Vec<f64>> = Vec::new();
    let mut spectrum = Vec::with_capacity(target);
    let mut vectors: Vec<Vec<f64>> = Vec::with_capacity(target);
    let mut best_value: Option<f64> = None;
    let mut best_weighted = vec![0.0; d];
    let mut products = 0u64;
    let reported = pes.has_directional_second_derivative();
    // A mass that is not finite and positive leaves the enclosure undefined.
    let lightest = if masses.iter().all(|m| m.is_finite() && *m > 0.0) {
        masses.iter().fold(f64::INFINITY, |a, m| a.min(*m))
    } else {
        f64::NAN
    };
    // Squared Frobenius norms: product error, block coupling and the Ritz blocks.
    let mut product_error = 0.0_f64;
    let mut coupling = 0.0_f64;
    let mut blocks = 0.0_f64;
    // Largest curvature along a direction so far. What is left of an image is
    // rounding only against this: a curvature has a unit, so no fixed number
    // can tell. A soft or heavy molecule has couplings of 1e-15 atomic units.
    let mut size = 0.0_f64;
    while locked.len() < target {
        let start = vibrational_start(&locked, &eckart, rank, d)?;
        let mut basis = vec![start];
        let mut images: Vec<Vec<f64>> = Vec::new();
        let remaining = target - locked.len();
        loop {
            let j = basis.len() - 1;
            let mut physical = vec![0.0; d];
            for atom in 0..d {
                physical[atom] = basis[j][atom] / masses[atom].sqrt();
            }
            let product = if reported {
                let jet = pes.directional(x, &physical)?;
                // `roundoff` bounds every component of the physical product.
                let column = jet.roundoff() / lightest.sqrt();
                product_error += d as f64 * column * column;
                jet.value
            } else {
                pes.product(x, &physical)?
            };
            products += 1;
            let mut image = vec![0.0; d];
            for atom in 0..d {
                image[atom] = product[atom] / masses[atom].sqrt();
            }
            project_out(&mut image, &eckart, rank);
            images.push(image.clone());
            size = size.max(dot(&image, &image).sqrt());
            let alpha = dot(&basis[j], &image);
            for (slot, value) in image.iter_mut().zip(&basis[j]) {
                *slot -= alpha * value;
            }
            if j > 0 {
                let beta = dot(&basis[j - 1], images[j].as_slice());
                for (slot, value) in image.iter_mut().zip(&basis[j - 1]) {
                    *slot -= beta * value;
                }
            }
            let mut against = locked.clone();
            against.extend(basis.iter().cloned());
            let roundoff = (d as f64) * f64::EPSILON * size;
            let mut norm = dot(&image, &image).sqrt();
            let mut left = norm;
            // The projections have a rounding bar for a unit vector. The second
            // pass is for what the first one uncovers in a vector that was
            // almost inside their span.
            for _ in 0..2 {
                if !(left > roundoff) {
                    break;
                }
                for value in &mut image {
                    *value /= norm;
                }
                crate::galerkin::reorthogonalize(&mut image, &against, &[])?;
                project_out(&mut image, &eckart, rank);
                norm = dot(&image, &image).sqrt();
                left *= norm;
            }
            if !(left > roundoff) || basis.len() == remaining {
                break;
            }
            for value in &mut image {
                *value /= norm;
            }
            basis.push(image);
        }
        let built = basis.len();
        let mut gram = vec![0.0; built * built];
        for j in 0..built {
            for i in 0..built {
                gram[i * built + j] = dot(&basis[i], &images[j]);
            }
        }
        // `(I − Q Qᵀ) A Q` holds every coupling of this block to the rest of
        // the complement.
        for j in 0..built {
            let mut residual = images[j].clone();
            for (i, column) in basis.iter().enumerate() {
                let c = gram[i * built + j];
                for (slot, value) in residual.iter_mut().zip(column) {
                    *slot -= c * value;
                }
            }
            coupling += dot(&residual, &residual);
        }
        blocks += gram.iter().map(|g| g * g).sum::<f64>();
        for i in 0..built {
            for j in (i + 1)..built {
                let mean = 0.5 * (gram[i * built + j] + gram[j * built + i]);
                gram[i * built + j] = mean;
                gram[j * built + i] = mean;
            }
        }
        let (evals, vecs) = crate::linalg::eigh(&gram, built)?;
        if best_value.is_none_or(|value| evals[0] < value) {
            best_value = Some(evals[0]);
            best_weighted.fill(0.0);
            for row in 0..d {
                let mut sum = 0.0;
                for k in 0..built {
                    sum += basis[k][row] * vecs[k * built];
                }
                best_weighted[row] = sum;
            }
        }
        for col in 0..built {
            let mut vector = vec![0.0; d];
            for (k, column) in basis.iter().enumerate() {
                for row in 0..d {
                    vector[row] += column[row] * vecs[k * built + col];
                }
            }
            vectors.push(vector);
        }
        spectrum.extend(evals);
        locked.extend(basis);
    }
    if spectrum.len() != target {
        return Err(SiError::runtime(
            "the vibrational Lanczos subspaces did not cover the complement of Eckart",
        ));
    }
    let shared = largest_overlap(&locked, &eckart, rank);
    if !(shared < LARGEST_OVERLAP) {
        return Err(SiError::runtime(format!(
            "the vibrations are not orthogonal to each other and to the rigid motions: \
             two of them share {shared:.1e}"
        )));
    }
    let mut cartesian = vec![0.0; d];
    let mut norm = 0.0;
    for atom in 0..d {
        cartesian[atom] = best_weighted[atom] / masses[atom].sqrt();
        norm += cartesian[atom] * cartesian[atom];
    }
    norm = norm.sqrt();
    if !(norm > 0.0) {
        return Err(SiError::runtime(
            "the unstable mode has no Cartesian length",
        ));
    }
    for value in &mut cartesian {
        *value /= norm;
    }
    // The product error enters the Ritz blocks and the measured coupling
    // alike; the off-diagonal coupling counts each pair from both sides. The
    // dense eigensolver's backward error is taken as `target² u` of the
    // block norm, beside the `2d` rounded operations of each inner product.
    let enclosure = if reported {
        let arithmetic =
            rounding_gamma(2 * d + target * target + 8)? * (blocks.sqrt() + coupling.sqrt());
        let radius = 2.0 * product_error.sqrt() + (2.0 * coupling).sqrt() + arithmetic;
        radius.is_finite().then_some(radius)
    } else {
        None
    };
    Ok(SaddleModes {
        mode: cartesian,
        values: spectrum,
        vectors,
        products,
        enclosure,
    })
}

fn translation_lock(masses: &[f64], spatial: usize) -> Result<(Vec<f64>, usize), SiError> {
    let d = masses.len();
    if spatial == 0 || d % spatial != 0 {
        return Err(SiError::value(
            "a free molecule needs one coordinate block per atom",
        ));
    }
    let atoms = d / spatial;
    let mut columns = vec![vec![0.0; d]; spatial];
    for axis in 0..spatial {
        for atom in 0..atoms {
            columns[axis][spatial * atom + axis] = masses[spatial * atom].sqrt();
        }
        for earlier in 0..axis {
            let previous = columns[earlier].clone();
            let coeff = previous
                .iter()
                .zip(&columns[axis])
                .map(|(left, right)| left * right)
                .sum::<f64>();
            for (slot, value) in columns[axis].iter_mut().zip(&previous) {
                *slot -= coeff * value;
            }
        }
        let norm = columns[axis]
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() || !(norm > 0.0) {
            return Err(SiError::runtime(
                "a translation generator has no mass-weighted length",
            ));
        }
        for value in &mut columns[axis] {
            *value /= norm;
        }
    }
    let mut packed = vec![0.0; d * spatial];
    for atom in 0..d {
        for mode in 0..spatial {
            packed[atom * spatial + mode] = columns[mode][atom];
        }
    }
    Ok((packed, spatial))
}

/// Overlap of two directions above which the curvatures are not those of the
/// vibrations. That of a complete search is rounding, below `1e-10`.
const LARGEST_OVERLAP: f64 = 1e-8;

/// Largest overlap of a vibration with a rigid motion or with another vibration.
/// NaN where one has no value.
fn largest_overlap(vibrations: &[Vec<f64>], eckart: &[f64], rank: usize) -> f64 {
    let mut largest = 0.0_f64;
    for (k, vibration) in vibrations.iter().enumerate() {
        let rigid = (0..rank).map(|mode| {
            (vibration.iter().enumerate())
                .map(|(row, value)| eckart[row * rank + mode] * value)
                .sum::<f64>()
        });
        let others = vibrations[..k].iter().map(|other| dot(other, vibration));
        for overlap in rigid.chain(others) {
            if overlap.is_nan() {
                return overlap;
            }
            largest = largest.max(overlap.abs());
        }
    }
    largest
}

/// Smallest part of an axis outside the locked vectors that starts a new block. The
/// largest one is above `1/√d`, so there always is one. A smaller part is rounding
/// that the locked vectors left, and scaled to a unit vector it is any direction, a
/// rigid motion too.
pub(crate) const SMALLEST_START: f64 = 1e-3;

fn vibrational_start(
    locked: &[Vec<f64>],
    eckart: &[f64],
    rank: usize,
    d: usize,
) -> Result<Vec<f64>, SiError> {
    for axis in 0..d {
        let mut probe = vec![0.0; d];
        probe[axis] = 1.0;
        project_out(&mut probe, eckart, rank);
        for column in locked {
            let coeff = dot(column, &probe);
            for (slot, value) in probe.iter_mut().zip(column) {
                *slot -= coeff * value;
            }
        }
        let norm = dot(&probe, &probe).sqrt();
        if norm > SMALLEST_START {
            for value in &mut probe {
                *value /= norm;
            }
            return Ok(probe);
        }
    }
    Err(SiError::runtime(
        "the vibrational complement is short of its dimension and every axis is already in the locked subspace",
    ))
}

fn project_out(vector: &mut [f64], eckart: &[f64], rank: usize) {
    let d = vector.len();
    for mode in 0..rank {
        let mut coeff = 0.0;
        for atom in 0..d {
            coeff += eckart[atom * rank + mode] * vector[atom];
        }
        for atom in 0..d {
            vector[atom] -= coeff * eckart[atom * rank + mode];
        }
    }
}

/// Unstable curvature and the stable vibrations, multiplicity included.
///
/// `spectrum` is already the complement of the Eckart projection. The most
/// negative entry is the reaction coordinate. Every other entry is a stable
/// vibration: a degenerate pair is two of them, and neither is dropped to
/// make up an Eckart count.
fn partition_vibrations(spectrum: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
    if spectrum.is_empty() {
        return Err(SiError::runtime("the saddle spectrum has no vibration"));
    }
    let mut vib = spectrum.to_vec();
    vib.sort_by(|left, right| left.total_cmp(right));
    let unstable = vib[0];
    if !(unstable < 0.0) {
        return Err(SiError::runtime(
            "the saddle spectrum has no negative curvature",
        ));
    }
    let scale = spectrum
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let rounding = (spectrum.len() as f64) * f64::EPSILON * scale;
    let mut stable = Vec::with_capacity(vib.len() - 1);
    for frequency2 in vib.iter().skip(1) {
        if !(*frequency2 > rounding) {
            return Err(SiError::runtime(format!(
                "a mode {frequency2:.6e} left after the Eckart projection is not a stable vibration; rounding {rounding:.6e}"
            )));
        }
        stable.push(*frequency2);
    }
    Ok((unstable, stable))
}

pub fn spectral_kappa<P: Pes>(
    pes: &mut P,
    x_ts: &[f64],
    e_ts: f64,
    temperature: f64,
) -> Result<CbeFactor, SiError> {
    spectral_kappa_from(pes, x_ts, e_ts, temperature, None)
}

/// The same factor, with the fluctuation grid started at `nq_start` samples
/// instead of `fluctuation_nq`. A grid too coarse for the Hill window is
/// doubled as before, so a small start only saves Hessians when it passes.
pub fn spectral_kappa_from<P: Pes>(
    pes: &mut P,
    x_ts: &[f64],
    e_ts: f64,
    temperature: f64,
    nq_start: Option<usize>,
) -> Result<CbeFactor, SiError> {
    spectral_kappa_seeded(
        pes,
        x_ts,
        e_ts,
        temperature,
        nq_start,
        None,
        0,
        None,
        &orbit::OrbitOptions::default(),
        &hill::HillOptions::default(),
    )
}

/// The same factor, with the orbit continued in beta from `seed`: a converged
/// orbit's coefficients, its cosine count and its temperature in kelvin.
/// Without a seed the orbit starts from the saddle.
pub fn spectral_kappa_seeded<P: Pes>(
    pes: &mut P,
    x_ts: &[f64],
    e_ts: f64,
    temperature: f64,
    nq_start: Option<usize>,
    seed: Option<(&[f64], usize, f64)>,
    surrogate_passes: usize,
    tolerance: Option<f64>,
    options: &orbit::OrbitOptions,
    hill: &hill::HillOptions,
) -> Result<CbeFactor, SiError> {
    hill.check()?;
    let masses = masses();
    let mut counter = CallCounter::default();
    pes.set_phase(Phase::Saddle);
    let (mode, spectrum, _) = unstable_direction(
        pes,
        x_ts,
        &masses,
        spectral::ExternalMotion::Molecule { linear: false },
    )?;
    let curvature = pes.directional(x_ts, &mode)?;
    if curvature.value.len() != mode.len() {
        return Err(SiError::value("the saddle product does not match the mode"));
    }
    let mut rayleigh = 0.0;
    for (component, slope) in mode.iter().zip(&curvature.value) {
        rayleigh += component * slope;
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let tol = tolerance.unwrap_or_else(|| hill.action_tolerance());
    pes.set_phase(Phase::Orbit);
    // The same cosine acceptance as the uniform route, so both routes give
    // the same orbit from the same saddle.
    let options = orbit_options_for_spectrum(options, &spectrum, hill);
    let orbit_seed = match seed {
        Some((coeff, k, t_from)) => orbit::OrbitSeed::OrbitAt {
            coeff,
            k,
            beta_from: 1.0 / (KB_DEFAULT * t_from),
        },
        None => orbit::OrbitSeed::Saddle {
            x_ts,
            rayleigh,
            mode: &mode,
        },
    };
    let inst = if surrogate_passes == 0 {
        orbit::solve_orbit_with(
            &orbit_seed,
            &orbit::OrbitFrame {
                masses: &masses,
                motion: spectral::ExternalMotion::Molecule { linear: false },
            },
            e_ts,
            beta,
            pes,
            &mut counter,
            tol,
            &options,
        )?
    } else {
        let (surrogate, gmax) = orbit::surrogate_orbit(
            &orbit_seed,
            &masses,
            spectral::ExternalMotion::Molecule { linear: false },
            e_ts,
            beta,
            pes,
            &mut counter,
            tol,
            surrogate_passes,
            &options,
            |_, _, _| {},
        )?;
        if gmax <= tol {
            surrogate
        } else {
            // Above tolerance the surrogate is not certified. The direct
            // solve certifies the orbit it returns.
            orbit::solve_orbit_with(
                &orbit::OrbitSeed::Orbit {
                    coeff: &surrogate.coeff,
                    k: surrogate.k_count,
                },
                &orbit::OrbitFrame {
                    masses: &masses,
                    motion: spectral::ExternalMotion::Molecule { linear: false },
                },
                e_ts,
                beta,
                pes,
                &mut counter,
                tol,
                &options,
            )?
        }
    };
    let found =
        usize::try_from(inst.index).map_err(|_| SiError::runtime("the orbit index is negative"))?;
    if found != 1 {
        return Err(SiError::index(1, found));
    }
    let mut nq = nq_start.unwrap_or_else(|| orbit::fluctuation_nq(inst.k_count));
    pes.set_phase(Phase::Hill);
    let scored = loop {
        match score_at(
            pes,
            &inst.coeff,
            inst.k_count,
            beta,
            &masses,
            x_ts,
            e_ts,
            &spectrum,
            &mut counter,
            nq,
            Some((&inst.correction, tol)),
            hill.logdet_tolerance(),
        ) {
            Ok(s) => break s,
            Err(SiError::Coarse(_)) => {
                nq *= 2;
                if nq > 1 << 20 {
                    return Err(SiError::coarse("CBE window did not fit"));
                }
            }
            Err(e) => return Err(e),
        }
    };
    Ok(CbeFactor {
        instanton: inst,
        kappa: scored.kappa,
        log_kappa: scored.log_kappa,
        action: scored.action,
        phase: scored.phase,
        b_int: scored.b_int,
        raw: scored.raw,
        bar: scored.bar,
        orbit_response: scored.orbit_response,
        modes: scored.modes,
        nq,
        calls: counter,
    })
}

/// Full ln kappa on CBE: the cosine orbit, the kink prefactor, the phase,
/// the stable saddle vibrations, and the rotational piece of the molecular factor.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CbeLnKappa {
    /// Uniform cosine coefficients, ordered by mode then coordinate.
    pub coeff: Vec<f64>,
    pub k_count: usize,
    pub log_kappa: f64,
    pub bar: f64,
    /// Geometries at which the surface gave an energy, alone or with its
    /// gradient. `orbit_forces` and `action_forces` count the gradients.
    pub forces: u64,
    /// Every directional product: those of the saddle, the orbit and the
    /// Hill grid below, and those of `orbit_response`. When the orbit was
    /// solved again for its determinant, also those of the first determinant.
    pub hvps: u64,
    pub products: u64,
    pub nodes: usize,
    pub d: usize,
    pub action: f64,
    pub log_det: f64,
    /// `½ ln(2π B)`.
    pub phase: f64,
    pub log_rot: f64,
    pub log_2sinh: f64,
    /// Gradients spent in the orbit Newton, including the amplitude scan.
    pub orbit_forces: u64,
    /// Gradients at the nodes of the action, and between them and the saddle.
    pub action_forces: u64,
    /// Directional products in the orbit Newton.
    pub orbit_hvps: u64,
    /// Lanczos products that built the saddle vibration spectrum.
    pub saddle_hvps: u64,
    /// Products used to evaluate the unstable-mode Rayleigh quotient.
    pub rayleigh_hvps: u64,
    /// Directional products on the single Hill grid.
    pub hill_final_hvps: u64,
    /// What the remaining error of the orbit does to the determinant, the
    /// phase and the rotation. `bar` contains its charge.
    pub orbit_response: OrbitResponse,
    /// The part of `bar` that [`crate::ColdRate::energy_bar`] describes.
    pub energy_bar: Option<f64>,
    /// Newton steps of the orbit solve, in the order taken. Diagnostics only:
    /// no field above reads this record.
    pub newton: Vec<NewtonIterate>,
}

impl CbeLnKappa {
    /// The per-iteration Newton record of the orbit solve.
    pub fn newton_history(&self) -> &[NewtonIterate] {
        &self.newton
    }
}

/// Full CBE rate assembled on one prescribed uniform Hill grid.
#[derive(Debug, Clone)]
pub struct CbeHillGrid {
    pub log_kappa: f64,
    /// Error of the determinant alone. The response of the rate to the error
    /// of the orbit is not part of it, so it certifies no rate.
    pub bar: f64,
    pub action: f64,
    pub log_det: f64,
    pub phase: f64,
    pub modes: usize,
    pub nodes: usize,
    pub energy_evaluations: u64,
    pub hvps: u64,
}

/// Score a converged CBE orbit on exactly `nodes` uniform times.
///
/// This is the fixed-grid counterpart of [`spectral_kappa_seeded`]. It does
/// not alter or re-solve the orbit, so a sequence of calls isolates the Hill
/// quadrature tail from orbit convergence. Its bar leaves the error of the
/// orbit out: coefficients alone do not say how far the solution is.
pub fn cbe_hill_grid<P: Pes>(
    pes: &mut P,
    x_ts: &[f64],
    e_ts: f64,
    temperature: f64,
    coeff: &[f64],
    k_count: usize,
    nodes: usize,
) -> Result<CbeHillGrid, SiError> {
    let masses = masses();
    if x_ts.len() != masses.len() || coeff.len() != k_count * masses.len() {
        return Err(SiError::value(
            "the fixed CBE Hill grid does not match the orbit",
        ));
    }
    let mut counter = CallCounter::default();
    pes.set_phase(Phase::Saddle);
    let (_, spectrum, saddle_hvps) = unstable_direction(
        pes,
        x_ts,
        &masses,
        spectral::ExternalMotion::Molecule { linear: false },
    )?;
    let beta = 1.0 / (KB_DEFAULT * temperature);
    pes.set_phase(Phase::Hill);
    let scored = score_at(
        pes,
        coeff,
        k_count,
        beta,
        &masses,
        x_ts,
        e_ts,
        &spectrum,
        &mut counter,
        nodes,
        None,
        hill::logdet_tolerance(),
    )?;
    let hill_hvps = (nodes / 2 + 1) as u64 * masses.len() as u64;
    let hvps = saddle_hvps
        .checked_add(hill_hvps)
        .ok_or_else(|| SiError::runtime("fixed CBE Hill product count overflowed"))?;
    Ok(CbeHillGrid {
        log_kappa: scored.log_kappa,
        bar: scored.bar,
        action: scored.action,
        log_det: scored.raw,
        phase: scored.phase,
        modes: scored.modes,
        nodes,
        energy_evaluations: counter.energy,
        hvps,
    })
}

pub fn cbe_ln_kappa<P: Pes>(
    pes: &mut P,
    x_ts: &[f64],
    e_ts: f64,
    temperature: f64,
) -> Result<CbeLnKappa, SiError> {
    uniform_ln_kappa(
        pes,
        &crate::ColdSystem {
            masses: &masses(),
            x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        },
        temperature,
    )
}

/// Unchirped cosine orbit and bordered Hill fluctuation ratio.
/// A fixed environment has only the imaginary-time phase zero mode.
pub fn uniform_ln_kappa<P: Pes>(
    pes: &mut P,
    system: &crate::ColdSystem<'_>,
    temperature: f64,
) -> Result<CbeLnKappa, SiError> {
    uniform_ln_kappa_with_orbit(pes, system, temperature, |_, _| Ok(()))
}

/// Observe the unchirped path before evaluating its Hill determinant.
/// Where the determinant asks for a smaller residual, [`CbeLnKappa::coeff`]
/// holds the orbit that was solved again and not the one observed here.
pub fn uniform_ln_kappa_with_orbit<P: Pes>(
    pes: &mut P,
    system: &crate::ColdSystem<'_>,
    temperature: f64,
    observe: impl FnOnce(&[f64], usize) -> Result<(), SiError>,
) -> Result<CbeLnKappa, SiError> {
    uniform_ln_kappa_refined(pes, system, temperature, 0, None, observe)
}

/// The uniform rate with the orbit Jacobian's Hessians left unused, so the
/// Hill stage measures every node.
#[cfg(test)]
pub(crate) fn uniform_ln_kappa_dropping_hessians<P: Pes>(
    pes: &mut P,
    system: &crate::ColdSystem<'_>,
    temperature: f64,
) -> Result<CbeLnKappa, SiError> {
    rate_on_uniform_orbit(
        pes,
        system,
        temperature,
        0,
        None,
        &orbit::OrbitOptions::default(),
        &hill::HillOptions::default(),
        |_, _| Ok(()),
        true,
    )
}

/// How often a uniform rate doubles its Hill grid when no cutoff fits below
/// the Nyquist index. [`hill_grid`] starts from the bandwidth of the orbit, so
/// a Hessian that asks for more than this is not smooth along it.
const HILL_GRID_DOUBLINGS: u32 = 3;

/// Twice the largest saddle eigenvalue bounds the curvature along the orbit
/// when [`hill::HillOptions::two_grid`] is on. The switch off forces the bound off.
fn orbit_options_for_spectrum(
    options: &orbit::OrbitOptions,
    spectrum: &[f64],
    hill: &hill::HillOptions,
) -> orbit::OrbitOptions {
    let mut options = *options;
    if hill.two_grid {
        let largest = spectrum
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        options.two_grid_curvature = Some(2.0 * largest);
    } else {
        options.two_grid_curvature = None;
    }
    options
}

/// Solve at a requested cosine floor, optionally starting from a measured even orbit.
pub fn uniform_ln_kappa_refined<P: Pes>(
    pes: &mut P,
    system: &crate::ColdSystem<'_>,
    temperature: f64,
    minimum_cosines: usize,
    seed: Option<(&[f64], usize)>,
    observe: impl FnOnce(&[f64], usize) -> Result<(), SiError>,
) -> Result<CbeLnKappa, SiError> {
    uniform_ln_kappa_refined_with(
        pes,
        system,
        temperature,
        minimum_cosines,
        seed,
        &orbit::OrbitOptions::default(),
        &hill::HillOptions::default(),
        observe,
    )
}

/// [`uniform_ln_kappa_refined`] with a choice of how its orbit solves spend
/// their work and of the Hill route.
#[allow(clippy::too_many_arguments)]
pub fn uniform_ln_kappa_refined_with<P: Pes>(
    pes: &mut P,
    system: &crate::ColdSystem<'_>,
    temperature: f64,
    minimum_cosines: usize,
    seed: Option<(&[f64], usize)>,
    options: &orbit::OrbitOptions,
    hill: &hill::HillOptions,
    observe: impl FnOnce(&[f64], usize) -> Result<(), SiError>,
) -> Result<CbeLnKappa, SiError> {
    rate_on_uniform_orbit(
        pes,
        system,
        temperature,
        minimum_cosines,
        seed,
        options,
        hill,
        once(observe),
        false,
    )
}

/// `observe` for the first orbit only.
fn once(
    observe: impl FnOnce(&[f64], usize) -> Result<(), SiError>,
) -> impl FnMut(&[f64], usize) -> Result<(), SiError> {
    let mut observe = Some(observe);
    move |coeff, k_count| {
        observe
            .take()
            .map_or(Ok(()), |observe| observe(coeff, k_count))
    }
}

/// [`uniform_ln_kappa_refined_with`] from the saddle, for a caller that uses
/// the orbit beside the rate. `observe` is called again when the orbit is
/// solved again. Its last call has the orbit of the returned rate, or the one
/// that was refused.
pub(crate) fn uniform_ln_kappa_watched<P: Pes>(
    pes: &mut P,
    system: &crate::ColdSystem<'_>,
    temperature: f64,
    hill: &hill::HillOptions,
    observe: impl FnMut(&[f64], usize) -> Result<(), SiError>,
) -> Result<CbeLnKappa, SiError> {
    rate_on_uniform_orbit(
        pes,
        system,
        temperature,
        0,
        None,
        &orbit::OrbitOptions::default(),
        hill,
        observe,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn rate_on_uniform_orbit<P: Pes>(
    pes: &mut P,
    system: &crate::ColdSystem<'_>,
    temperature: f64,
    minimum_cosines: usize,
    seed: Option<(&[f64], usize)>,
    options: &orbit::OrbitOptions,
    hill: &hill::HillOptions,
    mut observe: impl FnMut(&[f64], usize) -> Result<(), SiError>,
    drop_hessians: bool,
) -> Result<CbeLnKappa, SiError> {
    hill.check()?;
    if minimum_cosines > orbit::COSINE_LIMIT {
        return Err(SiError::value("requested orbit exceeds the cosine limit"));
    }
    let crate::ColdSystem {
        masses, x_ts, e_ts, ..
    } = *system;
    let d = masses.len();
    if x_ts.len() != d {
        return Err(SiError::value("saddle and mass dimensions disagree"));
    }
    // A declared plane or periodic cell is not the three-dimensional frame
    // this entry counts. Removing that count reaches a non-finite log-det.
    if let Some(spatial) = pes.spatial_dimension() {
        if spatial != 3 {
            let surface_periodic = pes.periodic();
            if system.periodic != surface_periodic || (system.molecule && !system.periodic) {
                return Err(SiError::FrameMismatch {
                    molecule: system.molecule,
                    periodic: system.periodic,
                    surface_periodic,
                });
            }
            if surface_periodic || spatial == 2 {
                return Err(SiError::runtime(
                    "a uniform rate has no sector for a declared plane or periodic cell",
                ));
            }
        }
    }
    // `cold::system_motion` gives `periodic` precedence over `molecule` when
    // both flags are set, matching `spectral::external_motion` and the cold
    // rate path.
    let motion = crate::cold::system_motion(system)?;
    let n_remove = if matches!(motion, spectral::ExternalMotion::None) {
        1
    } else {
        let atoms = spectral::cartesian_atoms(d).ok_or_else(|| {
            SiError::value("Cartesian rigid modes require three coordinates per atom")
        })?;
        spectral::rigid_modes(motion, atoms).with_phase()
    };
    let mut counter = CallCounter::default();
    pes.set_phase(Phase::Saddle);
    let (mode, spectrum, saddle_products) = unstable_direction(pes, x_ts, masses, motion)?;
    let mut rayleigh_calls = CallCounter::default();
    let curvature = pes.product(x_ts, &mode)?;
    rayleigh_calls.add_products(1);
    if curvature.len() != mode.len() {
        return Err(SiError::value("the saddle product does not match the mode"));
    }
    let mut rayleigh = 0.0;
    for (component, slope) in mode.iter().zip(&curvature) {
        rayleigh += component * slope;
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let tol = hill.action_tolerance();
    let log_2sinh = saddle_log_2sinh(&spectrum, beta)?;
    pes.set_phase(Phase::Orbit);
    // The two-grid acceptance needs a curvature bound along the orbit. The
    // saddle spectrum is the one at hand; the factor covers geometries whose
    // curvature exceeds it. The caller enables the test.
    let options = orbit_options_for_spectrum(options, &spectrum, hill);
    let frame = orbit::OrbitFrame { masses, motion };
    let correct = |coeff: &[f64], k: usize, pes: &mut P, counter: &mut CallCounter| {
        let floor = minimum_cosines.max(k);
        if k == 0 || floor > orbit::COSINE_LIMIT || k.checked_mul(d) != Some(coeff.len()) {
            return Err(SiError::value("invalid seed basis or coefficient count"));
        }
        let mut lifted = coeff.to_vec();
        lifted.resize(floor * d, 0.0);
        orbit::solve_orbit_with(
            &orbit::OrbitSeed::Orbit {
                coeff: &lifted,
                k: floor,
            },
            &frame,
            e_ts,
            beta,
            pes,
            counter,
            tol,
            &options,
        )
    };
    let inst = if let Some((coeff, k)) = seed {
        correct(coeff, k, pes, &mut counter)?
    } else {
        let initial = orbit::solve_orbit_with(
            &orbit::OrbitSeed::Saddle {
                x_ts,
                rayleigh,
                mode: &mode,
            },
            &frame,
            e_ts,
            beta,
            pes,
            &mut counter,
            tol,
            &options,
        )?;
        if initial.k_count < minimum_cosines {
            correct(&initial.coeff, initial.k_count, pes, &mut counter)?
        } else {
            initial
        }
    };
    let mut inst = inst;
    if drop_hessians {
        inst.hessians = None;
    }
    observe(&inst.coeff, inst.k_count)?;
    let setting = UniformSetting {
        masses,
        x_ts,
        e_ts,
        motion,
        n_remove,
        beta,
        log_2sinh,
        spectrum_products: saddle_products,
        rayleigh_products: rayleigh_calls.hessian,
    };
    require_index_one(&inst)?;
    let mut calls = CallTally::<dyn Pes>::new(&mut *pes);
    let first = uniform_rate_on_orbit(&setting, &inst, counter, &mut calls, hill);
    let share = match &first {
        Ok(rate) if rate.orbit_response.charge() <= tol => return first,
        Ok(rate) => ORBIT_CHARGE_FRACTION * tol / rate.orbit_response.charge(),
        Err(error) if orbit_hides_index(error) => f64::EPSILON,
        Err(_) => return first,
    };
    // The determinant answers the residual of the orbit in proportion, so the
    // same grid is solved once more to a smaller residual.
    let (geometries, products) = (calls.geometries, calls.products);
    counter.energy += geometries;
    let orbit_gradients = counter.gradient;
    calls.set_phase(Phase::Orbit);
    let second = orbit::tighten_orbit(
        inst,
        &frame,
        beta,
        &mut calls,
        &mut counter,
        share,
        &options,
    )
    .and_then(|mut tighter| {
        if drop_hessians {
            tighter.hessians = None;
        }
        observe(&tighter.coeff, tighter.k_count)?;
        require_index_one(&tighter)?;
        uniform_rate_on_orbit(&setting, &tighter, counter, &mut calls, hill)
    });
    // All gradients since the first orbit that the solves did not take.
    let action_forces = calls.gradients - (counter.gradient - orbit_gradients);
    match (first, second) {
        (_, Ok(mut rate)) => {
            rate.action_forces = action_forces;
            rate.hvps += products;
            Ok(rate)
        }
        // The bar of the first rate already holds the charge for its orbit. A
        // smaller residual that shows another index speaks against that rate.
        (Ok(mut rate), Err(error)) if !matches!(error, SiError::Index { .. }) => {
            eprintln!("the tighter orbit gave no rate, the first one stands: {error}");
            observe(&rate.coeff, rate.k_count)?;
            rate.forces += calls.geometries - geometries;
            rate.hvps += calls.products - products;
            rate.orbit_forces = counter.gradient;
            rate.action_forces = action_forces;
            rate.orbit_hvps = counter.hessian;
            Ok(rate)
        }
        (_, Err(error)) => Err(error),
    }
}

/// Share of the action tolerance that the charge of a tightened orbit aims at.
const ORBIT_CHARGE_FRACTION: f64 = 1e-2;

/// Whether the determinant failed on an eigenvalue that is smaller than what
/// the residual of the orbit does to it. An index above one is not of this
/// kind: a bent orbit lies elsewhere.
fn orbit_hides_index(error: &SiError) -> bool {
    match error {
        SiError::Index { found, .. } => *found == 0,
        SiError::Runtime(reason) => reason == SIGN_OPEN,
        _ => false,
    }
}

fn require_index_one(inst: &Instanton) -> Result<(), SiError> {
    let found =
        usize::try_from(inst.index).map_err(|_| SiError::runtime("the orbit index is negative"))?;
    if found != 1 {
        return Err(SiError::index(1, found));
    }
    Ok(())
}

/// A uniform rate after its saddle stage.
struct UniformSetting<'a> {
    masses: &'a [f64],
    x_ts: &'a [f64],
    e_ts: f64,
    motion: spectral::ExternalMotion,
    /// Zero modes of the fluctuation operator, the phase included.
    n_remove: usize,
    beta: f64,
    /// Sum of `ln 2 sinh(beta omega / 2)` over the stable saddle vibrations.
    log_2sinh: f64,
    /// Lanczos products of the saddle spectrum.
    spectrum_products: u64,
    /// Products of the Rayleigh quotient along the unstable mode.
    rayleigh_products: u64,
}

/// The rate on a solved orbit. `counter` holds what the solve has spent.
fn uniform_rate_on_orbit<P: Pes>(
    setting: &UniformSetting<'_>,
    inst: &Instanton,
    mut counter: CallCounter,
    pes: &mut P,
    hill: &hill::HillOptions,
) -> Result<CbeLnKappa, SiError> {
    let UniformSetting {
        masses,
        x_ts,
        e_ts,
        motion,
        n_remove,
        beta,
        log_2sinh,
        ..
    } = *setting;
    let d = masses.len();
    let tol = hill.action_tolerance();
    let eta = hill.logdet_tolerance();
    pes.set_phase(Phase::Hill);
    // The mean-curvature kink keeps only the path-averaged eigenvalues, so it
    // misses the Fourier coupling of W(τ). The Hill matrix is that coupling.
    // Mode k of that matrix couples through Fourier weight 2k, which the DFT
    // resolves only for nq > 4k. The grid is the power of two that covers
    // four samples per cosine the orbit's kinetic tail still carries.
    let orbit_forces = counter.gradient;
    let orbit_hvps = counter.hessian;
    let hill_start = std::time::Instant::now();
    let mut nq = hill_grid(&inst.coeff, inst.k_count, d, masses, beta, tol)?;
    let hill_orbit = hill::HillOrbit {
        coeff: &inst.coeff,
        k_count: inst.k_count,
        masses,
        beta,
        n_remove,
    };
    // The bordered Jacobian of the final orbit index measured Hessians at
    // τ_t = β t / (2m) on this orbit. Node j of an n-point Hill grid sits at
    // β j / n, so it is one of those when 2m j is a multiple of n.
    let kept = if hill.hessian_reuse {
        inst.hessians.as_ref().and_then(|measured| {
            measured
                .matches(&inst.coeff, inst.k_count, beta)
                .then(|| (measured.m, measured.columns.clone()))
        })
    } else {
        None
    };
    let node_hessians = |pes: &mut P,
                         n: usize,
                         nodes: &[usize]|
     -> Result<(Vec<f64>, usize), SiError> {
        let block = d * d;
        let mut out = vec![0.0; nodes.len() * block];
        let mut missing_at = Vec::new();
        let mut missing = Vec::new();
        for (place, &j) in nodes.iter().enumerate() {
            let source = kept.as_ref().and_then(|(m, columns)| {
                let scaled = j * 2 * m;
                (scaled % n == 0 && scaled / n <= *m).then(|| (scaled / n, columns))
            });
            match source {
                Some((t, columns)) => {
                    for row in 0..d {
                        for column in 0..d {
                            out[place * block + row * d + column] = 0.5
                                * (columns[(t * d + row) * d + column]
                                    + columns[(t * d + column) * d + row]);
                        }
                    }
                }
                None => {
                    missing_at.push(place);
                    missing.push(j);
                }
            }
        }
        if !missing.is_empty() {
            let fresh =
                spectral::hessians_at_nodes(&inst.coeff, inst.k_count, beta, d, pes, n, &missing)?;
            for (slot, place) in missing_at.iter().enumerate() {
                out[place * block..(place + 1) * block]
                    .copy_from_slice(&fresh[slot * block..(slot + 1) * block]);
            }
        }
        Ok((out, missing.len()))
    };
    let block = d * d;
    let on_grid = |values: &[f64], n: usize, nq: usize| {
        if n == nq {
            spectral::mass_weighted_full(values, nq, masses)
        } else {
            let between = spectral::interpolate_even_samples(values, n, nq, block);
            spectral::mass_weighted_full(&between, nq, masses)
        }
    };
    // Nested grids n | nq: the Hessians of a grid are every (n/m)-th node of
    // the next finer one, so a refinement measures only the new midpoints.
    let interpolate = hill.interpolation && nq >= 32;
    let accept = 0.25 * hill.target();
    let finest = nq << HILL_GRID_DOUBLINGS;
    let mut n = if interpolate { nq / 4 } else { nq };
    let half: Vec<usize> = (0..=n / 2).collect();
    let (mut fine, mut measured_nodes) = node_hessians(&mut *pes, n, &half)?;
    let mut forces_checked = false;
    let mut bordered = |pes: &mut P, w: &[f64], nq: usize, modes: Option<usize>| {
        let leak = hill::translation_level(
            pes,
            &hill_orbit,
            w,
            nq,
            eta,
            &mut counter,
            &mut forces_checked,
        )?;
        hill::hill_log_ratio_on_orbit(&hill_orbit, w, nq, modes, true, eta, leak)
    };
    let mut refined = false;
    let mut coarser: Option<hill::HillRatio> = None;
    let mut interpolation_error = 0.0_f64;
    let (mut ratio, mut samples) = loop {
        let samples = on_grid(&fine, n, nq);
        // The samples are compared with those of half as many nodes. That also
        // holds once every node of the grid is measured: where the curvature
        // has a corner, the grid itself is still too coarse.
        let pair = bordered(pes, &samples, nq, None).and_then(|ratio| {
            let before = if !hill.interpolation {
                None
            } else if coarser.is_some() {
                coarser.take()
            } else {
                let every_other: Vec<f64> =
                    fine.chunks(block).step_by(2).flatten().copied().collect();
                Some(bordered(pes, &on_grid(&every_other, n / 2, nq), nq, None)?)
            };
            Ok((ratio, before))
        });
        match pair {
            Ok((ratio, None)) => break (ratio, samples),
            Ok((ratio, Some(before))) => {
                let change = (ratio.raw - before.raw).abs();
                let settled = change <= accept && ratio.n_negative_kept == before.n_negative_kept;
                if settled || n >= finest {
                    interpolation_error = change;
                    break (ratio, samples);
                }
                if n == nq {
                    nq *= 2;
                    refined = true;
                } else {
                    coarser = Some(ratio);
                }
            }
            // The cutoff needs modes that this grid does not resolve.
            Err(SiError::Coarse(_)) if nq < finest => {
                nq *= 2;
                coarser = None;
                if interpolate {
                    continue;
                }
            }
            Err(error) => return Err(error),
        }
        // Measure only the midpoints and interleave them with the Hessians
        // already taken.
        let odd: Vec<usize> = (1..n).step_by(2).collect();
        let (midpoints, fresh) = node_hessians(&mut *pes, 2 * n, &odd)?;
        measured_nodes += fresh;
        let mut merged = Vec::with_capacity((n + 1) * block);
        for j in 0..=n {
            let from = if j % 2 == 0 { &fine } else { &midpoints };
            merged.extend_from_slice(&from[(j / 2) * block..(j / 2 + 1) * block]);
        }
        fine = merged;
        n *= 2;
    };
    // A curvature that needed a finer grid may have a corner. Its harmonics fall
    // so slowly that the estimate of what the mode cutoff leaves out is too
    // small, so twice the modes measure it. That takes no new Hessian.
    let mut cutoff_error = 0.0_f64;
    for _ in 0..if refined { HILL_GRID_DOUBLINGS } else { 0 } {
        let modes = 2 * ratio.modes;
        // Mode `k` couples through weight `2k`, which needs `nq > 4k`.
        nq = nq.max((4 * modes + 1).next_power_of_two());
        let wider = on_grid(&fine, n, nq);
        let next = bordered(pes, &wider, nq, Some(modes))?;
        cutoff_error = (next.raw - ratio.raw).abs();
        let settled = cutoff_error <= accept && next.n_negative_kept == ratio.n_negative_kept;
        ratio = next;
        samples = wider;
        if settled {
            break;
        }
    }
    if std::env::var("SI_PROFILE_HILL").is_ok() {
        eprintln!(
            "HILL nq={nq} modes={} matrix={} elapsed={:.3}s",
            ratio.modes,
            d * (2 * ratio.modes + 1),
            hill_start.elapsed().as_secs_f64()
        );
        for sector in &ratio.sectors {
            eprintln!(
                "HILL sector rows={} eliminated={} widest={} flops={:.3e} dropped={:.2e} \
                 rounding={:.2e}",
                sector.rows,
                sector.eliminated,
                sector.widest,
                sector.flops,
                sector.dropped,
                sector.rounding
            );
        }
    }
    let det_products = measured_nodes as u64 * d as u64;
    // The fluctuation operator supplying the prefactor must retain exactly one
    // negative eigenvalue after bordering out the physical zero modes.
    if ratio.n_negative_kept != 1 {
        return Err(SiError::index(1, ratio.n_negative_kept));
    }
    let log_det = ratio.raw;
    let det_bar = ratio.third_order.abs();
    let det_nodes = nq;
    let hill_final = det_products;
    let tau: Vec<f64> = (0..nq).map(|i| i as f64 * beta / nq as f64).collect();
    let path = spectral::cosine_path(&inst.coeff, inst.k_count, d, beta, &tau);
    let energies = pes.evaluate(&path, nq, d, 1);
    counter.add(nq, 0);
    // The first half of the period holds the nodes `τ = β φ / 2π`.
    let nodes = nq / 2 + 1;
    let mut velocity =
        spectral::cosine_velocity(&inst.coeff, inst.k_count, d, beta, &tau[..nodes])?;
    for v in &mut velocity {
        *v *= beta / (2.0 * spectral::PI);
    }
    let gradient = energies
        .gradient
        .as_deref()
        .and_then(|gradient| gradient.get(..nodes * d))
        .ok_or_else(energy_fit::no_gradient)?;
    let mismatch = energy_fit::along(&energies.energy[..nodes], gradient, &velocity)?;
    let link_forces = energy_fit::from_saddle(
        pes,
        (x_ts, e_ts),
        &path[..nodes * d],
        &energies.energy[..nodes],
        gradient,
    )?;
    counter.add(link_forces as usize, 0);
    let mut sum = 0.0;
    for energy in &energies.energy {
        sum += energy - e_ts;
    }
    let (kinetic, b_int) = spectral::kinetic_integrals(&inst.coeff, inst.k_count, d, beta, &masses);
    let action = sum * (beta / nq as f64) + kinetic;
    let phase = spectral::thermal_phase(b_int)?;
    let log_rot = if let spectral::ExternalMotion::Molecule { linear } = motion {
        rotational_piece(&path, nq, masses, x_ts, linear)?
    } else {
        0.0
    };
    let log_kappa = log_det + phase + log_rot + log_2sinh - action;
    if !log_kappa.is_finite() {
        return Err(SiError::runtime("uniform ln kappa was not finite"));
    }
    let bar = det_bar + interpolation_error + cutoff_error + tol;
    let orbit_response = orbit_response(
        &hill_orbit,
        &inst.correction,
        &HillSamples {
            w: &samples,
            nq,
            modes: ratio.modes,
        },
        bar,
        pes,
    )?;
    let hvps = counter
        .hessian
        .checked_add(det_products)
        .and_then(|total| total.checked_add(setting.spectrum_products))
        .and_then(|total| total.checked_add(setting.rayleigh_products))
        .and_then(|total| total.checked_add(orbit_response.products))
        .ok_or_else(|| SiError::runtime("CBE HVP count overflowed"))?;
    let bar = bar + orbit_response.charge();
    let energy_bar = energy_fit::charge(beta * mismatch, bar);
    Ok(CbeLnKappa {
        coeff: inst.coeff.clone(),
        k_count: inst.k_count,
        log_kappa,
        bar: bar + energy_bar.unwrap_or(0.0),
        forces: counter.energy,
        hvps,
        products: det_products,
        nodes: det_nodes,
        d,
        action,
        log_det,
        phase,
        log_rot,
        log_2sinh,
        orbit_forces,
        action_forces: nq as u64 + link_forces,
        orbit_hvps,
        saddle_hvps: setting.spectrum_products,
        rayleigh_hvps: setting.rayleigh_products,
        hill_final_hvps: hill_final,
        orbit_response,
        energy_bar,
        newton: inst.newton.clone(),
    })
}

/// Uniform Hill grid from the orbit's kinetic spectrum.
///
/// Cosine `k` contributes `2 sqrt(m) (2πk/β)^2 (β/2) |c|` to the Galerkin
/// residual. The highest `k` still above `tol` is the bandwidth the tail
/// test kept. That cosine couples to itself through Fourier weight `2k`,
/// and the DFT returns harmonic `2k` rather than its alias only when
/// `nq > 4 * (2k)`. The grid is the power of two that satisfies that.
pub fn hill_grid(
    coeff: &[f64],
    k_count: usize,
    d: usize,
    masses: &[f64],
    beta: f64,
    tol: f64,
) -> Result<usize, SiError> {
    if k_count < 2 || d == 0 || masses.len() != d || coeff.len() < k_count * d {
        return Err(SiError::value("Hill grid spectrum"));
    }
    let omega = 2.0 * std::f64::consts::PI / beta;
    let mut bandwidth = 0usize;
    for mode in 1..k_count {
        let fac = (omega * mode as f64).powi(2) * (beta / 2.0);
        let mut worst = 0.0_f64;
        for a in 0..d {
            let contrib = 2.0 * masses[a].sqrt() * fac * coeff[mode * d + a].abs();
            if contrib > worst {
                worst = contrib;
            }
        }
        if worst > tol {
            bandwidth = mode;
        }
    }
    if bandwidth == 0 {
        return Err(SiError::runtime(
            "every cosine of the orbit is below the action tolerance",
        ));
    }
    let coupled = bandwidth
        .checked_mul(2)
        .ok_or_else(|| SiError::runtime("Hill bandwidth overflowed"))?;
    let need = coupled
        .checked_mul(4)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| SiError::runtime("Hill grid size overflowed"))?;
    let mut nq = 2usize;
    while nq < need {
        nq = nq
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("Hill grid size overflowed"))?;
    }
    Ok(nq)
}

pub(crate) fn saddle_log_2sinh(spectrum: &[f64], beta: f64) -> Result<f64, SiError> {
    let (_, stable) = partition_vibrations(spectrum)?;
    let mut log_2sinh = 0.0;
    for frequency2 in &stable {
        log_2sinh += spectral::log_two_sinh(0.5 * beta * frequency2.sqrt())?;
    }
    Ok(log_2sinh)
}

fn rotational_piece(
    path: &[f64],
    nq: usize,
    masses: &[f64],
    x_ts: &[f64],
    linear: bool,
) -> Result<f64, SiError> {
    if linear && !crate::line::MolecularLine::through(path)?.is_linear() {
        return Err(SiError::runtime(
            "the orbit and transition state do not have the same rotor rank",
        ));
    }
    let log_i = spectral::log_mean_inertia(path, nq, masses, linear)?;
    let (_, log_i_ts, _) = spectral::eckart_basis(x_ts, masses)?;
    Ok(0.5 * (log_i - log_i_ts))
}

struct Scored {
    kappa: f64,
    log_kappa: f64,
    action: f64,
    phase: f64,
    b_int: f64,
    raw: f64,
    bar: f64,
    orbit_response: OrbitResponse,
    modes: usize,
}

fn ts_from_spectrum(
    x_ts: &[f64],
    spectrum: &[f64],
    masses: &[f64],
    beta: f64,
) -> Result<spectral::TsTerms, SiError> {
    let d = masses.len();
    let motion = spectral::ExternalMotion::Molecule { linear: false };
    let (q, log_i, _) = spectral::projection_basis(x_ts, masses, motion)?;
    let rank = if q.is_empty() { 0 } else { q.len() / d };
    let (unstable, stable) = partition_vibrations(spectrum)?;
    let mut log_2sinh = 0.0;
    for frequency2 in &stable {
        log_2sinh += spectral::log_two_sinh(0.5 * beta * frequency2.sqrt())?;
    }
    Ok(spectral::TsTerms {
        log_det_i: log_i,
        log_2sinh,
        unstable,
        n_external: rank,
    })
}

/// `correction` is the first-order distance of the orbit from its solution
/// with the action tolerance it was solved to, when the caller has them.
fn score_at<P: Pes>(
    pes: &mut P,
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    x_ts: &[f64],
    e_ts: f64,
    spectrum: &[f64],
    counter: &mut CallCounter,
    nq: usize,
    correction: Option<(&[f64], f64)>,
    eta: f64,
) -> Result<Scored, SiError> {
    let (kinetic, b_int) = spectral::kinetic_integrals(coeff, k_count, 18, beta, masses);
    let phase = spectral::thermal_phase(b_int)?;
    let (w, x) = spectral::fluctuation_samples(coeff, k_count, beta, masses, pes, counter, nq)?;
    let energies = pes.evaluate(&x, nq, 18, 0);
    counter.add(nq, 0);
    let mut sum = 0.0;
    for i in 0..nq {
        sum += energies.energy[i] - e_ts;
    }
    let action = sum * (beta / nq as f64) + kinetic;
    let info = ts_from_spectrum(x_ts, spectrum, masses, beta)?;
    let log_rot = rotational_piece(&x, nq, masses, x_ts, false)?;
    let orbit = hill::HillOrbit {
        coeff,
        k_count,
        masses,
        beta,
        n_remove: HILL_REMOVE,
    };
    let leak = hill::translation_level(pes, &orbit, &w, nq, eta, counter, &mut false)?;
    let h = hill::hill_log_ratio_on_orbit(&orbit, &w, nq, None, true, eta, leak)?;
    if h.n_negative_kept != 1 {
        return Err(SiError::index(1, h.n_negative_kept));
    }
    if !(h.log_ratio.is_finite() && h.raw.is_finite() && h.third_order.is_finite()) {
        return Err(SiError::runtime("the Hill ratio is not finite"));
    }
    let logk = h.raw + phase + log_rot + info.log_2sinh - action;
    let bar = h.third_order.abs();
    let orbit_response = match correction {
        Some((correction, tolerance)) => orbit_response(
            &orbit,
            correction,
            &HillSamples {
                w: &w,
                nq,
                modes: h.modes,
            },
            bar + tolerance,
            pes,
        )?,
        None => OrbitResponse::default(),
    };
    Ok(Scored {
        kappa: exp_certified(logk),
        log_kappa: logk,
        action,
        phase,
        b_int,
        raw: h.raw,
        bar: bar + orbit_response.charge(),
        orbit_response,
        modes: h.modes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::carried::{expect_invariant_hessians, invariant_hessian};
    use crate::hill::action_tolerance;
    use crate::pes::Pes;

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn cbe_has_no_bernstein_hvp_bound() {
        let _serial = cbe_test_guard();
        let mut pes = CbePes::open_located().expect("libcbe");
        let coeff = vec![0.0_f64; 18];
        let orbit = crate::pes::BernsteinOrbit {
            rho: 1.2,
            coeff: &coeff,
            k_count: 1,
            dim: 18,
            theta_star: 1.0,
            sigma: 1.0,
        };
        match pes.certified_bernstein_hessian_bound(&orbit) {
            Err(SiError::Uncertified(crate::error::Uncertified::MissingBound(
                crate::error::MissingBound::CbeBernsteinHvp,
            ))) => {}
            other => panic!("expected the CBE Bernstein refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_cbe_batch_shorter_than_its_geometry_count_is_refused() {
        assert!(CbePes::batch_shape(&[0.0; 72], 4, 18).is_ok());
        let short = CbePes::batch_shape(&[0.0; 18], 4, 18).expect_err("18 values for 4 geometries");
        assert!(
            short.to_string().contains("needs 72 coordinates, got 18"),
            "{short}"
        );
        assert!(CbePes::batch_shape(&[0.0; 17], 1, 17).is_err());
        assert!(CbePes::batch_shape(&[], usize::MAX, 18).is_err());
    }

    #[test]
    fn a_planar_rotation_is_a_typed_refusal() {
        struct Silent;
        impl Pes for Silent {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                _n_dof: usize,
                _deriv: u8,
            ) -> PesDeriv {
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: None,
                    hessian: None,
                }
            }
        }
        let symmetry = crate::pes::RigidSymmetry {
            translations: 2,
            rotations: 1,
        };
        let err =
            saddle_modes_for_symmetry(&mut Silent, &[0.0, 0.0, 1.0, 0.0], &[1.0; 4], symmetry)
                .expect_err("a planar rotation is not the three-dimensional Eckart kernel");
        match err {
            SiError::Value(message) => {
                assert_eq!(message, "the Eckart kernel is a three-dimensional molecule");
            }
            other => panic!("expected SiError::Value, got {other:?}"),
        }
    }

    #[test]
    fn a_uniform_rate_refuses_a_declared_plane_or_periodic_cell() {
        struct Declared {
            spatial: usize,
            cell: bool,
        }
        impl Pes for Declared {
            fn evaluate(
                &mut self,
                _xs: &[f64],
                n_geom: usize,
                _n_dof: usize,
                _deriv: u8,
            ) -> PesDeriv {
                PesDeriv {
                    energy: vec![0.0; n_geom],
                    gradient: None,
                    hessian: None,
                }
            }

            fn spatial_dimension(&self) -> Option<usize> {
                Some(self.spatial)
            }

            fn periodic(&self) -> bool {
                self.cell
            }
        }
        let expected = "a uniform rate has no sector for a declared plane or periodic cell";
        let refuse = |spatial, cell, molecule, periodic, x: &[f64], masses: &[f64]| {
            let system = crate::ColdSystem {
                masses,
                x_ts: x,
                e_ts: 0.0,
                molecule,
                periodic,
            };
            let err = uniform_ln_kappa_refined(
                &mut Declared { spatial, cell },
                &system,
                300.0,
                0,
                None,
                |_, _| Ok(()),
            )
            .expect_err("a declared plane or periodic cell");
            match err {
                SiError::Runtime(message) => assert_eq!(message, expected),
                other => panic!("expected SiError::Runtime, got {other:?}"),
            }
        };
        refuse(2, false, false, false, &[0.0, 0.0, 1.0, 0.0], &[1.0; 4]);
        refuse(
            2,
            true,
            false,
            true,
            &[0.0, 0.0, 1.0, 0.0, 0.2, 0.3],
            &[1.0; 6],
        );
        let disagreed = crate::ColdSystem {
            masses: &[1.0; 4],
            x_ts: &[0.0, 0.0, 1.0, 0.0],
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        match uniform_ln_kappa_refined(
            &mut Declared {
                spatial: 2,
                cell: false,
            },
            &disagreed,
            300.0,
            0,
            None,
            |_, _| Ok(()),
        ) {
            Err(SiError::FrameMismatch {
                molecule: true,
                periodic: false,
                surface_periodic: false,
            }) => {}
            other => panic!("expected FrameMismatch, got {other:?}"),
        }
    }

    #[test]
    fn cbe_test_lock_recovers_after_a_panicking_holder() {
        let mutex = std::sync::Arc::new(PoisonTolerantMutex::new(()));
        let holder = std::sync::Arc::clone(&mutex);
        assert!(std::thread::spawn(move || {
            let _guard = holder.lock().expect("fresh test mutex");
            panic!("poison the test mutex");
        })
        .join()
        .is_err());
        drop(mutex.lock().expect("poison-tolerant test mutex"));
    }

    #[test]
    fn surface_bound_cartesian_modes_include_adsorbate_translations() {
        let curvatures = [-1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut pes = crate::RgpotGate::new(|_: &[f64]| unreachable!());
        pes.set_product(move |_, v| {
            Ok(v.iter()
                .zip(curvatures)
                .map(|(component, k)| component * k)
                .collect())
        });
        let x = [0.0, 0.0, 1.0, 2.0, 0.0, 1.0];
        let mut modes = saddle_modes(&mut pes, &x, &[1.0; 6], spectral::ExternalMotion::None)
            .expect("surface-bound saddle spectrum")
            .values;
        modes.sort_by(f64::total_cmp);
        assert_eq!(modes.len(), curvatures.len());
        for (actual, expected) in modes.iter().zip(curvatures) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn anchored_newton_keeps_the_force_that_translates_the_mobile_pair() {
        let coefficients = [-1., 0., 1., 1., 0., 1., 0.1, 0., 0., -0.1, 0., 0.];
        let mut load = [0.; 12];
        load[2] = 1.;
        load[5] = 1.;
        let norm = |motion| {
            let (basis, rank) =
                crate::rigid_generators(&coefficients, 2, 10., &[1.; 6], 4, motion, true)
                    .expect("rigid generators");
            crate::projected_residual(&load, 2, 6, &basis, rank, &[1.; 6])
                .expect("finite projected residual")
                .1
        };
        assert_eq!(norm(spectral::ExternalMotion::None), 1.0);
        assert!(norm(spectral::ExternalMotion::Molecule { linear: true }) < 1e-12);
    }

    fn physical_cbe() -> (CbePes, Vec<f64>, f64) {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut pes = CbePes::open_located().expect("libcbe");
        let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("saddle");
        let mut saddle = vec![0.0; bytes.len() / 8];
        for (slot, chunk) in saddle.iter_mut().zip(bytes.chunks_exact(8)) {
            *slot = f64::from_le_bytes(chunk.try_into().expect("f64"));
        }
        let evaluated = pes.evaluate(&saddle, 1, saddle.len(), 0);
        let energy = *evaluated.energy.first().expect("saddle energy");
        (pes, saddle, energy)
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_cbe_gradient_is_the_slope_of_its_energy() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, saddle, _) = physical_cbe();
        let d = saddle.len();
        let x: Vec<f64> = saddle
            .iter()
            .enumerate()
            .map(|(i, x)| x + 0.05 * (1.0 + 2.3 * i as f64).sin())
            .collect();
        let along: Vec<f64> = (0..d).map(|i| (0.7 + 1.9 * i as f64).cos()).collect();
        let gradient = pes.evaluate(&x, 1, d, 1).gradient.expect("gradient");
        let slope: f64 = gradient.iter().zip(&along).map(|(g, v)| g * v).sum();
        // A difference of sixth order. Its own error is about 1e-11 of the slope.
        let step = 2e-3;
        let mut energy = |k: f64| {
            let moved: Vec<f64> = x
                .iter()
                .zip(&along)
                .map(|(x, v)| x + k * step * v)
                .collect();
            pes.evaluate(&moved, 1, d, 0).energy[0]
        };
        let difference = (45.0 * (energy(1.0) - energy(-1.0)) - 9.0 * (energy(2.0) - energy(-2.0))
            + energy(3.0)
            - energy(-3.0))
            / (60.0 * step);
        let miss = (slope / difference - 1.0).abs();
        assert!(miss < 1e-9, "the gradient is off by {miss:.2e} of itself");
    }

    #[test]
    fn a_hill_grid_that_resolves_no_cutoff_is_refined_in_place() {
        // The products counted below are those of the default Hill route,
        // which reuses the index Hessians.
        let masses = crate::doublewell::coupled_masses();
        let d = masses.len();
        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &[0.0, 0.0],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let mut pes = crate::doublewell::CoupledWell::new(1.0);
        let temperature = spectral::pre_codata_kelvin(50.5);
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let rate = uniform_ln_kappa(&mut pes, &system, temperature).expect("rate");
        let index_nodes = 2 * rate.k_count + 1;
        let mut determinant = |nq: usize| {
            let half: Vec<usize> = (0..=nq / 2).collect();
            let hessians = spectral::hessians_at_nodes(
                &rate.coeff,
                rate.k_count,
                beta,
                d,
                &mut pes,
                nq,
                &half,
            )
            .expect("Hessians");
            hill::hill_log_ratio_bordered(
                &spectral::mass_weighted_full(&hessians, nq, &masses),
                nq,
                d,
                beta,
                &rate.coeff,
                rate.k_count,
                &masses,
                1,
                None,
                true,
            )
        };
        let first = hill_grid(
            &rate.coeff,
            rate.k_count,
            d,
            &masses,
            beta,
            action_tolerance(),
        )
        .expect("grid");
        assert_eq!(rate.nodes, 4 * first);
        for nodes in [first, 2 * first] {
            let refused = determinant(nodes);
            assert!(matches!(refused, Err(SiError::Coarse(_))), "{refused:?}");
        }
        // Every node is measured once: those of the refused grids and those
        // of the orbit's index are on the accepted grid.
        assert_eq!(index_nodes, 2 * rate.k_count + 1);
        assert_eq!(
            rate.products as usize,
            (rate.nodes / 2 + 1 - index_nodes) * d
        );
        let finer = determinant(2 * rate.nodes).expect("determinant");
        let gap = (finer.raw - rate.log_det).abs();
        assert!(gap <= finer.third_order.abs() + rate.bar, "{gap:e}");
    }

    /// Rates on orbits at different distances from the solution.
    struct Approach {
        /// As the uniform route returns it.
        published: CbeLnKappa,
        /// The orbit is solved as far as rounding allows, with twice the
        /// cosines.
        solved: CbeLnKappa,
        /// The orbit stops on its way there from a warmer one.
        stopped: Vec<CbeLnKappa>,
    }

    /// One stopped orbit for each of `residuals`.
    fn approach<P: Pes>(
        pes: &mut P,
        system: &crate::ColdSystem<'_>,
        temperature: f64,
        residuals: &[f64],
    ) -> Approach {
        use crate::galerkin;

        let masses = system.masses;
        let d = masses.len();
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let motion = crate::cold::system_motion(system).expect("motion");
        let warmer = uniform_ln_kappa(pes, system, 1.01 * temperature).expect("warmer rate");
        let published = uniform_ln_kappa(pes, system, temperature).expect("rate");
        let setting = UniformSetting {
            masses,
            x_ts: system.x_ts,
            e_ts: system.e_ts,
            motion,
            n_remove: spectral::rigid_modes(motion, d / 3).with_phase(),
            beta,
            log_2sinh: published.log_2sinh,
            spectrum_products: 0,
            rayleigh_products: 0,
        };
        let mut counter = CallCounter::default();
        let mut score = |coeff: Vec<f64>, k_count: usize, pes: &mut P| {
            let orbit::Linearization {
                index,
                tangent,
                correction,
                action_change,
                hessians,
            } = orbit::linearize_orbit(
                &coeff,
                k_count,
                beta,
                masses,
                motion,
                pes,
                &mut counter,
                true,
            )
            .expect("linearization");
            let inst = Instanton {
                coeff,
                tangent,
                correction,
                action_change: Some(action_change),
                k_count,
                n_dof: d,
                index,
                from_saddle: false,
                newton: Vec::new(),
                hessians: Some(hessians),
            };
            uniform_rate_on_orbit(
                &setting,
                &inst,
                CallCounter::default(),
                pes,
                &hill::HillOptions::default(),
            )
            .expect("rate")
        };
        let (k, fine) = (published.k_count, 2 * published.k_count);
        let mut start = published.coeff.clone();
        start.resize(fine * d, 0.0);
        let solution = galerkin::newton_cc(
            &start,
            fine,
            beta,
            masses,
            motion,
            pes,
            &mut CallCounter::default(),
            1e-14,
            galerkin::dealias_m(fine),
            galerkin::ChordControls {
                floor: Some(1e-9),
                ..Default::default()
            },
        )
        .expect("solution")
        .coeff;
        let toward_warmer = |share: f64| -> Vec<f64> {
            solution[..k * d]
                .iter()
                .enumerate()
                .map(|(i, c)| c + share * (warmer.coeff.get(i).copied().unwrap_or(0.0) - c))
                .collect()
        };
        let mut left = |coeff: &[f64]| {
            let m = galerkin::dealias_m(k);
            let calls = &mut CallCounter::default();
            let raw = galerkin::galerkin_cc(coeff, k, beta, masses, pes, calls, false, m)
                .expect("residual")
                .residual;
            let (q, rank) = galerkin::rigid_generators(coeff, k, beta, masses, m, motion, true)
                .expect("generators");
            galerkin::projected_residual(&raw, k, d, &q, rank, masses)
                .expect("projection")
                .1
        };
        let stopped: Vec<Vec<f64>> = residuals
            .iter()
            .map(|residual| {
                // The residual is linear in a short distance.
                let mut share = 1e-4;
                for _ in 0..3 {
                    share *= residual / left(&toward_warmer(share));
                }
                let coeff = toward_warmer(share);
                let reached = left(&coeff);
                assert!((reached / residual - 1.0).abs() < 1e-2, "{reached:e}");
                coeff
            })
            .collect();
        Approach {
            published,
            solved: score(solution, fine, pes),
            stopped: stopped
                .into_iter()
                .map(|coeff| score(coeff, k, pes))
                .collect(),
        }
    }

    /// The bar of every orbit covers `exact`. That of a stopped one does so
    /// because of the charge for its residual, which is not much more than
    /// the error.
    fn assert_the_residual_is_charged(rates: &Approach, exact: f64) {
        let Approach {
            published,
            solved,
            stopped,
        } = rates;
        for rate in [published, solved] {
            let distance = (exact - rate.log_kappa).abs();
            assert!(distance <= rate.bar, "{distance:e} against {:e}", rate.bar);
        }
        for rate in stopped {
            let response = rate.orbit_response;
            let without = rate.bar - response.charge();
            let distance = exact - rate.log_kappa;
            let first_order = response.determinant + response.phase + response.rotation;
            let context = format!("distance {distance:e}, bar without {without:e}, {response:?}");
            assert!(distance.abs() > without, "{context}");
            assert!(
                (distance - first_order).abs() <= without + response.margin,
                "{context}"
            );
            assert!(distance.abs() <= rate.bar, "{context}");
            assert!(response.charge() <= 1.2 * distance.abs(), "{context}");
        }
    }

    /// The 50 K proton orbit is solved again because its charge is large. When
    /// the surface fails from then on, the first rate stands with its bar, and
    /// the calls of the failed attempt are counted.
    #[test]
    fn a_failed_second_orbit_keeps_the_first_rate() {
        struct Fading {
            well: crate::doublewell::CoupledWell,
            entered: u32,
            phase: Phase,
            fails_in: Phase,
        }
        impl Fading {
            fn fails(&self) -> Result<(), SiError> {
                if self.entered >= 2 && self.phase == self.fails_in {
                    return Err(SiError::runtime("the surface stopped"));
                }
                Ok(())
            }
        }
        impl Pes for Fading {
            fn set_phase(&mut self, phase: Phase) {
                self.entered += u32::from(phase == Phase::Orbit);
                self.phase = phase;
                self.well.set_phase(phase);
            }
            fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
                self.well.evaluate(xs, n_geom, n_dof, deriv)
            }
            fn try_evaluate(
                &mut self,
                xs: &[f64],
                n_geom: usize,
                n_dof: usize,
                deriv: u8,
            ) -> Result<PesDeriv, SiError> {
                self.fails()?;
                self.well.try_evaluate(xs, n_geom, n_dof, deriv)
            }
            fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
                self.fails()?;
                self.well.directional(x, v)
            }
        }
        let masses = crate::doublewell::coupled_masses();
        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &[0.0, 0.0],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let hill = hill::HillOptions::default()
            .with_interpolation(true)
            .with_ln_kappa_target(Some(5e-5))
            .expect("target");
        let run = |pes: &mut CallTally<'_, Fading>| {
            let mut seen = Vec::new();
            let temperature = spectral::pre_codata_kelvin(50.0);
            let rate = uniform_ln_kappa_watched(pes, &system, temperature, &hill, |coeff, _| {
                seen.push(coeff.to_vec());
                Ok(())
            })
            .expect("rate");
            assert_eq!(seen.last(), Some(&rate.coeff));
            assert!(seen.len() >= 2);
            rate
        };
        let surface = |fails_in| Fading {
            well: crate::doublewell::CoupledWell::new(1.0),
            entered: 0,
            phase: Phase::Saddle,
            fails_in,
        };
        // `Phase::Saddle` is over by then, so this surface never fails.
        let mut sound = surface(Phase::Saddle);
        let tightened = run(&mut CallTally::new(&mut sound));
        assert_eq!(sound.entered, 2);
        assert!(tightened.bar < 1e-4, "{:e}", tightened.bar);
        for fails_in in [Phase::Orbit, Phase::Hill] {
            let mut fading = surface(fails_in);
            let mut pes = CallTally::new(&mut fading);
            let rate = run(&mut pes);
            let received = [pes.geometries, pes.products];
            let distance = (rate.log_kappa - tightened.log_kappa).abs();
            assert!(rate.orbit_response.charge() > hill.action_tolerance());
            assert!(
                distance > tightened.bar && distance <= rate.bar,
                "{distance:e} against {:e}",
                rate.bar
            );
            assert_eq!([rate.forces, rate.hvps], received);
            assert_eq!(fading.entered, 2);
        }
    }

    #[test]
    fn the_bar_covers_the_residual_of_a_50_kelvin_proton_orbit() {
        let masses = crate::doublewell::coupled_masses();
        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &[0.0, 0.0],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let mut pes = crate::doublewell::CoupledWell::new(1.0);
        let temperature = spectral::pre_codata_kelvin(50.0);
        // The eigenvalue of the kink separation is exp(-beta omega / 2) of
        // the others here. The larger residual takes more than half of it.
        let rates = approach(&mut pes, &system, temperature, &[8.1e-7, 8.1e-10]);
        assert_the_residual_is_charged(&rates, rates.solved.log_kappa);
        let first_order = |rate: &CbeLnKappa| rate.orbit_response.determinant.abs();
        assert!(first_order(&rates.stopped[0]) > 0.25);
        assert!(first_order(&rates.stopped[1]) < 1e-3);
    }

    #[test]
    fn the_bar_covers_the_residual_of_an_eckart_orbit() {
        let mut pes = crate::quantum_rate::Eckart::from_opacity(12.0, 300.0).expect("barrier");
        let temperature = 150.0;
        let system = crate::ColdSystem {
            masses: &[pes.mass],
            x_ts: &[0.0],
            e_ts: pes.barrier,
            molecule: false,
            periodic: false,
        };
        // An orbit of energy E has the action W(E) = 2 pi a sqrt(2 m)
        // (sqrt V - sqrt E), and its period is -W'(E).
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let (height, inertia) = (pes.barrier, pes.mass * pes.width * pes.width);
        let action = 2.0 * spectral::PI * (2.0 * inertia * height).sqrt()
            - 2.0 * spectral::PI.powi(2) * inertia / beta;
        let curvature = beta.powi(3) / (4.0 * spectral::PI.powi(2) * inertia);
        let exact =
            beta.ln() + beta * height - action + 0.5 * (2.0 * spectral::PI / curvature).ln();
        let rates = approach(&mut pes, &system, temperature, &[1e-5]);
        assert_the_residual_is_charged(&rates, exact);
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_bar_covers_the_residual_of_a_300_kelvin_h_ch4_orbit() {
        let _serial = cbe_test_guard();
        let (mut pes, saddle, energy) = physical_cbe();
        let system = crate::ColdSystem {
            masses: &masses(),
            x_ts: &saddle,
            e_ts: energy,
            molecule: true,
            periodic: false,
        };
        let temperature = spectral::pre_codata_kelvin(300.0);
        let rates = approach(&mut pes, &system, temperature, &[1e-6]);
        assert_the_residual_is_charged(&rates, rates.solved.log_kappa);
    }

    /// The core matrices of the orbits at 150 K and 100 K, 3,762 and 6,426
    /// rows, eliminated in a band and factored whole.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_banded_core_covers_the_dense_determinant() {
        let _serial = cbe_test_guard();
        let (mut pes, saddle, energy) = physical_cbe();
        let masses = masses();
        let d = masses.len();
        for (temperature, modes, rows) in [(150.0, 104, 3_762), (100.0, 178, 6_426)] {
            assert_eq!(d * (2 * modes + 1), rows);
            let rate = cbe_ln_kappa(&mut pes, &saddle, energy, temperature).expect("rate");
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let nodes: Vec<usize> = (0..=rate.nodes / 2).collect();
            let hessians = spectral::hessians_at_nodes(
                &rate.coeff,
                rate.k_count,
                beta,
                d,
                &mut pes,
                rate.nodes,
                &nodes,
            )
            .expect("Hessians along the orbit");
            let samples = spectral::mass_weighted_full(&hessians, rate.nodes, &masses);
            let hat = hill::fft_axis0(&samples, rate.nodes, d).expect("harmonics");
            let (kernel, rank) =
                hill::analytic_kernel_vectors(&rate.coeff, rate.k_count, &masses, beta, modes, 7)
                    .expect("kernel vectors");

            let start = std::time::Instant::now();
            let core = crate::hill_band::HillCore {
                hat: &hat,
                d,
                beta,
                modes,
                kernel: &kernel,
                rank,
            };
            let tolerance = hill::ln_kappa_target();
            let band = crate::hill_band::hill_core_determinant(&core, tolerance).expect("band");
            let band_time = start.elapsed();

            let start = std::time::Instant::now();
            let re: Vec<f64> = hat.iter().map(|z| z.re).collect();
            let im: Vec<f64> = hat.iter().map(|z| z.im).collect();
            let matrix = hill::real_hill_matrix(&re, &im, rate.nodes, d, beta, modes, 2 * modes);
            let (dense, negative) =
                crate::linalg::bordered_primed_logabs(&matrix, rows, &kernel, rank).expect("dense");
            let dense_time = start.elapsed();

            let error = (band.log_abs_det - dense).abs();
            let flops: f64 = band.sectors.iter().map(|sector| sector.flops).sum();
            eprintln!(
                "{temperature} K, {rows} rows: band {band_time:.3?} {flops:.2e} flops, dense {dense_time:.3?} {:.2e} flops, error {error:.2e}, bounds {:.2e} and {:.2e}, {:?}",
                ((rows + rank) as f64).powi(3) / 3.0,
                band.dropped,
                band.rounding,
                band.sectors
            );
            assert!(
                error <= band.error(),
                "error {error:.3e} exceeds the bound {:.3e}",
                band.error()
            );
            assert!(band.dropped <= 0.1 * tolerance);
            assert_eq!((band.negative, negative), (1, 1));
            assert!(band.sectors.iter().all(|sector| sector.eliminated > 0));
        }
    }

    fn cbe_orbit_at_any_index(
        pes: &mut CbePes,
        saddle: &[f64],
        energy: f64,
        temperature: f64,
    ) -> Result<Instanton, SiError> {
        let masses = masses();
        pes.set_phase(Phase::Saddle);
        let (mode, _, _) = unstable_direction(
            pes,
            saddle,
            &masses,
            spectral::ExternalMotion::Molecule { linear: false },
        )?;
        let curvature = pes.directional(saddle, &mode)?;
        let rayleigh = mode
            .iter()
            .zip(&curvature.value)
            .map(|(component, slope)| component * slope)
            .sum();
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let mut counter = CallCounter::default();
        pes.set_phase(Phase::Orbit);
        orbit::solve_orbit_any_index(
            &orbit::OrbitSeed::Saddle {
                x_ts: saddle,
                rayleigh,
                mode: &mode,
            },
            &orbit::OrbitFrame {
                masses: &masses,
                motion: spectral::ExternalMotion::Molecule { linear: false },
            },
            energy,
            beta,
            pes,
            &mut counter,
            action_tolerance(),
            &orbit::OrbitOptions::default(),
        )
    }

    fn assert_index<T>(path: &str, expected: usize, found: usize, result: Result<T, SiError>) {
        match result {
            Err(SiError::Index {
                expected: actual_expected,
                found: actual_found,
                ..
            }) if actual_expected == expected && actual_found == found => {}
            Err(other) => panic!("{path} returned {other}"),
            Ok(_) => panic!("{path} accepted Morse index {found}"),
        }
    }

    /// The saddle spectrum is index one. The stored orbit Hessian is index
    /// three, so `found != 1` mutated to `<` or `<=` would continue. Hill
    /// samples are then non-finite and cannot return the same index error.
    #[test]
    fn a_stored_index_three_orbit_is_refused_before_the_hill_product() {
        struct SplitCurvature {
            phase: Phase,
        }

        impl Pes for SplitCurvature {
            fn set_phase(&mut self, phase: Phase) {
                self.phase = phase;
            }

            fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
                if self.phase == Phase::Hill {
                    return PesDeriv {
                        energy: vec![f64::NAN; n_geom],
                        gradient: (deriv >= 1).then(|| vec![f64::NAN; n_geom * n_dof]),
                        hessian: (deriv >= 2).then(|| vec![f64::NAN; n_geom * n_dof * n_dof]),
                    };
                }
                let orbit = self.phase == Phase::Orbit;
                let mut energy = vec![0.0; n_geom];
                let mut gradient = vec![0.0; n_geom * n_dof];
                let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
                for (geometry, point) in xs.chunks_exact(n_dof).take(n_geom).enumerate() {
                    for (coordinate, &value) in point.iter().enumerate() {
                        let curvature = if orbit || coordinate == 0 { -1.0 } else { 1.0 };
                        let slot = geometry * n_dof + coordinate;
                        energy[geometry] += 0.5 * curvature * value * value;
                        gradient[slot] = curvature * value;
                        hessian[slot * n_dof + coordinate] = curvature;
                    }
                }
                PesDeriv {
                    energy,
                    gradient: (deriv >= 1).then_some(gradient),
                    hessian: (deriv >= 2).then_some(hessian),
                }
            }

            fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
                let orbit = self.phase == Phase::Orbit;
                let value = v
                    .iter()
                    .enumerate()
                    .map(|(coordinate, component)| {
                        let curvature = if orbit || coordinate == 0 { -1.0 } else { 1.0 };
                        curvature * component
                    })
                    .collect();
                Ok(DirectionalProduct {
                    value,
                    cubic: vec![0.0; x.len()],
                    quartic: vec![0.0; x.len()],
                    ops: x.len() as u64,
                    scale: 1.0,
                })
            }
        }

        let masses = [1.0; 3];
        let saddle = [0.0; 3];
        let coeff = [0.0; 6];
        let mut pes = SplitCurvature {
            phase: Phase::Saddle,
        };
        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &saddle,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let result = uniform_ln_kappa_refined(
            &mut pes,
            &system,
            1.0 / KB_DEFAULT,
            0,
            Some((&coeff, 2)),
            |_, _| Ok(()),
        );
        match result {
            Err(SiError::Index {
                expected: 1,
                found: 3,
                ..
            }) => {}
            Err(error) => panic!("stored index-three orbit returned {error}"),
            Ok(_) => panic!("stored index-three orbit was accepted"),
        }
    }

    #[test]
    #[ignore = "cold 18-DOF CBE solve at 50 K takes about 4 minutes; the nightly workflow runs it"]
    fn shared_50_kelvin_orbit_load_bears_the_public_index_gates() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, saddle, energy) = physical_cbe();
        let instanton =
            cbe_orbit_at_any_index(&mut pes, &saddle, energy, 50.0).expect("50 K orbit");
        assert_eq!(instanton.index, 3);
        let masses = masses();
        let beta = 1.0 / (KB_DEFAULT * 50.0);
        pes.set_phase(Phase::Orbit);
        let mut solve_counter = CallCounter::default();
        assert_index(
            "solve_orbit",
            1,
            3,
            orbit::solve_orbit(
                &orbit::OrbitSeed::Orbit {
                    coeff: &instanton.coeff,
                    k: instanton.k_count,
                },
                &orbit::OrbitFrame {
                    masses: &masses,
                    motion: spectral::ExternalMotion::Molecule { linear: false },
                },
                energy,
                beta,
                &mut pes,
                &mut solve_counter,
                action_tolerance(),
            ),
        );
        let nodes = hill_grid(
            &instanton.coeff,
            instanton.k_count,
            masses.len(),
            &masses,
            beta,
            action_tolerance(),
        )
        .expect("50 K Hill grid");

        pes.set_phase(Phase::Hill);
        let mut counter = CallCounter::default();
        let (samples, _) = spectral::fluctuation_samples(
            &instanton.coeff,
            instanton.k_count,
            beta,
            &masses,
            &mut pes,
            &mut counter,
            nodes,
        )
        .expect("50 K fluctuations");
        assert_index(
            "hill_log_ratio_bordered",
            1,
            3,
            hill::hill_log_ratio_bordered(
                &samples,
                nodes,
                masses.len(),
                beta,
                &instanton.coeff,
                instanton.k_count,
                &masses,
                HILL_REMOVE,
                None,
                true,
            ),
        );
        assert_index(
            "cbe_hill_grid",
            1,
            3,
            cbe_hill_grid(
                &mut pes,
                &saddle,
                energy,
                50.0,
                &instanton.coeff,
                instanton.k_count,
                nodes,
            ),
        );
    }

    #[test]
    #[ignore = "cold 18-DOF CBE solve at 40 K takes about 30 seconds; the nightly workflow runs it"]
    fn cbe_ln_kappa_refuses_the_40_kelvin_collinear_orbit() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, saddle, energy) = physical_cbe();
        assert_index(
            "cbe_ln_kappa",
            1,
            3,
            cbe_ln_kappa(&mut pes, &saddle, energy, 40.0),
        );
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn a_dual_integer_powers_at_zero_are_exact_through_third_order() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let library = unsafe {
            libloading::Library::new(crate::cbe::locate_cbe_library().expect("libcbe"))
                .expect("libcbe")
        };
        let probe: libloading::Symbol<unsafe extern "C" fn(*mut f64)> = unsafe {
            library
                .get(c"dual_zero_powers_probe".to_bytes_with_nul())
                .expect("dual zero-powers probe")
        };
        let mut derivatives = [0.0; 12];
        unsafe { probe(derivatives.as_mut_ptr()) };
        assert_eq!(
            derivatives,
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 7.0, 0.0, 0.0, 2.0, 30.0]
        );
    }

    /// [`cbe_ln_kappa`] with a choice of how its orbit solves spend their work.
    fn cbe_ln_kappa_with(
        pes: &mut CbePes,
        saddle: &[f64],
        energy: f64,
        temperature: f64,
        options: &orbit::OrbitOptions,
        hill: &hill::HillOptions,
    ) -> Result<CbeLnKappa, SiError> {
        uniform_ln_kappa_refined_with(
            pes,
            &crate::ColdSystem {
                masses: &masses(),
                x_ts: saddle,
                e_ts: energy,
                molecule: true,
                periodic: false,
            },
            temperature,
            0,
            None,
            options,
            hill,
            |_, _| Ok(()),
        )
    }

    /// H + CH4 from forces alone, with a force on the free hydrogen that
    /// grows with its distance from a fixed plane.
    struct ForcesOnly {
        inner: CbePes,
        field: f64,
    }

    impl Pes for ForcesOnly {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let mut out = self.inner.evaluate(xs, n, d, deriv.min(1));
            for (energy, x) in out.energy.iter_mut().zip(xs.chunks_exact(d)) {
                *energy += 0.5 * self.field * x[0] * x[0];
            }
            if let Some(gradient) = &mut out.gradient {
                for (g, x) in gradient.chunks_exact_mut(d).zip(xs.chunks_exact(d)) {
                    g[0] += self.field * x[0];
                }
            }
            out
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let step = 1.0e-3;
            let norm = v.iter().map(|value| value * value).sum::<f64>().sqrt();
            let mut points = Vec::with_capacity(4 * x.len());
            for offset in [step, -step, 2.0 * step, -2.0 * step] {
                points.extend(x.iter().zip(v).map(|(a, b)| a + offset * b / norm));
            }
            let g = self
                .evaluate(&points, 4, x.len(), 1)
                .gradient
                .ok_or_else(|| SiError::runtime("no forces"))?;
            let d = x.len();
            Ok((0..d)
                .map(|i| {
                    norm * (8.0 * (g[i] - g[d + i]) - (g[2 * d + i] - g[3 * d + i])) / (12.0 * step)
                })
                .collect())
        }
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn a_surface_of_forces_alone_gives_the_rate_of_exact_products() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, saddle, energy) = physical_cbe();
        let temperature = spectral::pre_codata_kelvin(300.0);
        let exact = cbe_ln_kappa(&mut pes, &saddle, energy, temperature).expect("exact products");
        let mut forces = ForcesOnly {
            inner: pes,
            field: 0.0,
        };
        let differenced =
            cbe_ln_kappa(&mut forces, &saddle, energy, temperature).expect("differenced products");
        let gap = (differenced.log_kappa - exact.log_kappa).abs();
        eprintln!("gap {gap:e} bars {:e} {:e}", differenced.bar, exact.bar);
        assert!(
            gap <= differenced.bar + exact.bar,
            "ln kappa moved by {gap:e}"
        );

        forces.field = 1.0e-9;
        let masses = masses();
        let beta = 1.0 / (spectral::KB_DEFAULT * temperature);
        let orbit = hill::HillOrbit {
            coeff: &exact.coeff,
            k_count: exact.k_count,
            masses: &masses,
            beta,
            n_remove: HILL_REMOVE,
        };
        let mut counter = CallCounter::default();
        let (w, _) = spectral::fluctuation_samples(
            orbit.coeff,
            orbit.k_count,
            beta,
            &masses,
            &mut forces,
            &mut counter,
            32,
        )
        .expect("samples");
        let refusal = hill::translation_level(
            &mut forces,
            &orbit,
            &w,
            32,
            exact.bar,
            &mut counter,
            &mut false,
        )
        .expect_err("a fixed plane holds the hydrogen");
        assert!(
            refusal.to_string().contains("not translation invariant"),
            "{refusal}"
        );
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_root_predictor_shortens_the_150_kelvin_continuation() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, saddle, energy) = physical_cbe();
        let temperature = spectral::pre_codata_kelvin(150.0);
        let linear = cbe_ln_kappa(&mut pes, &saddle, energy, temperature).expect("linear");
        let options = orbit::OrbitOptions {
            root_predictor: true,
            ..Default::default()
        };
        let rooted = cbe_ln_kappa_with(
            &mut pes,
            &saddle,
            energy,
            temperature,
            &options,
            &hill::HillOptions::default(),
        )
        .expect("rooted");
        let cost = |row: &CbeLnKappa| row.forces + 2 * row.hvps;
        eprintln!(
            "150 K gradient equivalents: beta-linear {} root {}; ln kappa {:.12} {:.12}",
            cost(&linear),
            cost(&rooted),
            linear.log_kappa,
            rooted.log_kappa
        );
        // The first rung leaves the seed where the amplitude still grows as
        // the root of beta - beta_c; the beta-linear step overshoots it.
        // The root step needed 22,384 against 29,841 when this was written.
        assert!(5 * cost(&rooted) < 4 * cost(&linear));
        assert_eq!(rooted.k_count, linear.k_count);
        let shift = (rooted.log_kappa - linear.log_kappa).abs();
        assert!(
            shift <= rooted.bar + linear.bar,
            "ln kappa moved by {shift:e}"
        );
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_chord_hessian_carry_saves_the_refinement_sweep_at_150_kelvin() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, saddle, energy) = physical_cbe();
        let temperature = spectral::pre_codata_kelvin(150.0);
        let measured = cbe_ln_kappa(&mut pes, &saddle, energy, temperature).expect("measured");
        let options = orbit::OrbitOptions {
            carry_hessians: true,
            ..Default::default()
        };
        let carried = cbe_ln_kappa_with(
            &mut pes,
            &saddle,
            energy,
            temperature,
            &options,
            &hill::HillOptions::default(),
        )
        .expect("carried");
        let cost = |row: &CbeLnKappa| row.forces + 2 * row.hvps;
        eprintln!(
            "150 K gradient equivalents: measured {} carried {}; ln kappa {:.12} {:.12}",
            cost(&measured),
            cost(&carried),
            measured.log_kappa,
            carried.log_kappa
        );
        // The refinement at 64 cosines reuses the 65 node Hessians of the
        // Newton solve at 32 cosines: one product per node and coordinate.
        // Carried Hessians leave a larger residual, and the products that
        // bound its effect are counted apart.
        let solve = |row: &CbeLnKappa| row.hvps - row.orbit_response.products;
        assert_eq!(solve(&measured) - solve(&carried), 65 * 18);
        assert!(cost(&carried) < cost(&measured));
        assert_eq!(carried.k_count, measured.k_count);
        let shift = (carried.log_kappa - measured.log_kappa).abs();
        assert!(
            shift <= carried.bar + measured.bar,
            "ln kappa moved by {shift:e}"
        );
    }

    #[test]
    #[cfg(feature = "cbe-surface")]
    fn the_refined_saddle_orbit_shares_33_hessians_with_the_300_kelvin_hill_grid() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, saddle, energy) = physical_cbe();
        let temperature = spectral::pre_codata_kelvin(300.0);
        let orbit = orbit::OrbitOptions::default();
        let measured = cbe_ln_kappa_with(
            &mut pes,
            &saddle,
            energy,
            temperature,
            &orbit,
            &hill::HillOptions::default().with_hessian_reuse(false),
        )
        .expect("measured");
        let reused = cbe_ln_kappa_with(
            &mut pes,
            &saddle,
            energy,
            temperature,
            &orbit,
            &hill::HillOptions::default(),
        )
        .expect("reused");
        assert_eq!(saddle.len(), 18);
        assert_eq!(reused.k_count, 16);
        assert_eq!(reused.nodes, 128);
        assert_eq!(measured.nodes, reused.nodes);
        assert_eq!(measured.forces, 711);
        assert_eq!(measured.forces, reused.forces);
        assert_eq!(measured.orbit_hvps, reused.orbit_hvps);
        // Nine nodes bound what the orbit's residual does to the determinant.
        assert_eq!(measured.orbit_response.products, 9 * 18);
        assert_eq!(measured.hvps, 3_092 + 9 * 18);
        assert_eq!(measured.products, 65 * 18);
        assert_eq!(reused.products, 32 * 18);
        assert_eq!(measured.hvps - reused.hvps, 33 * 18);
        let shift = (measured.log_kappa - reused.log_kappa).abs();
        assert!(shift < 1e-10, "ln kappa moved by {shift:e}");
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_hill_stage_reuses_the_final_index_hessians_at_150_kelvin() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, saddle, energy) = physical_cbe();
        let temperature = spectral::pre_codata_kelvin(150.0);
        let orbit = orbit::OrbitOptions::default();
        let measured = cbe_ln_kappa_with(
            &mut pes,
            &saddle,
            energy,
            temperature,
            &orbit,
            &hill::HillOptions::default().with_hessian_reuse(false),
        )
        .expect("measured");
        let reused = cbe_ln_kappa_with(
            &mut pes,
            &saddle,
            energy,
            temperature,
            &orbit,
            &hill::HillOptions::default(),
        )
        .expect("reused");
        // The final index takes its Jacobian at 2k + 1 half-period nodes,
        // every other distinct node of the Hill grid.
        let d = saddle.len() as u64;
        let kept_nodes = 2 * reused.k_count as u64 + 1;
        assert_eq!(reused.nodes, 8 * reused.k_count);
        assert_eq!(measured.products, (reused.nodes as u64 / 2 + 1) * d);
        assert_eq!(measured.products - reused.products, kept_nodes * d);
        assert_eq!(measured.hvps - reused.hvps, kept_nodes * d);
        assert_eq!(measured.forces, reused.forces);
        // The two node sets are synthesised by different transforms, so the
        // shared geometries agree to rounding, not bitwise.
        let shift = (measured.log_kappa - reused.log_kappa).abs();
        assert!(shift < 1e-10, "ln kappa moved by {shift:e}");
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn cbe_rates_keep_the_100_and_150_kelvin_certificates() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        // Regression pins. The contains checks compare these literals with
        // [11.4502300, 11.4502302] and [28.5439126, 28.5439128]. The rate
        // gate is the summed bar capped at LN_KAPPA_CERTIFICATION_BAR (1e-4).
        let pin_150 = 11.450230100761;
        let pin_100 = 28.543912690067;
        assert!(
            (11.4502300..=11.4502302).contains(&pin_150),
            "150 K regression pin {pin_150}"
        );
        assert!(
            (28.5439126..=28.5439128).contains(&pin_100),
            "100 K regression pin {pin_100}"
        );
        let (mut pes, saddle, energy) = physical_cbe();
        let at_150 = cbe_ln_kappa(
            &mut pes,
            &saddle,
            energy,
            spectral::pre_codata_kelvin(150.0),
        )
        .expect("150 K rate");
        let gap_150 = (at_150.log_kappa - pin_150).abs();
        assert!(
            gap_150 <= at_150.bar && at_150.bar <= hill::LN_KAPPA_CERTIFICATION_BAR,
            "150 K ln kappa {} pin {pin_150} gap {gap_150} bar {}",
            at_150.log_kappa,
            at_150.bar
        );
        let rate_forces_150 = at_150
            .forces
            .checked_add(2)
            .expect("150 K rate force count");
        eprintln!(
            "cbe 150 K ln_kappa {:.15} pin {pin_150} gap {gap_150:.3e} bar {:.3e} forces {rate_forces_150}",
            at_150.log_kappa, at_150.bar
        );
        assert!(
            // 4,111 when this was written, plus one residual sweep.
            rate_forces_150 <= 4_144,
            "150 K rate used {rate_forces_150} forces"
        );
        let history = at_150.newton_history();
        assert!(!history.is_empty());
        for record in history {
            assert_eq!(
                record.linear_residual,
                crate::newton::LinearResidual::Factored
            );
            assert_eq!(record.krylov_solver, None);
            assert_eq!(record.krylov_final_relative_residual, None);
            assert_eq!(record.gmres_final_relative_residual(), None);
            assert!(record.residual_norm.is_finite() && record.state_step_norm.is_finite());
            assert!(record.weighted_step_norm > 0.0 && record.state_step_norm > 0.0);
        }
        let last = history.last().expect("the orbit took a Newton step");
        assert!(last.accepted && last.residual_norm < last.tolerance);

        let at_100 = cbe_ln_kappa(
            &mut pes,
            &saddle,
            energy,
            spectral::pre_codata_kelvin(100.0),
        )
        .expect("100 K rate");
        let gap_100 = (at_100.log_kappa - pin_100).abs();
        eprintln!(
            "CBE rates: 150 K ln {:.11} bar {:.3e} rate_forces {rate_forces_150} hvps {} products {}; 100 K ln {:.11} bar {:.3e} orbit/Hill forces {} hvps {} products {}",
            at_150.log_kappa,
            at_150.bar,
            at_150.hvps,
            at_150.products,
            at_100.log_kappa,
            at_100.bar,
            at_100.forces,
            at_100.hvps,
            at_100.products
        );
        assert!(
            gap_100 <= at_100.bar && at_100.bar <= hill::LN_KAPPA_CERTIFICATION_BAR,
            "100 K ln kappa {} pin {pin_100} gap {gap_100} bar {}",
            at_100.log_kappa,
            at_100.bar
        );

        let at_150_2018 = cbe_ln_kappa(&mut pes, &saddle, energy, 150.0).expect("150 K 2018 rate");
        assert!(at_150_2018.log_kappa.is_finite());
        assert!(at_150_2018.bar <= hill::LN_KAPPA_CERTIFICATION_BAR);
        let at_100_2018 = cbe_ln_kappa(&mut pes, &saddle, energy, 100.0).expect("100 K 2018 rate");
        assert!(at_100_2018.log_kappa.is_finite());
        assert!(at_100_2018.bar <= hill::LN_KAPPA_CERTIFICATION_BAR);
    }

    /// A second open under a live handle would rerun `PREPOT` on the shared
    /// COMMON blocks. It is refused before the library is touched, and a
    /// reopen after the drop sees the fresh surface again.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn a_second_live_handle_is_refused_and_a_reopen_is_fresh() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let library = crate::cbe::locate_cbe_library().expect("libcbe");
        let (mut first, saddle, _) = physical_cbe();
        let gradient = |pes: &mut CbePes| -> Vec<u64> {
            let out = pes.evaluate(&saddle, 1, saddle.len(), 1);
            out.gradient
                .expect("gradient")
                .iter()
                .map(|g| g.to_bits())
                .collect()
        };
        let fresh = gradient(&mut first);
        assert!(matches!(
            CbePes::open(&library),
            Err(SiError::SurfaceInUse {
                surface: std::borrow::Cow::Borrowed("libcbe")
            })
        ));
        assert_eq!(gradient(&mut first), fresh);
        drop(first);
        let mut reopened = CbePes::open(&library).expect("reopen");
        assert_eq!(gradient(&mut reopened), fresh);
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_cbe_jet_is_symmetric_to_its_roundoff() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut pes = CbePes::open_located().expect("libcbe");
        let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("saddle");
        let mut x = vec![0.0; bytes.len() / 8];
        for (slot, chunk) in x.iter_mut().zip(bytes.chunks_exact(8)) {
            *slot = f64::from_le_bytes(chunk.try_into().expect("f64"));
        }
        let mut along = vec![0.0; x.len()];
        along[0] = 1.0;
        let mut across = vec![0.0; x.len()];
        across[3] = 1.0;
        let column = pes.directional(&x, &along).expect("product");
        let other = pes.directional(&x, &across).expect("product");
        let gap = (other.value[0] - column.value[3]).abs();
        let bar = column.roundoff() + other.roundoff();
        eprintln!(
            "cbe jet roundoff {} * eps * {:.6e} = {:.6e}",
            column.ops,
            column.scale,
            column.roundoff()
        );
        assert!(gap <= bar, "symmetry gap {gap} bar {bar}");
        let spot = pes.evaluate(&x, 1, 18, 1);
        let mut slope = 0.0;
        for (component, direction) in spot.gradient.expect("gradient").iter().zip(&along) {
            slope += component * direction;
        }
        let energy = spot.energy[0];
        let _ = (energy, slope);
        assert!(column.ops > 0, "the jet counted no operations");
    }

    /// The saddle and two geometries with every atom away from its place there.
    fn around_the_saddle(saddle: &[f64]) -> Vec<Vec<f64>> {
        let away = |k: usize| {
            let steps = saddle.iter().enumerate();
            let step = move |i: usize| 0.03 * k as f64 * (1.0 + 2.3 * (18 * k + i) as f64).sin();
            steps.map(|(i, place)| place + step(i)).collect()
        };
        (0..3).map(away).collect()
    }

    /// The directions are the unit vectors and then some without a zero. They
    /// come one after another for all geometries, as for the columns of the
    /// Hessians on a grid.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn announced_cbe_products_have_the_bits_of_single_products() {
        let _serial = cbe_test_guard();
        let (mut pes, saddle, _) = physical_cbe();
        let (points, d) = (around_the_saddle(&saddle), saddle.len());
        let entry = |column: usize, i: usize| {
            if column < d {
                f64::from(u8::from(i % d == column))
            } else {
                (0.7 + 1.9 * (3 * d * column + i) as f64).cos()
            }
        };
        for count in [d + 2, SHARED_DIRECTIONS, SHARED_DIRECTIONS - 1] {
            let directions: Vec<f64> = (0..count)
                .flat_map(|column| (0..3 * d).map(move |i| entry(column, i)))
                .collect();
            let places = points.iter().cycle();
            let pairs = places.zip(directions.chunks_exact(d));
            let mut pairs: Vec<_> = pairs.map(|(x, v)| (x.clone(), v.to_vec())).collect();
            let shares = count >= SHARED_DIRECTIONS;
            let kept = if shares { 3 } else { 0 };
            assert_eq!(pes.expect_products(&mut pairs.iter().cloned()), shares);
            assert_eq!(pes.announced.len(), kept);
            let of_one_geometry = pairs.iter().skip(1).step_by(3).rev().cloned();
            assert_eq!(pes.expect_products(&mut { of_one_geometry }), shares);
            assert_eq!(pes.announced.len(), kept);
            for (x, v) in &pairs {
                let announced = Pes::product(&mut pes, x, v).expect("product");
                let bar = pes.roundoff();
                let single = pes.product(x, v).expect("product");
                assert!(same_bits(&announced, &single), "{count} directions");
                assert_eq!(bar.to_bits(), pes.roundoff().to_bits());
            }
            assert!(pes.announced.is_empty());

            let shared = pes.products;
            for library in [shared, None] {
                pes.products = library;
                let x = points.concat();
                let found = pes.products_along(&x, &directions).expect("products");
                let answers = found.values.chunks_exact(3 * d).zip(found.scales);
                for (v, (value, scale)) in directions.chunks_exact(3 * d).zip(answers) {
                    let single = pes.product(&x, v).expect("product");
                    assert!(same_bits(value, &single), "{count} directions");
                    let bar = (found.ops, scale);
                    assert_eq!(bar, (pes.ops.get(), pes.scale.get()));
                }
            }
            assert!(!pes.expect_products(&mut pairs.drain(..)));
            pes.products = shared;
        }
    }

    /// The Hessians at some geometries are announced together, and then each one
    /// again before its products.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn a_hessian_that_was_announced_among_others_is_worked_out_once() {
        let _serial = cbe_test_guard();
        let (mut pes, saddle, _) = physical_cbe();
        let (points, d) = (around_the_saddle(&saddle), saddle.len());
        let gradients = pes.evaluate(&points.concat(), 3, d, 1).gradient;
        let gradients = gradients.expect("gradients");
        let nodes = || {
            points
                .iter()
                .map(Vec::as_slice)
                .zip(gradients.chunks_exact(d))
        };
        assert!(expect_invariant_hessians(&mut pes, &mut nodes()));
        for (left, (x, gradient)) in (0..3).rev().zip(nodes()) {
            invariant_hessian(&mut pes, x, gradient, &mut 0).expect("Hessian");
            assert_eq!(pes.announced.len(), left);
        }
    }

    /// The real saddle. Eckart is projected out, and a repeated vibrational
    /// eigenvalue is still two stable factors.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn the_cbe_saddle_keeps_every_vibrational_copy() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut pes = CbePes::open_located().expect("libcbe");
        let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("saddle");
        let mut x = vec![0.0; bytes.len() / 8];
        for (slot, chunk) in x.iter_mut().zip(bytes.chunks_exact(8)) {
            *slot = f64::from_le_bytes(chunk.try_into().expect("f64"));
        }
        let masses = masses();
        let (_mode, spectrum, _) = unstable_direction(
            &mut pes,
            &x,
            &masses,
            spectral::ExternalMotion::Molecule { linear: false },
        )
        .expect("spectrum");
        let rigid = spectral::rigid_modes(
            spectral::ExternalMotion::Molecule { linear: false },
            spectral::cartesian_atoms(masses.len()).expect("CBE atoms"),
        )
        .count();
        assert_eq!(
            spectrum.len(),
            masses.len() - rigid,
            "vibrations {spectrum:?}"
        );
        let beta = 1.0 / (KB_DEFAULT * 100.0);
        let (_, stable) = partition_vibrations(&spectrum).expect("partition");
        assert_eq!(stable.len(), spectrum.len() - 1);
        let mut probe = vec![0.0; x.len()];
        probe[0] = 1.0;
        let jet = pes.directional(&x, &probe).expect("roundoff");
        let split = (spectrum.len() as f64) * jet.roundoff();
        let mut paired = false;
        for (i, left) in stable.iter().enumerate() {
            for right in stable.iter().skip(i + 1) {
                if (left - right).abs() <= split {
                    paired = true;
                }
            }
        }
        assert!(
            paired,
            "a degenerate vibration collapsed to one copy: {stable:?} split {split:.3e}"
        );
        let sum = saddle_log_2sinh(&spectrum, beta).expect("sum");
        eprintln!("cbe saddle stable sum {sum:.12} copies {}", stable.len());
    }

    /// A diagonal curvature is a chain of one-dimensional invariant subspaces.
    /// Stopping on the first axis would drop every other vibration.
    #[test]
    fn a_diagonal_curvature_keeps_every_axis() {
        let curvatures = vec![-0.25, 0.25, 0.25, 1.0];
        let mut pes = Diagonal(curvatures.clone());
        let x = vec![0.0; curvatures.len()];
        let masses = vec![1.0; curvatures.len()];
        let (_mode, spectrum, products) =
            unstable_direction(&mut pes, &x, &masses, spectral::ExternalMotion::None)
                .expect("spectrum");
        assert_eq!(spectrum.len(), curvatures.len(), "{spectrum:?}");
        assert!(products >= curvatures.len() as u64, "products {products}");
        let mut found = spectrum.clone();
        found.sort_by(|left, right| left.total_cmp(right));
        let mut expect = curvatures.clone();
        expect.sort_by(|left, right| left.total_cmp(right));
        let scale = expect
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let bar = (curvatures.len() * curvatures.len()) as f64 * f64::EPSILON * scale;
        for (got, truth) in found.iter().zip(&expect) {
            assert!((got - truth).abs() <= bar, "{found:?} {expect:?} bar {bar}");
        }
        let beta = 4.0;
        let sum = saddle_log_2sinh(&spectrum, beta).expect("sum");
        let once = crate::spectral::log_two_sinh(0.5 * beta * 0.5).expect("pair");
        let other = crate::spectral::log_two_sinh(0.5 * beta * 1.0).expect("stiff");
        let closed = once + once + other;
        let sum_bar = 16.0 * f64::EPSILON * closed.abs();
        assert!(
            (sum - closed).abs() <= sum_bar,
            "stable sum {sum} closed {closed} bar {sum_bar}"
        );
    }

    /// Heavier atoms and a flatter surface change the unit of the curvatures
    /// and nothing else. No coupling between them may count as rounding for that.
    #[test]
    fn the_unit_of_the_curvatures_does_not_change_them() {
        let d = 6;
        let mirror: Vec<f64> = (0..d).map(|i| 1.0 + 0.3 * i as f64).collect();
        let square = dot(&mirror, &mirror);
        let axes: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                let column = mirror.iter().map(|m| -2.0 * mirror[i] * m / square);
                let mut axis: Vec<f64> = column.collect();
                axis[i] += 1.0;
                axis
            })
            .collect();
        let exact = [-3.0e-5, 7.0e-8, 9.0e-8, 4.0e-7, 1.5e-6, 1.6e-4];
        for scale in [1.0e6, 1.0, 1.0e-3, 1.0e-6, 1.0e-9, 1.0e-20] {
            let mut pes = Complement {
                axes: axes.clone(),
                curvatures: exact.iter().map(|value| value * scale).collect(),
            };
            let (_mode, mut found, products) = unstable_direction(
                &mut pes,
                &vec![0.0; d],
                &vec![1.0; d],
                spectral::ExternalMotion::None,
            )
            .expect("spectrum");
            assert_eq!(products, d as u64);
            found.sort_by(f64::total_cmp);
            for (got, exact) in found.iter().zip(exact) {
                let off = (got / scale - exact).abs();
                assert!(off < 1.0e-18, "{scale:e}: {got:e} is not {exact:e}");
            }
        }
    }

    /// Eckart removal is a projection. A degenerate vibration in the
    /// complement is two eigenvalues, not a stand-in for a missing rigid mode.
    #[test]
    fn a_degenerate_pair_is_kept_after_the_eckart_projection() {
        let mut x = vec![0.0; 9];
        x[3] = 1.0;
        x[7] = 1.0;
        let masses = vec![1.0; 9];
        let (eckart, _, _) = crate::spectral::eckart_basis(&x, &masses).expect("eckart");
        let rank = eckart.len() / x.len();
        let atoms = crate::spectral::cartesian_atoms(x.len()).expect("three coordinates per atom");
        let expected = crate::spectral::rigid_modes(
            crate::spectral::ExternalMotion::Molecule { linear: false },
            atoms,
        )
        .count();
        assert_eq!(rank, expected, "a bent triatomic keeps every rigid mode");
        assert!(!crate::spectral::molecule_is_linear(&x, &masses).expect("class"));
        let mut complement: Vec<Vec<f64>> = Vec::new();
        for axis in 0..x.len() {
            let mut probe = vec![0.0; x.len()];
            probe[axis] = 1.0;
            project_out(&mut probe, &eckart, rank);
            for column in &complement {
                let coeff = dot(column, &probe);
                for (slot, value) in probe.iter_mut().zip(column) {
                    *slot -= coeff * value;
                }
            }
            let norm = dot(&probe, &probe).sqrt();
            let roundoff = (rank * x.len()) as f64 * f64::EPSILON;
            if norm > roundoff {
                for value in &mut probe {
                    *value /= norm;
                }
                complement.push(probe);
            }
        }
        assert_eq!(complement.len(), 3, "the complement is the vibrations");
        let curvatures = [-0.25, 0.25, 0.25];
        let mut pes = Complement {
            axes: complement,
            curvatures: curvatures.to_vec(),
        };
        let (_mode, spectrum, _) = unstable_direction(
            &mut pes,
            &x,
            &masses,
            spectral::ExternalMotion::Molecule { linear: false },
        )
        .expect("spectrum");
        assert_eq!(spectrum.len(), curvatures.len(), "{spectrum:?}");
        let beta = 4.0;
        let sum = saddle_log_2sinh(&spectrum, beta).expect("sum");
        let once = crate::spectral::log_two_sinh(0.5 * beta * 0.5).expect("one copy");
        let closed = once + once;
        let bar = 16.0 * f64::EPSILON * closed.abs();
        assert!(
            (sum - closed).abs() <= bar,
            "degenerate pair summed to {sum}, both copies are {closed}, bar {bar}, spectrum {spectrum:?}"
        );
    }

    /// Two rings of six atoms with a spring between every two atoms, at rest.
    struct Rings;

    impl Rings {
        const MASSES: [f64; 2] = [12.0 * AMU, 1.0 * AMU];

        fn at(turn: &[[f64; 3]; 3]) -> Vec<f64> {
            (0..12)
                .flat_map(|atom| {
                    let radius = [2.64, 4.69][atom / 6];
                    let angle = (atom % 6) as f64 * std::f64::consts::FRAC_PI_3;
                    let place = [radius * angle.cos(), radius * angle.sin(), 0.0];
                    turn.map(|row| dot(&row, &place))
                })
                .collect()
        }
    }

    impl Pes for Rings {
        fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> crate::pes::PesDeriv {
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let mut out = vec![0.0; x.len()];
            for i in 0..12 {
                for j in 0..i {
                    let apart = |of: &[f64]| [0, 1, 2].map(|k| of[3 * i + k] - of[3 * j + k]);
                    let (way, moved) = (apart(x), apart(v));
                    let square = dot(&way, &way);
                    let stiffness = 1.0 / (1.0 + square);
                    let pull = stiffness * dot(&way, &moved) / square;
                    for k in 0..3 {
                        out[3 * i + k] += pull * way[k];
                        out[3 * j + k] -= pull * way[k];
                    }
                }
            }
            Ok(out)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// Next to the axes of the coordinates the search starts again from an axis that
    /// the vectors found so far hold but for rounding.
    #[test]
    fn a_molecule_next_to_the_axes_has_no_rigid_motion_among_its_vibrations() {
        let masses: Vec<f64> = (0..36).map(|i| Rings::MASSES[i / 18]).collect();
        let motion = crate::spectral::ExternalMotion::Molecule { linear: false };
        let curvatures = |x: &[f64]| {
            let modes = saddle_modes(&mut Rings, x, &masses, motion).expect("vibrations");
            let mut values = modes.values;
            values.sort_by(f64::total_cmp);
            values
        };
        let flat = curvatures(&Rings::at(&[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]));
        assert_eq!(flat.len(), 30);
        let stiffest = flat[29];
        for power in 1..16 {
            let (sin, cos) = 10.0_f64.powi(-power).sin_cos();
            // About two axes, and with each axis of the coordinates across the rings.
            let turn = [
                [cos, 0.0, sin],
                [sin * sin, cos, -sin * cos],
                [-sin * cos, sin, cos * cos],
            ];
            for first in 0..3 {
                let turn = [0, 1, 2].map(|row| turn[(first + row) % 3]);
                let turned = curvatures(&Rings::at(&turn));
                for (a, b) in turned.iter().zip(&flat) {
                    assert!(
                        (a - b).abs() < 1e-12 * stiffest,
                        "1e-{power}, {first}: {a:e} {b:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn an_overlap_with_a_rigid_motion_is_seen() {
        let (half, root) = (0.5_f64.sqrt(), 1.0 / 3.0_f64.sqrt());
        let eckart = [root, root, root];
        let across = vec![half, -half, 0.0];
        let along = vec![root, root, root];
        assert!(largest_overlap(&[across.clone()], &eckart, 1) < 1e-15);
        assert!((largest_overlap(&[across.clone(), along], &eckart, 1) - 1.0).abs() < 1e-12);
        assert!(
            (largest_overlap(&[across.clone(), across.clone()], &eckart, 1) - 1.0).abs() < 1e-12
        );
        assert!(largest_overlap(&[across, vec![f64::NAN; 3]], &eckart, 1).is_nan());
    }

    struct Diagonal(Vec<f64>);

    impl Pes for Diagonal {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            n_geom: usize,
            _n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let mut value = vec![0.0; v.len()];
            for (slot, (curvature, component)) in value.iter_mut().zip(self.0.iter().zip(v)) {
                *slot = curvature * component;
            }
            let scale = value
                .iter()
                .fold(0.0_f64, |acc, entry| acc.max(entry.abs()));
            Ok(crate::pes::DirectionalProduct::quadratic(
                value,
                v.len() as u64,
                scale,
            ))
        }
    }

    struct Complement {
        axes: Vec<Vec<f64>>,
        curvatures: Vec<f64>,
    }

    impl Pes for Complement {
        fn evaluate(
            &mut self,
            _xs: &[f64],
            n_geom: usize,
            _n_dof: usize,
            _deriv: u8,
        ) -> crate::pes::PesDeriv {
            crate::pes::PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(
            &mut self,
            _x: &[f64],
            v: &[f64],
        ) -> Result<crate::pes::DirectionalProduct, SiError> {
            let mut value = vec![0.0; v.len()];
            for (axis, curvature) in self.axes.iter().zip(&self.curvatures) {
                let coeff = dot(axis, v);
                for (slot, component) in value.iter_mut().zip(axis) {
                    *slot += curvature * coeff * component;
                }
            }
            let scale = value
                .iter()
                .fold(0.0_f64, |acc, entry| acc.max(entry.abs()));
            Ok(crate::pes::DirectionalProduct::quadratic(
                value,
                (v.len() * self.axes.len()) as u64,
                scale,
            ))
        }
    }

    /// Sato LEPS for collinear H + H2 in three dimensions. Analytic Hessian, test surface only.
    ///
    /// The rigid translation and rotation counts are derived from this dimension.
    struct LepsH2;

    const LEPS_WELL: f64 = 0.17446;
    const LEPS_RE: f64 = 1.40083;
    const LEPS_BETA: f64 = 1.027;
    const LEPS_SATO: f64 = 0.132;
    const H_MASS: f64 = 1.00794 * AMU;

    fn leps_pair(r: f64) -> (f64, f64, f64, f64, f64, f64) {
        let x = (-LEPS_BETA * (r - LEPS_RE)).exp();
        let dx = -LEPS_BETA * x;
        let d2x = LEPS_BETA * LEPS_BETA * x;
        let c1 = LEPS_WELL / (1.0 + LEPS_SATO);
        let c3 = LEPS_WELL / (1.0 - LEPS_SATO);
        let e1 = c1 * (x * x - 2.0 * x);
        let e3 = c3 * (x * x + 2.0 * x);
        let de1 = c1 * (2.0 * x - 2.0) * dx;
        let de3 = c3 * (2.0 * x + 2.0) * dx;
        let d2e1 = c1 * (2.0 * dx * dx + (2.0 * x - 2.0) * d2x);
        let d2e3 = c3 * (2.0 * dx * dx + (2.0 * x + 2.0) * d2x);
        (
            0.5 * (e1 + e3),
            0.5 * (e1 - e3),
            0.5 * (de1 + de3),
            0.5 * (de1 - de3),
            0.5 * (d2e1 + d2e3),
            0.5 * (d2e1 - d2e3),
        )
    }

    fn leps_jet(x: &[f64]) -> (f64, [f64; 9], [f64; 81]) {
        let atoms = [[x[0], x[1], x[2]], [x[3], x[4], x[5]], [x[6], x[7], x[8]]];
        let pairs = [(0usize, 1usize), (1, 2), (0, 2)];
        let mut dist = [0.0; 3];
        let mut vecs = [[0.0; 3]; 3];
        let mut q = [0.0; 3];
        let mut j = [0.0; 3];
        let mut dq = [0.0; 3];
        let mut dj = [0.0; 3];
        let mut d2q = [0.0; 3];
        let mut d2j = [0.0; 3];
        for (p, (a, b)) in pairs.iter().enumerate() {
            for axis in 0..3 {
                vecs[p][axis] = atoms[*b][axis] - atoms[*a][axis];
                dist[p] += vecs[p][axis] * vecs[p][axis];
            }
            dist[p] = dist[p].sqrt();
            let radial = leps_pair(dist[p]);
            q[p] = radial.0;
            j[p] = radial.1;
            dq[p] = radial.2;
            dj[p] = radial.3;
            d2q[p] = radial.4;
            d2j[p] = radial.5;
        }
        let exchange =
            j[0] * j[0] + j[1] * j[1] + j[2] * j[2] - j[0] * j[1] - j[1] * j[2] - j[2] * j[0];
        let root = if exchange > 0.0 { exchange.sqrt() } else { 0.0 };
        let alive = root > 1.0e-14;
        let safe = if root > 1.0e-14 { root } else { 1.0e-14 };
        let u = [
            2.0 * j[0] - j[1] - j[2],
            2.0 * j[1] - j[0] - j[2],
            2.0 * j[2] - j[0] - j[1],
        ];
        let mut slope = [0.0; 3];
        if alive {
            for p in 0..3 {
                slope[p] = u[p] / (2.0 * safe);
            }
        }
        let du = [[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]];
        let mut d2_exchange = [[0.0; 3]; 3];
        if alive {
            for a in 0..3 {
                for b in 0..3 {
                    d2_exchange[a][b] = du[a][b] / (2.0 * safe) - slope[a] * slope[b] / safe;
                }
            }
        }
        let mut d_radius = [0.0; 3];
        let mut d2_radius = [[0.0; 3]; 3];
        for a in 0..3 {
            d_radius[a] = dq[a] - slope[a] * dj[a];
            for b in 0..3 {
                d2_radius[a][b] = -d2_exchange[a][b] * dj[a] * dj[b];
            }
        }
        for p in 0..3 {
            d2_radius[p][p] += d2q[p] - slope[p] * d2j[p];
        }
        let energy = q[0] + q[1] + q[2] - root;
        let mut gradient = [0.0; 9];
        let mut hessian = [0.0; 81];
        let mut units = [[0.0; 3]; 3];
        for (p, (atom_a, atom_b)) in pairs.iter().enumerate() {
            let length = if dist[p] > 1.0e-14 { dist[p] } else { 1.0e-14 };
            let mut unit = [0.0; 3];
            for axis in 0..3 {
                unit[axis] = vecs[p][axis] / length;
            }
            let first = d_radius[p];
            let second = d2_radius[p][p];
            let mut block = [[0.0; 3]; 3];
            for row in 0..3 {
                for col in 0..3 {
                    let diagonal = if row == col { 1.0 } else { 0.0 };
                    let outer = unit[row] * unit[col];
                    block[row][col] = first * (diagonal - outer) / length + second * outer;
                }
            }
            let ia = 3 * atom_a;
            let ib = 3 * atom_b;
            for row in 0..3 {
                for col in 0..3 {
                    hessian[(ia + row) * 9 + ia + col] += block[row][col];
                    hessian[(ib + row) * 9 + ib + col] += block[row][col];
                    hessian[(ia + row) * 9 + ib + col] -= block[row][col];
                    hessian[(ib + row) * 9 + ia + col] -= block[row][col];
                }
                gradient[ia + row] -= first * unit[row];
                gradient[ib + row] += first * unit[row];
            }
            units[p] = unit;
        }
        // The exchange couples distinct pairs. Each mixed radial derivative
        // is carried into Cartesian coordinates by that pair's unit vector.
        for p in 0..3 {
            for q in 0..3 {
                if p == q {
                    continue;
                }
                let mixed = d2_radius[p][q];
                let (start_p, end_p) = pairs[p];
                let (start_q, end_q) = pairs[q];
                for (atom_p, sign_p) in [(start_p, -1.0), (end_p, 1.0)] {
                    for (atom_q, sign_q) in [(start_q, -1.0), (end_q, 1.0)] {
                        let coeff = mixed * sign_p * sign_q;
                        let ia = 3 * atom_p;
                        let ib = 3 * atom_q;
                        for row in 0..3 {
                            for col in 0..3 {
                                hessian[(ia + row) * 9 + ib + col] +=
                                    coeff * units[p][row] * units[q][col];
                            }
                        }
                    }
                }
            }
        }
        (energy, gradient, hessian)
    }

    fn leps_saddle() -> (Vec<f64>, f64) {
        let mut lo = 1.5;
        let mut hi = 3.2;
        let bond_slope = |bond: f64| {
            let mut x = [0.0; 9];
            x[0] = -bond;
            x[6] = bond;
            let (_energy, gradient, _hessian) = leps_jet(&x);
            -gradient[0] + gradient[6]
        };
        let mut f_lo = bond_slope(lo);
        let f_hi = bond_slope(hi);
        assert!(f_lo * f_hi < 0.0, "LEPS saddle bracket did not change sign");
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            let f_mid = bond_slope(mid);
            if f_mid * f_lo > 0.0 {
                lo = mid;
                f_lo = f_mid;
            } else {
                hi = mid;
            }
        }
        let bond = 0.5 * (lo + hi);
        let mut x = vec![0.0; 9];
        x[0] = -bond;
        x[6] = bond;
        let (energy, _gradient, _hessian) = leps_jet(&x);
        (x, energy)
    }

    impl Pes for LepsH2 {
        fn spatial_dimension(&self) -> Option<usize> {
            Some(3)
        }

        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut energy = Vec::with_capacity(n_geom);
            let mut gradient = if deriv >= 1 {
                Some(Vec::with_capacity(n_geom * n_dof))
            } else {
                None
            };
            let mut hessian = if deriv >= 2 {
                Some(Vec::with_capacity(n_geom * n_dof * n_dof))
            } else {
                None
            };
            for geometry in 0..n_geom {
                let point = &xs[geometry * n_dof..(geometry + 1) * n_dof];
                let (value, slope, second) = leps_jet(point);
                energy.push(value);
                if let Some(slot) = gradient.as_mut() {
                    slot.extend_from_slice(&slope);
                }
                if let Some(slot) = hessian.as_mut() {
                    slot.extend_from_slice(&second);
                }
            }
            PesDeriv {
                energy,
                gradient,
                hessian,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let (_energy, _gradient, hessian) = leps_jet(x);
            let mut value = vec![0.0; x.len()];
            for row in 0..x.len() {
                for col in 0..x.len() {
                    value[row] += hessian[row * 9 + col] * v[col];
                }
            }
            let mut scale = 1.0;
            for component in &value {
                if component.abs() > scale {
                    scale = component.abs();
                }
            }
            Ok(DirectionalProduct::quadratic(value, 400, scale))
        }
    }

    fn periodic_index_on_cosine<P: Pes>(
        inst: &Instanton,
        beta: f64,
        masses: &[f64],
        pes: &mut P,
    ) -> Result<(usize, usize, usize), SiError> {
        let nodes = orbit::fluctuation_nq(inst.k_count);
        let times: Vec<f64> = (0..nodes).map(|j| beta * j as f64 / nodes as f64).collect();
        let geom = spectral::cosine_path(&inst.coeff, inst.k_count, masses.len(), beta, &times);
        let (samples, n, _) = crate::shooting::jacobi_curvature_samples(
            &inst.coeff,
            inst.k_count,
            beta,
            &times,
            &geom,
            masses,
            pes,
            None,
        )?;
        let mono = crate::shooting::jacobi_monodromy(&samples, n)?;
        let sturm = crate::shooting::sturm_oscillations(&samples, n, beta)
            .map_err(crate::shooting::ConjugateError::into_si)?;
        let flow = crate::shooting::periodic_morse_index(&samples, n, &Default::default())
            .map_err(crate::shooting::ConjugateError::into_si)?;
        if flow != mono.unstable {
            return Err(SiError::runtime(
                "periodic_morse_index disagreed with the monodromy index",
            ));
        }
        Ok((flow, sturm.total, sturm.maslov))
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn h_ch4_300k_shooting_index_matches_the_projected_orbit() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, x_ts, e_ts) = physical_cbe();
        let masses = masses();
        let temperature = 300.0;
        let beta = 1.0 / (KB_DEFAULT * temperature);
        pes.set_phase(Phase::Saddle);
        let (mode, _spectrum, _products) = unstable_direction(
            &mut pes,
            &x_ts,
            &masses,
            spectral::ExternalMotion::Molecule { linear: false },
        )
        .expect("unstable mode");
        let curvature = pes.directional(&x_ts, &mode).expect("rayleigh");
        let mut rayleigh = 0.0;
        for (component, slope) in mode.iter().zip(&curvature.value) {
            rayleigh += component * slope;
        }
        let mut counter = CallCounter::default();
        pes.set_phase(Phase::Orbit);
        let inst = orbit::solve_orbit(
            &orbit::OrbitSeed::Saddle {
                x_ts: &x_ts,
                rayleigh,
                mode: &mode,
            },
            &orbit::OrbitFrame {
                masses: &masses,
                motion: spectral::ExternalMotion::Molecule { linear: false },
            },
            e_ts,
            beta,
            &mut pes,
            &mut counter,
            action_tolerance(),
        )
        .expect("H+CH4 orbit");
        let started = std::time::Instant::now();
        let (negative, oscillations, maslov) =
            periodic_index_on_cosine(&inst, beta, &masses, &mut pes).expect("index");
        let wall_s = started.elapsed().as_secs_f64();
        eprintln!(
            "H+CH4 300 K shooting negative {negative} osc {oscillations} maslov {maslov} projected {} wall {wall_s:.6}",
            inst.index
        );
        assert!(inst.index >= 0);
        assert_eq!(negative, inst.index as usize);
        assert_eq!(negative, 1);
    }

    /// From 70 to 74 K the terminal jump of the strict continuation raises the
    /// merit. It is retaken in shorter rungs and ends on the orbit of the
    /// default route.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn h_ch4_72k_strict_rate_retakes_its_terminal_jump() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, x_ts, e_ts) = physical_cbe();
        let masses = masses();
        let beta = 1.0 / (KB_DEFAULT * spectral::pre_codata_kelvin(72.0));
        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        let mut rate = |strict: bool| {
            let mut options = crate::ColdOptions::default();
            options.certify.strict = strict;
            crate::cold_ln_kappa_with_options(&mut pes, &system, beta, options).expect("cold rate")
        };
        let default = rate(false);
        let strict = rate(true);
        assert_eq!(strict.index_one_count, 1);
        assert!(strict.rejected > 0, "no jump was retaken");
        assert!(
            (strict.log_kappa - default.log_kappa).abs() <= strict.bar + default.bar,
            "strict {} bar {:.3e}, default {} bar {:.3e}",
            strict.log_kappa,
            strict.bar,
            default.log_kappa,
            default.bar
        );
    }

    #[test]
    fn leps_saddle_has_one_negative_curvature() {
        let (x_ts, energy) = leps_saddle();
        let (_value, gradient, hessian) = leps_jet(&x_ts);
        let mut slope = 0.0;
        for component in gradient {
            if component.abs() > slope {
                slope = component.abs();
            }
        }
        assert!(slope < 1.0e-8, "saddle gradient {slope}");
        assert!(energy.is_finite());
        let mut weighted = hessian;
        let root = H_MASS.sqrt();
        for row in 0..9 {
            for col in 0..9 {
                weighted[row * 9 + col] /= root * root;
            }
        }
        let (values, _vectors) = crate::linalg::eigh(&weighted, 9).expect("saddle spectrum");
        let negative = values.iter().filter(|value| **value < -1.0e-12).count();
        let kernel = values.iter().filter(|value| value.abs() <= 1.0e-12).count();
        assert_eq!(negative, 1, "saddle eigenvalues {values:?}");
        assert_eq!(kernel, 5, "saddle eigenvalues {values:?}");
    }

    #[test]
    fn h_h2_300k_collinear_orbit_is_refused_and_the_saddle_period_is_counted() {
        let (x_ts, e_ts) = leps_saddle();
        let masses = vec![H_MASS; 9];
        let beta = 1.0 / (KB_DEFAULT * 300.0);
        let mut pes = LepsH2;
        pes.set_phase(Phase::Saddle);
        let (mode, _spectrum, _products) = unstable_direction(
            &mut pes,
            &x_ts,
            &masses,
            spectral::ExternalMotion::Molecule { linear: false },
        )
        .expect("unstable mode");
        let curvature = pes.directional(&x_ts, &mode).expect("rayleigh");
        let mut rayleigh = 0.0;
        for (component, slope) in mode.iter().zip(&curvature.value) {
            rayleigh += component * slope;
        }
        let mut counter = CallCounter::default();
        pes.set_phase(Phase::Orbit);
        let refused = orbit::solve_orbit(
            &orbit::OrbitSeed::Saddle {
                x_ts: &x_ts,
                rayleigh,
                mode: &mode,
            },
            &orbit::OrbitFrame {
                masses: &masses,
                motion: spectral::ExternalMotion::Molecule { linear: false },
            },
            e_ts,
            beta,
            &mut pes,
            &mut counter,
            action_tolerance(),
        );
        let Err(error) = refused else {
            panic!("a nonlinear frame on the collinear saddle must refuse");
        };
        assert!(
            matches!(
                error,
                SiError::RotationalRankMismatch {
                    orbit_rot_rank: 3,
                    ts_rot_rank: 2,
                }
            ),
            "{error}"
        );
        let (_energy, _gradient, hessian) = leps_jet(&x_ts);
        let root = H_MASS.sqrt();
        let mut weighted = hessian;
        for row in 0..9 {
            for col in 0..9 {
                weighted[row * 9 + col] /= root * root;
            }
        }
        let samples = vec![crate::shooting::JacobiSample {
            duration: beta,
            tau: 0.5 * beta,
            curvature: weighted.to_vec(),
        }];
        let mono = crate::shooting::jacobi_monodromy(&samples, 9).expect("monodromy");
        let sturm = crate::shooting::sturm_oscillations(&samples, 9, beta)
            .map_err(crate::shooting::ConjugateError::into_si)
            .expect("sturm");
        eprintln!(
            "H+H2 saddle period 300 K negative {} osc {} maslov {}",
            mono.unstable, sturm.total, sturm.maslov
        );
        assert_eq!(mono.unstable, 5);
        assert_eq!(sturm.total, 5);
        assert_eq!(sturm.maslov, 5);
    }

    #[test]
    fn collinear_h3_cold_rate_keeps_five_rigid_modes_and_a_finite_log_kappa() {
        let (x_ts, e_ts) = leps_saddle();
        let masses = vec![H_MASS; 9];
        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        let motion = crate::cold::system_motion(&system).expect("frame");
        let modes = crate::cold::system_rigid_modes(&system).expect("rigid modes");
        assert_eq!(
            (modes.translations, modes.rotations, modes.count()),
            (3, 2, 5)
        );
        let (eckart, _log_i, _moments) = spectral::eckart_basis(&x_ts, &masses).expect("eckart");
        assert_eq!(eckart.len() / x_ts.len(), 5);

        let mut pes = LepsH2;
        let (_mode, spectrum, _) =
            unstable_direction(&mut pes, &x_ts, &masses, motion).expect("unstable mode");
        let lowest = spectrum.iter().copied().fold(f64::INFINITY, f64::min);
        let omega_b = (-lowest).sqrt();
        let beta_c = 2.0 * spectral::PI / omega_b;
        let crossover = 1.0 / (KB_DEFAULT * beta_c);
        let temperature = 0.75 * crossover;
        let ratio = temperature / crossover;
        assert!(
            (0.7..0.8).contains(&ratio),
            "T/Tc {ratio} from Tc {crossover}"
        );
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let mut options = crate::ColdOptions::default();
        options.certify.strict = true;
        let rate =
            crate::cold_ln_kappa_with_options(&mut pes, &system, beta, options).expect("cold rate");
        assert!(rate.log_kappa.is_finite(), "log_kappa {}", rate.log_kappa);
        crate::cold::tests::assert_certified(&rate, 1);
        eprintln!(
            "collinear H3 Tc {crossover:.6} K T {temperature:.6} K log_kappa {:.12} bar {:.3e}",
            rate.log_kappa, rate.bar
        );

        // The even grid keeps the same two rotations.
        let even = uniform_ln_kappa(&mut LepsH2, &system, temperature).expect("even grid");
        let shift = (even.log_kappa - rate.log_kappa).abs();
        assert!(
            shift <= even.bar + rate.bar,
            "even grid {} +- {:.1e}, chirped {} +- {:.1e}",
            even.log_kappa,
            even.bar,
            rate.log_kappa,
            rate.bar
        );
        assert!((even.log_rot - rate.log_rot).abs() < 1e-8);

        // A linear saddle has no rotation about its axis, and a bent orbit has.
        let mut bent = [x_ts.clone(), x_ts.clone()].concat();
        rotational_piece(&bent, 2, &masses, &x_ts, true).expect("a linear orbit");
        bent[10] += 1e-3;
        assert!(rotational_piece(&bent, 2, &masses, &x_ts, true).is_err());

        let forced = crate::galerkin::rigid_generators(
            &x_ts,
            1,
            beta,
            &masses,
            crate::galerkin::dealias_m(1),
            spectral::ExternalMotion::Molecule { linear: false },
            true,
        );
        assert!(
            matches!(
                forced,
                Err(SiError::RotationalRankMismatch {
                    orbit_rot_rank: 3,
                    ts_rot_rank: 2,
                })
            ),
            "a forced nonlinear frame must refuse, got {forced:?}"
        );
    }

    /// Orbit calls in gradients, with two for a Hessian-vector product.
    fn orbit_cost(rate: &crate::ColdRate) -> u64 {
        rate.forces + 2 * rate.orbit_hvps
    }

    /// The rate on interpolated and on surface Hessians, which have to agree
    /// within the bar with at most half the calls and no second search.
    fn both_searches<P: Pes>(
        surface: &mut P,
        system: &crate::ColdSystem<'_>,
        beta: f64,
    ) -> [crate::ColdRate; 2] {
        let [direct, found] = [
            crate::ColdCurvature::Surface,
            crate::ColdCurvature::Interpolated,
        ]
        .map(|curvature| {
            let options = crate::ColdOptions {
                curvature,
                ..crate::ColdOptions::default()
            };
            crate::cold_ln_kappa_with_options(surface, system, beta, options).expect("cold rate")
        });
        let miss = (found.log_kappa - direct.log_kappa).abs();
        assert!(miss <= direct.bar.min(found.bar), "{miss:.3e}");
        assert!(
            found.carried_fallback.is_none(),
            "{:?}",
            found.carried_fallback
        );
        let costs = (orbit_cost(&found), orbit_cost(&direct));
        assert!(2 * costs.0 <= costs.1, "{costs:?}");
        [direct, found]
    }

    #[test]
    fn h_h2_orbit_search_on_interpolated_hessians_agrees_with_the_direct_one() {
        let (x_ts, e_ts) = leps_saddle();
        let masses = vec![H_MASS; 9];
        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        for kelvin in [300.0, 200.0, 150.0, 120.0, 100.0] {
            both_searches(&mut LepsH2, &system, 1.0 / (KB_DEFAULT * kelvin));
        }
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn cbe_orbit_search_on_interpolated_hessians_keeps_the_100_kelvin_certificate() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, saddle, energy) = physical_cbe();
        let system = crate::ColdSystem {
            masses: &masses(),
            x_ts: &saddle,
            e_ts: energy,
            molecule: true,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * spectral::pre_codata_kelvin(100.0));
        for rate in both_searches(&mut pes, &system, beta) {
            let miss = (rate.log_kappa - 28.543_903_915_777).abs();
            assert!(miss <= rate.bar, "{miss:.3e} against {:.3e}", rate.bar);
        }
    }

    /// The orbits at 70 and 90 K are accepted after the check of the shift has
    /// measured their distance again, at 70 K after another step as well. At
    /// 84 K the numerical libraries decide whether it needs new Hessians.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn stale_hessians_do_not_end_the_interpolated_search() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (mut pes, saddle, energy) = physical_cbe();
        let system = crate::ColdSystem {
            masses: &masses(),
            x_ts: &saddle,
            e_ts: energy,
            molecule: true,
            periodic: false,
        };
        for (kelvin, direct) in [
            (70.0, 54.749076857),
            (84.0, 39.782767531),
            (90.0, 35.010175889),
        ] {
            let beta = 1.0 / (KB_DEFAULT * spectral::pre_codata_kelvin(kelvin));
            let options = crate::ColdOptions {
                curvature: crate::ColdCurvature::Interpolated,
                ..crate::ColdOptions::default()
            };
            let rate = crate::cold_ln_kappa_with_options(&mut pes, &system, beta, options)
                .expect("cold rate");
            let miss = (rate.log_kappa - direct).abs();
            assert!(miss <= rate.bar, "{kelvin} K: {miss:.3e}");
            assert!(rate.carried_fallback.is_none(), "{kelvin} K");
        }
    }

    /// H + CH4 as an engine that makes whole Hessians.
    struct WholeCbe {
        surface: CbePes,
        /// Those of the determinant are not counted.
        hessians: u64,
        phase: Phase,
    }

    impl Pes for WholeCbe {
        fn spatial_dimension(&self) -> Option<usize> {
            self.surface.spatial_dimension()
        }

        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            self.surface.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.surface.directional(x, v)
        }

        fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
            self.hessians += u64::from(self.phase != Phase::Hill);
            crate::dense_hessian(&mut self.surface, x).map(Some)
        }

        fn set_phase(&mut self, phase: Phase) {
            self.phase = phase;
            self.surface.set_phase(phase);
        }
    }

    /// The Hessians of the last step are stale here, and those at the accepted
    /// orbit are not.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn whole_hessians_keep_the_orbit_of_the_interpolated_search() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        let (surface, saddle, energy) = physical_cbe();
        let system = crate::ColdSystem {
            masses: &masses(),
            x_ts: &saddle,
            e_ts: energy,
            molecule: true,
            periodic: false,
        };
        let mut surface = WholeCbe {
            surface,
            hessians: 0,
            phase: Phase::Saddle,
        };
        let beta = 1.0 / (KB_DEFAULT * 100.0);
        let mut run = |curvature| {
            surface.hessians = 0;
            let options = crate::ColdOptions {
                curvature,
                ..crate::ColdOptions::default()
            };
            let rate = crate::cold_ln_kappa_with_options(&mut surface, &system, beta, options)
                .expect("cold rate");
            (rate, surface.hessians)
        };
        let (direct, all) = run(crate::ColdCurvature::Surface);
        let (found, few) = run(crate::ColdCurvature::Interpolated);
        let miss = (found.log_kappa - direct.log_kappa).abs();
        assert!(miss <= found.bar, "{miss:.3e}");
        assert!(found.carried_fallback.is_none());
        assert!(found.orbit_hvps > 0);
        assert!(4 * few < all, "{few} beside {all}");
    }

    /// Call profile of the uniform route on H + CH4 under each cost switch.
    /// Run with `--ignored --nocapture`; it asserts nothing.
    #[test]
    #[ignore = "profile: prints call counts per switch (requires --features cbe-surface)"]
    fn profile_uniform_route_switches() {
        let _serial = CBE_TEST_LOCK.lock().expect("CBE test lock");
        // 16384-bead jet-Hessian references at the i-PI beta, and the
        // temperature that gives the crate that beta.
        let kb_ratio = 3.1668152e-06 / KB_DEFAULT;
        let cases: Vec<(f64, f64)> = std::env::var("SI_PROFILE_TEMPS")
            .ok()
            .map(|v| {
                v.split(',')
                    .map(|t| {
                        let t: f64 = t.parse().expect("temperature");
                        let reference = if t == 300.0 {
                            2.2734060879806015
                        } else if t == 150.0 {
                            11.450226201786528
                        } else {
                            f64::NAN
                        };
                        (t, reference)
                    })
                    .collect()
            })
            .unwrap_or_else(|| vec![(300.0, 2.2734060879806015), (150.0, 11.450226201786528)]);
        let (mut pes, saddle, energy) = physical_cbe();
        let set = |name: &str| std::env::var(name).is_ok();
        let shared = orbit::OrbitOptions {
            secant_jacobian: set("SI_PROFILE_SECANT_JACOBIAN"),
            carry_hessians: set("SI_PROFILE_HESSIAN_CARRY"),
            root_predictor: set("SI_PROFILE_ROOT_PREDICTOR"),
            amplitude_root: if std::env::var("SI_PROFILE_SECANT").is_ok() {
                crate::orbit::AmplitudeRoot::Secant
            } else {
                crate::orbit::AmplitudeRoot::Bisection
            },
            ..Default::default()
        };
        let target = std::env::var("SI_PROFILE_TARGET")
            .ok()
            .map(|target| target.parse().expect("target"));
        let hill_base = hill::HillOptions::default()
            .with_ln_kappa_target(target)
            .expect("target");
        let factors: Vec<f64> = std::env::var("SI_PROFILE_RUNG_FACTORS")
            .ok()
            .map(|v| v.split(',').map(|f| f.parse().expect("factor")).collect())
            .unwrap_or_else(|| vec![1.0]);
        let schedules: Vec<(usize, bool)> = std::env::var("SI_PROFILE_RUNGS")
            .ok()
            .map(|v| {
                v.split(',')
                    .map(|r| {
                        let sqrt = r.ends_with('s');
                        (r.trim_end_matches('s').parse().expect("rungs"), sqrt)
                    })
                    .collect()
            })
            .unwrap_or_else(|| vec![(2, false)]);
        let switches: Vec<(bool, bool)> = std::env::var("SI_PROFILE_SWITCHES")
            .ok()
            .map(|v| {
                v.split(',')
                    .map(|p| (p.contains('t'), p.contains('i')))
                    .collect()
            })
            .unwrap_or_else(|| vec![(false, false), (true, false), (false, true), (true, true)]);
        let mut runs = Vec::new();
        for &f in &factors {
            for &s in &schedules {
                for &(g, i) in &switches {
                    runs.push((f, s, g, i));
                }
            }
        }
        for (rung, (rungs, sqrt), two_grid, interp) in runs {
            let mut options = orbit::OrbitOptions {
                rungs,
                sqrt_spacing: sqrt,
                rung_factor: rung,
                ..shared
            };
            let hill = hill_base.with_two_grid(two_grid).with_interpolation(interp);
            for &(t, reference) in &cases {
                if std::env::var("SI_PROFILE_BRACKET").is_ok() {
                    // The bracket of the cubic (a - 14/5)^3 on [1, 3].
                    let slope = |a: f64| (a - 2.8_f64).powi(3);
                    options.amplitude_bracket = Some((1.0, slope(1.0), 3.0, slope(3.0)));
                } else {
                    options.amplitude_bracket = None;
                }
                let start = std::time::Instant::now();
                let got =
                    cbe_ln_kappa_with(&mut pes, &saddle, energy, t * kb_ratio, &options, &hill);
                let wall = start.elapsed().as_secs_f64();
                if let Ok(r) = &got {
                    if std::env::var("SI_PROFILE_NEWTON").is_ok() {
                        for it in &r.newton {
                            eprintln!(
                                "NEWTON it={} res={:.3e} step={:.3e} krylov={} ls={:?} acc={}",
                                it.iteration,
                                it.residual_norm,
                                it.step_norm,
                                it.krylov_iterations,
                                it.line_search,
                                it.accepted
                            );
                        }
                    }
                }
                match got {
                    Ok(r) => eprintln!(
                        "PROFILE rung={rung} rungs={rungs} sqrt={sqrt} two_grid={two_grid} interp={interp} T={t} k={} nq={} ln_kappa={:.12} gap={:+.3e} bar={:.2e} forces={} hvps={} orbit_forces={} orbit_hvps={} saddle_hvps={} hill_hvps={} newton_steps={} equiv={} wall={wall:.3}",
                        r.k_count,
                        r.nodes,
                        r.log_kappa,
                        r.log_kappa - reference,
                        r.bar,
                        r.forces,
                        r.hvps,
                        r.orbit_forces,
                        r.orbit_hvps,
                        r.saddle_hvps,
                        r.hill_final_hvps,
                        r.newton.len(),
                        r.forces + 2 * r.hvps
                    ),
                    Err(e) => eprintln!("PROFILE rung={rung} rungs={rungs} sqrt={sqrt} two_grid={two_grid} interp={interp} T={t} error {e}"),
                }
            }
        }
    }
}
