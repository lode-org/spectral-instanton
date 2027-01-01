//! Force-provider adapter for comparing chirped and uniform rates.
//! Positions and positive gradient components use bohr and hartree/bohr throughout.

use spectral_instanton::{
    cold_ln_kappa_from_uniform_on_map, cold_ln_kappa_with_orbit, cold_orbit_from_uniform,
    uniform_ln_kappa_refined_with, ColdOptions, ColdSystem, HillOptions, OrbitOptions, Pes,
    PesDeriv, Phase, SiError, KB_DEFAULT,
};
use spectral_instanton::{cosine_path, ChirpMap};
use std::f64::consts::{PI, TAU};
use std::ffi::c_char;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{panic, ptr, slice};

#[path = "surface_rates/phase.rs"]
mod phase;
use phase::PhaseCall;

/// Copy the corrected chirp center and width on the calling thread.
/// Returns one inside its orbit callback or after a successful chirped rate.
///
/// # Safety
/// A non-null output must point to two writable doubles.
#[no_mangle]
pub unsafe extern "C" fn spectral_observed_phase(out: *mut f64) -> i32 {
    let Some((center, width)) = phase::observed() else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    unsafe {
        *out = center;
        *out.add(1) = width;
    }
    1
}

type Evaluate = unsafe extern "C" fn(usize, u32, *const f64, *mut f64, *mut f64) -> i32;

type Product = unsafe extern "C" fn(usize, u32, *const f64, *const f64, *mut f64) -> i32;

type Orbit = unsafe extern "C" fn(usize, usize, *const f64) -> i32;

fn observe(
    phase: &PhaseCall,
    callback: Orbit,
    coeff: &[f64],
    k: usize,
    d: usize,
    map: Option<ChirpMap>,
) -> Result<(), SiError> {
    let rows = 2 * k;
    let angles: Result<Vec<_>, SiError> = (0..rows)
        .map(|i| {
            let theta = TAU * i as f64 / rows as f64;
            let folded = if theta > PI { TAU - theta } else { theta };
            Ok(match map {
                Some(m) => m.forward(folded)?,
                None => folded,
            })
        })
        .collect();
    let path = cosine_path(coeff, k, d, TAU, &angles?);
    if phase.observe(map.map(|m| (m.theta_star, m.sigma)), || unsafe {
        callback(rows, d, path.as_ptr())
    }) != 0
    {
        return Err(SiError::runtime("orbit callback failed"));
    }
    Ok(())
}

struct Surface {
    callback: Evaluate,
    product_callback: Option<Product>,
    phase: u32,
    step: f64,
}

impl Surface {
    fn one(&self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let mut energy = 0.0;
        let mut grad = vec![0.0; x.len()];
        let code = unsafe {
            (self.callback)(
                x.len(),
                self.phase,
                x.as_ptr(),
                &mut energy,
                grad.as_mut_ptr(),
            )
        };
        if code != 0 || !energy.is_finite() || grad.iter().any(|v| !v.is_finite()) {
            return Err(SiError::runtime("surface evaluation failed"));
        }
        Ok((energy, grad))
    }
}

impl Pes for Surface {
    fn set_phase(&mut self, phase: Phase) {
        self.phase = match phase {
            Phase::Saddle => 0,
            Phase::Orbit => 1,
            Phase::Hill => 2,
            Phase::Surrogate => 3,
        };
    }
    fn has_directional_second_derivative(&self) -> bool {
        false
    }
    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        if let Some(callback) = self.product_callback {
            let mut hv = vec![0.0; x.len()];
            let status =
                unsafe { callback(x.len(), self.phase, x.as_ptr(), v.as_ptr(), hv.as_mut_ptr()) };
            match status {
                0 if hv.iter().all(|v| v.is_finite()) => return Ok(hv),
                1 => {}
                _ => return Err(SiError::runtime("surface Hessian product failed")),
            }
        }
        let norm = v.iter().fold(0.0_f64, |acc, &value| acc.hypot(value));
        if norm == 0.0 {
            return Ok(vec![0.0; x.len()]);
        }
        let shifted = |offset: f64| -> Result<Vec<f64>, SiError> {
            let point: Vec<_> = x
                .iter()
                .zip(v)
                .map(|(&a, &b)| a + offset * (b / norm))
                .collect();
            Ok(self.one(&point)?.1)
        };
        // Fourth-order central stencil with a direction-independent physical displacement.
        let h = self.step;
        let (plus, minus, wide_plus, wide_minus) = (
            shifted(h)?,
            shifted(-h)?,
            shifted(2.0 * h)?,
            shifted(-2.0 * h)?,
        );
        Ok((0..x.len())
            .map(|i| {
                norm * (8.0 * (plus[i] - minus[i]) - (wide_plus[i] - wide_minus[i])) / (12.0 * h)
            })
            .collect())
    }
    fn evaluate(&mut self, path: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
        let mut energy = Vec::with_capacity(n);
        let mut gradient = (deriv >= 1).then(Vec::new);
        let mut hessian = (deriv >= 2).then(Vec::new);
        for x in path.chunks_exact(d) {
            let (e, g) = self.one(x).expect("energy and gradient");
            energy.push(e);
            if let Some(out) = &mut gradient {
                out.extend(g);
            }
            if let Some(out) = &mut hessian {
                let mut block = vec![0.0; d * d];
                for col in 0..d {
                    let mut v = vec![0.0; d];
                    v[col] = 1.0;
                    for (row, val) in self
                        .product(x, &v)
                        .expect("Hessian action")
                        .into_iter()
                        .enumerate()
                    {
                        block[row * d + col] = val;
                    }
                }
                out.extend(block);
            }
        }
        PesDeriv {
            energy,
            gradient,
            hessian,
        }
    }
}

/// Evaluate one fixed-environment rate. Return 0 on success and 1 on refusal.
///
/// # Safety
/// `x` and `masses` each contain `d` doubles. `out` holds three doubles
/// (ln kappa, error estimate and Euclidean action). `err` holds `err_len` bytes.
/// The evaluation callback fills one energy and `d` gradient components.
/// The orbit callback receives the full-period positions sampled at equal imaginary times.
#[no_mangle]
pub unsafe extern "C" fn spectral_surface_rate(
    callback: Evaluate,
    orbit: Orbit,
    d: usize,
    x: *const f64,
    masses: *const f64,
    temperature: f64,
    step: f64,
    chirped: bool,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        spectral_surface_rate_with_mode(
            callback,
            orbit,
            d,
            x,
            masses,
            temperature,
            step,
            u8::from(chirped),
            out,
            err,
            err_len,
        )
    }
}

/// Evaluate a uniform (0), chirped (1), or strictly certified chirped (2) rate.
/// The refined and gpridge entries also take 3: the seeded chirped orbit alone.
///
/// # Safety
/// The pointer and callback requirements are identical to [`spectral_surface_rate`].
#[no_mangle]
pub unsafe extern "C" fn spectral_surface_rate_with_mode(
    callback: Evaluate,
    orbit: Orbit,
    d: usize,
    x: *const f64,
    masses: *const f64,
    temperature: f64,
    step: f64,
    mode: u8,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        spectral_surface_rate_with_symmetry(
            callback,
            orbit,
            d,
            x,
            masses,
            temperature,
            step,
            mode,
            false,
            out,
            err,
            err_len,
        )
    }
}

/// Evaluate a rate with molecular translation and rotation projection when requested.
///
/// # Safety
/// The pointer and callback requirements are identical to [`spectral_surface_rate`].
#[no_mangle]
pub unsafe extern "C" fn spectral_surface_rate_with_symmetry(
    callback: Evaluate,
    orbit: Orbit,
    d: usize,
    x: *const f64,
    masses: *const f64,
    temperature: f64,
    step: f64,
    mode: u8,
    molecule: bool,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        spectral_surface_rate_with_product(
            callback,
            None,
            orbit,
            d,
            x,
            masses,
            temperature,
            step,
            mode,
            molecule,
            out,
            err,
            err_len,
        )
    }
}

/// A Hessian-product callback returns 0 for a supplied product, 1 to use
/// the gradient stencil, or a negative value for a calculation failure.
///
/// # Safety
/// The pointers follow [`spectral_surface_rate`]. The optional product callback
/// reads two arrays of `d` doubles and writes one array of `d` doubles.
#[no_mangle]
pub unsafe extern "C" fn spectral_surface_rate_with_product(
    callback: Evaluate,
    product_callback: Option<Product>,
    orbit: Orbit,
    d: usize,
    x: *const f64,
    masses: *const f64,
    temperature: f64,
    step: f64,
    mode: u8,
    molecule: bool,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    let mut diagnostics = [0; 4];
    unsafe {
        spectral_surface_rate_refined(
            callback,
            product_callback,
            orbit,
            d,
            x,
            masses,
            temperature,
            step,
            mode,
            molecule,
            0,
            0,
            ptr::null(),
            diagnostics.as_mut_ptr(),
            out,
            err,
            err_len,
        )
    }
}

/// Refine an orbit with a cosine-basis floor. An optional measured seed is expressed
/// in ordinary physical-time cosine coefficients, mode-major, in bohr. Positive floors
/// select the same action allowance in both formulations.
///
/// # Safety
/// The base arguments follow [`spectral_surface_rate_with_product`]. A nonempty seed
/// contains `seed_cosines*d` readable doubles. The four writable diagnostic slots hold
/// observed cosines, half-period collocation nodes, determinant nodes (uniform) or
/// panels (chirped), and the confirmed index. Unreached stages leave their slots zero.
#[no_mangle]
pub unsafe extern "C" fn spectral_surface_rate_refined(
    callback: Evaluate,
    product_callback: Option<Product>,
    orbit: Orbit,
    d: usize,
    x: *const f64,
    masses: *const f64,
    temperature: f64,
    step: f64,
    mode: u8,
    molecule: bool,
    minimum_cosines: usize,
    seed_cosines: usize,
    seed_coeff: *const f64,
    diagnostics: *mut usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        spectral_surface_rate_refined_on_map(
            callback,
            product_callback,
            orbit,
            d,
            x,
            masses,
            temperature,
            step,
            mode,
            molecule,
            minimum_cosines,
            seed_cosines,
            seed_coeff,
            diagnostics,
            out,
            err,
            err_len,
            ptr::null(),
        )
    }
}

/// Refine a strict seeded rate with an optional independently fitted chirp map.
///
/// # Safety
/// The arguments follow [`spectral_surface_rate_refined`]. A non-null chirp
/// points to two readable doubles containing the center in radians and the width.
#[no_mangle]
pub unsafe extern "C" fn spectral_surface_rate_refined_on_map(
    callback: Evaluate,
    product_callback: Option<Product>,
    orbit: Orbit,
    d: usize,
    x: *const f64,
    masses: *const f64,
    temperature: f64,
    step: f64,
    mode: u8,
    molecule: bool,
    minimum_cosines: usize,
    seed_cosines: usize,
    seed_coeff: *const f64,
    diagnostics: *mut usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
    chirp: *const f64,
) -> i32 {
    let phase = PhaseCall::begin();
    if diagnostics.is_null() || (!chirp.is_null() && (mode != 2 || seed_cosines == 0)) {
        return 1;
    }
    unsafe {
        ptr::write_bytes(diagnostics, 0, 4);
    }
    if d == 0
        || minimum_cosines > spectral_instanton::COSINE_LIMIT
        || seed_cosines > spectral_instanton::COSINE_LIMIT
        || (seed_cosines > 0 && seed_coeff.is_null())
        || seed_cosines
            .checked_mul(d)
            .filter(|n| *n <= isize::MAX as usize / 8)
            .is_none()
        || mode > 2
        || x.is_null()
        || masses.is_null()
        || out.is_null()
        || err.is_null()
        || err_len == 0
        || !temperature.is_finite()
        || temperature <= 0.0
        || !step.is_finite()
        || step <= 0.0
    {
        return 1;
    }
    let rate = panic::catch_unwind(|| -> Result<[f64; 3], SiError> {
        let prescribed = if chirp.is_null() {
            None
        } else {
            let pair = unsafe { slice::from_raw_parts(chirp, 2) };
            Some(ChirpMap::new(pair[0], pair[1])?)
        };
        let mut surface = Surface {
            callback,
            product_callback,
            phase: 0,
            step,
        };
        let x = unsafe { slice::from_raw_parts(x, d) };
        let masses = unsafe { slice::from_raw_parts(masses, d) };
        let e_ts = surface.one(x)?.0;
        let seed = unsafe { measured_seed(seed_cosines, seed_coeff, d) }?;
        unsafe {
            solve(
                &phase,
                prescribed,
                &mut surface,
                orbit,
                x,
                masses,
                e_ts,
                temperature,
                mode,
                molecule,
                minimum_cosines,
                seed,
                temperature,
                diagnostics,
            )
        }
    });
    let status = report(rate, out, err, err_len);
    phase.finish(status == 0);
    status
}

/// Refine an orbit measured at `seed_temperature` for a target `temperature`.
///
/// Uniform mode ignores `seed_temperature`; chirped modes require it to be
/// finite and positive when a seed is supplied.
///
/// # Safety
/// The pointer and callback requirements are identical to
/// [`spectral_surface_rate_refined`].
#[no_mangle]
pub unsafe extern "C" fn spectral_surface_rate_refined_with_seed_temperature(
    callback: Evaluate,
    product_callback: Option<Product>,
    orbit: Orbit,
    d: usize,
    x: *const f64,
    masses: *const f64,
    temperature: f64,
    seed_temperature: f64,
    step: f64,
    mode: u8,
    molecule: bool,
    minimum_cosines: usize,
    seed_cosines: usize,
    seed_coeff: *const f64,
    diagnostics: *mut usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    let phase = PhaseCall::begin();
    if diagnostics.is_null() {
        return 1;
    }
    unsafe {
        ptr::write_bytes(diagnostics, 0, 4);
    }
    if d == 0
        || minimum_cosines > spectral_instanton::COSINE_LIMIT
        || seed_cosines > spectral_instanton::COSINE_LIMIT
        || (seed_cosines > 0 && seed_coeff.is_null())
        || seed_cosines
            .checked_mul(d)
            .filter(|n| *n <= isize::MAX as usize / 8)
            .is_none()
        || mode > 3
        || x.is_null()
        || masses.is_null()
        || out.is_null()
        || err.is_null()
        || err_len == 0
        || !temperature.is_finite()
        || temperature <= 0.0
        || !step.is_finite()
        || step <= 0.0
        || (mode != 0
            && seed_cosines > 0
            && (!seed_temperature.is_finite() || seed_temperature <= 0.0))
    {
        return 1;
    }
    let rate = panic::catch_unwind(|| -> Result<[f64; 3], SiError> {
        let mut surface = Surface {
            callback,
            product_callback,
            phase: 0,
            step,
        };
        let x = unsafe { slice::from_raw_parts(x, d) };
        let masses = unsafe { slice::from_raw_parts(masses, d) };
        let e_ts = surface.one(x)?.0;
        let seed = unsafe { measured_seed(seed_cosines, seed_coeff, d) }?;
        unsafe {
            solve_with_seed_temperature(
                &phase,
                &mut surface,
                SeedTemperatureSolve {
                    orbit,
                    x,
                    masses,
                    e_ts,
                    temperature,
                    seed_temperature,
                    mode,
                    molecule,
                    minimum_cosines,
                    seed,
                    diagnostics,
                },
            )
        }
    });
    let status = report(rate, out, err, err_len);
    phase.finish(status == 0);
    status
}

/// The seeded chirped orbit alone (mode 3), continued from the temperature at
/// which the seed solves the orbit equations.
///
/// # Safety
/// The arguments follow [`spectral_surface_rate_refined`]; the seed is required.
#[no_mangle]
pub unsafe extern "C" fn spectral_surface_chirped_orbit(
    callback: Evaluate,
    product_callback: Option<Product>,
    orbit: Orbit,
    d: usize,
    x: *const f64,
    masses: *const f64,
    temperature: f64,
    seed_temperature: f64,
    step: f64,
    molecule: bool,
    minimum_cosines: usize,
    seed_cosines: usize,
    seed_coeff: *const f64,
    diagnostics: *mut usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    let phase = PhaseCall::begin();
    if diagnostics.is_null() {
        return 1;
    }
    unsafe {
        ptr::write_bytes(diagnostics, 0, 4);
    }
    if d == 0
        || minimum_cosines > spectral_instanton::COSINE_LIMIT
        || seed_cosines == 0
        || seed_cosines > spectral_instanton::COSINE_LIMIT
        || seed_coeff.is_null()
        || seed_cosines
            .checked_mul(d)
            .filter(|n| *n <= isize::MAX as usize / 8)
            .is_none()
        || x.is_null()
        || masses.is_null()
        || out.is_null()
        || err.is_null()
        || err_len == 0
        || !temperature.is_finite()
        || temperature <= 0.0
        || !seed_temperature.is_finite()
        || seed_temperature <= 0.0
        || !step.is_finite()
        || step <= 0.0
    {
        return 1;
    }
    let rate = panic::catch_unwind(|| -> Result<[f64; 3], SiError> {
        let mut surface = Surface {
            callback,
            product_callback,
            phase: 0,
            step,
        };
        let x = unsafe { slice::from_raw_parts(x, d) };
        let masses = unsafe { slice::from_raw_parts(masses, d) };
        let e_ts = surface.one(x)?.0;
        let seed = unsafe { measured_seed(seed_cosines, seed_coeff, d) }?;
        unsafe {
            solve(
                &phase,
                None,
                &mut surface,
                orbit,
                x,
                masses,
                e_ts,
                temperature,
                3,
                molecule,
                minimum_cosines,
                seed,
                seed_temperature,
                diagnostics,
            )
        }
    });
    let status = report(rate, out, err, err_len);
    phase.finish(false);
    status
}

thread_local! {
    static HILL_TWO_GRID: Cell<bool> = const { Cell::new(true) };
    static HILL_INTERPOLATION: Cell<bool> = const { Cell::new(false) };
    static HILL_TARGET: Cell<Option<f64>> = const { Cell::new(None) };
}

fn hill_for_this_thread() -> Result<HillOptions, SiError> {
    let two_grid = HILL_TWO_GRID.with(Cell::get);
    let interpolation = HILL_INTERPOLATION.with(Cell::get);
    let target = HILL_TARGET.with(Cell::get);
    HillOptions::default()
        .with_two_grid(two_grid)
        .with_interpolation(interpolation)
        .with_ln_kappa_target(target)
}

/// Set the `ln κ` target of later uniform solves on this thread; zero restores
/// the library constant. Returns nonzero for a negative or nonfinite value.
#[no_mangle]
pub extern "C" fn spectral_set_ln_kappa_target(target: f64) -> i32 {
    let value = if target == 0.0 { None } else { Some(target) };
    match HillOptions::default().with_ln_kappa_target(value) {
        Ok(options) => {
            HILL_TARGET.with(|cell| cell.set(options.ln_kappa_target));
            0
        }
        Err(_) => 1,
    }
}

/// Measure later uniform solves on this thread with fluctuation Hessians on
/// nested coarser grids, interpolated in the orbit's cosine basis (nonzero),
/// or at every Hill node (zero, the default).
#[no_mangle]
pub extern "C" fn spectral_set_hill_interpolation(enabled: i32) {
    HILL_INTERPOLATION.with(|cell| cell.set(enabled != 0));
}

/// The choice of [`spectral_set_orbit_secant_jacobian`].
static ORBIT_SECANT_JACOBIAN: AtomicBool = AtomicBool::new(false);

/// Update the uniform route's factored orbit Jacobian with Bofill's secant
/// update after each accepted Newton step (nonzero), or reuse it unchanged
/// until a step fails (zero, the default).
#[no_mangle]
pub extern "C" fn spectral_set_orbit_secant_jacobian(enabled: i32) {
    ORBIT_SECANT_JACOBIAN.store(enabled != 0, Ordering::Relaxed);
}

/// Accept later uniform solves on this thread by the two-grid action estimate
/// (nonzero) or by solving again at twice the count (zero). The library
/// default is the estimate.
#[no_mangle]
pub extern "C" fn spectral_set_uniform_two_grid(enabled: i32) {
    HILL_TWO_GRID.with(|cell| cell.set(enabled != 0));
}

/// The supplied physical-time cosine coefficients, when a seed is present.
///
/// # Safety
/// A nonempty seed contains `seed_cosines*d` readable doubles.
unsafe fn measured_seed<'a>(
    seed_cosines: usize,
    seed_coeff: *const f64,
    d: usize,
) -> Result<Option<(&'a [f64], usize)>, SiError> {
    if seed_cosines == 0 {
        return Ok(None);
    }
    let c = unsafe { slice::from_raw_parts(seed_coeff, seed_cosines * d) };
    if !c.iter().all(|q| q.is_finite()) {
        return Err(SiError::value("nonfinite orbit seed"));
    }
    Ok(Some((c, seed_cosines)))
}

/// Solve one orbit and its fluctuation factor on any surface contract.
///
/// # Safety
/// `diagnostics` holds four writable slots and `orbit` follows
/// [`spectral_surface_rate`].
#[allow(clippy::too_many_arguments)]
unsafe fn solve<P: Pes>(
    phase: &PhaseCall,
    prescribed: Option<ChirpMap>,
    surface: &mut P,
    orbit: Orbit,
    x: &[f64],
    masses: &[f64],
    e_ts: f64,
    temperature: f64,
    mode: u8,
    molecule: bool,
    minimum_cosines: usize,
    seed: Option<(&[f64], usize)>,
    seed_temperature: f64,
    diagnostics: *mut usize,
) -> Result<[f64; 3], SiError> {
    let d = x.len();
    let system = ColdSystem {
        masses,
        x_ts: x,
        e_ts,
        molecule,
        periodic: false,
    };
    let record = |c: &[f64], k: usize, map| {
        unsafe {
            *diagnostics = k;
            *diagnostics.add(1) = spectral_instanton::dealias_m(k) + 1;
        }
        observe(phase, orbit, c, k, d, map)
    };
    if mode == 3 {
        // The chirped orbit alone. Its fluctuation factor is left to the
        // caller, which hands the physical-time orbit to the uniform route.
        let mut options = ColdOptions::default();
        options.minimum_cosines = options.minimum_cosines.max(minimum_cosines);
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let seed_beta = 1.0 / (KB_DEFAULT * seed_temperature);
        let (coeff, k) =
            seed.ok_or_else(|| SiError::value("the chirped orbit needs a uniform seed"))?;
        let r = cold_orbit_from_uniform(
            surface,
            &system,
            beta,
            seed_beta,
            options,
            coeff,
            k,
            |c, k, map| record(c, k, Some(map)),
        )?;
        unsafe {
            *diagnostics.add(2) = 0;
            *diagnostics.add(3) = 0;
        }
        Ok([f64::NAN, f64::NAN, r.action])
    } else if mode != 0 {
        let mut options = ColdOptions::default();
        options.certify.strict = mode == 2 || minimum_cosines > 0;
        options.minimum_cosines = options.minimum_cosines.max(minimum_cosines);
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let r = match seed {
            Some((coeff, k)) => cold_ln_kappa_from_uniform_on_map(
                surface,
                &system,
                beta,
                options,
                coeff,
                k,
                prescribed,
                |c, k, map| record(c, k, Some(map)),
            )?,
            None => cold_ln_kappa_with_orbit(surface, &system, beta, options, |c, k, map| {
                record(c, k, Some(map))
            })?,
        };
        unsafe {
            *diagnostics.add(2) = r.det_panels;
            *diagnostics.add(3) = r.index_one_count;
        }
        Ok([r.log_kappa, r.bar, r.action])
    } else {
        let options = OrbitOptions {
            secant_jacobian: ORBIT_SECANT_JACOBIAN.load(Ordering::Relaxed),
            ..Default::default()
        };
        let hill = hill_for_this_thread()?;
        let r = uniform_ln_kappa_refined_with(
            surface,
            &system,
            temperature,
            minimum_cosines,
            seed,
            &options,
            &hill,
            |c, k| record(c, k, None),
        )?;
        unsafe {
            *diagnostics.add(2) = r.nodes;
            *diagnostics.add(3) = 1;
        }
        Ok([r.log_kappa, r.bar, r.action])
    }
}

struct SeedTemperatureSolve<'a> {
    orbit: Orbit,
    x: &'a [f64],
    masses: &'a [f64],
    e_ts: f64,
    temperature: f64,
    seed_temperature: f64,
    mode: u8,
    molecule: bool,
    minimum_cosines: usize,
    seed: Option<(&'a [f64], usize)>,
    diagnostics: *mut usize,
}

unsafe fn solve_with_seed_temperature<P: Pes>(
    phase: &PhaseCall,
    surface: &mut P,
    request: SeedTemperatureSolve<'_>,
) -> Result<[f64; 3], SiError> {
    let SeedTemperatureSolve {
        orbit,
        x,
        masses,
        e_ts,
        temperature,
        seed_temperature,
        mode,
        molecule,
        minimum_cosines,
        seed,
        diagnostics,
    } = request;
    // Mode 3 is the chirped orbit alone, which carries its own seed temperature.
    if mode == 0 || mode == 3 || seed.is_none() || seed_temperature == temperature {
        return unsafe {
            solve(
                phase,
                None,
                surface,
                orbit,
                x,
                masses,
                e_ts,
                temperature,
                mode,
                molecule,
                minimum_cosines,
                seed,
                seed_temperature,
                diagnostics,
            )
        };
    }
    let d = x.len();
    let system = ColdSystem {
        masses,
        x_ts: x,
        e_ts,
        molecule,
        periodic: false,
    };
    let record = |c: &[f64], k: usize, map| {
        unsafe {
            *diagnostics = k;
            *diagnostics.add(1) = spectral_instanton::dealias_m(k) + 1;
        }
        observe(phase, orbit, c, k, d, map)
    };
    let mut options = ColdOptions::default();
    options.certify.strict = mode == 2 || minimum_cosines > 0;
    if minimum_cosines > options.minimum_cosines {
        options.minimum_cosines = minimum_cosines;
    }
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let (coeff, k) = seed.ok_or_else(|| SiError::value("missing uniform orbit seed"))?;
    let rate = spectral_instanton::cold_ln_kappa_from_uniform_with_seed_beta(
        surface,
        &system,
        beta,
        options,
        spectral_instanton::UniformSeed {
            coeff,
            k_count: k,
            beta: 1.0 / (KB_DEFAULT * seed_temperature),
        },
        |c, k, map| record(c, k, Some(map)),
    )?;
    unsafe {
        *diagnostics.add(2) = rate.det_panels;
        *diagnostics.add(3) = rate.index_one_count;
    }
    Ok([rate.log_kappa, rate.bar, rate.action])
}

/// Copy a rate to `out`, or the refusal message to `err`.
fn report(
    rate: std::thread::Result<Result<[f64; 3], SiError>>,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    let message = match rate {
        Ok(Ok(buf)) => {
            unsafe { ptr::copy_nonoverlapping(buf.as_ptr(), out, 3) };
            return 0;
        }
        Ok(Err(e)) => e.to_string(),
        Err(e) => e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "spectral evaluation panicked".into()),
    };
    let n = message.len().min(err_len - 1);
    unsafe {
        ptr::copy_nonoverlapping(message.as_ptr(), err.cast(), n);
        *err.add(n) = 0;
    }
    1
}

#[cfg(feature = "gpridge")]
thread_local! {
    static GP_PRODUCTS: std::cell::Cell<[[u64; 3]; 4]> = const { std::cell::Cell::new([[0; 3]; 4]) };
}

/// Copy directional product counts from the calling thread's last GP solve.
/// Rows are saddle, orbit, Hill and surrogate. Columns are bare saddle,
/// saddle plus posterior, and physical surface. Returns 1 for a short buffer.
///
/// # Safety
/// A non-null `counts` must hold at least `size` writable u64 values.
#[cfg(feature = "gpridge")]
#[no_mangle]
pub unsafe extern "C" fn spectral_gpridge_directional_counts(counts: *mut u64, size: usize) -> i32 {
    if counts.is_null() || size < 12 {
        return 1;
    }
    let products = GP_PRODUCTS.get();
    unsafe { ptr::copy_nonoverlapping(products.as_ptr().cast::<u64>(), counts, 12) };
    0
}

/// Refine an orbit whose Newton Jacobian comes from a gpridge process.
///
/// Every energy and gradient the solve requests from the callback joins a
/// Gaussian process loaded from the gpridge C API at `capi`. The orbit
/// optimizer reads its Hessians from the saddle Hessian plus the posterior
/// mean of that process, so the orbit costs gradients alone. With `hill_gp`
/// the fluctuation Hessians come from the process as well. Otherwise they
/// come from the product callback or the gradient stencil.
///
/// # Safety
/// The base arguments follow [`spectral_surface_rate_refined`]. `capi` is a
/// NUL-terminated path, `saddle_hessian` holds `d*d` doubles in
/// hartree/bohr², and `stats` holds seven writable counters: true energy,
/// gradient and Hessian requests, process Hessians, process predictions,
/// fits and observations. `gp_sigma2` is the squared gradient noise of the
/// surface in (hartree/bohr)², `gp_jitter` the numerical diagonal shift and
/// `gp_max_iter` the hyperparameter iteration budget. A nonpositive value
/// keeps the library default for that setting. `prior_count` earlier
/// measurements on the same surface train the process before the solve.
/// With `orbit_from_surface` the orbit Newton Jacobian reads the product
/// callback or the gradient stencil while the process learns the orbit
/// gradients for the fluctuation Hessians. `prior_x` and `prior_gradient`
/// hold `prior_count*d` doubles and `prior_energy` holds `prior_count`, in
/// bohr and hartree.
#[cfg(feature = "gpridge")]
#[no_mangle]
pub unsafe extern "C" fn spectral_surface_rate_gpridge(
    callback: Evaluate,
    product_callback: Option<Product>,
    orbit: Orbit,
    d: usize,
    x: *const f64,
    masses: *const f64,
    temperature: f64,
    step: f64,
    mode: u8,
    molecule: bool,
    minimum_cosines: usize,
    seed_cosines: usize,
    seed_coeff: *const f64,
    capi: *const c_char,
    saddle_hessian: *const f64,
    hill_gp: bool,
    orbit_from_surface: bool,
    gp_sigma2: f64,
    gp_jitter: f64,
    gp_max_iter: i32,
    prior_count: usize,
    prior_x: *const f64,
    prior_energy: *const f64,
    prior_gradient: *const f64,
    stats: *mut u64,
    diagnostics: *mut usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    use spectral_instanton::{GpCurvaturePes, HillPolicy};
    GP_PRODUCTS.set([[0; 3]; 4]);
    let phase = PhaseCall::begin();
    if diagnostics.is_null() || stats.is_null() {
        return 1;
    }
    unsafe {
        ptr::write_bytes(diagnostics, 0, 4);
        ptr::write_bytes(stats, 0, 7);
    }
    if d == 0
        || d % 3 != 0
        || minimum_cosines > spectral_instanton::COSINE_LIMIT
        || seed_cosines > spectral_instanton::COSINE_LIMIT
        || (seed_cosines > 0 && seed_coeff.is_null())
        || seed_cosines
            .checked_mul(d)
            .filter(|n| *n <= isize::MAX as usize / 8)
            .is_none()
        || d.checked_mul(d)
            .filter(|n| *n <= isize::MAX as usize / 8)
            .is_none()
        || mode > 3
        || x.is_null()
        || masses.is_null()
        || capi.is_null()
        || saddle_hessian.is_null()
        || (prior_count > 0
            && (prior_x.is_null() || prior_energy.is_null() || prior_gradient.is_null()))
        || prior_count
            .checked_mul(d)
            .filter(|n| *n <= isize::MAX as usize / 8)
            .is_none()
        || out.is_null()
        || err.is_null()
        || err_len == 0
        || !temperature.is_finite()
        || temperature <= 0.0
        || !step.is_finite()
        || step <= 0.0
    {
        return 1;
    }
    let rate = panic::catch_unwind(|| -> Result<[f64; 3], SiError> {
        let surface = Surface {
            callback,
            product_callback,
            phase: 0,
            step,
        };
        let x = unsafe { slice::from_raw_parts(x, d) };
        let masses = unsafe { slice::from_raw_parts(masses, d) };
        let h_ts = unsafe { slice::from_raw_parts(saddle_hessian, d * d) };
        if !h_ts.iter().all(|q| q.is_finite()) {
            return Err(SiError::value("nonfinite saddle Hessian"));
        }
        let library = unsafe { std::ffi::CStr::from_ptr(capi) }
            .to_str()
            .map_err(|_| SiError::value("the gpridge library path must be UTF-8"))?;
        let e_ts = surface.one(x)?.0;
        let policy = if hill_gp {
            HillPolicy::Gp
        } else {
            HillPolicy::True
        };
        let mut pes = GpCurvaturePes::new(
            surface,
            std::path::Path::new(library),
            x,
            e_ts,
            h_ts,
            policy,
            |cfg| {
                if gp_sigma2 > 0.0 {
                    cfg.sigma2 = gp_sigma2;
                }
                if gp_jitter > 0.0 {
                    cfg.jitter_sigma2 = gp_jitter;
                }
                if gp_max_iter > 0 {
                    cfg.max_iter = gp_max_iter;
                }
            },
        )?;
        pes.set_orbit_curvature_from_surface(orbit_from_surface);
        if prior_count > 0 {
            let xs = unsafe { slice::from_raw_parts(prior_x, prior_count * d) };
            let energies = unsafe { slice::from_raw_parts(prior_energy, prior_count) };
            let gradients = unsafe { slice::from_raw_parts(prior_gradient, prior_count * d) };
            if !xs
                .iter()
                .chain(energies)
                .chain(gradients)
                .all(|q| q.is_finite())
            {
                return Err(SiError::value("nonfinite prior measurement"));
            }
            pes.learn_points(xs, prior_count, energies, gradients);
        }
        let seed = unsafe { measured_seed(seed_cosines, seed_coeff, d) }?;
        let solved = unsafe {
            solve(
                &phase,
                None,
                &mut pes,
                orbit,
                x,
                masses,
                e_ts,
                temperature,
                mode,
                molecule,
                minimum_cosines,
                seed,
                temperature,
                diagnostics,
            )
        };
        let counts = pes.stats;
        GP_PRODUCTS.set(counts.directional_products);
        let row = [
            counts.true_energy_calls,
            counts.true_gradient_calls,
            counts.true_hessian_calls,
            counts.gp_hessians,
            counts.gp_predictions,
            counts.fits,
            counts.observations,
        ];
        unsafe { ptr::copy_nonoverlapping(row.as_ptr(), stats, 7) };
        solved
    });
    let status = report(rate, out, err, err_len);
    phase.finish(status == 0);
    status
}

/// Refine a gpridge orbit measured at `seed_temperature`.
///
/// Uniform mode ignores `seed_temperature`; chirped modes require it to be
/// finite and positive when a seed is supplied.
///
/// # Safety
/// The pointer and callback requirements are identical to
/// [`spectral_surface_rate_gpridge`].
#[cfg(feature = "gpridge")]
#[no_mangle]
pub unsafe extern "C" fn spectral_surface_rate_gpridge_with_seed_temperature(
    callback: Evaluate,
    product_callback: Option<Product>,
    orbit: Orbit,
    d: usize,
    x: *const f64,
    masses: *const f64,
    temperature: f64,
    seed_temperature: f64,
    step: f64,
    mode: u8,
    molecule: bool,
    minimum_cosines: usize,
    seed_cosines: usize,
    seed_coeff: *const f64,
    capi: *const c_char,
    saddle_hessian: *const f64,
    hill_gp: bool,
    orbit_from_surface: bool,
    gp_sigma2: f64,
    gp_jitter: f64,
    gp_max_iter: i32,
    prior_count: usize,
    prior_x: *const f64,
    prior_energy: *const f64,
    prior_gradient: *const f64,
    stats: *mut u64,
    diagnostics: *mut usize,
    out: *mut f64,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    if mode == 0 || seed_cosines == 0 || seed_temperature == temperature {
        return unsafe {
            spectral_surface_rate_gpridge(
                callback,
                product_callback,
                orbit,
                d,
                x,
                masses,
                temperature,
                step,
                mode,
                molecule,
                minimum_cosines,
                seed_cosines,
                seed_coeff,
                capi,
                saddle_hessian,
                hill_gp,
                orbit_from_surface,
                gp_sigma2,
                gp_jitter,
                gp_max_iter,
                prior_count,
                prior_x,
                prior_energy,
                prior_gradient,
                stats,
                diagnostics,
                out,
                err,
                err_len,
            )
        };
    }
    use spectral_instanton::{GpCurvaturePes, HillPolicy};
    GP_PRODUCTS.set([[0; 3]; 4]);
    let phase = PhaseCall::begin();
    if diagnostics.is_null() || stats.is_null() {
        return 1;
    }
    unsafe {
        ptr::write_bytes(diagnostics, 0, 4);
        ptr::write_bytes(stats, 0, 7);
    }
    if d == 0
        || d % 3 != 0
        || minimum_cosines > spectral_instanton::COSINE_LIMIT
        || seed_cosines > spectral_instanton::COSINE_LIMIT
        || seed_coeff.is_null()
        || seed_cosines
            .checked_mul(d)
            .filter(|n| *n <= isize::MAX as usize / 8)
            .is_none()
        || d.checked_mul(d)
            .filter(|n| *n <= isize::MAX as usize / 8)
            .is_none()
        || mode > 2
        || x.is_null()
        || masses.is_null()
        || capi.is_null()
        || saddle_hessian.is_null()
        || (prior_count > 0
            && (prior_x.is_null() || prior_energy.is_null() || prior_gradient.is_null()))
        || prior_count
            .checked_mul(d)
            .filter(|n| *n <= isize::MAX as usize / 8)
            .is_none()
        || out.is_null()
        || err.is_null()
        || err_len == 0
        || !temperature.is_finite()
        || temperature <= 0.0
        || !seed_temperature.is_finite()
        || seed_temperature <= 0.0
        || !step.is_finite()
        || step <= 0.0
    {
        return 1;
    }
    let rate = panic::catch_unwind(|| -> Result<[f64; 3], SiError> {
        let surface = Surface {
            callback,
            product_callback,
            phase: 0,
            step,
        };
        let x = unsafe { slice::from_raw_parts(x, d) };
        let masses = unsafe { slice::from_raw_parts(masses, d) };
        let h_ts = unsafe { slice::from_raw_parts(saddle_hessian, d * d) };
        if !h_ts.iter().all(|q| q.is_finite()) {
            return Err(SiError::value("nonfinite saddle Hessian"));
        }
        let library = unsafe { std::ffi::CStr::from_ptr(capi) }
            .to_str()
            .map_err(|_| SiError::value("the gpridge library path must be UTF-8"))?;
        let e_ts = surface.one(x)?.0;
        let policy = if hill_gp {
            HillPolicy::Gp
        } else {
            HillPolicy::True
        };
        let mut pes = GpCurvaturePes::new(
            surface,
            std::path::Path::new(library),
            x,
            e_ts,
            h_ts,
            policy,
            |cfg| {
                if gp_sigma2 > 0.0 {
                    cfg.sigma2 = gp_sigma2;
                }
                if gp_jitter > 0.0 {
                    cfg.jitter_sigma2 = gp_jitter;
                }
                if gp_max_iter > 0 {
                    cfg.max_iter = gp_max_iter;
                }
            },
        )?;
        pes.set_orbit_curvature_from_surface(orbit_from_surface);
        if prior_count > 0 {
            let xs = unsafe { slice::from_raw_parts(prior_x, prior_count * d) };
            let energies = unsafe { slice::from_raw_parts(prior_energy, prior_count) };
            let gradients = unsafe { slice::from_raw_parts(prior_gradient, prior_count * d) };
            if !xs
                .iter()
                .chain(energies)
                .chain(gradients)
                .all(|q| q.is_finite())
            {
                return Err(SiError::value("nonfinite prior measurement"));
            }
            pes.learn_points(xs, prior_count, energies, gradients);
        }
        let seed = unsafe { measured_seed(seed_cosines, seed_coeff, d) }?;
        let solved = unsafe {
            solve_with_seed_temperature(
                &phase,
                &mut pes,
                SeedTemperatureSolve {
                    orbit,
                    x,
                    masses,
                    e_ts,
                    temperature,
                    seed_temperature,
                    mode,
                    molecule,
                    minimum_cosines,
                    seed,
                    diagnostics,
                },
            )
        };
        let counts = pes.stats;
        GP_PRODUCTS.set(counts.directional_products);
        let row = [
            counts.true_energy_calls,
            counts.true_gradient_calls,
            counts.true_hessian_calls,
            counts.gp_hessians,
            counts.gp_predictions,
            counts.fits,
            counts.observations,
        ];
        unsafe {
            ptr::copy_nonoverlapping(row.as_ptr(), stats, 7);
        }
        solved
    });
    let status = report(rate, out, err, err_len);
    phase.finish(status == 0);
    status
}
