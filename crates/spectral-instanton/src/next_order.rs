//! One-dimensional anharmonic diagrams from HVP directional derivatives.
//!
//! `action_diagrams` is the open-chain kink contraction: the fluctuation
//! Green's function on the complement of the time-translation mode, the
//! quartic, sunset and tadpole weights, and the collective Jacobian of the
//! removed mode. That contraction is the coefficient checked against
//! `quartic_two_loop`. It is not the pinned flux-prefactor formula of
//! Dušek, Lawrence and Richardson (arXiv:2509.01454). The thermal rate
//! correction lives in `pinned_flux`.

use crate::error::SiError;
use crate::gamma2::quartic_two_loop;
use crate::hvp_jet::{hvp_tower_from_force, Tay};
use crate::linalg;
use crate::quantum_rate::Eckart;
use crate::spectral::PI;

/// Open Dirichlet chain, or a periodic ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagramBoundary {
    Open,
    Periodic,
}

/// One bead path and the scalar derivatives along it.
pub struct DiagramPath<'a> {
    pub mass: f64,
    pub dt: f64,
    pub curvature: &'a [f64],
    pub third: &'a [f64],
    pub fourth: &'a [f64],
    /// `dx/dτ` at the same nodes. Its mode is removed.
    pub velocity: Option<&'a [f64]>,
    /// `d²x/dτ²` at the same nodes. It supplies the collective Jacobian.
    pub acceleration: Option<&'a [f64]>,
    pub boundary: DiagramBoundary,
}

/// The four kink diagrams and their sum.
///
/// This is the collective-coordinate contraction used for the quartic kink.
/// A periodic call removes the time-translation mode and keeps every other
/// eigenvalue, including a negative one. The pinned flux prefactor of
/// arXiv:2509.01454 (35c) is `pinned_flux`, not this function.
#[derive(Clone, Debug)]
pub struct ActionDiagrams {
    pub quartic: f64,
    pub sunset: f64,
    pub tadpole: f64,
    pub collective: f64,
    pub gamma1: f64,
    /// Eigenvalue of the mode removed as the time translation, if one was.
    pub removed_eigenvalue: Option<f64>,
    pub negative_count: usize,
}

/// Leading instanton logarithm plus `k0 (1 + ℏ Γ₁)` and `k0 exp(ℏ Γ₁)`.
#[derive(Clone, Debug)]
pub struct FirstOrderRate {
    pub gamma1: f64,
    pub hbar: f64,
    pub hbar_gamma1: f64,
    pub linear_ln_kappa: f64,
    pub cumulant_ln_kappa: f64,
}

/// HTML (12), `k_inst,1 = k_inst,0 [1 + ℏ Γ_1]`, and the cumulant
/// `k_inst,0 exp(ℏ Γ_1)`, as logarithms, for `|ℏ Γ_1| < 1`.
///
/// `gamma1` is HTML (11), `Γ_x + Γ_t − Γ_r`. The factor `ℏ` is an argument;
/// it is not inserted inside the diagrams.
pub fn apply_first_order(
    leading_ln_kappa: f64,
    gamma1: f64,
    hbar: f64,
) -> Result<FirstOrderRate, SiError> {
    if !leading_ln_kappa.is_finite() || !gamma1.is_finite() || !(hbar > 0.0) {
        return Err(SiError::value("the first-order correction is not finite"));
    }
    let hbar_gamma1 = hbar * gamma1;
    if !hbar_gamma1.is_finite() || hbar_gamma1.abs() >= 1.0 {
        return Err(SiError::value(
            "the first-order factor lies outside the expansion disk",
        ));
    }
    let linear = rgsafemath_core::ln1p_certified(hbar_gamma1);
    if !linear.is_finite() {
        return Err(SiError::runtime("the linear rate factor was not finite"));
    }
    Ok(FirstOrderRate {
        gamma1,
        hbar,
        hbar_gamma1,
        linear_ln_kappa: leading_ln_kappa + linear,
        cumulant_ln_kappa: leading_ln_kappa + hbar_gamma1,
    })
}

/// Wick sum of one open or periodic chain.
///
/// `curvature`, `third` and `fourth` are `V''`, `V'''` and `V''''`. The
/// weights are `−1/8`, `+1/12`, `+1/8` and the collective `−1/2` contraction
/// of the removed time-translation mode. Those weights reproduce the quartic
/// kink coefficient. They are not the pinned normal-mode formulas (35a–c):
/// this matrix is the full fluctuation operator, and the collective Jacobian
/// stands in place of the flux prefactor `Φ`.
pub fn action_diagrams(path: &DiagramPath<'_>) -> Result<ActionDiagrams, SiError> {
    let n = path.curvature.len();
    if n < 2
        || path.third.len() != n
        || path.fourth.len() != n
        || !(path.mass > 0.0)
        || !(path.dt > 0.0)
    {
        return Err(SiError::value("action diagrams"));
    }
    if path
        .curvature
        .iter()
        .chain(path.third)
        .chain(path.fourth)
        .any(|value| !value.is_finite())
    {
        return Err(SiError::value("action diagrams"));
    }
    let (evals, evecs) = match path.boundary {
        DiagramBoundary::Open => open_spectrum(path)?,
        DiagramBoundary::Periodic => linalg::eigh(&periodic_matrix(path)?, n)?,
    };
    let mut removed = None;
    if let Some(velocity) = path.velocity {
        if velocity.len() != n || velocity.iter().any(|value| !value.is_finite()) {
            return Err(SiError::value("diagram velocity"));
        }
        let index = max_overlap(&evecs, n, velocity)?;
        removed = Some(evals[index]);
        let diagrams = contract(&evals, &evecs, path, Some(index))?;
        let negative_count = negative_modes(&evals, Some(index));
        return Ok(ActionDiagrams {
            negative_count,
            removed_eigenvalue: removed,
            ..diagrams
        });
    }
    let diagrams = contract(&evals, &evecs, path, None)?;
    Ok(ActionDiagrams {
        negative_count: negative_modes(&evals, None),
        removed_eigenvalue: removed,
        ..diagrams
    })
}

fn negative_modes(evals: &[f64], skip: Option<usize>) -> usize {
    evals
        .iter()
        .enumerate()
        .filter(|(index, value)| Some(*index) != skip && **value < 0.0)
        .count()
}

fn open_spectrum(path: &DiagramPath<'_>) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let n = path.curvature.len();
    let kin = path.mass / path.dt;
    let mut diagonal = vec![0.0; n];
    let mut off = vec![0.0; n - 1];
    for i in 0..n {
        diagonal[i] = 2.0 * kin + path.curvature[i] * path.dt;
        if i + 1 < n {
            off[i] = -kin;
        }
    }
    stevd(&diagonal, &off)
}

fn stevd(diagonal: &[f64], sub: &[f64]) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let n = diagonal.len();
    if n == 0 || sub.len() + 1 != n {
        return Err(SiError::value("tridiagonal eigenproblem"));
    }
    let mut evals = diagonal.to_vec();
    let mut off = sub.to_vec();
    let mut vectors = vec![0.0; n * n];
    let mut work = [0.0];
    let mut iwork = [0i32];
    let mut info = 0i32;
    unsafe {
        lapack::dstevd(
            b'V',
            n as i32,
            &mut evals,
            &mut off,
            &mut vectors,
            n as i32,
            &mut work,
            -1,
            &mut iwork,
            -1,
            &mut info,
        );
    }
    let lwork = work[0] as i32;
    let liwork = iwork[0];
    if lwork <= 0 || liwork <= 0 {
        return Err(SiError::runtime("dstevd workspace query was not positive"));
    }
    evals = diagonal.to_vec();
    off = sub.to_vec();
    let mut work = vec![0.0; lwork as usize];
    let mut iwork = vec![0i32; liwork as usize];
    info = 0;
    unsafe {
        lapack::dstevd(
            b'V',
            n as i32,
            &mut evals,
            &mut off,
            &mut vectors,
            n as i32,
            &mut work,
            lwork,
            &mut iwork,
            liwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(
            "dstevd did not factor the fluctuation chain",
        ));
    }
    let mut row_major = vec![0.0; n * n];
    for mode in 0..n {
        for row in 0..n {
            row_major[row * n + mode] = vectors[mode * n + row];
        }
    }
    Ok((evals, row_major))
}

fn periodic_matrix(path: &DiagramPath<'_>) -> Result<Vec<f64>, SiError> {
    let n = path.curvature.len();
    let period = path.dt * n as f64;
    let mut spike = vec![0.0; n];
    spike[0] = 1.0;
    let column = spectral_second_derivative(&spike, period)?;
    let mut matrix = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let lag = (i + n - j) % n;
            let laplacian = 0.5 * (column[lag] + column[(n - lag) % n]);
            matrix[i * n + j] = path.dt * (-path.mass * laplacian);
        }
        matrix[i * n + i] += path.dt * path.curvature[i];
    }
    Ok(matrix)
}

/// Second derivative of one period of samples, by the discrete Fourier series.
pub fn spectral_second_derivative(samples: &[f64], period: f64) -> Result<Vec<f64>, SiError> {
    let n = samples.len();
    if n < 2 || !(period > 0.0) || samples.iter().any(|value| !value.is_finite()) {
        return Err(SiError::value("spectral second derivative"));
    }
    let mut out = vec![0.0; n];
    for k in 0..n {
        let freq = if k <= n / 2 {
            k as f64
        } else {
            k as f64 - n as f64
        };
        let omega = 2.0 * PI * freq / period;
        let mut re = 0.0;
        let mut im = 0.0;
        for (j, value) in samples.iter().enumerate() {
            let angle = 2.0 * PI * (k as f64) * (j as f64) / (n as f64);
            re += value * rgsafemath_core::cos_certified(angle);
            im -= value * rgsafemath_core::sin_certified(angle);
        }
        let scale = n as f64;
        re /= scale;
        im /= scale;
        let weight = -(omega * omega);
        for j in 0..n {
            let angle = 2.0 * PI * (k as f64) * (j as f64) / (n as f64);
            out[j] += weight
                * (re * rgsafemath_core::cos_certified(angle)
                    - im * rgsafemath_core::sin_certified(angle));
        }
    }
    if out.iter().any(|value| !value.is_finite()) {
        return Err(SiError::runtime(
            "the spectral second derivative was not finite",
        ));
    }
    Ok(out)
}

fn contract(
    evals: &[f64],
    evecs: &[f64],
    path: &DiagramPath<'_>,
    skip: Option<usize>,
) -> Result<ActionDiagrams, SiError> {
    let n = path.curvature.len();
    let mut green = vec![0.0; n * n];
    let mut mode_diag = vec![0.0; n];
    for mode in 0..n {
        if Some(mode) == skip {
            continue;
        }
        let lambda = evals[mode];
        if lambda == 0.0 || !lambda.is_finite() {
            return Err(SiError::runtime("a kept fluctuation eigenvalue vanished"));
        }
        for i in 0..n {
            let left = evecs[i * n + mode];
            mode_diag[i] += left * left / lambda;
            for j in 0..n {
                green[i * n + j] += left * evecs[j * n + mode] / lambda;
            }
        }
    }
    let mut quartic = 0.0;
    for i in 0..n {
        quartic += path.fourth[i] * path.dt * mode_diag[i] * mode_diag[i];
    }
    quartic *= -0.125;
    let mut sunset = 0.0;
    for i in 0..n {
        let mut image = 0.0;
        for j in 0..n {
            let kernel = green[i * n + j];
            image += kernel * kernel * kernel * path.third[j] * path.dt;
        }
        sunset += path.third[i] * path.dt * image;
    }
    sunset /= 12.0;
    let mut weighted = vec![0.0; n];
    for i in 0..n {
        weighted[i] = path.third[i] * path.dt * mode_diag[i];
    }
    let mut tadpole = 0.0;
    for i in 0..n {
        let mut image = 0.0;
        for j in 0..n {
            image += green[i * n + j] * weighted[j];
        }
        tadpole += weighted[i] * image;
    }
    tadpole *= 0.125;
    let collective = match (path.velocity, path.acceleration, skip) {
        (Some(velocity), Some(acceleration), Some(skip)) => {
            collective_diagram(evals, evecs, velocity, acceleration, &mode_diag, path, skip)?
        }
        (None, None, None) => 0.0,
        _ => {
            return Err(SiError::value(
                "the collective diagram needs a velocity and an acceleration",
            ))
        }
    };
    let gamma1 = quartic + sunset + tadpole + collective;
    if !gamma1.is_finite() {
        return Err(SiError::runtime("the spatial correction was not finite"));
    }
    Ok(ActionDiagrams {
        quartic,
        sunset,
        tadpole,
        collective,
        gamma1,
        removed_eigenvalue: None,
        negative_count: 0,
    })
}

fn collective_diagram(
    evals: &[f64],
    evecs: &[f64],
    velocity: &[f64],
    acceleration: &[f64],
    mode_diag: &[f64],
    path: &DiagramPath<'_>,
    skip: usize,
) -> Result<f64, SiError> {
    let n = velocity.len();
    if acceleration.len() != n {
        return Err(SiError::value("diagram acceleration"));
    }
    let norm = velocity.iter().map(|value| value * value).sum::<f64>();
    if !(norm > 0.0) {
        return Err(SiError::runtime("the orbit velocity vanished"));
    }
    let mut amplitude = vec![0.0; n];
    for mode in 0..n {
        if mode == skip {
            continue;
        }
        let mut coeff = 0.0;
        for i in 0..n {
            coeff += evecs[i * n + mode] * acceleration[i];
        }
        let weight = -coeff / norm;
        let lambda = evals[mode];
        for i in 0..n {
            amplitude[i] += evecs[i * n + mode] * weight / lambda;
        }
    }
    let mut collective = 0.0;
    for i in 0..n {
        collective += amplitude[i] * mode_diag[i] * path.third[i] * path.dt;
    }
    Ok(-0.5 * collective)
}

fn max_overlap(evecs: &[f64], n: usize, vector: &[f64]) -> Result<usize, SiError> {
    let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
    if !(norm > 0.0) {
        return Err(SiError::runtime("the projected vector vanished"));
    }
    let mut best = -1.0_f64;
    let mut index = 0usize;
    for mode in 0..n {
        let mut dot = 0.0;
        for i in 0..n {
            dot += evecs[i * n + mode] * vector[i];
        }
        let overlap = dot.abs() / norm;
        if overlap > best {
            best = overlap;
            index = mode;
        }
    }
    Ok(index)
}

pub(crate) struct EckartSamples {
    pub(crate) position: Vec<f64>,
    pub(crate) velocity: Vec<f64>,
    pub(crate) acceleration: Vec<f64>,
    pub(crate) action: f64,
}

pub(crate) fn eckart_force(barrier: &Eckart, x: &[Tay]) -> Result<Vec<Tay>, SiError> {
    if x.len() != 1 {
        return Err(SiError::value("Eckart force length"));
    }
    let width = Tay::real(barrier.width);
    let u = x[0] / width;
    let sech = Tay::real(1.0) / rgsafemath_core::cosh_certified(u)?;
    let sech2 = sech * sech;
    let slope = Tay::real(-2.0 * barrier.barrier / barrier.width)
        * sech2
        * rgsafemath_core::tanh_certified(u)?;
    Ok(vec![slope])
}

pub(crate) fn sample_eckart(
    barrier: &Eckart,
    reduced_beta: f64,
    nodes: usize,
) -> Result<EckartSamples, SiError> {
    let omega = (2.0 * barrier.barrier / (barrier.mass * barrier.width * barrier.width)).sqrt();
    let epsilon = reduced_energy(reduced_beta)?;
    let turning = rgsafemath_core::acosh_certified(1.0 / epsilon.sqrt());
    let table = quarter_table(turning, omega, 8192)?;
    let beta = reduced_beta * 2.0 * PI / omega;
    let mut position = vec![0.0; nodes];
    let mut velocity = vec![0.0; nodes];
    let mut acceleration = vec![0.0; nodes];
    for i in 0..nodes {
        let fraction = i as f64 / nodes as f64;
        let (u, sign) = orbit_coordinate(&table, fraction);
        let gap = sech2_gap(u.abs(), turning);
        let speed = omega * gap.sqrt();
        position[i] = barrier.width * u;
        velocity[i] = barrier.width * sign * speed;
        let sech2 = 1.0 / rgsafemath_core::cosh_certified(u).powi(2);
        let gradient =
            -2.0 * barrier.barrier * sech2 * rgsafemath_core::tanh_certified(u) / barrier.width;
        acceleration[i] = gradient / barrier.mass;
    }
    let mut action = 0.0;
    let dt = beta / nodes as f64;
    for i in 0..nodes {
        let kinetic = 0.5 * barrier.mass * velocity[i] * velocity[i];
        let coordinate = position[i] / barrier.width;
        let potential = barrier.barrier / rgsafemath_core::cosh_certified(coordinate).powi(2);
        action += (kinetic + potential - barrier.barrier) * dt;
    }
    if !action.is_finite() {
        return Err(SiError::runtime("the Eckart orbit action was not finite"));
    }
    Ok(EckartSamples {
        position,
        velocity,
        acceleration,
        action,
    })
}

struct QuarterTable {
    /// Fraction of the quarter period, from the turning point toward `u = 0`.
    fraction: Vec<f64>,
    u: Vec<f64>,
}

fn orbit_coordinate(table: &QuarterTable, fraction: f64) -> (f64, f64) {
    let cycle = fraction * 4.0;
    let segment = cycle.floor() as i32;
    let local = cycle - segment as f64;
    let (from_turning, sign) = match segment {
        0 => (local, 1.0),
        1 => (1.0 - local, 1.0),
        2 => (local, -1.0),
        _ => (1.0 - local, -1.0),
    };
    let magnitude = interpolate_u(table, from_turning);
    let signed = if segment == 0 || segment == 3 {
        -magnitude
    } else {
        magnitude
    };
    (signed, sign)
}

fn interpolate_u(table: &QuarterTable, fraction: f64) -> f64 {
    if fraction <= 0.0 {
        return table.u[0];
    }
    if fraction >= 1.0 {
        return table.u[table.u.len() - 1];
    }
    let mut lo = 0usize;
    let mut hi = table.fraction.len() - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if table.fraction[mid] < fraction {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let span = table.fraction[hi] - table.fraction[lo];
    if span == 0.0 {
        return table.u[lo];
    }
    let weight = (fraction - table.fraction[lo]) / span;
    table.u[lo] + weight * (table.u[hi] - table.u[lo])
}

fn quarter_table(turning: f64, omega: f64, panels: usize) -> Result<QuarterTable, SiError> {
    let mut fraction = Vec::with_capacity(panels + 1);
    let mut u = Vec::with_capacity(panels + 1);
    let mut cumulative = 0.0;
    let mut previous = turning_integrand(0.0, turning, omega)?;
    fraction.push(0.0);
    u.push(turning);
    let dz = 1.0 / panels as f64;
    for i in 1..=panels {
        let z = i as f64 * dz;
        let here = turning_integrand(z, turning, omega)?;
        cumulative += 0.5 * (previous + here) * dz;
        previous = here;
        fraction.push(cumulative);
        u.push(turning * (1.0 - z * z));
    }
    if !(cumulative > 0.0) {
        return Err(SiError::runtime("the Eckart quarter period vanished"));
    }
    for value in &mut fraction {
        *value /= cumulative;
    }
    Ok(QuarterTable { fraction, u })
}

fn turning_integrand(z: f64, turning: f64, omega: f64) -> Result<f64, SiError> {
    let speed = if z == 0.0 {
        let sech_t = 1.0 / rgsafemath_core::cosh_certified(turning);
        let inside = 2.0 * sech_t * sech_t * rgsafemath_core::tanh_certified(turning) * turning;
        if !(inside > 0.0) {
            return Err(SiError::runtime("the Eckart turning-point slope vanished"));
        }
        2.0 * turning / inside.sqrt()
    } else {
        let coordinate = turning * (1.0 - z * z);
        let gap = sech2_gap(coordinate, turning);
        if !(gap > 0.0) {
            return Err(SiError::runtime("the Eckart orbit left the barrier"));
        }
        2.0 * turning * z / gap.sqrt()
    };
    Ok(speed / omega)
}

fn sech2_gap(u: f64, turning: f64) -> f64 {
    let numer =
        rgsafemath_core::sinh_certified(turning + u) * rgsafemath_core::sinh_certified(turning - u);
    let denom = rgsafemath_core::cosh_certified(u).powi(2)
        * rgsafemath_core::cosh_certified(turning).powi(2);
    numer / denom
}

fn reduced_energy(reduced_beta: f64) -> Result<f64, SiError> {
    let target = 0.5 * PI * reduced_beta;
    let mut lo = 1.0e-14;
    let mut hi = 1.0 - 1.0e-14;
    let at_hi = quarter_integral(hi)?;
    if target <= at_hi {
        return Err(SiError::value(
            "the Eckart orbit is too close to the barrier top for this root",
        ));
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let value = quarter_integral(mid)?;
        if value > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let epsilon = 0.5 * (lo + hi);
    if !epsilon.is_finite() || epsilon <= 0.0 || epsilon >= 1.0 {
        return Err(SiError::runtime(
            "the Eckart energy root was not inside (0, 1)",
        ));
    }
    Ok(epsilon)
}

fn quarter_integral(epsilon: f64) -> Result<f64, SiError> {
    let turning = rgsafemath_core::acosh_certified(1.0 / epsilon.sqrt());
    let panels = 4096usize;
    let dz = 1.0 / panels as f64;
    let mut sum = 0.0;
    for i in 0..=panels {
        let z = i as f64 * dz;
        let weight = if z == 0.0 {
            let sech_t = 1.0 / rgsafemath_core::cosh_certified(turning);
            let inside = 2.0 * sech_t * sech_t * rgsafemath_core::tanh_certified(turning) * turning;
            2.0 * turning / inside.sqrt()
        } else {
            let u = turning * (1.0 - z * z);
            let gap = sech2_gap(u, turning);
            2.0 * turning * z / gap.sqrt()
        };
        let trap = if i == 0 || i == panels { 0.5 } else { 1.0 };
        sum += trap * weight;
    }
    let integral = sum * dz;
    if !integral.is_finite() || integral <= 0.0 {
        return Err(SiError::runtime(
            "the Eckart period integral was not positive",
        ));
    }
    Ok(integral)
}

/// Interior samples of an open chain on `[-half, half]`.
///
/// `intervals` is the number of steps of width `2 half / intervals`. The
/// chain keeps every sample strictly inside the window, so there are
/// `intervals - 1` of them: the first sits one step in from the left
/// endpoint and the last sits one step in from the right endpoint.
fn open_kink_nodes(half: f64, intervals: usize) -> Result<Vec<f64>, SiError> {
    if !(half > 0.0) {
        return Err(SiError::value("quartic window"));
    }
    let interior = intervals
        .checked_sub(1)
        .ok_or_else(|| SiError::value("open kink intervals"))?;
    if interior < 2 {
        return Err(SiError::value("open kink intervals"));
    }
    let dt = (half + half) / intervals as f64;
    let mut nodes = Vec::with_capacity(interior);
    for i in 0..interior {
        nodes.push(-half + dt * (i as f64 + 1.0));
    }
    Ok(nodes)
}

/// `Γ₁` of `V = ½ x² (1 − x)²` on a symmetric window, vacuum subtracted.
///
/// The derivatives come from the HVP tower of `V'`. Doubling the window and
/// the node count is the caller's loop. The returned value is the diagram
/// sum, not that sum times the action. `points` is the number of steps
/// across the window; the chain holds `points - 1` interior nodes.
pub fn quartic_window_gamma(half: f64, points: usize) -> Result<f64, SiError> {
    let nodes = open_kink_nodes(half, points)?;
    let n = nodes.len();
    let dt = (half + half) / points as f64;
    let mut curvature = vec![0.0; n];
    let mut third = vec![0.0; n];
    let mut fourth = vec![0.0; n];
    let mut velocity = vec![0.0; n];
    let mut acceleration = vec![0.0; n];
    for i in 0..n {
        let t = nodes[i];
        let shape = 1.0 / (1.0 + rgsafemath_core::exp_certified(-t));
        let tower = hvp_tower_from_force(&[shape], &[1.0], quartic_force)?;
        curvature[i] = tower.hvp[0];
        third[i] = tower.cubic[0];
        fourth[i] = tower.quartic[0];
        let speed = shape * (1.0 - shape);
        velocity[i] = speed;
        acceleration[i] = speed * (1.0 - 2.0 * shape);
    }
    let kink = action_diagrams(&DiagramPath {
        mass: 1.0,
        dt,
        curvature: &curvature,
        third: &third,
        fourth: &fourth,
        velocity: Some(&velocity),
        acceleration: Some(&acceleration),
        boundary: DiagramBoundary::Open,
    })?;
    let vacuum_tower = hvp_tower_from_force(&[0.0], &[1.0], quartic_force)?;
    let vacuum = action_diagrams(&DiagramPath {
        mass: 1.0,
        dt,
        curvature: &vec![vacuum_tower.hvp[0]; n],
        third: &vec![vacuum_tower.cubic[0]; n],
        fourth: &vec![vacuum_tower.quartic[0]; n],
        velocity: None,
        acceleration: None,
        boundary: DiagramBoundary::Open,
    })?;
    let mut bead = 0.0;
    for speed in &velocity {
        bead += speed * speed;
    }
    let action = bead * dt;
    Ok((kink.gamma1 - vacuum.gamma1) * action)
}

fn quartic_force(x: &[Tay]) -> Result<Vec<Tay>, SiError> {
    if x.len() != 1 {
        return Err(SiError::value("quartic force length"));
    }
    let coordinate = x[0];
    let square = coordinate * coordinate;
    let gradient = coordinate - Tay::real(3.0) * square + Tay::real(2.0) * square * coordinate;
    Ok(vec![gradient])
}

/// Richardson estimate of the quartic coefficient from HVP towers.
pub fn quartic_hvp_coefficient() -> Result<f64, SiError> {
    let mut half = 1.0_f64;
    let mut points = 16usize;
    let mut previous_step: Option<f64> = None;
    let mut held_half = half;
    loop {
        let coarse = quartic_window_gamma(half, points)?;
        let fine_points = points
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("quartic point count overflowed"))?;
        let fine = quartic_window_gamma(half, fine_points)?;
        let step = (fine - coarse).abs();
        if held_half == half {
            if let Some(old) = previous_step {
                if step > old {
                    return Err(SiError::runtime(
                        "the quartic coefficient stopped improving under refinement",
                    ));
                }
            }
        }
        let wider_points = fine_points
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("quartic point count overflowed"))?;
        let wider = quartic_window_gamma(half * 2.0, wider_points)?;
        let window = (wider - fine).abs();
        if window > step {
            half *= 2.0;
            points = fine_points;
            held_half = half;
            previous_step = None;
            continue;
        }
        let extrap = (4.0 * fine - coarse) / 3.0;
        let refinement = step / 3.0 + window;
        if (extrap - quartic_two_loop()).abs() <= refinement {
            return Ok(extrap);
        }
        if points > 2048 {
            return Err(SiError::runtime(
                "the quartic HVP coefficient did not reach its referee",
            ));
        }
        points = fine_points;
        previous_step = Some(step);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::NextOrderRefusal;
    use crate::hvp_jet::hvp_tower_from_force;
    use crate::pes::Pes;

    #[test]
    fn exponential_series_matches_its_derivatives() {
        let series = Tay::from_coefficients([0.0, 1.0, 0.0, 0.0])
            .exp()
            .expect("exp");
        assert!((series.coefficient(0) - 1.0).abs() < 1.0e-15);
        assert!((series.coefficient(1) - 1.0).abs() < 1.0e-15);
        assert!((series.coefficient(2) - 0.5).abs() < 1.0e-15);
        assert!((series.coefficient(3) - 1.0 / 6.0).abs() < 1.0e-15);
    }

    #[test]
    fn fourier_second_derivative_of_one_sine_mode() {
        let n = 32usize;
        let period = 2.0;
        let mut samples = vec![0.0; n];
        for j in 0..n {
            let tau = period * j as f64 / n as f64;
            samples[j] = libm::sin(2.0 * PI * tau / period);
        }
        let second = spectral_second_derivative(&samples, period).expect("derivative");
        let weight = -(2.0 * PI / period) * (2.0 * PI / period);
        for (value, sample) in second.iter().zip(&samples) {
            assert!((value - weight * sample).abs() < 1.0e-10);
        }
    }

    #[test]
    fn a_second_coordinate_is_refused() {
        let err = hvp_tower_from_force(&[0.0, 1.0], &[0.2, -0.4], |_| {
            Err(SiError::value("the force must not run on two coordinates"))
        })
        .expect_err("dimension");
        match err {
            SiError::NextOrder(NextOrderRefusal::Dimension { found }) => assert_eq!(found, 2),
            other => panic!("expected a dimension refusal, got {other}"),
        }
    }

    #[test]
    fn open_kink_grid_reaches_both_dirichlet_margins() {
        let half = 2.0;
        let intervals = 8usize;
        let dt = (half + half) / intervals as f64;
        let samples = open_kink_nodes(half, intervals).expect("grid");
        let interior = intervals.checked_sub(1).expect("interior");
        assert_eq!(samples.len(), interior);
        assert_eq!(samples[0], -half + dt);
        assert_eq!(*samples.last().expect("last"), half - dt);
    }

    #[test]
    fn quartic_hvp_coefficient_is_the_two_loop_value() {
        let coefficient = quartic_hvp_coefficient().expect("coefficient");
        let gap = (coefficient - quartic_two_loop()).abs();
        eprintln!(
            "quartic hvp coefficient {coefficient:.16} referee {} gap {gap:.3e}",
            quartic_two_loop()
        );
        assert!(gap < 1.0e-5);
    }

    #[test]
    fn eckart_hvp_matches_the_directional_jet() {
        let barrier = Eckart::from_opacity(12.0, 200.0).expect("barrier");
        let probe = barrier.width * 0.4;
        let direction = [1.7];
        let tower = hvp_tower_from_force(&[probe], &direction, |x| eckart_force(&barrier, x))
            .expect("tower");
        let mut surface = barrier.clone();
        let analytic = surface.directional(&[probe], &direction).expect("analytic");
        assert!((tower.hvp[0] - analytic.value[0]).abs() < 1.0e-9);
        assert!((tower.cubic[0] - analytic.cubic[0]).abs() < 1.0e-8);
        assert!((tower.quartic[0] - analytic.quartic[0]).abs() < 1.0e-7);
    }
}
