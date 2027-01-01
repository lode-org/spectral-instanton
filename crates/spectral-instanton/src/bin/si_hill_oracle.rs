//! Independent dense Hill and 2D ring-polymer oracle on CoupledWell.
//!
//! Outputs one JSON line per requested bead rung. All tolerances come from the
//! crate (`action_tolerance`, `logdet_tolerance`), with no tuned stops or clamps.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::env;
use std::time::Instant;

use spectral_instanton::{
    action_tolerance, cosine_path, coupled_masses, hill_log_ratio_bordered, hill_matrix_audit,
    kinetic_integrals, log_two_sinh, solve_coupled, thermal_phase, CoupledWell, Pes, SiError,
    KB_DEFAULT,
};

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = env::args().collect();
    args.iter()
        .position(|item| item == name)
        .and_then(|index| args.get(index + 1).cloned())
}

fn required(name: &str) -> Result<String, SiError> {
    arg(name).ok_or_else(|| SiError::value(format!("{name} is required")))
}

fn parse_usize_list(text: &str) -> Result<Vec<usize>, SiError> {
    let mut values = Vec::new();
    for item in text.split(',') {
        let parsed: usize = item
            .trim()
            .parse()
            .map_err(|_| SiError::value(format!("invalid bead count {item}")))?;
        if parsed < 4 {
            return Err(SiError::value("bead count must be at least 4"));
        }
        values.push(parsed);
    }
    if values.is_empty() {
        return Err(SiError::value("at least one bead count is required"));
    }
    Ok(values)
}

fn build_mass_weighted_hessian(
    pes: &mut CoupledWell,
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    nq: usize,
) -> Result<(Vec<f64>, usize), SiError> {
    let d = masses.len();
    let unique = nq / 2 + 1;
    let tau: Vec<f64> = (0..unique).map(|j| beta * j as f64 / nq as f64).collect();
    let path = cosine_path(coeff, k_count, d, beta, &tau);
    let eval = pes.evaluate(&path, unique, d, 2);
    let hess = eval
        .hessian
        .ok_or_else(|| SiError::runtime("CoupledWell returned no Hessian"))?;
    let mut w = vec![0.0; nq * d * d];
    for t in 0..unique {
        for a in 0..d {
            for b in 0..d {
                let val = hess[(t * d + a) * d + b] / (masses[a] * masses[b]).sqrt();
                w[(t * d + a) * d + b] = val;
                if t > 0 && t + t < nq {
                    let mirror = nq - t;
                    w[(mirror * d + a) * d + b] = val;
                }
            }
        }
    }
    Ok((w, unique))
}

fn flag(name: &str) -> bool {
    env::args().any(|item| item == name)
}

fn ensure_finite(label: &str, value: f64) -> Result<f64, SiError> {
    if !value.is_finite() {
        return Err(SiError::runtime(format!(
            "{label} was not finite ({value})"
        )));
    }
    Ok(value)
}

fn ensure_opt_finite(label: &str, value: Option<f64>) -> Result<Option<f64>, SiError> {
    if let Some(v) = value {
        ensure_finite(label, v)?;
    }
    Ok(value)
}

fn ensure_vec_finite<'a>(
    label: &str,
    values: &'a Option<Vec<f64>>,
) -> Result<&'a Option<Vec<f64>>, SiError> {
    if let Some(vec) = values {
        for &v in vec {
            ensure_finite(label, v)?;
        }
    }
    Ok(values)
}

fn format_opt_f64(value: Option<f64>) -> String {
    match value {
        Some(v) => format!("{v:.16e}"),
        None => "null".to_string(),
    }
}

fn format_opt_usize(value: Option<usize>) -> String {
    match value {
        Some(v) => format!("{v}"),
        None => "null".to_string(),
    }
}

fn format_opt_vec(values: &Option<Vec<f64>>) -> String {
    match values {
        Some(vec) => {
            let items: Vec<String> = vec.iter().map(|v| format!("{v:.16e}")).collect();
            format!("[{}]", items.join(","))
        }
        None => "null".to_string(),
    }
}

fn run_hill_or_audit(
    audit_only: bool,
    temperature: f64,
    nodes_list: &[usize],
    modes_ratio: Option<usize>,
    want_spectrum: bool,
) -> Result<(), SiError> {
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let orbit_started = Instant::now();
    let solved = solve_coupled(beta)?;
    let orbit_wall_s = orbit_started.elapsed().as_secs_f64();
    let masses = coupled_masses();
    let d = masses.len();
    let mut pes = CoupledWell::new(1.0);
    let (_, b_int) = kinetic_integrals(&solved.orbit.coeff, solved.orbit.k_count, d, beta, &masses);
    let phase = ensure_finite("phase", thermal_phase(b_int)?)?;
    let spring = 8.0 / 25.0;
    let omega = (spring / masses[0]).sqrt();
    let log_2sinh = ensure_finite("log_2sinh", log_two_sinh(0.5 * beta * omega)?)?;
    let action = ensure_finite("action", solved.action)?;
    let action_tol = ensure_finite("action_tol", action_tolerance())?;
    let common = phase + log_2sinh - action;

    for &nq in nodes_list {
        let explicit_modes = match modes_ratio {
            Some(ratio) => {
                if ratio == 0 || nq / ratio < 2 {
                    return Err(SiError::value("modes-ratio leaves fewer than 2 modes"));
                }
                Some(nq / ratio)
            }
            None => None,
        };
        let rung_started = Instant::now();
        let (w, unique) = build_mass_weighted_hessian(
            &mut pes,
            &solved.orbit.coeff,
            solved.orbit.k_count,
            beta,
            &masses,
            nq,
        )?;
        let hill_hvps = (unique * d) as u64;
        let audit = hill_matrix_audit(&w, nq, d, beta, 1, explicit_modes, want_spectrum)?;
        ensure_finite("max_abs_w", audit.max_abs_w)?;
        ensure_finite("diag_max", audit.diag_max)?;
        ensure_finite("third_order", audit.third_order)?;
        ensure_opt_finite("most_negative_eigenvalue", audit.most_negative_eigenvalue)?;
        ensure_vec_finite("smallest_abs_eigenvalues", &audit.smallest_abs_eigenvalues)?;
        if audit_only {
            let wall_s = rung_started.elapsed().as_secs_f64();
            println!(
                "{{\"mode\":\"audit\",\"temperature_K\":{temperature},\"nodes\":{nq},\"unique_beads\":{unique},\"k_count\":{},\"orbit_forces\":{},\"orbit_hvps\":{},\"hill_hvps\":{hill_hvps},\"action\":{action:.16e},\"action_tol\":{action_tol:.16e},\"phase\":{phase:.16e},\"log_2sinh\":{log_2sinh:.16e},\"modes\":{},\"matrix_dim\":{},\"matrix_bytes\":{},\"bordered_peak_bytes\":{},\"max_abs_w\":{:.16e},\"diag_max\":{:.16e},\"third_order\":{:.16e},\"negative_eigenvalues\":{},\"most_negative_eigenvalue\":{},\"smallest_abs_eigenvalues\":{},\"orbit_wall_s\":{orbit_wall_s:.6},\"wall_s\":{wall_s:.6}}}",
                solved.orbit.k_count,
                solved.calls.gradient,
                solved.calls.hessian,
                audit.modes,
                audit.matrix_dim,
                audit.matrix_bytes,
                audit.bordered_peak_bytes,
                audit.max_abs_w,
                audit.diag_max,
                audit.third_order,
                format_opt_usize(audit.negative_eigenvalues),
                format_opt_f64(audit.most_negative_eigenvalue),
                format_opt_vec(&audit.smallest_abs_eigenvalues),
            );
            continue;
        }
        let ratio = hill_log_ratio_bordered(
            &w,
            nq,
            d,
            beta,
            &solved.orbit.coeff,
            solved.orbit.k_count,
            &masses,
            1,
            Some(audit.modes),
            true,
        )?;
        let wall_s = rung_started.elapsed().as_secs_f64();
        let raw = ensure_finite("raw", ratio.raw)?;
        let ln_kappa = ensure_finite("ln_kappa", raw + common)?;
        let coupling = ensure_finite("coupling", ratio.coupling)?;
        let third_order = ensure_finite("third_order", ratio.third_order)?;
        println!(
            "{{\"mode\":\"hill\",\"temperature_K\":{temperature},\"nodes\":{nq},\"unique_beads\":{unique},\"k_count\":{},\"orbit_forces\":{},\"orbit_hvps\":{},\"hill_hvps\":{hill_hvps},\"ln_kappa\":{ln_kappa:.16e},\"raw\":{raw:.16e},\"action\":{action:.16e},\"action_tol\":{action_tol:.16e},\"phase\":{phase:.16e},\"log_2sinh\":{log_2sinh:.16e},\"modes\":{},\"matrix_dim\":{},\"matrix_bytes\":{},\"bordered_peak_bytes\":{},\"n_negative_kept\":{},\"coupling\":{coupling:.16e},\"third_order\":{third_order:.16e},\"max_abs_w\":{:.16e},\"diag_max\":{:.16e},\"negative_eigenvalues\":{},\"most_negative_eigenvalue\":{},\"smallest_abs_eigenvalues\":{},\"orbit_wall_s\":{orbit_wall_s:.6},\"wall_s\":{wall_s:.6}}}",
            solved.orbit.k_count,
            solved.calls.gradient,
            solved.calls.hessian,
            ratio.modes,
            audit.matrix_dim,
            audit.matrix_bytes,
            audit.bordered_peak_bytes,
            ratio.n_negative_kept,
            audit.max_abs_w,
            audit.diag_max,
            format_opt_usize(audit.negative_eigenvalues),
            format_opt_f64(audit.most_negative_eigenvalue),
            format_opt_vec(&audit.smallest_abs_eigenvalues),
        );
    }
    Ok(())
}

fn solve_open_tridiag(diag: &[[f64; 4]], c: f64, rhs: &[f64]) -> Result<Vec<f64>, SiError> {
    let n = diag.len();
    let mut u_diag = vec![[0.0_f64; 4]; n];
    let mut y = vec![0.0_f64; 2 * n];
    u_diag[0] = diag[0];
    y[0] = rhs[0];
    y[1] = rhs[1];
    let c2 = c * c;
    for j in 1..n {
        let p = u_diag[j - 1];
        let det = p[0] * p[3] - p[1] * p[2];
        if det == 0.0 || !det.is_finite() {
            return Err(SiError::runtime(
                "singular block in cyclic tridiagonal sweep",
            ));
        }
        let inv = [p[3] / det, -p[1] / det, -p[2] / det, p[0] / det];
        u_diag[j] = [
            diag[j][0] - c2 * inv[0],
            diag[j][1] - c2 * inv[1],
            diag[j][2] - c2 * inv[2],
            diag[j][3] - c2 * inv[3],
        ];
        y[2 * j] = rhs[2 * j] + c * (inv[0] * y[2 * j - 2] + inv[1] * y[2 * j - 1]);
        y[2 * j + 1] = rhs[2 * j + 1] + c * (inv[2] * y[2 * j - 2] + inv[3] * y[2 * j - 1]);
    }
    let mut x = vec![0.0_f64; 2 * n];
    let pn = u_diag[n - 1];
    let detn = pn[0] * pn[3] - pn[1] * pn[2];
    if detn == 0.0 || !detn.is_finite() {
        return Err(SiError::runtime(
            "singular terminal block in cyclic tridiagonal sweep",
        ));
    }
    x[2 * n - 2] = (pn[3] * y[2 * n - 2] - pn[1] * y[2 * n - 1]) / detn;
    x[2 * n - 1] = (-pn[2] * y[2 * n - 2] + pn[0] * y[2 * n - 1]) / detn;
    for j in (0..n - 1).rev() {
        let p = u_diag[j];
        let det = p[0] * p[3] - p[1] * p[2];
        let r0 = y[2 * j] + c * x[2 * j + 2];
        let r1 = y[2 * j + 1] + c * x[2 * j + 3];
        x[2 * j] = (p[3] * r0 - p[1] * r1) / det;
        x[2 * j + 1] = (-p[2] * r0 + p[0] * r1) / det;
    }
    Ok(x)
}

fn solve_cyclic(diag: &[[f64; 4]], c: f64, rhs: &[f64]) -> Result<Vec<f64>, SiError> {
    let n = diag.len();
    let mut mod_diag = diag.to_vec();
    mod_diag[0][0] += c;
    mod_diag[0][3] += c;
    mod_diag[n - 1][0] += c;
    mod_diag[n - 1][3] += c;
    let z = solve_open_tridiag(&mod_diag, c, rhs)?;
    let mut u0 = vec![0.0; 2 * n];
    let mut u1 = vec![0.0; 2 * n];
    u0[0] = 1.0;
    u0[2 * n - 2] = 1.0;
    u1[1] = 1.0;
    u1[2 * n - 1] = 1.0;
    let q0 = solve_open_tridiag(&mod_diag, c, &u0)?;
    let q1 = solve_open_tridiag(&mod_diag, c, &u1)?;
    let m00 = 1.0 / c - (q0[0] + q0[2 * n - 2]);
    let m01 = -(q1[0] + q1[2 * n - 2]);
    let m10 = -(q0[1] + q0[2 * n - 1]);
    let m11 = 1.0 / c - (q1[1] + q1[2 * n - 1]);
    let det = m00 * m11 - m01 * m10;
    if det == 0.0 || !det.is_finite() {
        return Err(SiError::runtime(
            "singular Woodbury matrix in cyclic RP solve",
        ));
    }
    let rhs0 = z[0] + z[2 * n - 2];
    let rhs1 = z[1] + z[2 * n - 1];
    let w0 = (m11 * rhs0 - m01 * rhs1) / det;
    let w1 = (-m10 * rhs0 + m00 * rhs1) / det;
    let mut x = z;
    for i in 0..2 * n {
        x[i] += w0 * q0[i] + w1 * q1[i];
    }
    Ok(x)
}

fn dsytrf_bordered_logabs(a: &[f64], n: usize) -> Result<(f64, usize), SiError> {
    spectral_instanton::ldl_logabs_inertia(a, n, 0.0)
}

fn run_rp(temperature: f64, nodes_list: &[usize]) -> Result<(), SiError> {
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let orbit_started = Instant::now();
    let solved = solve_coupled(beta)?;
    let orbit_wall_s = orbit_started.elapsed().as_secs_f64();
    let masses = coupled_masses();
    let d = masses.len();
    let mut pes = CoupledWell::new(1.0);
    let e_ts = pes.evaluate(&[0.0, 0.0], 1, d, 0).energy[0];
    let omega_ts = (8.0 / 25.0 / masses[0]).sqrt();
    let log_2sinh = log_two_sinh(0.5 * beta * omega_ts)?;
    let stop_tol = action_tolerance();

    for &n in nodes_list {
        let rung_started = Instant::now();
        let tau: Vec<f64> = (0..n).map(|j| beta * j as f64 / n as f64).collect();
        let mut pos = cosine_path(&solved.orbit.coeff, solved.orbit.k_count, d, beta, &tau);
        let beta_n = beta / n as f64;
        let spring = 1.0 / (beta_n * beta_n);
        let m_spring = masses[0] * spring;
        let mut rp_forces: u64 = 0;
        let mut prev_res = f64::INFINITY;
        let mut step = 0usize;
        let (max_res, newton_steps) = loop {
            let eval = pes.evaluate(&pos, n, d, 2);
            rp_forces += n as u64;
            let grad = eval
                .gradient
                .ok_or_else(|| SiError::runtime("missing RP gradient"))?;
            let hess = eval
                .hessian
                .ok_or_else(|| SiError::runtime("missing RP Hessian"))?;
            let mut res = vec![0.0; 2 * n];
            let mut diag = vec![[0.0; 4]; n];
            let mut cur_res = 0.0_f64;
            for j in 0..n {
                let prev = (j + n - 1) % n;
                let nxt = (j + 1) % n;
                for a in 0..2 {
                    let lap = 2.0 * pos[2 * j + a] - pos[2 * prev + a] - pos[2 * nxt + a];
                    let r = m_spring * lap + grad[2 * j + a];
                    if !r.is_finite() {
                        return Err(SiError::runtime("RP residual was not finite"));
                    }
                    res[2 * j + a] = r;
                    cur_res = cur_res.max(r.abs());
                }
                let h = &hess[j * 4..j * 4 + 4];
                diag[j] = [h[0] + 2.0 * m_spring, h[1], h[2], h[3] + 2.0 * m_spring];
            }
            if cur_res <= stop_tol {
                break (cur_res, step);
            }
            if step > 0 && cur_res >= prev_res {
                return Err(SiError::runtime(format!(
                    "RP Newton stagnated at residual {cur_res:.3e} >= {prev_res:.3e} (tol {stop_tol:.3e})"
                )));
            }
            let neg_res: Vec<f64> = res.iter().map(|v| -v).collect();
            let dx = solve_cyclic(&diag, m_spring, &neg_res)?;
            for i in 0..2 * n {
                if !dx[i].is_finite() {
                    return Err(SiError::runtime("RP Newton step was not finite"));
                }
                pos[i] += dx[i];
            }
            prev_res = cur_res;
            step += 1;
        };
        let final_eval = pes.evaluate(&pos, n, d, 2);
        let energies = final_eval.energy;
        let hess_all = final_eval
            .hessian
            .ok_or_else(|| SiError::runtime("missing final RP Hessian"))?;
        let mut energy_sum = 0.0;
        let mut bn = 0.0;
        for j in 0..n {
            let nxt = (j + 1) % n;
            energy_sum += energies[j] - e_ts;
            for a in 0..2 {
                let diff = pos[2 * nxt + a] - pos[2 * j + a];
                bn += masses[a] * diff * diff;
            }
        }
        let nd = 2 * n;
        let m = nd + 1;
        let mut mat = vec![0.0; m * m];
        let inv_sqrt_m = [masses[0].sqrt().recip(), masses[1].sqrt().recip()];
        for j in 0..n {
            let nxt = (j + 1) % n;
            for a in 0..2 {
                let row = 2 * j + a;
                for b in 0..2 {
                    let col = 2 * j + b;
                    mat[col * m + row] +=
                        hess_all[j * 4 + a * 2 + b] * inv_sqrt_m[a] * inv_sqrt_m[b];
                }
                mat[row * m + row] += 2.0 * spring;
                let row_n = 2 * nxt + a;
                mat[row * m + row_n] -= spring;
                mat[row_n * m + row] -= spring;
            }
        }
        let mut tan = vec![0.0; nd];
        let mut tnorm2 = 0.0;
        for j in 0..n {
            let prev = (j + n - 1) % n;
            let nxt = (j + 1) % n;
            for a in 0..2 {
                let v = masses[a].sqrt() * (pos[2 * nxt + a] - pos[2 * prev + a]);
                tan[2 * j + a] = v;
                tnorm2 += v * v;
            }
        }
        let tnorm = tnorm2.sqrt();
        if !tnorm.is_finite() || tnorm <= 0.0 {
            return Err(SiError::runtime("RP time-translation tangent vanished"));
        }
        for i in 0..nd {
            let v = tan[i] / tnorm;
            mat[nd * m + i] = v;
            mat[i * m + nd] = v;
        }
        let (logabs, bordered_neg) = dsytrf_bordered_logabs(&mat, m)?;
        let n_negative_kept = bordered_neg.checked_sub(1).ok_or_else(|| {
            SiError::runtime("bordered RP factorization lost the border negative eigenvalue")
        })?;
        if n_negative_kept != 1 {
            return Err(SiError::index(1, n_negative_kept));
        }
        let raw = ensure_finite(
            "raw",
            rgsafemath_core::ln_certified(n as f64)
                - (nd - 1) as f64 * rgsafemath_core::ln_certified(beta_n)
                - 0.5 * logabs,
        )?;
        let phase = ensure_finite(
            "phase",
            0.5 * rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI * bn * n as f64 / beta),
        )?;
        let action = ensure_finite("action", beta_n * energy_sum + 0.5 * bn / beta_n)?;
        let ln_kappa = ensure_finite("ln_kappa", raw + phase + log_2sinh - action)?;
        let matrix_bytes = (m as u64) * (m as u64) * (std::mem::size_of::<f64>() as u64);
        let wall_s = rung_started.elapsed().as_secs_f64();
        println!(
            "{{\"mode\":\"rp\",\"temperature_K\":{temperature},\"nodes\":{n},\"matrix_dim\":{m},\"matrix_bytes\":{matrix_bytes},\"orbit_forces\":{},\"rp_forces\":{rp_forces},\"rp_newton_steps\":{newton_steps},\"max_residual\":{max_res:.16e},\"ln_kappa\":{ln_kappa:.16e},\"raw\":{raw:.16e},\"action\":{action:.16e},\"action_tol\":{stop_tol:.16e},\"phase\":{phase:.16e},\"log_2sinh\":{log_2sinh:.16e},\"n_negative_kept\":{n_negative_kept},\"orbit_wall_s\":{orbit_wall_s:.6},\"wall_s\":{wall_s:.6}}}",
            solved.calls.gradient,
        );
    }
    Ok(())
}

fn run() -> Result<(), SiError> {
    let mode = required("--mode")?;
    let temperature: f64 = required("--temperature")?
        .parse()
        .map_err(|_| SiError::value("invalid --temperature"))?;
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(SiError::value("--temperature must be positive"));
    }
    let nodes_list = parse_usize_list(&required("--nodes")?)?;
    match mode.as_str() {
        "hill" | "audit" => {
            let modes_ratio = match arg("--modes-ratio") {
                Some(text) => Some(
                    text.parse::<usize>()
                        .map_err(|_| SiError::value("invalid --modes-ratio"))?,
                ),
                None => None,
            };
            let want_spectrum = flag("--spectrum");
            run_hill_or_audit(
                mode == "audit",
                temperature,
                &nodes_list,
                modes_ratio,
                want_spectrum,
            )
        }
        "rp" => run_rp(temperature, &nodes_list),
        other => Err(SiError::value(format!("unknown --mode {other}"))),
    }
}

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &["--mode", "--modes-ratio", "--nodes", "--temperature"],
        switches: &["--spectrum"],
        positional: false,
    });
    if let Err(err) = run() {
        eprintln!("si-hill-oracle: {err}");
        std::process::exit(1);
    }
}
