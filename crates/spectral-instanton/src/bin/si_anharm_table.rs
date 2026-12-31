//! One JSON line per temperature: the standard instanton, the linear and
//! cumulant order-ħ estimates, and the uniform completion, each with its
//! numerical bound (a refusal when that bound is above the certification
//! bar) and, separately, its heuristic physics scale. `certify/certify_anharm.py
//! table` joins these lines with the mpmath referee, whose gaps are physics
//! error, not numerical error.
//!
//! Cases: `eckart`, `asym` (Eckart barriers), `dw` (the quartic
//! [`DoubleWell`]), `adw` (the same well tilted by `--tilt`), and `cbe`
//! (H + CH4 on the CBE surface at `--temperature`, through the canonical
//! cold solver and the multidimensional Gamma2 Wick estimate; the 1-D
//! uniform completion does not apply there), and `malo` (malonaldehyde on
//! the GFN2-xTB surface of `scripts/dxtb_force_server.py`, energies and
//! gradients through the rgpot callback potential and jets from
//! [`FdJetPes`]). `--seed-b` solves the orbit and
//! the first family orbit from the saddle at that period over the crossover
//! period and continues them, when it lies below the target.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::collections::HashMap;
use std::env;
use std::f64::consts::PI;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

use spectral_instanton::{
    cbe_masses, cold_ln_kappa, cold_ln_kappa_step_pair, cumulant_resummed_estimate, imaginary_mode,
    orbit_wick_chirped_estimate, two_loop, two_loop_from_seed, uniform_rate,
    uniform_rate_from_seed, CallCounter, CbePes, ColdRate, ColdSystem, TwoLoopAsymmetricEckart,
    DoubleWell, Eckart, FdJetPes, Gamma2System, Pes, PesDeriv, RgpotForcePes, SiError, Tilted,
    KB_DEFAULT,
};

fn argument(name: &str) -> Option<String> {
    let args: Vec<String> = env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

/// The refusal as a JSON string literal, quotes included and escaped, for
/// interpolation into a row.
fn refusal_text(e: &SiError) -> String {
    serde_json::Value::String(e.to_string()).to_string()
}

/// One-dimensional surface data the rows share. `threshold` is the reactant
/// asymptote, below which the transmission vanishes.
struct Line {
    case: &'static str,
    params: String,
    mass: f64,
    x_ts: f64,
    threshold: f64,
    beta_c: f64,
    /// Seed period over `beta_c` for the continued solves, when the solve
    /// from the saddle at the target period does not converge.
    seed_b: Option<f64>,
}

fn row<P: Pes>(line: &Line, pes: &mut P, b: f64) {
    let Line {
        case,
        ref params,
        mass,
        x_ts,
        threshold,
        beta_c,
        seed_b,
    } = *line;
    let beta = b * beta_c;
    let mut counter = CallCounter::default();
    let seed_orbit = seed_b.filter(|&s| s < b);
    let seed_family = seed_b.filter(|&s| s < 1.0 + 0.25 * (b - 1.0));
    let path = format!(
        "\"seed_b_orbit\":{},\"seed_b_family\":{}",
        seed_orbit.map_or("null".to_string(), |s| format!("{s}")),
        seed_family.map_or("null".to_string(), |s| format!("{s}"))
    );
    let solved = match seed_orbit {
        None => two_loop(pes, 1, mass, x_ts, beta, &mut counter),
        Some(s) => two_loop_from_seed(pes, 1, mass, x_ts, beta, s * beta_c, &mut counter),
    };
    match solved {
        Err(e) => println!(
            "{{\"case\":\"{case}\",\"params\":{params},\"b\":{b},\"beta\":{beta:e},{path},\"refusal\":{}}}",
            refusal_text(&e)
        ),
        Ok(t) => {
            let uniform = match seed_family {
                None => uniform_rate(pes, mass, x_ts, threshold, &t, &mut counter),
                Some(s) => uniform_rate_from_seed(pes, mass, x_ts, threshold, &t, s * beta_c, &mut counter),
            };
            let uni = match uniform {
                Ok(u) => format!(
                    "{{\"ln_kappa\":{:e},\"bar_numeric\":{:e},\"physics_scale\":{:e},\"bar_quadrature\":{:e},\"bar_tail\":{:e},\"bar_continuation\":{:e},\"bar_model\":{:e},\"nodes\":{}}}",
                    u.ln_kappa, u.bar_numeric, u.physics_scale, u.bar_quadrature, u.bar_tail, u.bar_continuation, u.bar_model, u.nodes
                ),
                Err(e) => format!("{{\"refusal\":{}}}", refusal_text(&e)),
            };
            let refused = |r: Result<f64, SiError>| match r {
                Ok(_) => "null".to_string(),
                Err(e) => refusal_text(&e),
            };
            let slope = match &t.spatial_slope {
                Ok(sl) => format!(
                    "{{\"slope\":{:e},\"bar\":{:e},\"step\":{:e},\"bar_variation\":{:e}}}",
                    sl.slope,
                    sl.bar,
                    sl.step,
                    (sl.slope.abs() + sl.bar) * t.laplace.w2.sqrt()
                ),
                Err(r) => format!("{{\"refusal\":{}}}", refusal_text(&SiError::TwoLoop(r.clone()))),
            };
            let cum_refusal = refused(t.certified_cumulant());
            let lin_refusal = refused(t.certified_linear());
            let physics = match t.physics_scale() {
                Ok(v) => format!("{v:e}"),
                Err(e) => format!("{{\"refusal\":{}}}", refusal_text(&e)),
            };
            println!(
                "{{\"case\":\"{case}\",\"params\":{params},\"b\":{b},\"beta\":{beta:e},{path},\"cumulant_refusal\":{cum_refusal},\"linear_refusal\":{lin_refusal},\"bar_top\":{:e},\"action_deficit\":{:e},\"ln_instanton\":{:e},\"ln_linear\":{:e},\"ln_cumulant\":{:e},\"gamma1\":{:e},\"figure_eight\":{:e},\"dumbbell\":{:e},\"sunset\":{:e},\"jacobian\":{:e},\"temporal_quartic\":{:e},\"temporal_cubic\":{:e},\"spatial\":{:e},\"bar_numeric\":{:e},\"bar_instanton\":{:e},\"bar_laplace\":{:e},\"numeric_bound_cumulant\":{:e},\"numeric_bound_linear\":{:e},\"k_ladder_ratio\":{:e},\"bar_series\":{:e},\"physics_scale\":{physics},\"spatial_slope\":{slope},\"orbit_modes\":{},\"truncation_modes\":{:?},\"top_modes\":{},\"uniform\":{}}}",
                t.bar_top(),
                t.action_deficit,
                t.ln_kappa_instanton,
                t.ln_kappa_linear(),
                t.ln_kappa_cumulant(),
                t.gamma1,
                t.figure_eight,
                t.dumbbell,
                t.sunset,
                t.jacobian,
                t.temporal_quartic,
                t.temporal_cubic,
                t.spatial,
                t.bar_numeric,
                t.bar_instanton,
                t.bar_laplace,
                t.numeric_bound_cumulant(),
                t.numeric_bound_linear(),
                t.k_ladder_ratio,
                t.bar_series(),
                t.orbit_modes,
                t.truncation_modes,
                t.top_modes,
                uni
            );
        }
    }
}

/// `text` as a finite number. The rows interpolate these values as JSON
/// numbers, which have no NaN or infinity.
fn finite(name: &str, text: &str) -> Result<f64, SiError> {
    let v: f64 = text
        .parse()
        .map_err(|_| SiError::value(format!("{name} is not a number: {text}")))?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(SiError::value(format!("{name} is not finite: {text}")))
    }
}

fn number(name: &str, default: f64) -> Result<f64, SiError> {
    match argument(name) {
        None => Ok(default),
        Some(v) => finite(name, &v),
    }
}

fn numbers(name: &str) -> Result<Vec<f64>, SiError> {
    argument(name)
        .ok_or_else(|| SiError::value(format!("{name} is required")))?
        .split(',')
        .map(|v| finite(name, v))
        .collect()
}

fn read_f64(path: &std::path::Path) -> Result<Vec<f64>, SiError> {
    let bytes = std::fs::read(path)
        .map_err(|e| SiError::runtime(format!("read {}: {e}", path.display())))?;
    if bytes.len() % 8 != 0 {
        return Err(SiError::value(
            "the file is not a whole number of f64 values",
        ));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

/// Newton on `V'(x) = 0` from `x`, for a one-dimensional surface.
fn stationary<P: Pes>(pes: &mut P, mut x: f64) -> Result<f64, SiError> {
    for _ in 0..200 {
        let g = pes
            .evaluate(&[x], 1, 1, 1)
            .gradient
            .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?[0];
        let h = pes.directional(&[x], &[1.0])?.value[0];
        let step = g / h;
        if !step.is_finite() {
            return Err(SiError::runtime(
                "stationary-point Newton step is not finite",
            ));
        }
        x -= step;
        if step.abs() <= 8.0 * f64::EPSILON * (1.0 + x.abs()) {
            return Ok(x);
        }
    }
    Err(SiError::runtime("stationary-point Newton did not converge"))
}

fn energy<P: Pes>(pes: &mut P, x: f64) -> f64 {
    pes.evaluate(&[x], 1, 1, 0).energy[0]
}

fn crossover_beta<P: Pes>(pes: &mut P, mass: f64, x_ts: f64) -> Result<f64, SiError> {
    let curv = pes.directional(&[x_ts], &[1.0])?.value[0];
    if curv.partial_cmp(&0.0) != Some(std::cmp::Ordering::Less) {
        return Err(SiError::value("the saddle has no negative curvature"));
    }
    Ok(2.0 * PI * (mass / -curv).sqrt())
}

/// How a molecular row forms its rate: the canonical cold rate on exact
/// Hessians, or the step pair on difference Hessians. The string holds the
/// extra JSON fields of the rate, each followed by a comma.
trait MolecularRate: Pes {
    fn rate(&mut self, system: &ColdSystem<'_>, beta: f64) -> Result<(ColdRate, String), SiError>;
    /// A refusal recorded by a call that had no error channel.
    fn take_refusal(&mut self) -> Option<SiError>;
}

impl MolecularRate for CbePes {
    fn rate(&mut self, system: &ColdSystem<'_>, beta: f64) -> Result<(ColdRate, String), SiError> {
        Ok((cold_ln_kappa(self, system, beta)?, String::new()))
    }
    fn take_refusal(&mut self) -> Option<SiError> {
        None
    }
}

impl<P: Pes> MolecularRate for FdJetPes<P> {
    fn rate(&mut self, system: &ColdSystem<'_>, beta: f64) -> Result<(ColdRate, String), SiError> {
        self.prepare(system.x_ts)?;
        let pair = cold_ln_kappa_step_pair(self, system, beta);
        if let Some(e) = FdJetPes::take_refusal(self) {
            return Err(e);
        }
        let pair = pair?;
        let extra = format!(
            "\"ln_instanton_doubled_step\":{:e},\"step_bar\":{:e},",
            pair.log_kappa_doubled_step, pair.step_bar
        );
        Ok((pair.rate, extra))
    }
    fn take_refusal(&mut self) -> Option<SiError> {
        FdJetPes::take_refusal(self)
    }
}

/// Saddle, reactant minimum and masses, one f64 per Cartesian coordinate.
struct Molecule<'a> {
    masses: &'a [f64],
    x_ts: &'a [f64],
    reactant: &'a [f64],
}

/// The canonical cold instanton at each temperature, then the base
/// multidimensional Gamma2 Wick estimate on that orbit and its linear and
/// cumulant forms. `diagnostics` adds the surface's own counters to a row.
fn molecular<P: MolecularRate + Send>(
    pes: &mut P,
    case: &str,
    settings: &str,
    molecule: &Molecule<'_>,
    temperatures: &[f64],
    diagnostics: &dyn Fn(&P) -> String,
) -> Result<(), SiError> {
    let Molecule {
        masses,
        x_ts,
        reactant,
    } = *molecule;
    if reactant.len() != masses.len() || x_ts.len() != masses.len() {
        return Err(SiError::value(
            "the saddle and reactant need one f64 per coordinate",
        ));
    }
    let e_ts = *pes
        .evaluate(x_ts, 1, x_ts.len(), 0)
        .energy
        .first()
        .ok_or_else(|| SiError::runtime("the saddle energy is missing"))?;
    let d = x_ts.len();
    let mut hess = vec![0.0; d * d];
    for a in 0..d {
        let mut unit = vec![0.0; d];
        unit[a] = 1.0;
        let column = pes.product(x_ts, &unit)?;
        for (b, v) in column.iter().enumerate() {
            hess[b * d + a] = *v;
        }
    }
    let (_, curv) = imaginary_mode(&hess, masses)?;
    let t_c = (-curv).sqrt() / (2.0 * PI * KB_DEFAULT);
    let system = ColdSystem {
        masses,
        x_ts,
        e_ts,
        molecule: true,
        periodic: false,
    };
    for &temperature in temperatures {
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let head = format!(
            "\"case\":\"{case}\",{settings}\"temperature_K\":{temperature},\"e_ts\":{e_ts:e},\"crossover_K\":{t_c:e},\"b\":{:e},\"beta\":{beta:e}",
            t_c / temperature
        );
        let (rate, extra) = match pes.rate(&system, beta) {
            Ok(rate) => rate,
            Err(e) => {
                println!(
                    "{{{head},\"refusal\":{},{}}}",
                    refusal_text(&e),
                    diagnostics(pes)
                );
                continue;
            }
        };
        let gamma = orbit_wick_chirped_estimate(
            &rate,
            beta,
            Gamma2System {
                masses,
                reactant_seed: reactant,
            },
            pes,
        )
        .and_then(|g| cumulant_resummed_estimate(g, 1.0).map(|c| (g, c)));
        let gamma = match pes.take_refusal() {
            Some(e) => Err(e),
            None => gamma,
        };
        let tail = match gamma {
            Ok((g, c)) => format!(
                "\"gamma1\":{:e},\"refinement_step\":{:e},\"stationarity_error\":{:e},\"gamma1_squared\":{:e},\"ln_linear\":{:e},\"ln_cumulant\":{:e},\"gamma_hvps\":{},\"gamma_jets\":{}",
                g.value,
                g.refinement_step,
                g.stationarity_error,
                g.value * g.value,
                rate.log_kappa + c.first_order_log,
                rate.log_kappa + c.resummed_log,
                g.hvps,
                g.jets
            ),
            Err(e) => format!("\"gamma2_refusal\":{}", refusal_text(&e)),
        };
        println!(
            "{{{head},\"ln_instanton\":{:e},\"bar_instanton\":{:e},{extra}\"cosines\":{},\"forces\":{},\"hvps\":{},{tail},{},\"uniform\":{{\"refusal\":\"one-dimensional only\"}}}}",
            rate.log_kappa,
            rate.bar,
            rate.k_count,
            rate.forces,
            rate.hvps,
            diagnostics(pes)
        );
    }
    Ok(())
}

fn fd_diagnostics<P: Pes>(fd: &FdJetPes<P>) -> String {
    format!(
        "\"jets\":\"difference\",\"fd_gradients\":{},\"fd_hessians\":{},\"fd_doubled_step_hessians\":{},\"fd_largest_step_gap\":{:e},\"fd_largest_jet_bar\":{:e}",
        fd.gradients(),
        fd.hessians(),
        fd.doubled_hessians(),
        fd.largest_step_gap(),
        fd.largest_bar()
    )
}

/// H + CH4 on CBE. With `--fd-step` the dual-number jets are replaced by
/// [`FdJetPes`] differences of the CBE gradient, which checks the
/// difference route against the analytic one on the same molecule.
fn cbe(temperatures: &[f64], reactant_path: &str) -> Result<(), SiError> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let pes = CbePes::open_located()?;
    let x_ts = read_f64(&root.join("testdata/cbe_saddle_x.f64"))?;
    let reactant = read_f64(std::path::Path::new(reactant_path))?;
    let masses = cbe_masses();
    match argument("--fd-step") {
        None => {
            let mut pes = pes;
            let molecule = Molecule {
                masses: &masses,
                x_ts: &x_ts,
                reactant: &reactant,
            };
            molecular(&mut pes, "cbe", "", &molecule, temperatures, &|_| {
                "\"jets\":\"dual\"".to_string()
            })
        }
        Some(_) => {
            let step = number("--fd-step", 0.0)?;
            let hstep = number("--hessian-step", 0.0)?;
            let mut fd = FdJetPes::new(pes, x_ts.len(), step, hstep)?;
            let settings = format!("\"fd_step\":{step:e},\"hessian_step\":{hstep:e},");
            let molecule = Molecule {
                masses: &masses,
                x_ts: &x_ts,
                reactant: &reactant,
            };
            molecular(
                &mut fd,
                "cbe_fd",
                &settings,
                &molecule,
                temperatures,
                &fd_diagnostics,
            )
        }
    }
}

/// A force surface behind a child process speaking the
/// `scripts/dxtb_force_server.py` protocol.
struct ForceServer {
    child: Child,
    n_dof: usize,
    calls: u64,
    geometries: u64,
}

impl ForceServer {
    fn spawn(python: &str, script: &str, kit_src: &str, n_dof: usize) -> Result<Self, SiError> {
        let child = Command::new(python)
            .arg(script)
            .arg(kit_src)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| SiError::runtime(format!("spawn the force server: {e}")))?;
        Ok(Self {
            child,
            n_dof,
            calls: 0,
            geometries: 0,
        })
    }

    fn batch(&mut self, xs: &[f64]) -> Result<(Vec<f64>, Vec<f64>), SiError> {
        let n = xs.len() / self.n_dof;
        let io = |e: std::io::Error| SiError::runtime(format!("force server pipe: {e}"));
        let stdin = self
            .child
            .stdin
            .as_mut()
            .ok_or_else(|| SiError::runtime("force server stdin"))?;
        let mut request = Vec::with_capacity(8 + 8 * xs.len());
        request.extend_from_slice(&(n as u64).to_le_bytes());
        for v in xs {
            request.extend_from_slice(&v.to_le_bytes());
        }
        stdin.write_all(&request).map_err(io)?;
        stdin.flush().map_err(io)?;
        let stdout = self
            .child
            .stdout
            .as_mut()
            .ok_or_else(|| SiError::runtime("force server stdout"))?;
        let mut reply = vec![0u8; 8 * (n + n * self.n_dof)];
        stdout.read_exact(&mut reply).map_err(io)?;
        let values: Vec<f64> = reply
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        self.calls += 1;
        self.geometries += n as u64;
        Ok((values[..n].to_vec(), values[n..].to_vec()))
    }
}

impl Drop for ForceServer {
    fn drop(&mut self) {
        if let Some(stdin) = self.child.stdin.as_mut() {
            let _ = stdin.write_all(&0u64.to_le_bytes());
            let _ = stdin.flush();
        }
        let _ = self.child.wait();
    }
}

type Answers = Arc<Mutex<HashMap<Vec<u64>, (f64, Vec<f64>)>>>;

/// Sends the uncached geometries of each batch to the force server in one
/// request, which it evaluates one after another in its own process (it
/// opens no worker pool), and then hands the batch to the rgpot surface,
/// whose per-geometry callback reads the answers back (and asks the server
/// for a geometry it does not hold).
struct Prefetch {
    rgpot: RgpotForcePes,
    server: Arc<Mutex<ForceServer>>,
    answers: Answers,
}

fn key(x: &[f64]) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

impl Pes for Prefetch {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let missing: Vec<f64> = {
            let held = match self.answers.lock() {
                Ok(held) => held,
                Err(_) => panic!("the force answers lock was poisoned"),
            };
            let mut seen: Vec<Vec<u64>> = Vec::new();
            let mut out = Vec::new();
            for row in xs.chunks(n_dof) {
                let k = key(row);
                if !held.contains_key(&k) && !seen.contains(&k) {
                    out.extend_from_slice(row);
                    seen.push(k);
                }
            }
            out
        };
        if !missing.is_empty() {
            let got = match self.server.lock() {
                Ok(mut server) => server.batch(&missing),
                Err(_) => panic!("the force server lock was poisoned"),
            };
            let (e, g) = match got {
                Ok(v) => v,
                Err(err) => panic!("force server: {err}"),
            };
            let mut held = match self.answers.lock() {
                Ok(held) => held,
                Err(_) => panic!("the force answers lock was poisoned"),
            };
            for (i, row) in missing.chunks(n_dof).enumerate() {
                held.insert(key(row), (e[i], g[i * n_dof..(i + 1) * n_dof].to_vec()));
            }
        }
        self.rgpot.evaluate(xs, n_geom, n_dof, deriv)
    }
}

/// Malonaldehyde on the kit's GFN2-xTB surface: energies and gradients
/// through the rgpot callback potential, Hessians and directional jets from
/// [`FdJetPes`] differences of those gradients.
fn malo(temperatures: &[f64]) -> Result<(), SiError> {
    let required =
        |name: &str| argument(name).ok_or_else(|| SiError::value(format!("{name} is required")));
    let kit_src = required("--kit-src")?;
    let script = required("--server")?;
    let python = argument("--python").map_or_else(|| "python3".to_string(), |p| p);
    let x_ts = read_f64(std::path::Path::new(&required("--saddle")?))?;
    let reactant = read_f64(std::path::Path::new(&required("--reactant")?))?;
    let masses = read_f64(std::path::Path::new(&required("--masses")?))?;
    let step = number("--fd-step", 2e-2)?;
    let hstep = number("--hessian-step", 2e-3)?;
    let d = x_ts.len();
    let server = Arc::new(Mutex::new(ForceServer::spawn(
        &python, &script, &kit_src, d,
    )?));
    let answers: Answers = Arc::new(Mutex::new(HashMap::new()));
    let (cb_server, cb_answers) = (Arc::clone(&server), Arc::clone(&answers));
    let rgpot = RgpotForcePes::new(move |x: &[f64], _n_geom: usize, _n_dof: usize| {
        let cached = match cb_answers.lock() {
            Ok(held) => held.get(&key(x)).cloned(),
            Err(_) => panic!("the force answers lock was poisoned"),
        };
        let (e, g) = match cached {
            Some(hit) => hit,
            None => {
                let got = match cb_server.lock() {
                    Ok(mut server) => server.batch(x),
                    Err(_) => panic!("the force server lock was poisoned"),
                };
                match got {
                    Ok((e, g)) => (e[0], g),
                    Err(err) => panic!("force server: {err}"),
                }
            }
        };
        (vec![e], g.into_iter().map(|c| -c).collect())
    });
    let mut fd = FdJetPes::new(
        Prefetch {
            rgpot,
            server: Arc::clone(&server),
            answers,
        },
        d,
        step,
        hstep,
    )?;
    let settings = format!("\"fd_step\":{step:e},\"hessian_step\":{hstep:e},");
    let diag = |p: &FdJetPes<Prefetch>| {
        let (calls, geometries) = match server.lock() {
            Ok(s) => (s.calls, s.geometries),
            Err(_) => panic!("the force server lock was poisoned"),
        };
        format!(
            "{},\"rgpot_calls\":{},\"server_requests\":{calls},\"server_geometries\":{geometries}",
            fd_diagnostics(p),
            p.inner.rgpot.calls()
        )
    };
    let molecule = Molecule {
        masses: &masses,
        x_ts: &x_ts,
        reactant: &reactant,
    };
    molecular(
        &mut fd,
        "malonaldehyde",
        &settings,
        &molecule,
        temperatures,
        &diag,
    )
}

fn main() -> Result<(), SiError> {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[
            "--asym",
            "--b",
            "--case",
            "--fd-step",
            "--gamma",
            "--hessian-step",
            "--kit-src",
            "--masses",
            "--python",
            "--reactant",
            "--saddle",
            "--seed-b",
            "--server",
            "--temperature",
            "--tilt",
            "--v0",
        ],
        switches: &[],
        positional: false,
    });
    let case = argument("--case").ok_or_else(|| SiError::value("--case is required"))?;
    if case == "cbe" {
        let reactant =
            argument("--reactant").ok_or_else(|| SiError::value("--reactant is required"))?;
        return cbe(&numbers("--temperature")?, &reactant);
    }
    if case == "malo" {
        return malo(&numbers("--temperature")?);
    }
    let gamma = number("--gamma", 12.0)?;
    let asym = number("--asym", 0.125)?;
    let v0_well = number("--v0", 2.0)?;
    let tilt = number("--tilt", -0.07)?;
    let bs = numbers("--b")?;
    let seed_b = argument("--seed-b")
        .map(|v| finite("--seed-b", &v))
        .transpose()?;
    let v0 = gamma * gamma / (2.0 * PI * PI);
    match case.as_str() {
        "eckart" => {
            let mut pes = Eckart {
                barrier: v0,
                width: 1.0,
                mass: 1.0,
            };
            let line = Line {
                case: "eckart",
                params: format!("{{\"gamma\":{gamma}}}"),
                mass: 1.0,
                x_ts: 0.0,
                threshold: 0.0,
                beta_c: 2.0 * PI * PI / gamma,
                seed_b,
            };
            for b in bs {
                row(&line, &mut pes, b);
            }
        }
        "asym" => {
            let bb = 4.0 * v0;
            let mut pes = TwoLoopAsymmetricEckart {
                a: -asym * bb,
                b: bb,
                ell: 0.5,
                mass: 1.0,
            };
            let x_ts = pes.saddle();
            let line = Line {
                case: "asym",
                params: format!(
                    "{{\"gamma\":{gamma},\"a\":{:e},\"b\":{:e},\"ell\":0.5,\"mass\":1.0,\"barrier\":{:e}}}",
                    pes.a,
                    pes.b,
                    pes.barrier()
                ),
                mass: 1.0,
                x_ts,
                threshold: 0.0,
                beta_c: crossover_beta(&mut pes, 1.0, x_ts)?,
                seed_b,
            };
            for b in bs {
                row(&line, &mut pes, b);
            }
        }
        "dw" | "adw" => {
            let force = if case == "dw" { 0.0 } else { tilt };
            let mut pes = Tilted {
                inner: DoubleWell::new(v0_well),
                force,
            };
            let x0 = 5.0 * v0_well.sqrt();
            let x_ts = stationary(&mut pes, 0.0)?;
            let x_left = stationary(&mut pes, -x0)?;
            let x_right = stationary(&mut pes, x0)?;
            let (v_left, v_right, v_top) = (
                energy(&mut pes, x_left),
                energy(&mut pes, x_right),
                energy(&mut pes, x_ts),
            );
            let threshold = if v_left < v_right { v_right } else { v_left };
            let line = Line {
                case: if case == "dw" { "dw" } else { "adw" },
                params: format!(
                    "{{\"v0\":{v0_well:e},\"x0\":{x0:e},\"tilt\":{force:e},\"mass\":1.0,\"x_ts\":{x_ts:e},\"x_left\":{x_left:e},\"x_right\":{x_right:e},\"v_left\":{v_left:e},\"v_right\":{v_right:e},\"v_top\":{v_top:e}}}"
                ),
                mass: 1.0,
                x_ts,
                threshold,
                beta_c: crossover_beta(&mut pes, 1.0, x_ts)?,
                seed_b: if case == "dw" { seed_b } else { seed_b.or(Some(1.02)) },
            };
            for b in bs {
                row(&line, &mut pes, b);
            }
        }
        _ => {
            return Err(SiError::value(
                "--case is eckart, asym, dw, adw, cbe or malo",
            ))
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Quotes, backslashes and control characters in a nested message are
    /// escaped, so the refusal is one JSON string and the row stays one line.
    #[test]
    fn a_refusal_is_one_escaped_json_string() {
        let e = SiError::runtime("read \"a\\b\": line\n\tend\u{1}");
        let text = refusal_text(&e);
        assert!(!text.contains('\n'));
        let back: String = serde_json::from_str(&text).expect("a JSON string");
        assert_eq!(back, format!("{e}"));
        let row: serde_json::Value =
            serde_json::from_str(&format!("{{\"refusal\":{text}}}")).expect("a JSON row");
        assert_eq!(row["refusal"], back.as_str());
    }
}
