//! The cold branch just below the crossover.
//!
//! Write the mass-weighted orbit as `a cos θ` along the unstable mode `b` of
//! the saddle, `θ = ωτ`, `ω = 2π/β`, and let `Δ = ω_b² − ω²`. Eliminating
//! every other coefficient at order `a²` leaves the reduced action
//!
//! ```text
//! S(a)/β = −¼ Δ a² + Γ a⁴,
//! Γ = V_bbbb/64 − Σ_k V_bbk² [ 1/(32 λ_k) + 1/(64 (4ω² + λ_k)) ],
//! ```
//!
//! over the saddle modes `k` of curvature `λ_k`, `b` included. The orbit is
//! `a*² = Δ/(8Γ)`; the saddle is the other root of `S'`. On it the force
//! `½ β Δ a` that separates the two is of order `Δ^{3/2}`, so close to the
//! crossover it drops below any fixed residual tolerance and a point of any
//! amplitude meets that tolerance. Two rules follow:
//!
//! - [`Onset::step`] opens the continuation at `a*` and gives the residual
//!   target as a fraction of `½ β Δ a*`.
//! - [`refuse_collapsed`] measures the force along `b` that the solved orbit
//!   leaves against `½ β Δ |a|`. It needs no expansion and runs on every
//!   orbit.
//!
//! A residual of `ρ · ½ β Δ a` moves the amplitude by `ρ a/2`, because
//! `S''(a*) = β Δ`.

use super::kick::Kicks;
use super::{dealias_m, dot, AmplitudeMode, ColdMap, ColdOptions, Machine, Point, Tangent};
use crate::cbe::SaddleModes;
use crate::chirp::{self, ChirpGrid, ChirpMap};
use crate::{ColdSystem, Pes, SiError};
use std::f64::consts::PI;

/// Displacement of the expansion along the unstable mode, in units of the
/// zero-point length `ω_b^{-1/2}`.
const EXPANSION_STEP: f64 = 0.1;

/// Hessian products of [`Onset::expand`].
pub(super) const EXPANSION_PRODUCTS: u64 = 2;

/// Largest share of `½ β Δ |a|` an accepted orbit may leave unbalanced. A
/// solved orbit leaves less than `1e-4`; a point on the saddle leaves about
/// one.
const COLLAPSED_SHARE: f64 = 1e-3;

/// The same where noise of the forces has lifted the target. The noise leaves a
/// few `1e-3` close to the crossover. What that does to `ln κ` is measured with
/// the last correction and is in the bar.
const NOISY_SHARE: f64 = 1e-2;

/// Width in `ln β` of the interval below the crossover where the
/// continuation opens on the expansion.
///
/// Colder than that its first step is the whole interval `δ` in the path
/// metric, along `b`. A residual tolerance `t` leaves `ln β` uncertain by
/// `t/(β ω_b² a)` with `a = δ (2/ω_b)^{1/2}`, while the branch advances by a
/// multiple of `δ²`, so the step resolves the branch only where `δ³` is large
/// against `t`. At the default tolerance it did not up to `δ = 0.03` on the
/// Eckart barrier and on H + CH4.
const WINDOW: f64 = 0.05;

/// The orbit that the expansion about the saddle predicts.
pub(super) struct Onset {
    /// `Δ = ω_b² − ω²`.
    detuning: f64,
    /// `a*`.
    amplitude: f64,
    /// `V_bbk` for each saddle mode.
    cubic: Vec<f64>,
}

/// The first step of the continuation and its residual target.
pub(super) struct OnsetStep {
    pub tangent: Tangent,
    pub length: f64,
    pub residual_cap: f64,
}

impl Onset {
    pub(super) fn covers(lam_c: f64, lam_target: f64) -> bool {
        lam_target - lam_c < WINDOW
    }

    /// `Γ` from differences of the Hessian along the unstable mode `at`, on
    /// both sides of the saddle, and the orbit it gives at `beta`. `None` when
    /// `Γ ≤ 0`: the branch then leaves the saddle towards smaller `β`, and no
    /// small orbit exists below the crossover.
    pub(super) fn expand<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        saddle: &SaddleModes,
        at: usize,
        beta: f64,
    ) -> Result<Option<Self>, SiError> {
        let omega = 2.0 * PI / beta;
        let masses = system.masses;
        let mode = &saddle.vectors[at];
        let curvature = saddle.values[at];
        let step = EXPANSION_STEP / (-curvature).sqrt().sqrt();
        let direction: Vec<f64> = mode.iter().zip(masses).map(|(v, m)| v / m.sqrt()).collect();
        let at = |sign: f64| -> Vec<f64> {
            let pairs = system.x_ts.iter().zip(&direction);
            pairs.map(|(x, v)| x + sign * step * v).collect()
        };
        pes.expect_products(
            &mut [1.0, -1.0]
                .map(|sign| (at(sign), direction.clone()))
                .into_iter(),
        );
        let mut side = |sign: f64| -> Result<Vec<f64>, SiError> {
            let image = pes.product(&at(sign), &direction)?;
            if image.len() != masses.len() {
                return Err(SiError::value("directional product length"));
            }
            Ok(image
                .iter()
                .zip(masses)
                .map(|(h, m)| h / m.sqrt())
                .collect())
        };
        let (above, below) = (side(1.0)?, side(-1.0)?);
        let cubic: Vec<f64> = saddle
            .vectors
            .iter()
            .map(|k| (dot(k, &above) - dot(k, &below)) / (2.0 * step))
            .collect();
        let bare = (dot(mode, &above) + dot(mode, &below) - 2.0 * curvature) / (step * step);
        let quartic = saddle
            .values
            .iter()
            .zip(&cubic)
            .fold(bare / 64.0, |sum, (lambda, v)| {
                sum - v
                    * v
                    * (1.0 / (32.0 * lambda) + 1.0 / (64.0 * (4.0 * omega * omega + lambda)))
            });
        let detuning = -curvature - omega * omega;
        let amplitude = (detuning / (8.0 * quartic)).sqrt();
        Ok((amplitude.is_finite() && amplitude > 0.0).then_some(Self {
            detuning,
            amplitude,
            cubic,
        }))
    }

    /// The chord from the saddle `from` to the predicted orbit at
    /// `lam_target`. The residual target is `share · ½ β Δ a*`.
    pub(super) fn step<P: Pes>(
        &self,
        machine: &Machine<'_, '_, '_, P>,
        at: usize,
        from: &Point,
        lam_target: f64,
        share: f64,
    ) -> Result<OnsetStep, SiError> {
        let a = self.amplitude;
        let saddle = machine.saddle;
        let beta = lam_target.exp();
        let omega = 2.0 * PI / beta;
        let d = machine.system.masses.len();
        let grid = ChirpGrid::new(from.map, 2.0 * PI, dealias_m(from.k_count))?;
        let mut samples = vec![0.0; grid.nodes() * d];
        for (k, vector) in saddle.vectors.iter().enumerate() {
            let lambda = saddle.values[k];
            let shift = -0.25 * self.cubic[k] * a * a;
            for t in 0..grid.nodes() {
                let theta = grid.tau[t];
                let mut q =
                    shift / lambda + shift * (2.0 * theta).cos() / (4.0 * omega * omega + lambda);
                if k == at {
                    q += a * theta.cos();
                }
                for i in 0..d {
                    samples[t * d + i] += q * vector[i];
                }
            }
        }
        let mut chord = chirp::coefficients_on_grid(&samples, from.k_count, d, &grid)?;
        let lam = lam_target - from.lam;
        let length = (machine.metric_dot(&chord, &chord, from.k_count) + lam * lam).sqrt();
        for value in &mut chord {
            *value /= length;
        }
        Ok(OnsetStep {
            tangent: Tangent {
                q: chord,
                lam: lam / length,
            },
            length,
            residual_cap: share * 0.5 * beta * self.detuning * a,
        })
    }
}

/// Width of the opening chirp in `cos θ`. The map differs from the identity
/// by `1/(6 σ²)`, and the crossover of the discrete action moves by the square
/// of what the basis then truncates of `cos θ`, which is below its rounding.
const OPENING_WIDTH: f64 = 1e3;

/// A map on which `cos θ` is a basis function to rounding. A chirped or
/// modulated basis of a few cosines truncates `cos θ`, which moves the
/// crossover of the discrete action below the target temperature: there the
/// saddle is then the only stationary point.
///
/// Every reader of a chirped orbit rebuilds its map from the centre and the
/// width, so the opening keeps the caller's kind of map.
pub(super) fn opening_map(options: &ColdOptions<'_>) -> Result<ChirpMap, SiError> {
    ChirpMap::from_parts(
        options.map == ColdMap::Plain,
        0.5 * PI,
        OPENING_WIDTH,
        AmplitudeMode::None,
        0.0,
    )
}

/// The frequency `f` that sizes the first Störmer grid, `h f ≤ 1`.
///
/// Störmer's rule turns `ω_b²` into `ω_b² (1 + h² ω_b²/12)`, so the grid moves
/// the crossover, and the soft eigenvalue `Δ` of the orbit becomes
/// `Δ (1 − κ)` with `κ = h² ω_b⁴/(12 Δ)`. The logarithm of the determinant is
/// a series in `h²` with radius `κ = 1`. The grid starts at `κ ≤ 1/4`, the
/// contraction that `h ω_max ≤ 1` gives the other modes.
pub(super) fn grid_frequency(curvatures: &[f64], beta: f64, omega_max: f64) -> f64 {
    let lowest = curvatures.iter().copied().fold(f64::INFINITY, f64::min);
    let detuning = -lowest - (2.0 * PI / beta).powi(2);
    if lowest < 0.0 && detuning > 0.0 {
        omega_max.max(-lowest / (3.0 * detuning).sqrt())
    } else {
        omega_max
    }
}

/// Refuses an orbit whose force along the unstable mode is not small against
/// `½ β Δ |a|`, `a` its `cos θ` amplitude along that mode.
///
/// The force is `F = ∮ (∇V·b − ẍ·b) cos θ dτ`, zero on an orbit. Next to the
/// saddle it is `−½ β Δ a`, so a point the solver left there has a share of
/// one however small its residual is. The sum over the nodes misses a part of
/// the jumps of the force in `kicks`, which can be larger than the limit.
pub(super) fn refuse_collapsed(
    system: &ColdSystem<'_>,
    orbit: &super::ColdOrbit,
    beta: f64,
    kicks: &Kicks,
) -> Result<(), SiError> {
    let (_, share) = balance(system, orbit, beta, kicks)?;
    let limit = match orbit.force_noise {
        Some(_) => NOISY_SHARE,
        None => COLLAPSED_SHARE,
    };
    if share <= limit {
        return Ok(());
    }
    Err(SiError::continuation(format!(
        "the orbit at beta {beta:.6e} is not resolved from the saddle: {share:.3e} of the force along the unstable mode is unbalanced, above {limit:.0e}"
    )))
}

/// The `cos θ` amplitude `a` of an orbit along the unstable mode, and
/// `|F| / (½ β |Δ a|)`.
fn balance(
    system: &ColdSystem<'_>,
    orbit: &super::ColdOrbit,
    beta: f64,
    kicks: &Kicks,
) -> Result<(f64, f64), SiError> {
    let masses = system.masses;
    let d = masses.len();
    let saddle = &orbit.saddle;
    let Some(at) =
        (0..saddle.values.len()).min_by(|&i, &j| saddle.values[i].total_cmp(&saddle.values[j]))
    else {
        return Err(SiError::runtime("the saddle has no curvature"));
    };
    let mode = &saddle.vectors[at];
    let grid = &orbit.local.grid;
    let path = &orbit.local.eval.path;
    let omega = 2.0 * PI / beta;
    let detuning = -saddle.values[at] - omega * omega;
    let gradient = &orbit.local.eval.gradient;
    // The nodes cover half the period, on which cos² integrates to β/4. The
    // test function is the exact cos θ, not its truncation in the basis, so
    // that a vanishing amplitude gives F = −½ β Δ a on every basis.
    let (mut amplitude, mut pull) = (0.0, 0.0);
    for t in 0..grid.nodes() {
        let weight = grid.weights[t] / grid.rate[t] * (omega * grid.tau[t]).cos();
        for i in 0..d {
            let root = masses[i].sqrt();
            amplitude += weight * mode[i] * root * (path[t * d + i] - system.x_ts[i]);
            pull += weight * mode[i] / root * gradient[t * d + i];
        }
    }
    let direction: Vec<f64> = mode.iter().zip(masses).map(|(v, m)| v / m.sqrt()).collect();
    pull -= kicks.missed_along(&direction, grid)?;
    let force = 2.0 * (omega * omega * amplitude + pull);
    let share = force.abs() / (2.0 * (detuning * amplitude).abs());
    // No amplitude at all is 0/0.
    let share = if share.is_finite() {
        share
    } else {
        f64::INFINITY
    };
    Ok((4.0 * amplitude / beta, share))
}

#[cfg(test)]
mod tests {
    use super::super::{
        cold_ln_kappa_with_options, cold_orbit, cold_path, crossover, finish, CertifyOptions,
        ColdCurvature, ColdDeterminant, ColdFluctuation, ColdPreconditioner, FinishParams,
        QuarterSymmetry,
    };
    use super::*;
    use crate::pes::DirectionalProduct;
    use crate::doublewell::{coupled_masses, CoupledWell};
    use crate::quantum_rate::{cold_eckart_rate_with_options, AsymmetricEckart, Eckart};
    use crate::sector_det::SectorOptions;
    use crate::spectral::{pre_codata_kelvin, KB_DEFAULT};

    fn strictness(strict: bool) -> ColdOptions<'static> {
        ColdOptions {
            certify: CertifyOptions {
                strict,
                jacobi_flow: false,
            },
            ..ColdOptions::default()
        }
    }

    fn fixed<'a>(masses: &'a [f64], x_ts: &'a [f64], e_ts: f64) -> ColdSystem<'a> {
        ColdSystem {
            masses,
            x_ts,
            e_ts,
            molecule: false,
            periodic: false,
        }
    }

    /// `ln κ = ½ ln(4παx) + α(1 − x)²/x` at `x = T/T_c`, the leading-order
    /// instanton of the Eckart barrier of opacity `α`.
    #[test]
    fn the_eckart_rate_is_within_its_bar_up_to_the_crossover() -> Result<(), SiError> {
        for opacity in [4.0, 12.0, 40.0] {
            let barrier = Eckart::from_opacity(opacity, 300.0)?;
            for strict in [false, true] {
                for x in [0.96, 0.98, 296.0 / 300.0, 299.0 / 300.0, 299.9 / 300.0] {
                    let rate =
                        cold_eckart_rate_with_options(&barrier, 300.0 * x, strictness(strict))?;
                    let exact =
                        0.5 * (4.0 * PI * opacity * x).ln() + opacity * (1.0 - x).powi(2) / x;
                    let error = (rate.log_kappa - exact).abs();
                    assert!(
                        error <= rate.bar,
                        "opacity {opacity} T/Tc {x} strict {strict}: error {error:e} bar {:e}",
                        rate.bar
                    );
                }
            }
        }
        Ok(())
    }

    /// The expansion is of leading order: its error in `a` is of the order of
    /// the distance `δ` from the crossover, above a floor from the difference
    /// step. The asymmetric barrier has a cubic
    /// term along the mode and the coupled well one across it.
    #[test]
    fn the_predicted_amplitude_meets_the_orbit_at_the_crossover() -> Result<(), SiError> {
        fn error<P: Pes>(pes: &mut P, system: &ColdSystem<'_>, delta: f64) -> Result<f64, SiError> {
            let start = crossover(pes, system)?;
            let beta = (start.lam_c + delta).exp();
            let onset = Onset::expand(pes, system, &start.saddle, start.at, beta)?
                .expect("the branch leaves towards larger beta");
            let orbit = cold_orbit(
                pes,
                system,
                beta,
                strictness(true),
                ColdPreconditioner::Saddle,
            )?;
            let (amplitude, share) = balance(system, &orbit, beta, &Kicks::default())?;
            assert!(share < 1e-6, "share {share:e}");
            Ok((amplitude.abs() / onset.amplitude - 1.0).abs())
        }
        let mut asymmetric = AsymmetricEckart {
            barrier: 1.0,
            width: 1.0,
            asymptote: 2.0,
            mass: 12.0,
        };
        let (top, e_ts) = asymmetric.top()?;
        let x_ts = [top];
        let mass = [12.0];
        let masses = coupled_masses();
        let mut well = CoupledWell::new(1.0);
        let origin = [0.0, 0.0];
        let top = well.evaluate(&origin, 1, 2, 0).energy[0];
        for delta in [2e-3, 8e-3] {
            for error in [
                error(&mut asymmetric, &fixed(&mass, &x_ts, e_ts), delta)?,
                error(&mut well, &fixed(&masses, &origin, top), delta)?,
            ] {
                assert!(error < 0.01 + 4.0 * delta, "delta {delta}: error {error:e}");
            }
        }
        Ok(())
    }

    /// `V = −½ x² − x⁴`: the branch leaves the saddle above the crossover
    /// temperature.
    #[derive(Clone)]
    struct Subcritical;

    impl Pes for Subcritical {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> crate::PesDeriv {
            crate::PesDeriv {
                energy: xs.iter().map(|x| -0.5 * x * x - x.powi(4)).collect(),
                gradient: Some(xs.iter().map(|x| -x - 4.0 * x.powi(3)).collect()),
                hessian: Some(xs.iter().map(|x| -1.0 - 12.0 * x * x).collect()),
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct {
                value: vec![(-1.0 - 12.0 * x[0] * x[0]) * v[0]],
                cubic: vec![-24.0 * x[0] * v[0] * v[0]],
                quartic: vec![-24.0 * v[0].powi(3)],
                ops: 8,
                scale: 24.0,
            })
        }
    }

    #[test]
    fn a_branch_that_leaves_above_the_crossover_has_no_onset_below_it() -> Result<(), SiError> {
        let system = fixed(&[1.0], &[0.0], 0.0);
        let start = crossover(&mut Subcritical, &system)?;
        let beta = 2.0 * PI * 1.01;
        assert!(Onset::expand(&mut Subcritical, &system, &start.saddle, start.at, beta)?.is_none());
        Ok(())
    }

    #[test]
    fn an_orbit_on_the_saddle_is_refused() -> Result<(), SiError> {
        let barrier = Eckart::from_opacity(12.0, 300.0)?;
        let system = fixed(&[1.0], &[0.0], barrier.barrier);
        let beta = 1.0 / (KB_DEFAULT * 299.0);
        let mut pes = barrier.clone();
        for scale in [0.0, 1e-9, 1e-3] {
            let mut orbit = cold_orbit(
                &mut pes,
                &system,
                beta,
                ColdOptions::default(),
                ColdPreconditioner::Saddle,
            )?;
            refuse_collapsed(&system, &orbit, beta, &Kicks::default())?;
            for value in &mut orbit.point.coeff {
                *value *= scale;
            }
            let eval = &mut orbit.local.eval;
            for value in &mut eval.path {
                *value *= scale;
            }
            eval.gradient = pes
                .evaluate(&eval.path, eval.path.len(), 1, 1)
                .gradient
                .expect("gradient");
            let refusal = finish(
                &mut pes,
                FinishParams {
                    system: &system,
                    orbit: &orbit,
                    beta,
                    tol: 5e-5,
                    strict: false,
                    limit: crate::hill::LN_KAPPA_CERTIFICATION_BAR,
                    principal_axes: false,
                    sector_options: SectorOptions::default(),
                    symmetry: QuarterSymmetry::HalfPeriod,
                    determinant: ColdDeterminant::UniformStormer,
                    // The shooting route may refuse on the index first.
                    fluctuation: ColdFluctuation::DtnPanels,
                    curvature: ColdCurvature::Surface,
                    flow_gate: false,
                    without_kicks: false,
                },
            );
            let text = refusal
                .expect_err("a collapsed orbit has no rate")
                .to_string();
            assert!(text.contains("not resolved from the saddle"), "{text}");
        }
        Ok(())
    }

    /// The orbit family of the Goswami factor reads the orbit without
    /// [`finish`].
    #[test]
    fn the_orbit_family_gets_the_orbit_next_to_the_crossover() -> Result<(), SiError> {
        let mut barrier = Eckart::from_opacity(12.0, 300.0)?;
        let system = fixed(&[1.0], &[0.0], barrier.barrier);
        for x in [0.97_f64, 0.999] {
            let beta = 1.0 / (KB_DEFAULT * 300.0 * x);
            let path = cold_path(&mut barrier, &system, beta)?;
            let energy = (path.action - path.b_int) / beta;
            // E(β) = V‡ (x² − 1) on the Eckart barrier.
            let exact = system.e_ts * (x * x - 1.0);
            assert!((energy / exact - 1.0).abs() < 1e-3, "{energy:e} {exact:e}");
        }
        Ok(())
    }

    #[test]
    fn the_first_grid_is_finer_only_near_the_crossover() {
        let curvatures = [-1.0, 4.0];
        let at = |x: f64| grid_frequency(&curvatures, 2.0 * PI / x, 2.0);
        assert_eq!(at(0.5), 2.0);
        assert_eq!(at(0.9), 2.0);
        assert!((at(0.999) - 1.0 / (3.0 * (1.0 - 0.999_f64.powi(2))).sqrt()).abs() < 1e-9);
        assert_eq!(at(1.0), 2.0);
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn hydrogen_and_methane_agree_in_both_modes_below_the_crossover() -> Result<(), SiError> {
        let _serial = crate::cbe::CBE_TEST_LOCK.lock().expect("CBE test lock");
        let mut pes = crate::cbe::CbePes::open_located()?;
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/cbe_saddle_x.f64");
        let x_ts: Vec<f64> = std::fs::read(file)
            .expect("saddle")
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes")))
            .collect();
        let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
        let masses = crate::cbe::masses();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        for (temperature, expected) in [(339.2, 2.2847347), (335.7, 2.2731950), (330.7, 2.2594944)]
        {
            let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
            for strict in [false, true] {
                let rate = cold_ln_kappa_with_options(&mut pes, &system, beta, strictness(strict))?;
                assert!(
                    (rate.log_kappa - expected).abs() <= rate.bar + 1e-6,
                    "{temperature} K strict {strict}: {} bar {:e}",
                    rate.log_kappa,
                    rate.bar
                );
            }
        }
        Ok(())
    }
}
