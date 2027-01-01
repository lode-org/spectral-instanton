//! Whether a mode across the path that is soft at the saddle rises there, where
//! noise of the forces can hide it.
//!
//! A product from differences of forces has the noise of the forces divided by its
//! step. A mode softer than a few times that error can have the wrong sign in the
//! products of a row, which then returns the rate of a saddle that is none. Such a
//! mode is measured again with two longer steps. A stiffer one is not, and neither
//! is any mode of a row without measured noise.
//!
//! A row can also have a rate integrated over a mode: over the pair of a bend, or
//! over the internal rotation of the configuration. The integral takes the potential
//! as it is, whatever its curvature at the saddle, so such a mode is left out here.

use std::time::Instant;

use super::crossover::{counted, Formula};
use super::{
    refused, row_is_refused, HvpMethod, HvpSource, PesConfig, RateRecord, SurfaceSnapshot,
    WorkflowConfig, WorkflowReport, NOISE_LIMITED, UNCERTAIN,
};
use crate::cbe::SaddleModes;
use crate::pes::Phase;
use crate::rotation::angle_slope;
use crate::step_error::product_noise;
use crate::uniform_rate::known_saddle;
use crate::{ColdSystem, Pes, SiError};

/// Errors of a product below which the curvature of a mode is measured again.
const SOFT: f64 = 4.0;
/// Shorter one of the two steps for that, in bohr. The other one is twice as long.
const STEP: f64 = 0.02;
/// Errors of the new curvature on both sides of it.
const MARGIN: f64 = 3.0;
/// Weights of the central differences over one, two and four times [`STEP`] in the
/// curvature at step zero. The fourth and the sixth order of the potential drop out.
const WEIGHTS: [f64; 3] = [64.0 / 45.0, -20.0 / 45.0, 1.0 / 45.0];
/// Share of a mode in those of an integral above which the integral is over it.
const TREATED: f64 = 0.5;

/// The curvature of one mode with the longer steps, in hartree/bohr².
#[derive(Clone, Copy, Debug)]
struct Seen {
    /// At step zero.
    curvature: f64,
    /// How far the products with the two steps are apart.
    apart: f64,
}

/// What the longer steps say about a mode.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Sign {
    Falls,
    Unknown,
    /// It rises by less than the products of the row can show.
    Below,
    Rises,
}

/// The six forces of a second look at the direction `along` of length 1 in bohr.
fn look<P: Pes>(pes: &mut P, x: &[f64], along: &[f64]) -> Result<Seen, SiError> {
    pes.set_phase(Phase::Saddle);
    let mut slope = |distance: f64| -> Result<f64, SiError> {
        let moved: Vec<f64> = (x.iter().zip(along))
            .map(|(x, v)| x + distance * v)
            .collect();
        let (_, gradient) = pes.settled(&moved)?;
        Ok(gradient.iter().zip(along).map(|(g, v)| g * v).sum())
    };
    let mut central = [0.0; 3];
    for (central, times) in central.iter_mut().zip([1.0, 2.0, 4.0]) {
        let step = times * STEP;
        *central = (slope(step)? - slope(-step)?) / (2.0 * step);
    }
    let four_call = |i: usize| (4.0 * central[i] - central[i + 1]) / 3.0;
    Ok(Seen {
        curvature: central.iter().zip(WEIGHTS).map(|(c, w)| c * w).sum(),
        apart: (four_call(0) - four_call(1)).abs(),
    })
}

impl Seen {
    /// The error of the curvature. `noise` is that of a force component, `own` the
    /// curvature in the products of the row and `product` their error.
    fn error(self, noise: f64, own: f64, product: f64) -> f64 {
        let parts = WEIGHTS.iter().zip([1.0, 2.0, 4.0]);
        let scatter = parts.map(|(w, times)| (w / times).powi(2)).sum::<f64>();
        let scatter = MARGIN * noise * (0.5 * scatter).sqrt() / STEP;
        // A product that noise does not explain sees what is too narrow for these steps.
        let other = (own - self.curvature).abs();
        let other = if other > SOFT * product { other } else { 0.0 };
        scatter.max(self.apart).max(other)
    }

    fn sign(self, error: f64, least: f64) -> Sign {
        if self.curvature + error < 0.0 {
            Sign::Falls
        } else if self.curvature - error <= 0.0 {
            Sign::Unknown
        } else if self.curvature < least {
            Sign::Below
        } else {
            Sign::Rises
        }
    }
}

/// The step of the products where the configuration sets it. The run changes any
/// other one.
fn asked_step(pes: &PesConfig) -> Option<f64> {
    match pes {
        PesConfig::Rgpot { hvp_step_bohr, .. } => *hvp_step_bohr,
        _ => None,
    }
}

/// Error of a product along a unit vector in the row, from noise of the forces of
/// the size `noise`.
fn product_error(row: &RateRecord, source: HvpSource, noise: f64) -> Option<f64> {
    let order = match source.method {
        HvpMethod::FourCall => 4,
        HvpMethod::SixCall => 6,
        HvpMethod::TwoCall => 2,
        HvpMethod::Exact => return None,
    };
    let step = row.evaluations.hvp_step_bohr.or(source.step_bohr)?;
    Some(noise * product_noise(order) / step)
}

/// Whether the row has a rate integrated over the mass-weighted `mode`. `turn` is the
/// mass-weighted gradient of the angle of the internal rotation.
fn is_integrated(row: &RateRecord, mode: &[f64], turn: Option<&[f64]>) -> bool {
    let rotation = (row.internal_rotation.as_ref())
        .filter(|turn| turn.refusal.is_none() && turn.integrated.ln_kappa.is_some());
    if let (Some(_), Some(turn)) = (rotation, turn) {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        if dot(mode, turn).powi(2) > TREATED * dot(turn, turn) * dot(mode, mode) {
            return true;
        }
    }
    let bend = (row.bend.as_ref())
        .filter(|bend| bend.refusal.is_none() && bend.integrated.ln_kappa.is_some())
        .and_then(|bend| bend.pair.as_ref());
    // At and above the crossover the integral over the bend is that at the saddle.
    let at_rest = (row.recommended.as_ref())
        .filter(|best| best.formula == Formula::UniformBendIntegrated)
        .and(row.bend_estimate.as_ref())
        .and_then(|bend| bend.pair.as_ref());
    bend.or(at_rest)
        .is_some_and(|pair| pair.holds(mode) > TREATED)
}

/// Look again at the soft modes of the rows with noise. A row with a second falling
/// mode is refused, and [`mark`] marks one whose noise hides the sign.
pub(super) fn check<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    known: &mut Option<Vec<f64>>,
    report: &mut WorkflowReport,
    monitor: &mut impl FnMut(&mut P) -> SurfaceSnapshot,
) {
    let Some(source) = report.hvp else { return };
    let noisy = |row: &RateRecord| {
        let noise = row.stopping_bar.force_noise.filter(|noise| *noise > 0.0)?;
        (!row_is_refused(row.status, row.refusal.is_some())).then_some(noise)
    };
    if !report.results.iter().any(|row| noisy(row).is_some()) {
        return;
    }
    let (modes, mut calls) = counted(pes, monitor, |pes| known_saddle(pes, system, known));
    let Ok(modes) = modes else { return };
    let SaddleModes {
        values, vectors, ..
    } = modes;
    let Some(path) = (0..values.len()).min_by(|&i, &j| values[i].total_cmp(&values[j])) else {
        return;
    };
    let turn = (config.internal_rotation.as_ref())
        .and_then(|turn| angle_slope(turn, system.x_ts))
        .map(|slope| {
            let weighted = slope.iter().zip(system.masses);
            weighted
                .map(|(s, mass)| s / mass.sqrt())
                .collect::<Vec<_>>()
        });
    let asked = asked_step(&config.pes);
    // The forces beside the saddle are the same for every row.
    let mut looks: Vec<Option<Result<Seen, String>>> = vec![None; values.len()];
    for row in &mut report.results {
        let Some(noise) = noisy(row) else { continue };
        let Some(product) = product_error(row, source, noise) else {
            continue;
        };
        let started = Instant::now();
        let mut worst: Option<(Sign, String)> = None;
        for k in (0..values.len()).filter(|&k| k != path) {
            let along: Vec<f64> = (vectors[k].iter().zip(system.masses))
                .map(|(v, mass)| v / mass.sqrt())
                .collect();
            let length = along.iter().map(|v| v * v).sum::<f64>().sqrt();
            let own = values[k] / length.powi(2);
            if own >= SOFT * product || is_integrated(row, &vectors[k], turn.as_deref()) {
                continue;
            }
            let look = looks[k].get_or_insert_with(|| {
                let along: Vec<f64> = along.iter().map(|v| v / length).collect();
                let (seen, more) = counted(pes, monitor, |pes| look(pes, system.x_ts, &along));
                calls.forces += more.forces;
                seen.map_err(|error| error.to_string())
            });
            let (sign, text) = judged(look, noise, own, product, asked);
            if sign != Sign::Rises
                && worst
                    .as_ref()
                    .is_none_or(|(before, _)| rank(sign) > rank(*before))
            {
                worst = Some((sign, text));
            }
        }
        row.evaluations.forces += std::mem::take(&mut calls.forces);
        row.evaluations.hvps += std::mem::take(&mut calls.hvps);
        match worst {
            Some((Sign::Falls, text)) => {
                let seconds = row.wall_seconds;
                *row = refused(row.temperature_k, SiError::runtime(text), started);
                row.wall_seconds += seconds;
                report.orbit_file = None;
                continue;
            }
            Some((_, text)) => row.hidden_mode = Some(text),
            None => {}
        }
        row.wall_seconds += started.elapsed().as_secs_f64();
    }
}

fn rank(sign: Sign) -> u8 {
    match sign {
        Sign::Rises => 0,
        Sign::Below => 1,
        Sign::Unknown => 2,
        Sign::Falls => 3,
    }
}

/// The sign of a mode, and what a row says of it.
fn judged(
    look: &Result<Seen, String>,
    noise: f64,
    own: f64,
    product: f64,
    asked: Option<f64>,
) -> (Sign, String) {
    let seen = match look {
        Ok(seen) => *seen,
        Err(error) => {
            let text = format!(
                "the noise of the forces hides whether a mode across the path rises or falls at \
                 the saddle, and the forces for a second look at it failed: {error}"
            );
            return (Sign::Unknown, text);
        }
    };
    let error = seen.error(noise, own, product);
    let sign = seen.sign(error, asked.map_or(0.0, |_| product));
    let size = format!(
        "{:.1e} +- {error:.1e} hartree/bohr^2 with displacements of {STEP} to {} bohr",
        seen.curvature,
        4.0 * STEP
    );
    let text = match sign {
        Sign::Falls => format!(
            "a second mode falls at the saddle, so it is no saddle of a single path: its \
             curvature is {size}. The noise of the forces hides that from the Hessian-vector \
             products of this row, whose error is {product:.1e}"
        ),
        Sign::Unknown => format!(
            "the noise of the forces hides whether a mode across the path rises or falls at the \
             saddle: its curvature is {size}. Forces with less noise can show it"
        ),
        Sign::Below => format!(
            "a mode across the path is softer than the Hessian-vector products can show: its \
             curvature is {size}, and the noise of the forces gives a product with hvp_step_bohr \
             = {:e} an error of {product:.1e}. A longer step has a smaller one",
            asked.unwrap_or_default()
        ),
        Sign::Rises => String::new(),
    };
    (sign, text)
}

/// A rate with a mode whose sign is not known is not `ok`. This comes after every
/// step that settles the status of a row.
pub(super) fn mark(rows: &mut [RateRecord]) {
    for row in rows {
        let Some(text) = row.hidden_mode.take() else {
            continue;
        };
        if row_is_refused(row.status, row.refusal.is_some()) {
            continue;
        }
        if ["ok", NOISE_LIMITED].contains(&row.status) {
            row.status = UNCERTAIN;
        }
        let text = format!("this rate is uncertain: {text}");
        row.warning = Some(match row.warning.take() {
            Some(other) => format!("{text}. {other}"),
            None => text,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::super::crossover::tests::row;
    use super::super::{execute, RotationSummary, WorkflowCommand};
    use super::*;
    use crate::bend::Pair;
    use crate::cbe::AMU;
    use crate::PesDeriv;

    /// Largest error of a force component in hartree/bohr, and its root mean square.
    const LARGEST: f64 = 2.0e-7;
    const NOISE: f64 = LARGEST * 0.577;
    /// Curvature that this noise hides from the products with a step of 5e-3 bohr.
    const HIDDEN: f64 = 6.0e-5;

    /// A barrier along x, a stiff mode along y and one along z with the slope `soft`.
    struct Soft<F> {
        soft: F,
        seed: u64,
        calls: u64,
    }

    impl<F: Fn(f64) -> f64> Soft<F> {
        fn new(soft: F, seed: u64) -> Self {
            Self {
                soft,
                seed,
                calls: 0,
            }
        }
    }

    impl<F: Fn(f64) -> f64> Pes for Soft<F> {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            self.calls += 1;
            let bits = xs[2].to_bits() ^ self.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let noise = LARGEST * ((bits >> 32) as f64 / f64::from(u32::MAX) * 2.0 - 1.0);
            PesDeriv {
                energy: vec![0.0],
                gradient: Some(vec![-0.1 * xs[0], 0.2 * xs[1], (self.soft)(xs[2]) + noise]),
                hessian: None,
            }
        }
    }

    fn sign_of(soft: impl Fn(f64) -> f64, own: f64, seed: u64) -> Sign {
        let look = look(&mut Soft::new(soft, seed), &[0.0; 3], &[0.0, 0.0, 1.0]);
        let look = look.map_err(|error| error.to_string());
        let product = NOISE * product_noise(4) / 5.0e-3;
        judged(&look, NOISE, own, product, None).0
    }

    /// The fourth order of the potential turns the sign of a difference over 0.02 bohr.
    #[test]
    fn a_long_step_does_not_give_a_soft_mode_the_wrong_sign() {
        for (curvature, sign) in [(-HIDDEN, Sign::Falls), (HIDDEN, Sign::Rises)] {
            let quartic = -0.1 * curvature.signum();
            let slope = |q: f64| curvature * q + 4.0 * quartic * q.powi(3);
            assert!(slope(STEP) * curvature < 0.0);
            for seed in 0..200 {
                assert_eq!(sign_of(slope, curvature, seed), sign, "{curvature} {seed}");
            }
        }
    }

    /// Steps that are too long for the potential leave the sign open.
    #[test]
    fn a_mode_with_a_narrow_top_or_well_keeps_its_sign_or_has_none() {
        for curvature in [-HIDDEN, HIDDEN] {
            let wrong = if curvature < 0.0 {
                Sign::Rises
            } else {
                Sign::Falls
            };
            for width in [0.01, 0.02, 0.03, 0.05, 0.1] {
                let wave = |q: f64| curvature * width * (q / width).sin();
                // A Gaussian on a parabola of the other sign.
                let bump = |q: f64| {
                    let part = 6.0 * curvature * (-0.5 * (q / width).powi(2)).exp();
                    (part - 5.0 * curvature) * q
                };
                for seed in 0..200 {
                    let signs = [
                        sign_of(wave, curvature, seed),
                        sign_of(bump, curvature, seed),
                    ];
                    assert!(
                        !signs.contains(&wrong),
                        "{curvature} {width} {seed}: {signs:?}"
                    );
                }
            }
        }
    }

    fn config(step: &str) -> WorkflowConfig {
        toml::from_str(&format!(
            "temperatures = [60.0]\n[system]\nname = \"soft\"\n[pes]\nkind = \"rgpot\"\n\
             engine = \"none\"\nconfig = \"none\"\n{step}"
        ))
        .expect("config")
    }

    /// Two rows after the check on a surface with this curvature along z, and its calls.
    fn checked(
        curvature: f64,
        own_step: Option<f64>,
        noise: Option<f64>,
        change: impl Fn(&mut RateRecord),
    ) -> (Vec<RateRecord>, u64) {
        let proton = "temperatures = [150.0]\n[system]\nname = \"p\"\n[pes]\nkind = \"proton\"\n";
        let proton: WorkflowConfig = toml::from_str(proton).expect("config");
        let mut report = execute(&proton, WorkflowCommand::Rate).expect("report");
        let mut row = row(7.0, 7.0);
        row.bend = None;
        row.evaluations = Default::default();
        row.stopping_bar.force_noise = noise;
        change(&mut row);
        report.results = vec![row.clone(), row];
        report.hvp = Some(HvpSource::new(HvpMethod::FourCall, own_step).expect("source"));
        let masses = [AMU; 3];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[0.0; 3],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut hessian = vec![0.0; 9];
        for (i, value) in [-0.1, 0.2, curvature].into_iter().enumerate() {
            hessian[4 * i] = value / AMU;
        }
        let step = own_step.map_or(String::new(), |step| format!("hvp_step_bohr = {step}\n"));
        let mut pes = Soft::new(|q| curvature * q, 3);
        check(
            &config(&step),
            &mut pes,
            &system,
            &mut Some(hessian),
            &mut report,
            &mut |_| SurfaceSnapshot::default(),
        );
        mark(&mut report.results);
        (report.results, pes.calls)
    }

    #[test]
    fn a_second_falling_mode_refuses_the_rows_and_a_hidden_one_marks_them() {
        let (rows, calls) = checked(-HIDDEN, None, Some(NOISE), |_| {});
        assert_eq!(calls, 6);
        for row in &rows {
            let refusal = row.refusal.as_ref().expect("a refusal");
            assert!(
                refusal.reason.contains("a second mode falls"),
                "{refusal:?}"
            );
            assert_eq!(row.ln_kappa, None);
        }

        let (rows, calls) = checked(1.0e-6, None, Some(NOISE), |_| {});
        assert_eq!(calls, 6);
        for row in &rows {
            assert_eq!((row.status, row.ln_kappa), (UNCERTAIN, Some(7.0)));
            let warning = row.warning.as_ref().expect("a warning");
            assert!(warning.contains("rises or falls"), "{warning}");
        }
        assert_eq!(rows[0].evaluations.forces, 6);
        assert_eq!(rows[1].evaluations.forces, 0);
        let (rows, _) = checked(1.0e-6, None, Some(NOISE), |row| {
            row.status = "bend-unfinished"
        });
        assert_eq!(rows[0].status, "bend-unfinished");
        assert!(rows[0].warning.is_some());

        let (rows, calls) = checked(HIDDEN, None, Some(NOISE), |_| {});
        assert_eq!((rows[0].status, calls), ("ok", 6));
        // Stiffer than any noise can hide.
        let (rows, calls) = checked(2.0e-4, None, Some(NOISE), |_| {});
        assert_eq!((rows[0].status, calls), ("ok", 0));
    }

    #[test]
    fn a_step_that_the_user_set_has_to_show_the_mode() {
        let short = 2.0e-4;
        let least = NOISE * product_noise(4) / short;
        for (share, status) in [(0.5, UNCERTAIN), (1.5, "ok")] {
            let (rows, _) = checked(share * least, Some(short), Some(NOISE), |_| {});
            assert_eq!(rows[0].status, status, "{share}");
        }
        // The same step where the run took it itself.
        let own = |row: &mut RateRecord| row.evaluations.hvp_step_bohr = Some(short);
        let (rows, calls) = checked(0.5 * least, None, Some(NOISE), own);
        assert_eq!((rows[0].status, calls), ("ok", 6));
    }

    #[test]
    fn rows_without_noise_ask_for_nothing() {
        for noise in [None, Some(0.0)] {
            for curvature in [-HIDDEN, 1.0e-6, HIDDEN] {
                let (rows, calls) = checked(curvature, None, noise, |_| {});
                assert_eq!((rows[0].status, calls), ("ok", 0));
                assert_eq!(rows[0].evaluations.forces, 0);
                assert_eq!(rows[0].warning, None);
            }
        }
    }

    #[test]
    fn a_mode_under_an_integral_is_not_looked_at() {
        let bend = |integrated: Option<f64>, atom_axes: [usize; 2]| {
            move |row: &mut RateRecord| {
                let mut bend = super::super::BendSummary::default();
                bend.integrated.ln_kappa = integrated;
                bend.pair = Some(Pair::along(3, atom_axes));
                row.bend = Some(bend);
            }
        };
        let (rows, calls) = checked(-HIDDEN, None, Some(NOISE), bend(Some(7.0), [1, 2]));
        assert_eq!((rows[0].status, calls), ("ok", 0));
        // Another pair, and an integral that was not finished.
        for change in [bend(Some(7.0), [0, 1]), bend(None, [1, 2])] {
            let (rows, _) = checked(-HIDDEN, None, Some(NOISE), change);
            assert!(rows[0].refusal.is_some());
        }

        let mut turned = row(7.0, 7.0);
        turned.bend = None;
        let (mode, turn) = ([0.0, 0.0, 1.0], [0.0, 0.3, 0.4]);
        assert!(!is_integrated(&turned, &mode, Some(&turn)));
        let mut rotation = RotationSummary::default();
        rotation.integrated.ln_kappa = Some(7.0);
        turned.internal_rotation = Some(rotation.clone());
        assert!(is_integrated(&turned, &mode, Some(&turn)));
        assert!(!is_integrated(&turned, &[0.0, 1.0, 0.0], Some(&turn)));
        rotation.refusal = Some("no end".to_string());
        turned.internal_rotation = Some(rotation);
        assert!(!is_integrated(&turned, &mode, Some(&turn)));
    }
}
