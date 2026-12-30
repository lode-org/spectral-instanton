//! The first-order anharmonic correction beside `ln κ`.
//!
//! The sum of the path is taken while its orbit is at hand, and the sums of
//! the reactants once every row is known. `ln_kappa` and `recommended` stay as
//! they are: no measure is known that tells where the first order is enough.

use serde::{Deserialize, Serialize};

use super::rate_constant::{relaxed_reactants, Fragments, RateConstantConfig, ReactantConfig};
use super::{
    crossover, effective_temperature, optional, Formula, Geometry, PesConfig, RateRecord,
    WorkflowCommand, WorkflowConfig, WorkflowReport,
};
use crate::anharmonic::{
    coupling_sum, coupling_with_temperature, generators, noise_bar, path_sum, path_sum_with,
    Generator, Held, Path, PathSettings, PathSum, NOISE_DRAWS,
};
use crate::path_derivatives::PathDerivatives;
use crate::cbe::saddle_modes;
use crate::cold::cold_ln_kappa_with_orbit;
use crate::held::{FreeCoordinates, FreeSurface};
use crate::interpolated::interpolated_with_orbit;
use crate::orbit_hessians::Missed;
use crate::orbit_energy::{Sample, Table, Terms, Top, COLDEST, LEAST_ORBITS, ORBITS, TOPS};
use crate::rotation::Turn;
use crate::step_error::Orbit;
use crate::{CertifyOptions, ColdOptions, ColdSystem, Pes, SiError, KB_DEFAULT};

/// Largest size of the correction, of the part of one soft mode in it and of
/// the push along the path with which `ln_kappa` is still given. It limits the
/// size and does not tell whether the first order is enough: on two models with an
/// exact rate all seven rows are below it, and four miss the exact rate by more
/// than `next_order`.
const LARGEST_PART: f64 = 0.5;
/// Largest numerical error with which `ln_kappa` is still given.
const LARGEST_NUMERICAL: f64 = 0.1;
/// Temperature over the crossover temperature below which the correction is not
/// reliable. It was chosen after seeing 69 exact rates of fourteen models, of which
/// eight lie above it.
const COLDEST_RATIO: f64 = 0.6;
/// Accepted change of the sum at the barrier top. The poles multiply it.
const SADDLE_SETTLED: f64 = 2e-4;
/// For a first order of which only the bar of a rate is made. What the finest ring still
/// changes it by is added to its size.
const OF_THE_BAR: PathSettings = PathSettings {
    settled: 5e-3,
    at_finest: Some(0.1),
    ..PathSettings::USUAL
};
/// Displacement in bohr off the line of a linear run that is still rounding.
const OFF_LINE: f64 = 1e-6;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnharmonicConfig {
    /// Default: the reactants of `[rate_constant]`.
    pub reactants: Option<Vec<ReactantConfig>>,
    /// Closest approach of two reactants, 20 Å by default.
    pub separation_angstrom: Option<f64>,
}

/// The first-order correction of one row.
///
/// `ln_kappa` is `formula_ln_kappa + integrated_mode + correction`, and each
/// term counts once.
#[derive(Clone, Debug, Default, Serialize)]
pub struct AnharmonicSummary {
    /// First-order change of `ln κ` by every mode that `integrated_mode` does
    /// not hold, less that of the reactants.
    pub correction: Option<f64>,
    pub bar: AnharmonicBar,
    /// The formula that is corrected, and its `ln κ`. It is the rate before the
    /// integral over a soft mode, also where `recommended` holds that integral.
    pub formula: Option<&'static str>,
    pub formula_ln_kappa: Option<f64>,
    /// The mode that is integrated and not expanded, and the change of `ln κ`
    /// by its integral. Zero where `formula` is that integral. At and above the
    /// crossover it is the bend at the saddle.
    pub integrates: Option<&'static str>,
    pub integrated_mode: Option<f64>,
    /// `Γ` of the orbit with all of its modes, or without the integrated one
    /// where the orbit is unstable against it. Next to the crossover and above
    /// it, the mean over the energy of the orbits, at a fixed energy.
    pub path: Option<f64>,
    /// The first order of what is integrated. It is not in `correction`. The
    /// integral at the saddle is classical in the bend and leaves out how the
    /// bend changes along the path, so both of these stay in `correction`.
    pub path_of_integrated_mode: Option<f64>,
    /// What the barrier top adds to `κ` to first order beyond the orbits below
    /// it. Absent far below the crossover.
    pub saddle: Option<f64>,
    pub reactants: Vec<ReactantTerm>,
    /// The part of `correction` next to the crossover that is no anharmonicity:
    /// what the integral over the energy of the orbits gives without its first
    /// order, less the formula, which continues the shape of the orbits.
    pub crossover_shape: Option<f64>,
    /// Largest part of the path that comes from one soft mode. The integrated
    /// one is not looked at, nor motion along the path. Next to the crossover
    /// this and `zero_point_push` are those of the nearest orbit.
    pub largest_mode: Option<f64>,
    /// The corrected value. Absent where a size is above its limit.
    pub ln_kappa: Option<f64>,
    /// Numerical bar of `ln_kappa`. The error of the theory is in `bar`.
    pub ln_kappa_bar: Option<f64>,
    /// Which size is above its limit, or that the row is too cold for the first
    /// order. Its absence does not mean that the first order is enough.
    pub warning: Option<String>,
    /// Beads of the finest full ring.
    pub beads: Option<usize>,
    pub evaluations: AnharmonicCalls,
    /// Why there is no correction.
    pub refusal: Option<String>,
    #[serde(skip)]
    parts: Parts,
    /// `β/β_c` of the row. [`finish`] takes `parts`, and the warning comes after it.
    #[serde(skip)]
    ratio: Option<f64>,
}

/// Sums of which those of the reactants are not taken off.
#[derive(Clone, Debug, Default)]
struct Parts {
    orbit: Option<PathSum>,
    /// The sum without the integrated mode, where `orbit` has every mode.
    without_mode: Option<PathSum>,
    /// `β/β_c` of a row that needs the orbits of [`Crossing`].
    near: Option<f64>,
    crossing: Option<Through>,
    /// Numerical error of `path_of_integrated_mode` at the saddle.
    of_mode_bar: f64,
}

impl Parts {
    fn is_empty(&self) -> bool {
        self.orbit.is_none() && self.crossing.is_none()
    }
}

/// One row of the integral over the energy of the orbits.
#[derive(Clone, Debug)]
struct Through {
    terms: Terms,
    /// The same with one orbit left out, or without the energies below the
    /// coldest one.
    others: Vec<Terms>,
    /// The same with each draw of the noise. `None` where that leaves no rate.
    noisy: [Option<Terms>; NOISE_DRAWS],
    /// The same with the shorter difference step alone.
    shorter: Option<Terms>,
    /// Numerical bar of the orbits.
    bar: f64,
}

/// `ln κ` of a [`Through`] with `Γ` of the reactants taken off.
struct Corrected {
    with: f64,
    /// With `g` to first order only.
    linear: f64,
    without: f64,
    /// Errors of `with` by the choice of the orbits, the noise and the step.
    orbits: f64,
    noise: f64,
    step: f64,
}

impl Through {
    fn corrected(&self, apart: f64) -> Result<Corrected, SiError> {
        let [with, linear, without] = self.terms.ln_kappa(apart)?;
        let change = (self.others.iter()).map(|other| {
            (other.ln_kappa(apart)).map_or(f64::INFINITY, |[other, ..]| (other - with).abs())
        });
        let from_here = |moved: Option<Terms>| {
            (moved.and_then(|moved| moved.ln_kappa(apart).ok()))
                .map_or(f64::INFINITY, |[moved, ..]| moved - with)
        };
        Ok(Corrected {
            with,
            linear,
            without,
            orbits: self.bar + change.fold(0.0, f64::max),
            noise: noise_bar(&self.noisy.map(from_here)),
            step: from_here(self.shorter).abs(),
        })
    }
}

/// Estimates, not bounds.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct AnharmonicBar {
    /// Numerical error of `correction`: `beads`, `step`, `noise` and `orbits`, and
    /// at the saddle that of `path_of_integrated_mode`.
    pub numerical: Option<f64>,
    /// Change at the last doubling of the beads.
    pub beads: Option<f64>,
    /// Change under a doubling of the difference step of the third and fourth
    /// derivatives. Zero where the surface gives them itself.
    pub step: Option<f64>,
    /// What noise in the forces leaves open through the products from which the
    /// third and fourth derivatives are taken. Zero where the surface gives those
    /// itself.
    pub noise: Option<f64>,
    /// The size of the last order that is kept, as the estimate of what the
    /// left ones add: `correction`, or `largest_mode`, `resummation` or
    /// `zero_point_push` where that is larger. On a curved path it also has what
    /// `resonance.curvature` says the orbit can miss.
    pub next_order: Option<f64>,
    /// Next to the crossover, the bar of the orbits and the largest change when
    /// one is left out of the integral over the energy, or the energies past
    /// the coldest one.
    pub orbits: Option<f64>,
    /// Next to the crossover, what `e^g` differs from `1 + g` in that integral.
    pub resummation: Option<f64>,
    /// How much of `Γ` is the push of the zero-point energy across the path along
    /// it. The first order takes this force once and at the harmonic path, so a
    /// large part means that the path is another one. Next to the crossover it is
    /// what is left at a fixed energy. Absent for a turn.
    pub zero_point_push: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReactantTerm {
    pub name: String,
    pub value: f64,
}

/// Surface calls, which the `evaluations` of the row leave out. The first row
/// next to the crossover counts the orbits that all such rows share.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct AnharmonicCalls {
    pub forces: u64,
    pub hvps: u64,
}

impl AnharmonicSummary {
    fn numerical(&self) -> f64 {
        let bar = &self.bar;
        [bar.beads, bar.step, bar.noise, bar.orbits]
            .into_iter()
            .flatten()
            .sum()
    }

    pub(super) fn refused(reason: impl Into<String>) -> Self {
        Self {
            refusal: Some(reason.into()),
            ..Self::default()
        }
    }

    fn add(&mut self, sum: &PathSum) {
        self.add_bars(sum);
        self.count(sum);
    }

    fn add_bars(&mut self, sum: &PathSum) {
        let more = |slot: &mut Option<f64>, value: f64| *slot = Some(slot.unwrap_or(0.0) + value);
        more(&mut self.bar.beads, sum.beads_bar);
        more(&mut self.bar.step, sum.step.abs());
        more(&mut self.bar.noise, noise_bar(&sum.noise));
    }

    fn count(&mut self, sum: &PathSum) {
        self.evaluations.forces += sum.forces;
        self.evaluations.hvps += sum.hvps;
        self.beads = self.beads.max(Some(sum.beads));
    }
}

pub(super) fn validate(
    config: &WorkflowConfig,
    geometry: Option<&Geometry>,
) -> Result<(), SiError> {
    let Some(settings) = &config.anharmonic else {
        return Ok(());
    };
    let geometry =
        match (&config.pes, geometry) {
            (PesConfig::Eckart { .. }, _) => {
                return if settings.reactants.is_some() {
                    Err(SiError::value(
                    "anharmonic.reactants: the reactant of the Eckart barrier is a free particle",
                ))
                } else {
                    Ok(())
                }
            }
            (PesConfig::Proton, _) | (_, None) => {
                return Err(SiError::value(
                    "anharmonic needs the reactants of a molecule with a system.geometry",
                ))
            }
            (PesConfig::Gpridge { .. }, _) => return Err(SiError::value(
                "anharmonic is not available with gpridge: its curvature is fitted near the orbit \
                 and not at the reactants",
            )),
            (_, Some(geometry)) => geometry,
        };
    let reactants = reactant_settings(config).ok_or_else(|| {
        SiError::value(
            "anharmonic needs the reactants: the correction is that of the path less theirs. Give \
             [[anharmonic.reactants]] or a [rate_constant]",
        )
    })?;
    reactants.check_reactants(geometry)?;
    if geometry.has_fixed() {
        line_axis(geometry)?;
    } else if !config.system.molecule {
        return Err(SiError::value(
            "anharmonic needs a free molecule: set system.molecule = true",
        ));
    }
    Ok(())
}

/// The one axis along which the atoms move, when the others are fixed.
fn line_axis(geometry: &Geometry) -> Result<usize, SiError> {
    let open = FreeCoordinates::open_axes(&geometry.fixed);
    let fixed = |axis: usize| {
        geometry
            .fixed
            .iter()
            .skip(axis)
            .step_by(3)
            .all(|fixed| *fixed)
    };
    (0..3)
        .find(|&axis| open[axis] && fixed((axis + 1) % 3) && fixed((axis + 2) % 3))
        .ok_or_else(|| {
            SiError::value(
                "anharmonic needs a free molecule, or atoms that move along one axis with both \
                 other coordinates of every atom fixed",
            )
        })
}

fn reactant_settings(config: &WorkflowConfig) -> Option<RateConstantConfig> {
    let settings = config.anharmonic.as_ref()?;
    match (&settings.reactants, &config.rate_constant) {
        (Some(reactants), _) => Some(RateConstantConfig {
            saddle_symmetry_number: None,
            saddle_electronic_degeneracy: None,
            separation_angstrom: settings.separation_angstrom,
            reactants: reactants.clone(),
        }),
        (None, Some(constants)) => Some(RateConstantConfig {
            separation_angstrom: settings
                .separation_angstrom
                .or(constants.separation_angstrom),
            ..constants.clone()
        }),
        (None, None) => None,
    }
}

/// The sum of the path of one row. The reactants follow in [`attach`].
pub(super) fn of_path<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    row: &RateRecord,
    orbit: Option<&Orbit>,
) -> Option<AnharmonicSummary> {
    config.anharmonic.as_ref()?;
    let bend = (row.bend.as_ref()).is_some_and(|bend| bend.integrated.ln_kappa.is_some());
    let turn = (row.internal_rotation.as_ref())
        .is_some_and(|turn| turn.integrated.ln_kappa.is_some())
        .then_some(config.internal_rotation.as_ref())
        .flatten();
    let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
    let mut sum = || -> Result<AnharmonicSummary, SiError> {
        let angle = turn
            .map(|turn| Turn::new(turn, pes, system, beta))
            .transpose()?;
        let rigid = Rigid::of(pes, system)?;
        let mut summary = AnharmonicSummary {
            ratio: Some(beta / rigid.beta_c),
            ..AnharmonicSummary::default()
        };
        let held = match (&angle, bend) {
            (Some(angle), _) => Some(Held::Turn(angle)),
            (None, true) => Some(Held::Bend),
            (None, false) => None,
        };
        let ratio = beta / rigid.beta_c;
        let near = ratio <= COLDEST;
        if orbit.is_none() && !near {
            return Err(SiError::runtime(
                "there is no orbit at this temperature about which to expand",
            ));
        }
        let mut add = |held| -> Result<Option<PathSum>, SiError> {
            let Some(orbit) = orbit else {
                return Ok(None);
            };
            let sum = rigid.sum(pes, system, beta, &Path::Orbit { orbit, held })?;
            summary.count(&sum);
            Ok(Some(sum))
        };
        let rest = held.map(&mut add).transpose()?.flatten();
        // The orbit of an integrated row can be unstable against that mode.
        let gaussian = row.formula == Some(super::RateFormula::Gaussian);
        let whole = if (rest.is_none() && !near) || (rest.is_some() && gaussian) {
            add(Held::Nothing)?
        } else {
            None
        };
        summary.path_of_integrated_mode =
            (whole.zip(rest)).map(|(whole, rest)| whole.gamma - rest.gamma);
        let own = rest.or(whole);
        if near {
            // The sums above are here for their difference only.
            summary.parts.near = Some(ratio);
        } else {
            summary.parts.orbit = whole.or(rest);
            summary.parts.without_mode = whole.and(rest);
        }
        summary.largest_mode = own.map(|sum| sum.largest_mode);
        summary.bar.zero_point_push = own.and_then(|sum| sum.push);
        summary.integrates = match held {
            Some(Held::Turn(_)) => Some("internal-rotation"),
            Some(Held::Bend) => Some("bend"),
            _ => None,
        };
        Ok(summary)
    };
    Some(match sum() {
        Ok(summary) => summary,
        Err(error) => AnharmonicSummary::refused(format!("the path: {error}")),
    })
}

/// What every sum of one system shares.
pub(super) struct Rigid {
    motions: Vec<Generator>,
    stiffest: f64,
    beta_c: f64,
}

impl Rigid {
    pub(super) fn of<P: Pes>(pes: &mut P, system: &ColdSystem<'_>) -> Result<Self, SiError> {
        let motion = crate::cold::system_motion(system)?;
        let modes = saddle_modes(pes, system.x_ts, system.masses, motion)?.values;
        let lowest = modes.iter().copied().fold(f64::INFINITY, f64::min);
        Ok(Self {
            motions: generators(system.x_ts, system.masses, motion)?,
            stiffest: (modes.iter())
                .fold(0.0_f64, |most, value| most.max(value.abs()))
                .sqrt(),
            beta_c: 2.0 * std::f64::consts::PI / (-lowest).max(0.0).sqrt(),
        })
    }

    /// [`coupling_sum`] of an orbit. `None` where nothing lies across the path.
    pub(super) fn coupling<'m, P: Pes>(
        &'m self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        orbit: &'m Orbit,
    ) -> Result<Option<(PathSum, PathDerivatives<'m>)>, SiError> {
        if system.masses.len() <= self.motions.len() + 1 {
            return Ok(None);
        }
        let (stiffest, motions) = (self.stiffest, &self.motions);
        coupling_sum(pes, system, beta, stiffest, motions, orbit, &OF_THE_BAR).map(Some)
    }

    /// [`coupling_with_temperature`] of the values of [`Rigid::coupling`].
    pub(super) fn coupling_with_temperature<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        orbit: &Orbit,
        (sum, along): (&PathSum, &mut PathDerivatives<'_>),
    ) -> Result<f64, SiError> {
        coupling_with_temperature(pes, system, beta, &self.motions, orbit, sum, along)
    }

    /// The whole first order of an orbit, as well as the bar of a rate needs it.
    pub(super) fn whole<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        orbit: &Orbit,
    ) -> Result<PathSum, SiError> {
        let path = Path::Orbit {
            orbit,
            held: Held::Nothing,
        };
        let (stiffest, motions) = (self.stiffest, &self.motions);
        path_sum(pes, system, beta, stiffest, motions, &path, &OF_THE_BAR)
    }

    /// What the rate through the crossover to first order has more than `plain`, with
    /// its numerical error. The sum about one orbit alone grows without limit towards
    /// the crossover. `None` where that is far. The rows share `crossing`.
    pub(super) fn beyond_plain<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        plain: f64,
        options: &impl Fn() -> ColdOptions<'static>,
        crossing: &mut Option<Result<Crossing, SiError>>,
    ) -> Option<(f64, f64)> {
        let ratio = beta / self.beta_c;
        if ratio > COLDEST || Top::needs_own(ratio) {
            return None;
        }
        let crossing = crossing.get_or_insert_with(|| {
            let root = system.masses.iter().map(|m| m.sqrt()).collect();
            let mut at_top = PathDerivatives::at_rest(system.x_ts, root, &self.motions);
            Crossing::new(self, pes, system, options, &mut at_top)
        });
        let crossing = crossing.as_ref().ok()?;
        let rate = crossing.through(ratio, None).ok()?.corrected(0.0).ok()?;
        let error = crossing.beads_bar() + rate.orbits + rate.noise + rate.step;
        error.is_finite().then_some((rate.with - plain, error))
    }

    fn sum<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        path: &Path<'_>,
    ) -> Result<PathSum, SiError> {
        path_sum(
            pes,
            system,
            beta,
            self.stiffest,
            &self.motions,
            path,
            &PathSettings::default(),
        )
    }
}

/// The orbits and barrier tops that every row next to the crossover shares.
pub(super) struct Crossing {
    top: Top,
    whole: Table,
    fewer: Vec<Table>,
    /// The tables with each draw of the noise in every orbit and barrier top.
    noisy: [Option<(Top, Table)>; NOISE_DRAWS],
    /// The table with the shorter difference step alone in all of them.
    shorter: Option<(Top, Table)>,
    /// `β/β_c` of an orbit with its sum.
    orbits: Vec<(f64, PathSum)>,
    tops: Vec<PathSum>,
    /// Largest numerical bar of `ln κ` of an orbit.
    bar: f64,
}

impl Crossing {
    fn new<P: Pes>(
        rigid: &Rigid,
        pes: &mut P,
        system: &ColdSystem<'_>,
        options: &impl Fn() -> ColdOptions<'static>,
        at_top: &mut PathDerivatives<'_>,
    ) -> Result<Self, SiError> {
        let mut tops = Vec::with_capacity(TOPS.len());
        for ratio in TOPS {
            tops.push(rigid.top(pes, system, ratio, at_top)?);
        }
        let gammas: Vec<f64> = tops.iter().map(|sum| sum.gamma).collect();
        let top = Top::new(&gammas)?;
        let mut samples = Vec::with_capacity(ORBITS.len());
        let mut orbits = Vec::with_capacity(ORBITS.len());
        let mut refused = Vec::new();
        let mut bar = 0.0_f64;
        for ratio in ORBITS {
            match rigid.sample(pes, system, ratio, options) {
                Ok((sample, sum, own)) => {
                    bar = bar.max(own);
                    samples.push(sample);
                    orbits.push((ratio, sum));
                }
                Err(error) => refused.push(format!("{error} at β/β_c = {ratio}")),
            }
        }
        if samples.len() < LEAST_ORBITS {
            return Err(SiError::runtime(format!(
                "only {} of {} orbits below the crossover were found: {}",
                samples.len(),
                ORBITS.len(),
                refused.join("; ")
            )));
        }
        let fewer = (0..samples.len())
            .map(|skip| {
                let mut rest = samples.clone();
                rest.remove(skip);
                Table::new(&rest, &top)
            })
            .collect::<Result<_, _>>()?;
        let moved = |change: &dyn Fn(&PathSum) -> f64| {
            let gammas: Vec<f64> = tops.iter().map(|sum| sum.gamma + change(sum)).collect();
            let mut samples = samples.clone();
            for (sample, (_, sum)) in samples.iter_mut().zip(&orbits) {
                sample.gamma += change(sum);
            }
            let top = Top::new(&gammas).ok()?;
            let table = Table::new(&samples, &top).ok()?;
            Some((top, table))
        };
        Ok(Self {
            noisy: std::array::from_fn(|draw| moved(&|sum| sum.noise[draw])),
            shorter: moved(&|sum| sum.step),
            whole: Table::new(&samples, &top)?,
            top,
            fewer,
            orbits,
            tops,
            bar,
        })
    }

    fn beads_bar(&self) -> f64 {
        (self.orbits.iter()).fold(0.0, |most, (_, sum)| most.max(sum.beads_bar))
    }

    /// `own` is the sum of the barrier top at `ratio` where the table needs it.
    fn through(&self, ratio: f64, own: Option<&PathSum>) -> Result<Through, SiError> {
        let moved = |made: &Option<(Top, Table)>, change: &dyn Fn(&PathSum) -> f64| {
            let (top, table) = made.as_ref()?;
            let own = own.map(|sum| sum.gamma + change(sum));
            table.terms(top, ratio, own, false).ok()
        };
        let noisy = std::array::from_fn(|draw| moved(&self.noisy[draw], &|sum| sum.noise[draw]));
        let shorter = moved(&self.shorter, &|sum| sum.step);
        let own = own.map(|sum| sum.gamma);
        let terms = |table: &Table, short| table.terms(&self.top, ratio, own, short);
        let mut others = vec![terms(&self.whole, true)?];
        for table in &self.fewer {
            others.push(terms(table, false)?);
        }
        Ok(Through {
            noisy,
            shorter,
            terms: terms(&self.whole, false)?,
            others,
            bar: self.bar,
        })
    }
}

impl Rigid {
    /// `along` has the derivatives at the barrier top, which every temperature
    /// shares.
    fn top<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        ratio: f64,
        along: &mut PathDerivatives<'_>,
    ) -> Result<PathSum, SiError> {
        let negative = if ratio > 1.0 { 3 } else { 1 };
        let path = Path::Saddle(system.x_ts, negative);
        let settings = PathSettings {
            settled: SADDLE_SETTLED,
            ..PathSettings::default()
        };
        path_sum_with(
            pes,
            system,
            ratio * self.beta_c,
            self.stiffest,
            &self.motions,
            &path,
            &settings,
            along,
        )
    }

    fn sample<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        ratio: f64,
        options: &impl Fn() -> ColdOptions<'static>,
    ) -> Result<(Sample, PathSum, f64), SiError> {
        let beta = ratio * self.beta_c;
        // The Hessians of the determinant are as smooth along the path as the
        // derivatives of the sum.
        let mut between = None;
        let interpolated = interpolated_with_orbit(
            pes,
            system,
            beta,
            options(),
            Missed::Searched,
            None,
            |coeff, k_count, map| {
                between = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        );
        let mut orbit = None;
        let mut solve = |options: ColdOptions<'_>| {
            cold_ln_kappa_with_orbit(pes, system, beta, options, |coeff, k_count, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            })
        };
        let rate = match interpolated {
            Ok(found) => Ok(found.rate),
            Err(_) => solve(options()),
        }
        .or_else(|_| {
            solve(ColdOptions {
                certify: CertifyOptions {
                    strict: true,
                    jacobi_flow: false,
                },
                ..options()
            })
        })?;
        let orbit = orbit
            .or(between)
            .ok_or_else(|| SiError::runtime("the rate has no orbit"))?;
        let path = Path::Orbit {
            orbit: &orbit,
            held: Held::Nothing,
        };
        let sum = self.sum(pes, system, beta, &path)?;
        let sample = Sample {
            ratio,
            depth: (rate.b_int - rate.action) / ratio,
            ln_kappa: rate.log_kappa,
            gamma: sum.gamma,
        };
        Ok((sample, sum, rate.bar))
    }
}

/// Give the rows next to the crossover the orbits that they share. The surface
/// is the one of the rows, and `failure` tells whether it failed since.
pub(super) fn near_crossover<P: Pes>(
    config: &WorkflowConfig,
    pes: &mut P,
    system: &ColdSystem<'_>,
    options: impl Fn() -> ColdOptions<'static>,
    report: &mut WorkflowReport,
    failure: impl FnOnce(&mut P) -> Option<String>,
) {
    let near = |row: &RateRecord| row.anharmonic.as_ref().and_then(|own| own.parts.near);
    if !report.results.iter().any(|row| near(row).is_some()) {
        return;
    }
    let rigid = Rigid::of(pes, system);
    let mut shared = (rigid.as_ref().map_err(Clone::clone)).and_then(|rigid| {
        let root = system.masses.iter().map(|m| m.sqrt()).collect();
        let mut at_top = PathDerivatives::at_rest(system.x_ts, root, &rigid.motions);
        let crossing = Crossing::new(rigid, pes, system, &options, &mut at_top)?;
        Ok((crossing, rigid, at_top))
    });
    let mut first = true;
    for row in &mut report.results {
        let Some(ratio) = near(row) else { continue };
        let at_rest = crossover::shift_at_rest(row).is_some();
        let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
        let Some(summary) = &mut row.anharmonic else {
            continue;
        };
        let mut give = |summary: &mut AnharmonicSummary| -> Result<(), SiError> {
            let (crossing, rigid, at_top) = shared.as_mut().map_err(|error| error.clone())?;
            let own = Top::needs_own(ratio)
                .then(|| rigid.top(pes, system, beta / rigid.beta_c, at_top))
                .transpose()?;
            let through = crossing.through(ratio, own.as_ref())?;
            let sums = || crossing.orbits.iter().map(|(_, sum)| sum);
            if std::mem::take(&mut first) {
                for sum in sums().chain(&crossing.tops) {
                    summary.count(sum);
                }
            }
            if let Some(own) = &own {
                summary.count(own);
            }
            summary.bar.beads = Some(crossing.beads_bar());
            let nearest = (crossing.orbits.iter())
                .min_by(|a, b| (a.0 - ratio).abs().total_cmp(&(b.0 - ratio).abs()));
            // The integral takes the push to another energy at every energy.
            if let Some(sum) = summary.parts.orbit.as_ref().or(nearest.map(|(_, sum)| sum)) {
                summary.largest_mode = Some(sum.largest_mode);
                summary.bar.zero_point_push = sum.push_at_energy;
            }
            summary.parts.crossing = Some(through);
            if at_rest {
                let (first, bar, [hvps, forces]) =
                    crate::bend::first_order_at_rest(pes, system, beta)?;
                summary.integrates = Some("bend");
                summary.path_of_integrated_mode = Some(first);
                summary.parts.of_mode_bar = bar;
                summary.evaluations.hvps += hvps;
                summary.evaluations.forces += forces;
            }
            Ok(())
        };
        if let Err(error) = give(summary) {
            *summary = AnharmonicSummary::refused(format!("the orbits: {error}"));
        }
    }
    if let Some(reason) = failure(pes) {
        for row in report.results.iter_mut().filter(|row| near(row).is_some()) {
            row.anharmonic = Some(AnharmonicSummary::refused(reason.clone()));
        }
    }
}

/// Take the reactants off every row and correct its rate.
pub(super) fn attach<P: Pes + Send>(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    geometry: &Geometry,
    pes: &mut P,
    report: &mut WorkflowReport,
    failure: impl FnOnce(&mut P) -> Option<String>,
) {
    let Some(settings) = reactant_settings(config) else {
        return;
    };
    let ready = |row: &RateRecord| (row.anharmonic.as_ref()).is_some_and(|a| !a.parts.is_empty());
    if command == WorkflowCommand::Orbit || !report.results.iter().any(ready) {
        return;
    }
    let mut geometry = geometry.clone();
    if matches!(config.pes, PesConfig::Cbe { .. }) {
        // This surface never sees the box of a `.con` file.
        geometry.cell_angstrom = [0.0; 9];
    }
    let mut fragments = relaxed_reactants(&settings, &geometry, pes);
    if let Some(reason) = failure(pes) {
        fragments = Err(SiError::runtime(reason));
    }
    let mut sums: Vec<(f64, Reactants)> = Vec::new();
    for row in report.results.iter_mut().filter(|row| ready(row)) {
        let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
        finish(row, beta, &mut |beta| {
            let known = sums.iter().find(|(at, _)| (at / beta - 1.0).abs() < 1e-9);
            if let Some((_, known)) = known {
                return known.clone();
            }
            let terms = fragments
                .as_ref()
                .map_err(ToString::to_string)
                .and_then(|fragments| {
                    reactant_sums(&settings, &geometry, fragments, pes, beta)
                        .map_err(|error| error.to_string())
                });
            sums.push((beta, terms.clone()));
            terms
        });
    }
}

impl AnharmonicSummary {
    /// Take the corrected value out of a rate that keeps only energies above the
    /// lowest level of the reactants. Returns the size of the correction.
    pub(super) fn leave_out(&mut self) -> Option<f64> {
        let correction = self.correction?;
        self.ln_kappa = None;
        self.ln_kappa_bar = None;
        let cut = "the recommended rate keeps only energies from the lowest level of the reactants \
                   up, and the first order belongs to a rate with the energies below it. So there is \
                   no corrected rate, and the bar of the recommended one contains the size of the \
                   correction";
        self.warning = Some(match self.warning.take() {
            Some(other) => format!("{other}. Also, {cut}"),
            None => cut.to_string(),
        });
        Some(correction.abs())
    }
}

type Reactants = Result<Vec<(String, PathSum)>, String>;

/// Add to every corrected row far below the crossover that its correction is not
/// reliable. No size of the row shows this, so the value stays.
pub(super) fn warn_in_the_cold(results: &mut [RateRecord]) {
    for row in results {
        let Some(own) = &mut row.anharmonic else {
            continue;
        };
        // The uniform rate has this ratio too, but a run can leave that rate out.
        let Some(ratio) = own.ratio.map(|ratio| 1.0 / ratio) else {
            continue;
        };
        if own.correction.is_none() || ratio >= COLDEST_RATIO {
            continue;
        }
        let cold = format!(
            "the correction is not reliable at {ratio:.2} of the crossover temperature. Below \
             {COLDEST_RATIO} of it the first order failed against exact rates of models with a soft \
             bend, by more than its bar, and the bar does not show it"
        );
        own.warning = Some(match own.warning.take() {
            Some(size) => format!("{size}. Also, {cold}"),
            None => cold,
        });
    }
}

fn reactant_sums<P: Pes>(
    settings: &RateConstantConfig,
    geometry: &Geometry,
    fragments: &Fragments,
    pes: &mut P,
    beta: f64,
) -> Result<Vec<(String, PathSum)>, SiError> {
    let mut out = Vec::new();
    for (i, reactant) in settings.reactants.iter().enumerate() {
        let sum = if reactant.atoms.len() == 1 {
            Ok(PathSum::default())
        } else {
            fragments.with_part(i, &reactant.atoms, pes, |mut part, body| {
                let system = |masses, x_ts| ColdSystem {
                    masses,
                    x_ts,
                    e_ts: body.energy,
                    molecule: true,
                    periodic: false,
                };
                let settings = PathSettings::default();
                if !geometry.has_fixed() {
                    let motion = crate::spectral::ExternalMotion::Molecule {
                        linear: body.linear,
                    };
                    let motions = generators(body.x, body.masses, motion)?;
                    let system = system(body.masses, body.x);
                    let path = Path::Rest(body.x);
                    return path_sum(
                        &mut part,
                        &system,
                        beta,
                        body.stiffest,
                        &motions,
                        &path,
                        &settings,
                    );
                }
                let axis = line_axis(geometry)?;
                let off = (body.x.iter().enumerate())
                    .filter(|(at, _)| at % 3 != axis)
                    .map(|(at, x)| (x - body.x[at % 3]).abs())
                    .fold(0.0_f64, f64::max);
                if off > OFF_LINE {
                    return Err(SiError::runtime(
                        "the relaxed geometry does not lie along the axis on which the atoms move",
                    ));
                }
                let fixed: Vec<bool> = (0..body.x.len()).map(|at| at % 3 != axis).collect();
                let free = FreeCoordinates::new(body.x, body.masses, &fixed, [false; 3]);
                let shift = free.masses().iter().map(|mass| mass.sqrt()).collect();
                path_sum(
                    &mut FreeSurface {
                        surface: &mut part,
                        free: &free,
                    },
                    &system(free.masses(), free.start()),
                    beta,
                    body.stiffest,
                    &[Generator::translation(shift)],
                    &Path::Rest(free.start()),
                    &settings,
                )
            })
        };
        let sum = sum.map_err(|error| SiError::runtime(format!("{}: {error}", reactant.name)))?;
        out.push((reactant.name.clone(), sum));
    }
    Ok(out)
}

/// Combine the path of `row` with its reactants and with the formula that the
/// row recommends.
pub(super) fn finish(
    row: &mut RateRecord,
    beta: f64,
    reactants: &mut impl FnMut(f64) -> Reactants,
) {
    let base = Base::of(row);
    let Some(summary) = &mut row.anharmonic else {
        return;
    };
    if summary.parts.is_empty() {
        return;
    }
    let Some(base) = base else {
        summary.refusal = Some("this row has no rate to correct".to_string());
        return;
    };
    let parts = std::mem::take(&mut summary.parts);
    if base.holds_mode && parts.crossing.is_some() {
        summary.refusal = Some(
            "the orbit is unstable against the integrated mode, and the integral over the energy \
             next to the crossover needs stable ones"
                .to_string(),
        );
        return;
    }
    // A mode counts as integrated only where both its integral and the first order
    // of that integral are known.
    let integral = base
        .integral
        .filter(|_| summary.path_of_integrated_mode.is_some());
    if integral.is_none() && !base.holds_mode {
        summary.path_of_integrated_mode = None;
        summary.integrates = None;
    }
    let (integral, integral_bar) = integral.unwrap_or((0.0, Some(0.0)));
    let terms = match reactants(beta) {
        Ok(terms) => terms,
        Err(reason) => {
            summary.refusal = Some(format!("the reactants: {reason}"));
            return;
        }
    };
    // Less what the integrated mode adds to it, the sum with every mode is the one
    // without that mode, and its own errors cancel.
    let of_path = (parts.without_mode.as_ref())
        .filter(|_| summary.path_of_integrated_mode.is_some())
        .or(parts.orbit.as_ref());
    if let Some(sum) = of_path {
        summary.add_bars(sum);
    }
    let mut apart = 0.0;
    for (name, sum) in &terms {
        apart += sum.gamma;
        summary.add(sum);
        summary.reactants.push(ReactantTerm {
            name: name.clone(),
            value: sum.gamma,
        });
    }
    let integrated = summary.path_of_integrated_mode.unwrap_or(0.0);
    let (whole, resummation, leading);
    if let Some(through) = &parts.crossing {
        let rate = match through.corrected(apart) {
            Ok(rate) => rate,
            Err(error) => {
                summary.refusal = Some(error.to_string());
                return;
            }
        };
        summary.bar.orbits = Some(rate.orbits);
        summary.bar.noise = Some(summary.bar.noise.unwrap_or(0.0) + rate.noise);
        summary.bar.step = Some(summary.bar.step.unwrap_or(0.0) + rate.step);
        (whole, leading) = (rate.with - base.ln_kappa, rate.without - base.ln_kappa);
        resummation = rate.with - rate.linear;
        summary.path = Some((through.terms.orbits_whole / through.terms.orbits).ln());
        summary.saddle = Some(through.terms.top_first);
        summary.crossover_shape = Some(leading);
    } else {
        let gamma = parts.orbit.map_or(0.0, |sum| sum.gamma);
        (whole, leading, resummation) = (gamma - apart, 0.0, 0.0);
        summary.path = Some(gamma);
    }
    let numerical = summary.numerical() + parts.of_mode_bar;
    let correction = whole - integrated;
    // The first order alone. The rest of the correction replaces the shape that
    // the uniform formula continues to where there is no orbit.
    let next = correction - leading;
    let mode = summary.largest_mode.unwrap_or(0.0);
    let push = summary.bar.zero_point_push.unwrap_or(0.0);
    // The shared orbits are summed with every mode, and a mode that is large there
    // spoils that integral also where its own integral is known.
    let integrated_through = parts.crossing.is_some() && summary.integrates.is_some();
    let next_order = [correction, next, mode, resummation, push]
        .into_iter()
        .fold(0.0_f64, |most, part| most.max(part.abs()));
    summary.correction = Some(correction);
    summary.bar.numerical = Some(numerical);
    summary.bar.next_order = Some(next_order);
    summary.bar.resummation = Some(resummation);
    summary.warning = if mode.abs() > LARGEST_PART && integrated_through {
        Some(format!(
            "next to the crossover the integral over the energy takes the integrated mode to first \
             order too, and there it gives {mode:+.2}, above the size limit {LARGEST_PART}"
        ))
    } else if mode.abs() > LARGEST_PART {
        Some(format!(
            "one soft mode of the path gives {mode:+.2} of the correction, above the size limit \
             {LARGEST_PART}. Integrate that mode, with bend_integral where it is a degenerate bend"
        ))
    } else if push.abs() > LARGEST_PART {
        Some(format!(
            "the zero-point energy across the path pushes the path along itself and gives {push:+.2} \
             of the correction, above the size limit {LARGEST_PART}"
        ))
    } else if correction.abs().max(next.abs()) > LARGEST_PART {
        Some(format!(
            "the first order of {:+.2} is above the size limit {LARGEST_PART}",
            if next.abs() > correction.abs() {
                next
            } else {
                correction
            }
        ))
    } else if !(numerical <= LARGEST_NUMERICAL) {
        Some(format!(
            "the numerical error of {numerical:.2} is above {LARGEST_NUMERICAL}"
        ))
    } else {
        None
    };
    summary.formula = Some(base.formula);
    summary.formula_ln_kappa = Some(base.ln_kappa);
    summary.integrated_mode = summary.integrates.map(|_| integral);
    if summary.warning.is_some() {
        return;
    }
    summary.ln_kappa = Some(base.ln_kappa + integral + correction);
    // Next to the crossover the value of the formula cancels, and with it its bar.
    let formula_bar = parts.crossing.as_ref().map_or(base.bar, |_| Some(0.0));
    summary.ln_kappa_bar = (formula_bar.zip(integral_bar)).map(|(bar, own)| bar + own + numerical);
}

/// The rate that the correction belongs to.
struct Base {
    formula: &'static str,
    ln_kappa: f64,
    /// Error of the calculation. The first order along the path, which the bar
    /// of the uniform formula estimates, is in the correction.
    bar: Option<f64>,
    /// `formula` is the rate integrated over a soft mode, about an orbit that is
    /// unstable against it.
    holds_mode: bool,
    /// Change of `ln κ` by the integral over a soft mode that `formula` keeps
    /// harmonic, and its own error where that is known. The recommended rate can
    /// hold it already.
    integral: Option<(f64, Option<f64>)>,
}

impl Base {
    fn of(row: &RateRecord) -> Option<Self> {
        let best = crossover::best(row)?;
        if let Some(formula) = crossover::integrated_formula(row) {
            return Some(Self {
                formula: formula.name(),
                ln_kappa: best.ln_kappa,
                bar: best.numerical,
                holds_mode: true,
                integral: None,
            });
        }
        // Where the row recommends the plain rate, the uniform one agrees with it
        // within a bar that is wider than the one here. What the continued shape
        // and the choice of orbits change is not in the correction. What the uniform
        // rate can have of the push of the zero-point energy is in it.
        let uniform = row.uniform.as_ref().and_then(|own| {
            let parts = [own.bar.continuation, own.bar.orbits, own.bar.numerical];
            let without_push = own.ln_kappa? - own.zero_point_push.unwrap_or(0.0);
            Some((without_push, parts.into_iter().sum()))
        });
        let (formula, ln_kappa, bar) = match uniform {
            Some((ln_kappa, bar)) => (Formula::Uniform, ln_kappa, bar),
            None => (Formula::Plain, row.ln_kappa?, row.stopping_bar.total),
        };
        let bend = (row.bend.as_ref()).map(|own| {
            let bar = &own.integrated.bar;
            (bar.total, bar.gaussian)
        });
        let turn = (row.internal_rotation.as_ref()).map(|own| {
            let bar = &own.integrated.bar;
            (bar.total, bar.gaussian)
        });
        // The integral over the mode of an orbit starts from its plain rate.
        let of_orbit = || {
            let shift = crossover::soft_shift(row).filter(|_| !crossover::plain_is_wrong(row))?;
            let (total, own) = bend.or(turn)?;
            Some((shift, total.zip(own).map(|(total, own)| total - own)))
        };
        Some(Self {
            formula: formula.name(),
            ln_kappa,
            bar,
            holds_mode: false,
            integral: (crossover::shift_at_rest(row).map(|(shift, bar)| (shift, Some(bar))))
                .or_else(of_orbit),
        })
    }
}

/// Append the correction to the CSV form of the report.
pub(super) fn add_columns(report: &WorkflowReport, text: String) -> Result<String, SiError> {
    if report.results.iter().all(|row| row.anharmonic.is_none()) {
        return Ok(text);
    }
    let failed = |error: csv::Error| SiError::runtime(format!("anharmonic columns: {error}"));
    let mut reader = csv::Reader::from_reader(text.as_bytes());
    let mut writer = csv::Writer::from_writer(Vec::new());
    let mut header = reader.headers().map_err(failed)?.clone();
    header.extend([
        "anharmonic_correction",
        "anharmonic_bar_numerical",
        "anharmonic_bar_next_order",
        "anharmonic_bar_orbits",
        "anharmonic_bar_resummation",
        "anharmonic_bar_zero_point_push",
        "anharmonic_formula",
        "anharmonic_formula_ln_kappa",
        "anharmonic_integrates",
        "anharmonic_integrated_mode",
        "anharmonic_crossover_shape",
        "anharmonic_path",
        "anharmonic_path_of_integrated_mode",
        "anharmonic_saddle",
        "anharmonic_reactants",
        "anharmonic_largest_mode",
        "anharmonic_ln_kappa",
        "anharmonic_ln_kappa_bar",
        "anharmonic_warning",
        "anharmonic_refusal",
    ]);
    writer.write_record(&header).map_err(failed)?;
    for (record, row) in reader.records().zip(&report.results) {
        let mut record = record.map_err(failed)?;
        let own = row.anharmonic.clone().unwrap_or_default();
        let reactants =
            (own.correction).map(|_| own.reactants.iter().fold(0.0, |sum, term| sum + term.value));
        for cell in [
            optional(own.correction),
            optional(own.bar.numerical),
            optional(own.bar.next_order),
            optional(own.bar.orbits),
            optional(own.bar.resummation),
            optional(own.bar.zero_point_push),
            own.formula.unwrap_or_default().to_string(),
            optional(own.formula_ln_kappa),
            own.integrates.unwrap_or_default().to_string(),
            optional(own.integrated_mode),
            optional(own.crossover_shape),
            optional(own.path),
            optional(own.path_of_integrated_mode),
            optional(own.saddle),
            optional(reactants),
            optional(own.largest_mode),
            optional(own.ln_kappa),
            optional(own.ln_kappa_bar),
            own.warning.unwrap_or_default(),
            own.refusal.unwrap_or_default(),
        ] {
            record.push_field(&cell);
        }
        writer.write_record(&record).map_err(failed)?;
    }
    let bytes = writer
        .into_inner()
        .map_err(|error| SiError::runtime(format!("anharmonic columns: {error}")))?;
    String::from_utf8(bytes).map_err(|error| SiError::runtime(format!("CSV UTF-8: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::{execute, run_generic_monitored, SurfaceSnapshot};
    use crate::node_hessians::random_sign;
    use crate::pes::{DirectionalProduct, PesDeriv};
    use crate::AsymmetricEckart;
    use std::f64::consts::PI;

    const CROSSOVER: f64 = 300.0;

    #[test]
    fn a_correction_far_below_the_crossover_keeps_its_value_and_has_a_warning() {
        let settled = |ratio, correction, warning: Option<&str>| {
            let mut row = RateRecord {
                anharmonic: Some(AnharmonicSummary {
                    correction,
                    ratio: Some(1.0 / ratio),
                    ln_kappa: correction,
                    warning: warning.map(str::to_string),
                    ..AnharmonicSummary::default()
                }),
                ..RateRecord::default()
            };
            warn_in_the_cold(std::slice::from_mut(&mut row));
            let own = row.anharmonic.expect("correction");
            assert_eq!(own.ln_kappa, correction);
            own.warning
        };
        let cold = settled(0.587, Some(0.4), None).expect("a warning");
        assert!(cold.contains("not reliable at 0.59"), "{cold}");
        let both = settled(0.44, Some(0.6), Some("too large")).expect("a warning");
        assert!(
            both.starts_with("too large. Also, the correction is not reliable"),
            "{both}"
        );
        assert_eq!(settled(0.6, Some(0.4), None), None);
        assert_eq!(settled(0.44, None, None), None);
    }

    #[test]
    fn the_push_of_the_zero_point_energy_counts_once() {
        let mut row = crossover::tests::row(1.0, 0.8);
        row.uniform = Some(crossover::UniformSummary {
            ln_kappa: Some(2.0),
            zero_point_push: Some(0.3),
            ..Default::default()
        });
        assert_eq!(Base::of(&row).unwrap().ln_kappa, 1.7);
        row.uniform.as_mut().unwrap().zero_point_push = None;
        assert_eq!(Base::of(&row).unwrap().ln_kappa, 2.0);
    }

    /// Without an error bar the integral over the soft mode still belongs to the
    /// corrected rate.
    #[test]
    fn an_unknown_bar_keeps_the_integral_over_the_soft_mode() {
        let mut row = crossover::tests::row(1.0, 0.8);
        let bar = &mut row.bend.as_mut().unwrap().integrated.bar;
        (bar.total, bar.gaussian) = (Some(0.03), Some(0.01));
        let (shift, bar) = Base::of(&row).unwrap().integral.unwrap();
        assert!((bar.unwrap() - 0.02).abs() < 1.0e-15);
        row.stopping_bar.products_failure = Some("no answer".to_string());
        row.forget_bars();
        assert_eq!(Base::of(&row).unwrap().integral, Some((shift, None)));
    }

    /// The errors of the sum with every mode cancel only where the integral over the
    /// mode takes its first order off.
    #[test]
    fn the_numerical_error_is_that_of_the_sum_in_the_correction() {
        let of = |gamma, beads_bar| PathSum {
            gamma,
            beads_bar,
            ..PathSum::default()
        };
        let finished = |integrated: bool| {
            let mut row = crossover::tests::row(1.0, 0.8);
            if !integrated {
                row.bend = None;
            }
            row.anharmonic = Some(AnharmonicSummary {
                integrates: Some("bend"),
                path_of_integrated_mode: Some(0.1),
                parts: Parts {
                    orbit: Some(of(0.3, 0.04)),
                    without_mode: Some(of(0.2, 0.01)),
                    ..Parts::default()
                },
                ..AnharmonicSummary::default()
            });
            finish(&mut row, 1.0, &mut |_| Ok(Vec::new()));
            let own = row.anharmonic.expect("correction");
            (own.correction.unwrap(), own.bar.numerical.unwrap())
        };
        for (integrated, correction, bar) in [(true, 0.2, 0.01), (false, 0.3, 0.04)] {
            let found = finished(integrated);
            assert!((found.0 - correction).abs() < 1e-15, "{found:?}");
            assert!((found.1 - bar).abs() < 1e-15, "{found:?}");
        }
    }

    /// The barrier `y/(1+y) V∞ + 4 V0 y/(1+y)²` with the given `V1/kTc` and
    /// `V∞/V1`, in atomic units.
    struct Asymmetric {
        surface: AsymmetricEckart,
        top: (f64, f64),
    }

    impl Asymmetric {
        fn new(height: f64, asymptote: f64) -> Self {
            Self::of_mass(height, asymptote, 1837.0)
        }

        /// The barrier of a heavier particle is narrower.
        fn of_mass(height: f64, asymptote: f64, mass: f64) -> Self {
            let beta_c = 1.0 / (KB_DEFAULT * CROSSOVER);
            // V1 = (A + B)²/4B with A = V∞ and B = 4 V0.
            let v1 = height / beta_c;
            let a = asymptote * v1;
            let b = v1 * (1.0 + (1.0 - asymptote).sqrt()).powi(2);
            let mut surface = AsymmetricEckart {
                barrier: 0.25 * b,
                asymptote: a,
                width: 1.0,
                mass,
            };
            // The curvature falls as the square of the width.
            let (x, _) = surface.top().unwrap();
            let curvature = -surface.directional(&[x], &[1.0]).unwrap().value[0];
            surface.width = (curvature / mass).sqrt() * beta_c / (2.0 * PI);
            let top = surface.top().unwrap();
            Self { surface, top }
        }

        /// `ln κ` from the closed form of the transmission.
        fn exact(&self, beta: f64) -> f64 {
            let AsymmetricEckart {
                barrier,
                asymptote,
                width,
                mass,
            } = self.surface;
            let wave = |energy: f64| PI * width * (2.0 * mass * energy).sqrt();
            let height = (wave(4.0 * barrier).powi(2) - PI * PI).sqrt();
            let floor = asymptote.max(0.0);
            let top = self.top.1;
            let steps = 200_000;
            let step = (top - floor + 45.0 / beta) / steps as f64;
            let flux = (0..steps).map(|i| {
                let energy = floor + (i as f64 + 0.5) * step;
                let (a, d) = (wave(energy), wave(energy - asymptote));
                let most = (a + d).max(height);
                let half = |x: f64| (x - most).exp() + (-x - most).exp();
                (half(a + d) - half(a - d)) / (half(a + d) + half(height))
                    * (-beta * (energy - top)).exp()
            });
            (beta * step * flux.sum::<f64>()).ln()
        }

        fn rows(&mut self, ratios: &[f64]) -> Vec<RateRecord> {
            self.monitored(ratios, |_| SurfaceSnapshot::default())
        }

        fn monitored(
            &mut self,
            ratios: &[f64],
            monitor: impl FnMut(&mut AsymmetricEckart) -> SurfaceSnapshot,
        ) -> Vec<RateRecord> {
            let mut surface = self.surface.clone();
            self.on(&mut surface, ratios, monitor)
        }

        fn on<P: Pes + Send>(
            &self,
            surface: &mut P,
            ratios: &[f64],
            monitor: impl FnMut(&mut P) -> SurfaceSnapshot,
        ) -> Vec<RateRecord> {
            let temperatures: Vec<f64> = ratios.iter().map(|ratio| CROSSOVER / ratio).collect();
            let config: WorkflowConfig = toml::from_str(&format!(
                "schema_version = 1\ntemperatures = {temperatures:?}\nuniform = true\n\
                 [system]\nname = \"asymmetric\"\n[anharmonic]\n\
                 [pes]\nkind = \"eckart\"\nopacity = 12.0\ncrossover_temperature = {CROSSOVER:?}\n"
            ))
            .unwrap();
            let mut report = execute(
                &WorkflowConfig {
                    uniform: Some(false),
                    anharmonic: None,
                    temperatures: vec![200.0],
                    ..config.clone()
                },
                WorkflowCommand::Rate,
            )
            .unwrap();
            report.results.clear();
            let line = Geometry {
                symbols: vec!["H".to_string()],
                coordinates_bohr: vec![self.top.0],
                masses_au: vec![self.surface.mass],
                cell_angstrom: [0.0; 9],
                periodic_axes: [false; 3],
                fixed: vec![false],
            };
            run_generic_monitored(
                &config,
                WorkflowCommand::Rate,
                &line,
                self.top.1,
                surface,
                &mut report,
                monitor,
                |_, _, _, _, _| Ok(crate::workflow::ProductError::Estimate(Some(0.0))),
            );
            for row in &mut report.results {
                finish(row, 1.0 / (KB_DEFAULT * row.temperature_k), &mut |_| {
                    Ok(Vec::new())
                });
            }
            report.results
        }
    }

    /// The rate over a barrier without anything across it is known. The sum about the
    /// orbit is not what the plain rate misses next to the crossover, and the integral
    /// over the energy is.
    #[test]
    fn the_integral_through_the_crossover_is_what_the_plain_rate_misses() {
        let mut barrier = Asymmetric::new(12.0, 0.0);
        let masses = [barrier.surface.mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[barrier.top.0],
            e_ts: barrier.top.1,
            molecule: false,
            periodic: false,
        };
        let rigid = Rigid::of(&mut barrier.surface, &system).expect("the modes");
        let mut shared = None;
        for ratio in [1.1, 1.2, 1.35] {
            let beta = ratio * rigid.beta_c;
            let (plain, orbit) =
                crate::anharmonic::tests::orbit_of(&mut barrier.surface, &system, beta);
            let miss = barrier.exact(beta) - plain;
            let path = Path::Orbit {
                orbit: &orbit,
                held: Held::Nothing,
            };
            let about = rigid.sum(&mut barrier.surface, &system, beta, &path);
            let mut beyond = |beta: f64| {
                let options = ColdOptions::default;
                rigid.beyond_plain(
                    &mut barrier.surface,
                    &system,
                    beta,
                    plain,
                    &options,
                    &mut shared,
                )
            };
            let (change, error) = beyond(beta).expect("next to the crossover");
            println!(
                "{ratio} {miss} {change} {error:.1e} {:?}",
                about.as_ref().map(|sum| sum.gamma)
            );
            assert!((change - miss).abs() < error, "{change} {miss}");
            assert!((about.expect("sum").gamma - miss).abs() > 0.1);
            assert_eq!(beyond(1.6 * rigid.beta_c), None);
        }
    }

    /// Products only, with an error of the size `noise` and a random sign for a
    /// vector of length one. As in a difference of forces along the unit vector, the
    /// error is as long as the vector.
    struct Noisy {
        surface: AsymmetricEckart,
        noise: f64,
        random: u64,
    }

    impl Pes for Noisy {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            self.surface.evaluate(xs, n, d, deriv)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let mut out = self.surface.directional(x, v)?;
            out.value[0] += random_sign(&mut self.random, self.noise * v[0].abs());
            (out.cubic, out.quartic) = (Vec::new(), Vec::new());
            Ok(out)
        }
    }

    /// The fit through the orbits and the barrier tops magnifies the noise. Next to
    /// the crossover the value of the uniform formula cancels in the corrected rate,
    /// so the bar is that of the corrected rate. The correction alone also has the
    /// noise of that formula, which was large with the last seed. The test fails
    /// when the noise part of the bar is a third too small.
    #[test]
    fn noise_in_the_products_is_in_the_bar_next_to_the_crossover() {
        let barrier = Asymmetric::new(22.0, -3.0);
        let ratios = [0.4, 0.8, 1.02, 1.22];
        let rows = |noise, random| -> Vec<(f64, AnharmonicBar)> {
            let mut surface = Noisy {
                surface: barrier.surface.clone(),
                noise,
                random,
            };
            (barrier.on(&mut surface, &ratios, |_| SurfaceSnapshot::default()))
                .into_iter()
                .map(|row| row.anharmonic.expect("a correction"))
                .map(|own| (own.ln_kappa.expect("a value"), own.bar))
                .collect()
        };
        let quiet = rows(0.0, 0);
        let draws: Vec<_> = (1000..1016)
            .chain([500_023])
            .map(|random| rows(1e-8, random))
            .collect();
        let count = draws.len() as f64;
        for (k, (value, still)) in quiet.iter().enumerate() {
            let (mut squares, mut bars) = (0.0, 0.0);
            for (noisy, bar) in draws.iter().map(|rows| rows[k]) {
                let numerical = bar.numerical.unwrap() + still.numerical.unwrap();
                assert!((noisy - value).abs() < numerical, "{noisy} {value} {bar:?}");
                squares += (noisy - value).powi(2);
                bars += bar.noise.unwrap() / count;
            }
            let typical = (squares / count).sqrt();
            // By its construction the part is four times the typical error.
            assert!(bars > 2.5 * typical, "{} {bars} {typical}", ratios[k]);
        }
    }

    /// The rows share the orbits, and each has them with weights of its own.
    #[test]
    fn every_row_next_to_the_crossover_has_its_own_error_of_the_difference_step() {
        let barrier = Asymmetric::of_mass(22.0, -3.0, 20.0 * 1837.0);
        let ratios = [0.4, 0.8, 1.02, 1.22];
        let rows = |records: Vec<RateRecord>| -> Vec<(f64, AnharmonicBar)> {
            (records.into_iter())
                .map(|row| row.anharmonic.expect("a correction"))
                .map(|own| (own.correction.expect("a value"), own.bar))
                .collect()
        };
        let mut products = Noisy {
            surface: barrier.surface.clone(),
            noise: 0.0,
            random: 0,
        };
        let differences = rows(barrier.on(&mut products, &ratios, |_| SurfaceSnapshot::default()));
        let mut surface = barrier.surface.clone();
        let exact = rows(barrier.on(&mut surface, &ratios, |_| SurfaceSnapshot::default()));
        let steps: Vec<f64> = (differences.iter())
            .map(|(_, bar)| bar.step.unwrap())
            .collect();
        for ((value, bar), (exact, own)) in differences.iter().zip(&exact) {
            assert_eq!(own.step, Some(0.0));
            let step = bar.step.unwrap();
            assert!(step > 1e-5, "{steps:?}");
            assert!((value - exact).abs() < step, "{value} {exact} {bar:?}");
        }
        assert!(steps[0] < 0.7 * steps[3], "{steps:?}");
    }

    /// The shape of this orbit changes with temperature, so that a rate that
    /// continues it past the crossover, or that joins two forms there, is seen
    /// to be wrong.
    #[test]
    fn the_corrected_rate_is_exact_through_the_crossover_of_an_asymmetric_barrier() {
        // From 2.5 to 0.7 T_c and on past the end of the energy integral.
        let ratios = [
            0.4, 0.667, 0.8, 0.88, 0.98, 1.0, 1.02, 1.05, 1.1, 1.22, 1.36, 1.499, 1.501, 1.65, 2.1,
        ];
        for (height, asymptote, limit) in [
            (12.0, -1.0, 0.012),
            (22.0, -3.0, 0.005),
            (12.0, 0.5, 0.03),
            (30.0, 0.3, 0.006),
        ] {
            let mut barrier = Asymmetric::new(height, asymptote);
            let mut last: Option<f64> = None;
            for (ratio, row) in ratios.iter().zip(barrier.rows(&ratios)) {
                let exact = barrier.exact(1.0 / (KB_DEFAULT * row.temperature_k));
                let own = row.anharmonic.unwrap();
                let at = format!("V = {height}, {asymptote}, β/β_c = {ratio}: {own:?}");
                assert_eq!(own.warning, None, "{at}");
                let error = own.ln_kappa.unwrap() - exact;
                let before = own.formula_ln_kappa.unwrap() - exact;
                assert!(error.abs() < limit, "{error} {at}");
                assert!(error.abs() < 0.2 * before.abs(), "{error} {before} {at}");
                let bar = own.bar.numerical.unwrap() + own.bar.next_order.unwrap();
                assert!(error.abs() < bar, "{error} {bar} {at}");
                let step = last.map_or(0.0, |last| (error - last).abs());
                assert!(step < limit, "a step of {step} {at}");
                last = Some(error);
            }
        }
    }

    #[test]
    fn a_finished_row_still_knows_how_far_below_the_crossover_it_is() {
        let mut rows = Asymmetric::new(12.0, -1.0).rows(&[1.6, 2.0]);
        warn_in_the_cold(&mut rows);
        let own = rows.into_iter().map(|row| row.anharmonic.unwrap());
        let warnings: Vec<_> = own.map(|own| own.warning).collect();
        assert_eq!(warnings[0], None);
        let cold = warnings[1].as_ref().expect("a warning");
        assert!(cold.contains("not reliable at 0.50"), "{cold}");
    }

    /// A surface can fail after any of its calls, also between the orbit of a row
    /// and the sums about it.
    #[test]
    fn a_surface_that_failed_leaves_a_reason_and_no_correction() {
        let mut barrier = Asymmetric::new(12.0, -1.0);
        let mut run = |good: usize| {
            let mut looks = 0;
            let rows = barrier.monitored(&[1.2, 1.65], |_| {
                looks += 1;
                SurfaceSnapshot {
                    failure: (looks > good).then(|| "the engine stopped".to_string()),
                    ..SurfaceSnapshot::default()
                }
            });
            (rows, looks)
        };
        let (_, looks) = run(usize::MAX);
        let mut refused = 0;
        for good in 0..looks {
            for own in run(good).0.into_iter().filter_map(|row| row.anharmonic) {
                assert_ne!(own.refusal.is_some(), own.correction.is_some(), "{own:?}");
                assert_eq!(own.refusal.is_some(), own.ln_kappa.is_none(), "{own:?}");
                refused += usize::from(own.refusal.is_some());
            }
        }
        assert!(refused > 1, "{refused} of {looks}");
    }
}
