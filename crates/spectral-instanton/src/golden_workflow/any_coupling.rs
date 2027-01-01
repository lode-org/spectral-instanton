//! The `any-coupling` command for models with many coordinates.
//!
//! The rate joins two limits with the interpolation formula of Lawrence, Fletcher, Lindoy and
//! Manolopoulos, J. Chem. Phys. 151, 114119 (2019),
//! [`10.1063/1.5116800`](https://doi.org/10.1063/1.5116800):
//!
//! `k(D) = k_GR(D) k_BO(D) / (k_GR(D) + k_BO(0))`
//!
//! `k_GR` is the golden-rule rate and `k_BO` the rate on the lower adiabatic surface, see
//! [`crate::lower_adiabatic`]. `k_BO(0)` is its limit for a vanishing coupling. The path is then
//! that of the golden rule, and the fluctuations at the cusp of the surface give
//! `k_BO(0) = k_GR(D) hbar |dG/dtau| / (2 pi D^2)` with the gap `G = V1 - V0` along the path at
//! the hop. It is corrected for an orbit close to the cusp.
//!
//! Both rates of the lower surface are those of the slow modes, see [`crate::fast_modes`],
//! times the ratio of the golden rules of all and of the slow modes. The docs page
//! `any-coupling-command` has the comparison with exact rates.
//!
//! A molecule has the golden rule of the `golden-rule` command, with its error and its status. How a coupling changes it comes
//! from smooth states in fixed coordinates that agree with the engine, see [`super::effective`].

use std::f64::consts::{FRAC_1_SQRT_2, LN_10, SQRT_2};
use std::fs;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use rgsafemath_core::{blue_norm2, exact_dot_f64, exp_certified, expm1_certified, ln_certified};
use serde::{Deserialize, Serialize};

use super::diabatic::{unreliable, Diabatic, Doubts, StatesSummary, APPROXIMATE};
use super::effective::{Effective, Places};
use super::harmonic_orders::HarmonicOrders;
use super::molecule::{Crossed, Molecule, MoleculeSummary};
use super::outgoing_waves::{AllOrders, ByWaves, OutgoingWavesRecord, WaveRate};
use super::{
    input_range, instanton, refused, schema_version, GoldenRecord, GoldenSystem, Model,
    ModelConfig, ThermalPaths, INVERSE_CM, KCAL_MOL,
};
use crate::dft::AU_TIME_S;
use crate::error::SiError;
use crate::fast_modes::{lowest_crossing, Modes, Slow, Surface};
use crate::golden::DiabaticPair;
use crate::lower_adiabatic::{
    CuspOrbit, Local, LowerRate, LowerSurface, Method, Raised, Side, TwoStates,
};
use crate::mean_field::{MeanField, MeanFieldRate, Start};
use crate::nonadiabatic_lobatto::{
    lobatto_golden_rule_rate, LobattoGoldenOptions, LobattoGoldenRate, LobattoGoldenSeed,
    ReactantCheck,
};
use crate::spectral::PI;
use crate::spin_boson::{HarmonicWell, SpinBoson};
use crate::units::KB_HARTREE;
use crate::workflow::{
    optional, provenance, resolve_path, write_text, OutputConfig, OutputFormat, Provenance, Refusal,
};

/// Statement of the range of the method that every report carries.
const VALIDITY: &str = "a barrier left on the lower adiabatic surface and no inverted regime; \
    the formula that joins the two limits was up to 30 % wrong for the baths of its paper, and \
    with modes faster than the electron the rate was up to 2.3 times the exact one; the error of \
    each row is an estimate that has this in it";
/// The same when the fast modes are kept.
const VALIDITY_WITH_FAST_MODES: &str = "a barrier left on the lower adiabatic surface and no \
    inverted regime; with keep_fast_modes that surface has all modes, also those faster than the \
    electron, for which it does not hold: the rate was up to 2.5 times the exact one, and in 5 of \
    310 cases the error of the row was too small, so this is for comparisons with other rates on \
    that surface";

/// Largest error of the formula itself against exact rates in the paper.
const LARGEST_THEORY_ERROR: f64 = 0.3;
/// Weight of the adiabatic limit from which the formula has its largest error. The error is of
/// first order in this weight.
const FULL_ERROR_FROM: f64 = 0.25;
/// Relative error of a golden-rule rate that is an instanton without an exact rate beside it.
const GOLDEN_ERROR: f64 = 0.1;
/// Relative error of the integral over the time, without what comes back.
const INTEGRAL_ERROR: f64 = 0.02;
/// Relative change of this integral by what comes back, over the return. The largest one was 2
/// between the integral that ends with half a period and one over twelve periods with a slow
/// damping, for 57 wells with 4 to 10 coordinates.
const RETURN_ERROR: f64 = 2.0;
/// Error of an instanton over what it leaves out on the harmonic surfaces, for states that are
/// not quadratic. The harmonic surfaces have the size of this part, not its value.
const ANHARMONIC_ORDERS: f64 = 2.0;
/// Return of the correlation function from which a row has a warning.
const DOUBTFUL_RETURN: f64 = 0.05;
/// Other places of the line between fast and slow modes, over its own. Between them is a
/// factor of two. The change of the rate is a part of its error. At half of its place nearly
/// every mode of a damped bath is fast, and rows are lost where the golden rule holds.
const MOVED_LINES: [f64; 2] = [FRAC_1_SQRT_2, SQRT_2];
/// Largest change of `ln k` by wells that the file does not list for a row with `ok`.
const SMALL_UNLISTED: f64 = 0.1;
/// Largest weight of the lower surface up to which the golden rule from the outgoing waves is the
/// rate of three coordinates. The lower surface has no barrier of the product, so it cannot be joined
/// with that one.
const WEAK: f64 = 0.01;
/// What the error of a rate from levels does not hold. How far the other rate is depends on how the
/// well is opened, which the file does not say, so every such row has this.
const CLOSED_WELL: &str = "the rate is that of the levels of a closed well of the reactant; from \
    scattering, with a well that is open to reactants, it can be lower than the error says, by 9 to \
    11 % in a test with a strong coupling";
/// Parts of the error of `ln k` of this golden rule: over the weight, and over the next order in the
/// coupling.
const ERROR_OVER_WEIGHT: f64 = 10.0;
const ERROR_OVER_NEXT_ORDER: f64 = 2.0;
/// Largest next order in the coupling, over the rate, for a row with `ok`.
const SMALL_NEXT_ORDER: f64 = 0.1;
/// Largest error of a rate, in its log10. It is a factor of three.
pub(super) const LARGEST_ERROR: f64 = 0.5;

fn one() -> Vec<f64> {
    vec![1.0]
}

/// Configuration of the command for a model with many coordinates. Its `[model]` table is that
/// of the `golden-rule` command.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinedConfig {
    #[serde(default = "schema_version")]
    pub schema_version: u32,
    pub system: GoldenSystem,
    pub model: ModelConfig,
    pub temperatures: Vec<f64>,
    /// Factors of the coupling of the model. The report has one row for each with each of the
    /// temperatures.
    #[serde(default = "one")]
    pub coupling_factors: Vec<f64>,
    /// Keep the modes that are faster than the electron in the rates on the lower surface.
    #[serde(default)]
    pub keep_fast_modes: bool,
    #[serde(default)]
    pub output: Option<OutputConfig>,
}

/// Only the kind of the model.
#[derive(Deserialize)]
struct Kind {
    model: Option<KindOfModel>,
}

#[derive(Deserialize)]
struct KindOfModel {
    kind: Option<String>,
}

const KINDS: [&str; 5] = [
    "spin-boson",
    "crossing-lines",
    "molecule",
    "diabatic",
    "crossing-point",
];

impl JoinedConfig {
    /// Whether the file has a model of the `golden-rule` command.
    pub fn is_in(path: &Path) -> Result<bool, SiError> {
        let text = read(path)?;
        let kind = toml::from_str::<Kind>(&text).ok();
        let kind = kind.and_then(|found| found.model?.kind);
        Ok(kind.is_some_and(|kind| KINDS.contains(&kind.as_str())))
    }

    pub fn from_path(path: &Path) -> Result<Self, SiError> {
        let mut config: Self = toml::from_str(&read(path)?)
            .map_err(|error| SiError::value(format!("TOML {}: {error}", path.display())))?;
        if config.schema_version != 1 {
            return Err(SiError::value(format!(
                "unsupported config schema {}; expected 1",
                config.schema_version
            )));
        }
        let positive =
            |values: &[f64]| !values.is_empty() && values.iter().all(|v| v.is_finite() && *v > 0.0);
        if !positive(&config.temperatures) {
            return Err(SiError::value(
                "temperatures must contain positive finite kelvin values",
            ));
        }
        if !positive(&config.coupling_factors) {
            return Err(SiError::value(
                "coupling_factors must contain positive finite numbers",
            ));
        }
        input_range::require(&config.temperatures, &config.model)?;
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        match &mut config.model {
            ModelConfig::Diabatic { states, .. } => states.resolve(base),
            ModelConfig::Molecule {
                surfaces,
                coupling_cm1,
                ..
            } => {
                input_range::require_coupling(*coupling_cm1)?;
                surfaces.resolve(base);
            }
            model @ ModelConfig::SpinBoson { .. } => {
                let (_, coupling) = model.build()?;
                input_range::require_coupling(coupling / INVERSE_CM)?;
            }
            model => {
                return Err(SiError::value(format!(
                    "any-coupling has no rate for the model {}; spin-boson, diabatic and molecule \
                     are the ones with many coordinates",
                    model.kind()
                )))
            }
        }
        let output = config.output.as_mut();
        if let Some(path) = output.and_then(|output| output.path.as_mut()) {
            if path != Path::new("-") {
                resolve_path(base, path);
            }
        }
        Ok(config)
    }
}

fn read(path: &Path) -> Result<String, SiError> {
    fs::read_to_string(path)
        .map_err(|error| SiError::runtime(format!("read {}: {error}", path.display())))
}

#[derive(Clone, Debug, Serialize)]
pub struct JoinedReport {
    pub schema_version: u32,
    pub command: &'static str,
    pub validity: &'static str,
    pub system: String,
    pub model: &'static str,
    pub modes: usize,
    pub keep_fast_modes: bool,
    pub provenance: Provenance,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub states: Option<StatesSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub molecule: Option<MoleculeSummary>,
    pub results: Vec<JoinedRecord>,
}

/// One temperature with one coupling. A limit that is known stays in a refused row.
#[derive(Clone, Debug, Default, Serialize)]
pub struct JoinedRecord {
    pub temperature_k: f64,
    pub coupling_factor: f64,
    /// `ok`, `refused`, or `approximate`. This is a rate over a barrier below `2 k_B T` whose error
    /// is larger than a factor of three, one where the paths next to a barrier of the reactant
    /// merge, one of a reactant with a well that the file does not list and that can change the
    /// rate by more than a tenth, or one of a molecule whose golden rule is `approximate`.
    pub status: &'static str,
    /// The coupling where the golden-rule path changes the state.
    pub coupling_cm1: Option<f64>,
    /// The same over `k_B T`.
    pub coupling_over_kt: Option<f64>,
    pub rate_per_s: Option<f64>,
    /// `outgoing-waves` with the coupling to all orders, `golden-rule` with it to the lowest order,
    /// or `joined` from the golden rule and the lower surface.
    pub rate_method: Option<&'static str>,
    /// `log10(k beta hbar)`.
    pub log10_reduced_rate: Option<f64>,
    /// Estimated error of `log10_reduced_rate`, with that of the theory. Null where the golden
    /// rule of a molecule has none.
    pub log10_error: Option<f64>,
    /// `log10(k beta hbar)` of the golden rule.
    pub log10_golden_rule: Option<f64>,
    /// `exact`, `time-integral`, `outgoing-waves` or `instanton`, and for a molecule `levels` or `state-sum`
    /// where the golden-rule row is from them.
    pub golden_rule_method: Option<&'static str>,
    /// Sizes of the next order in the coupling over the golden rule, where that is the rate of the
    /// row and comes from the outgoing waves.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_order_in_coupling: Option<f64>,
    /// The rate with the coupling to all orders, or why there is none. Its parts of the error are
    /// those of `ln k`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outgoing_waves: Option<OutgoingWavesRecord>,
    /// The part of the correlation function of two diabatic states that comes back, for their
    /// harmonic surfaces.
    pub correlation_return: Option<f64>,
    /// `log10(k beta hbar)` on the lower adiabatic surface.
    pub log10_lower_surface: Option<f64>,
    pub lower_surface_method: Option<&'static str>,
    /// `log10(k beta hbar)` on the lower adiabatic surface for a vanishing coupling.
    pub log10_lower_surface_limit: Option<f64>,
    /// `k_GR / (k_GR + k_BO(0))`: zero for the golden rule and one for the adiabatic limit.
    pub adiabatic_weight: Option<f64>,
    /// Parts of `log10_error`, which add up in squares. Null where the rate has the coupling to all
    /// orders.
    pub errors: Option<JoinedErrors>,
    /// Barrier on the lower adiabatic surface.
    pub barrier_kcal_mol: Option<f64>,
    /// Crossover temperature of that barrier over the temperature.
    pub crossover_ratio: Option<f64>,
    /// `log10` of the growth of the lower-surface rate with the coupling for the particles that
    /// cross by heat, times their share.
    pub log10_thermal_growth: Option<f64>,
    /// `log10(k beta hbar)` of the mean-field theory, see [`crate::mean_field`]. The reactant
    /// has no coupling, as in the paper.
    pub log10_mean_field: Option<f64>,
    /// The same with the reactant of the lower adiabatic surface.
    pub log10_mean_field_coupled_reactant: Option<f64>,
    /// Error of `log10_mean_field` by the number of beads, without that of the theory.
    pub mean_field_error: Option<f64>,
    /// Crossover temperature of the mean-field theory over the temperature. It has a rate from
    /// one on.
    pub mean_field_crossover_ratio: Option<f64>,
    /// Why there is no mean-field rate.
    pub mean_field_refusal: Option<String>,
    /// Frequency above which the modes only make the coupling smaller. Null when they are kept.
    pub fast_modes_from_cm1: Option<f64>,
    /// Frequencies of the modes above it.
    pub fast_modes_left_out_cm1: Option<Vec<f64>>,
    /// Their share of the reorganization energy.
    pub fast_mode_share: Option<f64>,
    /// Their factor of the coupling.
    pub fast_mode_factor: Option<f64>,
    /// Golden rule of the smooth states over that of the engine, both without the turn of the
    /// molecule. For a molecule only.
    pub effective_over_engine: Option<f64>,
    /// Largest difference between the smooth states and the engine where the engine was asked
    /// for a test, over `k_B T`.
    pub effective_misfit_over_kt: Option<f64>,
    /// Hessians of the reactant and of the product in the smooth states.
    pub effective_places: Option<[usize; 2]>,
    /// Energies with forces that the engines calculated for the golden rule of this temperature,
    /// and for the smooth states.
    pub engine_calls: Option<[u64; 2]>,
    /// What the golden rule of the row is less certain of.
    pub warning: Option<String>,
    pub refusal: Option<Refusal>,
    pub wall_seconds: f64,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct JoinedErrors {
    /// The formula that joins the limits.
    pub formula: f64,
    /// Null where nothing says how far the golden rule is off.
    pub golden_rule: Option<f64>,
    pub lower_surface: f64,
    pub lower_surface_limit: f64,
    /// Anharmonicity of the reactant on the lower surface. A golden rule from levels has it, and
    /// then this is at least the change of the rate if the lower surface did not have it. What
    /// wells that the file does not list can change is in here too.
    pub reactant: f64,
    /// The formula lets the golden rule grow with the coupling. This is the change of the rate
    /// when it does not.
    pub growth: f64,
    /// Change of the rate with the line between fast and slow modes, or without the fast modes
    /// when they are kept.
    pub fast_modes: f64,
    /// The smooth states of a molecule: their golden rule against that of the engine, and what
    /// is left between them and the engine.
    pub effective_states: f64,
    /// Change of the coupling over the thermal widths in the crossing. The golden rule has the
    /// coupling at the hop only.
    pub coupling_change: f64,
}

impl JoinedErrors {
    fn total(&self) -> Option<f64> {
        self.golden_rule.map(|_| self.known())
    }

    /// The error without a part that is not known.
    fn known(&self) -> f64 {
        blue_norm2(&[
            self.formula,
            self.golden_rule.unwrap_or(0.0),
            self.lower_surface,
            self.lower_surface_limit,
            self.reactant,
            self.growth,
            self.fast_modes,
            self.effective_states,
            self.coupling_change,
        ])
    }

    fn largest(&self, keep_fast_modes: bool) -> &'static str {
        let parts = [
            (self.formula, "the formula that joins the two limits"),
            (self.golden_rule.unwrap_or(0.0), "the golden rule"),
            (self.lower_surface, "the rate on the lower surface"),
            (
                self.lower_surface_limit,
                "the rate on the lower surface for a vanishing coupling",
            ),
            (
                self.reactant,
                "the reactant, by its anharmonicity or a well that the file does not list",
            ),
            (
                self.growth,
                "the growth of the golden rule with the coupling",
            ),
            (
                self.fast_modes,
                if keep_fast_modes {
                    "the choice to keep the fast modes"
                } else {
                    "the choice of the line between fast and slow modes"
                },
            ),
            (
                self.effective_states,
                "the smooth states between the Hessians of the engine",
            ),
            (
                self.coupling_change,
                "the change of the coupling with the geometry",
            ),
        ];
        let first = parts[0];
        let largest = parts[1..].iter().fold(
            first,
            |most, part| if part.0 > most.0 { *part } else { most },
        );
        largest.1
    }

    fn scaled(self, factor: f64) -> Self {
        self.with(&self, |own, _| factor * own)
    }

    /// Each part from the same part of both.
    fn with(&self, other: &Self, of: impl Fn(f64, f64) -> f64) -> Self {
        Self {
            formula: of(self.formula, other.formula),
            golden_rule: (self.golden_rule.zip(other.golden_rule)).map(|(a, b)| of(a, b)),
            lower_surface: of(self.lower_surface, other.lower_surface),
            lower_surface_limit: of(self.lower_surface_limit, other.lower_surface_limit),
            reactant: of(self.reactant, other.reactant),
            growth: of(self.growth, other.growth),
            fast_modes: of(self.fast_modes, other.fast_modes),
            effective_states: of(self.effective_states, other.effective_states),
            coupling_change: of(self.coupling_change, other.coupling_change),
        }
    }
}

/// The bath with its two wells as surfaces.
struct Bath<'a> {
    bath: &'a SpinBoson,
    wells: [HarmonicWell; 2],
    masses: Vec<f64>,
}

impl<'a> Bath<'a> {
    fn new(bath: &'a SpinBoson) -> Result<Self, SiError> {
        let pair = bath.pair(1.0, 1.0)?;
        Ok(Self {
            bath,
            wells: [pair.reactant, pair.product],
            masses: vec![1.0; bath.modes()],
        })
    }
}

impl TwoStates for Bath<'_> {
    fn masses(&self) -> &[f64] {
        &self.masses
    }

    fn state(&self, which: usize, x: &[f64]) -> Local {
        self.wells[which].local(x)
    }

    fn coupling(&self, x: &[f64]) -> Local {
        Local {
            energy: 1.0,
            gradient: vec![0.0; x.len()],
            hessian: vec![0.0; x.len() * x.len()],
        }
    }
}

impl TwoStates for Diabatic {
    fn masses(&self) -> &[f64] {
        &self.masses
    }

    fn state(&self, which: usize, x: &[f64]) -> Local {
        self.states[which].local(x)
    }

    fn coupling(&self, x: &[f64]) -> Local {
        self.coupling.local(x)
    }
}

/// The golden rule of a model at one temperature, for its own coupling.
struct Golden {
    /// `ln k` in atomic units.
    log_rate: f64,
    /// Estimated error of `log_rate` as a golden-rule rate.
    error: Option<f64>,
    /// Whether nothing says how far the instanton is off. `error` is then only what is known. It
    /// can refuse a rate, and the row has none.
    is_unknown: bool,
    method: &'static str,
    /// `ln k` of the instanton, from which the limit of the lower surface follows.
    instanton: f64,
    /// What every rate on the surfaces of the states is multiplied by, as a logarithm. The
    /// smooth states of a molecule leave out its turn as a rigid body.
    scale: f64,
    /// What levels change in the logarithm of the instanton, where the rate is from them. They
    /// have the anharmonicity of the reactant and the coupling at every geometry.
    levels: Option<f64>,
    /// `ln` of the golden rule of the smooth states of a molecule over that of its engines, for
    /// reactants with the same vibrations.
    apart: f64,
    /// Largest difference of these states from the engines, over `k_B T`.
    misfit: f64,
    path: LobattoGoldenRate,
    /// See [`JoinedRecord::correlation_return`].
    returned: Option<f64>,
    warning: Option<String>,
    /// Distance of `instanton` from a rate that it is compared with. The limit of the lower surface
    /// has the same error.
    away: f64,
    /// What the row of the golden rule adds to the squares of `error` and `away`. It can make a
    /// rate `approximate` and never takes it, because the golden-rule command has it as well.
    added: [f64; 2],
    /// Whether the golden rule can be wrong by more than its error, as where paths next to a
    /// barrier merge and steepest descent does not hold.
    is_doubtful: bool,
    unlisted: Unlisted,
    /// The exact golden rule with what comes back from the product.
    waves: Option<WaveRate>,
}

/// What wells of the reactant that the file does not list do to the logarithm of the rate.
enum Unlisted {
    /// The golden rule lacks them as well, and they can change every rate by this.
    InNoLimit(f64),
    /// The exact golden rule has them, and the lower surface does not.
    InGoldenRule {
        /// What they can change in the limit of the lower surface: their part of the population,
        /// and what the reaction gains when it goes over the barrier to them first. The gain is at
        /// most that of the exact golden rule over the instanton of the listed well.
        changes: [f64; 2],
        places: String,
        /// `ln` of the factor of the coupling up to which the golden rule with them is the rate.
        weak: Option<f64>,
    },
}

impl Golden {
    /// The joined rate. `numerical` is an error of the slow modes alone.
    fn join(&self, ln_golden: f64, numerical: f64, lower: LowerRate) -> Joined {
        let error = self.error.map(|error| error.hypot(numerical));
        let mut joined = join(ln_golden, error, lower);
        if let Some(change) = self.levels {
            // The change of the rate if the levels belonged to the golden rule alone.
            let alone = 1.0 + joined.weight * expm1_certified(change);
            let reactant = &mut joined.errors.reactant;
            *reactant = (joined.weight * *reactant).max(ln_certified(alone).abs());
        }
        let reactant = &mut joined.errors.reactant;
        *reactant = reactant.hypot(self.change_by_unlisted(joined.weight));
        joined
    }

    /// What the wells that the file does not list can change in the logarithm of a rate with the
    /// `weight` of the lower surface.
    fn change_by_unlisted(&self, weight: f64) -> f64 {
        match &self.unlisted {
            Unlisted::InNoLimit(change) => *change,
            // The lower surface has `weight` because its limit is too low or too high by this.
            Unlisted::InGoldenRule { changes, .. } => changes
                .map(|change| ln_certified(1.0 + weight * expm1_certified(-change)).abs())
                .into_iter()
                .fold(0.0, f64::max),
        }
    }

    /// The `known` error of a rate without what the row of the golden rule adds to it.
    fn without_doubts(&self, known: f64, weight: f64, lower: &LowerRate) -> f64 {
        let parts = [1.0 - weight, limit_weight(weight, lower)];
        let added = parts.iter().zip(&self.added);
        let added: f64 = added.map(|(part, added)| part * part * added).sum();
        (known * known - added).max(0.0).sqrt()
    }

    /// Refuses a rate with the `weight` of the lower surface when that surface lacks wells of the
    /// exact golden rule that change the rate by more than the largest error. The coupling is
    /// `factor` times that of the file.
    fn require_wells(&self, weight: f64, factor: f64) -> Result<(), SiError> {
        let change = self.change_by_unlisted(weight) / LN_10;
        let Unlisted::InGoldenRule { places, weak, .. } = &self.unlisted else {
            return Ok(());
        };
        if change <= LARGEST_ERROR {
            return Ok(());
        }
        let instead = match weak {
            Some(weak) if ln_certified(factor) <= *weak => {
                ". The coupling is weak enough here for the golden rule, and the golden-rule command \
                 has its rate for this file with all wells"
            }
            _ => "",
        };
        Err(SiError::value(format!(
            "the reactant also has a well at {places}, which `minima_bohr` does not have. This command \
             joins the limits of one well, and without the others the rate can be off by \
             {change:.1} powers of ten{instead}"
        )))
    }

    /// This instanton with what the row of the golden rule knows about it.
    fn with_doubts(self, doubts: Doubts) -> Self {
        // The levels show the whole distance.
        let known = doubts.levels.map(|levels| (levels - self.instanton).abs());
        let doubts = Doubts {
            away: known.unwrap_or(doubts.away),
            ..doubts
        };
        let warnings = self.warning.into_iter().chain(doubts.warning);
        let warnings: Vec<String> = warnings.collect();
        let of_row = doubts.least.unwrap_or(0.0);
        let least = of_row.max(doubts.away + GOLDEN_ERROR);
        let error = self.error.map(|error| error.max(least));
        let away = self.away.max(doubts.away).max(of_row);
        let added = |new: f64, old: f64| (new - old) * (new + old);
        Self {
            log_rate: doubts.levels.unwrap_or(self.log_rate),
            method: doubts.levels.map_or(self.method, |_| "levels"),
            error,
            is_unknown: doubts.least.is_none(),
            warning: (!warnings.is_empty()).then(|| warnings.join("; ")),
            away,
            added: [
                error
                    .zip(self.error)
                    .map_or(0.0, |(new, old)| added(new, old)),
                added(away, self.away),
            ],
            is_doubtful: !doubts.is_ok,
            ..self
        }
    }

    /// This instanton with the orders after the leading one. They come from the harmonic
    /// surfaces, so they are exact for quadratic states. For other ones they only widen the
    /// error.
    fn with_orders(self, orders: Option<HarmonicOrders>, quadratic: bool) -> Self {
        let Some(HarmonicOrders { beyond, returned }) = orders else {
            let warning = "the golden rule is not checked against the integral over the time, \
                           because the harmonic surfaces have none for this path";
            let numerical = self.path.error.total().unwrap_or(GOLDEN_ERROR);
            let unknown = ln_certified(APPROXIMATE);
            return Self {
                error: Some(blue_norm2(&[numerical, GOLDEN_ERROR, unknown])),
                warning: Some(warning.to_string()),
                ..self
            };
        };
        let warning = match returned {
            Some(share) if share <= DOUBTFUL_RETURN => None,
            Some(share) => Some(format!(
                "{:.0} % of the correlation function of the harmonic surfaces comes back, so the \
                 rate depends on where the integral over the time ends",
                100.0 * share.min(1.0)
            )),
            None => Some(
                "the return of the correlation function of the harmonic surfaces is not known, so \
                 the golden rule is only partly checked against the integral over the time"
                    .to_string(),
            ),
        };
        let numerical = self.path.error.total().unwrap_or(GOLDEN_ERROR);
        let with_warning = Self {
            returned,
            warning,
            ..self
        };
        if !quadratic {
            return Self {
                error: Some(blue_norm2(&[
                    numerical,
                    GOLDEN_ERROR,
                    ANHARMONIC_ORDERS * beyond,
                ])),
                ..with_warning
            };
        }
        let end = match returned {
            Some(share) if share <= DOUBTFUL_RETURN => RETURN_ERROR * share,
            _ => blue_norm2(&[GOLDEN_ERROR, beyond]),
        };
        Self {
            log_rate: with_warning.log_rate + beyond,
            error: Some(blue_norm2(&[numerical, INTEGRAL_ERROR, end])),
            method: "time-integral",
            ..with_warning
        }
    }
}

/// A model at one temperature with what its rows for all couplings have in common.
struct Reaction<'a, S> {
    states: &'a S,
    beta: f64,
    /// The coupling of the model over that of `states`. Its sign changes no rate.
    unit: f64,
    minimum: Vec<f64>,
    crossing: Vec<f64>,
    frequencies: Vec<f64>,
    golden: Result<Golden, SiError>,
    /// The other order of the levels, see [`Raised`].
    raised: Option<Order>,
}

/// States whose lowest levels are in another order than their minima. The path of [`Golden`] and
/// the orbits on the lower surface have the product higher by `by`, and the rates are without it.
struct Order {
    by: f64,
    crossing: Vec<f64>,
    /// The path with the product where it is, and [`Golden::scale`] for it. The mean-field theory
    /// starts from it.
    plain: Result<(LobattoGoldenRate, f64), SiError>,
}

fn golden_of(
    path: LobattoGoldenRate,
    instanton: f64,
    exact: Option<(f64, f64)>,
) -> Result<Golden, SiError> {
    let numerical = path.error.total().unwrap_or(GOLDEN_ERROR);
    Ok(match exact {
        Some((log_rate, error)) => Golden {
            log_rate,
            error: Some((log_rate - instanton).hypot(error).hypot(numerical)),
            is_unknown: false,
            method: "exact",
            instanton,
            scale: 0.0,
            levels: None,
            apart: 0.0,
            misfit: 0.0,
            path,
            returned: None,
            warning: None,
            away: 0.0,
            added: [0.0; 2],
            is_doubtful: false,
            unlisted: Unlisted::InNoLimit(0.0),
            waves: None,
        },
        None => Golden {
            log_rate: instanton,
            error: Some(GOLDEN_ERROR.hypot(numerical)),
            is_unknown: false,
            method: "instanton",
            instanton,
            scale: 0.0,
            levels: None,
            apart: 0.0,
            misfit: 0.0,
            path,
            returned: None,
            warning: None,
            away: 0.0,
            added: [0.0; 2],
            is_doubtful: false,
            unlisted: Unlisted::InNoLimit(0.0),
            waves: None,
        },
    })
}

impl<'a> Reaction<'a, Bath<'a>> {
    fn new(states: &'a Bath<'a>, beta: f64, coupling: f64) -> Self {
        let bath = states.bath;
        let seed = bath.crossing_seed(beta);
        let golden = bath.require_rate(beta).and_then(|_| {
            let path = instanton(bath, beta, coupling)?;
            let exact = bath.exact_rate(beta, coupling).ok();
            let log_rate = path.log_rate;
            golden_of(
                path,
                log_rate,
                exact.map(|rate| (rate.log_rate, rate.error)),
            )
        });
        Self {
            states,
            beta,
            unit: coupling.abs(),
            minimum: seed.reactant,
            crossing: seed.hop,
            frequencies: bath.frequencies().to_vec(),
            golden,
            raised: None,
        }
    }
}

impl<'a> Reaction<'a, Diabatic> {
    /// `states` has the wells that the file lists, and `all` also those that it does not. `waves` are
    /// those of `all`, or `None` when they are switched off.
    fn new(
        states: &'a Diabatic,
        all: &Diabatic,
        waves: Option<&ByWaves>,
        temperature: f64,
    ) -> Result<Self, SiError> {
        let beta = 1.0 / (KB_HARTREE * temperature);
        let [crossing] = states.crossings.as_slice() else {
            return Err(SiError::value(format!(
                "the two states have {} crossings, and any-coupling joins the limits of one",
                states.crossings.len()
            )));
        };
        let [frequencies] = states.frequencies.as_slice() else {
            return Err(SiError::value(format!(
                "the reactant has {} minima in `minima_bohr`, and any-coupling joins the limits \
                 of one",
                states.frequencies.len()
            )));
        };
        let golden = || {
            let (path, merging) = states.only_path(beta)?;
            let [partition, _] = states.log_partitions(beta)?;
            let log_rate = path.log_rate_times_zr - partition;
            let exact = states.exact(beta).ok();
            let exact = exact.map(|exact| (exact.log_rate, 0.0));
            if let Some(ratio) = merging {
                if exact.is_none() {
                    return Err(SiError::value(unreliable(ratio)));
                }
                return Ok(Golden {
                    warning: Some(format!(
                        "{}. The golden rule of the row is the exact one, and the limit of the \
                         lower surface is from the path",
                        unreliable(ratio)
                    )),
                    away: ln_certified(ratio).abs(),
                    is_doubtful: true,
                    ..golden_of(path, log_rate, exact)?
                });
            }
            if exact.is_some() {
                return golden_of(path, log_rate, exact);
            }
            let time = beta - path.orbit.tau();
            let orders = states.harmonic_orders(beta, time, path.orbit.hop())?;
            let golden = golden_of(path, log_rate, None)?;
            // The integral over the time of quadratic states needs no steepest descent.
            if states.is_harmonic() && orders.is_some() {
                return Ok(golden.with_orders(orders, true));
            }
            let doubts = states.doubts(beta)?;
            let golden = match doubts.levels {
                Some(_) => golden,
                None => golden.with_orders(orders, false),
            };
            Ok(golden.with_doubts(doubts))
        };
        let golden = golden().and_then(|golden| {
            let is_exact = golden.method == "exact";
            let mut is_known = true;
            let unlisted = match all.unlisted_places().filter(|_| is_exact) {
                Some(places) => {
                    let limit = |path: &LobattoGoldenRate| ln_speed_over_golden(all, 1.0, path);
                    let own = golden.instanton + limit(&golden.path)?;
                    let gain = (all.ln_way_to_unlisted(beta)? - own)
                        .min(golden.log_rate - golden.instanton);
                    Unlisted::InGoldenRule {
                        changes: [all.log_share_of_first(beta)?, gain.max(0.0)],
                        places,
                        weak: all.ln_weak_factor(golden.log_rate, beta, limit).ok(),
                    }
                }
                None => {
                    let change;
                    (change, is_known) = all.change_by_unlisted(golden.instanton, beta)?;
                    Unlisted::InNoLimit(change)
                }
            };
            let further = all.wells_not_in_the_file(if is_exact {
                "only the exact golden rule has it: the rate on the lower surface counts the well \
                 of the file"
            } else {
                "the rate and the partition function count only the well of the file"
            });
            // The row of an instanton has these from the golden rule.
            let flat = (golden.method != "instanton")
                .then(|| all.flat_minima("the rate on the lower surface"))
                .flatten();
            let without_error = (!is_known).then(|| {
                "the `golden-rule` row with this well, which says how much the well changes the rate, \
                 has no error. So this rate has none"
                    .to_string()
            });
            let warnings = golden.warning.into_iter().chain(further);
            let unchecked = waves.is_none().then(|| ByWaves::NOT_CHECKED.to_string());
            let warnings = warnings.chain(without_error).chain(flat).chain(unchecked);
            let warnings: Vec<String> = warnings.collect();
            Ok(Golden {
                warning: (!warnings.is_empty()).then(|| warnings.join("; ")),
                unlisted,
                is_unknown: golden.is_unknown || !is_known,
                is_doubtful: golden.is_doubtful || !is_known,
                waves: (waves.and_then(|waves| waves.rate(temperature))).and_then(|rate| rate.ok()),
                ..golden
            })
        });
        Ok(Self {
            states,
            beta,
            unit: 1.0,
            minimum: states.minimum.clone(),
            crossing: crossing.clone(),
            frequencies: frequencies.clone(),
            golden,
            raised: None,
        })
    }
}

impl<'a> Reaction<'a, Effective> {
    fn new(
        states: &'a Effective,
        beta: f64,
        coupling: f64,
        crossed: &Crossed<'_>,
        weak: &WeakLimit,
    ) -> Self {
        let unit = 2.0 * ln_certified(coupling.abs());
        let by = states.raised;
        // The levels are those of the reactant, which the lower surface has too, so both rates
        // move. With the golden rule alone S-H at 99 K was off by 0.31 in `ln k` where both
        // give 0.07, at a weight of 0.22 for the lower surface.
        let log_rate = crossed.log_rate + weak.over_instanton.unwrap_or(0.0);
        let golden = states.golden(by, beta).map(|(log_effective, path)| {
            let instanton = log_effective + unit;
            let left_out = match crossed.log_ratio_to_exact {
                Some(orders) => ANHARMONIC_ORDERS * orders,
                None => ln_certified(APPROXIMATE),
            };
            let error = weak.error.map(|error| match weak.over_instanton {
                Some(_) => error,
                None => blue_norm2(&[error, GOLDEN_ERROR, left_out]),
            });
            Golden {
                log_rate,
                error,
                is_unknown: false,
                method: weak.method,
                instanton,
                scale: log_rate - instanton,
                levels: weak.over_instanton,
                apart: path.log_rate_times_zr + by * (beta - path.orbit.tau()) + unit
                    - crossed.log_internal,
                misfit: states.left,
                path,
                returned: None,
                warning: None,
                away: 0.0,
                added: [0.0; 2],
                is_doubtful: false,
                unlisted: Unlisted::InNoLimit(0.0),
                waves: None,
            }
        });
        Self {
            states,
            beta,
            unit: coupling.abs(),
            minimum: states.minimum.clone(),
            crossing: states.crossing.clone(),
            frequencies: states.frequencies.clone(),
            golden,
            raised: (by != 0.0).then(|| Order {
                by,
                crossing: states.raised_crossing.clone(),
                plain: states
                    .golden(0.0, beta)
                    .map(|(log_effective, path)| (path, log_rate - log_effective - unit)),
            }),
        }
    }
}

/// The golden rule of a molecule as the `golden-rule` command prints it.
struct WeakLimit {
    /// `ln k` of all crossings in atomic units.
    log_rate: f64,
    error: Option<f64>,
    status: &'static str,
    method: &'static str,
    /// `ln` of a rate from levels over the instanton.
    over_instanton: Option<f64>,
}

impl WeakLimit {
    /// `Err` has why the row has no paths, from which a coupling changes its rate.
    fn new(record: &GoldenRecord, crossings: &[Crossed<'_>]) -> Result<Self, Refusal> {
        let rates = crossings.iter().map(|crossed| crossed.log_rate);
        let instanton = rates.reduce(ln_sum);
        let sum = record.state_sum.as_ref();
        let sum = sum.filter(|sum| sum.refusal.is_none());
        let levels = record.level_mean.as_ref();
        let method = match (levels, sum) {
            (Some(_), _) => "levels",
            (_, Some(_)) => "state-sum",
            _ => "instanton",
        };
        let printed = record.ln_rate.map(|log| log + ln_certified(AU_TIME_S));
        let Some((instanton, printed)) = instanton.zip(printed) else {
            let of_sum = sum.and_then(|sum| sum.instanton.as_ref()?.refusal.clone());
            let of_levels = levels.and_then(|levels| levels.instanton_refusal.clone());
            let refusal = of_levels.or(of_sum).unwrap_or_else(|| {
                refused(&SiError::value(
                    "the golden rule is from an integral over real time",
                ))
            });
            return Err(Refusal {
                reason: format!(
                    "the golden rule has a rate and no instanton, and only its path says how the \
                     rate changes with the coupling: {}",
                    refusal.reason
                ),
                ..refusal
            });
        };
        let over_instanton = (method != "instanton").then_some(printed - instanton);
        Ok(Self {
            log_rate: over_instanton.map_or(instanton, |_| printed),
            error: record.ln_rate_error,
            status: record.status,
            method,
            over_instanton,
        })
    }
}

/// `ln` of the limit of the lower surface over the golden rule, see [`ln_speed_over_golden`]. An
/// inverted path has no such limit.
fn ln_limit_over_golden<S: TwoStates>(
    states: &S,
    factor: f64,
    path: &LobattoGoldenRate,
    beta: f64,
) -> Result<f64, SiError> {
    let tau = path.orbit.tau();
    if !(tau > 0.0 && tau < beta) {
        return Err(no_real_hop());
    }
    ln_speed_over_golden(states, factor, path)
}

/// `ln` of `hbar |dG/dtau| / (2 pi D^2)` for the coupling of `states` times `factor`.
fn ln_speed_over_golden<S: TwoStates>(
    states: &S,
    factor: f64,
    path: &LobattoGoldenRate,
) -> Result<f64, SiError> {
    let hop = path.orbit.hop();
    let [a, b] = [0, 1].map(|which| states.state(which, hop).gradient);
    let gap: Vec<f64> = b.iter().zip(&a).map(|(b, a)| b - a).collect();
    let speeds = path.orbit.hop_velocities()?;
    let speeds = speeds.map(|velocity| exact_dot_f64(&gap, &velocity).abs());
    let speed = (speeds[0] * speeds[1]).sqrt();
    if !(speed > 0.0 && speed.is_finite()) {
        return Err(no_real_hop());
    }
    let coupling = factor * states.coupling(hop).energy.abs();
    Ok(ln_certified(speed) - ln_certified(2.0 * PI) - 2.0 * ln_certified(coupling))
}

fn no_real_hop() -> SiError {
    SiError::value(
        "the reaction is in the inverted regime: the golden-rule path has no real hop over the \
         lower adiabatic surface, so there is no adiabatic limit to join",
    )
}

impl JoinedRecord {
    /// The rate at a weak coupling, which is `factor` times that of the file: the `exact` golden rule.
    fn fill_with_exact(&mut self, exact: &WaveRate, factor: f64, beta: f64) {
        let ln_rate = exact.log + 2.0 * ln_certified(factor);
        let reduced = (ln_rate + ln_certified(beta)) / LN_10;
        let next_order = exact.next_order * factor * factor;
        let error = exact.log_error()
            + ERROR_OVER_NEXT_ORDER * next_order
            + ERROR_OVER_WEIGHT * self.adiabatic_weight.unwrap_or(1.0);
        let is_large = !(next_order <= SMALL_NEXT_ORDER);
        let errors = JoinedErrors {
            golden_rule: Some(error / LN_10),
            ..JoinedErrors::default()
        };
        self.status = match is_large {
            true => "approximate",
            false => status_of(error / LN_10),
        };
        self.rate_method = Some("golden-rule");
        self.next_order_in_coupling = Some(next_order);
        self.golden_rule_method = Some(exact.known().source);
        self.log10_golden_rule = Some(reduced);
        self.rate_per_s = Some(exp_certified(ln_rate - ln_certified(AU_TIME_S)));
        self.log10_reduced_rate = Some(reduced);
        self.log10_error = errors.total();
        self.errors = Some(errors);
        self.warning = is_large.then(|| {
            format!(
                "the next order in the coupling is {next_order:.2e} of the rate, mostly because a \
                 narrow level of the product lies next to one of the reactant. The rate is that of \
                 the lowest order"
            )
        });
    }

    /// Takes the rate with the coupling to all orders. When its error is too large to say anything,
    /// the row keeps its own rate, which is `ok` only if its error holds that one. Levels of the
    /// reactant that were not found are in the warning in both cases.
    pub(super) fn take_all_orders(&mut self, found: &Result<WaveRate, SiError>) {
        let mut record = OutgoingWavesRecord::to_all_orders(found);
        if let Ok(rate) = found {
            let beta = 1.0 / (KB_HARTREE * self.temperature_k);
            let reduced = (rate.log + ln_certified(beta)) / LN_10;
            let error = rate.log_error() / LN_10;
            let in_error = |levels| format!("{levels}; the error has all that they can add");
            let not_found = rate.not_found.map(in_error);
            if error <= LARGEST_ERROR {
                self.status = "ok";
                self.rate_method = Some(rate.known().source);
                self.rate_per_s = Some(exp_certified(rate.log - ln_certified(AU_TIME_S)));
                self.log10_reduced_rate = Some(reduced);
                self.log10_error = Some(error);
                self.errors = None;
                let warnings = [CLOSED_WELL.to_string()].into_iter().chain(not_found);
                self.warning = Some(warnings.collect::<Vec<_>>().join("; "));
                self.refusal = None;
            } else {
                let error = format!(
                    "the estimated error of the log10 of the rate is {error:.2}, and above \
                     {LARGEST_ERROR} the rate would say too little"
                );
                let reasons = [error].into_iter().chain(not_found);
                let reasons = reasons.collect::<Vec<_>>().join("; ");
                record.refusal = Some(refused(&SiError::value(reasons)));
                self.compare_with(reduced);
                if let Some(levels) = rate.not_found {
                    self.warn(format!(
                        "the outgoing waves have no rate for this row: {levels}"
                    ));
                }
            }
        }
        self.outgoing_waves = Some(record);
    }

    /// Marks an `ok` row whose error does not hold the rate from the outgoing waves.
    fn compare_with(&mut self, waves: f64) {
        let Some(own) = self.log10_reduced_rate.filter(|_| self.status == "ok") else {
            return;
        };
        let away = waves - own;
        if self.log10_error.is_some_and(|error| away.abs() <= error) {
            return;
        }
        self.status = "approximate";
        self.log10_error = None;
        self.warn(format!(
            "the outgoing waves have 10^{away:.1} times the rate of this row, which its error does \
             not hold, and their own error is too large to take their rate"
        ));
    }

    fn warn(&mut self, warning: String) {
        let warnings = self.warning.take().into_iter().chain([warning]);
        self.warning = Some(warnings.collect::<Vec<_>>().join("; "));
    }
}

/// The slow states with their golden-rule path. It starts at `crossing`, with `share` of the
/// thermal time on the reactant.
struct SlowPath<'a, S> {
    states: Raised<'a, Slow<'a, S>>,
    crossing: Vec<f64>,
    share: f64,
    turning: [Option<Vec<f64>>; 2],
}

impl<S: TwoStates> ThermalPaths for SlowPath<'_, S> {
    fn options(&self, beta: f64) -> LobattoGoldenOptions {
        let (newton_tolerance, newton_goal) = self.states.path_tolerance(beta);
        LobattoGoldenOptions {
            reactant_check: ReactantCheck::NoReactant,
            hop_held: true,
            newton_tolerance,
            newton_goal,
            ..LobattoGoldenOptions::default()
        }
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let states = &self.states;
        let [reactant, product] = [0, 1].map(|which| Surface { states, which });
        let masses = states.masses().to_vec();
        let mut pair = DiabaticPair::new(reactant, product, coupling, 1.0, masses, beta)?;
        let [turning_reactant, turning_product] = self.turning.clone();
        let seed = LobattoGoldenSeed {
            hop: self.crossing.clone(),
            tau: self.share * beta,
            reactant: states.states.minimum.clone(),
            reactant_energy_override: Some(0.0),
            turning_reactant,
            turning_product,
        };
        lobatto_golden_rule_rate(&mut pair, &seed, options)
    }
}

/// The joined rate with its parts, all in atomic units.
struct Joined {
    ln_rate: f64,
    weight: f64,
    errors: JoinedErrors,
    lower: LowerRate,
}

impl<S: TwoStates + Sync> Reaction<'_, S> {
    /// The joined rate where the modes above `line` only make the coupling smaller.
    fn joined(&self, modes: &Modes, line: f64, factor: f64) -> Result<Joined, SiError> {
        let beta = self.beta;
        let golden = self.golden.as_ref().map_err(SiError::clone)?;
        let ln_golden = golden.log_rate + 2.0 * ln_certified(factor);
        let ends = [&self.minimum[..], &self.crossing[..]];
        let factor = factor * self.unit;
        let by = self.raised.as_ref().map_or(0.0, |order| order.by);
        let Some(slow) = modes.slow(self.states, ends, line, beta)? else {
            let path = &golden.path;
            let states = &Raised {
                states: self.states,
                by,
            };
            let cusp = CuspOrbit {
                ln_rate: golden.instanton + ln_limit_over_golden(states, self.unit, path, beta)?,
                action: path.orbit.action(),
                sides: [0, 1].map(|state| path.orbit.path(state)),
            };
            let crossing = self
                .raised
                .as_ref()
                .map_or(ends[1], |order| &order.crossing);
            let plain = LowerSurface {
                states: self.states,
                factor,
            };
            let well = plain.well(ends[0], ends[1], &self.frequencies, beta)?;
            let mut surface = LowerSurface { states, factor };
            let mut lower = surface.rate(&well, crossing, &self.frequencies, beta, &cusp)?;
            lower.limit_error = lower.limit_error.hypot(golden.away);
            lower.ln_rate += golden.scale;
            lower.limit += golden.scale;
            return Ok(golden.join(ln_golden, 0.0, lower));
        };
        let states = Raised { states: &slow, by };
        let (crossing, share) = if self.raised.is_some() {
            lowest_crossing(&states, golden.path.orbit.hop(), beta)
                .map_err(|error| SiError::value(format!("{error} without the fast modes")))?
        } else {
            (slow.crossing.clone(), slow.share)
        };
        let mut slowest = SlowPath {
            states,
            crossing,
            share,
            turning: [None, None],
        };
        let path = instanton(&slowest, beta, 1.0).or_else(|error| {
            if self.raised.is_none() {
                return Err(error);
            }
            // A cold path rests far from the crossing. That of all modes shows where.
            let orbit = &golden.path.orbit;
            slowest.share = orbit.tau() / beta;
            slowest.turning = [orbit.turning_reactant(), orbit.turning_product()]
                .map(|place| Some(place.to_vec()));
            instanton(&slowest, beta, 1.0)
        })?;
        let numerical = path.error.total().unwrap_or(GOLDEN_ERROR);
        let ln_slow = path.log_rate_times_zr - slow.log_partition(beta)?
            + slow.log_square(path.orbit.hop(), factor);
        let cusp = CuspOrbit {
            ln_rate: ln_slow + ln_limit_over_golden(&slowest.states, factor, &path, beta)?,
            action: path.orbit.action(),
            sides: [0, 1].map(|state| path.orbit.path(state)),
        };
        let plain = LowerSurface {
            states: &slow,
            factor,
        };
        let well = plain.well(&slow.minimum, &slow.crossing, &slow.frequencies, beta)?;
        let mut surface = LowerSurface {
            states: &slowest.states,
            factor,
        };
        let mut lower = surface.rate(&well, &slowest.crossing, &slow.frequencies, beta, &cusp)?;
        lower.ln_rate += ln_golden - ln_slow;
        lower.limit += ln_golden - ln_slow;
        lower.limit_error = lower.limit_error.hypot(golden.away);
        Ok(golden.join(ln_golden, numerical, lower))
    }

    fn row(&self, temperature: f64, factor: f64, keep_fast_modes: bool) -> JoinedRecord {
        let started = Instant::now();
        let mut row = JoinedRecord {
            temperature_k: temperature,
            coupling_factor: factor,
            status: "refused",
            ..JoinedRecord::default()
        };
        if let Err(error) = self.fill(&mut row, factor, keep_fast_modes) {
            row.status = "refused";
            row.refusal = Some(refused(&error));
        }
        row.wall_seconds = started.elapsed().as_secs_f64();
        row
    }

    fn fill(
        &self,
        row: &mut JoinedRecord,
        factor: f64,
        keep_fast_modes: bool,
    ) -> Result<(), SiError> {
        let beta = self.beta;
        let reduced = |ln_rate: f64| (ln_rate + ln_certified(beta)) / LN_10;
        let golden = self.golden.as_ref().map_err(SiError::clone)?;
        let hop = golden.path.orbit.hop();
        let coupling = factor * self.unit * self.states.coupling(hop).energy.abs();
        let ln_golden = golden.log_rate + 2.0 * ln_certified(factor);
        row.coupling_cm1 = Some(coupling / INVERSE_CM);
        row.coupling_over_kt = Some(beta * coupling);
        row.log10_golden_rule = Some(reduced(ln_golden));
        row.golden_rule_method = Some(golden.method);
        row.correlation_return = golden.returned;
        row.warning = golden.warning.clone();

        let plain = match &self.raised {
            Some(order) => order.plain.as_ref().map(|(path, scale)| (path, *scale)),
            None => Ok((&golden.path, golden.scale)),
        };
        let mean_field = plain.map_err(SiError::clone).and_then(|(path, scale)| {
            let sides = [0, 1].map(|state| path.orbit.path(state));
            let rate = self.mean_field(row, factor, path.orbit.hop(), &sides)?;
            Ok((rate, scale))
        });
        match mean_field {
            Ok((rate, scale)) => {
                let ln_rate = rate.ln_rate + scale;
                row.log10_mean_field = Some(reduced(ln_rate));
                row.mean_field_error = Some(rate.error / LN_10);
                let whole = LowerSurface {
                    states: self.states,
                    factor: factor * self.unit,
                };
                // The reactant can be lost on the lower surface, and then this value is null.
                row.log10_mean_field_coupled_reactant = whole
                    .deeper(&self.minimum, &self.frequencies, beta)
                    .ok()
                    .map(|deeper| reduced(ln_rate - deeper));
            }
            Err(error) => row.mean_field_refusal = Some(refused(&error).reason),
        }

        let modes = Modes::at(self.states, &self.crossing)?;
        let coupling = factor * self.unit * self.states.coupling(&self.crossing).energy.abs();
        let between = modes.line(coupling, beta)?;
        let line = if keep_fast_modes {
            f64::INFINITY
        } else {
            row.fast_modes_from_cm1 = Some(between / INVERSE_CM);
            between
        };
        let left_out = modes.above(line).map(|w| w / INVERSE_CM);
        row.fast_modes_left_out_cm1 = Some(left_out.collect());
        row.fast_mode_share = Some(modes.fast(line));
        row.fast_mode_factor = Some(modes.dressing(line, beta));

        let highest = modes.highest_frequency();
        let moved = if keep_fast_modes {
            vec![between]
        } else {
            MOVED_LINES.map(|shift| shift * between).to_vec()
        };
        let mut lines = vec![line];
        // A line above all modes is as good as any other one there.
        lines.extend(moved.iter().filter(|moved| line.min(**moved) < highest));
        let mut found: Vec<Result<Joined, SiError>> = lines
            .par_iter()
            .map(|line| self.joined(&modes, *line, factor))
            .collect();
        let moved = found.split_off(1);
        let own = found.remove(0)?;
        let Joined {
            ln_rate,
            weight,
            mut errors,
            lower,
        } = own;
        row.log10_lower_surface_limit = Some(reduced(lower.limit));
        row.log10_lower_surface = Some(reduced(lower.ln_rate));
        row.lower_surface_method = Some(lower.method.name());
        row.barrier_kcal_mol = Some(lower.barrier / beta / KCAL_MOL);
        row.crossover_ratio = Some(lower.crossover_ratio);
        row.log10_thermal_growth = Some(lower.thermal_growth() / LN_10);
        row.adiabatic_weight = Some(weight);
        if let Some(exact) = golden.waves.as_ref().filter(|_| weight <= WEAK) {
            row.fill_with_exact(exact, factor, beta);
            return Ok(());
        }
        let low = lower.method == Method::LowBarrier;
        for (joined, moved) in moved.into_iter().zip(&lines[1..]) {
            let change = match joined {
                Ok(joined) => (joined.ln_rate - ln_rate).abs(),
                // The barrier that is lost there is all that keeps the rate below that of a
                // surface without one.
                Err(_) if low => lower.barrier.max(1.0),
                Err(error) if keep_fast_modes => {
                    return Err(SiError::value(format!(
                        "whether the fast modes are kept decides whether there is a rate. \
                         Without those above {:.0} cm^-1 {error}",
                        moved / INVERSE_CM
                    )))
                }
                Err(error) => {
                    return Err(SiError::value(format!(
                        "the line between fast and slow modes decides whether there is a rate. It \
                         is at {:.0} cm^-1, and with a line at {:.0} cm^-1 {error}",
                        line / INVERSE_CM,
                        moved / INVERSE_CM
                    )))
                }
            };
            errors.fast_modes = errors.fast_modes.max(change);
        }
        // Without a coupling the states change nothing, because the golden rule is not theirs.
        let grown = (lower.ln_rate - lower.limit).abs().min(1.0);
        errors.effective_states = golden.apart.hypot(golden.misfit) * weight.max(grown);
        if !matches!(golden.method, "exact" | "levels") && golden.levels.is_none() {
            let coupling = self.states.coupling(&self.crossing);
            let spread = modes.spread(&coupling, self.states.masses(), beta);
            errors.coupling_change = (1.0 - weight) * ln_certified(1.0 + spread);
        }
        golden.require_wells(weight, factor)?;
        let error = errors.known() / LN_10;
        let unlisted = golden.change_by_unlisted(weight);
        let is_doubtful = golden.is_doubtful || unlisted > SMALL_UNLISTED || golden.waves.is_some();
        row.status = match is_doubtful {
            true => "approximate",
            false => status_of(error),
        };
        let own = golden.without_doubts(errors.known(), weight, &lower) / LN_10;
        if own > LARGEST_ERROR && !low {
            return Err(SiError::value(format!(
                "the estimated error of the log10 of the rate is {error:.2}, and above \
                 {LARGEST_ERROR} the rate would say too little. Its largest part is {}. A smaller \
                 coupling usually has a smaller error, and an exact method for the bath has none of \
                 these. The golden rule of the row is no substitute",
                errors.largest(keep_fast_modes)
            )));
        }
        errors.golden_rule = errors.golden_rule.filter(|_| !golden.is_unknown);
        if let Some(exact) = &golden.waves {
            let away = exact.log - golden.log_rate;
            let is_inside = |error: &f64| away.abs() <= error + exact.log_error();
            let is_inside = golden.error.as_ref().is_some_and(is_inside);
            errors.golden_rule = errors.golden_rule.filter(|_| is_inside);
            let beside = format!(
                "the exact golden rule, with what comes back from the product, is {:.2e} times that \
                 of this row. The coupling is too strong here to take it alone, and the lower surface \
                 leaves out what comes back",
                exp_certified(away)
            );
            let warnings = row.warning.take().into_iter().chain([beside]);
            row.warning = Some(warnings.collect::<Vec<_>>().join("; "));
        }
        row.rate_method = Some("joined");
        row.rate_per_s = Some(exp_certified(ln_rate - ln_certified(AU_TIME_S)));
        row.log10_reduced_rate = Some(reduced(ln_rate));
        row.log10_error = errors.total().map(|error| error / LN_10);
        row.errors = Some(errors.scaled(1.0 / LN_10));
        Ok(())
    }
}

impl<S: TwoStates> Reaction<'_, S> {
    fn mean_field(
        &self,
        row: &mut JoinedRecord,
        factor: f64,
        hop: &[f64],
        sides: &[Side; 2],
    ) -> Result<MeanFieldRate, SiError> {
        let theory = MeanField {
            states: self.states,
            factor: factor * self.unit,
        };
        let ratio = theory.crossover_ratio(&self.crossing, self.beta)?;
        row.mean_field_crossover_ratio = Some(ratio);
        if !(ratio > 1.0) {
            return Err(SiError::value(
                "the temperature is above the crossover of the mean-field theory",
            ));
        }
        theory.rate(&Start { hop, sides }, &self.frequencies, self.beta)
    }
}

/// A row over a low barrier keeps its rate with a larger error than this, and so does one whose
/// golden-rule row makes the error that large. Any other one is refused.
fn status_of(log10_error: f64) -> &'static str {
    if log10_error > LARGEST_ERROR {
        "approximate"
    } else {
        "ok"
    }
}

/// By how much the logarithm of a rate with the `weight` of the lower surface changes with that of
/// the limit. This is minus the weight of the golden rule, and `weight` when the rate on the lower
/// surface moves with the limit. A rate from its own orbit moves with it only by the errors that
/// both orbits have in common, whose part is not known.
fn limit_weight(weight: f64, lower: &LowerRate) -> f64 {
    if lower.follows_limit {
        weight
    } else {
        weight.max(1.0 - weight)
    }
}

/// The published formula multiplies the golden rule by the growth of the lower-surface rate with
/// the coupling `D`. For particles that cross by heat it is about `exp(beta D)`, which is linear
/// in `D`, while the exact rate has even powers alone. At a weak coupling such a particle is on
/// the upper surface as often as on the lower one, and the mean of both is `cosh(beta D)`. The
/// adiabatic share of the rate keeps the growth of the lower surface.
fn join(ln_golden: f64, golden_error: Option<f64>, lower: LowerRate) -> Joined {
    let golden_weight = 1.0 / (1.0 + exp_certified(ln_golden - lower.limit));
    let weight = 1.0 / (1.0 + exp_certified(lower.limit - ln_golden));
    let lower = lower.with_weight(weight);
    let formula = ln_certified(1.0 + LARGEST_THEORY_ERROR);
    let upper = 1.0 + 0.5 * golden_weight * expm1_certified(-2.0 * lower.thermal_growth());
    let ln_upper = ln_certified(upper);
    let without_growth = weight + golden_weight * exp_certified(lower.limit - lower.ln_rate);
    let errors = JoinedErrors {
        formula: formula * (weight / FULL_ERROR_FROM).min(1.0),
        golden_rule: golden_error.map(|error| golden_weight * error),
        lower_surface: lower.error,
        lower_surface_limit: limit_weight(weight, &lower) * lower.limit_error,
        reactant: lower.reactant,
        growth: (ln_certified(without_growth) - ln_upper).abs(),
        fast_modes: 0.0,
        effective_states: 0.0,
        coupling_change: 0.0,
    };
    Joined {
        ln_rate: lower.ln_rate + ln_certified(weight) + ln_upper,
        weight,
        errors,
        lower,
    }
}

fn rows<S: TwoStates + Sync>(
    reaction: &Reaction<'_, S>,
    config: &JoinedConfig,
    temperature: f64,
) -> Vec<JoinedRecord> {
    let factors = config.coupling_factors.iter();
    factors
        .map(|factor| reaction.row(temperature, *factor, config.keep_fast_modes))
        .collect()
}

/// The outgoing waves of two states: with the coupling to all orders for two coordinates, and to the
/// lowest order for three.
struct WavesOfStates {
    all_orders: ByWaves<Vec<AllOrders>>,
    lowest: ByWaves,
}

impl WavesOfStates {
    fn new(states: &Diabatic, config: &JoinedConfig, is_on: bool) -> Self {
        let (temperatures, factors) = (&config.temperatures, &config.coupling_factors);
        Self {
            all_orders: ByWaves::to_all_orders(states, temperatures, factors, is_on),
            lowest: ByWaves::of_one_well(states, temperatures, is_on),
        }
    }

    /// `None` when the waves are switched off.
    fn lowest_order(&self) -> Option<&ByWaves> {
        let is_off = matches!(self.all_orders, ByWaves::SwitchedOff)
            || matches!(self.lowest, ByWaves::SwitchedOff);
        (!is_off).then_some(&self.lowest)
    }
}

/// The rows of a molecule at one temperature.
fn molecule_rows(
    molecule: &Molecule,
    places: &Places,
    config: &JoinedConfig,
    (temperature, coupling): (f64, f64),
) -> Vec<JoinedRecord> {
    let beta = 1.0 / (KB_HARTREE * temperature);
    let before = molecule.engine_calls();
    let (mut record, crossings) = molecule.thermal(temperature, coupling);
    let between = molecule.engine_calls();
    let couplings: Vec<f64> = config
        .coupling_factors
        .iter()
        .map(|factor| factor * coupling.abs())
        .collect();
    let golden = record.ln_rate.map(|log| log + ln_certified(AU_TIME_S));
    let weak = match record.refusal.take() {
        Some(refusal) => Err(refusal),
        None => WeakLimit::new(&record, &crossings),
    };
    let golden = weak.as_ref().map_or(golden, |weak| Some(weak.log_rate));
    let log10_golden_rule = |factor: f64| {
        golden.map(|golden| (golden + ln_certified(beta)) / LN_10 + 2.0 * factor.log10())
    };
    let refused_rows = |refusal: Refusal| -> Vec<JoinedRecord> {
        let row = |factor: &f64| JoinedRecord {
            temperature_k: temperature,
            coupling_factor: *factor,
            status: "refused",
            coupling_cm1: Some(factor * coupling.abs() / INVERSE_CM),
            coupling_over_kt: Some(factor * coupling.abs() * beta),
            log10_golden_rule: log10_golden_rule(*factor),
            refusal: Some(refusal.clone()),
            ..JoinedRecord::default()
        };
        config.coupling_factors.iter().map(row).collect()
    };
    let weak = match weak {
        Ok(weak) => weak,
        Err(refusal) => return refused_rows(refusal),
    };
    let kinds: Vec<Vec<JoinedRecord>> = crossings
        .iter()
        .map(|crossed| {
            let states = match places.effective(molecule, crossed, beta, &couplings) {
                Ok(states) => states,
                Err(error) => return refused_rows(refused(&error)),
            };
            let reaction = Reaction::<Effective>::new(&states, beta, coupling, crossed, &weak);
            let mut rows = rows(&reaction, config, temperature);
            for row in &mut rows {
                let golden = reaction.golden.as_ref().ok();
                row.effective_over_engine = golden.map(|own| exp_certified(own.apart));
                row.effective_misfit_over_kt = Some(states.left);
                row.effective_places = Some(states.places);
            }
            rows
        })
        .collect();
    let calls = || {
        let after = molecule.engine_calls()?;
        Some([between? - before?, after - between?])
    };
    let left_out = record.reach.as_ref().map(|reach| &reach.not_covered[..]);
    let warnings = record.warning.iter().chain(left_out.unwrap_or_default());
    let warnings: Vec<&str> = warnings.map(String::as_str).collect();
    let warning = (!warnings.is_empty()).then(|| warnings.join("; "));
    let mut rows = sum_of_kinds(kinds);
    for row in &mut rows {
        // Of all kinds of crossings, also where the row has no other rate.
        row.log10_golden_rule = log10_golden_rule(row.coupling_factor);
        row.golden_rule_method = Some(weak.method);
        if row.status == "ok" {
            row.status = weak.status;
        }
        row.engine_calls = calls();
        row.correlation_return = record.correlation_return;
        row.warning = warning.clone();
        if crossings.iter().any(|crossed| crossed.is_open) {
            row.log10_error = None;
        }
    }
    rows
}

/// The rows of a molecule whose isotopes make different kinds of crossings. Their rates add up,
/// and the rest of a row is that of the fastest kind. A kind without a rate leaves none.
fn sum_of_kinds(kinds: Vec<Vec<JoinedRecord>>) -> Vec<JoinedRecord> {
    let mut kinds = kinds.into_iter();
    let first = kinds.next().unwrap_or_default();
    kinds.fold(first, |sum, kind| {
        let pairs = sum.into_iter().zip(kind);
        pairs.map(|(a, b)| sum_of_rows(a, b)).collect()
    })
}

/// `ln(e^a + e^b)`.
fn ln_sum(a: f64, b: f64) -> f64 {
    a.max(b) + ln_certified(1.0 + exp_certified(-(a - b).abs()))
}

fn sum_of_rows(a: JoinedRecord, b: JoinedRecord) -> JoinedRecord {
    if a.refusal.is_some() {
        return a;
    }
    if b.refusal.is_some() {
        return b;
    }
    let (mut most, least) = if a.log10_reduced_rate >= b.log10_reduced_rate {
        (a, b)
    } else {
        (b, a)
    };
    let sum = |a: Option<f64>, b: Option<f64>| -> Option<f64> {
        Some(ln_sum(LN_10 * a?, LN_10 * b?) / LN_10)
    };
    let parts = [most.rate_per_s, least.rate_per_s].map(Option::unwrap_or_default);
    let share = parts[1] / (parts[0] + parts[1]);
    // The kinds have the same states, so the same part of their errors is not independent.
    let errors = most.errors.zip(least.errors);
    most.errors = errors.map(|(a, b)| a.with(&b, |a, b| (1.0 - share) * a + share * b));
    most.log10_error = most.errors.as_ref().and_then(JoinedErrors::total);
    most.status = (most.errors.as_ref()).map_or("refused", |errors| status_of(errors.known()));
    most.log10_mean_field_coupled_reactant = sum(
        most.log10_mean_field_coupled_reactant,
        least.log10_mean_field_coupled_reactant,
    );
    most.log10_mean_field = sum(most.log10_mean_field, least.log10_mean_field);
    most.log10_lower_surface = sum(most.log10_lower_surface, least.log10_lower_surface);
    most.log10_lower_surface_limit = sum(
        most.log10_lower_surface_limit,
        least.log10_lower_surface_limit,
    );
    most.log10_reduced_rate = sum(most.log10_reduced_rate, least.log10_reduced_rate);
    most.rate_per_s = Some(parts[0] + parts[1]);
    most.wall_seconds += least.wall_seconds;
    most
}

pub fn execute(config: &JoinedConfig) -> Result<JoinedReport, SiError> {
    input_range::require(&config.temperatures, &config.model)?;
    let (model, coupling) = config.model.build()?;
    input_range::require_warm(&config.temperatures, &model)?;
    let mut results = Vec::new();
    let places = Places::default();
    let moving = match &model {
        Model::Diabatic(states) => states.without_spectators()?,
        _ => None,
    };
    let with_waves = config.model.has_waves();
    let waves = match &model {
        Model::Diabatic(states) => {
            let of = |states| WavesOfStates::new(states, config, with_waves);
            [Some(of(states)), moving.as_ref().map(of)]
        }
        _ => [None, None],
    };
    for &temperature in &config.temperatures {
        let beta = 1.0 / (KB_HARTREE * temperature);
        results.extend(match &model {
            Model::SpinBoson(bath) => {
                let states = Bath::new(bath)?;
                rows(
                    &Reaction::<Bath>::new(&states, beta, coupling),
                    config,
                    temperature,
                )
            }
            Model::Diabatic(states) => {
                let left_out = match &moving {
                    Some(moving) if !moving.has_a_path_only_next_to(states, beta)? => Some(moving),
                    _ => None,
                };
                let all = left_out.unwrap_or(states);
                let listed = all.as_listed()?;
                let waves = waves[usize::from(left_out.is_some())].as_ref();
                let lowest = waves.and_then(WavesOfStates::lowest_order);
                let mut reaction = Reaction::<Diabatic>::new(&listed, all, lowest, temperature)?;
                if moving.is_some() && left_out.is_none() {
                    if let Ok(golden) = &mut reaction.golden {
                        golden.is_doubtful = true;
                    }
                }
                let mut rows = rows(&reaction, config, temperature);
                for (number, row) in rows.iter_mut().enumerate() {
                    let rate = waves.and_then(|waves| waves.all_orders.rate(temperature, number));
                    if let Some(rate) = rate {
                        row.take_all_orders(&rate);
                    }
                }
                rows
            }
            Model::Molecule(molecule) => {
                molecule_rows(molecule, &places, config, (temperature, coupling))
            }
            _ => {
                return Err(SiError::value(
                    "any-coupling takes the models spin-boson, diabatic and molecule",
                ))
            }
        });
    }
    Ok(JoinedReport {
        schema_version: 1,
        command: "any-coupling",
        validity: if config.keep_fast_modes {
            VALIDITY_WITH_FAST_MODES
        } else {
            VALIDITY
        },
        system: config.system.name.clone(),
        model: config.model.kind(),
        modes: model.modes(),
        keep_fast_modes: config.keep_fast_modes,
        provenance: provenance(),
        states: match &model {
            Model::Diabatic(states) => Some(states.summary()),
            _ => None,
        },
        molecule: match &model {
            Model::Molecule(molecule) => Some(molecule.summary()),
            _ => None,
        },
        results,
    })
}

const CSV_COLUMNS: &[&str] = &[
    "system",
    "command",
    "model",
    "modes",
    "temperature_k",
    "coupling_factor",
    "status",
    "coupling_cm1",
    "coupling_over_kt",
    "rate_per_s",
    "rate_method",
    "log10_reduced_rate",
    "log10_error",
    "log10_golden_rule",
    "golden_rule_method",
    "correlation_return",
    "log10_lower_surface",
    "lower_surface_method",
    "log10_lower_surface_limit",
    "adiabatic_weight",
    "error_formula",
    "error_golden_rule",
    "error_lower_surface",
    "error_lower_surface_limit",
    "error_reactant",
    "error_growth",
    "error_fast_modes",
    "error_effective_states",
    "error_coupling_change",
    "barrier_kcal_mol",
    "crossover_ratio",
    "log10_thermal_growth",
    "log10_mean_field",
    "log10_mean_field_coupled_reactant",
    "mean_field_error",
    "mean_field_crossover_ratio",
    "mean_field_refusal",
    "keep_fast_modes",
    "fast_modes_from_cm1",
    "fast_modes_left_out_cm1",
    "fast_mode_share",
    "fast_mode_factor",
    "effective_over_engine",
    "effective_misfit_over_kt",
    "warning",
    "refusal_kind",
    "refusal_reason",
    "git_sha",
];

fn render_csv(report: &JoinedReport) -> Result<String, SiError> {
    let failed = |error: csv::Error| SiError::runtime(format!("serialize CSV: {error}"));
    let mut writer = csv::Writer::from_writer(Vec::new());
    writer.write_record(CSV_COLUMNS).map_err(failed)?;
    for row in &report.results {
        let part = |of: fn(&JoinedErrors) -> f64| optional(row.errors.as_ref().map(of));
        let refusal = row.refusal.as_ref();
        let left_out = row.fast_modes_left_out_cm1.iter().flatten();
        let left_out: Vec<String> = left_out.map(|w| optional(Some(*w))).collect();
        let cells: [String; CSV_COLUMNS.len()] = [
            report.system.clone(),
            report.command.to_string(),
            report.model.to_string(),
            report.modes.to_string(),
            row.temperature_k.to_string(),
            row.coupling_factor.to_string(),
            row.status.to_string(),
            optional(row.coupling_cm1),
            optional(row.coupling_over_kt),
            optional(row.rate_per_s),
            row.rate_method.unwrap_or_default().to_string(),
            optional(row.log10_reduced_rate),
            optional(row.log10_error),
            optional(row.log10_golden_rule),
            row.golden_rule_method.unwrap_or_default().to_string(),
            optional(row.correlation_return),
            optional(row.log10_lower_surface),
            row.lower_surface_method.unwrap_or_default().to_string(),
            optional(row.log10_lower_surface_limit),
            optional(row.adiabatic_weight),
            part(|errors| errors.formula),
            optional(row.errors.as_ref().and_then(|errors| errors.golden_rule)),
            part(|errors| errors.lower_surface),
            part(|errors| errors.lower_surface_limit),
            part(|errors| errors.reactant),
            part(|errors| errors.growth),
            part(|errors| errors.fast_modes),
            part(|errors| errors.effective_states),
            part(|errors| errors.coupling_change),
            optional(row.barrier_kcal_mol),
            optional(row.crossover_ratio),
            optional(row.log10_thermal_growth),
            optional(row.log10_mean_field),
            optional(row.log10_mean_field_coupled_reactant),
            optional(row.mean_field_error),
            optional(row.mean_field_crossover_ratio),
            row.mean_field_refusal.clone().unwrap_or_default(),
            report.keep_fast_modes.to_string(),
            optional(row.fast_modes_from_cm1),
            left_out.join(" "),
            optional(row.fast_mode_share),
            optional(row.fast_mode_factor),
            optional(row.effective_over_engine),
            optional(row.effective_misfit_over_kt),
            row.warning.clone().unwrap_or_default(),
            refusal.map(|item| item.kind.clone()).unwrap_or_default(),
            refusal.map(|item| item.reason.clone()).unwrap_or_default(),
            report.provenance.git_sha.clone(),
        ];
        writer.write_record(&cells).map_err(failed)?;
    }
    let bytes = writer
        .into_inner()
        .map_err(|error| SiError::runtime(format!("finish CSV: {error}")))?;
    String::from_utf8(bytes).map_err(|error| SiError::runtime(format!("CSV UTF-8: {error}")))
}

/// Write the report to `path`, or to standard output without one.
pub fn write_or_print(
    report: &JoinedReport,
    format: OutputFormat,
    path: Option<&Path>,
) -> Result<(), SiError> {
    let text = match format.without_text()? {
        OutputFormat::Json => serde_json::to_string_pretty(report)
            .map(|text| text + "\n")
            .map_err(|error| SiError::runtime(format!("serialize JSON: {error}")))?,
        OutputFormat::Csv | OutputFormat::Text => render_csv(report)?,
    };
    write_text(&text, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part_of_the_limit(ln_golden: f64, follows_limit: bool) -> f64 {
        let lower = LowerRate {
            ln_rate: 0.5,
            error: 0.0,
            reactant: 0.0,
            method: if follows_limit {
                Method::Limit
            } else {
                Method::Uniform
            },
            limit: 0.0,
            limit_error: 0.3,
            follows_limit,
            thermal_rise: 0.0,
            crossover_ratio: 0.5,
            barrier: 5.0,
        };
        join(ln_golden, Some(0.0), lower).errors.lower_surface_limit
    }

    /// The waves can have a rate whose error is too large, and the row then has its own one.
    #[test]
    fn a_row_that_does_not_hold_the_outgoing_waves_has_no_error() {
        let row = |waves: f64| {
            let mut row = JoinedRecord {
                status: "ok",
                log10_reduced_rate: Some(-3.0),
                log10_error: Some(0.4),
                ..JoinedRecord::default()
            };
            row.compare_with(waves);
            row
        };
        let holds = row(-3.3);
        assert_eq!((holds.status, holds.log10_error), ("ok", Some(0.4)));
        for waves in [-3.5, 1.0, f64::NAN] {
            let row = row(waves);
            assert_eq!((row.status, row.log10_error), ("approximate", None));
            assert!(row.warning.is_some());
        }
    }

    #[test]
    fn the_error_of_the_limit_has_the_weight_that_the_limit_has_in_the_rate() {
        for ln_golden in [-3.0_f64, 0.0, 3.0] {
            let weight = 1.0 / (1.0 + (-ln_golden).exp());
            let found = [true, false].map(|follows| part_of_the_limit(ln_golden, follows));
            assert!((found[0] - 0.3 * weight).abs() < 1e-15, "{found:?}");
            let largest = weight.max(1.0 - weight);
            assert!((found[1] - 0.3 * largest).abs() < 1e-15, "{found:?}");
        }
    }

    /// The logarithm of the rate over the golden rule, and the parts of its error.
    fn joined(ln_golden: f64, rise: f64, thermal_rise: f64) -> (f64, JoinedErrors) {
        let limit = -3.0;
        let lower = LowerRate {
            ln_rate: limit + rise,
            error: 0.0,
            reactant: 0.0,
            method: Method::Limit,
            limit,
            limit_error: 0.0,
            follows_limit: true,
            thermal_rise,
            crossover_ratio: 0.5,
            barrier: 5.0,
        };
        let joined = join(ln_golden, Some(0.0), lower);
        (joined.ln_rate - ln_golden, joined.errors)
    }

    #[test]
    fn heat_puts_a_weakly_coupled_particle_on_both_surfaces() {
        for rise in [0.0_f64, 0.01, 0.5, 2.0] {
            let (ratio, errors) = joined(-60.0, rise, rise);
            let mean = rise.cosh().ln();
            assert!((ratio - mean).abs() < 1e-13, "{ratio} {mean}");
            assert!((errors.growth - mean).abs() < 1e-13, "{errors:?}");
            // Without heat the formula is that of the paper.
            let (ratio, errors) = joined(-60.0, rise, 0.0);
            assert!((ratio - rise).abs() < 1e-13, "{ratio} {rise}");
            assert!((errors.growth - rise).abs() < 1e-13, "{errors:?}");
        }
        // The particle crosses with less than the whole growth of the rate.
        assert_eq!(joined(-60.0, 0.5, 0.8).0, joined(-60.0, 0.5, 0.5).0);
        assert_eq!(joined(-60.0, -0.1, 0.3).0, joined(-60.0, -0.1, 0.0).0);
    }

    /// Over a low barrier the rate on the lower surface can be far below its own limit.
    #[test]
    fn a_low_barrier_goes_from_the_golden_rule_to_the_lower_surface() {
        let limit = -3.0;
        let over = |ln_golden: f64, change: f64| {
            let lower = LowerRate {
                ln_rate: limit + change,
                error: 0.0,
                reactant: 0.0,
                method: Method::LowBarrier,
                limit,
                limit_error: 0.0,
                follows_limit: false,
                thermal_rise: 0.2,
                crossover_ratio: 0.5,
                barrier: 1.0,
            };
            join(ln_golden, Some(0.0), lower)
        };
        let weak = over(-60.0, -4.0);
        assert!((weak.ln_rate + 60.0).abs() < 1e-13, "{}", weak.ln_rate);
        assert!(weak.errors.growth < 1e-13);
        let strong = over(60.0, -4.0);
        assert!((strong.ln_rate - (limit - 4.0)).abs() < 1e-13);
        let middle = over(limit, -4.0);
        let expected = limit - 0.5 * 4.0 + 0.5_f64.ln();
        assert!((middle.ln_rate - expected).abs() < 1e-13);
        // A growth with the coupling stays.
        let grown = over(-60.0, 0.1).ln_rate + 60.0;
        assert!((grown - 0.1_f64.cosh().ln()).abs() < 1e-13, "{grown}");
    }

    #[test]
    fn a_strong_coupling_leaves_the_rate_on_the_lower_surface() {
        let (ratio, errors) = joined(60.0, 2.0, 2.0);
        assert!((ratio + 60.0 - (-3.0 + 2.0)).abs() < 1e-13, "{ratio}");
        assert!(errors.growth < 1e-13);
    }
}
