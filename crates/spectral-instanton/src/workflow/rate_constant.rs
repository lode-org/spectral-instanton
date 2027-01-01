//! Absolute rate constants beside `ln κ`.
//!
//! `k_TST = (σ g‡/g_r) (2πβ)⁻¹ q‡/q_r e^{−β ΔV}` with harmonic vibrations and
//! rigid rotors, see [`super::rotor`], and `k = κ k_TST`, once with the recommended
//! `κ` of the row and once with the plain one of the single orbit. Two reactants
//! give cm³/s and one gives 1/s.
//!
//! The symmetry number of the saddle counts the saddles. The orbits can be fewer
//! or more, see [`super::symmetry`], and the two rates with `κ` count those.
//!
//! The reactants live on the surface of the saddle, with the same atoms. Two
//! reactants are evaluated in one geometry, far apart, so a surface with a
//! fixed number of atoms works and no energy of a separate calculation enters.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use maryada::{EnclosureOps, Interval, IntervalOps};
use rgsafemath_core::{exact_sum_f64, gamma};
use serde::{Deserialize, Serialize};

use super::further_hill;
use super::crossover::{self, Estimate};
use super::reactant_level::Level;
use super::rotor::{EqualPair, NuclearSpin, RotationCount, RotationModel, SpeciesRotor};
use super::saddle::{newton_step, shape, strain, Left, Target, NOISE_FACTOR};
use super::symmetry::Path as Places;
use super::{
    effective_temperature, read_con, read_xyz, resolve_path, torsion, Formula, Geometry,
    RateRecord, WorkflowCommand, WorkflowConfig, WorkflowReport,
};
use crate::cartesian::canonical_minimum;
use crate::cbe::{saddle_log_2sinh, saddle_modes};
use crate::line::{self, straighten, MolecularLine, Shape};
use crate::outward::{add_up, sub_down};
use crate::pbc::face_distances;
use crate::spectral::{self, ExternalMotion};
use crate::units::{ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM};
use crate::cold::CountedPes;
use crate::{ColdSystem, DirectionalProduct, Pes, PesDeriv, Phase, SiError, AMU, KB_DEFAULT};

/// CODATA 2018.
const ATOMIC_UNIT_OF_TIME_S: f64 = 2.418_884_326_585_7e-17;
/// CODATA 2018.
pub(super) const HARTREE_TO_WAVENUMBER: f64 = 219_474.631_363_20;
const HARTREE_TO_KCAL_MOL: f64 = 627.509_474;

/// Default of `separation_angstrom`.
const SEPARATION: f64 = 20.0;
/// Gradient norm at which L-BFGS hands over to Newton's method.
const LBFGS_GRADIENT: f64 = 1.0e-5;
/// Harmonic distance in hartree of a relaxed reactant from its minimum. The
/// atoms are then some 1e-10 bohr from it, which no frequency shows.
const MINIMUM_OFFSET: f64 = 1.0e-20;
/// The same distance above which a reactant is refused. Noisy forces end the
/// descent between the two.
const LARGEST_OFFSET: f64 = 1.0e-10;
const NEWTON_STEPS: usize = 12;
/// Least slope of the energy between two reactants at twice their distance,
/// over what the doubling changed and in units of the inverse distance. It is
/// 1 where the energy falls off as 1/r, 2/3 as 1/r² and 4/15 as 1/r⁴. Two
/// charges that lie off the centres of their molecules had 0.96 or more.
const CHARGED: f64 = 0.85;
/// Change of `ln ω` of a molecule per bohr that its atoms move. A Morse
/// oscillator has 1.5 times its steepness, which is 1.0 to 1.4 per bohr for
/// bonds to hydrogen and in N₂, and its two atoms move in opposite directions.
const STRETCH: f64 = 3.0;

const LEFT_OUT: [&str; 3] = [
    "anharmonicity: the vibrations of the reactants, of the saddle and across the path are \
     harmonic, unless the formula of the row integrates over one. An error bar has the first order \
     of this only with the table [anharmonic]",
    RIGID,
    "the error of the surface: no error bar covers it",
];
const RIGID: &str = "rotation-vibration coupling: every species rotates as a rigid body";
const RIGID_CLASSICAL: &str =
    "the levels of the rotation and rotation-vibration coupling: every species rotates as a rigid \
     classical body, as rotation = \"classical\" asks";

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateConstantConfig {
    /// Rotational symmetry number of the saddle.
    pub saddle_symmetry_number: Option<f64>,
    /// Electronic degeneracy of the saddle.
    pub saddle_electronic_degeneracy: Option<f64>,
    /// Closest approach of two reactants, 20 Å by default.
    pub separation_angstrom: Option<f64>,
    /// Quantum levels by default. `classical` is for a comparison with rates that
    /// were published with classical rotors.
    #[serde(default)]
    pub rotation: RotationModel,
    pub reactants: Vec<ReactantConfig>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReactantConfig {
    pub name: String,
    /// Atoms of the saddle geometry, counted from zero.
    pub atoms: Vec<usize>,
    /// Geometry of these atoms, in this order. Without it the atoms start
    /// where the saddle has them.
    pub geometry: Option<PathBuf>,
    pub symmetry_number: Option<f64>,
    pub electronic_degeneracy: Option<f64>,
    /// The gas of H₂, D₂ or T₂, the normal one by default.
    pub nuclear_spin: Option<NuclearSpin>,
}

/// What the rate constants of every row have in common.
#[derive(Clone, Debug, Serialize)]
pub struct RateConstantReport {
    pub unit: &'static str,
    /// Its fields are absent when `refusal` says why there is no rate constant.
    #[serde(flatten)]
    pub reaction: Option<ReactionSummary>,
    pub refusal: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReactionSummary {
    /// Saddle energy minus the energy of the reactants, without zero-point
    /// energy.
    pub barrier_hartree: f64,
    pub barrier_kcal_mol: f64,
    /// Energy that two charged reactants still had between them where the
    /// surface was evaluated. The barrier is without it. Absent where nothing
    /// was taken away.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extrapolated_hartree: Option<f64>,
    pub symmetry_factor: f64,
    /// The same factor from the geometries, with half a symmetry number for a
    /// species that differs from its mirror image.
    pub geometric_symmetry_factor: f64,
    pub electronic_factor: f64,
    pub saddle: SpeciesSummary,
    pub reactants: Vec<SpeciesSummary>,
    /// Inputs that the configuration did not give, with the value taken.
    pub assumed: Vec<String>,
    pub left_out: Vec<String>,
    /// Surface calls for the saddle and the reactants, which the
    /// `evaluations` of the rows leave out.
    pub forces: u64,
    pub hvps: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SpeciesSummary {
    pub name: String,
    pub atoms: Vec<usize>,
    pub geometry: String,
    pub symmetry_number: f64,
    pub electronic_degeneracy: f64,
    /// How the rotation is counted. `None` for an atom.
    pub rotation: Option<RotationCount>,
    /// The gas whose levels are counted. `None` for all but H₂, D₂ and T₂.
    pub nuclear_spin: Option<NuclearSpin>,
    #[serde(skip)]
    pub(super) pair: Option<EqualPair>,
    pub frequencies_cm1: Vec<f64>,
    pub imaginary_frequency_cm1: Option<f64>,
}

impl SpeciesSummary {
    /// How the rotation is counted, in words. `None` for an atom.
    pub(super) fn rotation(&self) -> Option<String> {
        let text = match self.rotation? {
            RotationCount::QuantumLevels => "over quantum levels",
            RotationCount::FirstQuantumCorrection => "classical with the first quantum correction",
            RotationCount::Classical => "classical",
        };
        let gas = self.pair.zip(self.nuclear_spin).map(|(pair, spin)| {
            let isotope = pair.isotope;
            match spin {
                NuclearSpin::Normal => {
                    format!(" of normal {isotope} (ortho to para {})", pair.ratio())
                }
                NuclearSpin::Equilibrium => {
                    format!(" of {isotope} with ortho and para in equilibrium")
                }
                NuclearSpin::Para => format!(" of para-{isotope}"),
                NuclearSpin::Ortho => format!(" of ortho-{isotope}"),
            }
        });
        Some(format!("{text}{}", gas.unwrap_or_default()))
    }
}

const UNREPORTED_PRODUCTS: &str =
    "the error of the vibrations: this surface reports no error of its Hessian products";

/// The rate constants of one row.
#[derive(Clone, Debug, Serialize)]
pub struct RowRateConstants {
    pub unit: &'static str,
    pub harmonic_tst: RateConstant,
    /// From the recommended `ln κ` of the row. `None` where the configuration
    /// asks for no recommendation, unless the row has an integrated rate only.
    pub recommended: Option<RateConstant>,
    /// From the plain `ln κ` of the single orbit, also where another formula is
    /// recommended. `None` where the row has none.
    pub plain_instanton: Option<RateConstant>,
    /// Orbits for each saddle that `recommended` counts, and `plain_instanton`.
    /// `None` where the symmetry of the orbit is not known. It counts as 1 then.
    pub recommended_orbits: Option<f64>,
    pub plain_orbits: Option<f64>,
    /// By how much the logarithm of `plain_instanton` is too large by estimate,
    /// because the mode that takes the orbit to its mirror image is soft and is
    /// taken as harmonic. Its size is in the bar of `plain_instanton`, and in that
    /// of `recommended` where no integral over a soft mode replaces it. `None`
    /// where it is below 0.1 or does not apply.
    pub soft_mirror_mode: Option<f64>,
    /// What the quantum levels of the rotation change in the logarithm of every
    /// constant of the row, against classical rotors.
    pub quantum_rotation: f64,
    /// By how much the logarithm of `recommended` is too large by estimate, because
    /// the molecules with odd `J` have their lowest level above that of the
    /// reactants. It is in `lower` of `recommended` and not in its bar. `None` where
    /// it does not apply or the energies of the rate are not known.
    pub odd_level: Option<f64>,
}

/// What the symmetry of the orbits of one row does to its rate constants.
#[derive(Clone, Copy, Debug, Default)]
struct Counted {
    /// Orbits for each saddle of the recommended and of the plain rate.
    orbits: [Option<f64>; 2],
    /// What the bars of the two take for it, infinite where that is unknown.
    bars: [f64; 2],
    soft_mirror_mode: Option<f64>,
}

/// A value below the range of the binary64 numbers is zero, one above it is
/// infinite, and `ln_value` still holds it.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct RateConstant {
    pub value: f64,
    pub ln_value: f64,
    /// Estimated error of `ln_value`, of the approximation as well as of the
    /// calculation. `None` where nothing measures the approximation, as for
    /// the harmonic rate.
    pub bar: Option<f64>,
    /// `value e^{∓bar}`, rounded outward. `lower` of the recommended constant is
    /// smaller by [`RowRateConstants::odd_level`].
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    /// Error of the calculation alone. `None` where a part of it is unknown.
    pub numerical_bar: Option<f64>,
}

impl RateConstant {
    fn new(ln_value: f64, bar: Option<f64>, numerical_bar: Option<f64>) -> Result<Self, SiError> {
        let valid = |bar: Option<f64>| bar.is_none_or(|bar| bar.is_finite() && bar >= 0.0);
        if !ln_value.is_finite() || !valid(numerical_bar) || !valid(bar) {
            return Err(SiError::runtime("a rate constant was not finite"));
        }
        let range =
            bar.map(|bar| Interval::new(sub_down(ln_value, bar), add_up(ln_value, bar)).exp());
        Ok(Self {
            value: rgsafemath_core::exp_certified(ln_value),
            ln_value,
            bar,
            lower: range.map(|range| range.inf()),
            upper: range.map(|range| range.sup()),
            numerical_bar,
        })
    }

    /// Lower the lower end by a factor of `e^{−by}`.
    fn lowered(mut self, by: f64) -> Self {
        if by > 0.0 {
            self.lower = self.bar.map(|bar| {
                let lowest = sub_down(self.ln_value, add_up(bar, by));
                Interval::new(lowest, lowest).exp().inf()
            });
        }
        self
    }

    /// `κ k_TST`, with the numerical error of the reactants in both bars.
    /// `orbits` belong to each saddle, and `uncounted` is the error of that.
    fn from_kappa(
        ln_tst: f64,
        reactants: f64,
        kappa: Estimate,
        orbits: Option<f64>,
        uncounted: f64,
    ) -> Result<Self, SiError> {
        Self::new(
            ln_tst + kappa.ln_kappa + orbits.map_or(0.0, rgsafemath_core::ln_certified),
            (kappa.bar)
                .map(|bar| add_up(add_up(reactants, bar), uncounted))
                .filter(|bar| bar.is_finite()),
            kappa.numerical.map(|bar| add_up(reactants, bar)),
        )
    }
}

impl RateConstantConfig {
    pub(super) fn resolve_paths(&mut self, base: &Path) {
        for reactant in &mut self.reactants {
            if let Some(path) = &mut reactant.geometry {
                resolve_path(base, path);
            }
        }
    }

    fn unit(&self) -> &'static str {
        if self.reactants.len() == 2 {
            "cm3/s"
        } else {
            "1/s"
        }
    }

    pub(super) fn validate(
        &self,
        config: &WorkflowConfig,
        geometry: Option<&Geometry>,
    ) -> Result<(), SiError> {
        let geometry =
            match (config.pes.kind(), geometry) {
                ("eckart" | "proton", _) | (_, None) => {
                    return Err(SiError::value(
                        "rate_constant needs a molecule with a system.geometry: the analytic models have no \
                     reactants",
                    ))
                }
                ("gpridge", _) => return Err(SiError::value(
                    "rate_constant is not available with gpridge: its curvature is fitted near \
                     the orbit and not at the reactants",
                )),
                (_, Some(geometry)) => geometry,
            };
        if !config.system.molecule {
            return Err(SiError::value(
                "rate_constant needs a free molecule: set system.molecule = true",
            ));
        }
        if geometry.has_fixed() {
            return Err(SiError::value(
                "rate_constant needs a free molecule, and the geometry fixes some of its atoms",
            ));
        }
        self.check_reactants(geometry)?;
        self.factors().map(|_| ())
    }

    /// Whether the reactants share out the atoms and can be placed.
    pub(super) fn check_reactants(&self, geometry: &Geometry) -> Result<(), SiError> {
        if !matches!(self.reactants.len(), 1 | 2) {
            return Err(SiError::value(format!(
                "rate_constant needs one or two reactants, not {}",
                self.reactants.len()
            )));
        }
        let atoms = geometry.symbols.len();
        let mut listed: Vec<usize> = self
            .reactants
            .iter()
            .flat_map(|reactant| reactant.atoms.iter().copied())
            .collect();
        listed.sort_unstable();
        if self
            .reactants
            .iter()
            .any(|reactant| reactant.atoms.is_empty())
            || !listed.iter().copied().eq(0..atoms)
        {
            return Err(SiError::value(format!(
                "the reactants must share out the atoms 0 to {} of the saddle, each of them once",
                atoms - 1
            )));
        }
        for reactant in &self.reactants {
            if reactant.nuclear_spin.is_some() && reactant.pair(geometry).is_none() {
                return Err(SiError::value(format!(
                    "nuclear_spin of {}: only H2, D2 and T2 with two equal nuclei have it",
                    reactant.name
                )));
            }
        }
        if self.reactants.len() == 1 && self.reactants[0].geometry.is_none() {
            return Err(SiError::value(
                "the reactant of a unimolecular reaction needs a geometry: the saddle does not say \
                 on which side of it the reactant is",
            ));
        }
        if let Some(separation) = self.separation_angstrom {
            if !(separation.is_finite() && separation > 0.0) {
                return Err(SiError::value(
                    "rate_constant.separation_angstrom must be a positive number of angstrom",
                ));
            }
        }
        Ok(())
    }

    /// Symmetry numbers and electronic degeneracies, saddle first, and what
    /// was assumed about them.
    fn factors(&self) -> Result<Factors, SiError> {
        let mut assumed = Vec::new();
        let symmetry: Vec<_> = std::iter::once(("the saddle", self.saddle_symmetry_number, false))
            .chain(self.reactants.iter().map(|reactant| {
                (
                    reactant.name.as_str(),
                    reactant.symmetry_number,
                    reactant.atoms.len() == 1,
                )
            }))
            .collect();
        if let Some((name, ..)) = symmetry
            .iter()
            .find(|(_, value, atom)| *atom && value.is_some_and(|value| value != 1.0))
        {
            return Err(SiError::value(format!(
                "{name} is an atom, so its symmetry_number is 1"
            )));
        }
        let molecules: Vec<_> = symmetry
            .iter()
            .filter(|(_, _, atom)| !atom)
            .map(|(name, value, _)| (*name, *value))
            .collect();
        if all_or_none("symmetry_number", &molecules)? {
            assumed.push(
                "symmetry_number = 1 for every molecule and the saddle, which leaves out the \
                 number of equivalent paths"
                    .to_string(),
            );
        }
        let electronic: Vec<_> = std::iter::once(("the saddle", self.saddle_electronic_degeneracy))
            .chain(
                self.reactants
                    .iter()
                    .map(|reactant| (reactant.name.as_str(), reactant.electronic_degeneracy)),
            )
            .collect();
        if all_or_none("electronic_degeneracy", &electronic)? {
            assumed.push("electronic_degeneracy = 1 for every reactant and the saddle".to_string());
        }
        Ok(Factors {
            symmetry: symmetry
                .iter()
                .map(|(_, value, _)| value.unwrap_or(1.0))
                .collect(),
            electronic: electronic
                .iter()
                .map(|(_, value)| value.unwrap_or(1.0))
                .collect(),
            assumed,
        })
    }
}

impl ReactantConfig {
    fn pair(&self, saddle: &Geometry) -> Option<EqualPair> {
        let symbols: Vec<&str> = (self.atoms.iter())
            .map(|atom| saddle.symbols[*atom].as_str())
            .collect();
        let masses: Vec<f64> = (self.atoms.iter())
            .map(|atom| saddle.masses_au[3 * atom])
            .collect();
        EqualPair::of(&symbols, &masses)
    }

    /// The gas that the levels of this reactant belong to.
    fn gas(&self, saddle: &Geometry) -> Option<(EqualPair, NuclearSpin)> {
        (self.pair(saddle)).map(|pair| (pair, self.nuclear_spin.unwrap_or_default()))
    }

    /// What its levels take that the configuration does not say.
    fn assumed_levels(&self, saddle: &Geometry, symmetry_number: f64) -> Vec<String> {
        let Some(pair) = self.pair(saddle) else {
            return Vec::new();
        };
        let mut assumed = Vec::new();
        if self.nuclear_spin.is_none() {
            assumed.push(format!(
                "nuclear_spin = \"normal\" for {}: ortho-{isotope} to para-{isotope} {} at every \
                 temperature",
                self.name,
                pair.ratio(),
                isotope = pair.isotope
            ));
        }
        if symmetry_number != 2.0 {
            assumed.push(format!(
                "two equal nuclei for the levels of {}, although its symmetry number is \
                 {symmetry_number}. That number enters the count of equivalent paths only",
                self.name
            ));
        }
        assumed
    }
}

struct Factors {
    symmetry: Vec<f64>,
    electronic: Vec<f64>,
    assumed: Vec<String>,
}

/// `true` when none is given. Only the ratio of these numbers enters the
/// rate, so a default for some of them beside given ones would be a silent
/// error.
fn all_or_none(key: &str, values: &[(&str, Option<f64>)]) -> Result<bool, SiError> {
    if let Some((name, _)) = values
        .iter()
        .find(|(_, value)| value.is_some_and(|value| !value.is_finite() || value <= 0.0))
    {
        return Err(SiError::value(format!(
            "the {key} of {name} must be positive"
        )));
    }
    let missing: Vec<&str> = values
        .iter()
        .filter(|(_, value)| value.is_none())
        .map(|(name, _)| *name)
        .collect();
    if missing.is_empty() || missing.len() == values.len() {
        return Ok(!missing.is_empty());
    }
    Err(SiError::value(format!(
        "give the {key} of every reactant and of the saddle, or of none: it is missing for {}",
        missing.join(" and ")
    )))
}

/// Relax the reactants of `[rate_constant]`. `None` where no row has a rate for
/// them.
///
/// `failure` names a failed surface call, which some surfaces answer with
/// zeros.
pub(super) fn solve<P: Pes + Send>(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    geometry: &Geometry,
    saddle_energy: f64,
    pes: &mut P,
    report: &WorkflowReport,
    failure: impl FnOnce(&mut P) -> Option<String>,
) -> Option<Result<Reaction, SiError>> {
    let settings = config.rate_constant.as_ref()?;
    if command == WorkflowCommand::Orbit
        || !(report.results.iter()).any(|row| crossover::best(row).is_some())
    {
        return None;
    }
    let mut geometry = geometry.clone();
    if config.pes.kind() == "cbe" {
        // This surface never sees the box of a `.con` file.
        geometry.cell_angstrom = [0.0; 9];
    }
    let coldest = (report.results.iter())
        .filter(|row| crossover::best(row).is_some())
        .map(|row| effective_temperature(config, row.temperature_k))
        .fold(f64::INFINITY, f64::min);
    let accuracy = report.target * KB_DEFAULT * coldest;
    let solved = Reaction::solve(settings, &geometry, saddle_energy, accuracy, pes);
    Some(match failure(pes) {
        Some(reason) => Err(SiError::runtime(reason)),
        None => solved,
    })
}

/// Put the rate constants of the solved reactants in every row. `failure` is that
/// of [`solve`].
pub(super) fn attach<P: Pes>(
    config: &WorkflowConfig,
    geometry: &Geometry,
    left: &Left,
    solved: Result<Reaction, SiError>,
    pes: &mut P,
    report: &mut WorkflowReport,
    mut failure: impl FnMut(&mut P) -> Option<String>,
) {
    let Some(settings) = config.rate_constant.as_ref() else {
        return;
    };
    let unit = settings.unit();
    let constants = solved.and_then(|mut reaction| {
        let mut excess = Vec::new();
        for row in &mut report.results {
            let mut found = reaction.excess(config, geometry, row, pes);
            if let Some(reason) = failure(pes) {
                found = Err(SiError::runtime(reason));
            }
            excess.push(found.unwrap_or_else(|error| {
                row.warn(&format!(
                    "how soft the mode from the orbit to its mirror image is stays unknown, so the \
                     instanton rate constants have no error: {error}"
                ));
                Some(f64::INFINITY)
            }));
        }
        let rows = (report.results.iter().zip(excess))
            .map(|(row, excess)| {
                if crossover::best(row).is_none() {
                    return Ok(None);
                }
                let counted = reaction.counted(config, geometry, row, &report.results, excess);
                let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
                let kappas = [crossover::recommended(row), crossover::plain(row)];
                let odd = reaction.odd_level(beta, row);
                (reaction.rate_constants(unit, beta, left.error(beta)?, kappas, counted, odd))
                    .map(Some)
            })
            .collect::<Result<Vec<_>, SiError>>()?;
        let names = (settings.reactants.iter()).map(|one| format!("the reactant {}", one.name));
        let names: Vec<String> = names.collect();
        let places: Vec<_> = (names.iter().zip(&reaction.reactants))
            .map(|(name, body)| (name.as_str(), &body.x))
            .collect();
        let almost_linear = line::warning(&places);
        Ok((reaction.summary, rows, almost_linear))
    });
    let (reaction, refusal) = match constants {
        Ok((summary, rows, almost_linear)) => {
            for (row, constants) in report.results.iter_mut().zip(rows) {
                row.rate_constant = constants;
                if let Some(text) = &almost_linear {
                    row.warn(text);
                }
            }
            (Some(summary), None)
        }
        Err(error) => (None, Some(error.to_string())),
    };
    report.rate_constant = Some(RateConstantReport {
        unit,
        reaction,
        refusal,
    });
}

/// One geometry with its harmonic vibrations.
struct Body {
    /// Bohr.
    x: Vec<f64>,
    masses: Vec<f64>,
    /// Mass-weighted curvatures of the vibrations. Empty for an atom.
    curvatures: Vec<f64>,
    /// Mass-weighted direction of each vibration.
    modes: Vec<Vec<f64>>,
    linear: bool,
    /// `½ gᵀ|H|⁻¹g`, the harmonic distance in energy from the stationary point.
    offset: f64,
    /// Bound of the error of each curvature, where the surface reports the
    /// error of its Hessian products.
    curvature_error: Option<f64>,
    /// Error of the logarithm of the rotation about the long axis, where noise of
    /// the forces hides how far the atoms are from one line.
    turn: f64,
    rotor: SpeciesRotor,
}

impl Body {
    fn atoms(&self) -> usize {
        self.x.len() / 3
    }

    fn mass(&self) -> f64 {
        self.masses.iter().step_by(3).sum()
    }

    fn radius(&self) -> f64 {
        radius(&self.x, centre(&self.x, &self.masses))
    }

    /// `½ gᵀ|H|⁻¹g` for another gradient at the same geometry.
    fn strain(&self, gradient: &[f64]) -> f64 {
        strain(&self.curvatures, &self.modes, gradient, &self.masses)
    }

    /// How far a gradient at the same geometry moves the atoms, in bohr.
    fn displacement(&self, gradient: &[f64]) -> f64 {
        let mut moved = vec![0.0; gradient.len()];
        for (curvature, mode) in self.curvatures.iter().zip(&self.modes) {
            let force: f64 = (gradient.iter().zip(mode).zip(&self.masses))
                .map(|((g, v), m)| g * v / m.sqrt())
                .sum();
            for (moved, (v, m)) in moved.iter_mut().zip(mode.iter().zip(&self.masses)) {
                *moved += force / curvature * v / m.sqrt();
            }
        }
        moved.iter().map(|value| value * value).sum::<f64>().sqrt()
    }

    /// Change of the vibrations and of the rotation when the atoms move this
    /// far, in bohr.
    fn stretch_bar(&self, beta: f64, moved: f64) -> f64 {
        let slopes: f64 = (self.curvatures.iter().filter(|value| **value > 0.0))
            .map(|curvature| 0.5 * beta * curvature.sqrt())
            .map(|x| x / rgsafemath_core::tanh_certified(x))
            .sum();
        STRETCH * moved * (slopes + 1.0 + self.rotor.steeper(beta))
    }

    /// Change of `Σ ln 2 sinh(βω/2)` within `curvature_error`, and that of the
    /// rotation within `turn`.
    fn vibration_bar(&self, beta: f64) -> Result<f64, SiError> {
        let error = self.curvature_error.unwrap_or(0.0);
        let mut bar = NOISE_FACTOR * self.turn;
        for curvature in self.curvatures.iter().filter(|value| **value > 0.0) {
            let frequency = (curvature - error).sqrt();
            if frequency.is_nan() || frequency <= 0.0 {
                return Err(SiError::runtime(
                    "a vibration is as soft as the error of its curvature",
                ));
            }
            // The slope falls with the curvature, so its value at the lower
            // end bounds it.
            bar += error * beta
                / (4.0 * frequency * rgsafemath_core::tanh_certified(0.5 * beta * frequency));
        }
        Ok(bar)
    }

    /// `ln` of the rotational partition function without the symmetry number.
    fn log_rotation(&self, beta: f64) -> Result<f64, SiError> {
        if self.atoms() == 1 {
            return Ok(0.0);
        }
        let moments = spectral::principal_inertia(&self.x, &self.masses)?.moments;
        let log_axis = |moment: f64| rgsafemath_core::ln_certified(2.0 * moment / beta);
        let value = if self.linear {
            log_axis(moments.iter().copied().fold(0.0, f64::max))
        } else {
            0.5 * (rgsafemath_core::ln_certified(PI)
                + moments.iter().map(|moment| log_axis(*moment)).sum::<f64>())
        };
        if value.is_finite() {
            Ok(value + self.rotor.ln_over_classical(beta))
        } else {
            Err(SiError::runtime("a moment of inertia is not positive"))
        }
    }

    fn rotate(
        &mut self,
        model: RotationModel,
        gas: Option<(EqualPair, NuclearSpin)>,
    ) -> Result<(), SiError> {
        self.rotor = SpeciesRotor::new(&self.x, &self.masses, self.linear, gas, model)?;
        Ok(())
    }

    fn summary(&self, name: &str, atoms: &[usize], geometry: String) -> SpeciesSummary {
        let mut frequencies: Vec<f64> = self
            .curvatures
            .iter()
            .filter(|curvature| **curvature > 0.0)
            .map(|curvature| curvature.sqrt() * HARTREE_TO_WAVENUMBER)
            .collect();
        frequencies.sort_by(f64::total_cmp);
        SpeciesSummary {
            name: name.to_string(),
            atoms: atoms.to_vec(),
            geometry,
            symmetry_number: 1.0,
            electronic_degeneracy: 1.0,
            rotation: self.rotor.count(),
            nuclear_spin: self.rotor.gas().map(|(_, spin)| spin),
            pair: self.rotor.gas().map(|(pair, _)| pair),
            frequencies_cm1: frequencies,
            imaginary_frequency_cm1: self
                .curvatures
                .iter()
                .find(|curvature| **curvature < 0.0)
                .map(|curvature| (-curvature).sqrt() * HARTREE_TO_WAVENUMBER),
        }
    }
}

pub(super) struct Reaction {
    summary: ReactionSummary,
    saddle: Body,
    /// The saddle and a little of the way to both sides.
    way: Places,
    reactants: Vec<Body>,
    /// Bound of the energy that two reactants still have between them, or of
    /// the error of its extrapolation to an infinite distance.
    interaction: f64,
    /// How far the other reactant moves the atoms of each one, in bohr, where
    /// its energy was extrapolated and the bound of it is too small to hold
    /// what that does to the vibrations.
    moved: [f64; 2],
    /// Magnitude of the energies whose difference is the barrier.
    energy_scale: f64,
}

impl Reaction {
    /// `accuracy` is the energy between two reactants that is small enough to
    /// be left in the error bar.
    fn solve<P: Pes + Send>(
        settings: &RateConstantConfig,
        geometry: &Geometry,
        saddle_energy: f64,
        accuracy: f64,
        pes: &mut P,
    ) -> Result<Self, SiError> {
        pes.set_phase(Phase::Saddle);
        let factors = settings.factors()?;
        let x_ts = &geometry.coordinates_bohr;
        let everything: Vec<usize> = (0..geometry.symbols.len()).collect();
        let (seeds, mut full, shift) = placed(settings, geometry)?;

        let mut calls = Calls::default();
        let mut whole = Part::new(pes, x_ts, &everything, &mut calls);
        let (mut saddle, _) = harmonic(&mut whole, x_ts, &geometry.masses_au)?;
        saddle.rotate(settings.rotation, None)?;
        let unstable = saddle.curvatures.iter().filter(|c| **c < 0.0).count();
        if unstable != 1 {
            return Err(SiError::index(1, unstable));
        }

        let reactants = relax_apart(settings, geometry, &seeds, pes, &mut full, &mut calls)?;
        let mut whole = Part::new(pes, &full, &everything, &mut calls);
        let at_rest = whole.point(&full)?.0;
        let apart = if let Some(shift) = shift {
            let members = settings.reactants.iter().map(|r| r.atoms.as_slice());
            let pair = Pair {
                full: &full,
                bodies: members.zip(&reactants).collect(),
                shift,
                farther: fits(settings, geometry, &seeds, 5.0),
            };
            pair.apart(&mut whole, at_rest, accuracy)?
        } else {
            Apart {
                energy: at_rest,
                bar: 0.0,
                moved: [0.0; 2],
                extrapolated: false,
            }
        };
        let energy = apart.energy;

        let mut left_out = LEFT_OUT.map(str::to_string).to_vec();
        let mut assumed = factors.assumed;
        match settings.rotation {
            RotationModel::Classical => left_out[1] = RIGID_CLASSICAL.to_string(),
            RotationModel::Quantum => {
                for (reactant, number) in settings.reactants.iter().zip(&factors.symmetry[1..]) {
                    assumed.extend(reactant.assumed_levels(geometry, *number));
                }
            }
        }
        if std::iter::once(&saddle)
            .chain(&reactants)
            .any(|body| body.curvature_error.is_none())
        {
            left_out.push(UNREPORTED_PRODUCTS.to_string());
        }
        let mode = (saddle.curvatures.iter().zip(&saddle.modes))
            .find_map(|(curvature, mode)| (*curvature < 0.0).then_some(mode))
            .ok_or_else(|| SiError::index(1, 0))?;
        let way = Places::of_saddle(geometry, mode);
        let numbers = (settings.reactants.iter().zip(&reactants))
            .map(|(reactant, body)| Places::of_atoms(geometry, &body.x, &reactant.atoms).number());
        let geometric = numbers.product::<f64>() / way.number();
        let barrier = saddle_energy - energy;
        let mut summary = ReactionSummary {
            barrier_hartree: barrier,
            barrier_kcal_mol: barrier * HARTREE_TO_KCAL_MOL,
            extrapolated_hartree: apart.extrapolated.then_some(at_rest - energy),
            symmetry_factor: factors.symmetry[1..].iter().product::<f64>() / factors.symmetry[0],
            geometric_symmetry_factor: geometric,
            electronic_factor: factors.electronic[0]
                / factors.electronic[1..].iter().product::<f64>(),
            saddle: saddle.summary("saddle", &everything, "system.geometry".to_string()),
            reactants: settings
                .reactants
                .iter()
                .zip(&reactants)
                .map(|(reactant, body)| {
                    let from = geometry_name(reactant.geometry.as_deref());
                    body.summary(&reactant.name, &reactant.atoms, from)
                })
                .collect(),
            assumed,
            left_out,
            forces: calls.forces,
            hvps: calls.hvps,
        };
        for (i, species) in std::iter::once(&mut summary.saddle)
            .chain(&mut summary.reactants)
            .enumerate()
        {
            species.symmetry_number = factors.symmetry[i];
            species.electronic_degeneracy = factors.electronic[i];
        }
        Ok(Self {
            summary,
            saddle,
            way,
            reactants,
            interaction: apart.bar,
            moved: apart.moved,
            // An extrapolated energy has twice one of them and once another.
            energy_scale: saddle_energy.abs()
                + if apart.extrapolated { 3.0 } else { 1.0 } * energy.abs(),
        })
    }

    /// The reactant in the order of the atoms of the saddle, where there is one.
    pub(super) fn one_reactant(&self, settings: &RateConstantConfig) -> Option<Vec<f64>> {
        let ([body], [reactant]) = (&self.reactants[..], &settings.reactants[..]) else {
            return None;
        };
        let mut x = vec![0.0; body.x.len()];
        for (from, to) in body.x.chunks_exact(3).zip(&reactant.atoms) {
            x.get_mut(3 * to..3 * to + 3)?.copy_from_slice(from);
        }
        Some(x)
    }

    /// Compare the plain rate of each row with the one over its soft mode again,
    /// with the orbits that either counts.
    pub(super) fn settle_counts(
        &self,
        config: &WorkflowConfig,
        geometry: &Geometry,
        rows: &mut [RateRecord],
    ) {
        for row in rows {
            let (own, turned) = self.own_counts(config, geometry, row);
            let integrated = match crossover::soft_formula(row) {
                Some(Formula::RotationIntegrated) => turned,
                // It holds every orbit around the straight one.
                Some(_) => Some(1.0),
                None => None,
            };
            if let (Some(own), Some(integrated)) = (own, integrated) {
                if own != integrated {
                    crossover::settle_counts(
                        config,
                        row,
                        rgsafemath_core::ln_certified(integrated / own),
                    );
                }
            }
        }
    }

    /// Whether the symmetry number of the configuration is that of the geometry.
    /// Any other one can hold a count of the orbits already.
    fn counts_saddles(&self) -> bool {
        (self.summary.saddle.symmetry_number / self.way.number() - 1.0).abs() < 1.0e-6
    }

    /// Orbits for each saddle of the plain rate of the row, and of the rate
    /// integrated over the internal rotation.
    fn own_counts(
        &self,
        config: &WorkflowConfig,
        geometry: &Geometry,
        row: &RateRecord,
    ) -> (Option<f64>, Option<f64>) {
        if !self.counts_saddles() {
            return (None, None);
        }
        let own = crossover::plain(row)
            .and(row.orbit.course.as_ref())
            .and_then(|orbit| self.way.orbits(&Places::along(geometry, orbit)));
        let turned = (config.internal_rotation.as_ref()).and_then(|turn| self.way.turns(turn));
        (own, turned)
    }

    /// See [`RowRateConstants::soft_mirror_mode`].
    fn excess<P: Pes>(
        &mut self,
        config: &WorkflowConfig,
        geometry: &Geometry,
        row: &RateRecord,
        pes: &mut P,
    ) -> Result<Option<f64>, SiError> {
        let Some(orbit) = crossover::plain(row).and(row.orbit.course.as_ref()) else {
            return Ok(None);
        };
        let system = ColdSystem {
            masses: &geometry.masses_au,
            x_ts: &geometry.coordinates_bohr,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
        let softest = (self.saddle.curvatures.iter().copied())
            .filter(|curvature| *curvature > 0.0)
            .fold(f64::INFINITY, f64::min);
        let mut surface = CountedPes::new(pes);
        let saddle = (softest, self.way.is_chiral());
        let excess = torsion::excess_of(&mut surface, &system, beta, geometry, orbit, saddle)?;
        self.summary.forces += surface.counter.gradient;
        self.summary.hvps += surface.counter.hessian;
        Ok(excess)
    }

    /// A row without an orbit takes the count of the next colder one, from which
    /// its uniform rate is continued.
    fn counted(
        &self,
        config: &WorkflowConfig,
        geometry: &Geometry,
        row: &RateRecord,
        rows: &[RateRecord],
        soft_mirror_mode: Option<f64>,
    ) -> Counted {
        let (own, turned) = self.own_counts(config, geometry, row);
        let excess = soft_mirror_mode.map_or(0.0, f64::abs);
        let formula = further_hill::formula(row).or_else(|| crossover::integrated_formula(row));
        let one = self.counts_saddles().then_some(1.0);
        let (recommended, bar) = match formula {
            _ if crossover::is_at_rest(row) => (one, 0.0),
            Some(
                Formula::BendIntegrated
                | Formula::UniformBendIntegrated
                | Formula::BendIntegratedFromReactantLevel,
            ) => (one, 0.0),
            Some(Formula::RotationIntegrated | Formula::UniformRotationIntegrated) => (turned, 0.0),
            _ if crossover::plain(row).is_some() => (own, excess),
            Some(
                Formula::Plain
                | Formula::Uniform
                | Formula::DirectionIntegrated
                | Formula::UniformDirectionIntegrated
                | Formula::FromReactantLevel
                | Formula::OverFurtherHill,
            )
            | None => {
                let colder = (rows.iter())
                    .filter(|other| other.temperature_k < row.temperature_k)
                    .filter(|other| crossover::plain(other).is_some())
                    .max_by(|a, b| a.temperature_k.total_cmp(&b.temperature_k))
                    .and_then(|other| self.own_counts(config, geometry, other).0);
                (
                    colder,
                    colder.map_or(0.0, |count| rgsafemath_core::ln_certified(count).abs()),
                )
            }
        };
        // The bar of the plain rate holds its distance from the recommended one,
        // without the counts.
        let kappas = crossover::plain(row).zip(crossover::recommended(row));
        let apart = kappas.map_or(0.0, |(plain, best)| plain.ln_kappa - best.ln_kappa);
        let counts = (own.zip(recommended))
            .map_or(0.0, |(own, best)| rgsafemath_core::ln_certified(own / best));
        let farther = (apart + counts).abs() - apart.abs();
        Counted {
            orbits: [recommended, own],
            bars: [bar, excess + farther],
            soft_mirror_mode: soft_mirror_mode.filter(|excess| excess.is_finite()),
        }
    }

    /// Energy of the lowest level of the reactants. One reactant is bound, and its
    /// levels are not the energies from one of them up.
    pub(super) fn lowest_level(&self, saddle_energy: f64) -> Level {
        let vibrations = self.reactants.iter().flat_map(|body| &body.curvatures);
        let zero_point: f64 = vibrations.map(|curvature| 0.5 * curvature.sqrt()).sum();
        let offsets: f64 = self.reactants.iter().map(|body| body.offset).sum();
        Level {
            bound: self.reactants.len() == 1,
            odd: [0, 1].map(|i| self.odd_part(i, 1.0).map_or(0.0, |(above, _)| above)),
            ..Level::of_reactants(
                saddle_energy - self.summary.barrier_hartree + zero_point,
                self.interaction + offsets,
            )
        }
    }

    /// See [`SpeciesRotor::odd_part`].
    fn odd_part(&self, i: usize, beta: f64) -> Option<(f64, f64)> {
        self.reactants.get(i)?.rotor.odd_part(beta)
    }

    /// See [`RowRateConstants::odd_level`].
    fn odd_level(&self, beta: f64, row: &RateRecord) -> Option<f64> {
        let less = row.reactant_level.as_ref()?.if_odd?;
        let mut found = None;
        for (i, less) in less.into_iter().enumerate() {
            if let Some((_, share)) = self.odd_part(i, beta) {
                let part = -(share * (-less).exp_m1()).ln_1p();
                found = Some(found.unwrap_or(0.0) + part);
            }
        }
        found
    }

    /// `left` is the error from the distance to the saddle that noisy forces
    /// leave, and `kappas` are the recommended and the plain one.
    fn rate_constants(
        &self,
        unit: &'static str,
        beta: f64,
        left: f64,
        kappas: [Option<Estimate>; 2],
        counted: Counted,
        odd_level: Option<f64>,
    ) -> Result<RowRateConstants, SiError> {
        let mut terms = vec![
            rgsafemath_core::ln_certified(self.summary.symmetry_factor),
            rgsafemath_core::ln_certified(self.summary.electronic_factor),
            -rgsafemath_core::ln_certified(2.0 * PI * beta),
            -beta * self.summary.barrier_hartree,
            -saddle_log_2sinh(&self.saddle.curvatures, beta)?,
            self.saddle.log_rotation(beta)?,
            -rgsafemath_core::ln_certified(ATOMIC_UNIT_OF_TIME_S),
        ];
        for body in &self.reactants {
            for curvature in &body.curvatures {
                terms.push(spectral::log_two_sinh(0.5 * beta * curvature.sqrt())?);
            }
            terms.push(-body.log_rotation(beta)?);
        }
        if let [first, second] = self.reactants.as_slice() {
            let reduced = first.mass() * second.mass() / (first.mass() + second.mass());
            terms.push(1.5 * rgsafemath_core::ln_certified(2.0 * PI * beta / reduced));
            terms.push(3.0 * rgsafemath_core::ln_certified(BOHR_TO_ANGSTROM * 1.0e-8));
        }
        let ln_tst = exact_sum_f64(&terms);
        let magnitude: f64 = terms.iter().map(|term| term.abs()).sum();
        // The terms take far fewer than 64 rounded operations each.
        let rounding = gamma(64) * magnitude + gamma(4) * beta * self.energy_scale;
        let mut vibrations = 0.0;
        for (body, moved) in self.reactants.iter().zip(self.moved) {
            vibrations += body.vibration_bar(beta)? + body.stretch_bar(beta, moved);
        }
        let reactants = exact_sum_f64(&[
            rounding,
            vibrations,
            beta * self.interaction,
            beta * self.reactants.iter().map(|body| body.offset).sum::<f64>(),
        ]);
        // The energy, the vibrations and the rotation of the saddle cancel
        // between κ and the harmonic rate, so their errors are in the latter only.
        let saddle = beta * self.saddle.offset + self.saddle.vibration_bar(beta)? + left;
        let tst_bar = add_up(reactants, saddle);
        let [recommended, plain_instanton] = [0, 1].map(|i| {
            kappas[i]
                .map(|kappa| {
                    let (orbits, bar) = (counted.orbits[i], counted.bars[i]);
                    RateConstant::from_kappa(ln_tst, reactants, kappa, orbits, bar)
                })
                .transpose()
        });
        let odd_level = odd_level.filter(|_| kappas[0].is_some());
        let of_reactants = self
            .reactants
            .iter()
            .map(|body| body.rotor.ln_over_classical(beta));
        Ok(RowRateConstants {
            unit,
            harmonic_tst: RateConstant::new(ln_tst, None, Some(tst_bar))?,
            recommended: recommended?.map(|k| k.lowered(odd_level.unwrap_or(0.0))),
            plain_instanton: plain_instanton?,
            recommended_orbits: kappas[0].and(counted.orbits[0]),
            plain_orbits: kappas[1].and(counted.orbits[1]),
            soft_mirror_mode: counted.soft_mirror_mode,
            quantum_rotation: self.saddle.rotor.ln_over_classical(beta) - of_reactants.sum::<f64>(),
            odd_level,
        })
    }
}

/// Two relaxed reactants at the distance where the surface is evaluated.
struct Pair<'a> {
    full: &'a [f64],
    /// Atoms and relaxed geometry of each.
    bodies: Vec<(&'a [usize], &'a Body)>,
    /// Takes the second one twice as far from the first.
    shift: [f64; 3],
    /// Whether the box has room for four times the distance.
    farther: bool,
}

/// Energy of two reactants without what they have between them.
struct Apart {
    energy: f64,
    bar: f64,
    /// See [`Reaction::moved`].
    moved: [f64; 2],
    extrapolated: bool,
}

impl Pair<'_> {
    /// Energy and gradient at `times` the distance.
    fn point<P: Pes>(
        &self,
        whole: &mut Part<'_, P>,
        times: f64,
    ) -> Result<(f64, Vec<f64>), SiError> {
        let (atoms, body) = self.bodies[1];
        let moved: Vec<f64> = (body.x.iter().enumerate())
            .map(|(i, value)| value + (times - 1.0) * self.shift[i % 3])
            .collect();
        let mut apart = self.full.to_vec();
        put(&mut apart, atoms, &moved);
        whole.point(&apart)
    }

    /// Energy that the reactants give back when the other one no longer
    /// strains them, from the forces on them far from it.
    fn strain(&self, gradient: &[f64]) -> f64 {
        (self.bodies.iter())
            .map(|(atoms, body)| body.strain(&take(gradient, atoms)))
            .sum()
    }

    /// `near` is the energy at the distance R of the pair.
    fn apart<P: Pes>(
        &self,
        whole: &mut Part<'_, P>,
        near: f64,
        accuracy: f64,
    ) -> Result<Apart, SiError> {
        let distance = self.shift.iter().map(|v| v * v).sum::<f64>().sqrt();
        let sizes: f64 = self.bodies.iter().map(|(_, body)| body.radius()).sum();
        let (far, gradient) = self.point(whole, 2.0)?;
        let change = far - near;
        let slope: f64 = take(&gradient, self.bodies[1].0)
            .iter()
            .enumerate()
            .map(|(i, value)| 2.0 * value * self.shift[i % 3])
            .sum::<f64>()
            / change;
        let charged = (CHARGED..2.0 - CHARGED).contains(&slope);
        // Doubling the distance R takes away the share R / (R + r) of an
        // energy that falls off as 1/r, and more of one that falls off
        // faster. Two charges are the sizes of the molecules farther apart
        // than their centres, or more where a molecule has charges of both
        // signs. The slope then tells how much more.
        let share = if charged {
            (2.0 / (2.0 - slope)).max(2.0)
        } else {
            2.0
        } + sizes / distance;
        // The forces at 2R are what the other reactant no longer pulls with,
        // at least half of the pull at R, for the sizes stay below R.
        let bound = change.abs() * share + 4.0 * self.strain(&gradient);
        let left = Apart {
            energy: near,
            bar: bound,
            moved: [0.0; 2],
            extrapolated: false,
        };
        if !charged || bound <= accuracy || !self.farther {
            return Ok(left);
        }
        let (farthest, gradient) = self.point(whole, 4.0)?;
        // Straight lines in 1/r. Behind 1/r comes 1/r², which leaves a quarter
        // of the first one's error in the second.
        let [first, second] = [2.0 * far - near, 2.0 * farthest - far];
        // Where 1/r² and 1/r³ cancel in the two, 1/r³ is left. It is a
        // quadrupole of the size of the molecules beside a charge.
        let shape = 2.0 * change.abs() * (sizes / distance).powi(2);
        let bar = (second - first).abs() + shape + 1.2 * self.strain(&gradient);
        Ok(if bar < bound {
            Apart {
                energy: second,
                bar,
                // Nearly the whole pull of the other one at R.
                moved: [0, 1].map(|i| {
                    let (atoms, body) = self.bodies[i];
                    body.displacement(&take(&gradient, atoms))
                }),
                extrapolated: true,
            }
        } else {
            left
        })
    }
}

/// Seeds of the reactants, the geometry with all of them, and the shift that
/// doubles the distance of two.
#[allow(clippy::type_complexity)]
fn placed(
    settings: &RateConstantConfig,
    geometry: &Geometry,
) -> Result<(Vec<Seed>, Vec<f64>, Option<[f64; 3]>), SiError> {
    let mut seeds = Vec::with_capacity(settings.reactants.len());
    for reactant in &settings.reactants {
        seeds.push(seed(reactant, geometry)?);
    }
    let mut full = vec![0.0; geometry.coordinates_bohr.len()];
    let shift = place(settings, geometry, &seeds, &mut full)?;
    Ok((seeds, full, shift))
}

/// Relax the reactants one after the other in the geometry `full`.
fn relax_apart<P: Pes + Send>(
    settings: &RateConstantConfig,
    geometry: &Geometry,
    seeds: &[Seed],
    pes: &mut P,
    full: &mut [f64],
    calls: &mut Calls,
) -> Result<Vec<Body>, SiError> {
    let mut reactants = Vec::with_capacity(seeds.len());
    for (reactant, seed) in settings.reactants.iter().zip(seeds) {
        let start = take(full, &reactant.atoms);
        let mut part = Part::new(pes, full, &reactant.atoms, calls);
        let body = relax(&mut part, &start, &seed.masses)
            .and_then(|mut body| {
                body.rotate(settings.rotation, reactant.gas(geometry))?;
                Ok(body)
            })
            .map_err(|error| SiError::runtime(format!("{}: {error}", reactant.name)))?;
        put(full, &reactant.atoms, &body.x);
        reactants.push(body);
    }
    Ok(reactants)
}

/// The relaxed reactants, far apart in one geometry.
pub(super) struct Fragments {
    full: Vec<f64>,
    bodies: Vec<Body>,
}

/// One relaxed reactant.
pub(super) struct Fragment<'a> {
    pub x: &'a [f64],
    pub masses: &'a [f64],
    pub linear: bool,
    pub energy: f64,
    /// Largest frequency of its vibrations.
    pub stiffest: f64,
}

pub(super) fn relaxed_reactants<P: Pes + Send>(
    settings: &RateConstantConfig,
    geometry: &Geometry,
    pes: &mut P,
) -> Result<Fragments, SiError> {
    pes.set_phase(Phase::Saddle);
    let (seeds, mut full, _) = placed(settings, geometry)?;
    let calls = &mut Calls::default();
    let bodies = relax_apart(settings, geometry, &seeds, pes, &mut full, calls)?;
    Ok(Fragments { full, bodies })
}

impl Fragments {
    /// First order in `β` of the rotation of the saddle less that of the reactants, over
    /// `β`, as the harmonic rate constants hold it.
    pub(super) fn first_order_of_rotation(
        &self,
        model: RotationModel,
        saddle: &Geometry,
    ) -> Result<f64, SiError> {
        let (x, masses) = (&saddle.coordinates_bohr, &saddle.masses_au);
        let linear = spectral::molecule_is_linear(x, masses)?;
        let saddle = SpeciesRotor::new(x, masses, linear, None, model)?;
        let apart: f64 = self
            .bodies
            .iter()
            .map(|body| body.rotor.first_order(1.0))
            .sum();
        Ok(saddle.first_order(1.0) - apart)
    }

    /// Run `work` on the surface of reactant `i`, which has the atoms `atoms`.
    pub(super) fn with_part<P: Pes, T>(
        &self,
        i: usize,
        atoms: &[usize],
        pes: &mut P,
        work: impl FnOnce(Part<'_, P>, Fragment<'_>) -> Result<T, SiError>,
    ) -> Result<T, SiError> {
        let body = &self.bodies[i];
        let mut calls = Calls::default();
        let mut part = Part::new(pes, &self.full, atoms, &mut calls);
        let energy = part.point(&body.x)?.0;
        let stiffest = body.curvatures.iter().fold(0.0_f64, |most, c| most.max(*c));
        work(
            part,
            Fragment {
                x: &body.x,
                masses: &body.masses,
                linear: body.linear,
                energy,
                stiffest: stiffest.sqrt(),
            },
        )
    }
}

fn geometry_name(path: Option<&Path>) -> String {
    path.map_or_else(
        || "cut from the saddle and relaxed".to_string(),
        |path| format!("{} and relaxed", path.display()),
    )
}

#[derive(Default)]
struct Calls {
    forces: u64,
    hvps: u64,
}

/// Some atoms of a geometry, with the others held where they are.
pub(super) struct Part<'a, P> {
    pes: &'a mut P,
    full: Vec<f64>,
    atoms: &'a [usize],
    calls: &'a mut Calls,
}

impl<'a, P: Pes> Part<'a, P> {
    fn new(pes: &'a mut P, full: &[f64], atoms: &'a [usize], calls: &'a mut Calls) -> Self {
        Self {
            pes,
            full: full.to_vec(),
            atoms,
            calls,
        }
    }

    fn embed(&self, x: &[f64]) -> Vec<f64> {
        let mut full = self.full.clone();
        put(&mut full, self.atoms, x);
        full
    }

    fn direction(&self, v: &[f64]) -> Vec<f64> {
        let mut full = vec![0.0; self.full.len()];
        put(&mut full, self.atoms, v);
        full
    }

    fn point(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let point = self.evaluate(x, 1, x.len(), 1);
        match (point.energy.first(), point.gradient) {
            (Some(energy), Some(gradient))
                if energy.is_finite()
                    && gradient.len() == x.len()
                    && gradient.iter().all(|value| value.is_finite()) =>
            {
                Ok((*energy, gradient))
            }
            _ => Err(SiError::runtime(
                "the surface returned no finite energy and gradient",
            )),
        }
    }
}

impl<P: Pes> Pes for Part<'_, P> {
    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        let full = &self.full;
        let atoms = self.atoms;
        self.pes.check_orbit(&|angle| {
            let mut point = full.clone();
            put(&mut point, atoms, &at(angle));
            point
        })
    }

    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let full: Vec<f64> = xs.chunks(n_dof).flat_map(|x| self.embed(x)).collect();
        self.calls.forces += n_geom as u64;
        let width = self.full.len();
        let point = self.pes.evaluate(&full, n_geom, width, deriv.min(1));
        PesDeriv {
            energy: point.energy,
            gradient: point.gradient.map(|gradient| {
                gradient
                    .chunks(width)
                    .flat_map(|row| take(row, self.atoms))
                    .collect()
            }),
            hessian: None,
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.calls.hvps += 1;
        let product = self.pes.product(&self.embed(x), &self.direction(v))?;
        Ok(take(&product, self.atoms))
    }

    fn expect_products(&mut self, pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>) -> bool {
        let (still, atoms) = (vec![0.0; self.full.len()], self.atoms);
        let whole = |base: &[f64], part: &[f64]| {
            let mut whole = base.to_vec();
            put(&mut whole, atoms, part);
            whole
        };
        let full = &self.full;
        self.pes
            .expect_products(&mut pairs.map(|(x, v)| (whole(full, &x), whole(&still, &v))))
    }

    fn expect_independent_products(
        &mut self,
        pairs: &mut dyn Iterator<Item = (Vec<f64>, Vec<f64>)>,
    ) -> bool {
        let (still, atoms) = (vec![0.0; self.full.len()], self.atoms);
        let whole = |base: &[f64], part: &[f64]| {
            let mut whole = base.to_vec();
            put(&mut whole, atoms, part);
            whole
        };
        let full = &self.full;
        self.pes.expect_independent_products(
            &mut pairs.map(|(x, v)| (whole(full, &x), whole(&still, &v))),
        )
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.calls.hvps += 1;
        let jet = self.pes.directional(&self.embed(x), &self.direction(v))?;
        // A surface with exact products alone returns no higher derivatives.
        let known = |series: &[f64]| match series {
            [] => Vec::new(),
            _ => take(series, self.atoms),
        };
        Ok(DirectionalProduct {
            value: take(&jet.value, self.atoms),
            cubic: known(&jet.cubic),
            quartic: known(&jet.quartic),
            ..jet
        })
    }

    fn has_directional_second_derivative(&self) -> bool {
        self.pes.has_directional_second_derivative()
    }
}

fn take(full: &[f64], atoms: &[usize]) -> Vec<f64> {
    atoms
        .iter()
        .flat_map(|atom| full[3 * atom..3 * atom + 3].iter().copied())
        .collect()
}

fn put(full: &mut [f64], atoms: &[usize], x: &[f64]) {
    for (atom, block) in atoms.iter().zip(x.chunks(3)) {
        full[3 * atom..3 * atom + 3].copy_from_slice(block);
    }
}

/// A reactant before it is relaxed, about its centre of mass.
struct Seed {
    x: Vec<f64>,
    masses: Vec<f64>,
    radius: f64,
}

fn centre(x: &[f64], masses: &[f64]) -> [f64; 3] {
    let total: f64 = masses.iter().step_by(3).sum();
    let mut centre = [0.0; 3];
    for (i, (value, mass)) in x.iter().zip(masses).enumerate() {
        centre[i % 3] += value * mass / total;
    }
    centre
}

/// Distance of the farthest atom from `centre`.
fn radius(x: &[f64], centre: [f64; 3]) -> f64 {
    x.chunks(3)
        .map(|atom| (0..3).map(|k| (atom[k] - centre[k]).powi(2)).sum::<f64>())
        .fold(0.0, f64::max)
        .sqrt()
}

fn seed(reactant: &ReactantConfig, saddle: &Geometry) -> Result<Seed, SiError> {
    let masses = take(&saddle.masses_au, &reactant.atoms);
    let mut x = match &reactant.geometry {
        None => take(&saddle.coordinates_bohr, &reactant.atoms),
        Some(path) => {
            let given = if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("con"))
            {
                read_con(path)?
            } else {
                let amu: Vec<f64> = masses.iter().step_by(3).map(|mass| mass / AMU).collect();
                read_xyz(path, Some(&amu))?
            };
            let symbols = reactant.atoms.iter().map(|atom| &saddle.symbols[*atom]);
            let same_masses = given.masses_au.len() == masses.len()
                && (given.masses_au.iter().zip(&masses))
                    .all(|(given, mass)| (given - mass).abs() <= 1.0e-6 * mass);
            if !given.symbols.iter().eq(symbols) || !same_masses {
                return Err(SiError::value(format!(
                    "{}: the atoms of {} must have the elements and the masses that the saddle \
                     lists for them, in the same order",
                    path.display(),
                    reactant.name
                )));
            }
            given.coordinates_bohr
        }
    };
    let origin = centre(&x, &masses);
    let radius = radius(&x, origin);
    for (i, value) in x.iter_mut().enumerate() {
        *value -= origin[i % 3];
    }
    Ok(Seed { x, masses, radius })
}

/// Distance of the centres of two reactants, in bohr.
fn closest(settings: &RateConstantConfig, seeds: &[Seed]) -> f64 {
    let gap = settings.separation_angstrom.unwrap_or(SEPARATION) * ANGSTROM_TO_BOHR;
    gap + seeds.iter().map(|seed| seed.radius).sum::<f64>()
}

/// Width of the box in ångström that keeps the images of two reactants one
/// distance away when they are `times − 1` of it apart.
fn needed(settings: &RateConstantConfig, seeds: &[Seed], times: f64) -> f64 {
    times * closest(settings, seeds) * BOHR_TO_ANGSTROM
}

fn fits(settings: &RateConstantConfig, saddle: &Geometry, seeds: &[Seed], times: f64) -> bool {
    let needed = needed(settings, seeds, times);
    !(face_distances(&saddle.cell_angstrom).iter().flatten()).any(|width| *width < needed)
}

/// Write the seeds into `full`. Two of them are set apart along the line
/// between their centres at the saddle, and the shift that doubles the
/// distance is returned.
fn place(
    settings: &RateConstantConfig,
    saddle: &Geometry,
    seeds: &[Seed],
    full: &mut [f64],
) -> Result<Option<[f64; 3]>, SiError> {
    put(full, &settings.reactants[0].atoms, &seeds[0].x);
    if seeds.len() == 1 {
        return Ok(None);
    }
    let distance = closest(settings, seeds);
    if !fits(settings, saddle, seeds, 3.0) {
        let needed = needed(settings, seeds, 3.0);
        return Err(SiError::value(format!(
            "the box of the saddle geometry is too small to set the reactants apart: its opposite \
             faces must be {needed:.1} angstrom apart, or rate_constant.separation_angstrom smaller"
        )));
    }
    let [from, to] = [0, 1].map(|i| {
        let atoms = &settings.reactants[i].atoms;
        centre(&take(&saddle.coordinates_bohr, atoms), &seeds[i].masses)
    });
    let mut shift = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
    let length = shift.iter().map(|value| value * value).sum::<f64>().sqrt();
    if length > 1.0e-3 {
        shift = shift.map(|value| value * distance / length);
    } else {
        shift = [distance, 0.0, 0.0];
    }
    let moved: Vec<f64> = seeds[1]
        .x
        .iter()
        .enumerate()
        .map(|(i, value)| value + shift[i % 3])
        .collect();
    put(full, &settings.reactants[1].atoms, &moved);
    Ok(Some(shift))
}

/// Harmonic vibrations at `x`, and the Newton step to the stationary point.
fn harmonic<P: Pes>(
    part: &mut Part<'_, P>,
    x: &[f64],
    masses: &[f64],
) -> Result<(Body, Vec<f64>), SiError> {
    let linear = spectral::molecule_is_linear(x, masses)?;
    let modes = saddle_modes(part, x, masses, ExternalMotion::Molecule { linear })?;
    let gradient = part.point(x)?.1;
    let (step, offset) = newton_step(&modes, &gradient, masses);
    Ok((
        Body {
            x: x.to_vec(),
            masses: masses.to_vec(),
            curvatures: modes.values,
            modes: modes.vectors,
            linear,
            offset,
            curvature_error: modes.enclosure,
            turn: 0.0,
            rotor: SpeciesRotor::classical(),
        },
        step,
    ))
}

/// A reactant whose centre of mass stays at one place, because the other one
/// may still push it away or pull it in from where the energy is taken.
struct Held<'a, 'b, P> {
    part: &'a mut Part<'b, P>,
    masses: &'a [f64],
    at: [f64; 3],
}

impl<P: Pes> Held<'_, '_, P> {
    fn moved_back(&self, x: &[f64]) -> Vec<f64> {
        let now = centre(x, self.masses);
        x.iter()
            .enumerate()
            .map(|(i, value)| value - now[i % 3] + self.at[i % 3])
            .collect()
    }
}

impl<P: Pes> Pes for Held<'_, '_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let held: Vec<f64> = xs.chunks(n_dof).flat_map(|x| self.moved_back(x)).collect();
        let mut point = self.part.evaluate(&held, n_geom, n_dof, deriv);
        let total: f64 = self.masses.iter().step_by(3).sum();
        for row in point.gradient.iter_mut().flat_map(|g| g.chunks_mut(n_dof)) {
            let mut force = [0.0; 3];
            for (i, slope) in row.iter().enumerate() {
                force[i % 3] += slope;
            }
            for (i, (slope, mass)) in row.iter_mut().zip(self.masses).enumerate() {
                *slope -= mass / total * force[i % 3];
            }
        }
        point
    }
}

/// The minimum of one reactant: L-BFGS from the seed, then Newton's method.
fn relax<P: Pes + Send>(
    part: &mut Part<'_, P>,
    seed: &[f64],
    masses: &[f64],
) -> Result<Body, SiError> {
    if seed.len() == 3 {
        return Ok(Body {
            x: seed.to_vec(),
            masses: masses.to_vec(),
            curvatures: Vec::new(),
            modes: Vec::new(),
            linear: false,
            offset: 0.0,
            curvature_error: Some(0.0),
            turn: 0.0,
            rotor: SpeciesRotor::classical(),
        });
    }
    let mut held = Held {
        part,
        masses,
        at: centre(seed, masses),
    };
    let found = canonical_minimum(&mut held, seed, LBFGS_GRADIENT)?;
    let mut x = held.moved_back(&found.coords.to_vec());
    let mut best: Option<Body> = None;
    let mut last = Vec::new();
    let mut linear = false;
    for _ in 0..NEWTON_STEPS {
        if linear {
            // Only an error of the forces leads away from the line.
            MolecularLine::through(&x)?.collect(&mut x);
        }
        straighten(&mut x)?;
        let (body, step) = harmonic(part, &x, masses)?;
        let scale = body.curvatures.iter().fold(0.0_f64, |a, c| a.max(c.abs()));
        let floor = gamma(body.curvatures.len()) * scale;
        if let Some(lowest) = body.curvatures.iter().find(|c| c.is_nan() || **c <= floor) {
            return Err(SiError::runtime(format!(
                "the relaxed geometry is not a minimum: it has a mode of {:.1}i cm^-1",
                lowest.abs().sqrt() * HARTREE_TO_WAVENUMBER
            )));
        }
        if !body.offset.is_finite() {
            break;
        }
        // Rounding or the noise of the forces ends the descent.
        if let Some(found) = best.as_ref().filter(|best| body.offset >= best.offset) {
            let seen = shape(Target::Minimum, part, &found.x, masses, &[last, step])?;
            if let Some(seen) = seen {
                best = match seen.shape {
                    Shape::Bent { error: turn } => best.map(|body| Body { turn, ..body }),
                    _ => Some(harmonic(part, &seen.on_line, masses)?.0),
                };
            }
            break;
        }
        let done = body.offset <= MINIMUM_OFFSET;
        linear = body.linear;
        best = Some(body);
        if done {
            break;
        }
        for (value, moved) in x.iter_mut().zip(&step) {
            *value += moved;
        }
        last = step;
    }
    best.filter(|body| body.offset <= LARGEST_OFFSET)
        .ok_or_else(|| SiError::runtime("the geometry did not converge to a minimum"))
}

/// Append the rate constants to the CSV form of the report.
pub(super) fn add_columns(report: &WorkflowReport, text: String) -> Result<String, SiError> {
    let Some(constants) = report.rate_constant.as_ref() else {
        return Ok(text);
    };
    let failed = |error: csv::Error| SiError::runtime(format!("rate-constant columns: {error}"));
    let mut reader = csv::Reader::from_reader(text.as_bytes());
    let mut writer = csv::Writer::from_writer(Vec::new());
    let mut header = reader.headers().map_err(failed)?.clone();
    header.extend([
        "rate_constant_unit",
        "k_tst",
        "k_tst_lower",
        "k_tst_upper",
        "ln_k_tst",
        "ln_k_tst_bar",
        "ln_k_tst_numerical_bar",
        "k_recommended",
        "k_recommended_lower",
        "k_recommended_upper",
        "ln_k_recommended",
        "ln_k_recommended_bar",
        "ln_k_recommended_numerical_bar",
        "k_plain_instanton",
        "k_plain_instanton_lower",
        "k_plain_instanton_upper",
        "ln_k_plain_instanton",
        "ln_k_plain_instanton_bar",
        "ln_k_plain_instanton_numerical_bar",
        "barrier_hartree",
        "symmetry_factor",
        "electronic_factor",
        "rate_constant_assumed",
        "rate_constant_left_out",
        "rate_constant_refusal",
        "recommended_orbits",
        "plain_orbits",
        "geometric_symmetry_factor",
        "soft_mirror_mode",
        "rate_constant_rotation",
        "quantum_rotation",
        "odd_level",
    ]);
    writer.write_record(&header).map_err(failed)?;
    for (record, row) in reader.records().zip(&report.results) {
        let mut record = record.map_err(failed)?;
        let number = |value: Option<f64>| super::optional(value);
        record.push_field(constants.unit);
        for of in [
            |row: &RowRateConstants| Some(row.harmonic_tst),
            |row: &RowRateConstants| row.recommended,
            |row: &RowRateConstants| row.plain_instanton,
        ] {
            let k = row.rate_constant.as_ref().and_then(of);
            record.push_field(&number(k.map(|k| k.value)));
            record.push_field(&number(k.and_then(|k| k.lower)));
            record.push_field(&number(k.and_then(|k| k.upper)));
            record.push_field(&number(k.map(|k| k.ln_value)));
            record.push_field(&number(k.and_then(|k| k.bar)));
            record.push_field(&number(k.and_then(|k| k.numerical_bar)));
        }
        let reaction = constants.reaction.as_ref();
        record.push_field(&number(reaction.map(|r| r.barrier_hartree)));
        record.push_field(&number(reaction.map(|r| r.symmetry_factor)));
        record.push_field(&number(reaction.map(|r| r.electronic_factor)));
        record.push_field(&reaction.map_or(String::new(), |r| r.assumed.join("; ")));
        record.push_field(&reaction.map_or(String::new(), |r| r.left_out.join("; ")));
        record.push_field(constants.refusal.as_deref().unwrap_or_default());
        let own = row.rate_constant.as_ref();
        record.push_field(&number(own.and_then(|k| k.recommended_orbits)));
        record.push_field(&number(own.and_then(|k| k.plain_orbits)));
        record.push_field(&number(reaction.map(|r| r.geometric_symmetry_factor)));
        record.push_field(&number(own.and_then(|k| k.soft_mirror_mode)));
        record.push_field(&reaction.map_or(String::new(), |r| {
            let all = std::iter::once(&r.saddle).chain(&r.reactants);
            let named = all.filter_map(|one| Some(format!("{}: {}", one.name, one.rotation()?)));
            named.collect::<Vec<_>>().join("; ")
        }));
        record.push_field(&number(own.map(|k| k.quantum_rotation)));
        record.push_field(&number(own.and_then(|k| k.odd_level)));
        writer.write_record(&record).map_err(failed)?;
    }
    let bytes = writer
        .into_inner()
        .map_err(|error| SiError::runtime(format!("rate-constant columns: {error}")))?;
    String::from_utf8(bytes).map_err(|error| SiError::runtime(format!("CSV UTF-8: {error}")))
}

#[cfg(test)]
pub(super) mod tests;
