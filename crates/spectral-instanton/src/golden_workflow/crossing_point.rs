//! Rows of the `golden-rule` command for a crossing point that is known by its frequencies,
//! its moments of inertia and the slopes of the two states.
//!
//! These are the data of statistical programs for spin-forbidden reactions. The coordinate
//! that takes the molecule through the crossing is free of the others and has two straight
//! lines, and the vibrations and the rotation of the crossing point share the rest of the
//! energy,
//! ```text
//! N(E) = sum_n P(E - E_n),    E_n <= E.
//! ```
//! `P` is the probability of the golden rule for two lines or the one of Landau and Zener. A
//! state of the crossing point with more energy than `E` does not count, because the molecule
//! would then have less than its lowest level in the coordinate of the crossing.
//!
//! That end is a cut. A row where the energies from there to the bottom of the well of the
//! reactant would change the rate by more than a tenth says so. When the reactant is so cold that
//! only its lowest level counts, an integral over the energy falls in proportion to the
//! temperature, where the rate of a level is constant. Such an average is refused.

use std::time::Instant;

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

use super::fixed_energy::{
    descends, log_rate, require_bound_energy, require_rotation, require_weak_coupling,
    thermal_density, Density, NoResult,
};
use super::{far_from_exact, joined, FAR_FROM_EXACT, INVERSE_CM, KCAL_MOL};
use crate::crossed_lines::LinearCrossing;
use crate::dft::{AMU_TO_AU, AU_TIME_S};
use crate::error::SiError;
use crate::laplace_inversion::{inverse_laplace_at, ThermalLog};
use crate::quad::gauss_legendre_rule;
use crate::spin_boson::log_vibrational_partition;
use crate::state_count::{Rotation, Rotor, StateCount};
use crate::units::KB_HARTREE;
use crate::workflow::{optional, Refusal};

/// Width of the intervals in which states are counted.
const WIDTH: f64 = INVERSE_CM;
/// Smallest and largest number of intervals up to the energy of a row.
const INTERVALS: [usize; 2] = [500, 40_000];
/// `beta E` above the crossing where a thermal average ends.
const DECAYED: f64 = 40.0;
/// Points on each part of a thermal average.
const POINTS: usize = 16;
const MAX_HALVINGS: usize = 14;
/// Panels of an average with the probability of Landau and Zener, each half as long as the next.
const SHORTER_PANELS: i32 = 40;
/// Largest sum over the levels of the reactant along the coordinate of the crossing, over the
/// integral over its energy, with which a thermal average has a value.
const MOST_LEVELS_OVER_ENERGIES: f64 = 2.0;
/// Relative change of a thermal average with twice as many parts that is accepted.
const CONVERGED: f64 = 1e-9;

/// Relative distance of a given mass from the one of the gradients that needs no warning.
const SAME_MASS: f64 = 0.01;

/// The slopes of the two states in Cartesian coordinates.
pub(super) enum Slopes<'a> {
    /// `sqrt(|F_0 F_1|)` and `|F_0 - F_1|`.
    Lengths { mean: f64, difference: f64 },
    /// The gradients of the reactant and of the product, with the masses of the atoms.
    Gradients {
        masses_amu: &'a [f64],
        states: [&'a [[f64; 3]]; 2],
    },
}

/// The coordinate that takes the molecule through the crossing.
///
/// Both probabilities depend on `|F_0 - F_1|^2 / mu` and `|F_0 F_1| / mu`. In mass-weighted
/// coordinates the mass is 1 and the normal of the seam is `(g_0 - g_1) / sqrt(m)`, so the
/// mass for the Cartesian length of `g_0 - g_1` is
/// ```text
/// mu = sum_i (g_0 - g_1)_i^2 / sum_i ((g_0 - g_1)_i^2 / m_i).
/// ```
#[derive(Debug)]
struct Coordinate {
    mass_amu: f64,
    mean: f64,
    difference: f64,
    /// The mass of the gradients, where the configuration has them.
    matching_mass_amu: Option<f64>,
}

impl Coordinate {
    fn new(mass_amu: Option<f64>, slopes: &Slopes<'_>) -> Result<Self, SiError> {
        let (matching, mean, difference) = match *slopes {
            Slopes::Lengths { mean, difference } => (None, mean, difference),
            Slopes::Gradients { masses_amu, states } => {
                let (mass, mean, difference) = Self::of_gradients(masses_amu, states)?;
                (Some(mass), mean, difference)
            }
        };
        let mass_amu = mass_amu.or(matching).ok_or_else(|| {
            SiError::value(
                "model.reduced_mass_amu is missing: give it with the lengths of the gradients, or \
                 give the gradients and masses_amu in place of the lengths",
            )
        })?;
        Ok(Self {
            mass_amu,
            mean,
            difference,
            matching_mass_amu: matching,
        })
    }

    /// The mass and the two lengths.
    fn of_gradients(
        masses_amu: &[f64],
        states: [&[[f64; 3]]; 2],
    ) -> Result<(f64, f64, f64), SiError> {
        positive("masses_amu", masses_amu)?;
        if states.iter().any(|own| own.len() != masses_amu.len()) {
            return Err(SiError::value(format!(
                "each gradient has three numbers for each atom, but there are {} masses and \
                 gradients for {} and {} atoms",
                masses_amu.len(),
                states[0].len(),
                states[1].len()
            )));
        }
        let [reactant, product] = states.map(|own| own.as_flattened());
        if reactant
            .iter()
            .chain(product)
            .any(|value| !value.is_finite())
        {
            return Err(SiError::value("the gradients have to be finite"));
        }
        let weighted = |values: &[f64]| -> Vec<f64> {
            let masses = masses_amu.iter().flat_map(|mass| [mass; 3]);
            values.iter().zip(masses).map(|(g, m)| g / m).collect()
        };
        let difference: Vec<f64> = reactant.iter().zip(product).map(|(r, p)| r - p).collect();
        let over_mass = weighted(&difference);
        let square = exact_dot_f64(&difference, &difference);
        let square_over_mass = exact_dot_f64(&difference, &over_mass);
        if square_over_mass == 0.0 {
            return Err(SiError::value(
                "the gradients of the two states are the same, so there is no crossing",
            ));
        }
        // The slopes along the normal, in the coordinate with the mass `mass`.
        let slopes = [reactant, product]
            .map(|own| exact_dot_f64(own, &over_mass) / square_over_mass * square.sqrt());
        let mean = (slopes[0] * slopes[1]).abs().sqrt();
        Ok((square / square_over_mass, mean, square.sqrt()))
    }

    /// What a reader of the rates has to know about the mass.
    fn warning(&self) -> Option<String> {
        let Some(matching) = self.matching_mass_amu else {
            return Some(format!(
                "the mass of {} amu was not checked: the configuration has the slopes as two \
                 lengths. The mass has to be that of the coordinate of the slopes, which is \
                 sum(dg^2) / sum(dg^2 / m) for the lengths of Cartesian gradients. Give the \
                 gradients and masses_amu in place of the lengths to have it calculated",
                self.mass_amu
            ));
        };
        ((self.mass_amu / matching - 1.0).abs() > SAME_MASS).then(|| {
            format!(
                "reduced_mass_amu is {} amu, but the mass that belongs to the Cartesian gradients is \
                 {matching:.4} amu. The rates are for the given mass. Leave out reduced_mass_amu to \
                 use the other one",
                self.mass_amu
            )
        })
    }
}

/// The data of one crossing point in the units of the configuration.
pub(super) struct CrossingData<'a> {
    /// That of the gradients when it is missing.
    pub reduced_mass_amu: Option<f64>,
    pub slopes: Slopes<'a>,
    pub height_kcal_mol: f64,
    /// Of the reactant and of the crossing point, as wavenumbers.
    pub frequencies: [&'a [f64]; 2],
    /// In daltons times square bohr.
    pub moments: [Option<[f64; 3]>; 2],
    /// Symmetry numbers of the reactant and of the crossing point.
    pub symmetry: [u32; 2],
    /// Numbers of optical isomers of both.
    pub isomers: [u32; 2],
}

/// Harmonic vibrations and a rigid rotation.
struct Body {
    omega: Vec<f64>,
    rotor: Option<Rotor>,
}

impl Body {
    fn log_partition(&self, rotation: Rotation) -> Result<impl Fn(f64) -> f64 + '_, SiError> {
        let turning = self
            .rotor
            .map(|rotor| rotor.log_partition(rotation))
            .transpose()?;
        Ok(move |beta: f64| {
            let turning = turning.as_ref().map_or(0.0, |turning| turning(beta));
            log_vibrational_partition(&self.omega, beta) + turning
        })
    }

    fn states(
        &self,
        rotation: Rotation,
        width: f64,
        intervals: usize,
    ) -> Result<StateCount, SiError> {
        let vibrations = StateCount::vibrations(&self.omega, width, intervals);
        match &self.rotor {
            Some(rotor) => vibrations.rotating(rotor, rotation),
            None => Ok(vibrations),
        }
    }
}

/// The two ways to change the state at the crossing.
#[derive(Clone, Copy, Debug)]
enum Passage {
    WeakCoupling,
    LandauZener,
}

/// A crossing point in atomic units, with energies from the lowest vibrational level of the
/// reactant.
pub(super) struct StatisticalCrossing {
    reactant: Body,
    crossing: Body,
    coordinate: Coordinate,
    lines: LinearCrossing,
    /// Lowest vibrational level of the crossing point.
    level: f64,
    /// Quantum of the reactant along the coordinate that crosses.
    quantum: f64,
    degeneracy: f64,
}

/// What the configuration of a crossing point amounts to.
#[derive(Clone, Debug, Serialize)]
pub struct CrossingPointSummary {
    /// Lowest vibrational level of the crossing point above that of the reactant.
    pub lowest_level_kcal_mol: f64,
    /// Number of equivalent crossings that the rates contain.
    pub path_degeneracy: f64,
    /// Whether the energies contain the rotation.
    pub rotation: bool,
    /// Quantum of the reactant along the coordinate that crosses, the product of its
    /// frequencies over that of the crossing point. The two have the same Hessian along the
    /// seam where the reactant is harmonic, and the quotient is exact then.
    pub reactant_quantum_cm1: f64,
    /// The mass and the slopes in the rates.
    pub reduced_mass_amu: f64,
    pub mean_gradient_hartree_bohr: f64,
    pub gradient_difference_hartree_bohr: f64,
    /// The mass that belongs to the gradients, or null where the configuration has none.
    pub matching_mass_amu: Option<f64>,
    /// Null when the mass belongs to the gradients.
    pub mass_warning: Option<String>,
}

/// One energy, and one angular momentum where the configuration has them. All rates contain
/// the path degeneracy, and no `N(E)` does.
#[derive(Clone, Debug, Serialize)]
pub struct CrossingEnergyRecord {
    pub energy_kcal_mol: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angular_momentum: Option<u32>,
    /// `k(E)` with the exact probability of the golden rule for two lines, over the counted
    /// states of the crossing point.
    pub weak_coupling_rate_per_s: Option<f64>,
    /// The same with the probability of Landau and Zener.
    pub landau_zener_rate_per_s: Option<f64>,
    /// `k(E)` from the thermal instantons of the two lines by steepest descent.
    pub instanton_rate_per_s: Option<f64>,
    pub weak_coupling_cumulative_probability: Option<f64>,
    pub landau_zener_cumulative_probability: Option<f64>,
    pub instanton_cumulative_probability: Option<f64>,
    /// `rho(E)` of the reactant in the first two rates.
    pub reactant_states_per_kcal_mol: Option<f64>,
    /// For the instanton only: `ok` within a tenth of the weak-coupling rate of this row, else
    /// `approximate`, or `refused`.
    pub instanton_status: &'static str,
    /// Next orders of steepest descent in `N(E)` and in the density of states.
    pub next_order: Option<f64>,
    pub reactant_next_order: Option<f64>,
    pub stationary_temperature_k: Option<f64>,
    /// Energy of the instanton in the coordinate of the crossing.
    pub instanton_path_energy_kcal_mol: Option<f64>,
    /// That the weak-coupling rate depends on where the lines end, or that the instanton is far
    /// from it, and by which factor.
    pub warning: Option<String>,
    /// Why the row has only the rate of the other passage.
    pub weak_coupling_refusal: Option<Refusal>,
    pub landau_zener_refusal: Option<Refusal>,
    pub instanton_refusal: Option<Refusal>,
    /// Why the row has neither of the first two rates.
    pub refusal: Option<Refusal>,
    pub wall_seconds: f64,
}

/// One temperature: `k(T)` is the average of `k(E)` over the states of the reactant.
#[derive(Clone, Debug, Serialize)]
pub struct CrossingThermalRecord {
    pub temperature_k: f64,
    pub weak_coupling_rate_per_s: Option<f64>,
    pub landau_zener_rate_per_s: Option<f64>,
    pub instanton_rate_per_s: Option<f64>,
    /// As in [`CrossingEnergyRecord`].
    pub instanton_status: &'static str,
    pub instanton_path_energy_kcal_mol: Option<f64>,
    /// As in [`CrossingEnergyRecord`].
    pub warning: Option<String>,
    /// As in [`CrossingEnergyRecord`].
    pub weak_coupling_refusal: Option<Refusal>,
    pub landau_zener_refusal: Option<Refusal>,
    pub instanton_refusal: Option<Refusal>,
    pub refusal: Option<Refusal>,
    pub wall_seconds: f64,
}

/// A value with weak coupling and one of Landau and Zener, or why there is none.
type OfPassages = [Result<f64, NoResult>; 2];

/// The refusal of a row without any of the two values, and those of the two values in a row with
/// one of them.
fn refusals(found: Result<&OfPassages, &NoResult>) -> (Option<Refusal>, [Option<Refusal>; 2]) {
    match found {
        Err(refused) | Ok([Err(refused), Err(_)]) => (Some(refused.refusal()), [None, None]),
        Ok(both) => {
            let own = both.each_ref().map(|one| one.as_ref().err());
            (None, own.map(|refused| refused.map(NoResult::refusal)))
        }
    }
}

/// The refusal of a golden-rule probability above 1 for the instanton of the same row, which is of
/// the same order in the coupling.
fn require_second_order([weak_coupling, _]: &OfPassages) -> Result<(), NoResult> {
    match weak_coupling {
        Err(refused) if refused.is_strong_coupling() => Err(refused.clone()),
        _ => Ok(()),
    }
}

/// The counted sums at one energy.
struct Counted {
    sums: OfPassages,
    density: Density,
}

/// The instanton of the two lines at one energy.
struct Instanton {
    log_probability: f64,
    density: Density,
    next_order: f64,
    beta: f64,
    path_energy: f64,
}

/// Number of intervals for the states up to `energy`.
fn intervals(energy: f64) -> usize {
    let [fewest, most] = INTERVALS;
    ((energy / WIDTH).ceil() as usize).clamp(fewest, most)
}

fn positive(name: &str, values: &[f64]) -> Result<(), SiError> {
    if values.iter().all(|value| value.is_finite() && *value > 0.0) {
        return Ok(());
    }
    Err(SiError::value(format!("model.{name} has to be positive")))
}

/// The weak-coupling rate of a row and the same one with the energies in the coordinate of the
/// crossing from the bottom of the well of the reactant.
struct Ends {
    rate: f64,
    from_the_bottom: Option<f64>,
}

/// Status and warning of an instanton next to the counted states of the same model. They have
/// the exact rate unless it depends on where the lines end. Without it nothing shows how far the
/// instanton is from it.
fn against_the_count(
    instanton: Option<f64>,
    counted: Option<Ends>,
    descends: bool,
) -> (&'static str, Option<String>) {
    let Some(Ends {
        rate,
        from_the_bottom,
    }) = counted
    else {
        return (instanton.map_or("refused", |_| "approximate"), None);
    };
    let more = from_the_bottom.map(|whole| whole / rate);
    let more = more.filter(|more| more.is_finite() && *more > FAR_FROM_EXACT);
    let cut = more.map(|more| {
        format!(
            "the counted states end at the lowest level of the reactant, and with the half \
             quantum from there to the bottom of its well the weak-coupling rate is {more:.2} \
             times as large"
        )
    });
    let distance = instanton.and_then(|instanton| {
        let ratio = instanton / rate;
        let found = far_from_exact("the instanton rate", rgsafemath_core::ln_certified(ratio))?;
        Some(if cut.is_some() {
            format!("the instanton rate, which has no such end, is {ratio:.2} times the weak-coupling rate")
        } else {
            found
        })
    });
    let status = match instanton {
        None => "refused",
        Some(_) if descends && distance.is_none() => "ok",
        Some(_) => "approximate",
    };
    (status, joined(cut.into_iter().chain(distance)))
}

impl StatisticalCrossing {
    pub fn new(data: &CrossingData<'_>) -> Result<Self, SiError> {
        let coordinate = Coordinate::new(data.reduced_mass_amu, &data.slopes)?;
        positive("reduced_mass_amu", &[coordinate.mass_amu])?;
        positive("mean_gradient_hartree_bohr", &[coordinate.mean])?;
        positive("gradient_difference_hartree_bohr", &[coordinate.difference])?;
        let [reactant, crossing] = data.frequencies;
        positive("reactant_frequencies_cm1", reactant)?;
        positive("crossing_frequencies_cm1", crossing)?;
        if crossing.len() + 1 != reactant.len() {
            return Err(SiError::value(format!(
                "the crossing point has one vibration less than the reactant, but the \
                 configuration has {} and {}",
                crossing.len(),
                reactant.len()
            )));
        }
        if data.moments[0].is_some() != data.moments[1].is_some() {
            return Err(SiError::value(
                "give the moments of inertia of both the reactant and the crossing point, or of neither",
            ));
        }
        if data.symmetry.contains(&0) || data.isomers.contains(&0) {
            return Err(SiError::value(
                "symmetry numbers and optical isomers count from one",
            ));
        }
        if !data.height_kcal_mol.is_finite() {
            return Err(SiError::value(
                "model.crossing_height_kcal_mol has to be finite",
            ));
        }
        // Operations of the reactant over those of the crossing point, with the reflections.
        let [reactant_operations, crossing_operations] =
            [0, 1].map(|k| f64::from(data.symmetry[k]) / f64::from(data.isomers[k]));
        let degeneracy = reactant_operations / crossing_operations;
        let body = |k: usize| -> Result<Body, SiError> {
            let moments = data.moments[k].map(|own| own.map(|value| value * AMU_TO_AU));
            Ok(Body {
                omega: data.frequencies[k].iter().map(|w| w * INVERSE_CM).collect(),
                rotor: moments.map(Rotor::new).transpose()?,
            })
        };
        let (reactant, crossing) = (body(0)?, body(1)?);
        let log_quanta = |body: &Body| {
            exact_sum_f64(
                &body
                    .omega
                    .iter()
                    .map(|w| ln_certified(*w))
                    .collect::<Vec<_>>(),
            )
        };
        let quantum = exp_certified(log_quanta(&reactant) - log_quanta(&crossing));
        let level = data.height_kcal_mol * KCAL_MOL
            + 0.5 * (exact_sum_f64(&crossing.omega) - exact_sum_f64(&reactant.omega));
        Ok(Self {
            reactant,
            crossing,
            lines: LinearCrossing::new(
                coordinate.mass_amu * AMU_TO_AU,
                coordinate.mean,
                coordinate.difference,
            )?,
            coordinate,
            level,
            quantum,
            degeneracy,
        })
    }

    pub fn modes(&self) -> usize {
        self.reactant.omega.len()
    }

    /// All vibrations of the reactant and of the crossing point, as wavenumbers.
    pub fn wavenumbers(&self) -> Vec<f64> {
        let both = self.reactant.omega.iter().chain(&self.crossing.omega);
        both.map(|omega| omega / INVERSE_CM).collect()
    }

    pub fn has_rotation(&self) -> bool {
        self.reactant.rotor.is_some()
    }

    pub fn summary(&self) -> CrossingPointSummary {
        CrossingPointSummary {
            lowest_level_kcal_mol: self.level / KCAL_MOL,
            path_degeneracy: self.degeneracy,
            rotation: self.has_rotation(),
            reactant_quantum_cm1: self.quantum / INVERSE_CM,
            reduced_mass_amu: self.coordinate.mass_amu,
            mean_gradient_hartree_bohr: self.coordinate.mean,
            gradient_difference_hartree_bohr: self.coordinate.difference,
            matching_mass_amu: self.coordinate.matching_mass_amu,
            mass_warning: self.coordinate.warning(),
        }
    }

    /// All of the rotation where no angular momentum is asked for.
    fn rotation(&self, momentum: Option<u32>) -> Rotation {
        match momentum {
            Some(momentum) => Rotation::Momentum(momentum),
            None if self.has_rotation() => Rotation::Whole,
            None => Rotation::Without,
        }
    }

    /// Probability at `energy` in the coordinate of the crossing.
    fn probability(&self, passage: Passage, energy: f64, coupling: f64) -> Result<f64, SiError> {
        let from_crossing = energy - self.level;
        match passage {
            Passage::WeakCoupling => self
                .lines
                .weak_coupling_probability(from_crossing, coupling),
            Passage::LandauZener => {
                Ok(self.lines.landau_zener_probability(from_crossing, coupling))
            }
        }
    }

    /// Sums over the states of the crossing point, counted in `intervals` up to `energy`.
    fn counted(
        &self,
        rotation: Rotation,
        energy: f64,
        coupling: f64,
        intervals: usize,
    ) -> Result<Counted, SiError> {
        let width = energy / intervals as f64;
        let states = self.crossing.states(rotation, width, intervals)?.states;
        let sum = |passage: Passage| -> Result<[f64; 2], SiError> {
            let mut largest = 0.0_f64;
            let mut terms = Vec::with_capacity(states.len());
            for (j, count) in states.iter().enumerate() {
                if *count > 0.0 {
                    let left = (intervals - j) as f64 * width;
                    let probability = match passage {
                        Passage::WeakCoupling => self.probability(passage, left, coupling)?,
                        Passage::LandauZener => self.lines.mean_landau_zener_probability(
                            left - self.level,
                            width,
                            coupling,
                        )?,
                    };
                    largest = largest.max(probability);
                    terms.push(count * probability);
                }
            }
            Ok([exact_sum_f64(&terms), largest])
        };
        // The levels of the vibrations and of one angular momentum lie apart. Their density is
        // that of steepest descent, which is smooth.
        let density = if rotation == Rotation::Whole {
            let states = self.reactant.states(rotation, width, intervals)?.states;
            Density {
                log: ln_certified(states[intervals] / width),
                error: 0.0,
                next_order: None,
                remainder: 0.0,
            }
        } else {
            self.smooth_density(rotation, energy)?.0
        };
        let sums = [Passage::WeakCoupling, Passage::LandauZener];
        Ok(Counted {
            sums: sums.map(|passage| {
                let [sum, largest] = sum(passage)?;
                if let Passage::WeakCoupling = passage {
                    require_weak_coupling(largest)?;
                }
                Ok(sum)
            }),
            density,
        })
    }

    /// The weak-coupling sum at `energy` with the energies in the coordinate of the crossing
    /// from the bottom of the well of the reactant.
    ///
    /// The probability of the lines is a smooth function of the energy, and a level of the
    /// reactant stands for the energies within half a quantum of it. The lowest one therefore
    /// begins at the bottom of the well, and a sum from the level itself has half of it.
    fn counted_from_the_bottom(
        &self,
        rotation: Rotation,
        energy: f64,
        coupling: f64,
    ) -> Result<f64, SiError> {
        let whole = energy + 0.5 * self.quantum;
        let intervals = intervals(whole);
        let width = whole / intervals as f64;
        let states = self.crossing.states(rotation, width, intervals)?.states;
        let mut terms = Vec::with_capacity(states.len());
        for (j, count) in states.iter().enumerate() {
            if *count > 0.0 {
                let left = energy - j as f64 * width;
                terms.push(count * self.probability(Passage::WeakCoupling, left, coupling)?);
            }
        }
        Ok(exact_sum_f64(&terms))
    }

    /// Density of states of the reactant by steepest descent, and its `beta`.
    fn smooth_density(&self, rotation: Rotation, energy: f64) -> Result<(Density, f64), SiError> {
        let log_partition = self.reactant.log_partition(rotation)?;
        let found = thermal_density(self.modes(), energy, &log_partition)?;
        Ok((
            Density {
                log: found.log,
                error: found.total_error(),
                next_order: Some(found.next_order),
                remainder: found.remainder,
            },
            found.beta,
        ))
    }

    /// Refusal of an instanton that is below the lowest level of the reactant in the
    /// coordinate of the crossing. The lines have no bottom, and a molecule has one.
    fn require_path_energy(&self, beta: f64) -> Result<f64, NoResult> {
        let energy = self.level + self.lines.thermal_energy(beta);
        if energy > 0.0 {
            return Ok(energy);
        }
        Err(NoResult::new(
            "below-lowest-level",
            format!(
                "the path of the two lines has {:.2} kcal/mol in the coordinate of the crossing, \
                 which is below the lowest vibrational level of the reactant: the lines end \
                 before the path does, and the rate needs the real surfaces",
                energy / KCAL_MOL
            ),
        ))
    }

    fn instanton(
        &self,
        rotation: Rotation,
        energy: f64,
        coupling: f64,
    ) -> Result<Instanton, NoResult> {
        let (density, start) = self.smooth_density(rotation, energy)?;
        let log_partition = self.crossing.log_partition(rotation)?;
        let at = inverse_laplace_at(energy, start, &mut |beta| {
            Ok(ThermalLog {
                log: self.lines.log_thermal_flux(beta, coupling) - beta * self.level
                    + log_partition(beta),
                error: 0.0,
            })
        })?;
        Ok(Instanton {
            path_energy: self.require_path_energy(at.beta)?,
            log_probability: at.log + ln_certified(2.0 * std::f64::consts::PI),
            density,
            next_order: at.next_order,
            beta: at.beta,
        })
    }

    pub fn energy_row(
        &self,
        energy_kcal_mol: f64,
        momentum: Option<u32>,
        coupling: f64,
    ) -> CrossingEnergyRecord {
        let started = Instant::now();
        let energy = energy_kcal_mol * KCAL_MOL;
        let rotation = self.rotation(momentum);
        let counted = self.require_level(rotation, energy).and_then(|()| {
            self.counted(rotation, energy, coupling, intervals(energy))
                .map_err(NoResult::from)
        });
        let instanton = counted.as_ref().ok().map(|counted| {
            require_second_order(&counted.sums)?;
            self.instanton(rotation, energy, coupling)
        });
        let found = instanton.as_ref().and_then(|found| found.as_ref().ok());
        let density = counted.as_ref().ok().map(|counted| &counted.density);
        let sums = counted.as_ref().map(|counted| &counted.sums);
        let (refusal, [weak_coupling_refusal, landau_zener_refusal]) = refusals(sums);
        let sum = |place: usize| sums.ok()?[place].as_ref().ok().copied();
        let [weak_coupling, landau_zener] = [0, 1].map(sum);
        let rate = |log_probability: f64, density: &Density| {
            self.degeneracy * exp_certified(log_rate(log_probability, density))
        };
        let of_count = |probability: Option<f64>| {
            probability.zip(density).map(|(probability, density)| {
                if probability > 0.0 {
                    rate(ln_certified(probability), density)
                } else {
                    0.0
                }
            })
        };
        let weak_coupling_rate = of_count(weak_coupling);
        let instanton_rate = found.map(|found| rate(found.log_probability, &found.density));
        let descends = found.is_some_and(|found| {
            descends(Some(found.next_order)) && descends(found.density.next_order)
        });
        let ends = weak_coupling_rate.zip(density).map(|(counted, density)| {
            let from_the_bottom = self.counted_from_the_bottom(rotation, energy, coupling);
            Ends {
                rate: counted,
                from_the_bottom: (from_the_bottom.ok()).map(|sum| rate(ln_certified(sum), density)),
            }
        });
        let (instanton_status, warning) = against_the_count(instanton_rate, ends, descends);
        CrossingEnergyRecord {
            energy_kcal_mol,
            angular_momentum: momentum,
            weak_coupling_rate_per_s: weak_coupling_rate,
            landau_zener_rate_per_s: of_count(landau_zener),
            instanton_rate_per_s: instanton_rate,
            weak_coupling_cumulative_probability: weak_coupling,
            landau_zener_cumulative_probability: landau_zener,
            instanton_cumulative_probability: found
                .map(|found| exp_certified(found.log_probability)),
            reactant_states_per_kcal_mol: density
                .map(|density| exp_certified(density.log) * KCAL_MOL),
            instanton_status,
            next_order: found.map(|found| found.next_order),
            reactant_next_order: found.and_then(|found| found.density.next_order),
            stationary_temperature_k: found.map(|found| 1.0 / (KB_HARTREE * found.beta)),
            instanton_path_energy_kcal_mol: found.map(|found| found.path_energy / KCAL_MOL),
            warning,
            weak_coupling_refusal,
            landau_zener_refusal,
            instanton_refusal: instanton
                .as_ref()
                .and_then(|found| found.as_ref().err())
                .map(NoResult::refusal),
            refusal,
            wall_seconds: started.elapsed().as_secs_f64(),
        }
    }

    /// Refusal of an energy that the reactant does not have with this angular momentum.
    fn require_level(&self, rotation: Rotation, energy: f64) -> Result<(), NoResult> {
        require_bound_energy(energy)?;
        match &self.reactant.rotor {
            Some(rotor) => require_rotation("reactant", rotor, rotation, 0.0, energy),
            None => Ok(()),
        }
    }

    /// Logarithm of `int P(E) exp(-beta E) dE` over the energies in the coordinate of the
    /// crossing from `lowest`, which counts from the lowest level of the reactant, and the mean
    /// of `P` with this integrand as its weight.
    fn log_thermal_probability(
        &self,
        passage: Passage,
        lowest: f64,
        beta: f64,
        coupling: f64,
    ) -> Result<[f64; 2], SiError> {
        // The probability of Landau and Zener starts at the crossing, and at a weak coupling it
        // falls from there as the inverse root of the energy. The root is the variable.
        let start = match passage {
            Passage::WeakCoupling => lowest,
            Passage::LandauZener => self.level.max(lowest),
        };
        let length = self.level.max(lowest) - start + DECAYED / beta;
        let rule = gauss_legendre_rule(POINTS)?;
        // The probability of Landau and Zener is 1 at the crossing and falls over a root in
        // proportion to the square of the coupling, so its panels get shorter towards it.
        let mut edges = vec![0.0];
        if let Passage::LandauZener = passage {
            edges.extend((1..=SHORTER_PANELS).rev().map(|k| 0.5_f64.powi(k)));
        }
        edges.push(1.0);
        let integral = |parts: usize| -> Result<[f64; 2], SiError> {
            let mut terms = Vec::with_capacity((edges.len() - 1) * parts * POINTS);
            let mut squares = Vec::with_capacity((edges.len() - 1) * parts * POINTS);
            for panel in edges.windows(2) {
                let half = 0.5 * (panel[1] - panel[0]) / parts as f64;
                for part in 0..parts {
                    for (node, weight) in rule.nodes.iter().zip(&rule.weights) {
                        let root = panel[0] + half * ((2 * part + 1) as f64 + node);
                        let above = length * root * root;
                        let size =
                            2.0 * length * root * half * weight * exp_certified(-beta * above);
                        let probability = self.probability(passage, start + above, coupling)?;
                        terms.push(size * probability);
                        squares.push(size * probability * probability);
                    }
                }
            }
            Ok([terms, squares].map(|own| exact_sum_f64(&own)))
        };
        let mut parts = 4;
        let [mut value, _] = integral(parts)?;
        for _ in 0..MAX_HALVINGS {
            parts *= 2;
            let [finer, square] = integral(parts)?;
            let change = (finer - value).abs();
            value = finer;
            if value > 0.0 && change <= CONVERGED * value {
                return Ok([ln_certified(value) - beta * start, square / value]);
            }
        }
        Err(SiError::coarse("the thermal average did not converge"))
    }

    /// Distance of the levels of the reactant along the coordinate of the crossing, over `k_B T`.
    fn quanta(&self, beta: f64) -> f64 {
        beta * self.quantum
    }

    /// Refusal of a temperature at which the levels of the reactant along the coordinate of the
    /// crossing are too far apart for an integral over its energy, whose logarithm `integral` is.
    ///
    /// The sum over the levels is no better rate there: far below the crossing the lines have
    /// several times the rate of the lowest level of a well.
    fn require_levels(&self, integral: f64, beta: f64, coupling: f64) -> Result<(), NoResult> {
        let quanta = self.quanta(beta);
        if quanta <= 1.0 {
            return Ok(());
        }
        let count = (self.level.max(0.0) / self.quantum + DECAYED / quanta).ceil() as usize;
        let terms: Result<Vec<f64>, SiError> = (0..=count)
            .map(|n| {
                let energy = n as f64 * self.quantum;
                let weight = exp_certified(-beta * energy - integral);
                Ok(self.quantum
                    * weight
                    * self.probability(Passage::WeakCoupling, energy, coupling)?)
            })
            .collect();
        let ratio = exact_sum_f64(&terms?);
        if ratio <= MOST_LEVELS_OVER_ENERGIES {
            return Ok(());
        }
        Err(NoResult::new(
            "no-rate",
            format!(
                "the temperature is too low for an average over a continuous energy: k_B T is {:.3} \
                 cm^-1, the reactant has a quantum of {:.0} cm^-1 along the coordinate that \
                 crosses, and a sum over its levels there is {ratio:.1} times the average. The \
                 average falls to zero with the temperature, and the rate of the lowest level is \
                 constant",
                1.0 / (beta * INVERSE_CM),
                self.quantum / INVERSE_CM
            ),
        ))
    }

    pub fn thermal_row(&self, temperature: f64, coupling: f64) -> CrossingThermalRecord {
        let started = Instant::now();
        let beta = 1.0 / (KB_HARTREE * temperature);
        let rotation = self.rotation(None);
        // `ln k` in inverse seconds from the flux of the coordinate of the crossing.
        let states = || -> Result<f64, SiError> {
            Ok(self.crossing.log_partition(rotation)?(beta)
                - self.reactant.log_partition(rotation)?(beta)
                + ln_certified(self.degeneracy)
                - ln_certified(AU_TIME_S))
        };
        let average = |flux: f64| -> Result<f64, SiError> {
            Ok(exp_certified(
                flux - ln_certified(2.0 * std::f64::consts::PI) + states()?,
            ))
        };
        let flux = |passage: Passage, lowest: f64| {
            self.log_thermal_probability(passage, lowest, beta, coupling)
        };
        let averages = || -> Result<OfPassages, NoResult> {
            let weak = flux(Passage::WeakCoupling, 0.0);
            let weak = match weak {
                Ok([weak, mean]) => {
                    self.require_levels(weak, beta, coupling)?;
                    require_weak_coupling(mean).and_then(|()| Ok(average(weak)?))
                }
                // Without it nothing shows whether these levels are too far apart for an average.
                Err(error) if self.quanta(beta) > 1.0 => return Err(error.into()),
                Err(error) => Err(error.into()),
            };
            let landau_zener = flux(Passage::LandauZener, 0.0).and_then(|[flux, _]| average(flux));
            Ok([weak, landau_zener.map_err(NoResult::from)])
        };
        let averages = averages();
        let instanton = || -> Result<[f64; 2], NoResult> {
            if let Ok(rates) = &averages {
                require_second_order(rates)?;
            }
            let energy = self.require_path_energy(beta)?;
            let flux = self.lines.log_thermal_flux(beta, coupling) - beta * self.level;
            Ok([exp_certified(flux + states()?), energy / KCAL_MOL])
        };
        let instanton = instanton();
        let found = instanton.as_ref().ok();
        let (refusal, [weak_coupling_refusal, landau_zener_refusal]) = refusals(averages.as_ref());
        let rate = |place: usize| averages.as_ref().ok()?[place].as_ref().ok().copied();
        let [weak_coupling_rate, landau_zener_rate] = [0, 1].map(rate);
        let instanton_rate = found.map(|[rate, _]| *rate);
        let ends = weak_coupling_rate.map(|rate| Ends {
            rate,
            from_the_bottom: flux(Passage::WeakCoupling, -0.5 * self.quantum)
                .and_then(|[flux, _]| average(flux))
                .ok(),
        });
        let (instanton_status, warning) = against_the_count(instanton_rate, ends, true);
        CrossingThermalRecord {
            temperature_k: temperature,
            weak_coupling_rate_per_s: weak_coupling_rate,
            landau_zener_rate_per_s: landau_zener_rate,
            instanton_rate_per_s: instanton_rate,
            instanton_status,
            instanton_path_energy_kcal_mol: found.map(|[_, energy]| *energy),
            warning,
            weak_coupling_refusal,
            landau_zener_refusal,
            instanton_refusal: instanton.as_ref().err().map(NoResult::refusal),
            refusal,
            wall_seconds: started.elapsed().as_secs_f64(),
        }
    }
}

pub(super) const ENERGY_COLUMNS: [&str; 23] = [
    "energy_kcal_mol",
    "angular_momentum",
    "weak_coupling_rate_per_s",
    "landau_zener_rate_per_s",
    "instanton_rate_per_s",
    "weak_coupling_cumulative_probability",
    "landau_zener_cumulative_probability",
    "instanton_cumulative_probability",
    "reactant_states_per_kcal_mol",
    "instanton_status",
    "next_order",
    "reactant_next_order",
    "stationary_temperature_k",
    "instanton_path_energy_kcal_mol",
    "weak_coupling_refusal_kind",
    "weak_coupling_refusal_reason",
    "landau_zener_refusal_kind",
    "landau_zener_refusal_reason",
    "instanton_refusal_kind",
    "instanton_refusal_reason",
    "refusal_kind",
    "refusal_reason",
    "warning",
];

pub(super) const THERMAL_COLUMNS: [&str; 15] = [
    "temperature_k",
    "weak_coupling_rate_per_s",
    "landau_zener_rate_per_s",
    "instanton_rate_per_s",
    "instanton_status",
    "instanton_path_energy_kcal_mol",
    "weak_coupling_refusal_kind",
    "weak_coupling_refusal_reason",
    "landau_zener_refusal_kind",
    "landau_zener_refusal_reason",
    "instanton_refusal_kind",
    "instanton_refusal_reason",
    "refusal_kind",
    "refusal_reason",
    "warning",
];

fn refusal_cells(refusal: Option<&Refusal>) -> [String; 2] {
    match refusal {
        Some(refusal) => [refusal.kind.clone(), refusal.reason.clone()],
        None => Default::default(),
    }
}

pub(super) fn energy_cells(row: &CrossingEnergyRecord) -> Vec<String> {
    let momentum = row.angular_momentum.map(|j| j.to_string());
    let [weak_coupling_kind, weak_coupling_reason] =
        refusal_cells(row.weak_coupling_refusal.as_ref());
    let [landau_zener_kind, landau_zener_reason] = refusal_cells(row.landau_zener_refusal.as_ref());
    let [instanton_kind, instanton_reason] = refusal_cells(row.instanton_refusal.as_ref());
    let [kind, reason] = refusal_cells(row.refusal.as_ref());
    let cells: [String; ENERGY_COLUMNS.len()] = [
        row.energy_kcal_mol.to_string(),
        momentum.unwrap_or_default(),
        optional(row.weak_coupling_rate_per_s),
        optional(row.landau_zener_rate_per_s),
        optional(row.instanton_rate_per_s),
        optional(row.weak_coupling_cumulative_probability),
        optional(row.landau_zener_cumulative_probability),
        optional(row.instanton_cumulative_probability),
        optional(row.reactant_states_per_kcal_mol),
        row.instanton_status.to_string(),
        optional(row.next_order),
        optional(row.reactant_next_order),
        optional(row.stationary_temperature_k),
        optional(row.instanton_path_energy_kcal_mol),
        weak_coupling_kind,
        weak_coupling_reason,
        landau_zener_kind,
        landau_zener_reason,
        instanton_kind,
        instanton_reason,
        kind,
        reason,
        row.warning.clone().unwrap_or_default(),
    ];
    cells.into()
}

pub(super) fn thermal_cells(row: &CrossingThermalRecord) -> Vec<String> {
    let [weak_coupling_kind, weak_coupling_reason] =
        refusal_cells(row.weak_coupling_refusal.as_ref());
    let [landau_zener_kind, landau_zener_reason] = refusal_cells(row.landau_zener_refusal.as_ref());
    let [instanton_kind, instanton_reason] = refusal_cells(row.instanton_refusal.as_ref());
    let [kind, reason] = refusal_cells(row.refusal.as_ref());
    let cells: [String; THERMAL_COLUMNS.len()] = [
        row.temperature_k.to_string(),
        optional(row.weak_coupling_rate_per_s),
        optional(row.landau_zener_rate_per_s),
        optional(row.instanton_rate_per_s),
        row.instanton_status.to_string(),
        optional(row.instanton_path_energy_kcal_mol),
        weak_coupling_kind,
        weak_coupling_reason,
        landau_zener_kind,
        landau_zener_reason,
        instanton_kind,
        instanton_reason,
        kind,
        reason,
        row.warning.clone().unwrap_or_default(),
    ];
    cells.into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crossed_lines::airy;

    const REACTANT: [f64; 9] = [
        848.04, 853.84, 1121.78, 1122.13, 1229.91, 1238.5, 2676.06, 2683.03, 2685.26,
    ];
    const CROSSING: [f64; 8] = [
        670.56, 1063.90, 1093.35, 1301.17, 1429.34, 2071.39, 2855.30, 2966.86,
    ];

    /// The second crossing of the methoxy cation, the example in `examples/config`.
    fn methoxy(rotating: bool) -> StatisticalCrossing {
        let moments = [
            [12.150_54, 59.526_99, 59.530_90],
            [12.084_98, 56.731_15, 57.9621],
        ];
        StatisticalCrossing::new(&CrossingData {
            reduced_mass_amu: Some(4.202_821_3),
            slopes: Slopes::Lengths {
                mean: 0.081_903_265_91,
                difference: 0.165_756_391_7,
            },
            height_kcal_mol: 0.022_788 / KCAL_MOL,
            frequencies: [&REACTANT, &CROSSING],
            moments: moments.map(|own| rotating.then_some(own)),
            symmetry: [1, 1],
            isomers: [1, 1],
        })
        .unwrap()
    }

    const COUPLING: f64 = 45.7 * INVERSE_CM;

    /// The rates of two lines depend on the slopes in mass-weighted coordinates only, where the
    /// mass is 1. A gradient along the seam is in neither.
    #[test]
    fn the_mass_belongs_to_the_gradients() {
        let masses = [12.0, 1.0];
        let normal = [[0.03, -0.02, 0.0], [0.01, 0.0, 0.05]];
        // Orthogonal to the normal in mass-weighted coordinates.
        let along = [[0.02, 0.03, 0.0], [0.0, 0.7, 0.0]];
        let state = |slope: f64, seam: f64| -> [[f64; 3]; 2] {
            std::array::from_fn(|i| {
                std::array::from_fn(|k| slope * normal[i][k] + seam * along[i][k])
            })
        };
        let (reactant, product) = (state(0.7, 0.3), state(-0.4, 0.3));
        let coordinate = |mass| {
            let slopes = Slopes::Gradients {
                masses_amu: &masses,
                states: [&reactant, &product],
            };
            Coordinate::new(mass, &slopes).unwrap()
        };
        let found = coordinate(None);
        let square = 0.0013 / 12.0 + 0.0026;
        let close = |value: f64, expected: f64| {
            assert!((value / expected - 1.0).abs() < 1e-12, "{value} {expected}");
        };
        close(
            found.difference.powi(2) / found.mass_amu,
            1.1 * 1.1 * square,
        );
        close(found.mean.powi(2) / found.mass_amu, 0.7 * 0.4 * square);
        close(found.difference, 1.1 * 0.0039_f64.sqrt());
        assert!(found.warning().is_none());

        // The slope and the mass along the path have the same quotients.
        let along_path = 0.0013 / 144.0 + 0.0026;
        let mass = square / along_path;
        close(
            (1.1 * square).powi(2) / along_path / mass,
            1.1 * 1.1 * square,
        );
        assert!(mass < found.mass_amu);
        assert!(coordinate(Some(1.005 * found.mass_amu)).warning().is_none());
        let warning = coordinate(Some(1.02)).warning().unwrap();
        assert!(warning.contains("1.02 amu"), "{warning}");
        let matching = format!("{:.4} amu", found.mass_amu);
        assert!(warning.contains(&matching), "{warning}");
    }

    /// `k(T)` is the average of `k(E)` with the density of the reactant. The rows are sums over
    /// counted states, and the averages come from the partition functions.
    #[test]
    fn the_average_of_the_rows_is_the_thermal_rate() {
        let model = methoxy(true);
        let temperature = 600.0;
        let beta = 1.0 / (KB_HARTREE * temperature);
        let width = 50.0 * INVERSE_CM;
        let mut sums = [0.0; 3];
        for j in 0..320 {
            let energy = (j as f64 + 0.5) * width;
            // About 10 cm^-1 each.
            let intervals = 5 * j + 50;
            let counted = model
                .counted(Rotation::Whole, energy, COUPLING, intervals)
                .unwrap();
            let weight = (-beta * energy).exp();
            for (sum, own) in sums.iter_mut().zip(&counted.sums) {
                *sum += weight * own.as_ref().ok().unwrap();
            }
            sums[2] += weight * counted.density.log.exp();
        }
        let row = model.thermal_row(temperature, COUPLING);
        let per_second = 2.0 * std::f64::consts::PI * AU_TIME_S;
        for (sum, expected) in [
            (sums[0], row.weak_coupling_rate_per_s),
            (sums[1], row.landau_zener_rate_per_s),
        ] {
            let ratio = sum / sums[2] / per_second / expected.unwrap();
            assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
        }
    }

    /// Heavy atoms on shallow slopes, with one state at the crossing point.
    fn shallow() -> StatisticalCrossing {
        StatisticalCrossing::new(&CrossingData {
            reduced_mass_amu: Some(56.0),
            slopes: Slopes::Lengths {
                mean: 0.002,
                difference: 0.05,
            },
            height_kcal_mol: 5.0,
            frequencies: [&[300.0], &[]],
            moments: [None, None],
            symmetry: [1, 1],
            isomers: [1, 1],
        })
        .unwrap()
    }

    /// Against `mpmath.airyai` in 40 digits, at 250 to 1800 energy units above the crossing.
    #[test]
    fn far_above_the_crossing_the_golden_rule_swings_around_landau_and_zener() {
        let model = shallow();
        let coupling = INVERSE_CM;
        let probabilities = |energy: f64| {
            let row = model.energy_row(energy, None, coupling);
            [
                row.weak_coupling_cumulative_probability.unwrap(),
                row.landau_zener_cumulative_probability.unwrap(),
            ]
        };
        for (energy, expected) in [
            (10.0, 1.450_129_294e-5),
            (15.0, 5.345_850_924e-6),
            (25.0, 1.188_398_853e-5),
            (40.0, 9.232_110_211e-6),
        ] {
            let [golden, landau_zener] = probabilities(energy);
            assert!(
                (golden / expected - 1.0).abs() < 1e-8,
                "{energy}: {golden:e}"
            );
            assert!(golden < 2.0 * landau_zener, "{energy}: {golden:e}");
        }
        // The 7000th zero of the Airy function, and a quarter of a period of it further on.
        let zero = 1_028.527_182_637_553_3_f64;
        let energy = |above: f64| (model.level + above * model.lines.energy_unit()) / KCAL_MOL;
        let quarter = 0.5 * std::f64::consts::PI / zero.sqrt();
        let [low, high] = [zero, zero + quarter].map(|above| {
            let [golden, landau_zener] = probabilities(energy(above));
            golden / landau_zener
        });
        assert!(low < 1e-12, "{low:e}");
        assert!((high - 2.0).abs() < 1e-3, "{high}");
        // Ten periods.
        let points = 400;
        let ratios: Vec<f64> = (0..points)
            .map(|j| {
                let above = zero + 20.0 * quarter * (j as f64 + 0.5) / points as f64;
                let [golden, landau_zener] = probabilities(energy(above));
                golden / landau_zener
            })
            .collect();
        let mean = exact_sum_f64(&ratios) / points as f64;
        assert!((mean - 1.0).abs() < 1e-2, "{mean}");
    }

    /// The probability of Landau and Zener holds at any coupling and stays.
    #[test]
    fn a_golden_rule_probability_above_one_is_refused() {
        let model = shallow();
        let strong = 2000.0 * INVERSE_CM;
        let row = model.energy_row(25.0, None, strong);
        assert!(row.weak_coupling_rate_per_s.is_none());
        assert!(row.weak_coupling_cumulative_probability.is_none());
        assert!(row.instanton_rate_per_s.is_none() && row.refusal.is_none());
        let landau_zener = row.landau_zener_cumulative_probability.unwrap();
        assert!(landau_zener > 0.5 && landau_zener <= 1.0, "{landau_zener}");
        let refusal = row.instanton_refusal.unwrap();
        assert_eq!(refusal.kind, "strong-coupling");
        assert_eq!(row.weak_coupling_refusal.unwrap().reason, refusal.reason);
        assert!(refusal.reason.contains("above 1"), "{}", refusal.reason);

        let model = methoxy(true);
        assert!(model
            .thermal_row(1500.0, COUPLING)
            .weak_coupling_rate_per_s
            .is_some());
        let row = model.thermal_row(1500.0, 40.0 * COUPLING);
        assert!(row.weak_coupling_rate_per_s.is_none() && row.instanton_rate_per_s.is_none());
        assert!(row.landau_zener_rate_per_s.unwrap() > 0.0 && row.refusal.is_none());
        assert_eq!(row.instanton_refusal.unwrap().kind, "strong-coupling");
        assert_eq!(row.weak_coupling_refusal.unwrap().kind, "strong-coupling");
    }

    /// Slopes so shallow that rounding hides the phase of the golden rule high above the crossing.
    #[test]
    fn a_row_without_a_weak_coupling_rate_keeps_that_of_landau_and_zener() {
        let model = StatisticalCrossing::new(&CrossingData {
            reduced_mass_amu: Some(56.0),
            slopes: Slopes::Lengths {
                mean: 1e-7,
                difference: 0.05,
            },
            height_kcal_mol: 5.0,
            frequencies: [&[150.0], &[]],
            moments: [None, None],
            symmetry: [1, 1],
            isomers: [1, 1],
        })
        .unwrap();
        let row = model.energy_row(25.0, None, INVERSE_CM);
        assert!(row.weak_coupling_rate_per_s.is_none() && row.refusal.is_none());
        assert!(row.landau_zener_rate_per_s.unwrap() > 0.0);
        assert!(row.landau_zener_refusal.is_none());
        let refused = row.weak_coupling_refusal.as_ref().unwrap();
        assert!(refused.reason.contains("phase"), "{}", refused.reason);
        let cells = energy_cells(&row);
        let cell = |name: &str| {
            let place = ENERGY_COLUMNS.iter().position(|column| *column == name);
            cells[place.unwrap()].as_str()
        };
        assert_eq!(cell("weak_coupling_rate_per_s"), "");
        assert_ne!(cell("landau_zener_rate_per_s"), "");
        assert_eq!(cell("weak_coupling_refusal_reason"), refused.reason);
        assert_eq!(cell("refusal_reason"), "");
        let row = model.thermal_row(295.0, INVERSE_CM);
        assert!(row.weak_coupling_refusal.is_some() && row.refusal.is_none());
        assert!(row.landau_zener_rate_per_s.unwrap() > 0.0);
    }

    /// Either value can be the one that is missing. No input is known where only that of Landau
    /// and Zener is.
    #[test]
    fn one_missing_value_does_not_refuse_the_row() {
        let missing = |reason: &str| Err(NoResult::new("no-rate", reason));
        let reasons = |found: Result<&OfPassages, &NoResult>| {
            let (row, [weak_coupling, landau_zener]) = refusals(found);
            [row, weak_coupling, landau_zener].map(|own| own.map(|own| own.reason))
        };
        let named = |name: &str| Some(name.to_string());
        assert_eq!(reasons(Ok(&[Ok(1.0), Ok(2.0)])), [None, None, None]);
        assert_eq!(
            reasons(Ok(&[Ok(1.0), missing("second")])),
            [None, None, named("second")]
        );
        assert_eq!(
            reasons(Ok(&[missing("first"), Ok(2.0)])),
            [None, named("first"), None]
        );
        assert_eq!(
            reasons(Ok(&[missing("first"), missing("second")])),
            [named("first"), None, None]
        );
        let whole = NoResult::new("no-rate", "whole");
        assert_eq!(reasons(Err(&whole)), [named("whole"), None, None]);
    }

    /// The path of the lines is a good one where the energy is close to the crossing.
    #[test]
    fn the_instanton_of_the_lines_follows_the_counted_states() {
        let model = methoxy(true);
        for (energy, largest) in [(10.0, 0.05), (14.0, 0.05), (20.0, 0.05)] {
            let row = model.energy_row(energy, None, COUPLING);
            assert_eq!(
                (row.instanton_status, &row.warning),
                ("ok", &None),
                "{row:?}"
            );
            let ratio = row.instanton_rate_per_s.unwrap() / row.weak_coupling_rate_per_s.unwrap();
            assert!((ratio - 1.0).abs() < largest, "{energy}: {ratio}");
        }
        let far = model.energy_row(4.0, None, COUPLING);
        assert_eq!(far.instanton_status, "approximate");
        let ratio = far.instanton_rate_per_s.unwrap() / far.weak_coupling_rate_per_s.unwrap();
        let warning = far.warning.as_ref().unwrap();
        assert!(
            warning.contains(&format!("is {ratio:.2} times the exact")),
            "{warning}"
        );
        let cells = energy_cells(&far);
        assert_eq!(ENERGY_COLUMNS.last(), Some(&"warning"));
        assert_eq!(cells.last(), Some(warning));
        let cold = model.energy_row(1.0, None, COUPLING);
        assert_eq!(cold.instanton_refusal.unwrap().kind, "below-lowest-level");
        assert!(cold.weak_coupling_rate_per_s.unwrap() > 0.0 && cold.refusal.is_none());
    }

    /// Both rates are proportional to the square of a weak coupling.
    #[test]
    fn a_weak_coupling_has_an_average() {
        let model = methoxy(true);
        let rates = |coupling: f64| {
            let row = model.thermal_row(295.0, coupling * INVERSE_CM);
            let square = coupling * coupling;
            [row.weak_coupling_rate_per_s, row.landau_zener_rate_per_s]
                .map(|rate| rate.expect("an average") / square)
        };
        let expected = rates(5.0);
        for coupling in [1.0, 0.1, 1e-3] {
            for (rate, expected) in rates(coupling).into_iter().zip(expected) {
                assert!(
                    (rate / expected - 1.0).abs() < 1e-3,
                    "{coupling}: {rate:e} {expected:e}"
                );
            }
        }
    }

    /// Rate over `Delta^2` of a harmonic oscillator with mass, frequency and `hbar` of one that
    /// crosses a falling line of slope `-slope` at `place`, from the golden rule for its levels.
    fn exact_rate_of_a_well(place: f64, slope: f64, temperature: f64) -> f64 {
        let step = 0.01;
        let grid: Vec<f64> = (-1000..1000).map(|i| f64::from(i) * step).collect();
        let start = std::f64::consts::PI.powf(-0.25);
        let mut now: Vec<f64> = grid.iter().map(|x| start * (-0.5 * x * x).exp()).collect();
        let mut before = vec![0.0; grid.len()];
        let scale = (2.0 * slope).cbrt();
        let [mut sum, mut partition] = [0.0; 2];
        for n in 0..30 {
            let level = f64::from(n);
            let above = level + 0.5 - 0.5 * place * place;
            let overlap: f64 = grid
                .iter()
                .zip(&now)
                .map(|(x, own)| {
                    let line = airy(-scale * (x - place + above / slope)).unwrap();
                    own * line.value * line.log_scale.exp()
                })
                .sum();
            // The factor makes the states of the line orthogonal in the energy.
            let overlap = overlap * step * 2.0_f64.cbrt() * slope.powf(-1.0 / 6.0);
            let weight = (-level / temperature).exp();
            sum += weight * 2.0 * std::f64::consts::PI * overlap * overlap;
            partition += weight;
            let [up, down] = [2.0 / (level + 1.0), level / (level + 1.0)].map(f64::sqrt);
            let next = grid.iter().zip(now.iter().zip(&before));
            let next = next
                .map(|(x, (own, last))| up * x * own - down * last)
                .collect();
            before = std::mem::replace(&mut now, next);
        }
        sum / partition
    }

    /// Close to its lowest level a well has the rate of the energies from the bottom.
    #[test]
    fn a_crossing_near_the_lowest_level_has_a_warning_with_the_missing_factor() {
        let wavenumber = 1000.0;
        let quantum = wavenumber * INVERSE_CM;
        let coupling = 1e-3 * quantum;
        let force = quantum * (AMU_TO_AU * quantum).sqrt();
        for (place, slope, temperature) in [(1.0, 2.0, 1.2), (1.0, 6.0, 0.6), (1.2, 2.0, 0.6)] {
            let model = StatisticalCrossing::new(&CrossingData {
                reduced_mass_amu: Some(1.0),
                slopes: Slopes::Lengths {
                    mean: f64::sqrt(place * slope) * force,
                    difference: (place + slope) * force,
                },
                height_kcal_mol: 0.5 * place * place * quantum / KCAL_MOL,
                frequencies: [&[wavenumber], &[]],
                moments: [None, None],
                symmetry: [1, 1],
                isomers: [1, 1],
            })
            .unwrap();
            assert!((model.summary().reactant_quantum_cm1 / wavenumber - 1.0).abs() < 1e-12);
            let row = model.thermal_row(temperature * quantum / KB_HARTREE, coupling);
            let exact =
                exact_rate_of_a_well(place, slope, temperature) * 1e-6 * quantum / AU_TIME_S;
            let cut = row.weak_coupling_rate_per_s.unwrap() / exact;
            assert!((0.6..0.85).contains(&cut), "{cut}");
            let warning = row.warning.unwrap();
            let words: Vec<&str> = warning.split(' ').collect();
            let times = words.iter().position(|word| *word == "times").unwrap();
            let more: f64 = words[times - 1].parse().unwrap();
            assert!((cut * more - 1.0).abs() < 0.08, "{cut} {warning}");
            let instanton = row.instanton_rate_per_s.unwrap() / exact;
            assert!((instanton - 1.0).abs() < 0.2, "{instanton}");
            assert!(!warning.contains("exact"), "{warning}");
        }
    }

    /// The rate of a cold reactant is that of its lowest level, and an integral over the energy
    /// falls with the temperature. The average is refused before it leaves the exact one by more
    /// than a factor of three.
    #[test]
    fn a_cold_reactant_has_no_average_over_a_continuous_energy() {
        let quantum = 1000.0 * INVERSE_CM;
        let force = quantum * (AMU_TO_AU * quantum).sqrt();
        for (place, slope) in [(1.0, 2.0), (1.5, 2.0), (2.0, 2.0), (3.0, 3.0), (3.0, 6.0)] {
            let model = StatisticalCrossing::new(&CrossingData {
                reduced_mass_amu: Some(1.0),
                slopes: Slopes::Lengths {
                    mean: f64::sqrt(place * slope) * force,
                    difference: (place + slope) * force,
                },
                height_kcal_mol: 0.5 * place * place * quantum / KCAL_MOL,
                frequencies: [&[1000.0], &[]],
                moments: [None, None],
                symmetry: [1, 1],
                isomers: [1, 1],
            })
            .unwrap();
            let mut refused = Vec::new();
            for temperature in [1e-3, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0] {
                let row = model.thermal_row(temperature * quantum / KB_HARTREE, 1e-3 * quantum);
                if let Some(rate) = row.weak_coupling_rate_per_s {
                    let exact = exact_rate_of_a_well(place, slope, temperature) * 1e-6 * quantum
                        / AU_TIME_S;
                    let ratio = rate / exact;
                    assert!(
                        (0.33..3.0).contains(&ratio),
                        "{place} {temperature}: {ratio}"
                    );
                } else {
                    let refusal = row.refusal.unwrap();
                    assert_eq!(refusal.kind, "no-rate");
                    assert!(refusal.reason.contains("too low"), "{}", refusal.reason);
                    assert!(row.landau_zener_rate_per_s.is_none());
                    refused.push(temperature);
                }
            }
            assert!(
                refused.contains(&0.1) && !refused.contains(&0.5),
                "{refused:?}"
            );
        }
    }

    /// At a high temperature the lines have the classical flux.
    #[test]
    fn a_hot_instanton_is_the_average_of_the_lines() {
        let row = methoxy(false).thermal_row(2000.0, COUPLING);
        let ratio = row.instanton_rate_per_s.unwrap() / row.weak_coupling_rate_per_s.unwrap();
        assert!((ratio - 1.0).abs() < 5e-3, "{ratio}");
        assert_eq!(
            methoxy(false).thermal_row(295.0, COUPLING).instanton_status,
            "refused"
        );
    }

    /// Without the angular momentum there is only the energy of the vibrations.
    #[test]
    fn no_angular_momentum_is_no_rotation() {
        let still = methoxy(false).energy_row(15.0, None, COUPLING);
        let row = methoxy(true).energy_row(15.0, Some(0), COUPLING);
        for (a, b) in [
            (still.weak_coupling_rate_per_s, row.weak_coupling_rate_per_s),
            (still.landau_zener_rate_per_s, row.landau_zener_rate_per_s),
            (still.instanton_rate_per_s, row.instanton_rate_per_s),
        ] {
            assert!((a.unwrap() / b.unwrap() - 1.0).abs() < 1e-9);
        }
        let turning = methoxy(true).energy_row(15.0, Some(20), COUPLING);
        assert!(turning.weak_coupling_rate_per_s.unwrap() < row.weak_coupling_rate_per_s.unwrap());
        let refused = methoxy(true).energy_row(0.5, Some(40), COUPLING);
        assert_eq!(refused.refusal.unwrap().kind, "no-rate");
    }
}
