//! The rotation of a species in a rate constant, over that of a rigid classical
//! body.
//!
//! A linear species has the sum over its levels `B J (J + 1)`. Two equal hydrogen
//! nuclei allow the even and the odd levels with different weights, and how much
//! of the gas has which is a property of the gas: [`NuclearSpin`]. The sum is
//! scaled so that it goes to the classical `2I/β` in the heat. The symmetry number
//! then stays where it was, in the symmetry factor.
//!
//! A bent species has the first quantum correction of the classical partition
//! function,
//! `β/12 (2A + 2B + 2C − BC/A − CA/B − AB/C)`, which is `βB/3` for a linear one.
//! For water it is within 0.0003 of the sum over the levels at 200 K, and within
//! 0.0025 at 60 K.

use rgsafemath_core::{exact_sum_f64, exp_certified, ln_certified};
use serde::{Deserialize, Serialize};

use crate::spectral;
use crate::{SiError, AMU};

/// Part of a sum over levels at which its terms end.
const LAST_TERM: f64 = 1.0e-18;
/// Largest relative distance of a mass from that of an isotope. A mass of 1 is 0.008
/// from that of protium.
const SAME_ISOTOPE: f64 = 0.02;

/// How the rotation of the reactants and of the saddle is counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RotationModel {
    #[default]
    Quantum,
    Classical,
}

/// The gas of H₂, D₂ or T₂.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NuclearSpin {
    /// Ortho and para in the ratio of the hot gas, at every temperature.
    #[default]
    Normal,
    /// The ratio of thermal equilibrium, as over a catalyst.
    Equilibrium,
    Para,
    Ortho,
}

/// How a report names the counting of the rotation of one species.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RotationCount {
    QuantumLevels,
    FirstQuantumCorrection,
    Classical,
}

/// Two equal nuclei of hydrogen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct EqualPair {
    pub isotope: &'static str,
    /// Share of the states of the nuclear spins that belong to even `J`.
    even: f64,
}

impl EqualPair {
    /// `None` for any other species.
    pub(super) fn of(symbols: &[&str], masses: &[f64]) -> Option<Self> {
        let ([one, other], 2) = (symbols, masses.len()) else {
            return None;
        };
        if ![one, other]
            .iter()
            .all(|symbol| matches!(**symbol, "H" | "D" | "T"))
        {
            return None;
        }
        // Spin 1/2, 1 and 1/2.
        [
            ("H2", 1.007_825, 0.25),
            ("D2", 2.014_102, 2.0 / 3.0),
            ("T2", 3.016_049, 0.25),
        ]
        .into_iter()
        .find(|(_, mass, _)| {
            (masses.iter()).all(|own| (own / (mass * AMU) - 1.0).abs() < SAME_ISOTOPE)
        })
        .map(|(isotope, _, even)| Self { isotope, even })
    }

    /// Weights of the even and of the odd levels.
    fn weights(&self) -> [f64; 2] {
        [self.even, 1.0 - self.even]
    }

    /// Ortho is the kind with more states of the nuclear spins.
    fn ortho_is_odd(&self) -> bool {
        self.even < 0.5
    }

    /// Ortho over para in the hot gas.
    pub(super) fn ratio(&self) -> &'static str {
        if self.ortho_is_odd() {
            "3 to 1"
        } else {
            "2 to 1"
        }
    }
}

/// The rotation of one species.
#[derive(Clone, Debug)]
pub(super) struct SpeciesRotor {
    kind: Kind,
}

#[derive(Clone, Debug)]
enum Kind {
    Atom,
    Classical,
    /// Rotational constant in hartree.
    Levels(f64),
    Pair(f64, EqualPair, NuclearSpin),
    /// First quantum correction over `β`.
    Bent(f64),
}

impl SpeciesRotor {
    pub(super) fn classical() -> Self {
        Self {
            kind: Kind::Classical,
        }
    }

    pub(super) fn new(
        x: &[f64],
        masses: &[f64],
        linear: bool,
        gas: Option<(EqualPair, NuclearSpin)>,
        model: RotationModel,
    ) -> Result<Self, SiError> {
        let kind = if x.len() == 3 {
            Kind::Atom
        } else if model == RotationModel::Classical {
            Kind::Classical
        } else {
            let moments = spectral::principal_inertia(x, masses)?.moments;
            match (linear, gas) {
                (true, Some((pair, spin))) => Kind::Pair(constant(&moments), pair, spin),
                (true, None) => Kind::Levels(constant(&moments)),
                (false, _) => Kind::Bent(slope(&moments)),
            }
        };
        match kind {
            Kind::Levels(b) | Kind::Pair(b, ..) if !(b.is_finite() && b > 0.0) => {
                Err(SiError::runtime("a moment of inertia is not positive"))
            }
            Kind::Bent(slope) if !slope.is_finite() => {
                Err(SiError::runtime("a moment of inertia is not positive"))
            }
            kind => Ok(Self { kind }),
        }
    }

    /// `ln` of the partition function over the classical one.
    pub(super) fn ln_over_classical(&self, beta: f64) -> f64 {
        match self.kind {
            Kind::Atom | Kind::Classical => 0.0,
            Kind::Levels(b) => ln_levels(beta * b, 0, 1) + ln_certified(beta * b),
            Kind::Pair(b, pair, spin) => {
                let y = beta * b;
                let [even, odd] = [0, 1].map(|first| ln_levels(y, first, 2));
                let [of_even, of_odd] = pair.weights().map(ln_certified);
                let mixed = match spin {
                    // Neither kind turns into the other, so their rates are averaged
                    // and with them the inverse sums.
                    NuclearSpin::Normal => -ln_add(of_even - even, of_odd - odd),
                    NuclearSpin::Equilibrium => ln_add(of_even + even, of_odd + odd),
                    NuclearSpin::Para if pair.ortho_is_odd() => even,
                    NuclearSpin::Ortho if !pair.ortho_is_odd() => even,
                    NuclearSpin::Para | NuclearSpin::Ortho => odd,
                };
                // Half of the levels are even.
                mixed + ln_certified(2.0 * y)
            }
            Kind::Bent(slope) => beta * slope,
        }
    }

    /// The first order of [`Self::ln_over_classical`] in `β`. Every `J` counts here,
    /// because the even and the odd levels alone have no such order.
    pub(super) fn first_order(&self, beta: f64) -> f64 {
        match self.kind {
            Kind::Atom | Kind::Classical => 0.0,
            Kind::Levels(b) | Kind::Pair(b, ..) => beta * b / 3.0,
            Kind::Bent(slope) => beta * slope,
        }
    }

    /// About how much `ln` of the partition function changes with `ln B`, beyond the
    /// classical 1.
    pub(super) fn steeper(&self, beta: f64) -> f64 {
        match self.kind {
            Kind::Atom | Kind::Classical => 0.0,
            // The lowest odd level is at 2 B.
            Kind::Levels(b) | Kind::Pair(b, ..) => 2.0 * beta * b,
            Kind::Bent(slope) => (beta * slope).abs(),
        }
    }

    /// The lowest level with an odd `J` in hartree, and the share of the rate from the
    /// odd levels. `None` where the gas has none, and for a species in which odd and
    /// even levels are not separate.
    pub(super) fn odd_part(&self, beta: f64) -> Option<(f64, f64)> {
        let Kind::Pair(b, pair, spin) = self.kind else {
            return None;
        };
        let [of_even, of_odd] = pair.weights();
        let share = match spin {
            NuclearSpin::Normal => {
                let [even, odd] = [0, 1].map(|first| ln_levels(beta * b, first, 2));
                1.0 / (1.0 + of_even / of_odd * exp_certified(odd - even))
            }
            NuclearSpin::Equilibrium => of_odd,
            NuclearSpin::Para if pair.ortho_is_odd() => return None,
            NuclearSpin::Ortho if !pair.ortho_is_odd() => return None,
            NuclearSpin::Para | NuclearSpin::Ortho => 1.0,
        };
        Some((2.0 * b, share))
    }

    pub(super) fn count(&self) -> Option<RotationCount> {
        match self.kind {
            Kind::Atom => None,
            Kind::Classical => Some(RotationCount::Classical),
            Kind::Levels(_) | Kind::Pair(..) => Some(RotationCount::QuantumLevels),
            Kind::Bent(_) => Some(RotationCount::FirstQuantumCorrection),
        }
    }

    pub(super) fn gas(&self) -> Option<(EqualPair, NuclearSpin)> {
        match self.kind {
            Kind::Pair(_, pair, spin) => Some((pair, spin)),
            _ => None,
        }
    }
}

/// Rotational constant of a linear species.
fn constant(moments: &[f64]) -> f64 {
    0.5 / moments.iter().copied().fold(0.0, f64::max)
}

/// The first quantum correction of a bent species over `β`.
fn slope(moments: &[f64]) -> f64 {
    let [a, b, c] = [0, 1, 2].map(|axis| 0.5 / moments[axis]);
    exact_sum_f64(&[
        2.0 * a,
        2.0 * b,
        2.0 * c,
        -b * c / a,
        -c * a / b,
        -a * b / c,
    ]) / 12.0
}

/// `ln Σ (2J + 1) e^{−y J (J + 1)}` over `J = first, first + step, …`.
fn ln_levels(y: f64, first: u32, step: u32) -> f64 {
    let lowest = f64::from(first * (first + 1));
    let mut terms = Vec::new();
    let mut sum = 0.0;
    for j in (first..).step_by(step as usize) {
        let j = f64::from(j);
        let term = (2.0 * j + 1.0) * exp_certified(-y * (j * (j + 1.0) - lowest));
        terms.push(term);
        sum += term;
        // The terms fall from `(2J + 1)² y = 2` on.
        if (2.0 * j + 1.0).powi(2) * y > 2.0 && term < LAST_TERM * sum {
            break;
        }
    }
    ln_certified(exact_sum_f64(&terms)) - y * lowest
}

/// `ln(e^a + e^b)`.
fn ln_add(a: f64, b: f64) -> f64 {
    let (more, less) = if a > b { (a, b) } else { (b, a) };
    more + exp_certified(less - more).ln_1p()
}

#[cfg(test)]
mod tests;
