//! A point of the reactant that is below its given minimum, on the way to the crossing point.
//!
//! A rate counts its energies and its partition function from the given minimum. When the
//! molecule goes to the crossing point from a deeper well, nearly all molecules are in that one,
//! and nothing in the path or in the vibrations of the given minimum shows it.

use rgsafemath_core::ln_certified;

use super::{
    longest_link, relax_minimum, Cost, Engines, ExternalMotion, GoldenRecord, Molecule, Rotation,
    APART, BOHR_TO_ANGSTROM, DOUBTFUL_FACTOR, KCAL_MOL,
};
use crate::rearrangements::distance;
use crate::{RgpotGate, SiError};

/// Largest change of a distance between two atoms, in bohr, up to which the way down has come to
/// the given minimum.
const ARRIVED: f64 = 0.2;

#[derive(Clone, Debug)]
pub(super) struct LowerWell {
    /// Energy below the given minimum, in hartree.
    pub depth: f64,
    /// The two atoms whose distance changes most from the given minimum, and this distance there
    /// and here, in bohr.
    pair: ([usize; 2], [f64; 2]),
    kind: Kind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Well,
    /// The molecule falls apart there.
    Parts,
    /// Only the quadratic surface at the crossing point has it.
    Quadratic,
}

/// See [`LowerWell::pair`].
fn largest_change(minimum: &[f64], x: &[f64]) -> ([usize; 2], [f64; 2]) {
    let atoms = minimum.len() / 3;
    let apart =
        |x: &[f64], [i, j]: [usize; 2]| distance(&x[3 * i..3 * i + 3], &x[3 * j..3 * j + 3]);
    let pairs = (0..atoms).flat_map(|i| (i + 1..atoms).map(move |j| [i, j]));
    pairs
        .map(|pair| (pair, [apart(minimum, pair), apart(x, pair)]))
        .max_by(|(_, a), (_, b)| (a[1] - a[0]).abs().total_cmp(&(b[1] - b[0]).abs()))
        .unwrap_or(([0, 0], [0.0; 2]))
}

impl LowerWell {
    /// `None` where the point `x` is not below the minimum.
    pub fn new(minimum: &[f64], x: &[f64], energy: f64) -> Option<Self> {
        (energy < 0.0).then(|| Self {
            depth: -energy,
            pair: largest_change(minimum, x),
            kind: Kind::Well,
        })
    }

    /// Whether the molecules in it count in a rate at `beta`.
    pub fn counts(&self, beta: f64) -> bool {
        beta * self.depth > ln_certified(DOUBTFUL_FACTOR)
    }

    pub fn warning(&self, elements: &[String], beta: f64) -> String {
        let ([i, j], [from, to]) = self.pair;
        let [from, to] = [from, to].map(|length| length * BOHR_TO_ANGSTROM);
        let place = format!(
            "{:.2} kcal/mol ({:.1} k_B T) below the given minimum, where the atoms {} {} and {} {} \
             are {to:.2} angstrom apart and not {from:.2}",
            self.depth / KCAL_MOL,
            beta * self.depth,
            elements[i],
            i + 1,
            elements[j],
            j + 1,
        );
        match self.kind {
            Kind::Well => format!(
                "the reactant has a lower well on the way to the crossing point, {place}. The \
                 rate counts from the given minimum, so its error is not known. Start from the \
                 minimum there"
            ),
            Kind::Parts => format!(
                "from the crossing point the reactant falls apart and not back to the given \
                 minimum. It gets to {place}. The rate counts from the given minimum, so its error \
                 is not known"
            ),
            Kind::Quadratic => format!(
                "the harmonic surface of the reactant at the crossing point has a lower well, \
                 {place}. The files do not show whether the reactant itself has it. The rate \
                 counts from the given minimum, so its error is not known"
            ),
        }
    }
}

impl Engines {
    /// The way down from the crossing point on the reactant. It ends early at the given minimum,
    /// and where the molecule falls apart its lowest point counts.
    fn way_down(
        &self,
        minimum: &[f64],
        crossing: &[f64],
        linear: bool,
    ) -> (Option<LowerWell>, u64) {
        let engine = &mut *self.states[0].borrow_mut();
        let before = engine.calls();
        let zero = self.zero;
        let mut lowest = (0.0, None);
        let mut kind = Kind::Well;
        // The minimizer takes an error for a step that is too long and tries shorter ones.
        let mut ended = false;
        let gate = RgpotGate::new(|x: &[f64]| {
            if ended {
                return Err(SiError::value("the way down has ended"));
            }
            let found = engine.one(x)?;
            let energy = found.0 - zero;
            if energy < lowest.0 {
                lowest = (energy, Some(x.to_vec()));
            }
            let (_, [from, to]) = largest_change(minimum, x);
            if longest_link(x) > APART * longest_link(crossing) {
                kind = Kind::Parts;
            }
            ended = kind == Kind::Parts || (to - from).abs() < ARRIVED;
            Ok(found)
        });
        // The error is the end from above, or one of the engine behind the lowest point.
        drop(relax_minimum(
            gate,
            crossing,
            ExternalMotion::Molecule { linear },
        ));
        let (energy, place) = lowest;
        let found = place.and_then(|x| LowerWell::new(minimum, &x, energy));
        let found = found.map(|well| LowerWell { kind, ..well });
        (found, engine.calls() - before)
    }
}

impl Molecule {
    /// The well below the given minimum that the reactant has on the way to the crossing point,
    /// where its molecules count at `beta`.
    pub(super) fn lower_well(&self, beta: f64, cost: &mut Cost) -> Option<&LowerWell> {
        let look = || match &self.engines {
            Some(engines) => {
                let linear = self.channels(Rotation::Without).ok()?[0].split.modes == 5;
                let (found, calls) = engines.way_down(&self.minimum, &self.crossing, linear);
                cost.gradients += calls as usize;
                found
            }
            None => self.quadratic_well(),
        };
        let found = self.lower.get_or_init(look).as_ref();
        found.filter(|well| well.counts(beta))
    }

    fn quadratic_well(&self) -> Option<LowerWell> {
        let channels = self.channels(Rotation::Without).ok()?;
        let wells = channels.iter().filter_map(|channel| {
            let (internal, energy) = channel.internal[0].bottom()?;
            let found = LowerWell::new(&self.minimum, &channel.geometry(&internal), energy)?;
            Some(LowerWell {
                kind: Kind::Quadratic,
                ..found
            })
        });
        wells.max_by(|a, b| a.depth.total_cmp(&b.depth))
    }
}

impl GoldenRecord {
    /// A rate that counts from a minimum above another well has no known error.
    pub(super) fn above_a_well(self, warning: String) -> Self {
        if self.rate_per_s.is_none() {
            return self;
        }
        Self {
            status: "approximate",
            ln_rate_error: None,
            target_met: self.target_met.map(|_| false),
            warning: super::joined(self.warning.into_iter().chain([warning])),
            ..self
        }
    }
}
