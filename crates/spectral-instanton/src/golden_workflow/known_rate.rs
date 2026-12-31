//! Golden-rule rates of diabatic states that are better than the instanton.
//!
//! Steepest descent fails where the states cross less than about one quantum above the bottom of the
//! well. For some states the rate is known without it, and then it is the rate of the row. The rate
//! from the levels of coupled coordinates is in `coupled_levels`.

use rgsafemath_core::ln_certified;

use super::bound_to_bound::LevelAverage;
use super::diabatic::Diabatic;
use super::outgoing_waves::{OtherWell, Waves};

/// Factor that the rate of the first pass can be away from an average over the levels, besides the
/// spread of its widths: up to 1.10 on the rows whose first pass is known. An instanton that is nearer
/// to the average is kept, because it is often the better one of the two.
const FROM_THE_AVERAGE: f64 = 1.1;

/// Least error of the exact rate. Its two runs can agree by chance, and the other programs that it was
/// compared with are no closer than 3e-7 themselves.
const LEAST_ERROR: f64 = 1e-6;

/// A rate that needs no steepest descent.
pub(super) struct KnownRate {
    pub source: &'static str,
    /// `ln k`, in atomic units until it is in a row.
    pub ln_rate: f64,
    /// Estimated distance to the exact `ln k`.
    pub error: f64,
    /// The product may have a barrier, and the row may have no instanton.
    pub is_exact: bool,
}

impl Diabatic {
    /// These states without the coordinates that take no part, when one coordinate is left.
    fn in_one_coordinate(&self) -> Option<Self> {
        let own = self.without_spectators().ok()??;
        (own.masses.len() == 1).then_some(own)
    }

    /// Whether the outgoing waves can give the rate, when all coordinates differ between the states:
    /// two or three of them, all wells of the reactant and no closed form.
    pub(super) fn can_have_waves(&self) -> bool {
        matches!(self.masses.len(), 2 | 3) && self.has_all_wells() && !self.is_harmonic()
    }

    pub(super) fn waves(&self) -> Waves<'_> {
        let [reactant, product] = &self.states;
        let energy = |well: &usize| reactant.energy(self.minimum(*well));
        let wells = 0..self.frequencies.len();
        let first = wells.clone().min_by(|a, b| energy(a).total_cmp(&energy(b)));
        let first = first.unwrap_or(0);
        let others = wells.filter(|well| *well != first).map(|well| {
            let zero_point = 0.5 * self.frequencies[well].iter().sum::<f64>();
            OtherWell::new(
                [first, well].map(|well| self.minimum(well)),
                &self.masses,
                energy(&well) - energy(&first) + zero_point,
            )
        });
        Waves {
            reactant,
            product,
            coupling: &self.coupling,
            masses: &self.masses,
            minimum: self.minimum(first),
            frequencies: &self.frequencies[first],
            others: others.collect(),
        }
    }

    /// The exact rate in the only coordinate that differs between the states.
    pub(super) fn exact_in_one_coordinate(&self, beta: f64) -> Option<KnownRate> {
        let rate = self.in_one_coordinate()?.exact(beta).ok()?;
        Some(KnownRate {
            source: "one-coordinate",
            ln_rate: rate.log_rate,
            error: rate.error + LEAST_ERROR,
            is_exact: true,
        })
    }

    /// The rate of the first pass of quadratic states.
    pub(super) fn of_quadratic_states(&self, beta: f64) -> Option<KnownRate> {
        let (log, error) = self.first_pass_of_quadratic_states(beta)?;
        let [_, log_partition] = self.log_partitions(beta).ok()?;
        Some(KnownRate {
            source: "quadratic-states",
            ln_rate: log - log_partition,
            error,
            is_exact: false,
        })
    }

    /// The average over the levels of a bound product, when the rate `ln_instanton` is outside its
    /// error. `levels` compares both for states in one coordinate.
    pub(super) fn averaged_over_levels(
        &self,
        levels: Option<&LevelAverage>,
        ln_instanton: f64,
        beta: f64,
    ) -> Option<KnownRate> {
        let of_one = match levels {
            Some(_) => None,
            None => Some(
                self.in_one_coordinate()?
                    .level_average(ln_instanton, beta)
                    .ok()?,
            ),
        };
        let (log_ratio, spread) = levels.or(of_one.as_ref())?.settled()?;
        let error = spread + ln_certified(FROM_THE_AVERAGE);
        (log_ratio.abs() > error).then_some(KnownRate {
            source: "levels",
            ln_rate: ln_instanton - log_ratio,
            error,
            is_exact: false,
        })
    }
}
