//! Whether the first levels of the reactant above a product that lets atoms go carry the rate.
//!
//! An instanton takes the levels of the reactant as if they were dense. Where the product opens
//! next to the lowest levels or above them, a few separate levels have the whole rate, and no path
//! knows where they are. For two atoms the rate over the levels is known, and in 132 rows the
//! instanton was wrong by more than a factor of 2 in 55. This check finds 54 of them.
//!
//! A product that holds the molecule is not checked here. Its levels come back in the correlation
//! function.

use super::*;

/// The product opens at most this many quanta below the minimum of the reactant.
const BELOW: f64 = 1.25;
/// The quantum is above this many `k_B T`. Below it the levels are dense enough.
const COLD: f64 = 4.0;
/// Steps of a molecule that moves on the product, and the phase of its fastest vibration in one.
const MOST_STEPS: usize = 400;
const STEP: f64 = 0.3;

impl Molecule {
    /// What a row says when the levels next to the opening of the product carry its rate. Two
    /// atoms have the rate over their levels instead, but not through a bridge.
    pub(super) fn next_to_the_opening(&self, beta: f64, cost: &mut Cost) -> Option<String> {
        let engines = self.engines.as_ref()?;
        let masses = coordinate_masses(&self.masses_amu);
        let quantum = self.quantum_of_the_hop(&masses)?;
        if beta * quantum < COLD {
            return None;
        }
        let lowest = -BELOW * quantum;
        let fastest = self.frequencies.iter().copied().fold(quantum, f64::max);
        let opening = if self.modes() == 1 {
            self.product_limit()?.energy
        } else {
            engines.product_opening(&self.crossing, &masses, [lowest, fastest], cost)?
        };
        (opening > lowest && opening.is_finite()).then(|| {
            format!(
                "the product falls apart at an energy of {:.1} kcal/mol from the minimum of the \
                 reactant, and the vibration that leads to the crossing has a quantum of {:.0} \
                 cm^-1. A few separate levels of the reactant then carry the rate at this \
                 temperature, which an instanton does not have, and the rate can be wrong by any \
                 factor",
                opening / KCAL_MOL,
                quantum / INVERSE_CM,
            )
        })
    }

    /// Mean quantum of the vibrations between the minimum and the crossing point, each with its
    /// share of the harmonic energy there.
    fn quantum_of_the_hop(&self, masses: &[f64]) -> Option<f64> {
        let linear = molecule_is_linear(&self.minimum, masses).ok()?;
        let frame = Frame::new(&self.minimum, masses, if linear { 5 } else { 6 }).ok()?;
        let away = frame.left(&self.crossing)?;
        let d = away.len();
        let force: Vec<f64> = (self.reactant.hessian.chunks_exact(d))
            .map(|row| exact_dot_f64(row, &away))
            .collect();
        let pulled: Vec<f64> = force.iter().zip(masses).map(|(f, m)| f * f / m).collect();
        let square = exact_sum_f64(&pulled) / exact_dot_f64(&force, &away);
        (square > 0.0).then(|| square.sqrt())
    }
}

impl Engines {
    /// Energy at which the product takes the molecule apart from the crossing point, from the
    /// minimum of the reactant. `None` for a product that holds the molecule or whose engine fails
    /// before, and for one that has a well below `lowest`.
    fn product_opening(
        &self,
        crossing: &[f64],
        masses: &[f64],
        [lowest, fastest]: [f64; 2],
        cost: &mut Cost,
    ) -> Option<f64> {
        if self.product_falls_apart(crossing, masses, cost) {
            return Some(self.opening.get());
        }
        let linear = molecule_is_linear(crossing, masses).ok()?;
        let well = self.product_well(crossing, masses, linear, cost)?;
        if well.energy <= lowest {
            return None;
        }
        let move_on = || self.opening_behind_a_rim(crossing, masses, fastest, cost);
        *self.behind_the_rim.get_or_init(move_on)
    }

    /// A relaxation ends in the first well, also in one that is too shallow for a molecule with
    /// the energy of the crossing. This one starts there at rest and moves on the product.
    fn opening_behind_a_rim(
        &self,
        crossing: &[f64],
        masses: &[f64],
        fastest: f64,
        cost: &mut Cost,
    ) -> Option<f64> {
        let mut engine = self.states[1].borrow_mut();
        let step = STEP / fastest;
        let far = APART * longest_link(crossing);
        let mut place = crossing.to_vec();
        let mut speed = vec![0.0; place.len()];
        let mut slope = engine.one(&place).ok()?.1;
        for _ in 0..MOST_STEPS {
            for (((x, v), g), m) in place.iter_mut().zip(&mut speed).zip(&slope).zip(masses) {
                *v -= 0.5 * step * g / m;
                *x += step * *v;
            }
            let (energy, next) = engine.one(&place).ok()?;
            cost.gradients += 1;
            for ((v, g), m) in speed.iter_mut().zip(&next).zip(masses) {
                *v -= 0.5 * step * g / m;
            }
            if longest_link(&place) > far {
                return Some(energy - self.zero);
            }
            slope = next;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::EngineEval;

    /// A heavy atom with hydrogen and oxygen on it. The bond of hydrogen breaks in the product
    /// 0.02 hartree above the minimum of the reactant, behind a rim of this height. The other bond
    /// and the angle are the same in both states.
    fn breaking_bond(rim: f64) -> Molecule {
        let (rest, bond) = (1.83, 2.3);
        let along = move |r: f64, product: bool| -> [f64; 2] {
            let morse = |r: f64| {
                let part = (-1.2 * (r - rest)).exp();
                [0.17 * (1.0 - part).powi(2), 0.408 * part * (1.0 - part)]
            };
            if !product {
                return morse(r);
            }
            let falls = |r: f64| 0.012 * (-3.0 * (r - bond)).exp();
            let raised = |r: f64| rim * (-((r - 2.9) / 0.15).powi(2)).exp();
            [
                morse(bond)[0] + falls(r) - falls(bond) + raised(r) - raised(bond),
                -3.0 * falls(r) - 2.0 * (r - 2.9) / 0.0225 * raised(r),
            ]
        };
        let engine = |product: bool| {
            let surface: EngineEval = Box::new(move |x: &[f64]| {
                let arm = |atom: usize| [0, 1, 2].map(|k| x[3 * atom + k] - x[k]);
                let (a, b) = (arm(1), arm(2));
                let [ra, rb] = [a, b].map(|arm| blue_norm2(&arm));
                let cosine = exact_dot_f64(&a, &b) / (ra * rb);
                let [energy, slope] = along(ra, product);
                let (away, turned) = (rb - 2.4, cosine + 0.3);
                let mut gradient = vec![0.0; 9];
                for k in 0..3 {
                    let (ea, eb) = (a[k] / ra, b[k] / rb);
                    let bend = 0.15 * turned;
                    let pulls = [
                        slope * ea + bend * (eb - cosine * ea) / ra,
                        0.5 * away * eb + bend * (ea - cosine * eb) / rb,
                    ];
                    gradient[3 + k] = pulls[0];
                    gradient[6 + k] = pulls[1];
                    gradient[k] = -pulls[0] - pulls[1];
                }
                let energy = energy + 0.25 * away * away + 0.075 * turned * turned;
                Ok((energy, gradient))
            });
            RefCell::new(RgpotGate::new(surface))
        };
        let engines = [engine(false), engine(true)];
        let at = |r: f64| {
            let sine = (1.0_f64 - 0.09).sqrt();
            vec![0.0, 0.0, 0.0, r, 0.0, 0.0, -0.3 * 2.4, sine * 2.4, 0.0]
        };
        let elements = || ["Xe", "H", "O"].map(str::to_string).to_vec();
        let state = |i: usize, r: f64| State::of_engine(&engines[i], &at(r)).unwrap();
        let minimum = (elements(), at(rest), state(0, rest));
        let crossing = (elements(), at(bond), [state(0, bond), state(1, bond)]);
        let engines = Engines::new(engines, 0.0, 0);
        let masses = [1000.0, 1.007_825_03, 15.994_914_62];
        Molecule::new(&masses, minimum, crossing, Some(engines)).unwrap()
    }

    #[test]
    fn a_bond_that_breaks_uphill_is_no_instanton_in_the_cold() {
        for rim in [0.0, 0.006] {
            let molecule = breaking_bond(rim);
            let coupling = 10.0 * INVERSE_CM;
            let row = molecule.thermal_row(300.0, coupling);
            assert_eq!(row.status, "approximate", "{rim}: {row:?}");
            assert!(row.ln_rate.is_some() && row.ln_rate_error.is_none());
            let warning = row.warning.unwrap();
            assert!(warning.contains("falls apart at an energy"), "{warning}");
            // The product has a well before this rim, and the search for it ends there.
            let engines = molecule.engines.as_ref().unwrap();
            assert_eq!(engines.behind_the_rim.get().is_some(), rim > 0.0);
            let hot = molecule.thermal_row(2_000.0, coupling).warning;
            assert!(!hot.unwrap_or_default().contains("falls apart at an energy"));
        }
    }
}
