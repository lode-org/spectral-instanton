//! Whether the surface of the reactant has a feature that is narrower than its vibrations.
//!
//! A path sees the energy at one place at a time, and the vibrations of a rate are those at the
//! minimum. A bump or a dip inside the zero-point width moves the levels and the rate much less
//! than it moves both of these, so an instanton can be wrong by a factor of 6 without any other
//! sign. A Morse curve is not harmonic either, but it bends smoothly: a cubic and a quartic term
//! hold it within the zero-point width, and the instanton is right for it.

use super::*;

/// The energies along a vibration, in standard deviations of its lowest level.
const PLACES: [f64; 3] = [0.5, 1.0, 1.5];
/// Largest energy that the two terms can leave, in quanta. A Morse curve of a bond has 0.001.
const LARGEST_REST: f64 = 0.01;
/// Below this many `k_B T` a quantum matters less than the temperature.
const COLD: f64 = 4.0;
/// A vibration takes along those with a curvature above this many times its own.
const STIFFER: f64 = 4.0;

/// What a cubic and a quartic term leave of the energies along one vibration of the reactant.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rest {
    quantum: f64,
    energy: f64,
    /// Whether this is the bend of three atoms.
    is_bend: bool,
}

impl Rest {
    /// `energies` are those at both sides of the minimum at [`PLACES`], from the harmonic ones.
    fn new(quantum: f64, energies: [[f64; 2]; PLACES.len()]) -> Self {
        let part = |sign: f64, power: i32| {
            let powers = PLACES.map(|place| place.powi(power));
            let own = energies.map(|[back, forth]| 0.5 * (forth + sign * back));
            let factor = exact_dot_f64(&own, &powers) / exact_dot_f64(&powers, &powers);
            [0, 1, 2].map(|i| own[i] - factor * powers[i])
        };
        let (odd, even) = (part(-1.0, 3), part(1.0, 4));
        let left = odd.iter().zip(&even).map(|(o, e)| o.abs() + e.abs());
        Self {
            quantum,
            energy: left.fold(0.0, f64::max),
            is_bend: false,
        }
    }

    /// The energy over the quantum, or over a few `k_B T` when these are more.
    fn share(&self, beta: f64) -> f64 {
        self.energy / self.quantum.max(COLD / beta)
    }
}

impl Molecule {
    /// What a row says when the reactant has a feature that is narrower than a vibration there. The
    /// bends don't count when the rate has an integral over all their angles.
    pub(super) fn narrow_feature(
        &self,
        beta: f64,
        over_all_angles: bool,
        cost: &mut Cost,
    ) -> Option<String> {
        let engines = self.engines.as_ref()?;
        let look = || self.rests(engines, cost);
        let rests = match engines.narrow.get_or_init(look) {
            Ok(rests) => rests,
            Err(error) => {
                return Some(format!(
                    "whether the reactant has a feature that is narrower than its vibrations is \
                     not known: {error}"
                ))
            }
        };
        let largest = |a: &&Rest, b: &&Rest| a.share(beta).total_cmp(&b.share(beta));
        let counted = |rest: &&Rest| !(over_all_angles && rest.is_bend);
        let rest = rests.iter().filter(counted).max_by(largest)?;
        (rest.share(beta) > LARGEST_REST).then(|| {
            format!(
                "the energy of the reactant has a feature that is narrower than the vibration of \
                 {:.0} cm^-1: within its zero-point width {:.0} cm^-1 are left of a smooth curve. \
                 The levels feel this less than the instanton and the harmonic vibrations do, and \
                 by how much the rate is wrong is not known",
                rest.quantum / INVERSE_CM,
                rest.energy / INVERSE_CM,
            )
        })
    }

    /// The rests of all vibrations of the reactant, from one energy with gradients at each place,
    /// and a second one where a straight step is too far from the bottom of the valley.
    fn rests(&self, engines: &Engines, cost: &mut Cost) -> Result<Vec<Rest>, SiError> {
        let masses = coordinate_masses(&self.masses_amu);
        let at_minimum = |_: &[f64]| Ok(vec![self.reactant.clone()]);
        let vibrations = Vibrations::new(&self.minimum, &masses, &at_minimum)?;
        let modes = vibrations.modes();
        let mut engine = engines.states[0].borrow_mut();
        let mut rests = Vec::with_capacity(modes.len());
        let bends = vibrations.bends(self.number_of_bends(0));
        for ((quantum, direction), is_bend) in modes.iter().zip(bends) {
            let stiffer = || {
                modes
                    .iter()
                    .filter(|(w, _)| w * w > STIFFER * quantum * quantum)
            };
            let mut look = |settled: bool| -> Result<Rest, SiError> {
                let mut from_harmonic = |place: f64| -> Result<f64, SiError> {
                    let length = place / (2.0 * quantum).sqrt();
                    let change: Vec<f64> = direction.iter().map(|part| length * part).collect();
                    let mut x = vibrations.moved(&self.minimum, &change);
                    if settled {
                        // The engine still has this one.
                        let (_, slope) = engine.one(&x)?;
                        let pairs = slope.iter().zip(&masses);
                        let slope: Vec<f64> = pairs.map(|(g, m)| g / m.sqrt()).collect();
                        let mut back = vec![0.0; slope.len()];
                        for (frequency, mode) in stiffer() {
                            let length = exact_dot_f64(mode, &slope) / (frequency * frequency);
                            (back.iter_mut().zip(mode)).for_each(|(b, part)| *b -= length * part);
                        }
                        x = vibrations.moved(&x, &back);
                    }
                    cost.gradients += 1;
                    let (energy, _) = engine.one(&x)?;
                    Ok(energy - engines.zero - 0.25 * quantum * place * place)
                };
                let mut energies = [[0.0; 2]; PLACES.len()];
                for (sides, place) in energies.iter_mut().zip(PLACES) {
                    *sides = [from_harmonic(-place)?, from_harmonic(place)?];
                }
                Ok(Rest::new(*quantum, energies))
            };
            let straight = look(false)?;
            // A bend turns the atoms and does not stretch their bonds, as a straight step does.
            let stretches = straight.energy > LARGEST_REST * quantum && stiffer().next().is_some();
            let rest = if stretches { look(true)? } else { straight };
            rests.push(Rest { is_bend, ..rest });
        }
        Ok(rests)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::EngineEval;

    /// A heavy atom with hydrogen and oxygen on it, and a dip or a bump on the curve of hydrogen
    /// at 2 bohr, next to its minimum at 1.83 bohr. The other bond and the angle are the same in
    /// both states.
    fn bond_with(feature: f64) -> Molecule {
        let (rest, bond) = (1.83, 2.3);
        let along = move |r: f64, product: bool| -> [f64; 2] {
            let morse = |r: f64| {
                let part = (-1.2 * (r - rest)).exp();
                [0.1 * (1.0 - part).powi(2), 0.24 * part * (1.0 - part)]
            };
            let gauss = |r: f64| feature * (-((r - 2.0) / 0.08).powi(2)).exp();
            if product {
                let falls = 0.3 * (-1.5 * (r - bond)).exp();
                return [morse(bond)[0] + gauss(bond) + falls - 0.3, -1.5 * falls];
            }
            let [energy, slope] = morse(r);
            [
                energy + gauss(r),
                slope - 2.0 * (r - 2.0) / 0.0064 * gauss(r),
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
                    let bend = 0.02 * turned;
                    let pulls = [
                        slope * ea + bend * (eb - cosine * ea) / ra,
                        0.5 * away * eb + bend * (ea - cosine * eb) / rb,
                    ];
                    gradient[3 + k] = pulls[0];
                    gradient[6 + k] = pulls[1];
                    gradient[k] = -pulls[0] - pulls[1];
                }
                let energy = energy + 0.25 * away * away + 0.01 * turned * turned;
                Ok((energy, gradient))
            });
            RefCell::new(RgpotGate::new(surface))
        };
        let engines = [engine(false), engine(true)];
        let at = |r: f64| {
            let sine = (1.0_f64 - 0.09).sqrt();
            vec![0.0, 0.0, 0.0, r, 0.0, 0.0, -0.3 * 2.4, sine * 2.4, 0.0]
        };
        let lowest = (0..10_000).map(|i| 1.6 + 5e-5 * f64::from(i));
        let lowest = lowest
            .min_by(|a, b| along(*a, false)[0].total_cmp(&along(*b, false)[0]))
            .unwrap();
        let elements = || ["Xe", "H", "O"].map(str::to_string).to_vec();
        let state = |i: usize, r: f64| State::of_engine(&engines[i], &at(r)).unwrap();
        let minimum = (elements(), at(lowest), state(0, lowest));
        let crossing = (elements(), at(bond), [state(0, bond), state(1, bond)]);
        let zero = minimum.2.energy;
        let engines = Engines::new(engines, zero, 0);
        let masses = [1000.0, 1.007_825_03, 15.994_914_62];
        Molecule::new(&masses, minimum, crossing, Some(engines)).unwrap()
    }

    #[test]
    fn a_dip_inside_the_zero_point_width_leaves_no_error() {
        let coupling = 10.0 * INVERSE_CM;
        for (feature, is_narrow) in [(0.0, false), (-0.002, true), (0.002, true)] {
            let molecule = bond_with(feature);
            let row = molecule.thermal_row(300.0, coupling);
            assert!(row.ln_rate.is_some(), "{feature}: {row:?}");
            assert_eq!(row.ln_rate_error.is_none(), is_narrow, "{feature}: {row:?}");
            // On the harmonic surfaces the instanton is far from the integral, so the row without
            // a feature is approximate too. It keeps its error.
            assert_eq!(row.status, "approximate", "{feature}: {row:?}");
            let warning = row.warning.unwrap_or_default();
            assert!(
                is_narrow || warning.contains("times the integral"),
                "{warning}"
            );
            assert_eq!(warning.contains("a feature that is narrower"), is_narrow);
            // The energies are those of the first row.
            let engines = molecule.engines.as_ref().unwrap();
            assert_eq!(engines.narrow.get().unwrap().as_ref().unwrap().len(), 3);
        }
    }

    /// The bend is the softest vibration here. A straight step along it stretches the bonds.
    #[test]
    fn a_soft_bend_that_turns_the_atoms_has_no_narrow_feature() {
        let molecule = bond_with(0.0);
        let mut cost = Cost::default();
        let engines = molecule.engines.as_ref().unwrap();
        let rests = molecule.rests(engines, &mut cost).unwrap();
        let softest = rests.iter().map(|rest| rest.quantum).fold(1.0, f64::min);
        assert!(softest < 400.0 * INVERSE_CM);
        // It is 0.0045 of the quantum.
        let smooth = |rest: &Rest| rest.energy < 0.5 * LARGEST_REST * rest.quantum;
        assert!(rests.iter().all(smooth), "{rests:?}");
        assert!(cost.gradients <= 12 * rests.len());
    }

    #[test]
    fn a_cubic_and_a_quartic_term_leave_nothing() {
        let sides = PLACES.map(|x| [-1.0, 1.0].map(|s| 0.3 * s * x.powi(3) - 0.1 * x.powi(4)));
        assert!(Rest::new(2.0, sides).share(1e9) < 1e-15);
        let bump = [[0.0, 0.0], [0.0, 0.1], [0.0, 0.0]];
        let rest = Rest::new(2.0, bump);
        assert!(rest.share(1e9) > 0.03);
        // At a high temperature the thermal energy is the measure.
        assert!((rest.share(1.0) / rest.share(1e9) - 0.5).abs() < 1e-12);
    }
}
