//! Rotational and vibrational states of a molecule at a fixed energy.
//!
//! The vibrations are harmonic and counted with all their combinations, by the direct count of
//! Beyer and Swinehart, Commun. ACM 16, 379 (1973), doi:10.1145/362248.362275. The rotation is
//! that of a rigid body, either all of it as a classical one or the levels of one angular
//! momentum.
//!
//! Everything is in atomic units. Symmetry numbers are never in here.

use std::f64::consts::PI;

use rgsafemath_core::{blue_norm2, exact_sum_f64, exp_certified, ln_certified};

use crate::error::SiError;
use crate::linalg;
use crate::spectral::{molecule_is_linear, principal_inertia};

/// Smallest moment of inertia over the largest one below which moments without a geometry are
/// those of a linear molecule.
const LINEAR: f64 = 1e-6;
/// Largest angular momentum. The levels need a matrix with twice as many rows.
const LARGEST_MOMENTUM: u32 = 500;

/// The part of the rotation that a rate at a fixed energy contains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rotation {
    /// The energy is that of the vibrations.
    Without,
    /// The energy is that of the vibrations and of the whole rotation.
    Whole,
    /// The energy is the same, and the angular momentum is kept. The energy moves freely
    /// between the vibrations and the `2 J + 1` levels of the rotation about the body.
    Momentum(u32),
}

/// A rigid body with its principal moments of inertia from the smallest one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rotor {
    moments: [f64; 3],
    linear: bool,
}

impl Rotor {
    pub fn new(mut moments: [f64; 3]) -> Result<Self, SiError> {
        moments.sort_by(f64::total_cmp);
        if !(moments[0] > 0.0 && moments[2].is_finite()) {
            return Err(SiError::value(
                "the three moments of inertia have to be positive and finite",
            ));
        }
        let linear = moments[0] < LINEAR * moments[2];
        Ok(Self { moments, linear })
    }

    /// The body of atoms at `x` with a mass for every coordinate.
    pub fn of_atoms(x: &[f64], masses: &[f64]) -> Result<Self, SiError> {
        let moments = principal_inertia(x, masses)?.moments;
        let moments = [moments[0], moments[1], moments[2]];
        Self::of_moments(moments, molecule_is_linear(x, masses)?)
    }

    /// The body with these principal moments, whose atoms say whether it is linear.
    pub fn of_moments(mut moments: [f64; 3], linear: bool) -> Result<Self, SiError> {
        moments.sort_by(f64::total_cmp);
        let largest = moments[2];
        if !(largest.is_finite() && largest > 0.0) {
            return Err(SiError::value("a single atom does not rotate"));
        }
        if linear {
            // The moment of a linear molecule about its line has no use and can be zero.
            moments[0] = 0.1 * LINEAR * largest;
        }
        Ok(Self {
            linear,
            ..Self::new(moments)?
        })
    }

    /// Energies of the `2 J + 1` levels of one angular momentum, without the `2 J + 1`
    /// directions in space, from the lowest one. A linear molecule has one.
    pub fn levels(&self, momentum: u32) -> Result<Vec<f64>, SiError> {
        if momentum > LARGEST_MOMENTUM {
            return Err(SiError::value(format!(
                "the angular momentum is {momentum}, and at most {LARGEST_MOMENTUM} is accepted"
            )));
        }
        let j = f64::from(momentum);
        let square = j * (j + 1.0);
        let [a, b, c] = self.moments.map(|moment| 0.5 / moment);
        if self.linear {
            return Ok(vec![c * square]);
        }
        // The states with the projection k on the axis of the smallest moment. The other two
        // moments mix k with k + 2.
        let n = 2 * momentum as usize + 1;
        let mut matrix = vec![0.0; n * n];
        for row in 0..n {
            let k = row as f64 - j;
            matrix[row * (n + 1)] = 0.5 * (b + c) * (square - k * k) + a * k * k;
            if row + 2 < n {
                let step = (square - k * (k + 1.0)) * (square - (k + 1.0) * (k + 2.0));
                let mixed = 0.25 * (b - c) * step.max(0.0).sqrt();
                matrix[row * n + row + 2] = mixed;
                matrix[(row + 2) * n + row] = mixed;
            }
        }
        linalg::eigvalsh_values(&matrix, n)
    }

    /// The lowest energy that the rotation leaves to the vibrations.
    pub fn lowest_level(&self, rotation: Rotation) -> Result<f64, SiError> {
        match rotation {
            Rotation::Without | Rotation::Whole => Ok(0.0),
            Rotation::Momentum(momentum) => Ok(self.levels(momentum)?[0]),
        }
    }

    /// Logarithm of the partition function of this part of the rotation, as a function of
    /// `beta`.
    pub fn log_partition(
        &self,
        rotation: Rotation,
    ) -> Result<impl Fn(f64) -> f64 + 'static, SiError> {
        let levels = match rotation {
            Rotation::Momentum(momentum) => self.levels(momentum)?,
            Rotation::Without | Rotation::Whole => vec![0.0],
        };
        // Q = 2 I / beta, or sqrt(pi I_1 I_2 I_3) (2 / beta)^(3/2).
        let power = self.classical_power(rotation);
        let log_scale = match (rotation, self.linear) {
            (Rotation::Whole, true) => ln_certified(2.0 * self.moments[2]),
            (Rotation::Whole, false) => ln_certified(8.0 * PI * self.volume()) * 0.5,
            _ => 0.0,
        };
        Ok(move |beta: f64| {
            let lowest = levels[0];
            let terms: Vec<f64> = levels
                .iter()
                .map(|level| exp_certified(-beta * (level - lowest)))
                .collect();
            log_scale - power * ln_certified(beta) + ln_certified(exact_sum_f64(&terms))
                - beta * lowest
        })
    }

    /// The power of `1 / beta` in the partition function of this part of the rotation.
    pub fn classical_power(&self, rotation: Rotation) -> f64 {
        match (rotation, self.linear) {
            (Rotation::Whole, true) => 1.0,
            (Rotation::Whole, false) => 1.5,
            _ => 0.0,
        }
    }

    /// The sum over the separate levels of this part of the rotation at `beta + i time`, over its
    /// value at `beta`: the modulus and the phase.
    pub fn decay(
        &self,
        rotation: Rotation,
        beta: f64,
    ) -> Result<impl Fn(f64) -> (f64, f64) + 'static, SiError> {
        let levels = match rotation {
            Rotation::Momentum(momentum) => self.levels(momentum)?,
            Rotation::Without | Rotation::Whole => vec![0.0],
        };
        let weights: Vec<f64> = (levels.iter())
            .map(|level| exp_certified(-beta * (level - levels[0])))
            .collect();
        let sum = exact_sum_f64(&weights);
        Ok(move |time: f64| {
            let part = |turn: fn(f64) -> f64| -> f64 {
                let terms = levels.iter().zip(&weights);
                let terms: Vec<f64> = terms.map(|(e, weight)| weight * turn(e * time)).collect();
                exact_sum_f64(&terms)
            };
            let (real, imaginary) = (
                part(rgsafemath_core::cos_certified),
                -part(rgsafemath_core::sin_certified),
            );
            (
                rgsafemath_core::hypot_certified(real, imaginary) / sum,
                rgsafemath_core::atan2_certified(imaginary, real),
            )
        })
    }

    fn volume(&self) -> f64 {
        self.moments.iter().product()
    }

    /// Number of classical states of the whole rotation below `energy`.
    pub fn states_below(&self, energy: f64) -> f64 {
        let energy = energy.max(0.0);
        if self.linear {
            2.0 * self.moments[2] * energy
        } else {
            8.0 / 3.0 * (2.0 * self.volume()).sqrt() * rgsafemath_core::pow_certified(energy, 1.5)
        }
    }
}

/// Numbers of states in intervals of one width. The state `j` stands for the energies within
/// half of a width from `j` widths.
#[derive(Clone, Debug)]
pub(crate) struct StateCount {
    pub width: f64,
    pub states: Vec<f64>,
}

impl StateCount {
    /// All combinations of harmonic vibrations up to `intervals` widths above their lowest
    /// level. A quantum counts as its nearest number of widths.
    pub fn vibrations(omega: &[f64], width: f64, intervals: usize) -> Self {
        let mut states = vec![0.0; intervals + 1];
        states[0] = 1.0;
        for omega in omega {
            let quantum = ((omega / width).round() as usize).max(1);
            for j in quantum..=intervals {
                states[j] += states[j - quantum];
            }
        }
        Self { width, states }
    }

    /// These states with the ones of the rotation.
    pub fn rotating(self, rotor: &Rotor, rotation: Rotation) -> Result<Self, SiError> {
        let intervals = self.states.len();
        let width = self.width;
        let turning: Vec<f64> = match rotation {
            Rotation::Without => return Ok(self),
            Rotation::Whole => {
                let below: Vec<f64> = (0..=intervals)
                    .map(|j| rotor.states_below((j as f64 - 0.5) * width))
                    .collect();
                below.windows(2).map(|pair| pair[1] - pair[0]).collect()
            }
            Rotation::Momentum(momentum) => {
                let mut turning = vec![0.0; intervals];
                for level in rotor.levels(momentum)? {
                    if let Some(states) = turning.get_mut((level / width).round() as usize) {
                        *states += 1.0;
                    }
                }
                turning
            }
        };
        let mut states = vec![0.0; intervals];
        for (j, count) in self.states.iter().enumerate() {
            if *count > 0.0 {
                for (total, more) in states[j..].iter_mut().zip(&turning) {
                    *total += count * more;
                }
            }
        }
        Ok(Self { width, states })
    }
}

/// Logarithm of the smooth density of states of harmonic vibrations with this part of the rotation
/// at an `energy` above their lowest level, and its error by the rounding of numbers. `None` when
/// the terms cancel each other, as for very many vibrations close to the lowest level.
///
/// The density of states is the inverse Laplace transform of the partition function `Z(beta)`. The
/// poles at `beta = 2 pi i n / omega` give what oscillates with the energy, which are the separate
/// levels. The pole at zero gives the smooth part, a polynomial of the energy above the minimum:
/// G. Haarhoff, Mol. Phys. 7, 101 (1963), doi:10.1080/00268976300100871. For one vibration it is one
/// level in a quantum.
///
/// The classical rotation of a body that is not linear has half of a power of the energy. The series
/// then ends before the energy gets a negative power.
pub(crate) fn log_smooth_density(
    omega: &[f64],
    (rotor, rotation): (&Rotor, Rotation),
    energy: f64,
) -> Result<Option<(f64, f64)>, SiError> {
    /// Largest error of the sum in the logarithm.
    const LARGEST_ERROR: f64 = 1e-6;
    let bottom = energy + 0.5 * exact_sum_f64(omega);
    // The power of the energy in the first term, a whole number or a half more.
    let power = omega.len() as f64 + rotor.classical_power(rotation) - 1.0;
    let mut log_first = match rotation {
        // The partition function of the classical rotation is its value at 1 over a power of beta.
        Rotation::Whole => rotor.log_partition(rotation)?(1.0),
        Rotation::Without | Rotation::Momentum(_) => 0.0,
    };
    let mut factor = power;
    while factor > 0.0 {
        log_first -= ln_certified(factor);
        factor -= 1.0;
    }
    if factor < 0.0 {
        // Gamma(1/2)
        log_first -= 0.5 * ln_certified(PI);
    }
    let logs: Vec<f64> = omega.iter().map(|omega| ln_certified(*omega)).collect();
    log_first -= exact_sum_f64(&logs);
    let levels = match rotation {
        Rotation::Momentum(momentum) => rotor.levels(momentum)?,
        Rotation::Without | Rotation::Whole => vec![0.0],
    };
    let mut terms = Vec::new();
    for left in levels.iter().map(|level| bottom - level) {
        if left > 0.0 {
            let share = exp_certified(power * ln_certified(left / bottom));
            terms.extend(
                smooth_terms(omega, power, left)
                    .into_iter()
                    .map(|term| share * term),
            );
        }
    }
    let sum = exact_sum_f64(&terms);
    let sizes: Vec<f64> = terms.iter().map(|term| term.abs()).collect();
    let error = 8.0 * power.max(1.0) * f64::EPSILON * exact_sum_f64(&sizes) / sum;
    let log = log_first + power * ln_certified(bottom) + ln_certified(sum.max(f64::MIN_POSITIVE));
    Ok((sum > 0.0 && error < LARGEST_ERROR && log.is_finite()).then_some((log, error)))
}

/// The terms of [`log_smooth_density`] over the first one, at an `energy` above the minimum.
fn smooth_terms(omega: &[f64], power: f64, energy: f64) -> Vec<f64> {
    let last = (0.5 * power).floor() as usize;
    // ln(y / sinh y) = sum_k (-1)^k zeta(2 k) / k (y / pi)^(2 k), with y = beta omega / 2.
    let squares: Vec<f64> = (omega.iter())
        .map(|omega| (omega / (2.0 * PI * energy)).powi(2))
        .collect();
    let mut powers = vec![1.0; omega.len()];
    let mut logs = vec![0.0];
    let mut series = vec![1.0];
    let mut terms = vec![1.0];
    let mut falling = 1.0;
    for k in 1..=last {
        for (power, square) in powers.iter_mut().zip(&squares) {
            *power *= square;
        }
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        logs.push(sign * zeta_of_twice(k) * exact_sum_f64(&powers));
        // The exponential of a series, from its derivative.
        let next: Vec<f64> = (1..=k).map(|j| logs[j] * series[k - j]).collect();
        series.push(exact_sum_f64(&next) / k as f64);
        let above = power - 2.0 * k as f64;
        falling *= (above + 1.0) * (above + 2.0);
        terms.push(series[k] * falling);
    }
    terms
}

/// Riemann's zeta function of `2 k`.
fn zeta_of_twice(k: usize) -> f64 {
    let known = [6.0, 90.0, 945.0, 9450.0, 93555.0];
    match known.get(k - 1) {
        Some(divisor) => PI.powi(2 * k as i32) / divisor,
        None => exact_sum_f64(
            &(1..=40)
                .map(|n| f64::from(n).powi(-2 * k as i32))
                .collect::<Vec<_>>(),
        ),
    }
}

/// A bond on its real surface instead of a harmonic one.
pub(crate) struct Bond {
    pub reduced_mass: f64,
    /// Length at the minimum.
    pub length: f64,
    pub omega: f64,
}

/// What [`Bond::log_density`] finds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondDensity {
    /// Logarithm of the levels per energy.
    pub log: f64,
    /// The error of `log`, with `noise`.
    pub error: f64,
    /// What the noise of the energies does to `log`.
    pub noise: f64,
}

impl Bond {
    /// Logarithm of the smooth density of states at an `energy` above the minimum of the surface,
    /// and its error, with `surface` as the energy and its slope at a length. `None` where the bond
    /// is not held on both sides.
    ///
    /// The levels lie one quantum of the action apart, so the density is the time of a round trip
    /// over `2 pi`. The distance of the levels falls with the energy when the bond gets softer. An
    /// angular momentum acts as a force along the bond, and the whole rotation is classical, both
    /// with the length that the bond has on its way.
    ///
    /// `noise` is the error of every energy of the surface, each with a sign of its own. A sum
    /// with more steps has points closer to the ends, where it changes more.
    pub fn log_density(
        &self,
        surface: &mut dyn FnMut(f64) -> Result<(f64, f64), SiError>,
        rotation: Rotation,
        energy: f64,
        noise: f64,
    ) -> Result<Option<BondDensity>, SiError> {
        /// Difference of two sums that is small enough.
        const CLOSE: f64 = 1e-6;
        let turning = match rotation {
            Rotation::Momentum(momentum) => {
                let j = f64::from(momentum);
                j * (j + 1.0) / (2.0 * self.reduced_mass)
            }
            Rotation::Without | Rotation::Whole => 0.0,
        };
        // The energy that is left for the motion along the bond, and its slope.
        let mut left = |length: f64| -> Result<(f64, f64), SiError> {
            let (height, slope) = surface(length)?;
            let turns = turning / (length * length);
            Ok((energy - height - turns, 2.0 * turns / length - slope))
        };
        let swing = (2.0 * energy / self.reduced_mass).sqrt() / self.omega;
        let Some(shortest) = self.end(&mut left, -swing)? else {
            return Ok(None);
        };
        let Some(longest) = self.end(&mut left, swing)? else {
            return Ok(None);
        };
        // With the length as the cosine of an angle, the root at the two ends cancels and the sum
        // over the middles of equal steps converges fast. A third of the steps keeps its middles.
        let (middle, half) = (0.5 * (longest + shortest), 0.5 * (longest - shortest));
        let mut terms = Vec::new();
        // The change of each term by the noise, for each half of the way.
        let mut changes = [Vec::new(), Vec::new()];
        let mut found = BondDensity {
            log: f64::NAN,
            error: f64::INFINITY,
            noise: 0.0,
        };
        for steps in [8, 24, 72] {
            for step in (0..steps).filter(|step| steps == 8 || step % 3 != 1) {
                let angle = PI * (f64::from(step) + 0.5) / f64::from(steps);
                let length = middle + half * rgsafemath_core::cos_certified(angle);
                let (left, _) = left(length)?;
                if !(left > 0.0) {
                    // Next to an end this can be the noise, and the sum before has fewer points.
                    let by_noise = left > -4.0 * noise && found.error.is_finite();
                    return Ok(by_noise.then_some(found));
                }
                let width = half * rgsafemath_core::sin_certified(angle);
                let term = if rotation == Rotation::Whole {
                    let inertia = self.reduced_mass * length * length;
                    2.0 * inertia * (2.0 * self.reduced_mass * left).sqrt() * width
                } else {
                    (0.5 * self.reduced_mass / left).sqrt() * width
                };
                terms.push(term);
                changes[usize::from(2 * step < steps)].push(0.5 * noise * term / left);
            }
            let sum = exact_sum_f64(&terms);
            // An end that is off by the noise changes all terms of its half together.
            let ends = changes.each_ref().map(|half| exact_sum_f64(half));
            let by_noise = blue_norm2(&[&changes[0][..], &changes[1], &ends].concat()) / sum;
            let log = ln_certified(sum / f64::from(steps));
            let apart = (log - found.log).abs();
            found = BondDensity {
                log,
                error: apart + by_noise,
                noise: by_noise,
            };
            if apart < CLOSE.max(by_noise) {
                break;
            }
        }
        Ok((found.log.is_finite() && found.error.is_finite()).then_some(found))
    }

    /// The first length in the direction of `swing` from the minimum where no energy is `left`.
    fn end(
        &self,
        left: &mut dyn FnMut(f64) -> Result<(f64, f64), SiError>,
        swing: f64,
    ) -> Result<Option<f64>, SiError> {
        /// Steps of a quarter of the harmonic swing until the bond counts as broken.
        const STEPS: usize = 80;
        let (mut inside, mut outside) = (self.length, None);
        let mut falls = false;
        for _ in 0..STEPS {
            let next = (inside + 0.25 * swing).max(0.5 * inside);
            let (value, slope) = left(next)?;
            let fell = std::mem::replace(&mut falls, slope * swing < 0.0);
            if !(value > 0.0) {
                outside = Some(next);
            } else if fell && !falls {
                // The top of a barrier is in this step, and it can be higher than the energy.
                outside = top(left, inside, next, swing)?;
            }
            if outside.is_some() {
                break;
            }
            inside = next;
        }
        let Some(mut outside) = outside else {
            return Ok(None);
        };
        let mut length = 0.5 * (inside + outside);
        for _ in 0..60 {
            let (value, slope) = left(length)?;
            if value > 0.0 {
                inside = length;
            } else {
                outside = length;
            }
            let newton = length - value / slope;
            let between = (newton - inside) * (newton - outside) < 0.0;
            let next = if between {
                newton
            } else {
                0.5 * (inside + outside)
            };
            let moved = (next - length).abs();
            length = next;
            if moved < 1e-9 * swing.abs() {
                break;
            }
        }
        Ok(Some(length))
    }
}

/// A length on the way from `inside` to `beyond` where no energy is `left`, on the way to the top of
/// the barrier between them. `None` when the energy is above the top.
fn top(
    left: &mut dyn FnMut(f64) -> Result<(f64, f64), SiError>,
    mut inside: f64,
    mut beyond: f64,
    swing: f64,
) -> Result<Option<f64>, SiError> {
    for _ in 0..40 {
        let length = 0.5 * (inside + beyond);
        let (value, slope) = left(length)?;
        if !(value > 0.0) {
            return Ok(Some(length));
        }
        if slope * swing < 0.0 {
            inside = length;
        } else {
            beyond = length;
        }
    }
    Ok(None)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::laplace_inversion::{inverse_laplace_at, ThermalLog};
    use crate::spin_boson::log_vibrational_partition;

    /// One vibration has one level in a quantum at every energy.
    #[test]
    fn one_vibration_has_one_level_in_a_quantum() {
        let rotor = Rotor::new([1.0, 1.0, 1.0]).unwrap();
        for energy in [0.001, 0.2, 1.0, 1.37, 5.0, 40.5] {
            let own = (&rotor, Rotation::Without);
            let (log, _) = log_smooth_density(&[0.7], own, energy).unwrap().unwrap();
            assert!(
                (log + rgsafemath_core::ln_certified(0.7_f64)).abs() < 1e-14,
                "{energy}: {log}"
            );
        }
    }

    /// The known polynomials of two and three vibrations.
    #[test]
    fn a_few_vibrations_have_their_known_polynomials() {
        let rotor = Rotor::new([1.0, 1.0, 1.0]).unwrap();
        let [a, b, c]: [f64; 3] = [0.7, 1.3, 2.9];
        let at = |omega: &[f64], energy: f64| {
            let own = (&rotor, Rotation::Without);
            rgsafemath_core::exp_certified(
                log_smooth_density(omega, own, energy).unwrap().unwrap().0,
            )
        };
        for energy in [0.01, 0.8, 6.0] {
            let two = (energy + 0.5 * (a + b)) / (a * b);
            assert!((at(&[a, b], energy) / two - 1.0).abs() < 1e-13);
            let bottom = energy + 0.5 * (a + b + c);
            let squares = a * a + b * b + c * c;
            let three = (0.5 * bottom * bottom - squares / 24.0) / (a * b * c);
            assert!((at(&[a, b, c], energy) / three - 1.0).abs() < 1e-13);
        }
    }

    /// The smooth density has the number of levels in it, without a choice of an average: both are
    /// summed over the same wide window with smooth ends.
    #[test]
    fn the_smooth_density_has_the_number_of_levels() {
        let omega = [40.0, 63.0, 63.0, 187.0, 211.0, 235.0];
        let rotor = Rotor::new([1.0, 1.0, 1.0]).unwrap();
        let count = StateCount::vibrations(&omega, 1.0, 1600);
        let window =
            |energy: f64| 0.5 * (1.0 - rgsafemath_core::cos_certified(2.0 * PI * energy / 1600.0));
        let levels = count.states.iter().enumerate();
        let levels: f64 = levels.map(|(j, states)| states * window(j as f64)).sum();
        let smooth = |energy: f64| {
            let own = (&rotor, Rotation::Without);
            rgsafemath_core::exp_certified(
                log_smooth_density(&omega, own, energy).unwrap().unwrap().0,
            )
        };
        let energies = (1..1600).map(f64::from);
        let smooth: f64 = energies.map(|e| smooth(e) * window(e)).sum();
        assert!((smooth / levels - 1.0).abs() < 1e-3, "{smooth} {levels}");
    }

    /// Far above the quanta steepest descent finds the same, with every part of the rotation.
    #[test]
    fn steepest_descent_finds_the_smooth_density_at_a_high_energy() {
        let omega = [0.8, 1.1, 1.7, 2.3];
        let bent = Rotor::new([3.0, 5.0, 6.0]).unwrap();
        let line = Rotor::new([1e-9, 5.0, 5.0]).unwrap();
        for rotor in [bent, line] {
            for rotation in [Rotation::Without, Rotation::Whole, Rotation::Momentum(4)] {
                let turning = rotor.log_partition(rotation).unwrap();
                let descent = inverse_laplace_at(45.0, 4.0 / 45.0, &mut |beta| {
                    Ok(ThermalLog {
                        log: log_vibrational_partition(&omega, beta) + turning(beta),
                        error: 0.0,
                    })
                })
                .unwrap();
                let found = log_smooth_density(&omega, (&rotor, rotation), 45.0).unwrap();
                let apart = (found.unwrap().0 - descent.log).abs();
                assert!(apart < 2e-3, "{rotation:?}: {apart}");
            }
        }
    }

    /// Many vibrations close to their lowest level need more digits than there are.
    #[test]
    fn terms_that_cancel_are_no_density() {
        let rotor = Rotor::new([1.0, 1.0, 1.0]).unwrap();
        let own = (&rotor, Rotation::Without);
        assert!(log_smooth_density(&[1.0; 400], own, 0.5).unwrap().is_none());
        assert!(log_smooth_density(&[1.0; 30], own, 5.0).unwrap().is_some());
    }

    /// A Kratzer bond, `D (1 - r0 / r)^2`, has a known action with every angular momentum.
    #[test]
    fn a_real_bond_has_the_density_of_its_levels() {
        let (mass, deep, length) = (1700.0_f64, 0.17_f64, 1.8_f64);
        let omega = (2.0 * deep / mass).sqrt() / length;
        let bond = Bond {
            reduced_mass: mass,
            length,
            omega,
        };
        let mut surface = |r: f64| {
            let part = 1.0 - length / r;
            Ok((deep * part * part, 2.0 * deep * part * length / (r * r)))
        };
        for energy in [0.1 * omega, 0.5 * omega, 0.05, 0.12] {
            let left = deep - energy;
            let vibrations =
                (0.5 * mass).sqrt() * deep * length / rgsafemath_core::pow_certified(left, 1.5);
            let turning = 2.0 * mass * deep * length * length * energy / left;
            for (rotation, expected) in [
                (Rotation::Without, vibrations),
                (Rotation::Whole, vibrations * turning),
                (Rotation::Momentum(3), vibrations),
            ] {
                if rotation == Rotation::Momentum(3) && energy < omega {
                    continue;
                }
                let found = bond
                    .log_density(&mut surface, rotation, energy, 0.0)
                    .unwrap();
                let BondDensity { log, error, .. } = found.unwrap();
                let apart = (log - rgsafemath_core::ln_certified(expected)).abs();
                assert!(apart < 1e-6, "{rotation:?} {energy}: {apart:e} {error:e}");
            }
        }
        let broken = bond.log_density(&mut surface, Rotation::Without, 1.01 * deep, 0.0);
        assert_eq!(broken.unwrap(), None);
    }

    /// The time next to an end changes most by the noise of an energy, and more steps get closer
    /// to it.
    #[test]
    fn noise_of_the_energies_is_in_the_error_of_a_real_bond() {
        let (mass, deep, length) = (1700.0_f64, 0.17_f64, 1.8_f64);
        let bond = Bond {
            reduced_mass: mass,
            length,
            omega: (2.0 * deep / mass).sqrt() / length,
        };
        for noise in [1e-7, 1e-5] {
            for energy in [0.01_f64, 0.05] {
                let left = deep - energy;
                let expected = rgsafemath_core::ln_certified(
                    (0.5 * mass).sqrt() * deep * length / rgsafemath_core::pow_certified(left, 1.5),
                );
                let (mut misses, mut bars) = (Vec::new(), Vec::new());
                for seed in 0..40 {
                    let mut surface = |r: f64| {
                        let part = 1.0 - length / r;
                        let one = rgsafemath_core::sin_certified(1e7 * r + f64::from(seed));
                        let slope = 2.0 * deep * part * length / (r * r);
                        Ok((deep * part * part + noise * one, slope))
                    };
                    let found = bond.log_density(&mut surface, Rotation::Without, energy, noise);
                    let found = found.unwrap().unwrap();
                    let miss = found.log - expected;
                    assert!(miss.abs() < found.error, "{miss} {found:?}");
                    misses.push(miss);
                    bars.push(found.noise);
                }
                let size = |all: &[f64]| blue_norm2(all) / (all.len() as f64).sqrt();
                let ratio = size(&bars) / size(&misses);
                assert!(ratio < 15.0, "{noise} {energy}: {ratio}");
            }
        }
    }

    /// Close below the top of a centrifugal barrier, the length without energy is shorter than a
    /// step. The wall far outside holds the bond there, so a missed barrier would give a density.
    #[test]
    fn a_narrow_barrier_ends_the_bond() {
        let (mass, deep, wide, length) = (1728.0_f64, 0.17_f64, 1.2_f64, 1.83_f64);
        let bond = Bond {
            reduced_mass: mass,
            length,
            omega: wide * (2.0 * deep / mass).sqrt(),
        };
        let mut surface = |r: f64| {
            let part = rgsafemath_core::exp_certified(-wide * (r - length));
            let out = (r - 9.0).max(0.0);
            let slope = 2.0 * deep * wide * part * (1.0 - part);
            Ok((
                deep * (1.0 - part).powi(2) + 0.05 * out * out,
                slope + 0.1 * out,
            ))
        };
        let turning = 30.0 * 31.0 / (2.0 * mass);
        let top = (40_000..80_000)
            .map(|step| {
                let r = 1e-4 * f64::from(step);
                surface(r).unwrap().0 + turning / (r * r)
            })
            .fold(f64::MIN, f64::max);
        let mut at = |below: f64| {
            bond.log_density(&mut surface, Rotation::Momentum(30), top - below, 0.0)
                .unwrap()
                .unwrap()
        };
        // The time to the top grows with the logarithm of the distance from it.
        let [far, near, close] =
            [1e-4, 1e-5, 1e-6].map(|below| rgsafemath_core::exp_certified(at(below).log));
        assert!(
            ((close - near) / (near - far) - 1.0).abs() < 0.05,
            "{far} {near} {close}"
        );
        // Above the top the bond goes on to the wall.
        assert!(rgsafemath_core::exp_certified(at(-1e-5).log) > 1.5 * close);
    }

    /// Every combination of the quanta by three loops.
    #[test]
    fn the_count_has_every_combination() {
        let count = StateCount::vibrations(&[2.0, 3.0, 7.0], 1.0, 40);
        let mut expected = vec![0.0; 41];
        for a in 0..=20 {
            for b in 0..=13 {
                for c in 0..=5 {
                    if let Some(states) = expected.get_mut(2 * a + 3 * b + 7 * c) {
                        *states += 1.0;
                    }
                }
            }
        }
        assert_eq!(count.states, expected);
    }

    /// The sum over the states is the partition function.
    #[test]
    fn the_states_give_the_partition_functions() {
        let omega = [6.0, 9.0, 14.0];
        let rotor = Rotor::new([0.3, 0.9, 1.4]).unwrap();
        let beta = 0.1;
        for rotation in [Rotation::Without, Rotation::Whole, Rotation::Momentum(3)] {
            let count = StateCount::vibrations(&omega, 0.02, 20_000)
                .rotating(&rotor, rotation)
                .unwrap();
            let sum: f64 = count
                .states
                .iter()
                .enumerate()
                .map(|(j, states)| {
                    states * rgsafemath_core::exp_certified(-beta * j as f64 * count.width)
                })
                .sum();
            let expected = log_vibrational_partition(&omega, beta)
                + rotor.log_partition(rotation).unwrap()(beta);
            assert!(
                (rgsafemath_core::ln_certified(sum) - expected).abs() < 1e-3,
                "{rotation:?}: {sum}"
            );
        }
    }

    /// The levels of `J = 1` are `A + B`, `A + C` and `B + C`, and all levels of a symmetric
    /// top are known.
    #[test]
    fn a_rigid_body_has_its_known_levels() {
        let rotor = Rotor::new([1.0, 2.0, 5.0]).unwrap();
        let [a, b, c] = [0.5, 0.25, 0.1];
        for (level, expected) in rotor.levels(1).unwrap().iter().zip([b + c, a + c, a + b]) {
            assert!((level - expected).abs() < 1e-14);
        }
        assert_eq!(rotor.levels(0).unwrap(), [0.0]);
        let top = Rotor::new([1.0, 5.0, 5.0]).unwrap().levels(2).unwrap();
        for (level, k) in top.iter().zip([0.0, 1.0, 1.0, 2.0, 2.0]) {
            let expected: f64 = c * 6.0 + (a - c) * k * k;
            assert!((level - expected).abs() < 1e-14);
        }
        assert!(rotor.levels(501).is_err());
    }

    /// Every angular momentum with its `2 J + 1` directions gives the classical rotation at a
    /// high temperature.
    #[test]
    fn all_angular_momenta_together_are_the_classical_rotation() {
        let bent = Rotor::new([40.0, 90.0, 120.0]).unwrap();
        let line = Rotor::of_atoms(&[0.0, 0.0, 0.0, 0.0, 0.0, 2.0], &[40.0; 6]).unwrap();
        assert!(line.linear && !bent.linear);
        for (rotor, largest) in [(bent, 0.01), (line, 0.01)] {
            let beta = 0.8;
            let sum: f64 = (0..90)
                .map(|j| {
                    let one = rotor.log_partition(Rotation::Momentum(j)).unwrap()(beta);
                    f64::from(2 * j + 1) * rgsafemath_core::exp_certified(one)
                })
                .sum();
            let whole =
                rgsafemath_core::exp_certified(rotor.log_partition(Rotation::Whole).unwrap()(beta));
            assert!((sum / whole - 1.0).abs() < largest, "{sum} {whole}");
        }
    }

    /// Atoms of carbon along a turned line, one bond of `6 h` apart, with the middle one off the
    /// line by `3 off`, and the smallest moment. Every coordinate is exact.
    pub(crate) fn almost_straight_chain(atoms: usize, off: f64, from: f64) -> (Vec<f64>, f64) {
        const H: f64 = 0.4375;
        let mass = 12.0 * crate::AMU;
        let middle = atoms / 2;
        let place = |atom: usize| {
            let along = 2.0 * H * atom as f64;
            let across = if atom == middle { off } else { 0.0 };
            [
                from + along + 2.0 * across,
                2.0 * along + across - from,
                2.0 * along - 2.0 * across,
            ]
        };
        // The tensor in the plane of the atoms, from sums over whole numbers.
        let n = atoms as f64;
        let bond = 6.0 * H;
        let from_centre = middle as f64 - 0.5 * (n - 1.0);
        let along = bond * bond * n * (n * n - 1.0) / 12.0;
        let across = 9.0 * off * off * (1.0 - 1.0 / n);
        let mixed = 3.0 * off * bond * from_centre;
        let largest =
            0.5 * (along + across + rgsafemath_core::hypot_certified(along - across, 2.0 * mixed));
        let smallest = mass * (along * across - mixed * mixed) / largest;
        ((0..atoms).flat_map(place).collect(), smallest)
    }

    /// The rounding of the largest moment is larger than the smallest one of the longest chain.
    #[test]
    fn an_almost_straight_chain_has_its_smallest_moment() {
        for atoms in [3, 20, 100, 400] {
            for off in [2.0_f64.powi(-18), 2.0_f64.powi(-15)] {
                for from in [0.0, 128.0, 1024.0] {
                    let (x, expected) = almost_straight_chain(atoms, off, from);
                    let masses = vec![12.0 * crate::AMU; x.len()];
                    let rotor = Rotor::of_atoms(&x, &masses).unwrap();
                    assert!(!rotor.linear);
                    let error = rotor.moments[0] / expected - 1.0;
                    assert!(error.abs() < 1e-8, "{atoms} {off} {from}: {error}");
                }
            }
        }
    }

    #[test]
    fn atoms_have_their_moments_of_inertia() {
        // Two pairs of unit masses on two axes.
        let x = [1.0, 5.0, 0.0, -1.0, 5.0, 0.0, 0.0, 7.0, 0.0, 0.0, 3.0, 0.0];
        let rotor = Rotor::of_atoms(&x, &[1.0; 12]).unwrap();
        for (moment, expected) in rotor.moments.iter().zip([2.0, 8.0, 10.0]) {
            assert!((moment - expected).abs() < 1e-12);
        }
        assert!(Rotor::of_atoms(&[0.0; 3], &[1.0; 3]).is_err());
        assert!(Rotor::new([0.0, 1.0, 1.0]).is_err());
    }
}
