//! The slow part of two coupled states, for the rate on their lower adiabatic surface.
//!
//! That surface holds for vibrations slower than the electron. A faster one does not feel the
//! mixture of the states at the crossing. It follows each state for itself and only makes the
//! coupling smaller, by the overlap of its two displaced wells. With such modes in the
//! surface its barrier is too thin, and for a Debye bath the rate on it grows with the number
//! of modes without end.
//!
//! The line between both is `c^2 = (2 D')^2 + v`. `2 D'` is the gap of the adiabatic states
//! with the smaller coupling `D'`, and `v` is the thermal speed of the gap by the slow modes,
//! whose root is the rate at which the gap passes through zero. Both depend on the line, which
//! is the largest one that agrees with itself. The share `1 - (c / w)^4` of the reorganization
//! energy of a mode with the frequency `w > c` is fast. A slower mode keeps all of it.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use crate::error::SiError;
use crate::linalg;
use crate::lower_adiabatic::{weighted, Local, Rounding, TwoStates};
use crate::pes::{Pes, PesDeriv};
use crate::spectral::log_two_sinh;

/// Steps to a line that agrees with itself, and its accepted relative change.
const LINE_STEPS: usize = 1000;
const LINE_SETTLED: f64 = 1e-10;
/// Newton steps to the minimum and to the crossing of the slow states.
const STEPS: usize = 50;
/// Accepted last step as an energy over `k_B T`.
const AT_REST: f64 = 1e-16;

/// The vibrations about the crossing with the slopes of the states along them.
pub(crate) struct Modes {
    /// Frequencies, zero where the mean of the states does not bend up.
    frequencies: Vec<f64>,
    /// Slope of the gap `V1 - V0` and of the mean of the states, in mass-weighted coordinates.
    gap: Vec<f64>,
    mean: Vec<f64>,
    /// The modes, one after the other.
    vectors: Vec<Vec<f64>>,
}

/// The states without the fast part of their gap. Their minima keep their energies.
pub(crate) struct Slow<'a, S> {
    states: &'a S,
    origin: Vec<f64>,
    /// Half of the gradient of the gap that is left out.
    tilt: Vec<f64>,
    lift: [f64; 2],
    /// Factor of the coupling.
    pub dressing: f64,
    pub minimum: Vec<f64>,
    pub frequencies: Vec<f64>,
    pub crossing: Vec<f64>,
    /// Share of the thermal time on the reactant for two lines at the crossing.
    pub share: f64,
}

/// Thermal mean of the squared momentum of a vibration with unit mass.
fn squared_momentum(frequency: f64, beta: f64) -> f64 {
    if frequency > 0.0 {
        0.5 * frequency / rgsafemath_core::tanh_certified(0.5 * beta * frequency)
    } else {
        1.0 / beta
    }
}

fn fast_share(frequency: f64, line: f64) -> f64 {
    if frequency > line {
        1.0 - (line / frequency).powi(4)
    } else {
        0.0
    }
}

impl Modes {
    pub fn at<S: TwoStates>(states: &S, crossing: &[f64]) -> Result<Self, SiError> {
        let masses = states.masses();
        let d = masses.len();
        let [a, b] = [0, 1].map(|which| weighted(&states.state(which, crossing), masses));
        let mix = |a: &[f64], b: &[f64], share: f64, of: f64| -> Vec<f64> {
            a.iter().zip(b).map(|(a, b)| share * a + of * b).collect()
        };
        let (curvatures, columns) = linalg::eigh(&mix(&a.1, &b.1, 0.5, 0.5), d)?;
        let vectors: Vec<Vec<f64>> = (0..d)
            .map(|k| columns.iter().skip(k).step_by(d).copied().collect())
            .collect();
        let along = |slope: Vec<f64>| -> Vec<f64> {
            let parts = vectors.iter().map(|mode| exact_dot_f64(mode, &slope));
            parts.collect()
        };
        Ok(Self {
            frequencies: curvatures.iter().map(|c| c.max(0.0).sqrt()).collect(),
            gap: along(mix(&a.0, &b.0, -1.0, 1.0)),
            mean: along(mix(&a.0, &b.0, 0.5, 0.5)),
            vectors,
        })
    }

    /// Sum over the vibrations of their reorganization energy times `of` their frequency.
    fn sum(&self, of: impl Fn(f64) -> f64) -> f64 {
        let modes = self.frequencies.iter().zip(&self.gap);
        let parts = modes
            .filter(|(w, _)| **w > 0.0)
            .map(|(w, gap)| 0.5 * (gap / w).powi(2) * of(*w));
        exact_sum_f64(&parts.collect::<Vec<_>>())
    }

    /// Factor of the coupling by the modes above `line`.
    pub fn dressing(&self, line: f64, beta: f64) -> f64 {
        let exponent = self.sum(|w| fast_share(w, line) * squared_momentum(w, beta) / (w * w));
        exp_certified(-exponent)
    }

    /// Share of the reorganization energy above `line`.
    pub fn fast(&self, line: f64) -> f64 {
        self.sum(|w| fast_share(w, line)) / self.sum(|_| 1.0)
    }

    /// Frequencies above `line`.
    pub fn above(&self, line: f64) -> impl Iterator<Item = f64> + '_ {
        self.frequencies.iter().copied().filter(move |w| *w > line)
    }

    /// Mean square of the relative change of a coupling over the thermal widths of the
    /// vibrations within the crossing, for its value and gradient there. Along the gap the
    /// coupling counts at the crossing only.
    pub fn spread(&self, coupling: &Local, masses: &[f64], beta: f64) -> f64 {
        let slope = coupling.gradient.iter().zip(masses);
        let slope: Vec<f64> = slope.map(|(g, mass)| g / mass.sqrt()).collect();
        let slope: Vec<f64> = self
            .vectors
            .iter()
            .map(|mode| exact_dot_f64(mode, &slope))
            .collect();
        let width = |w: &f64| {
            // Without a force a closed path has the width of a free particle.
            if *w > 0.0 {
                squared_momentum(*w, beta) / (w * w)
            } else {
                beta / 12.0
            }
        };
        let widths: Vec<f64> = self.frequencies.iter().map(width).collect();
        let mean = |a: &[f64], b: &[f64]| {
            let parts = widths.iter().zip(a.iter().zip(b));
            exact_sum_f64(
                &parts
                    .map(|(square, (a, b))| square * a * b)
                    .collect::<Vec<_>>(),
            )
        };
        let along = mean(&slope, &self.gap);
        let within = mean(&slope, &slope) - along * along / mean(&self.gap, &self.gap);
        within.max(0.0) / coupling.energy.powi(2)
    }

    pub fn highest_frequency(&self) -> f64 {
        self.frequencies.iter().fold(0.0, |most, w| most.max(*w))
    }

    /// The line for the coupling at the crossing.
    pub fn line(&self, coupling: f64, beta: f64) -> Result<f64, SiError> {
        let next = |line: f64| {
            let gap = 2.0 * coupling * self.dressing(line, beta);
            let parts = self.frequencies.iter().zip(&self.gap);
            let parts = parts.map(|(w, slope)| {
                (1.0 - fast_share(*w, line)) * slope * slope * squared_momentum(*w, beta)
            });
            let speed = exact_sum_f64(&parts.collect::<Vec<_>>()).sqrt();
            rgsafemath_core::hypot_certified(gap, speed.sqrt())
        };
        // The next line grows with the line, so this ends at the largest one.
        let mut line = next(f64::INFINITY);
        for _ in 0..LINE_STEPS {
            let found = next(line);
            if (found - line).abs() <= LINE_SETTLED * line {
                return Ok(found);
            }
            line = found;
        }
        Err(SiError::runtime(
            "the line between fast and slow modes did not settle",
        ))
    }

    /// The states without the part above `line`, or `None` when no mode is above it.
    pub fn slow<'a, S: TwoStates>(
        &self,
        states: &'a S,
        [minimum, crossing]: [&[f64]; 2],
        line: f64,
        beta: f64,
    ) -> Result<Option<Slow<'a, S>>, SiError> {
        let masses = states.masses();
        let d = masses.len();
        let mut tilt = vec![0.0; d];
        let mut lifts = [Vec::new(), Vec::new()];
        for (k, vector) in self.vectors.iter().enumerate() {
            let (w, gap, mean) = (self.frequencies[k], self.gap[k], self.mean[k]);
            let fast = fast_share(w, line);
            if w <= 0.0 || fast <= 0.0 {
                continue;
            }
            let left = gap * (1.0 - fast).sqrt();
            for (out, (v, mass)) in tilt.iter_mut().zip(vector.iter().zip(masses)) {
                *out += 0.5 * (gap - left) * v * mass.sqrt();
            }
            for (lift, side) in lifts.iter_mut().zip([-0.5, 0.5]) {
                let [before, after] = [gap, left].map(|slope| mean + side * slope);
                lift.push((after - before) * (after + before) / (2.0 * w * w));
            }
        }
        if lifts[0].is_empty() {
            return Ok(None);
        }
        let mut slow = Slow {
            states,
            origin: crossing.to_vec(),
            tilt,
            lift: lifts.map(|lift| exact_sum_f64(&lift)),
            dressing: self.dressing(line, beta),
            minimum: minimum.to_vec(),
            frequencies: Vec::new(),
            crossing: crossing.to_vec(),
            share: 0.5,
        };
        slow.find_minimum(beta)?;
        slow.find_crossing(beta)?;
        Ok(Some(slow))
    }
}

/// The minimum of the reactant next to `start` with its frequencies and its energy.
pub(crate) fn minimum_of<S: TwoStates>(
    states: &S,
    start: &[f64],
    beta: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64), SiError> {
    let masses = states.masses();
    let d = masses.len();
    let mut minimum = start.to_vec();
    let mut rounding = Rounding::default();
    for _ in 0..STEPS {
        let here = states.state(0, &minimum);
        let (gradient, hessian) = weighted(&here, masses);
        let step = linalg::solve(&hessian, d, &gradient)?;
        let left = beta * exact_dot_f64(&step, &gradient).abs();
        if left <= AT_REST || rounding.is_reached(left.sqrt()) {
            let (curvatures, _) = linalg::eigh(&hessian, d)?;
            if curvatures[0] > 0.0 {
                let frequencies = curvatures.iter().map(|c| c.sqrt()).collect();
                return Ok((minimum, frequencies, here.energy));
            }
            break;
        }
        let moved = step.iter().zip(masses).map(|(s, mass)| s / mass.sqrt());
        minimum.iter_mut().zip(moved).for_each(|(x, s)| *x -= s);
    }
    Err(SiError::value("the reactant has no minimum"))
}

/// The point of lowest energy where both states are equal, and the part of the thermal time
/// that a short path through it has on the reactant.
pub(crate) fn lowest_crossing<S: TwoStates>(
    all: &S,
    start: &[f64],
    beta: f64,
) -> Result<(Vec<f64>, f64), SiError> {
    let masses = all.masses();
    let d = masses.len();
    let mut crossing = start.to_vec();
    let mut factor = 0.0;
    let mut rounding = Rounding::default();
    for _ in 0..STEPS {
        let states = [0, 1].map(|which| all.state(which, &crossing));
        let gap = states[1].energy - states[0].energy;
        let [a, b] = states.map(|state| weighted(&state, masses));
        let shares = [0.5 - factor, 0.5 + factor];
        let n = d + 1;
        let mut matrix = vec![0.0; n * n];
        let mut right = vec![0.0; n];
        for i in 0..d {
            for j in 0..d {
                let k = i * d + j;
                matrix[i * n + j] = shares[0] * a.1[k] + shares[1] * b.1[k];
            }
            matrix[i * n + d] = b.0[i] - a.0[i];
            matrix[d * n + i] = b.0[i] - a.0[i];
            right[i] = -(shares[0] * a.0[i] + shares[1] * b.0[i]);
        }
        right[d] = -gap;
        let step = linalg::solve(&matrix, n, &right)?;
        let force = exact_dot_f64(&step[..d], &right[..d]).abs() + (step[d] * gap).abs();
        let (left, apart) = (beta * force, (beta * gap).abs());
        if left <= AT_REST && apart <= 1e-9 || rounding.is_reached(left.sqrt().max(apart)) {
            let share = 0.5 - factor;
            return if share > 0.0 && share < 1.0 {
                Ok((crossing, share))
            } else {
                Err(SiError::value("the reaction is in the inverted regime"))
            };
        }
        factor += step[d];
        let moved = step.iter().zip(masses).map(|(s, mass)| s / mass.sqrt());
        crossing.iter_mut().zip(moved).for_each(|(x, s)| *x += s);
    }
    Err(SiError::value("the states do not cross"))
}

impl<S: TwoStates> Slow<'_, S> {
    fn find_minimum(&mut self, beta: f64) -> Result<(), SiError> {
        let (minimum, frequencies, energy) = minimum_of(self, &self.minimum, beta)
            .map_err(|error| SiError::value(format!("{error} without its fast modes")))?;
        (self.minimum, self.frequencies) = (minimum, frequencies);
        self.lift.iter_mut().for_each(|lift| *lift -= energy);
        Ok(())
    }

    fn find_crossing(&mut self, beta: f64) -> Result<(), SiError> {
        (self.crossing, self.share) = lowest_crossing(self, &self.crossing, beta)
            .map_err(|error| SiError::value(format!("{error} without the fast modes")))?;
        Ok(())
    }

    /// `ln` of the partition function of the harmonic reactant.
    pub fn log_partition(&self, beta: f64) -> Result<f64, SiError> {
        let parts = self
            .frequencies
            .iter()
            .map(|w| log_two_sinh(0.5 * beta * w));
        Ok(-exact_sum_f64(&parts.collect::<Result<Vec<_>, _>>()?))
    }

    pub fn surface(&self, which: usize) -> Surface<'_, Self> {
        Surface {
            states: self,
            which,
        }
    }

    /// `ln` of the squared coupling at `x` for a coupling that is multiplied by `factor`.
    pub fn log_square(&self, x: &[f64], factor: f64) -> f64 {
        2.0 * ln_certified(factor * self.coupling(x).energy.abs())
    }
}

impl<S: TwoStates> TwoStates for Slow<'_, S> {
    fn masses(&self) -> &[f64] {
        self.states.masses()
    }

    fn state(&self, which: usize, x: &[f64]) -> Local {
        let mut local = self.states.state(which, x);
        let side = if which == 0 { 1.0 } else { -1.0 };
        let shift: Vec<f64> = x.iter().zip(&self.origin).map(|(x, o)| x - o).collect();
        local.energy += side * exact_dot_f64(&self.tilt, &shift) + self.lift[which];
        let slopes = local.gradient.iter_mut().zip(&self.tilt);
        slopes.for_each(|(g, tilt)| *g += side * tilt);
        local
    }

    fn coupling(&self, x: &[f64]) -> Local {
        let mut local = self.states.coupling(x);
        local.energy *= self.dressing;
        let slopes = local.gradient.iter_mut().chain(&mut local.hessian);
        slopes.for_each(|value| *value *= self.dressing);
        local
    }

    fn path_tolerance(&self, beta: f64) -> (f64, Option<f64>) {
        self.states.path_tolerance(beta)
    }
}

/// One of the two states as a surface.
pub(crate) struct Surface<'a, S> {
    pub states: &'a S,
    pub which: usize,
}

impl<S: TwoStates> Pes for Surface<'_, S> {
    fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let points = xs.chunks_exact(n_dof);
        let points: Vec<Local> = points.map(|x| self.states.state(self.which, x)).collect();
        let all = |of: fn(&Local) -> &Vec<f64>| points.iter().flat_map(of).copied().collect();
        PesDeriv {
            energy: points.iter().map(|point| point.energy).collect(),
            gradient: (deriv >= 1).then(|| all(|point| &point.gradient)),
            hessian: (deriv >= 2).then(|| all(|point| &point.hessian)),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        Ok(Some(self.states.state(self.which, x).hessian))
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let hessian = self.states.state(self.which, x).hessian;
        let rows = hessian.chunks_exact(x.len());
        Ok(rows.map(|row| exact_dot_f64(row, v)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower_adiabatic::rounding_at;

    /// Two sets of oscillators with the frequencies `W`, displaced by `SHIFT`.
    struct Oscillators;

    const W: [f64; 4] = [0.5, 1.0, 4.0, 30.0];
    const SHIFT: [f64; 4] = [7.0, 5.0, 1.0, 0.1];
    const MASSES: [f64; 4] = [1.0, 2.0, 0.5, 3.0];
    const PRODUCT: f64 = -4.0;
    const BETA: f64 = 1.0;

    impl TwoStates for Oscillators {
        fn masses(&self) -> &[f64] {
            &MASSES
        }

        fn state(&self, which: usize, x: &[f64]) -> Local {
            let mut local = Local {
                energy: [0.0, PRODUCT][which],
                gradient: Vec::new(),
                hessian: vec![0.0; 16],
            };
            for k in 0..4 {
                let stiffness = MASSES[k] * W[k] * W[k];
                let moved = x[k] - [0.0, SHIFT[k]][which];
                local.energy += 0.5 * stiffness * moved * moved;
                local.gradient.push(stiffness * moved);
                local.hessian[5 * k] = stiffness;
            }
            local
        }

        fn coupling(&self, _: &[f64]) -> Local {
            Local {
                energy: 1.0,
                gradient: vec![0.0; 4],
                hessian: vec![0.0; 16],
            }
        }
    }

    fn reorganization() -> [f64; 4] {
        [0, 1, 2, 3].map(|k| 0.5 * MASSES[k] * (W[k] * SHIFT[k]).powi(2))
    }

    fn crossing() -> Vec<f64> {
        let share = 0.5 * (1.0 + PRODUCT / reorganization().iter().sum::<f64>());
        SHIFT.iter().map(|shift| share * shift).collect()
    }

    /// The same with a rounding error of this size that changes with every geometry.
    struct Rounded(f64);

    impl TwoStates for Rounded {
        fn masses(&self) -> &[f64] {
            &MASSES
        }

        fn state(&self, which: usize, x: &[f64]) -> Local {
            let mut local = Oscillators.state(which, x);
            let sum: f64 = x.iter().sum();
            let mut noise = sum.to_bits().wrapping_add(which as u64);
            let mut off = || {
                noise = noise.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                (noise >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
            };
            local.energy += self.0 * off();
            local.gradient.iter_mut().for_each(|g| *g += self.0 * off());
            local
        }

        fn coupling(&self, x: &[f64]) -> Local {
            Oscillators.coupling(x)
        }
    }

    #[test]
    fn rounding_in_the_states_does_not_take_the_crossing_away() {
        let start: Vec<f64> = crossing().iter().map(|x| x + 0.1).collect();
        let (exact, share) = lowest_crossing(&Oscillators, &start, BETA).unwrap();
        for size in [1e-12, 1e-9, 1e-6] {
            let states = Rounded(size);
            let (found, own) = lowest_crossing(&states, &start, BETA).unwrap();
            let (minimum, ..) = minimum_of(&states, &start, BETA).unwrap();
            let close = 1e-9 + 5.0 * size;
            assert!((share - own).abs() < close, "{share} {own}");
            for k in 0..4 {
                assert!((found[k] - exact[k]).abs() < close, "{found:?} {exact:?}");
                assert!(minimum[k].abs() < close, "{minimum:?}");
            }
        }
        // The random parts are evenly spread over their size.
        for size in [1e-9, 1e-6] {
            let found = rounding_at(&Rounded(size), &start) / size * 12.0_f64.sqrt();
            assert!((0.7..1.4).contains(&found), "{found}");
        }
        let found = rounding_at(&Oscillators, &start);
        assert!(found < 1e-13, "{found}");
        // This is no rounding, and the rate would feel it.
        assert!(lowest_crossing(&Rounded(0.1), &start, BETA).is_err());
        assert!(minimum_of(&Rounded(0.1), &start, BETA).is_err());
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{a} {b}");
    }

    #[test]
    fn the_split_keeps_the_driving_force_and_the_reorganization_energy() {
        let crossing = crossing();
        let modes = Modes::at(&Oscillators, &crossing).unwrap();
        let line = 3.0;
        let ends = [&[0.0; 4][..], &crossing[..]];
        let slow = modes.slow(&Oscillators, ends, line, BETA).unwrap().unwrap();
        let parts = reorganization();
        let fast = [2, 3].map(|k| parts[k] * (1.0 - (line / W[k]).powi(4)));
        let [all, fast] = [&parts[..], &fast[..]].map(|parts| parts.iter().sum::<f64>());
        close(modes.fast(line), fast / all);

        close(slow.state(0, &slow.minimum).energy, 0.0);
        let mut product = SHIFT.to_vec();
        let down = slow.state(1, &product);
        for k in 0..4 {
            product[k] -= down.gradient[k] / down.hessian[5 * k];
        }
        close(slow.state(1, &product).energy, PRODUCT);
        close(slow.state(1, &slow.minimum).energy - PRODUCT, all - fast);
        close(slow.state(0, &product).energy, all - fast);
        close(slow.minimum[0], 0.0);
        close(product[1], SHIFT[1]);

        let states = [0, 1].map(|which| slow.state(which, &slow.crossing).energy);
        close(states[0], states[1]);
        close(
            states[0],
            (all - fast + PRODUCT).powi(2) / (4.0 * (all - fast)),
        );
        let ln_factor = [2, 3].map(|k| {
            let huang_rhys = parts[k] / W[k];
            -0.5 * (1.0 - (line / W[k]).powi(4)) * huang_rhys / (0.5 * BETA * W[k]).tanh()
        });
        close(slow.dressing.ln(), ln_factor.iter().sum());
        close(slow.coupling(&product).energy, slow.dressing);
    }

    #[test]
    fn a_line_above_all_modes_changes_nothing() {
        let crossing = crossing();
        let modes = Modes::at(&Oscillators, &crossing).unwrap();
        let ends = [&[0.0; 4][..], &crossing[..]];
        for line in [30.1, modes.line(20.0, BETA).unwrap()] {
            assert!(line > modes.highest_frequency());
            assert!(modes
                .slow(&Oscillators, ends, line, BETA)
                .unwrap()
                .is_none());
            assert_eq!((modes.fast(line), modes.dressing(line, BETA)), (0.0, 1.0));
        }
    }

    #[test]
    fn the_coupling_spreads_within_the_crossing_only() {
        let modes = Modes::at(&Oscillators, &crossing()).unwrap();
        let gap = [0, 1, 2, 3].map(|k| MASSES[k] * W[k] * W[k] * SHIFT[k]);
        let spread = |slope: [f64; 4]| {
            let coupling = Local {
                energy: 0.3,
                gradient: slope.to_vec(),
                hessian: vec![0.0; 16],
            };
            modes.spread(&coupling, &MASSES, BETA)
        };
        let mean = |a: [f64; 4], b: [f64; 4]| -> f64 {
            let width = |k: usize| 0.5 / (MASSES[k] * W[k] * (0.5 * BETA * W[k]).tanh());
            (0..4).map(|k| width(k) * a[k] * b[k]).sum()
        };
        assert!(spread(gap) < 1e-12 * mean(gap, gap));
        let slope = [0.2, -0.1, 0.4, 0.5];
        let within = mean(slope, slope) - mean(slope, gap).powi(2) / mean(gap, gap);
        close(spread(slope), within / 0.09);
    }

    #[test]
    fn the_line_agrees_with_itself_and_grows_with_the_coupling() {
        let modes = Modes::at(&Oscillators, &crossing()).unwrap();
        let mut last = 0.0;
        for coupling in [1e-6, 0.1, 1.0, 5.0, 20.0] {
            let line = modes.line(coupling, BETA).unwrap();
            let parts = reorganization();
            let speed: f64 = (0..4)
                .map(|k| {
                    let slow = 1.0 - fast_share(W[k], line);
                    slow * parts[k] * W[k].powi(3) / (0.5 * BETA * W[k]).tanh()
                })
                .sum();
            let gap = 2.0 * coupling * modes.dressing(line, BETA);
            assert!((line / gap.hypot(speed.powf(0.25)) - 1.0).abs() < 1e-8);
            assert!(line >= last, "{line} {last}");
            last = line;
        }
    }
}
