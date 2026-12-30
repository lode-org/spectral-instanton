//! What the integral over the amplitude of a soft bend misses of its quantum states.
//!
//! That integral takes one amplitude of the softest motion of the ring exactly and all
//! other motion as harmonic about it. With a quartic term the lowest level of the bend
//! lies higher than that. Here both are calculated for a bend `½ w² r² + c r⁴` in two
//! dimensions, whose `w²` and `c` are given along one period: the sum over the exact
//! states, and the integral in the way of the program.

use crate::bend::dot;
use crate::bend_channels::Radial;
use crate::error::{SiError, SpdRefusal};
use crate::linalg::{eigh, factor_spd, solve_spd, SpdFactor};
use rayon::prelude::*;

/// Time slices of half a period. The other half is its mirror image.
pub(crate) const HALF: usize = 64;
/// Radial functions for each angular momentum.
const RADIAL: usize = 44;
const MOST_MOMENTA: usize = 64;
/// Part of the sum over the states below which a further angular momentum is left out.
const LAST_MOMENTUM: f64 = 1e-8;
/// The integral ends where its exponent is this far below the largest one.
const FALLEN: f64 = 16.0;
/// Intervals of Simpson's rule.
const AMPLITUDES: usize = 160;
const MOST_STEPS: usize = 60;

/// `w²` and `c` in one time slice.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Slice {
    pub square: f64,
    pub quartic: f64,
}

/// `ln` of the integral over the amplitude less `ln` of the sum over the states, for a
/// ring of period `beta` whose first half has the slices `half`.
pub(crate) fn states_left_out(beta: f64, half: &[Slice]) -> Result<f64, SiError> {
    let dt = 0.5 * beta / half.len() as f64;
    let ring = whole(half);
    let still = vec![0.0; ring.len()];
    let integral = ln_by_amplitude(dt, &ring, &still)?;
    finite(integral - step_error(dt, &ring) - ln_by_states(dt, half)?)
}

/// What [`states_left_out`] grows by where the free energy of the other motions changes
/// by `beside` times the squared amplitude of the bend. The states feel that in all
/// motion of the bend, and the integral only in the one amplitude that it takes exactly.
/// `moved` is `half` with that change in `w²`.
pub(crate) fn left_out_beside(
    beta: f64,
    half: &[Slice],
    moved: &[Slice],
    beside: &[f64],
) -> Result<f64, SiError> {
    let dt = 0.5 * beta / half.len() as f64;
    let ring = whole(half);
    let states = ln_by_states(dt, moved)? - ln_by_states(dt, half)?;
    let integral = ln_by_amplitude(dt, &ring, &whole(beside))?
        - ln_by_amplitude(dt, &ring, &vec![0.0; ring.len()])?;
    finite(integral - states)
}

/// The ring from its first half.
fn whole<T: Copy>(half: &[T]) -> Vec<T> {
    half.iter().chain(half.iter().rev()).copied().collect()
}

fn finite(part: f64) -> Result<f64, SiError> {
    if part.is_finite() {
        Ok(part)
    } else {
        Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("states of the bend along the orbit"),
        })
    }
}

/// `ln` of the trace of the propagators of all slices.
pub(crate) fn ln_by_states(dt: f64, half: &[Slice]) -> Result<f64, SiError> {
    let n = RADIAL;
    let scale = best_scale(half);
    let mut whole = 0.0;
    let mut largest = f64::NEG_INFINITY;
    for l in 0..MOST_MOMENTA {
        let radial = Radial::new(l, scale, n);
        let pieces = (half.par_iter())
            .map(|slice| eigh(&radial.hamiltonian(0.5 * slice.square, slice.quartic), n))
            .collect::<Result<Vec<_>, SiError>>()?;
        // The second half of the ring is the transpose of the first one, so the trace is
        // the sum of the squares of `product`.
        let mut product: Vec<f64> = (0..n * n)
            .map(|k| if k % (n + 1) == 0 { 1.0 } else { 0.0 })
            .collect();
        let mut ln_size = 0.0;
        for (values, vectors) in &pieces {
            let mut image = vec![0.0; n * n];
            for (row, out) in product.chunks_exact(n).zip(image.chunks_exact_mut(n)) {
                for (k, entry) in row.iter().enumerate() {
                    (out.iter_mut().zip(&vectors[k * n..(k + 1) * n]))
                        .for_each(|(out, v)| *out += entry * v);
                }
                (out.iter_mut().zip(values)).for_each(|(out, e)| *out *= (-dt * e).exp());
            }
            for (row, out) in image.chunks_exact(n).zip(product.chunks_exact_mut(n)) {
                for (j, out) in out.iter_mut().enumerate() {
                    *out = dot(row, &vectors[j * n..(j + 1) * n]);
                }
            }
            let size = product.iter().fold(0.0_f64, |top, v| top.max(v.abs()));
            product.iter_mut().for_each(|v| *v /= size);
            ln_size += size.ln();
        }
        let weight = if l == 0 { 1.0_f64 } else { 2.0 };
        let ln_part = weight.ln() + 2.0 * ln_size + dot(&product, &product).ln();
        if l == 0 {
            largest = ln_part;
        }
        let part = (ln_part - largest).exp();
        whole += part;
        if part < LAST_MOMENTUM * whole {
            return Ok(largest + whole.ln());
        }
    }
    Err(SiError::runtime(
        "the states of the bend along the orbit do not converge in the angular momentum",
    ))
}

/// Frequency of the Gaussian with the least energy in the mean potential of `slices`.
fn best_scale(slices: &[Slice]) -> f64 {
    let mean = |of: fn(&Slice) -> f64| slices.iter().map(of).sum::<f64>() / slices.len() as f64;
    let (square, quartic) = (mean(|slice| slice.square), mean(|slice| slice.quartic));
    let mut low = 0.0;
    let mut high = square.abs().sqrt() + 2.0 * quartic.max(0.0).cbrt();
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if middle * (middle * middle - square) < 8.0 * quartic {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// What the finite time steps change in the integral, taken from a harmonic bend that
/// is nowhere unstable.
fn step_error(dt: f64, ring: &[Slice]) -> f64 {
    let top = (ring.iter()).fold(0.0_f64, |top, slice| top.max(slice.square.abs()));
    let squares = ring.iter().map(|slice| slice.square.max(1e-3 * top));
    let mut stepped = [1.0, 0.0, 0.0, 1.0];
    let mut smooth = stepped;
    for square in squares {
        let turn = dt * square.sqrt();
        let (cosh, sinh) = (turn.cosh(), turn.sinh());
        smooth = product2(&[cosh, sinh / turn, turn * sinh, cosh], &smooth);
        stepped = product2(&[1.0 + turn * turn, 1.0, turn * turn, 1.0], &stepped);
    }
    (smooth[0] + smooth[3] - 2.0).ln() - (stepped[0] + stepped[3] - 2.0).ln()
}

fn product2(a: &[f64; 4], b: &[f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

/// The ring in units of `√dt`, where its springs are one.
struct Ring {
    n: usize,
    /// Second derivatives at rest.
    rest: Vec<f64>,
    quartic: Vec<f64>,
    /// Weight of the squared amplitude of each slice, which moves no slice.
    beside: Vec<f64>,
    /// The softest motion at rest.
    soft: Vec<f64>,
    /// Added along `soft`, so that every matrix here is positive.
    lift: f64,
}

impl Ring {
    fn new(dt: f64, slices: &[Slice], beside: &[f64]) -> Result<Self, SiError> {
        let n = slices.len();
        let mut rest = vec![0.0; n * n];
        for (i, slice) in slices.iter().enumerate() {
            rest[i * n + i] += 2.0 + dt * dt * slice.square;
            rest[i * n + (i + 1) % n] -= 1.0;
            rest[((i + 1) % n) * n + i] -= 1.0;
        }
        let (values, vectors) = eigh(&rest, n)?;
        if values[1].is_nan() || values[1] <= 0.0 {
            return Err(SiError::runtime(
                "more than one motion of the bend is unstable along the orbit",
            ));
        }
        Ok(Self {
            n,
            rest,
            quartic: (slices.iter())
                .map(|slice| dt.powi(3) * slice.quartic)
                .collect(),
            beside: beside.iter().map(|change| dt * dt * change).collect(),
            soft: (0..n).map(|i| vectors[i * n]).collect(),
            lift: values[0].abs() + values[1],
        })
    }

    /// The factor of the second derivatives at `y`, raised along the soft motion, with
    /// `share` of `c y²` on the diagonal, and its solution for the soft motion.
    fn factor(&self, y: &[f64], share: f64) -> Result<(SpdFactor, Vec<f64>), SiError> {
        let n = self.n;
        let mut matrix = self.rest.clone();
        for i in 0..n {
            for j in 0..n {
                matrix[i * n + j] += self.lift * self.soft[i] * self.soft[j];
            }
            matrix[i * n + i] += share * self.quartic[i] * y[i] * y[i];
        }
        let factor = factor_spd(&matrix, n).map_err(refused)?;
        let along = solve_spd(&factor, &self.soft).map_err(refused)?;
        Ok((factor, along))
    }

    /// `y` with the soft amplitude `amplitude` and all else at rest there, and the
    /// exponent of the integrand with the other modes harmonic about it.
    fn at(&self, amplitude: f64, y: &mut [f64]) -> Result<f64, SiError> {
        let n = self.n;
        let missing = amplitude - dot(&self.soft, y);
        (y.iter_mut().zip(&self.soft)).for_each(|(y, u)| *y += missing * u);
        for step in 0.. {
            let force: Vec<f64> = (0..n)
                .map(|i| {
                    dot(&self.rest[i * n..(i + 1) * n], y) + 4.0 * self.quartic[i] * y[i].powi(3)
                })
                .collect();
            let (factor, along) = self.factor(y, 12.0)?;
            let held = dot(&self.soft, &along);
            let mut change = solve_spd(&factor, &force).map_err(refused)?;
            let back = dot(&self.soft, &change) / held;
            (change.iter_mut().zip(&along)).for_each(|(c, a)| *c -= back * a);
            let size = change.iter().fold(0.0_f64, |top, c| top.max(c.abs()));
            if size < 1e-9 * (1.0 + amplitude) {
                let around = self.factor(y, 4.0)?;
                // The determinant without the soft motion is the raised one times the
                // soft entry of the raised inverse.
                let ln_radial = factor.log_det() + held.ln();
                let ln_around = around.0.log_det() + dot(&self.soft, &around.1).ln();
                let action: f64 = (0..n)
                    .map(|i| {
                        let row = &self.rest[i * n..(i + 1) * n];
                        0.5 * y[i] * dot(row, y)
                            + self.quartic[i] * y[i].powi(4)
                            + self.beside[i] * y[i].powi(2)
                    })
                    .sum();
                return Ok(-action - 0.5 * (ln_radial + ln_around));
            }
            if step == MOST_STEPS {
                break;
            }
            (y.iter_mut().zip(&change)).for_each(|(y, c)| *y -= c);
        }
        Err(SiError::runtime(
            "the bend along the orbit does not come to rest at a fixed amplitude",
        ))
    }
}

fn refused(error: SpdRefusal) -> SiError {
    SiError::runtime(format!("the bend along the orbit: {error:?}"))
}

/// `ln` of the integral over the amplitude of the softest motion.
fn ln_by_amplitude(dt: f64, slices: &[Slice], beside: &[f64]) -> Result<f64, SiError> {
    let ring = Ring::new(dt, slices, beside)?;
    let mut y = vec![0.0; ring.n];
    let mut top = ring.at(0.0, &mut y)?;
    let mut reach = 0.1 / ring.lift.sqrt();
    loop {
        let value = ring.at(reach, &mut y)?;
        if value < top - FALLEN {
            break;
        }
        top = top.max(value);
        reach *= 1.15;
        if !reach.is_finite() {
            return Err(SiError::runtime("the bend along the orbit is not bound"));
        }
    }
    let step = reach / AMPLITUDES as f64;
    y.fill(0.0);
    let mut sum = 0.0;
    for k in 0..=AMPLITUDES {
        let amplitude = k as f64 * step;
        let weight = match k {
            0 | AMPLITUDES => 1.0,
            _ if k % 2 == 1 => 4.0,
            _ => 2.0,
        };
        sum += weight * amplitude * (ring.at(amplitude, &mut y)? - top).exp();
    }
    Ok(top + (sum * step / 3.0).ln())
}

#[cfg(test)]
mod tests {
    use super::*;

    const WAVENUMBER: f64 = 1.0 / 219_474.631_363_2;
    const KELVIN: f64 = 3.166_811_563_455_6e-6;

    fn constant(square: f64, quartic: f64) -> Vec<Slice> {
        vec![Slice { square, quartic }; HALF]
    }

    #[test]
    fn a_harmonic_bend_has_nothing_left_out() -> Result<(), SiError> {
        for (wavenumber, kelvin) in [(300.0, 300.0), (500.0, 100.0), (1200.0, 60.0)] {
            let beta = 1.0 / (KELVIN * kelvin);
            let square = f64::powi(wavenumber * WAVENUMBER, 2);
            let wave: Vec<Slice> = (0..HALF)
                .map(|j| {
                    let turn = std::f64::consts::PI * (j as f64 + 0.5) / HALF as f64;
                    Slice {
                        square: square * (1.0 + 0.5 * turn.cos()),
                        quartic: 0.0,
                    }
                })
                .collect();
            for half in [constant(square, 0.0), wave] {
                let part = states_left_out(beta, &half)?;
                assert!(part.abs() < 2e-4, "{wavenumber} {kelvin} {part}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_quartic_bend_loses_its_missing_zero_point() -> Result<(), SiError> {
        // When it is cold only the lowest level counts, so what is left out grows by the
        // missing energy times the inverse temperature.
        let square = (300.0 * WAVENUMBER).powi(2);
        let part = |kelvin: f64| states_left_out(1.0 / (KELVIN * kelvin), &constant(square, 3e-9));
        let parts = [part(300.0)?, part(200.0)?, part(100.0)?];
        assert!(
            parts[0] > 0.0 && parts[1] > parts[0] && parts[2] > 1.5 * parts[1],
            "{parts:?}"
        );
        Ok(())
    }

    #[test]
    fn the_states_are_those_of_the_static_bend() -> Result<(), SiError> {
        // The lowest level for a frequency of one, from finite differences. The others
        // have died out in the time of the ring.
        let (dt, slice) = (
            0.2,
            Slice {
                square: 1.0,
                quartic: 0.1,
            },
        );
        let states = ln_by_states(dt, &[slice; HALF])?;
        let ground = -states / (2.0 * HALF as f64 * dt);
        assert!((ground - 1.150_188).abs() < 1e-5, "{ground}");
        Ok(())
    }

    #[test]
    fn a_weak_change_beside_the_bend_is_that_of_its_mean_square() -> Result<(), SiError> {
        // Along each of its two directions the states have ⟨q²⟩ = coth(βω/2) / 2ω, and the
        // one amplitude has 1 / βω².
        let (beta, omega) = (1.0 / (KELVIN * 150.0), 500.0 * WAVENUMBER);
        let half = constant(omega * omega, 0.0);
        let missed = 0.5 / ((0.5 * beta * omega).tanh() * omega) - 1.0 / (beta * omega * omega);
        for change in [1.0e-9, -1.0e-9] {
            let moved = constant(omega * omega + 2.0 * change, 0.0);
            let part = left_out_beside(beta, &half, &moved, &[change; HALF])?;
            let expected = 2.0 * beta * change * missed;
            assert!(
                (part / expected - 1.0).abs() < 0.02,
                "{part} for {expected}"
            );
        }
        Ok(())
    }
}
