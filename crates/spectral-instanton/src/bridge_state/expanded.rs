//! A surface from its expansions to second order at a few places along a line.
//!
//! With `s` along the line and `y` across it, the surface between two places is the polynomial of
//! fifth degree in `s` that has the value, the slope and the curvature of both expansions at the
//! same `y`. So it has the energy, the gradient and the Hessian of every place, its Hessian has no
//! jump, and along the line its error falls with the sixth power of the distance of the places.
//! Outside of the outer places it is their expansion. A quadratic surface stays what it is.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64};

use super::ring::Surface;
use crate::error::SiError;
use crate::lower_adiabatic::Local;

/// Smallest distance of two places over the length of the line. The noise of an engine grows with
/// the inverse square of this distance.
const APART: f64 = 0.05;

pub(crate) struct Expanded {
    /// Unit vector from the first place to the last one.
    line: Vec<f64>,
    /// `s`, the place and the expansion, in the order of `s`.
    places: Vec<(f64, Vec<f64>, Local)>,
}

impl Expanded {
    /// The line goes from the first place to the last one, and both are kept.
    pub fn new(places: Vec<(Vec<f64>, Local)>) -> Result<Self, SiError> {
        let (Some((first, _)), Some((last, _))) = (places.first(), places.last()) else {
            return Err(SiError::value("a surface needs a place where it is known"));
        };
        let whole = apart(last, first);
        let length = exact_dot_f64(&whole, &whole).sqrt();
        let line: Vec<f64> = whole
            .iter()
            .map(|x| x / length.max(f64::MIN_POSITIVE))
            .collect();
        let first = first.clone();
        let end = places.len() - 1;
        let mut kept: Vec<(f64, Vec<f64>, Local)> = Vec::with_capacity(places.len());
        for (k, (place, own)) in places.into_iter().enumerate() {
            let s = exact_dot_f64(&apart(&place, &first), &line);
            let clear = |before: f64| (s - before).min(length - s) >= APART * length;
            let keep = match kept.last() {
                None => true,
                Some(_) if k == end => length > 0.0,
                Some((before, ..)) => clear(*before),
            };
            if keep {
                kept.push((s, place, own));
            }
        }
        Ok(Self { line, places: kept })
    }
}

fn apart(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// The expansion at the distance `step` from its place.
fn moved(own: &Local, step: &[f64]) -> Local {
    let pull: Vec<f64> = (own.hessian.chunks_exact(step.len()))
        .map(|row| exact_dot_f64(row, step))
        .collect();
    Local {
        energy: own.energy + exact_dot_f64(&own.gradient, step) + 0.5 * exact_dot_f64(&pull, step),
        gradient: own.gradient.iter().zip(&pull).map(|(g, p)| g + p).collect(),
        hessian: own.hessian.clone(),
    }
}

/// The polynomials on `0 <= t <= 1` that have a value, a slope or a curvature of 1 at `t = 0` and
/// nothing else at both ends, each with its first and second derivative.
fn from_start(t: f64) -> [[f64; 3]; 3] {
    let (t2, t3, r) = (t * t, t * t * t, 1.0 - t);
    [
        [
            r * r * r * (1.0 + 3.0 * t + 6.0 * t2),
            -30.0 * t2 * r * r,
            -60.0 * t * r * (1.0 - 2.0 * t),
        ],
        [
            r * r * r * t * (1.0 + 3.0 * t),
            1.0 - 18.0 * t2 + 32.0 * t3 - 15.0 * t2 * t2,
            -36.0 * t + 96.0 * t2 - 60.0 * t3,
        ],
        [
            0.5 * t2 * r * r * r,
            t * r * r * (1.0 - 2.5 * t),
            1.0 - 9.0 * t + 18.0 * t2 - 10.0 * t3,
        ],
    ]
}

impl Surface for Expanded {
    fn local(&self, x: &[f64]) -> Local {
        let (_, origin, _) = &self.places[0];
        let s = exact_dot_f64(&apart(x, origin), &self.line);
        let next = self.places.partition_point(|(place, ..)| *place <= s);
        if next == 0 || next == self.places.len() {
            let (_, place, own) = &self.places[next.saturating_sub(1)];
            return moved(own, &apart(x, place));
        }
        let d = x.len();
        let (from, to) = (&self.places[next - 1], &self.places[next]);
        let length = to.0 - from.0;
        let t = (s - from.0) / length;
        // Seen from the other end `t` and the slope change their sign.
        let ends = [(from, from_start(t), 1.0), (to, from_start(1.0 - t), -1.0)];
        let mut energy = Vec::with_capacity(6);
        let (mut gradient, mut hessian) = (vec![0.0; d], vec![0.0; d * d]);
        for ((at, place, own), weights, sign) in ends {
            // The point of this end with the same `y`.
            let step: Vec<f64> = (x.iter().zip(place).zip(&self.line))
                .map(|((x, place), line)| x - place + (at - s) * line)
                .collect();
            let own = moved(own, &step);
            let across = |vector: &[f64]| -> (Vec<f64>, f64) {
                let along = exact_dot_f64(vector, &self.line);
                let rest = vector.iter().zip(&self.line).map(|(v, u)| v - along * u);
                (rest.collect(), along)
            };
            let bend: Vec<f64> = (own.hessian.chunks_exact(d))
                .map(|row| exact_dot_f64(row, &self.line))
                .collect();
            let (slope, along) = across(&own.gradient);
            let (turn, curvature) = across(&bend);
            let [value, first, second] = weights;
            // Derivatives by `s` of what the value, the slope and the curvature are multiplied by.
            let by_s = |k: usize| {
                let scale = (sign / length).powi(k as i32);
                [
                    value[k] * scale,
                    first[k] * scale * sign * length,
                    second[k] * scale * length * length,
                ]
            };
            let by_s = [by_s(0), by_s(1), by_s(2)];
            let along_line = by_s.map(|[a, b, c]| a * own.energy + b * along + c * curvature);
            energy.push(along_line[0]);
            let mixed: Vec<f64> = (slope.iter().zip(&turn))
                .map(|(slope, turn)| by_s[1][0] * slope + by_s[1][1] * turn)
                .collect();
            for a in 0..d {
                let u = self.line[a];
                gradient[a] += by_s[0][0] * slope[a] + by_s[0][1] * turn[a] + along_line[1] * u;
                for b in 0..d {
                    let v = self.line[b];
                    // `P H P` with `P` across the line.
                    let inside =
                        own.hessian[a * d + b] - bend[a] * v - u * bend[b] + curvature * u * v;
                    hessian[a * d + b] +=
                        by_s[0][0] * inside + mixed[a] * v + u * mixed[b] + along_line[2] * u * v;
                }
            }
        }
        Local {
            energy: exact_sum_f64(&energy),
            gradient,
            hessian,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `x^2 + 0.3 x y + y^2 / 2` with a cubic part of the size `cubic`.
    fn surface(x: &[f64], cubic: f64) -> Local {
        let (x, y) = (x[0], x[1]);
        Local {
            energy: x * x + 0.3 * x * y + 0.5 * y * y + cubic * (x * x * x + x * y * y),
            gradient: vec![
                2.0 * x + 0.3 * y + cubic * (3.0 * x * x + y * y),
                0.3 * x + y + 2.0 * cubic * x * y,
            ],
            hessian: vec![
                2.0 + 6.0 * cubic * x,
                0.3 + 2.0 * cubic * y,
                0.3 + 2.0 * cubic * y,
                1.0 + 2.0 * cubic * x,
            ],
        }
    }

    const PLACES: [[f64; 2]; 4] = [[0.0, 0.0], [0.5, 0.1], [1.0, 0.4], [1.4, 0.5]];

    fn expanded(cubic: f64) -> Expanded {
        let places = PLACES.map(|place| (place.to_vec(), surface(&place, cubic)));
        Expanded::new(Vec::from(places)).unwrap()
    }

    fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
        apart(a, b)
            .iter()
            .fold(0.0, |most, one| most.max(one.abs()))
    }

    #[test]
    fn a_quadratic_surface_stays_the_same_everywhere() {
        for x in [[0.3, -0.7], [1.0, 0.4], [4.0, 3.0]] {
            let (found, exact) = (expanded(0.0).local(&x), surface(&x, 0.0));
            assert!((found.energy - exact.energy).abs() < 1e-12);
            assert!(largest_difference(&found.gradient, &exact.gradient) < 1e-12);
            assert!(largest_difference(&found.hessian, &exact.hessian) < 1e-11);
        }
    }

    #[test]
    fn another_surface_is_the_same_at_its_places_and_close_between_them() {
        let found = expanded(0.2);
        for place in PLACES {
            let (found, exact) = (found.local(&place), surface(&place, 0.2));
            assert!((found.energy - exact.energy).abs() < 1e-12);
            assert!(largest_difference(&found.gradient, &exact.gradient) < 1e-12);
            assert!(largest_difference(&found.hessian, &exact.hessian) < 1e-11);
        }
        let between = [0.75, 0.25];
        let off = found.local(&between).energy - surface(&between, 0.2).energy;
        let one = moved(&surface(&PLACES[3], 0.2), &apart(&between, &PLACES[3])).energy;
        assert!(off.abs() < 0.01 * (one - surface(&between, 0.2).energy).abs());
    }

    #[test]
    fn a_quintic_along_the_line_is_exact_on_it() {
        let along = |x: f64| Local {
            energy: x.powi(5) - x.powi(3),
            gradient: vec![5.0 * x.powi(4) - 3.0 * x * x, 0.0],
            hessian: vec![20.0 * x.powi(3) - 6.0 * x, 0.0, 0.0, 1.0],
        };
        let places = [0.0, 0.4, 1.0].map(|x| (vec![x, 0.0], along(x)));
        let found = Expanded::new(Vec::from(places)).unwrap();
        for x in [0.1, 0.25, 0.7, 0.95] {
            let (found, exact) = (found.local(&[x, 0.0]), along(x));
            assert!((found.energy - exact.energy).abs() < 1e-12);
            assert!(largest_difference(&found.gradient, &exact.gradient) < 1e-11);
            assert!(largest_difference(&found.hessian, &exact.hessian) < 1e-10);
        }
    }

    #[test]
    fn a_place_next_to_another_one_is_left_out() {
        let places = [[0.0, 0.0], [0.7, 0.0], [0.71, 0.0], [0.99, 0.1], [1.0, 0.0]];
        let places = places.map(|place| (place.to_vec(), surface(&place, 0.2)));
        let found = Expanded::new(Vec::from(places)).unwrap();
        let kept: Vec<f64> = found.places.iter().map(|(s, ..)| *s).collect();
        assert_eq!(kept, [0.0, 0.7, 1.0]);
    }

    #[test]
    fn the_derivatives_are_those_of_the_energy() {
        let (found, step) = (expanded(0.2), 1e-5);
        for x in [[0.2, 0.3], [0.8, 0.1], [1.2, 0.9]] {
            let here = found.local(&x);
            for k in 0..2 {
                let [after, before] = [step, -step].map(|step| {
                    let mut x = x;
                    x[k] += step;
                    found.local(&x)
                });
                let slope = (after.energy - before.energy) / (2.0 * step);
                assert!((slope - here.gradient[k]).abs() < 1e-8);
                for b in 0..2 {
                    let bend = (after.gradient[b] - before.gradient[b]) / (2.0 * step);
                    assert!((bend - here.hessian[k * 2 + b]).abs() < 1e-7);
                }
            }
        }
    }
}
