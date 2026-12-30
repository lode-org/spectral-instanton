//! The rate from paths at more than one hop time.
//!
//! The golden-rule rate is the integral of `exp(L(s + i t))` over `t`, where `s` is the time on
//! the product and `L = ln A - S` has the action and the fluctuations. The instanton stands at
//! the time that makes `S` stationary and takes `A` as a constant. Where `A` changes over the
//! width of the integrand, the integrand is smallest on the real axis at another time, and the
//! leading order there is far closer to the integral.
//!
//! A product with an energy higher by `lift` has the integrand `exp(L(s) - lift s)`. Its
//! instanton is the path of the true surfaces at another hop time, where `S' = -lift`, and its
//! rate gives `L` there. So an ordinary search finds every point of `L`.

use std::f64::consts::PI;

use rgsafemath_core::ln_certified;

use crate::linalg;
use crate::nonadiabatic_lobatto::{HessianChange, LobattoGoldenRate};

/// Distance beyond the paths, in widths of the integrand, up to which `L` is known from them.
const REACH: f64 = 0.15;
/// Places in one width at which the slope of `L` is taken in the search for its minimum.
const PLACES: usize = 64;
const HALVINGS: usize = 50;

/// The path for a product with an energy higher by `lift`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Lifted {
    pub lift: f64,
    /// Time on the product.
    pub time: f64,
    /// `-S''`, with the whole path relaxed.
    pub curvature: f64,
    pub action: f64,
    /// Logarithm of the instanton rate times the partition function, for a coupling of one.
    pub log: f64,
}

impl Lifted {
    /// `None` where the action has no maximum in the time.
    pub fn of_path(
        path: &LobattoGoldenRate,
        lift: f64,
        beta: f64,
        log_coupling: f64,
    ) -> Option<Self> {
        let curvature = -path.relaxed_time_curvature?;
        (curvature > 0.0).then(|| Self {
            lift,
            time: beta - path.orbit.tau(),
            curvature,
            action: path.orbit.action(),
            log: path.log_rate_times_zr - 2.0 * log_coupling,
        })
    }

    /// This path as one of a product higher by `shift`.
    pub fn raised(&self, shift: f64) -> Self {
        Self {
            lift: self.lift + shift,
            action: self.action + shift * self.time,
            log: self.log - shift * self.time,
            ..*self
        }
    }

    /// This path with noise in its Hessians. The path itself does not move in first order.
    pub fn changed(&self, change: &HessianChange) -> Self {
        Self {
            log: self.log + change.log,
            curvature: self.curvature - change.time_curvature,
            ..*self
        }
    }

    /// `L` at the time of this path.
    pub fn log_integrand(&self) -> f64 {
        self.log + 0.5 * ln_certified(self.curvature / (2.0 * PI)) + self.lift * self.time
    }

    /// `-S` of the true surfaces.
    fn exponent(&self) -> f64 {
        self.lift * self.time - self.action
    }
}

/// A polynomial of the time in units of the width of the integrand.
#[derive(Clone, Debug)]
pub(super) struct Polynomial {
    origin: f64,
    width: f64,
    coefficients: Vec<f64>,
}

impl Polynomial {
    /// The polynomial with these values and first derivatives at these times. Each row has the
    /// time and then as many of them as are given.
    fn through(points: &[Lifted], rows: &[Vec<f64>]) -> Option<Self> {
        let (origin, width) = (points[0].time, points[0].curvature.sqrt());
        let count = rows.iter().map(Vec::len).sum();
        let mut matrix = Vec::with_capacity(count * count);
        let mut values = Vec::with_capacity(count);
        for (point, row) in points.iter().zip(rows) {
            let x = (point.time - origin) * width;
            for (order, value) in row.iter().enumerate() {
                matrix.extend((0..count).map(|power| derivative(power, order, x)));
                values.push(value / width.powi(order as i32));
            }
        }
        let coefficients = linalg::solve(&matrix, count, &values).ok()?;
        let finite = coefficients.iter().all(|value| value.is_finite());
        finite.then_some(Self {
            origin,
            width,
            coefficients,
        })
    }

    /// The polynomial with `value` at each path.
    pub fn of_values(points: &[Lifted], value: impl Fn(&Lifted) -> Option<f64>) -> Option<Self> {
        let rows: Option<Vec<Vec<f64>>> = points.iter().map(|p| Some(vec![value(p)?])).collect();
        Self::through(points, &rows?)
    }

    /// The derivative of an order at a time.
    pub fn derivative(&self, order: usize, time: f64) -> f64 {
        let x = (time - self.origin) * self.width;
        let terms = self.coefficients.iter().enumerate();
        let sum: f64 = terms.map(|(k, c)| c * derivative(k, order, x)).sum();
        sum * self.width.powi(order as i32)
    }
}

/// The derivative of an order of `x^power`.
fn derivative(power: usize, order: usize, x: f64) -> f64 {
    if power < order {
        return 0.0;
    }
    let factor: f64 = (power - order + 1..=power).map(|k| k as f64).product();
    factor * x.powi((power - order) as i32)
}

/// The leading order at the time where the whole integrand is smallest.
#[derive(Clone, Copy, Debug)]
pub(super) struct HopTime {
    pub time: f64,
    /// As [`Lifted::log`].
    pub log: f64,
    /// First term of the series beyond the leading order.
    pub next_order: f64,
    /// Energy by which the product has to be higher for a path at this time.
    pub lift: f64,
}

/// `None` where the integrand has no minimum within a width of the paths.
pub(super) fn hop_time(points: &[Lifted]) -> Option<HopTime> {
    let exponents: Vec<Vec<f64>> = points
        .iter()
        .map(|point| vec![point.exponent(), point.lift, point.curvature])
        .collect();
    let action = Polynomial::through(points, &exponents)?;
    let factor = Polynomial::of_values(points, |point| {
        Some(point.log_integrand() - point.exponent())
    })?;
    let at =
        |order: usize, time: f64| action.derivative(order, time) + factor.derivative(order, time);
    let width = points[0].curvature.sqrt();
    let [first, last] = ends(points);
    let rises = |time: f64| at(1, time) > 0.0;
    let step = 1.0 / (width * PLACES as f64);
    let count = ((last - first) / step).ceil() as usize + 2 * PLACES;
    let places = (0..count).map(|k| first - 1.0 / width + k as f64 * step);
    let minima = places.filter(|place| !rises(*place) && rises(place + step));
    let away = |place: &f64| (place - points[0].time).abs();
    let place = minima.min_by(|a, b| away(a).total_cmp(&away(b)))?;
    let [mut low, mut high] = [place, place + step];
    for _ in 0..HALVINGS {
        let middle = 0.5 * (low + high);
        if rises(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    let time = 0.5 * (low + high);
    let [second, third, fourth] = [2, 3, 4].map(|order| at(order, time));
    (second > 0.0).then(|| HopTime {
        time,
        log: at(0, time) + 0.5 * ln_certified(2.0 * PI / second),
        next_order: fourth / (8.0 * second * second)
            - 5.0 * third * third / (24.0 * second.powi(3)),
        lift: action.derivative(1, time),
    })
}

fn ends(points: &[Lifted]) -> [f64; 2] {
    let times = || points.iter().map(|point| point.time);
    [
        times().fold(f64::INFINITY, f64::min),
        times().fold(f64::NEG_INFINITY, f64::max),
    ]
}

/// Size of the first term beyond the leading order that the end of the paths gives, from the first
/// path and the one next to it.
///
/// A product that takes the molecule apart holds no path that stays there too long. At the last
/// time the softest fluctuation of a path with that time vanishes as the root of the distance `d`,
/// and the curvature grows as `d^(-1/2)`, so its inverse square is a straight line that ends there.
/// The term is then `1 / (24 curvature d^2)`. The time and this fluctuation cancel each other in
/// the instanton, which stays regular. So where the term is large, the integral over the time
/// alone is further from the rate than the instanton.
pub(super) fn next_order_at_the_end(points: &[Lifted]) -> Option<f64> {
    let (first, others) = points.split_first()?;
    let away = |point: &&Lifted| (point.time - first.time).abs();
    let next = others.iter().min_by(|a, b| away(a).total_cmp(&away(b)))?;
    let ratio = (first.curvature / next.curvature).powi(2);
    let per_width = (ratio - 1.0) / (next.time - first.time) / first.curvature.sqrt();
    Some(per_width * per_width / 24.0).filter(|next| next.is_finite())
}

/// Whether the paths reach to `time`.
pub(super) fn reached(points: &[Lifted], time: f64) -> bool {
    let [first, last] = ends(points);
    let beyond = REACH / points[0].curvature.sqrt();
    (first - beyond..=last + beyond).contains(&time)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Paths of `L(s) = power ln s + a / s + b s`, whose action is `S = -a / s - b s` and whose
    /// integral over the time is a Bessel function.
    fn points(power: f64, a: f64, b: f64, lifts: &[f64]) -> Vec<Lifted> {
        let path = |lift: &f64| {
            let time = (a / (b - lift)).sqrt();
            let curvature = 2.0 * a / time.powi(3);
            let action = -a / time - b * time + lift * time;
            Lifted {
                lift: *lift,
                time,
                curvature,
                action,
                log: power * time.ln() - action - 0.5 * (curvature / (2.0 * PI)).ln(),
            }
        };
        lifts.iter().map(path).collect()
    }

    /// The integral over the time, by a sum on the line at the minimum.
    fn integral(power: f64, a: f64, b: f64) -> f64 {
        let time = (-power + (power * power + 4.0 * a * b).sqrt()) / (2.0 * b);
        let step = 1e-3;
        let sum: f64 = (-40_000..=40_000)
            .map(|k| {
                let t = f64::from(k) * step;
                let square = time * time + t * t;
                let size = 0.5 * power * square.ln() + a * time / square + b * time;
                let phase = power * (t / time).atan() - a * t / square + b * t;
                size.exp() * phase.cos()
            })
            .sum();
        (sum * step).ln()
    }

    #[test]
    fn paths_at_other_times_carry_the_change_of_the_fluctuations() {
        let (power, a, b) = (-2.5, 6.0, 6.0);
        let exact = integral(power, a, b);
        let paths = points(power, a, b, &[0.0, 1.5, 3.0]);
        let alone = hop_time(&paths[..1]).unwrap();
        assert!((alone.log - paths[0].log).abs() < 1e-9 && alone.lift.abs() < 1e-9);
        let found = hop_time(&paths).unwrap();
        let expected = (2.5 + (2.5_f64.powi(2) + 4.0 * a * b).sqrt()) / (2.0 * b);
        assert!((found.time - expected).abs() < 5e-3, "{}", found.time);
        assert!(reached(&paths, found.time));
        let [before, after] = [paths[0].log - exact, found.log - exact];
        assert!(after.abs() < 0.3 * before.abs(), "{before} and {after}");
        let fewer = hop_time(&paths[..2]).unwrap();
        let left = found.next_order.abs() + (found.log - fewer.log).abs();
        assert!(after.abs() < left, "{after} {left}");
    }

    #[test]
    fn a_minimum_far_from_the_paths_is_not_reached() {
        let paths = points(-9.0, 6.0, 6.0, &[0.0, 0.1]);
        assert!(hop_time(&paths).is_none_or(|found| !reached(&paths, found.time)));
    }

    /// Curvatures that grow as the inverse root of the distance to the last time.
    #[test]
    fn the_end_of_the_paths_is_seen_from_two_of_them() {
        let path = |distance: f64| Lifted {
            lift: 0.0,
            time: 100.0 - distance,
            curvature: 0.04 / distance.sqrt(),
            action: 0.0,
            log: 0.0,
        };
        for (distance, others) in [(0.5, [2.0, 9.0]), (40.0, [70.0, 45.0])] {
            let first = path(distance);
            let paths = [first, path(others[0]), path(others[1])];
            let expected = 1.0 / (24.0 * first.curvature * distance * distance);
            let found = next_order_at_the_end(&paths).unwrap();
            assert!((found / expected - 1.0).abs() < 1e-9, "{found} {expected}");
        }
        assert_eq!(next_order_at_the_end(&[path(1.0)]), None);
        let even = Lifted {
            time: 0.0,
            ..path(1.0)
        };
        assert_eq!(next_order_at_the_end(&[path(1.0), even]), Some(0.0));
    }
}
