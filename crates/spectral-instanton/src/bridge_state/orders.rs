//! The next order in `hbar` of the integrals over the real time and over the points of a closed
//! path, both as a change of `ln k`.

use rgsafemath_core::exact_sum_f64;

use super::ring::{ClosedPath, Ring, Smooth, Surface, DIRECT};
use crate::error::SiError;
use crate::linalg;

/// Step of the time over the shorter one of the two pieces, and over the width of the integral.
const TIME_STEP: [f64; 2] = [0.08, 0.3];

/// Sum of some terms, and the sum of their sizes.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Order {
    pub value: f64,
    pub size: f64,
}

impl Order {
    fn of(terms: &[f64]) -> Self {
        let sizes: Vec<f64> = terms.iter().map(|term| term.abs()).collect();
        Self {
            value: exact_sum_f64(terms),
            size: exact_sum_f64(&sizes),
        }
    }
}

/// The order after steepest descent of the integral over the time that moves between two pieces.
pub(crate) fn over_time<S: Surface>(
    ring: &Ring<'_, S>,
    pieces: &[usize],
    path: &ClosedPath,
    [from, to]: [usize; 2],
) -> Result<Order, SiError> {
    let a = -path
        .curvature
        .ok_or_else(|| SiError::runtime("the time of this path does not move"))?;
    let h = (TIME_STEP[0] * path.times[from].min(path.times[to])).min(TIME_STEP[1] / a.sqrt());
    let mut action = [path.action; 7];
    let mut fluctuations = [0.5 * path.log_determinant; 7];
    for sign in [1.0, -1.0] {
        let mut start = path.x.clone();
        for k in 1..=3 {
            let mut times = path.times.clone();
            times[from] -= sign * f64::from(k) * h;
            times[to] += sign * f64::from(k) * h;
            let moved = ring.solve(pieces, None, &start, &times)?;
            let place = (3 + sign as i32 * k) as usize;
            action[place] = moved.action;
            fluctuations[place] = 0.5 * moved.log_determinant;
            start = moved.x;
        }
    }
    let difference = |values: &[f64; 7], weights: [f64; 7], over: f64| {
        let parts: Vec<f64> = values.iter().zip(weights).map(|(v, w)| v * w).collect();
        exact_sum_f64(&parts) / over
    };
    let third = difference(
        &action,
        [1.0, -8.0, 13.0, 0.0, -13.0, 8.0, -1.0],
        8.0 * h.powi(3),
    );
    let fourth = difference(
        &action,
        [-1.0, 12.0, -39.0, 56.0, -39.0, 12.0, -1.0],
        6.0 * h.powi(4),
    );
    let first = difference(
        &fluctuations,
        [-1.0, 9.0, -45.0, 0.0, 45.0, -9.0, 1.0],
        60.0 * h,
    );
    let second = difference(
        &fluctuations,
        [2.0, -27.0, 270.0, -490.0, 270.0, -27.0, 2.0],
        180.0 * h * h,
    );
    Ok(Order::of(&[
        -fourth / (8.0 * a * a),
        -5.0 * third * third / (24.0 * a.powi(3)),
        second / (2.0 * a),
        first * third / (2.0 * a * a),
        -first * first / (2.0 * a),
    ]))
}

/// The covariance of all points of a path, row-major.
pub(crate) fn covariance<S: Surface>(
    ring: &Ring<'_, S>,
    pieces: &[usize],
    path: &ClosedPath,
) -> Result<Vec<f64>, SiError> {
    let size = path.x.len();
    linalg::solve_columns(&ring.hessian(pieces, path), size, &linalg::eye(size), size)
}

/// The covariance of one point of a path, row-major. `None` where the action of the path is not the
/// least one among the paths around it.
pub(crate) fn spread_at<S: Surface>(
    ring: &Ring<'_, S>,
    pieces: &[usize],
    path: &ClosedPath,
    point: usize,
) -> Option<Vec<f64>> {
    let (d, size) = (ring.dimension, path.x.len());
    let factor = linalg::factor_spd(&ring.hessian(pieces, path), size).ok()?;
    let own = point * d..(point + 1) * d;
    let mut spread = Vec::with_capacity(d * d);
    for k in own.clone() {
        let mut unit = vec![0.0; size];
        unit[k] = 1.0;
        spread.extend_from_slice(&linalg::solve_spd(&factor, &unit).ok()?[own.clone()]);
    }
    Some(spread)
}

/// The covariance of the hop of an inverted path between two states. Its two changes of the state
/// are apart along the imaginary axis of the coordinates, so their distance has the largest action
/// among the paths around it, and so have the points on the state with the negative time. `None`
/// for any other path.
pub(crate) fn inverted_spread<S: Surface>(
    ring: &Ring<'_, S>,
    path: &ClosedPath,
) -> Option<Vec<f64>> {
    let (d, size) = (ring.dimension, path.x.len());
    let hessian = ring.hessian(&DIRECT, path);
    let hop = ring.end_of(&DIRECT, 0);
    let ends: Vec<usize> = (0..d).chain(hop * d..(hop + 1) * d).collect();
    let mut left: Vec<f64> = (ends.iter())
        .flat_map(|&row| ends.iter().map(move |column| (row, column)))
        .map(|(row, column)| hessian[row * size + column])
        .collect();
    for (inside, time) in [(1..hop, path.times[0]), (hop + 1..size / d, path.times[1])] {
        let inside: Vec<usize> = (inside.start * d..inside.end * d).collect();
        let own: Vec<f64> = (inside.iter())
            .flat_map(|&row| inside.iter().map(move |column| (row, column)))
            .map(|(row, column)| time.signum() * hessian[row * size + column])
            .collect();
        let factor = linalg::factor_spd(&own, inside.len()).ok()?;
        for (j, column) in ends.iter().enumerate() {
            let side: Vec<f64> = inside.iter().map(|k| hessian[k * size + column]).collect();
            let solved = linalg::solve_spd(&factor, &side).ok()?;
            for (i, row) in ends.iter().enumerate() {
                let parts = inside
                    .iter()
                    .zip(&solved)
                    .map(|(k, x)| hessian[row * size + k] * x);
                left[i * 2 * d + j] -= time.signum() * parts.sum::<f64>();
            }
        }
    }
    // Along the mean of both changes and along half of their distance, which do not mix.
    let along = |sign: f64, of_all: f64| {
        let matrix: Vec<f64> = (0..d * d)
            .map(|cell| {
                let (i, j) = (cell / d, cell % d);
                let same = left[i * 2 * d + j] + left[(d + i) * 2 * d + d + j];
                let mixed = left[i * 2 * d + d + j] + left[(d + i) * 2 * d + j];
                of_all * (same + sign * mixed)
            })
            .collect();
        linalg::factor_spd(&matrix, d).ok()
    };
    let parts = [along(1.0, 1.0)?, along(-1.0, -1.0)?];
    let mut spread = Vec::with_capacity(d * d);
    for k in 0..d {
        let mut unit = vec![0.0; d];
        unit[k] = 1.0;
        let [mean, distance] = parts
            .each_ref()
            .map(|factor| linalg::solve_spd(factor, &unit).ok());
        spread.extend(mean?.iter().zip(&distance?).map(|(a, b)| a + b));
    }
    Some(spread)
}

/// The terms with two loops from the third and the fourth derivatives of the surfaces, at fixed
/// times. Zero for quadratic surfaces.
pub(crate) fn over_points<S: Smooth>(
    ring: &Ring<'_, S>,
    pieces: &[usize],
    path: &ClosedPath,
    covariance: &[f64],
) -> Result<f64, SiError> {
    let (d, inner) = (ring.dimension, ring.degree - 1);
    let size = path.x.len();
    let mut covariance = covariance.to_vec();
    let stiffness: Vec<f64> = (0..inner * inner)
        .map(|k| {
            let (a, b) = (1 + k / inner, 1 + k % inner);
            ring.stiffness[a * (ring.degree + 1) + b]
        })
        .collect();
    let free = linalg::solve_columns(&stiffness, inner, &linalg::eye(inner), inner)?;
    let mut thirds = Vec::new();
    let mut fourths = Vec::new();
    let mut points = Vec::new();
    for element in ring.elements(pieces) {
        let length = element.share * path.times[element.piece];
        // An element has the free motion inside of it only as far as its degree goes.
        let place = |a: usize| 0.5 * length * (1.0 + ring.nodes[1 + a]);
        for a in 0..inner {
            for b in 0..inner {
                let (early, late) = (place(a).min(place(b)), place(a).max(place(b)));
                let missed = early * (length - late) / length - 0.5 * length * free[a * inner + b];
                let [row, column] = [a, b].map(|k| element.points[1 + k] * d);
                for i in 0..d {
                    covariance[(row + i) * size + column + i] += missed;
                }
            }
        }
        for (point, weight) in element.points.iter().zip(&ring.weights) {
            let [third, fourth] =
                ring.surfaces[element.surface].higher(&path.x[point * d..(point + 1) * d]);
            let weight = 0.5 * length * weight;
            thirds.push(third.iter().map(|value| weight * value).collect::<Vec<_>>());
            fourths.push(
                fourth
                    .iter()
                    .map(|value| weight * value)
                    .collect::<Vec<_>>(),
            );
            points.push(*point);
        }
    }
    let flat = |values: &[Vec<f64>]| values.iter().flatten().all(|value| *value == 0.0);
    if flat(&thirds) && flat(&fourths) {
        return Ok(0.0);
    }
    let green = |a: usize, i: usize, b: usize, j: usize| {
        covariance[(points[a] * d + i) * size + points[b] * d + j]
    };
    let n = points.len();
    let mut terms = Vec::with_capacity(n * n + n);
    // Each third derivative with its own loop.
    let mut tadpoles = vec![0.0; n * d];
    for a in 0..n {
        let own: Vec<f64> = (0..d * d).map(|k| green(a, k / d, a, k % d)).collect();
        for i in 0..d * d {
            for j in 0..d * d {
                terms.push(-0.125 * fourths[a][i * d * d + j] * own[i] * own[j]);
            }
            for k in 0..d {
                tadpoles[a * d + k] += thirds[a][i * d + k] * own[i];
            }
        }
    }
    let mut turned = vec![0.0; d * d * d];
    for a in 0..n {
        for b in 0..n {
            let own: Vec<f64> = (0..d * d).map(|k| green(a, k / d, b, k % d)).collect();
            for i in 0..d {
                for j in 0..d {
                    terms.push(0.125 * tadpoles[a * d + i] * own[i * d + j] * tadpoles[b * d + j]);
                }
            }
            // The three indices of the one after the other.
            turned.copy_from_slice(&thirds[a]);
            for _ in 0..3 {
                let mut next = vec![0.0; d * d * d];
                for i in 0..d {
                    for rest in 0..d * d {
                        let value = turned[i * d * d + rest];
                        for j in 0..d {
                            next[rest * d + j] += value * own[i * d + j];
                        }
                    }
                }
                turned = next;
            }
            let parts = turned.iter().zip(&thirds[b]).map(|(x, y)| x * y);
            terms.push(parts.sum::<f64>() / 12.0);
        }
    }
    Ok(exact_sum_f64(&terms))
}
