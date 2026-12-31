//! Minimum and moments of a Gaussian that is cut off by a box.
//!
//! The vertices of the ring are bounded by the projections and by the interval
//! of the electronic flux. With all other nodes integrated out, a branch leaves
//! ```text
//! Z = int_low^high exp(-Q(u)) du,   Q(u) = g.u + u.A.u/2
//! ```
//! over at most four vertices, with the first and second moments of `u`. There
//! is no closed form beyond two variables. Orthant probabilities, for which there
//! is one up to three (Plackett, Biometrika 41, 351 (1954),
//! doi:10.1093/biomet/41.3-4.351), are the special case of a box with one corner.

use super::nested::{pad, window, Nested, Partial, Rules};
use super::Refusal;
use crate::linalg;

/// `Q(u) = g.u + u.A.u/2` on the box `low <= u <= high`.
#[derive(Debug, Clone)]
pub(super) struct BoxedQuadratic {
    /// Row-major.
    pub(super) precision: Vec<f64>,
    pub(super) gradient: Vec<f64>,
    pub(super) low: Vec<f64>,
    pub(super) high: Vec<f64>,
}

/// End of the range of a variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum End {
    Low,
    High,
}

/// A constrained minimum.
#[derive(Debug, Clone)]
pub(super) struct BoxMinimum {
    pub(super) position: Vec<f64>,
    /// The bound on which a variable rests because `Q` pushes against it.
    pub(super) held: Vec<Option<End>>,
}

/// `ln Z`, `<u>` and the row-major covariance of `u`.
#[derive(Debug, Clone)]
pub(super) struct BoxMoments {
    pub(super) ln_value: f64,
    pub(super) mean: Vec<f64>,
    pub(super) covariance: Vec<f64>,
}

impl BoxedQuadratic {
    pub(super) fn len(&self) -> usize {
        self.gradient.len()
    }

    fn slope(&self, u: &[f64]) -> Vec<f64> {
        let n = self.len();
        (0..n)
            .map(|i| {
                self.gradient[i]
                    + (0..n)
                        .map(|j| self.precision[i * n + j] * u[j])
                        .sum::<f64>()
            })
            .collect()
    }

    /// `Q(u)`.
    pub(super) fn value(&self, u: &[f64]) -> f64 {
        let twice: f64 = self
            .slope(u)
            .iter()
            .zip(&self.gradient)
            .zip(u)
            .map(|((s, g), x)| (s + g) * x)
            .sum();
        0.5 * twice
    }

    fn block(&self, rows: &[usize], columns: &[usize]) -> Vec<f64> {
        let n = self.len();
        rows.iter()
            .flat_map(|&i| columns.iter().map(move |&j| self.precision[i * n + j]))
            .collect()
    }

    /// Constrained minimum that is reached from the point of the box closest to
    /// `u = 0` by a primal active-set iteration. A variable that starts on a bound
    /// with an outward slope stays there, so a second minimum elsewhere in the box
    /// is not entered.
    ///
    /// `None` when `Q` is not convex in the variables that are not held.
    pub(super) fn minimum(&self) -> Option<BoxMinimum> {
        let n = self.len();
        let mut position: Vec<f64> = (0..n)
            .map(|i| 0.0_f64.max(self.low[i]).min(self.high[i]))
            .collect();
        let slope = self.slope(&position);
        let mut held: Vec<Option<End>> = (0..n)
            .map(|i| {
                if position[i] == self.low[i] && slope[i] > 0.0 {
                    Some(End::Low)
                } else if position[i] == self.high[i] && slope[i] < 0.0 {
                    Some(End::High)
                } else {
                    None
                }
            })
            .collect();
        // A strictly convex problem visits every set of held variables at most once.
        for _ in 0..3_usize.pow(n as u32) + 1 {
            let free: Vec<usize> = (0..n).filter(|&i| held[i].is_none()).collect();
            let slope = self.slope(&position);
            let factor = linalg::factor_spd(&self.block(&free, &free), free.len()).ok()?;
            let rhs: Vec<f64> = free.iter().map(|&i| -slope[i]).collect();
            let step = linalg::solve_spd(&factor, &rhs).ok()?;
            let mut length = 1.0;
            let mut hit = None;
            for (&i, &d) in free.iter().zip(&step) {
                let (end, bound) = if d < 0.0 {
                    (End::Low, self.low[i])
                } else {
                    (End::High, self.high[i])
                };
                let room = bound - position[i];
                if d.abs() * length > room.abs() {
                    length = room / d;
                    hit = Some((i, end, bound));
                }
            }
            for (&i, d) in free.iter().zip(&step) {
                position[i] += length * d;
            }
            if let Some((i, end, bound)) = hit {
                position[i] = bound;
                held[i] = Some(end);
                continue;
            }
            let slope = self.slope(&position);
            let inward = |i: usize| match held[i] {
                Some(End::Low) => -slope[i],
                Some(End::High) => slope[i],
                None => 0.0,
            };
            let release = (0..n)
                .filter(|&i| inward(i) > 0.0)
                .max_by(|&a, &b| inward(a).total_cmp(&inward(b)));
            match release {
                Some(i) => held[i] = None,
                None => return Some(BoxMinimum { position, held }),
            }
        }
        None
    }

    /// `Z` with its first and second moments.
    ///
    /// The integral is that of the whole box when `Q` is convex, or when the variables
    /// in which it is not have two bounds. Otherwise the range of a held variable ends
    /// where `Q` stops rising, and only the excess over the integrand at this end
    /// counts. What lies below belongs to the path behind the barrier.
    pub(super) fn moments(&self, rules: &Rules) -> Result<BoxMoments, Refusal> {
        let n = self.len();
        let convex = linalg::factor_spd(&self.precision, n).is_ok();
        if !convex {
            let interval = (0..n).find(|&i| self.high[i] - self.low[i] < f64::INFINITY);
            if let Some(v) = interval {
                return self.swept(v, rules);
            }
        }
        let BoxMinimum { position, held } = self.minimum().ok_or(Refusal::Unstable)?;
        let mut gradient = self.slope(&position);
        for (g, end) in gradient.iter_mut().zip(&held) {
            if end.is_none() {
                *g = 0.0;
            }
        }
        let mut centred = Self {
            precision: self.precision.clone(),
            gradient,
            low: (0..n).map(|i| self.low[i] - position[i]).collect(),
            high: (0..n).map(|i| self.high[i] - position[i]).collect(),
        };
        let widths = if convex {
            centred.windows(&held)?
        } else {
            centred.barriers(&held)?
        };
        for (i, width) in widths.into_iter().enumerate() {
            match held[i] {
                Some(End::Low) => centred.high[i] = centred.high[i].min(width),
                Some(End::High) => centred.low[i] = centred.low[i].max(-width),
                None => {}
            }
        }
        let mut moments = centred.centred_moments(&held, !convex, rules)?;
        moments.ln_value -= self.value(&position);
        for (m, p) in moments.mean.iter_mut().zip(&position) {
            *m += p;
        }
        Ok(moments)
    }

    /// Moments with the variable `v` integrated over its whole interval and the others
    /// around their own minimum for each of its values.
    fn swept(&self, v: usize, rules: &Rules) -> Result<BoxMoments, Refusal> {
        let n = self.len();
        let others: Vec<usize> = (0..n).filter(|&i| i != v).collect();
        let pick = |values: &[f64]| -> Vec<f64> { others.iter().map(|&i| values[i]).collect() };
        let coupling = self.block(&[v], &others);
        let (slope, curvature) = (self.gradient[v], self.precision[v * (n + 1)]);
        let mut slices = Vec::new();
        for (t, weight) in rules.nodes((self.low[v], self.high[v]), slope, curvature) {
            let mut rest = Self {
                precision: self.block(&others, &others),
                gradient: pick(&self.gradient),
                low: pick(&self.low),
                high: pick(&self.high),
            };
            for (g, c) in rest.gradient.iter_mut().zip(&coupling) {
                *g += c * t;
            }
            let inside = rest.moments(rules)?;
            let ln_weight = rgsafemath_core::ln_certified(weight) + inside.ln_value
                - (slope + 0.5 * curvature * t) * t;
            let mut mean = inside.mean;
            mean.insert(v, t);
            slices.push((ln_weight, mean, inside.covariance));
        }
        let largest = slices
            .iter()
            .fold(f64::NEG_INFINITY, |m, (ln_weight, ..)| m.max(*ln_weight));
        let mut value = 0.0;
        let mut mean = vec![0.0; n];
        for (ln_weight, at, _) in &mut slices {
            *ln_weight = rgsafemath_core::exp_certified(*ln_weight - largest);
            value += *ln_weight;
            for (m, x) in mean.iter_mut().zip(at) {
                *m += *ln_weight * *x;
            }
        }
        if !(value > 0.0 && value.is_finite()) {
            return Err(Refusal::Unstable);
        }
        for m in &mut mean {
            *m /= value;
        }
        let mut covariance = vec![0.0; n * n];
        for (weight, at, inside) in &slices {
            let share = weight / value;
            for i in 0..n {
                for j in 0..n {
                    covariance[i * n + j] += share * (at[i] - mean[i]) * (at[j] - mean[j]);
                }
            }
            for (a, &i) in others.iter().enumerate() {
                for (b, &j) in others.iter().enumerate() {
                    covariance[i * n + j] += share * inside[a * others.len() + b];
                }
            }
        }
        Ok(BoxMoments {
            ln_value: largest + rgsafemath_core::ln_certified(value),
            mean,
            covariance,
        })
    }

    /// Distances from the bound at which a convex `Q` makes the integrand negligible, for
    /// all held variables. Every other entry is infinite.
    fn windows(&self, held: &[Option<End>]) -> Result<Vec<f64>, Refusal> {
        let n = self.len();
        (0..n)
            .map(|i| {
                if held[i].is_none() {
                    return Ok(f64::INFINITY);
                }
                let others: Vec<usize> = (0..n).filter(|&j| j != i).collect();
                Ok(window(
                    self.gradient[i].abs(),
                    self.complement(&[i], &others)?[0],
                ))
            })
            .collect()
    }

    /// Distances from the bound at which the integral of a held variable ends when `Q`
    /// is not convex.
    ///
    /// `Q` rises from the bound into the box. With the free variables relaxed it may
    /// be concave in that direction. It then has a maximum behind the bound, at the
    /// distance of its slope over its curvature, and falls again. That maximum is
    /// the barrier to another minimum of the action, which is a path of its own.
    fn barriers(&self, held: &[Option<End>]) -> Result<Vec<f64>, Refusal> {
        let n = self.len();
        let (bound, free): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| held[i].is_some());
        let k = bound.len();
        // Coordinates that grow into the box.
        let inward: Vec<f64> = bound
            .iter()
            .map(|&i| if held[i] == Some(End::Low) { 1.0 } else { -1.0 })
            .collect();
        let slope: Vec<f64> = bound.iter().map(|&i| self.gradient[i].abs()).collect();
        let mut relaxed = self.complement(&bound, &free)?;
        for a in 0..k {
            for b in 0..k {
                relaxed[a * k + b] *= inward[a] * inward[b];
            }
        }
        let single: Vec<f64> = (0..k)
            .map(|a| {
                let curvature = relaxed[a * (k + 1)];
                if curvature < 0.0 {
                    window(slope[a], 0.0).min(-slope[a] / curvature)
                } else {
                    window(slope[a], curvature)
                }
            })
            .collect();
        // All slopes point into the box up to this fraction of the distances.
        let common = (0..k)
            .map(|a| {
                let bend: f64 = (0..k).map(|b| relaxed[a * k + b] * single[b]).sum();
                if bend < 0.0 {
                    -slope[a] / bend
                } else {
                    1.0
                }
            })
            .fold(1.0, f64::min);
        let mut out = vec![f64::INFINITY; n];
        for (&i, width) in bound.iter().zip(single) {
            out[i] = common * width;
        }
        Ok(out)
    }

    /// Row-major `A_rr^{-1} A_rc`.
    fn response(&self, rows: &[usize], columns: &[usize]) -> Result<Vec<f64>, Refusal> {
        let factor = linalg::factor_spd(&self.block(rows, rows), rows.len())?;
        let mut out = vec![0.0; rows.len() * columns.len()];
        for (c, &j) in columns.iter().enumerate() {
            let solved = linalg::solve_spd(&factor, &self.block(rows, &[j]))?;
            for (r, v) in solved.into_iter().enumerate() {
                out[r * columns.len() + c] = v;
            }
        }
        Ok(out)
    }

    /// Precision of the variables `kept` with the variables `others` integrated
    /// without bounds.
    pub(super) fn complement(&self, kept: &[usize], others: &[usize]) -> Result<Vec<f64>, Refusal> {
        let n = self.len();
        let k = kept.len();
        let response = self.response(others, kept)?;
        let mut out = self.block(kept, kept);
        for (a, &i) in kept.iter().enumerate() {
            for b in 0..k {
                out[a * k + b] -= others
                    .iter()
                    .enumerate()
                    .map(|(r, &j)| self.precision[i * n + j] * response[r * k + b])
                    .sum::<f64>();
            }
        }
        Ok(out)
    }

    /// Moments when the constrained minimum is `u = 0` with `Q = 0`. With `excess`
    /// the ranges of the held variables end at barriers.
    fn centred_moments(
        &self,
        held: &[Option<End>],
        excess: bool,
        rules: &Rules,
    ) -> Result<BoxMoments, Refusal> {
        let n = self.len();
        let (bound, free): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| held[i].is_some());

        // A free variable never reaches a bound that is farther away than its
        // own spread and the pull of the held variables. It is integrated in
        // closed form.
        let pull = self.response(&free, &bound)?;
        let mut outer = bound.clone();
        let mut inner = Vec::new();
        for (f, &i) in free.iter().enumerate() {
            let others: Vec<usize> = free.iter().copied().filter(|&j| j != i).collect();
            let far = window(0.0, self.complement(&[i], &others)?[0])
                + bound
                    .iter()
                    .enumerate()
                    .map(|(b, &j)| pull[f * bound.len() + b].abs() * (self.high[j] - self.low[j]))
                    .sum::<f64>();
            if self.low[i] < -far && self.high[i] > far {
                inner.push(i);
            } else {
                outer.push(i);
            }
        }

        let m = outer.len();
        let response = self.response(&inner, &outer)?;
        let complement = self.complement(&outer, &inner)?;
        let mut reduced = self.clone();
        for (a, &i) in outer.iter().enumerate() {
            for (b, &j) in outer.iter().enumerate() {
                reduced.precision[i * n + j] = complement[a * m + b];
            }
        }
        let nested = Nested {
            form: &reduced,
            held,
            excess,
            rules,
        };
        let mut moments = Partial::unit();
        for level in nested.levels(&outer)? {
            moments.join(&nested.integrate(&level, &pad(&self.gradient))?);
        }

        let factor = linalg::factor_spd(&self.block(&inner, &inner), inner.len())?;
        let ln_value = rgsafemath_core::ln_certified(moments.value) - moments.offset
            + 0.5
                * (inner.len() as f64 * rgsafemath_core::ln_certified(std::f64::consts::TAU)
                    - factor.log_det());
        let mut mean = moments.mean[..n].to_vec();
        for (r, &i) in inner.iter().enumerate() {
            mean[i] = -(0..m)
                .map(|b| response[r * m + b] * moments.mean[outer[b]])
                .sum::<f64>();
        }
        let mut covariance = vec![0.0; n * n];
        for &i in &outer {
            for &j in &outer {
                covariance[i * n + j] = moments.second[i][j] - moments.mean[i] * moments.mean[j];
            }
        }
        for (r, &i) in inner.iter().enumerate() {
            for &j in &outer {
                let value = -(0..m)
                    .map(|b| response[r * m + b] * covariance[outer[b] * n + j])
                    .sum::<f64>();
                covariance[i * n + j] = value;
                covariance[j * n + i] = value;
            }
        }
        for (c, &j) in inner.iter().enumerate() {
            let mut column = vec![0.0; inner.len()];
            column[c] = 1.0;
            let own = linalg::solve_spd(&factor, &column)?;
            for (r, &i) in inner.iter().enumerate() {
                covariance[i * n + j] = own[r]
                    - (0..m)
                        .map(|b| response[r * m + b] * covariance[outer[b] * n + j])
                        .sum::<f64>();
            }
        }
        Ok(BoxMoments {
            ln_value,
            mean,
            covariance,
        })
    }
}
