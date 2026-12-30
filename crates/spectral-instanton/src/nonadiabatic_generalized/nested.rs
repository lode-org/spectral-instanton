//! Nested product rule for a Gaussian on a box.
//!
//! The minimum of the quadratic form is at the origin, or on the bounds of the held
//! variables. Every integral ends where the integrand is below the rounding error.

use super::boundary::{BoxedQuadratic, End};
use super::Refusal;
use crate::error::SiError;
use crate::quad::{gauss_legendre_rule, QuadratureRule};
use rgsafemath_core::exp_certified;

/// Largest number of bounded vertices.
const MAX: usize = 4;

/// Drop of `Q` at the edge of an integration window. `exp(-36)` is `2e-16`.
const DROP: f64 = 36.0;

/// Gauss--Legendre rules for the exponential of a quadratic function.
///
/// The error of `n` nodes is `n!^4 / ((2n+1) (2n)!^3)` times the derivative of
/// order `2n`. The two limits keep it at the rounding error.
pub(super) struct Rules {
    /// Up to 2 standard deviations and a drop of 4 of the linear term.
    short: QuadratureRule,
    /// Up to 22 standard deviations.
    long: QuadratureRule,
}

impl Rules {
    pub(super) fn new() -> Result<Self, SiError> {
        Ok(Self {
            short: gauss_legendre_rule(12)?,
            long: gauss_legendre_rule(40)?,
        })
    }

    /// Nodes and weights between `start` and `end` for `exp(-q)`, where `q` has at
    /// most this slope and this curvature.
    pub(super) fn nodes(
        &self,
        (start, end): (f64, f64),
        slope: f64,
        curvature: f64,
    ) -> impl Iterator<Item = (f64, f64)> + '_ {
        let deviations = (end - start) * curvature.abs().sqrt();
        let short = deviations <= 2.0 && (end - start) * slope.abs() <= 4.0;
        let (rule, panels) = if short {
            (&self.short, 1.0)
        } else {
            (&self.long, (deviations / 22.0).ceil().max(1.0))
        };
        let half = 0.5 * (end - start) / panels;
        (0..panels as usize).flat_map(move |panel| {
            let centre = start + (2 * panel + 1) as f64 * half;
            let pairs = rule.nodes.iter().zip(&rule.weights);
            pairs.map(move |(x, w)| (centre + half * x, half * w))
        })
    }
}

/// Nested product rule, one dimension for every variable that can reach a bound.
pub(super) struct Nested<'a> {
    pub(super) form: &'a BoxedQuadratic,
    pub(super) held: &'a [Option<End>],
    /// Whether only the excess over the integrand at the end of its range counts for
    /// a held variable.
    ///
    /// What lies below belongs to the path behind the barrier. The integral then
    /// goes to zero with the height of the barrier.
    pub(super) excess: bool,
    pub(super) rules: &'a Rules,
}

/// One variable and the groups that are left when it is fixed.
pub(super) struct Level {
    /// All variables of the group, the integrated one first.
    group: Vec<usize>,
    /// Precision of the first variable with the others of its group free.
    precision: f64,
    inner: Vec<Level>,
}

impl Nested<'_> {
    /// Groups of variables that the precision couples.
    fn groups(&self, variables: &[usize]) -> Vec<Vec<usize>> {
        let n = self.form.len();
        let mut left = variables.to_vec();
        let mut out = Vec::new();
        while !left.is_empty() {
            let mut group = vec![left.remove(0)];
            let mut next = 0;
            while next < group.len() {
                let i = group[next];
                left.retain(|&j| {
                    let coupled = self.form.precision[i * n + j] != 0.0;
                    if coupled {
                        group.push(j);
                    }
                    !coupled
                });
                next += 1;
            }
            out.push(group);
        }
        out
    }

    /// Variables of a group that may be integrated last, each with the others.
    ///
    /// A window of a free variable depends on the held ones, so those are
    /// integrated around it.
    fn choices(&self, group: &[usize]) -> Vec<(usize, Vec<usize>)> {
        let any_held = group.iter().any(|&i| self.held[i].is_some());
        group
            .iter()
            .copied()
            .filter(|&i| self.held[i].is_some() || !any_held)
            .map(|i| (i, group.iter().copied().filter(|&j| j != i).collect()))
            .collect()
    }

    /// Smallest number of nested integrals over `variables`.
    fn depth(&self, variables: &[usize]) -> usize {
        self.groups(variables)
            .iter()
            .filter_map(|group| {
                let choices = self.choices(group);
                choices.iter().map(|(_, rest)| 1 + self.depth(rest)).min()
            })
            .max()
            .unwrap_or(0)
    }

    /// Order of integration with the smallest depth, one tree for every group.
    ///
    /// With both projection vertices fixed, the two flux vertices separate.
    pub(super) fn levels(&self, variables: &[usize]) -> Result<Vec<Level>, Refusal> {
        let mut out = Vec::new();
        for group in self.groups(variables) {
            let choices = self.choices(&group);
            let Some((first, rest)) = choices.into_iter().min_by_key(|(_, rest)| self.depth(rest))
            else {
                continue;
            };
            out.push(Level {
                precision: if self.held[first].is_some() {
                    0.0
                } else {
                    self.form.complement(&[first], &rest)?[0]
                },
                inner: self.levels(&rest)?,
                group: std::iter::once(first).chain(rest).collect(),
            });
        }
        Ok(out)
    }

    /// Constrained minimum of a group for the linear terms `linear`, with the
    /// held variables on their bounds. It only places the integration windows.
    fn group_minimum(&self, group: &[usize], linear: &[f64; MAX]) -> [f64; MAX] {
        let form = self.form;
        let n = form.len();
        let mut y = [0.0; MAX];
        for _ in 0..200 {
            let mut change = 0.0_f64;
            for &i in group.iter().filter(|&&i| self.held[i].is_none()) {
                let stiffness = form.precision[i * n + i];
                let pull: f64 = linear[i]
                    + group
                        .iter()
                        .filter(|&&j| j != i)
                        .map(|&j| form.precision[i * n + j] * y[j])
                        .sum::<f64>();
                let new = (-pull / stiffness).clamp(form.low[i], form.high[i]);
                change = change.max((new - y[i]).abs() * stiffness.sqrt());
                y[i] = new;
            }
            if group.len() == 1 || change < 1e-8 {
                break;
            }
        }
        y
    }

    /// Integral over the first variable of a level and the levels inside it.
    pub(super) fn integrate(&self, level: &Level, linear: &[f64; MAX]) -> Result<Partial, Refusal> {
        let form = self.form;
        let n = form.len();
        let (v, rest) = (level.group[0], &level.group[1..]);
        let y = self.group_minimum(&level.group, linear);
        let mut offset = 0.0;
        let mut slope = 0.0;
        for &i in &level.group {
            let force: f64 = level
                .group
                .iter()
                .map(|&j| form.precision[i * n + j] * y[j])
                .sum();
            offset += (linear[i] + 0.5 * force) * y[i];
            if i == v {
                slope = linear[i] + force;
            }
        }
        let stiffness = form.precision[v * n + v];
        let (start, end) = if self.held[v].is_some() {
            (form.low[v], form.high[v])
        } else {
            let below = window((-slope).max(0.0), level.precision);
            let above = window(slope.max(0.0), level.precision);
            (
                form.low[v].max(y[v] - below),
                form.high[v].min(y[v] + above),
            )
        };
        if !(start.is_finite() && end.is_finite()) {
            return Err(Refusal::Unstable);
        }
        let slice = |t: f64| -> Result<Partial, Refusal> {
            let mut inside = Partial::unit();
            for inner in &level.inner {
                let mut shifted = *linear;
                for &j in &inner.group {
                    shifted[j] += form.precision[v * n + j] * t;
                }
                inside.join(&self.integrate(inner, &shifted)?);
            }
            let exponent = (linear[v] + 0.5 * stiffness * t) * t + inside.offset - offset;
            inside.value *= exp_certified(-exponent);
            Ok(inside)
        };
        let below = match self.held[v].filter(|_| self.excess) {
            Some(End::Low) => Some(slice(end)?),
            Some(End::High) => Some(slice(start)?),
            None => None,
        };
        let mut out = Partial {
            offset,
            value: 0.0,
            mean: [0.0; MAX],
            second: [[0.0; MAX]; MAX],
        };
        for (t, weight) in self.rules.nodes((start, end), slope, stiffness) {
            out.add((v, t), rest, weight, &slice(t)?);
            if let Some(below) = &below {
                out.add((v, t), rest, -weight, below);
            }
        }
        out.normalise(&level.group)?;
        Ok(out)
    }
}

/// `exp(offset) int exp(-Q)` over some variables, with normalised moments.
pub(super) struct Partial {
    pub(super) offset: f64,
    pub(super) value: f64,
    pub(super) mean: [f64; MAX],
    pub(super) second: [[f64; MAX]; MAX],
}

impl Partial {
    pub(super) fn unit() -> Self {
        Self {
            offset: 0.0,
            value: 1.0,
            mean: [0.0; MAX],
            second: [[0.0; MAX]; MAX],
        }
    }

    /// Product with a factor over other variables.
    pub(super) fn join(&mut self, other: &Self) {
        self.offset += other.offset;
        self.value *= other.value;
        for i in 0..MAX {
            for j in 0..MAX {
                self.second[i][j] += other.second[i][j]
                    + self.mean[i] * other.mean[j]
                    + other.mean[i] * self.mean[j];
            }
        }
        for i in 0..MAX {
            self.mean[i] += other.mean[i];
        }
    }

    /// Add `weight` times an integral over the variables `rest` at `u_v = t`. The
    /// moments of the sum are not normalised.
    fn add(&mut self, (v, t): (usize, f64), rest: &[usize], weight: f64, slice: &Self) {
        let weight = weight * slice.value;
        self.value += weight;
        self.mean[v] += weight * t;
        self.second[v][v] += weight * t * t;
        for &i in rest {
            self.mean[i] += weight * slice.mean[i];
            self.second[v][i] += weight * t * slice.mean[i];
            self.second[i][v] = self.second[v][i];
            for &j in rest {
                self.second[i][j] += weight * slice.second[i][j];
            }
        }
    }

    /// Divide the moments of the variables `group` by the value. A value of zero
    /// is that of a held variable with its barrier at the bound.
    fn normalise(&mut self, group: &[usize]) -> Result<(), Refusal> {
        if !(self.value >= 0.0 && self.value.is_finite()) {
            return Err(Refusal::Unstable);
        }
        let scale = if self.value > 0.0 {
            self.value.recip()
        } else {
            0.0
        };
        for &i in group {
            self.mean[i] *= scale;
            for &j in group {
                self.second[i][j] *= scale;
            }
        }
        Ok(())
    }
}

/// Distance at which `slope w + precision w^2 / 2` has grown to [`DROP`].
pub(super) fn window(slope: f64, precision: f64) -> f64 {
    2.0 * DROP / (slope + (slope * slope + 2.0 * DROP * precision).sqrt())
}

pub(super) fn pad(values: &[f64]) -> [f64; MAX] {
    let mut out = [0.0; MAX];
    out[..values.len()].copy_from_slice(values);
    out
}
