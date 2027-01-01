//! Golden-rule rate between two states that couple only through a third one, the bridge.
//!
//! The rate is of second order in each of the two couplings. Ansari, Trenins and Richardson,
//! "Uniform instanton theory for bridge-mediated nonadiabatic tunneling" (arXiv:2610.03462),
//! write it as an integral over the real time `t` and over the two times `t'` and `t''` that a
//! closed path spends on the bridge:
//! ```text
//! k Z_R = int_0^inf dt' int_0^inf dt'' W(t', t''),    hbar = 1
//! W     = sqrt(2 pi) (D_RB D_BP)^2 exp(-S) / sqrt(-S_tt det(M - 1))
//! ```
//! `S` is the action of the path with these two times, `M` its stability matrix and `S_tt` the
//! second derivative by the split of the other time between the reactant and the product. The
//! paper takes the integral over the bridge times by steepest descent, or from the exponent to
//! second order. Here it is a quadrature with a path at each node, so that one formula holds for
//! a bridge below, at and above the crossing of the two outer states. That and the next order in
//! `hbar` are not in the paper.
//!
//! `W` falls with the time on the bridge as long as the bridge is only passed. Where it rises
//! again, the bridge is populated and the reaction has two steps, each with its own rate. The
//! integral ends there.

pub(crate) mod expanded;
mod orders;
pub(crate) mod path;
pub(crate) mod quadratic;
pub(crate) mod ring;

use rgsafemath_core::{exact_sum_f64, exp_certified, ln_certified};

use crate::error::SiError;
use crate::quad::{gauss_jacobi_rule, gauss_legendre_rule};

/// Fall of `ln(s W)` below its largest value where the integral is complete.
const COMPLETE: f64 = 16.0;
/// Fall of `ln W` after which a rise is the start of the two-step mechanism.
const FALLEN: f64 = 1.5;
/// Smallest step of the total time on the bridge, over `beta`.
const SMALLEST_STEP: f64 = 5e-5;
/// Difference of the two times, over their sum, that the width of the integral is taken from.
const ASIDE: f64 = 0.25;
/// Where the integral over the difference ends, in widths.
const WIDE: f64 = 5.5;

/// `W` at given times on the bridge.
pub(crate) trait BridgeTimes {
    /// What the next evaluation starts from.
    type Start: Clone;

    /// `ln W` for the total time `s` with the parts `s (1 + r) / 2` and `s (1 - r) / 2`, and
    /// what was found there. `None` where there is no path.
    fn log_weight(&mut self, s: f64, r: f64, from: &Self::Start) -> Option<(f64, Self::Start)>;
}

/// Why the integral over the bridge times ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum End {
    /// Nothing is left.
    Complete,
    /// `W` rises again.
    Rises,
    /// There is no path for a longer time.
    NoPath,
}

/// The integral over the two times on the bridge.
#[derive(Clone, Debug)]
pub(crate) struct Integral<S> {
    /// `ln int int W dt' dt''`.
    pub log: f64,
    /// Mean of `t' + t''`.
    pub mean_time: f64,
    pub end: End,
    /// `ln(s W)` at the end over its largest value.
    pub left: f64,
    /// The solution with both times equal that is next to the mean.
    pub near_mean: S,
}

impl<S> Integral<S> {
    pub fn without_place(self) -> Integral<()> {
        Integral {
            log: self.log,
            mean_time: self.mean_time,
            end: self.end,
            left: self.left,
            near_mean: (),
        }
    }
}

/// The integral, from `start` without a time on the bridge and with the value `log_start`. The
/// first step is short against the inverse of `gap`, the energy of the bridge over the hop.
/// `nodes` are those over the total time on the bridge, and over the difference of its two parts.
pub(crate) fn over_bridge_times<P: BridgeTimes>(
    paths: &mut P,
    beta: f64,
    gap: f64,
    nodes: [usize; 2],
    (log_start, start): (f64, P::Start),
) -> Result<Integral<P::Start>, SiError> {
    let mut table = vec![(0.0, log_start, start)];
    let mut step = (0.02 * beta).min(0.7 / gap.abs().max(1.0 / beta));
    let mut largest = f64::NEG_INFINITY;
    let mut highest = log_start;
    let end = loop {
        let (s, before, from) = table.last().expect("the start is there");
        let next = s + step;
        let found = (next < beta)
            .then(|| paths.log_weight(next, 0.0, from))
            .flatten();
        let Some((log, found)) = found else {
            step *= 0.4;
            if step < SMALLEST_STEP * beta {
                break End::NoPath;
            }
            continue;
        };
        let change = log - before;
        if table.len() > 3 && change > 0.0 && *before < highest - FALLEN {
            break End::Rises;
        }
        table.push((next, log, found));
        highest = highest.max(log);
        let weighted = log + ln_certified(next);
        largest = largest.max(weighted);
        if weighted < largest - COMPLETE {
            break End::Complete;
        }
        step *= (1.2 / change.abs().max(0.3)).clamp(0.5, 1.6);
        // `W` can grow without end toward a finite time. A cut there would leave any value.
        if change > 0.0 && step < SMALLEST_STEP * beta {
            return Err(SiError::runtime(
                "the weight of the paths grows without end at a time on the bridge",
            ));
        }
    };
    let (longest, last, _) = table.last().expect("the start is there");
    let (longest, last) = (*longest, *last);
    if longest == 0.0 {
        return Err(SiError::runtime(
            "there is no path with a time on the bridge",
        ));
    }
    let nearest = |s: f64| {
        let closer = |a: &&(f64, f64, P::Start), b: &&(f64, f64, P::Start)| {
            (a.0 - s).abs().total_cmp(&(b.0 - s).abs())
        };
        &table.iter().min_by(closer).expect("the start is there").2
    };

    // dt' dt'' = s / 2 ds dr, and s is the weight of the Jacobi rule.
    let over_sum = gauss_jacobi_rule(nodes[0], 0.0, 1.0)?;
    let over_difference = gauss_legendre_rule(nodes[1])?;
    let mut parts = Vec::with_capacity(nodes[0]);
    let mut moments = Vec::with_capacity(nodes[0]);
    for (node, weight) in over_sum.nodes.iter().zip(&over_sum.weights) {
        let s = 0.5 * longest * (1.0 + node);
        let lost = || SiError::runtime("a time on the bridge inside the integral has no path");
        let (middle, equal) = paths.log_weight(s, 0.0, nearest(s)).ok_or_else(lost)?;
        let (aside, _) = paths.log_weight(s, ASIDE, &equal).ok_or_else(lost)?;
        let curvature = 2.0 * (middle - aside) / (ASIDE * ASIDE);
        let widest = if curvature > 0.0 {
            (WIDE / curvature.sqrt()).min(1.0)
        } else {
            1.0
        };
        let mut from = equal;
        let mut across = Vec::with_capacity(nodes[1]);
        for (place, share) in over_difference.nodes.iter().zip(&over_difference.weights) {
            let (log, found) = paths
                .log_weight(s, 0.5 * widest * (1.0 + place), &from)
                .ok_or_else(lost)?;
            from = found;
            // Both signs of the difference are the same.
            across.push(widest * share * exp_certified(log - log_start));
        }
        let part = 0.5 * (0.5 * longest).powi(2) * weight * exact_sum_f64(&across);
        parts.push(part);
        moments.push(part * s);
    }
    let total = exact_sum_f64(&parts);
    if !(total.is_finite() && total > 0.0) {
        return Err(SiError::runtime(
            "the integral over the time on the bridge has no positive value",
        ));
    }
    let mean_time = exact_sum_f64(&moments) / total;
    let (_, near_mean) = paths
        .log_weight(mean_time, 0.0, nearest(mean_time))
        .ok_or_else(|| SiError::runtime("the mean time on the bridge has no path"))?;
    Ok(Integral {
        log: log_start + ln_certified(total),
        mean_time,
        end,
        left: last + ln_certified(longest) - largest,
        near_mean,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ln W` as a function of the time on the bridge, the same for every difference of its parts.
    struct Decay<F>(F);

    impl<F: Fn(f64) -> Option<f64>> BridgeTimes for Decay<F> {
        type Start = ();

        fn log_weight(&mut self, s: f64, _: f64, (): &()) -> Option<(f64, ())> {
            (self.0)(s).map(|log| (log, ()))
        }
    }

    const BETA: f64 = 1000.0;
    const GAP: f64 = 0.05;

    fn integral(weight: impl Fn(f64) -> Option<f64>) -> Integral<()> {
        over_bridge_times(&mut Decay(weight), BETA, GAP, [16, 4], (3.0, ())).unwrap()
    }

    #[test]
    fn a_bridge_far_above_has_one_over_the_square_of_its_gap() {
        let found = integral(|s| Some(3.0 - GAP * s));
        assert_eq!(found.end, End::Complete);
        // What is left out ends below `exp(-COMPLETE)` of the largest part.
        assert!((found.log - 3.0 + 2.0 * GAP.ln()).abs() < 2e-3, "{found:?}");
        assert!((found.mean_time * GAP - 2.0).abs() < 1e-2, "{found:?}");
    }

    #[test]
    fn a_weight_that_grows_again_is_cut_where_it_is_smallest() {
        let bottom = 60.0;
        let found = integral(|s| Some(3.0 - GAP * s.min(2.0 * bottom - s)));
        assert_eq!(found.end, End::Rises);
        assert!(found.left > -COMPLETE, "{found:?}");
        assert!(found.log < 3.0 - 2.0 * GAP.ln(), "{found:?}");
    }

    #[test]
    fn a_weight_that_grows_without_end_has_no_integral() {
        let end = 0.57 * BETA;
        let mut paths = Decay(|s: f64| (s < end).then(|| 3.0 + BETA / (end - s)));
        let found = over_bridge_times(&mut paths, BETA, GAP, [16, 4], (3.0, ()));
        assert!(found.is_err(), "{found:?}");
    }

    #[test]
    fn a_path_that_ends_leaves_the_rest_of_the_integral() {
        let found = integral(|s| (s < 30.0).then_some(3.0 - GAP * s));
        assert_eq!(found.end, End::NoPath);
        // The part of `s exp(-gap s)` below 30.
        let part = 1.0 - (1.0 + 1.5) * (-1.5_f64).exp();
        assert!(
            (found.log - 3.0 + 2.0 * GAP.ln() - part.ln()).abs() < 1e-2,
            "{found:?}"
        );
    }
}
