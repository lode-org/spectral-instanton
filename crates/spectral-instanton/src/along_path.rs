//! What the plain rate misses along a path that is nearly straight.
//!
//! The orbit follows the potential `V` alone, and the zero-point energy `W` of the modes
//! across it comes in as a first-order factor. Where `W` changes by much along the path,
//! the motion follows `V + W` instead. In the one coordinate of the path both rates can be
//! calculated: the exact one on `V + W`, and the plain one. Their difference is what the
//! plain rate of the whole molecule misses, as long as the path does not bend. Nothing in
//! it is fitted.
//!
//! Its first order in `ħ` tells whether the path bends too much. The orbit in all
//! coordinates gives the same first order with the bend of the path in it.

use rayon::prelude::*;
use std::f64::consts::PI;

use crate::bend_channels::LevelPath;
use crate::error::SiError;
use crate::matched_molecule::ClampedSpline;

const WAVENUMBER: f64 = 1.0 / 219_474.631_363_2;

/// Parts of `ħ` at which the first order is taken.
const SMALLER: [f64; 3] = [1.0 / 8.0, 1.0 / 16.0, 1.0 / 32.0];
/// Longest step of the wave, in `bohr √mₑ`, and the largest phase or decay in one.
const LONGEST_STEP: f64 = 2.0;
const PHASE: f64 = 0.25;
/// Points in time on half an orbit.
const TIMES: usize = 800;
/// Bisections of an energy or a turning point.
const HALVINGS: usize = 60;
/// Energies of the search for the ones that count, and of the integral over those.
const SEARCHED: usize = 220;
const INTERVALS: usize = 1000;
/// `ln` of the largest part of the rate per energy over the least one that counts.
const COUNTS: f64 = 22.0;
const FIRST_ENERGY: f64 = 1e-3 * WAVENUMBER;

/// The potential and the level across the path, as functions of the distance on it.
struct Path<'a> {
    of: &'a LevelPath,
    s: Vec<f64>,
    level: ClampedSpline,
    /// The stations are counted from the highest one.
    top: usize,
    /// The potential at the stations.
    v: Vec<f64>,
    beta: f64,
}

/// What the plain rate misses along the path, in `ln κ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Missed {
    pub change: f64,
    /// Its first order in `ħ`, and what is left open in that.
    pub first_order: f64,
    pub first_order_bar: f64,
}

/// The rate on `V + W` less the plain one on `path`, and its first order.
pub(crate) fn missed(path: &LevelPath, beta: f64) -> Result<Missed, SiError> {
    let path = Path::new(path, beta)?;
    let plain = path.plain()?;
    let parts = SMALLER
        .iter()
        .map(|&part| Ok(path.missed_at(part, &plain)? / part))
        .collect::<Result<Vec<f64>, SiError>>()?;
    let (before, last) = (2.0 * parts[1] - parts[0], 2.0 * parts[2] - parts[1]);
    let first_order = last + (last - before) / 3.0;
    Ok(Missed {
        change: path.missed_at(1.0, &plain)?,
        first_order,
        first_order_bar: (first_order - last).abs(),
    })
}

/// The rate over the orbit on `V`.
struct Plain {
    action: f64,
    /// `ln` of the factor in front.
    factor: f64,
    /// `∮ W dτ`.
    first: f64,
}

/// Half an orbit at one energy.
struct Half {
    /// `2 ∫ p ds`.
    action: f64,
    period: f64,
    /// Points and the time of the whole orbit at each.
    points: Vec<(f64, f64)>,
}

impl<'a> Path<'a> {
    fn new(of: &'a LevelPath, beta: f64) -> Result<Self, SiError> {
        let s = of.places();
        let levels = of.levels();
        let last = s.len() - 1;
        let v: Vec<f64> = (0..=last)
            .map(|i| of.potential(i.min(last - 1), s[i]))
            .collect();
        let top = (0..=last)
            .max_by(|&a, &b| v[a].total_cmp(&v[b]))
            .unwrap_or(0);
        if top == 0 || top == last {
            return Err(SiError::runtime("the path has no barrier"));
        }
        Ok(Self {
            level: ClampedSpline::new(&s, &levels)?,
            of,
            s,
            top,
            v,
            beta,
        })
    }

    fn end(&self) -> f64 {
        self.v[0].max(self.v[self.v.len() - 1])
    }

    /// The place between two stations where the potential has `energy`.
    fn turning_point(&self, energy: f64, forward: bool) -> f64 {
        let last = self.s.len() - 1;
        let mut i = self.top;
        while (1..last).contains(&i) && self.v[i] >= energy {
            i = if forward { i + 1 } else { i - 1 };
        }
        let (piece, mut inside, mut outside) = if forward {
            (i - 1, self.s[i - 1], self.s[i])
        } else {
            (i, self.s[i + 1], self.s[i])
        };
        for _ in 0..HALVINGS {
            let middle = 0.5 * (inside + outside);
            if self.of.potential(piece, middle) >= energy {
                inside = middle;
            } else {
                outside = middle;
            }
        }
        inside
    }

    fn half(&self, energy: f64) -> Half {
        let (left, right) = (
            self.turning_point(energy, false),
            self.turning_point(energy, true),
        );
        let (middle, reach) = (0.5 * (left + right), 0.5 * (right - left));
        let mut half = Half {
            action: 0.0,
            period: 0.0,
            points: Vec::with_capacity(TIMES),
        };
        let mut piece = 0;
        for i in 0..TIMES {
            let angle = (i as f64 + 0.5) * PI / TIMES as f64;
            let s = middle - reach * angle.cos();
            let width = reach * angle.sin() * PI / TIMES as f64;
            while piece + 2 < self.s.len() && self.s[piece + 1] < s {
                piece += 1;
            }
            let above = self.of.potential(piece, s) - energy;
            let momentum = (2.0 * above).max(1e-300).sqrt();
            half.action += 2.0 * momentum * width;
            half.period += 2.0 * width / momentum;
            half.points.push((s, 2.0 * width / momentum));
        }
        half
    }

    fn plain(&self) -> Result<Plain, SiError> {
        let (end, top) = (self.end(), self.v[self.top]);
        let height = top - end;
        let (mut low, mut high) = (end + 1e-5 * height, top - 1e-3 * height);
        if self.half(low).period < self.beta || self.half(high).period > self.beta {
            return Err(SiError::runtime(
                "the potential on the path has no orbit of this temperature",
            ));
        }
        for _ in 0..HALVINGS {
            let middle = 0.5 * (low + high);
            if self.half(middle).period > self.beta {
                low = middle;
            } else {
                high = middle;
            }
        }
        let energy = 0.5 * (low + high);
        let half = self.half(energy);
        let step = 0.02 * (energy - end).min(top - energy);
        let slope = |step: f64| {
            (self.half(energy + step).period - self.half(energy - step).period) / (2.0 * step)
        };
        let slope = (4.0 * slope(0.5 * step) - slope(step)) / 3.0;
        if !(slope < 0.0) {
            return Err(SiError::runtime(
                "the orbits on the path do not get shorter towards the top of the barrier",
            ));
        }
        let first = (half.points.iter())
            .map(|(s, time)| self.level.eval(*s).0 * time)
            .sum();
        Ok(Plain {
            action: half.action + self.beta * energy,
            factor: 0.5 * (2.0 * PI / -slope).ln(),
            first,
        })
    }

    /// The rate on `V + W` less the plain one, with `part` of `ħ` at the same `βħ`: the
    /// potential and the mass are divided by `part`, and `W` stays.
    fn missed_at(&self, part: f64, plain: &Plain) -> Result<f64, SiError> {
        let highest = self.v[self.top] - self.end();
        let step = LONGEST_STEP.min(PHASE / (2.0 * highest).sqrt()) * part;
        // The wave has the mass one, so its coordinate is `s / √part`.
        let spacing = step * part.sqrt();
        let (start, last) = (self.s[0], self.s.len() - 1);
        let count = ((self.s[last] - start) / spacing).ceil() as usize;
        let mut potential = Vec::with_capacity(count);
        let mut piece = 0;
        for i in 0..count {
            let s = start + i as f64 * spacing;
            while piece < last - 1 && self.s[piece + 1] < s {
                piece += 1;
            }
            potential.push(self.of.potential(piece, s) / part + self.level.eval(s).0);
        }
        let exact = ln_rate(&potential, step, self.beta)?;
        let plain = plain.factor - plain.action / part - 0.5 * part.ln() - plain.first;
        Ok(exact - plain)
    }
}

/// `ln ∫ N(E) e^{-βE} dE` of a wave of mass one, from the higher end of `potential` on.
fn ln_rate(potential: &[f64], step: f64, beta: f64) -> Result<f64, SiError> {
    let last = potential[potential.len() - 1];
    let floor = potential[0].max(last) + 1e-9;
    let top = potential.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 30.0 / beta - floor;
    let ask = |energies: &[f64]| -> Vec<f64> {
        (energies.par_iter())
            .map(|above| ln_passed(potential, step, floor + above) - beta * (floor + above))
            .collect()
    };
    let mut found: Vec<f64> = (0..SEARCHED)
        .flat_map(|i| {
            let part = i as f64 / (SEARCHED - 1) as f64;
            [
                FIRST_ENERGY * (top / FIRST_ENERGY).powf(part),
                FIRST_ENERGY + part * (top - FIRST_ENERGY),
            ]
        })
        .collect();
    found.sort_by(f64::total_cmp);
    let parts = ask(&found);
    let most = parts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let counts = |part: &f64| *part > most - COUNTS;
    let bounds = (parts.iter().position(counts)).zip(parts.iter().rposition(counts));
    let Some((first, end)) = bounds.filter(|_| most.is_finite()) else {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("rate along the path"),
        });
    };
    let low = found[first.saturating_sub(1)];
    let high = found[(end + 1).min(found.len() - 1)];
    // Close to the lowest energy the transmission goes with a root of the energy.
    let roots = low < 0.2 * high;
    let (from, to) = if roots {
        (low.sqrt(), high.sqrt())
    } else {
        (low, high)
    };
    let width = (to - from) / INTERVALS as f64;
    let places: Vec<f64> = (0..=INTERVALS).map(|i| from + i as f64 * width).collect();
    let energies: Vec<f64> = (places.iter())
        .map(|x| if roots { x * x } else { *x })
        .collect();
    let parts = ask(&energies);
    let most = parts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = (parts.iter().zip(&places).enumerate())
        .map(|(i, (part, x))| {
            let simpson = match i {
                0 | INTERVALS => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            simpson * (part - most).exp() * if roots { 2.0 * x } else { 1.0 }
        })
        .sum();
    Ok(most + (sum * width / 3.0).ln())
}

/// `ln` of the transmission at `energy`, by the method of Numerov.
fn ln_passed(potential: &[f64], step: f64, energy: f64) -> f64 {
    let last = potential.len() - 1;
    let ratio = |v: f64| 12.0 / (1.0 + step * step / 6.0 * (energy - v)) - 10.0;
    // The outgoing wave gets this factor from one point to the next.
    let outgoing = |v: f64| {
        let half = 0.5 * ratio(v);
        (half, (1.0 - half * half).max(0.0).sqrt())
    };
    let ((right_re, right_im), (left_re, left_im)) =
        (outgoing(potential[last]), outgoing(potential[0]));
    let (mut re, mut im) = ([1.0, right_re], [0.0, -right_im]);
    let mut size = 0.0;
    for &v in potential[1..last].iter().rev() {
        let ratio = ratio(v);
        re = [re[1], ratio * re[1] - re[0]];
        im = [im[1], ratio * im[1] - im[0]];
        let large = re[1].abs() + im[1].abs();
        if large > 1e100 {
            re.iter_mut().chain(&mut im).for_each(|part| *part /= large);
            size += large.ln();
        }
    }
    // The part that comes in is `(f₁ − f₀ λ*)/(λ − λ*)` with the first two points `f₀` and
    // `f₁` and the factor `λ` of the left end.
    let come_re = re[0] - (re[1] * left_re + im[1] * left_im);
    let come_im = im[0] - (im[1] * left_re - re[1] * left_im);
    let come = (come_re * come_re + come_im * come_im) / (4.0 * left_im * left_im);
    (right_im / left_im).ln() - come.ln() - 2.0 * size
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: f64 = 32.0;
    const BARRIER: f64 = 0.02;
    const BETA: f64 = 2000.0;

    /// Stations of `barrier / cosh²(s / width)`, with a level that goes along with it up to
    /// `rise`.
    fn eckart(rise: f64) -> LevelPath {
        let points: Vec<[f64; 5]> = (-40..=40)
            .map(|k| {
                let s = 8.0 * k as f64;
                let (t, h) = ((s / WIDTH).tanh(), (s / WIDTH).cosh().powi(-2));
                [
                    s,
                    BARRIER * (h - 1.0),
                    -2.0 * BARRIER * h * t / WIDTH,
                    2.0 * BARRIER * h * (2.0 * t * t - h) / (WIDTH * WIDTH),
                    rise * h,
                ]
            })
            .collect();
        LevelPath::of(&points)
    }

    /// Below the barrier `ln` of the transmission is `2πa (√(2E) − √(2U − 1/4a²))` for a
    /// barrier `U` of width `a`, and its integral over the energies is one of a Gaussian.
    #[test]
    fn a_barrier_of_eckart_misses_what_its_exact_transmission_says() {
        let around = 2.0 * PI * WIDTH;
        let root = (2.0 * BARRIER).sqrt();
        for rise in [0.0, 0.004] {
            let own = 1.0 / (4.0 * WIDTH * WIDTH);
            let exact = around * (root + rise / root - (2.0 * (BARRIER + rise) - own).sqrt());
            let first = around * (0.5 * own / root + 0.5 * rise * rise / root.powi(3));
            let found = missed(&eckart(rise), BETA).expect("a rate along the path");
            println!("{rise} {exact} {first} {found:?}");
            assert!((found.change - exact).abs() < 2e-3);
            assert!((found.first_order - first).abs() < 2e-3);
            assert!(found.first_order_bar < 5e-3);
        }
    }

    #[test]
    fn half_the_points_give_the_same_where_the_path_is_smooth() {
        let path = eckart(0.004);
        let all = missed(&path, BETA).expect("a rate along the path");
        let half = missed(&path.every_second(), BETA).expect("a rate along the path");
        assert!((all.change - half.change).abs() < 5e-3, "{all:?} {half:?}");
        assert!(
            (all.first_order - half.first_order).abs() < 2e-2,
            "{all:?} {half:?}"
        );
    }

    #[test]
    fn a_path_without_an_orbit_is_refused() {
        // The crossover temperature of this barrier has `βω = 2π`, at `β = 1005`.
        let error = missed(&eckart(0.0), 900.0).expect_err("no orbit above the crossover");
        assert!(error.to_string().contains("no orbit"), "{error}");
        let slope: Vec<[f64; 5]> = (0..5)
            .map(|k| [8.0 * k as f64, -1e-3 * k as f64, -1.25e-4, 0.0, 0.0])
            .collect();
        let error = missed(&LevelPath::of(&slope), BETA).expect_err("no barrier");
        assert!(error.to_string().contains("no barrier"), "{error}");
    }
}
