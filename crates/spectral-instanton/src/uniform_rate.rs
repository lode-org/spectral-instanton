//! One rate through the crossover temperature on a surface of any dimension.
//!
//! Lawrence's uniform formula (J. Chem. Phys. 161, 184115 (2024), Eq. (51);
//! [`10.1063/5.0237368`](https://doi.org/10.1063/5.0237368)) as a factor on
//! the harmonic transition-state rate, the same factor as
//! [`crate::cold_ln_kappa`]. [`crate::EckartFamily`] evaluates it from the
//! closed-form orbits of the Eckart barrier. This module reads it from a few
//! computed orbits.
//!
//! With `ρ = β/β_c` and `δ = ρ - 1` one orbit gives two numbers. Its action
//! gap is `ΔS = A δ²/ρ`, and its prefactor obeys
//! `ln κ₁ - ΔS = ½ ln(4πA/ρ) + δ h`. `A` and `h` are smooth through `δ = 0`,
//! constant and zero for the symmetric Eckart barrier, and the boundary term
//! of the formula is `e^{δh}/δ` exactly, so its pole cancels that of the
//! parabolic barrier in closed form. The orbit energy is the derivative of
//! `ΔS`, so every orbit also gives the slope of `A`. Above the crossover,
//! where no orbit exists, `ln A` is continued linearly and `h` is held. The
//! factor `e^{δh}` then grows without a limit where a mode across the path is
//! stiffer along the orbit than at the saddle, `h < 0`. The same integral over
//! the energies with that factor under it stays bounded. It checks the formula
//! next to and above the crossover, and takes over where the two part.
//! `docs/derivations/uniform-crossover.md` has the derivation.
//!
//! Every bar here is an estimate and none is an enclosure.

use crate::cbe::{saddle_modes, SaddleModes};
use crate::chirp::ChirpMap;
use crate::cold::{
    found_leaving_the_options, system_motion, ColdCurvature, ColdMap, ColdOptions, ColdRate,
    ColdSystem, ForceNoise,
};
use crate::crossover_orbits::Ladder;
use crate::error::SiError;
use crate::goswami_factor::orbit_moments;
use crate::pes::{Pes, Phase};
use crate::sector_det::SectorOptions;
use crate::soft_mode::ln_erfcx;
use crate::step_error::Orbit;
use crate::spectral::PI;
use crate::uniform_crossover::{erfcx_gap, regular_csc, UniformRefusal};
use crate::CertifyOptions;
use rgsafemath_core::exact_sum_f64;

mod energies;
pub(crate) mod hills;
mod outside;
mod source;
pub(crate) mod straight;
pub(crate) use energies::{ln_share, Energies, Reach, Threshold, UNTOUCHED};
pub(crate) use outside::Outside;
pub(crate) use source::{RestBends, Source};

/// Distances `β/β_c - 1` of the orbits behind the values next to the
/// crossover. Orbits closer in have an action gap below one: they see only the
/// tip of the barrier, and the particle is spread over more than that. On a
/// barrier that is not close to a parabola there, the rate does not follow
/// them.
const FAMILY: [f64; 4] = [0.22, 0.36, 0.6, 1.0];
/// Distances of the orbits that are tried where [`FAMILY`] does not fix the
/// rate. A mode across the path that stiffens fast along the orbit does that:
/// its share at the crossover does not follow from orbits so far away.
const CLOSER_FAMILY: [f64; 4] = [0.06, 0.12, 0.22, 0.36];
/// Smallest `β/β_c` at which one orbit alone gives a rate, where the family
/// gives none. Closer in, the bifurcating eigenvalue is too small for the index
/// test of the solver.
const NEAREST_ORBIT: f64 = 1.06;
/// Fewest orbits that still show how the fit changes when one is dropped.
const LEAST_ORBITS: usize = 3;
/// Action gap past which every correction to the plain rate is below
/// rounding.
const DEEP_GAP: f64 = 45.0;
/// Quadrature nodes for the curvature along the orbit.
const CURVATURE_NODES: usize = 32;
/// Multiple of the first correction in `ħ` that the bar of a family carries.
/// The correction alone is exact for the symmetric Eckart barrier and up to 1.5
/// times too small for a Gaussian one, where its energy dependence adds to it.
const NEXT_ORDER_MARGIN: f64 = 2.0;
/// Multiple of the change of one orbit's rate with its model. That model has
/// the slope of `ln A` at the orbit and no curvature. Close to the crossover,
/// on a barrier that narrows fast, twice the change still falls short of exact
/// scattering.
const ALONE_MARGIN: f64 = 3.0;
/// Largest change of `ln κ` with the model behind the orbits that is still a
/// value and not a guess.
const MODEL_LIMIT: f64 = 0.3;
/// Largest share of the barrier that the modes across the path may take away at
/// the saddle. Against exact scattering the bar fails from a share of one on:
/// the saddle may then no longer be what limits the rate.
const TAKEN_LIMIT: f64 = 0.75;

/// `β/β_c` until which a rate below the crossover has the factor of a mode that
/// stiffens under the integral over the energies, and from where on it has none of
/// that. In the cold the formula is the plain rate, which multiplies with it.
const HELD_UNTIL: [f64; 2] = [1.5, 2.0];

/// What the uniform formula reads from one orbit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OwnOrbit {
    /// `β/β_c`.
    pub ratio: f64,
    pub ln_kappa: f64,
    /// Numerical bar of `ln_kappa`.
    pub bar: f64,
    /// Part of `bar` for the tolerance of the orbit search. The orbit is much
    /// closer than that, and what is left is alike in neighbouring orbits. The
    /// rest, which has the noise of the surface, is not.
    tolerance: f64,
    /// Action of the path resting at the saddle minus that of the orbit.
    pub action_gap: f64,
    /// `ln A`.
    ln_a: f64,
    /// `d ln A / dρ`.
    slope: f64,
    h: f64,
    /// First correction in `ħ` along the orbit to `-ln κ`, with the mean
    /// slope of `∮V_ss dτ` between the orbit and the top of the barrier.
    pub next_order: f64,
    /// The same with the slope at the energy of the orbit. The two agree for
    /// the symmetric Eckart barrier. On one that narrows fast the correction
    /// grows with the depth, and this is the larger.
    pub next_order_here: f64,
    /// Size of what the width of the peak at the orbit does to its plain rate, from
    /// [`growth_at_a_meeting`] or [`growth_beside_a_corner`].
    growth: f64,
    /// Noise of the forces that its search measured.
    pub(crate) force_noise: Option<ForceNoise>,
}

/// Parts of the error estimate of `ln κ`. None is a bound.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CrossoverBar {
    /// The first correction in `ħ` along the path, which the formula leaves
    /// out: twice its mean over the energies up to the top of the barrier, or
    /// for one orbit alone that mean and the value at the energy of the orbit.
    /// The anharmonicity of the other modes is not in it.
    pub next_order: f64,
    /// Change when `A` and `h` are continued by their other model, three times
    /// for one orbit alone. Where the transverse factor grows above the
    /// crossover, also the change when its modes are classical, and the distance
    /// from the integral over the energies.
    pub continuation: f64,
    /// Largest change when one orbit is dropped from the fit.
    pub orbits: f64,
    /// What the second order of the zero-point energy across the path leaves
    /// open below the crossover: the distance from the rate that has it, or its
    /// size `h²/4A` where the value has it.
    pub zero_point_push: f64,
    /// What the numerical errors of the orbits make of the rate. The orbits share
    /// the tolerance of their search. The rest counts as independent of each
    /// other, and the fit through a family magnifies it next to the crossover.
    /// Never below the largest bar of an orbit.
    pub numerical: f64,
}

impl CrossoverBar {
    pub fn total(&self) -> f64 {
        exact_sum_f64(&[
            self.next_order,
            self.continuation,
            self.orbits,
            self.zero_point_push,
            self.numerical,
        ])
    }

    /// `self`, unless a `change` with the model is too large for a value.
    fn checked(self, change: f64) -> Result<Self, SiError> {
        let model = change.max(self.orbits);
        if model <= MODEL_LIMIT && self.total().is_finite() {
            return Ok(self);
        }
        Err(SiError::runtime(format!(
            "the orbits below the crossover do not fix the uniform rate: ln κ changes by \
             {model:.2} with the model behind them. A barrier that is hardly wider than its \
             parabola does this"
        )))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossoverRate {
    pub ln_kappa: f64,
    pub bar: CrossoverBar,
    /// How much of `ln_kappa` is the second order of the zero-point energy
    /// across the path. A correction that holds that term replaces it.
    pub zero_point_push: f64,
    /// `ln κ` of the single orbit at this temperature as its neighbours give
    /// it. `None` at and above the crossover, and where the orbit itself was
    /// used.
    pub neighbours_plain: Option<f64>,
    /// `h` without what the changing shape of the barrier puts into it, and `A`,
    /// at the orbit of this temperature. The bar has their `h²/4A`.
    pub orbit: [f64; 2],
}

impl CrossoverRate {
    fn checked(self, change: f64) -> Result<Self, SiError> {
        self.bar.checked(change)?;
        Ok(self)
    }
}

/// Orbits just below the crossover and the fit through them.
#[derive(Clone, Debug)]
pub struct CrossoverFamily {
    pub beta_c: f64,
    pub orbits: Vec<OwnOrbit>,
    /// Orbits that were tried and refused: `β/β_c` and the reason.
    pub refused: Vec<(f64, String)>,
    fit: Shape,
    dropped: Vec<Shape>,
    /// The fit with one orbit moved, [`OwnOrbit::moved`].
    moved: Vec<Shape>,
    next_order: Vec<f64>,
    /// [`OwnOrbit::growth`], in a fit of its own: added to the signed corrections
    /// it could cancel between the orbits.
    growth: Vec<f64>,
    /// The orbits that were solved for this family, without those it was given.
    pub(crate) paths: Vec<SolvedOrbit>,
}

/// The path of an orbit of a family.
#[derive(Clone, Debug)]
pub(crate) struct SolvedOrbit {
    /// `β/β_c`.
    pub ratio: f64,
    pub orbit: Orbit,
    /// Products of the surface that its rate took.
    pub hvps: u64,
}

impl SolvedOrbit {
    pub(crate) fn new(ratio: f64, rate: &ColdRate, hvps: u64) -> Result<Self, SiError> {
        Ok(Self {
            ratio,
            orbit: path_of(rate)?,
            hvps,
        })
    }
}

impl From<UniformRefusal> for SiError {
    fn from(refusal: UniformRefusal) -> Self {
        SiError::runtime(refusal.to_string())
    }
}

/// `ln A` and `h` as polynomials in `δ`, lowest order first.
#[derive(Clone, Debug)]
struct Shape {
    ln_a: Vec<f64>,
    h: Vec<f64>,
    /// How `ln A` goes on above the crossover: with its slope, or flat.
    flat: bool,
}

pub(crate) fn horner(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |sum, &ck| sum * x + ck)
}

pub(crate) fn derivative(c: &[f64]) -> Vec<f64> {
    c.iter()
        .enumerate()
        .skip(1)
        .map(|(k, ck)| k as f64 * ck)
        .collect()
}

/// Least-squares polynomial of `degree` through values and slopes.
pub(crate) fn fit_polynomial(
    degree: usize,
    values: &[(f64, f64)],
    slopes: &[(f64, f64)],
) -> Result<Vec<f64>, SiError> {
    let width = values
        .iter()
        .fold(0.0_f64, |widest, (x, _)| widest.max(x.abs()));
    let columns = degree + 1;
    let mut normal = vec![0.0; columns * columns];
    let mut right = vec![0.0; columns];
    let mut add = |row: &[f64], target: f64| {
        for i in 0..columns {
            right[i] += row[i] * target;
            for j in 0..columns {
                normal[i * columns + j] += row[i] * row[j];
            }
        }
    };
    for &(x, y) in values {
        let row: Vec<f64> = (0..columns).map(|k| (x / width).powi(k as i32)).collect();
        add(&row, y);
    }
    for &(x, dy) in slopes {
        let row: Vec<f64> = (0..columns)
            .map(|k| k as f64 * (x / width).powi(k.max(1) as i32 - 1))
            .collect();
        add(&row, dy * width);
    }
    let scaled = crate::linalg::solve(&normal, columns, &right)?;
    Ok(scaled
        .iter()
        .enumerate()
        .map(|(k, c)| c / width.powi(k as i32))
        .collect())
}

impl Shape {
    fn through(orbits: &[OwnOrbit]) -> Result<Self, SiError> {
        let at = |read: fn(&OwnOrbit) -> f64| -> Vec<(f64, f64)> {
            orbits.iter().map(|o| (o.ratio - 1.0, read(o))).collect()
        };
        Ok(Self {
            ln_a: fit_polynomial(orbits.len(), &at(|o| o.ln_a), &at(|o| o.slope))?,
            h: fit_polynomial(orbits.len() - 1, &at(|o| o.h), &[])?,
            flat: false,
        })
    }

    fn alone(orbit: &OwnOrbit) -> Self {
        Self {
            ln_a: vec![orbit.ln_a - orbit.slope * (orbit.ratio - 1.0), orbit.slope],
            h: vec![orbit.h],
            flat: false,
        }
    }

    fn flat(&self) -> Self {
        Self {
            flat: true,
            ..self.clone()
        }
    }

    /// `ln A` with its first and second derivative, and `h`.
    fn at(&self, delta: f64) -> ([f64; 3], f64) {
        let first = derivative(&self.ln_a);
        if delta < 0.0 {
            let top = self.ln_a[0];
            let slope = if self.flat {
                0.0
            } else {
                first.first().copied().unwrap_or(0.0)
            };
            return ([top + slope * delta, slope, 0.0], self.h[0]);
        }
        (
            [
                horner(&self.ln_a, delta),
                horner(&first, delta),
                horner(&derivative(&first), delta),
            ],
            horner(&self.h, delta),
        )
    }

    /// `ln` of the ratio of the transverse partition functions of the orbit
    /// and the saddle, the factor that the `n`-fold orbit takes once more
    /// per turn. It is zero at the crossover and on a one-dimensional barrier.
    fn ln_transverse(&self, delta: f64) -> Result<f64, SiError> {
        let ([_, slope, bend], h) = self.at(delta);
        let ratio = 1.0 + delta;
        // `d²ΔS/dρ²` over its value `2A/ρ³` at constant `A`.
        let opening = 1.0
            + ratio * slope * delta * (ratio + 1.0)
            + 0.5 * (ratio * delta).powi(2) * (bend + slope * slope);
        if !(opening > 0.0) {
            return Err(SiError::runtime(
                "the action of the orbits near the crossover is not convex in β",
            ));
        }
        Ok(delta * h - 0.5 * opening.ln())
    }

    /// `ln κ` of the single orbit at `ρ`.
    fn plain(&self, ratio: f64) -> f64 {
        let delta = ratio - 1.0;
        let ([ln_a, ..], h) = self.at(delta);
        ln_a.exp() * delta * delta / ratio + 0.5 * ((4.0 * PI / ratio).ln() + ln_a) + delta * h
    }

    /// Lawrence Eq. (51), with [`Shape::repeated`] for the orbits that run three
    /// times or more.
    fn uniform(&self, ratio: f64) -> Result<f64, SiError> {
        let (lead, sum) = self.scaled_sum(ratio, 3)?;
        if !(sum > 0.0 && sum.is_finite()) {
            return Err(SiError::runtime(
                "the uniform rate is not positive with these orbits",
            ));
        }
        Ok(lead + sum.ln())
    }

    /// The same with [`Shape::repeated`] for every orbit, also those that run once
    /// and twice, and how much of it is [`Shape::push`]. The factor that is under
    /// the integral has that by itself.
    fn held(&self, ratio: f64) -> Result<(f64, f64), SiError> {
        let (lead, sum) = self.scaled_sum(ratio, 1)?;
        if !(sum > 0.0 && sum.is_finite()) {
            return Err(SiError::runtime(
                "the integral over the energies is not positive with this orbit",
            ));
        }
        let delta = ratio - 1.0;
        let [orbit, ..] = self.turned(1.0, delta, self.at(delta).1, None)?;
        let share = share_of((orbit - lead).exp(), self.push(ratio), sum);
        Ok((lead + sum.ln(), share))
    }

    /// Largest change of [`Shape::held`] when `A` is continued as in `other`: that
    /// of the rate, and that of a barrier without modes across the path. The
    /// integral does not cure what the slope of `ln A` leaves open.
    fn held_change(&self, other: &Self, ratio: f64) -> Result<f64, SiError> {
        let bare = |shape: &Self| {
            Self {
                h: vec![self.ln_a[1]],
                ..shape.clone()
            }
            .uniform(ratio)
        };
        let whole = self.held(ratio)?.0 - other.held(ratio)?.0;
        Ok(whole.abs().max((bare(self)? - bare(other)?).abs()))
    }

    /// What the second order of the zero-point energy leaves open in a rate from
    /// [`Shape::held`]: its distance from the one of [`Shape::pushed`], and no less
    /// than its size.
    fn held_open(&self, ln_kappa: f64, ratio: f64) -> f64 {
        let apart = (self.pushed(ratio)).map_or(0.0, |(other, _)| (other - ln_kappa).abs());
        apart.max(self.push(ratio))
    }

    /// Weight of [`Shape::held`] below the crossover, for a mode that stiffens
    /// along the orbit.
    fn held_weight(&self, ratio: f64) -> f64 {
        if self.across(ratio) < 0.0 {
            let [whole, none] = HELD_UNTIL;
            ((none - ratio) / (none - whole)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// The sum of [`Shape::uniform`] over `e^lead`, and `lead`, with
    /// [`Shape::repeated`] for the orbits that run `from` times or more.
    fn scaled_sum(&self, ratio: f64, from: u32) -> Result<(f64, f64), SiError> {
        let nearest = ratio.round().max(1.0);
        let last = nearest as u32 + 1;
        let mut positive = vec![];
        let mut linear = vec![];
        for n in 1..=last {
            let turns = f64::from(n);
            let sign = if n % 2 == 1 { 1.0 } else { -1.0 };
            let own = ratio / turns;
            let delta = own - 1.0;
            let repeated = if n >= from {
                self.repeated(turns, delta)?
            } else {
                None
            };
            if let Some(Repeated {
                whole,
                alone,
                product,
                boundary,
            }) = repeated
            {
                positive.extend([(sign, whole), (-sign, alone), (sign, product)]);
                linear.push(sign * boundary);
                if turns == nearest {
                    linear.push(-sign);
                    linear.push(-sign * ratio * regular_csc(ratio - turns)?.value);
                } else {
                    linear.push(sign / delta);
                }
                continue;
            }
            let ([ln_a, ..], h) = self.at(delta);
            let transverse = if n == 1 {
                0.0
            } else {
                (turns - 1.0) * self.ln_transverse(delta)?
            };
            let phi = delta.abs() * (0.5 * ln_a).exp() * (turns / own).sqrt();
            let ln_bare = 0.5 * ((4.0 * PI * turns / own).ln() + ln_a) + delta * h + transverse;
            if turns == nearest {
                let turned = ln_erfcx(if delta > 0.0 { -phi } else { phi })? - 2f64.ln();
                positive.push((sign, ln_bare + turned));
                // The boundary term and the parabolic barrier, poles removed.
                let exponent = delta * h + transverse;
                let boundary = if delta.abs() < 1e-8 {
                    h + if n == 1 {
                        0.0
                    } else {
                        (turns - 1.0) * self.ln_transverse(1e-6)? / 1e-6
                    }
                } else {
                    exponent.exp_m1() / delta
                };
                let csc = regular_csc(ratio - turns)?.value;
                linear.push(sign * boundary);
                linear.push(-sign);
                linear.push(-sign * ratio * csc);
            } else {
                let gap = 0.5 * ln_bare.exp() * erfcx_gap(phi)?;
                if delta > 0.0 {
                    positive.push((sign, ln_bare + phi * phi));
                    linear.push(-sign * gap);
                } else {
                    linear.push(sign * gap);
                }
            }
        }
        let lead = positive
            .iter()
            .fold(0.0_f64, |largest, (_, ln)| largest.max(*ln));
        let terms: Vec<f64> = positive
            .iter()
            .map(|(sign, ln)| sign * (ln - lead).exp())
            .chain(linear.iter().map(|value| value * (-lead).exp()))
            .collect();
        Ok((lead, exact_sum_f64(&terms)))
    }

    /// Second order of the zero-point energy across the path at the orbit. The
    /// zero-point energy changes the path, which `h` leaves out. For a barrier
    /// whose height it changes at a constant width the term is `h²/4A` at every
    /// temperature.
    fn push(&self, ratio: f64) -> f64 {
        let across = self.across(ratio);
        0.25 * across * across * (-self.at(ratio - 1.0).0[0]).exp()
    }

    fn orbit(&self, ratio: f64) -> [f64; 2] {
        [self.across(ratio), self.at(ratio - 1.0).0[0].exp()]
    }

    /// Least part of the bar for the push where a mode stiffens along the orbit.
    /// The colder it is, the nearer the formula is to the plain rate, which
    /// leaves all of the push out. The formula and [`Shape::pushed`] can cross
    /// all the same, and their distance then says nothing.
    fn least_push(&self, ratio: f64) -> f64 {
        if self.across(ratio) < 0.0 {
            self.push(ratio) * (2.0 * (ratio - CrossoverFamily::REPEATED_FROM)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// `h` without what the changing shape of the barrier puts into it.
    fn across(&self, ratio: f64) -> f64 {
        let ([_, slope, _], h) = self.at(ratio - 1.0);
        h - slope
    }

    /// The orbit that runs `turns` times, for modes that give it the factor of
    /// `h`: `ln` of its integral over the energies with that factor under it, and
    /// what [`Shape::uniform`] has in its place, `ln` of the integral times the
    /// factor and the boundary term. `second` replaces the second order in `h`.
    fn turned(
        &self,
        turns: f64,
        delta: f64,
        h: f64,
        second: Option<f64>,
    ) -> Result<[f64; 3], SiError> {
        let ([ln_a, slope, _], own) = self.at(delta);
        let root = (turns / (1.0 + delta)).sqrt() * (0.5 * ln_a).exp();
        let integral = |factor: f64| -> Result<f64, SiError> {
            Ok(ln_erfcx(-(root * delta + 0.5 * factor / root))? + (PI.sqrt() * root).ln())
        };
        let factor = turns * h - (turns - 1.0) * slope;
        let exponent = if turns == 1.0 {
            delta * h
        } else {
            turns * delta * h + (turns - 1.0) * (self.ln_transverse(delta)? - delta * own)
        };
        let boundary = if delta.abs() < 1e-8 {
            factor
        } else {
            exponent.exp_m1() / delta
        };
        let second = second.map_or(0.0, |second| second - (0.5 * factor / root).powi(2));
        Ok([
            integral(factor)? + second,
            integral(0.0)? + exponent,
            boundary,
        ])
    }

    /// The orbit that runs `turns` times where a mode stiffens along it. Its
    /// factor `e^{nδh}` grows without a limit above `nβ_c`, and is under the
    /// integral here. What the change of the form gives a barrier without modes
    /// across is taken off: such a barrier keeps its rate.
    fn repeated(&self, turns: f64, delta: f64) -> Result<Option<Repeated>, SiError> {
        let ([_, slope, _], h) = self.at(delta);
        if h >= slope {
            return Ok(None);
        }
        let [whole, ..] = self.turned(turns, delta, h, None)?;
        let [alone, product, boundary] = self.turned(turns, delta, slope, None)?;
        Ok(Some(Repeated {
            whole,
            alone,
            product,
            boundary,
        }))
    }

    /// `ln κ` below the crossover with [`Shape::push`], and how much of it that
    /// is. The factors of the orbits that run once and twice are under the
    /// integral over the energies. Every other term is that of
    /// [`Shape::uniform`].
    fn pushed(&self, ratio: f64) -> Result<(f64, f64), SiError> {
        let push = self.push(ratio);
        let term = |turns: f64, second: Option<f64>| -> Result<[f64; 2], SiError> {
            let delta = ratio / turns - 1.0;
            let [whole, product, boundary] = self.turned(turns, delta, self.at(delta).1, second)?;
            Ok([whole.exp() - (product.exp() + boundary), whole.exp()])
        };
        let ([once, orbit], [twice, _]) = (term(1.0, Some(push))?, term(2.0, None)?);
        let (lead, sum) = self.scaled_sum(ratio, 3)?;
        let scale = (-lead).exp();
        let sum = exact_sum_f64(&[sum, once * scale, -twice * scale]);
        if !(sum > 0.0 && sum.is_finite()) {
            return Err(SiError::runtime(
                "the integral over the energies is not positive with this orbit",
            ));
        }
        Ok((lead + sum.ln(), share_of(orbit * scale, push, sum)))
    }

    /// `ln κ` with the transverse factor under the integral over the energies,
    /// for `ρ` below 3/2. An orbit that runs `n` times gives
    /// `∫e^{(β - nβ_c)ε - …}dε` over the depth `ε` below the top. The factor is
    /// linear in the exponent and moves the argument of `erfcx`, where
    /// [`Shape::uniform`] multiplies with it. The two agree to first order in
    /// `h`. For `h < 0` this one fades above the crossover. `h` is counted
    /// `weight` times.
    fn under_the_integral(&self, ratio: f64, weight: f64) -> Result<f64, SiError> {
        let term = |turns: f64| -> Result<f64, SiError> {
            let own = ratio / turns;
            let delta = own - 1.0;
            let ([ln_a, slope, _], h) = self.at(delta);
            let root = (turns / own).sqrt() * (0.5 * ln_a).exp();
            // `ln R` of the further turns starts as `(h - d ln A/dρ)δ`.
            let factor = turns * weight * h - (turns - 1.0) * slope;
            let argument = root * delta + 0.5 * factor / root;
            Ok(PI.sqrt() * root * ln_erfcx(-argument)?.exp())
        };
        let twice = 1.0 - 0.5 * ratio;
        let sum = exact_sum_f64(&[
            term(1.0)?,
            -1.0,
            -ratio * regular_csc(ratio - 1.0)?.value,
            -term(2.0)?,
            1.0 / twice,
        ]);
        if !(sum > 0.0 && sum.is_finite()) {
            return Err(SiError::runtime(
                "the integral over the energies is not positive with these orbits",
            ));
        }
        Ok(sum.ln())
    }

    /// Share of the barrier that the modes across the path take away at the
    /// saddle, with all of them classical above the crossover.
    fn taken(&self, ratio: f64) -> f64 {
        let ([ln_a, ..], h) = self.at(0.0);
        -h * (-ln_a).exp() / ratio.min(1.0)
    }
}

/// The uniform `ln κ` at `ratio` times `β_c` of a barrier whose orbits have the
/// same `A` at every temperature, and the same `h` from the modes across them.
pub(crate) fn quartic_ln_kappa(ratio: f64, ln_a: f64, h: f64) -> Result<f64, SiError> {
    let shape = Shape {
        ln_a: vec![ln_a],
        h: vec![h],
        flat: false,
    };
    Ok(shape.pushed(ratio)?.0)
}

/// The orbit that runs several times, with the factor of the modes across the path
/// under the integral: `e^whole - e^alone + e^product + boundary`.
struct Repeated {
    whole: f64,
    /// `whole` of a barrier without modes across, and what the formula has there.
    alone: f64,
    product: f64,
    boundary: f64,
}

/// How much of `ln sum` the term `orbit` has of the push, which is a factor `e^push`
/// of it.
fn share_of(orbit: f64, push: f64, sum: f64) -> f64 {
    let without = sum + orbit * (-push).exp_m1();
    if without > 0.0 {
        sum.ln() - without.ln()
    } else {
        push
    }
}

/// Vibrations of the saddle from its mass-weighted Hessian `known`, which is
/// measured only when no one has it yet.
pub(crate) fn known_saddle<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    known: &mut Option<Vec<f64>>,
) -> Result<SaddleModes, SiError> {
    let motion = system_motion(system)?;
    let Some(hessian) = known else {
        pes.set_phase(Phase::Saddle);
        let modes = saddle_modes(pes, system.x_ts, system.masses, motion)?;
        let d = system.masses.len();
        let mut hessian = vec![0.0; d * d];
        for (value, vector) in modes.values.iter().zip(&modes.vectors) {
            for (row, a) in hessian.chunks_exact_mut(d).zip(vector) {
                for (h, b) in row.iter_mut().zip(vector) {
                    *h += value * a * b;
                }
            }
        }
        *known = Some(hessian);
        return Ok(modes);
    };
    let (values, vectors): (Vec<f64>, Vec<Vec<f64>>) =
        (crate::step_error::saddle_modes(system, motion, hessian)?.into_iter()).unzip();
    let lowest = (0..values.len())
        .min_by(|&a, &b| values[a].total_cmp(&values[b]))
        .ok_or_else(|| SiError::runtime("the saddle has no vibration"))?;
    let mut mode: Vec<f64> = (vectors[lowest].iter().zip(system.masses))
        .map(|(v, mass)| v / mass.sqrt())
        .collect();
    let length = mode.iter().map(|v| v * v).sum::<f64>().sqrt();
    mode.iter_mut().for_each(|v| *v /= length);
    Ok(SaddleModes {
        mode,
        values,
        vectors,
        products: 0,
        enclosure: None,
    })
}

/// Crossover `β_c` of the saddle.
pub(crate) fn crossover_beta_of(modes: &SaddleModes) -> Result<f64, SiError> {
    let lowest = modes.values.iter().copied().fold(f64::INFINITY, f64::min);
    if !(lowest < 0.0 && lowest.is_finite()) {
        return Err(SiError::runtime("the saddle has no unstable mode"));
    }
    Ok(2.0 * PI / (-lowest).sqrt())
}

/// Noise of an orbit behind a fit that is worth a second search. For H + CH4 with
/// noise of 1e-5 hartree/bohr² in the Hessians most orbits have 0.01 to 0.02, and
/// a second search takes 6 % off in the median. The few with more reach 0.07, and
/// the fit makes 0.3 of that.
const LARGE_NOISE: f64 = 3.0e-2;

/// The rate of an orbit behind a fit, and the target of the search that found it.
/// Where its noise is large, the search without interpolated Hessians ends on an
/// orbit with other noise, and the one with the smaller bar counts. Noise of the
/// forces is the same in every search, and a second one leaves the bar as it is.
fn quieter_rate<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    mut options: ColdOptions<'_>,
) -> Result<(ColdRate, f64), SiError> {
    let behind_a_fit = SectorOptions {
        behind_a_fit: true,
        ..SectorOptions::default()
    };
    let mut find = |options: &mut ColdOptions<'_>| {
        found_leaving_the_options(
            pes,
            system,
            beta,
            options,
            behind_a_fit,
            crate::orbit_hessians::Missed::Searched,
            |_, _, _| Ok(()),
        )
    };
    let mut taken = options.reborrow(true);
    let first = find(&mut taken)?;
    let (target, curvature) = (taken.ln_kappa_target, taken.curvature);
    let other = curvature == ColdCurvature::Interpolated && !taken.noisy_forces;
    if !(other && first.solver_bar() - first.orbit_bar > LARGE_NOISE) {
        return Ok((first, target));
    }
    options.curvature = ColdCurvature::Surface;
    Ok(match find(&mut options) {
        Ok(second) if second.solver_bar() < first.solver_bar() => (second, options.ln_kappa_target),
        _ => (first, target),
    })
}

/// What `ln κ` of an orbit has too much where it is about to meet another one, from
/// [`ColdRate::meeting`].
///
/// The plain rate has the width of its integral over the energies from the curvature
/// of the action at the orbit, `-dβ/dE`. That goes to zero where two orbits meet, and
/// the rate to infinity, while the integral stays finite. With the mean curvature
/// between the orbit and the top in its place `ln κ` is smaller by half the logarithm
/// of the ratio. That one is up to about 1 on an ordinary barrier, and changes
/// nothing there.
pub(crate) fn growth_at_a_meeting(meeting: Option<f64>) -> f64 {
    meeting
        .filter(|ratio| *ratio > 1.0)
        .map_or(0.0, |ratio| 0.5 * ratio.ln())
}

/// Growth of a plain rate at a meeting, see [`growth_at_a_meeting`], that is still
/// no sign of one. The same limit as that of the coupling to the vibrations across
/// the path.
pub(crate) const SMALL_GROWTH: f64 = 0.25;

/// Part of `growth` that the uniform rate goes without. A smaller growth than
/// [`SMALL_GROWTH`] is in the bar alone: without it the rate comes hardly closer to
/// the exact one on average, and on some barriers it goes away from it.
fn taken_out(growth: f64) -> f64 {
    (growth - SMALL_GROWTH).max(0.0)
}

/// Half the logarithm of [`ColdRate::meeting`] where that is up to 1, for an orbit
/// that turns near a corner of the surface. It is negative.
///
/// Up to 1 the ratio is that of the mean width of the peak over the energies to the one
/// at the orbit. Near a corner the width changes within the peak, and the mean is
/// closer to the whole. On a smooth barrier the width at the orbit is right.
pub(crate) fn growth_beside_a_corner(meeting: Option<f64>) -> Option<f64> {
    meeting
        .filter(|ratio| *ratio > 0.0 && *ratio <= 1.0)
        .map(|ratio| 0.5 * ratio.ln())
}

pub(crate) fn path_of(rate: &ColdRate) -> Result<Orbit, SiError> {
    let map = ChirpMap::from_parts(
        rate.map == ColdMap::Plain,
        rate.theta_star,
        rate.sigma,
        rate.amplitude_mode,
        rate.amplitude,
    )?;
    Ok(Orbit::new(&rate.coeff, rate.k_count, map))
}

/// `ln A` of an orbit.
fn ln_opening(ratio: f64, action_gap: f64) -> f64 {
    action_gap.ln() + ratio.ln() - 2.0 * (ratio - 1.0).ln()
}

/// `δh` of an orbit: what the modes across the path add to `ln κ`.
pub(crate) fn transverse_share(ratio: f64, ln_kappa: f64, action_gap: f64) -> f64 {
    ln_kappa - action_gap - 0.5 * ((4.0 * PI / ratio).ln() + ln_opening(ratio, action_gap))
}

impl OwnOrbit {
    /// Whether this is the orbit at `ratio`. Its own ratio went through a
    /// temperature, and came back with the rounding of that.
    fn is_at(&self, ratio: f64) -> bool {
        (self.ratio - ratio).abs() < 1.0e-9
    }

    /// Hessian products that [`OwnOrbit::with_rate`] takes, each with an energy.
    pub(crate) const PRODUCTS: u64 = CURVATURE_NODES as u64;

    /// Read the orbit behind a returned plain rate. It needs a few products
    /// for the curvature along the path and no new orbit.
    ///
    /// Where the orbit is about to meet another one, the bar has what the plain rate
    /// grows by, and `ln_kappa` goes without what is above [`SMALL_GROWTH`].
    pub fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        beta_c: f64,
        rate: &ColdRate,
    ) -> Result<Self, SiError> {
        let orbit = path_of(rate)?;
        let path = [-rate.action, (rate.b_int - rate.action) / beta];
        let growth = growth_at_a_meeting(rate.meeting);
        let own = Self::read(
            pes,
            system,
            [beta, beta_c],
            &orbit,
            path,
            [rate.log_kappa - taken_out(growth), rate.bar, rate.orbit_bar],
        )?;
        Ok(Self {
            growth,
            force_noise: rate.measured_noise,
            ..own
        })
    }

    /// This orbit with the width of the peak from [`growth_beside_a_corner`]. The rate
    /// goes without all of `growth`, and the bar has its size.
    pub(crate) fn beside_a_corner(self, growth: f64) -> Self {
        Self {
            ln_kappa: self.ln_kappa - growth,
            h: self.h - growth / (self.ratio - 1.0),
            growth: self.growth + growth.abs(),
            ..self
        }
    }

    /// `orbit` with a rate `ln_kappa` that is not its own Gaussian one, such as
    /// that integrated over a soft mode. The orbit may have any Morse index.
    pub(crate) fn with_rate<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        [beta, beta_c]: [f64; 2],
        orbit: &Orbit,
        [ln_kappa, bar]: [f64; 2],
    ) -> Result<Self, SiError> {
        // The orbit rests where it turns, so its energy is the potential there.
        let turn = orbit.at_mapped(0.0);
        let got = pes.evaluate(&turn, 1, turn.len(), 0);
        let depth = system.e_ts
            - got.energy.first().copied().ok_or_else(|| {
                SiError::runtime("the surface returned no energy where the orbit turns")
            })?;
        let gap = beta * depth - orbit.reduced_action(system.masses, beta)?;
        Self::read(
            pes,
            system,
            [beta, beta_c],
            orbit,
            [gap, depth],
            [ln_kappa, bar, 0.0],
        )
    }

    fn read<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        [beta, beta_c]: [f64; 2],
        orbit: &Orbit,
        [action_gap, depth]: [f64; 2],
        [ln_kappa, bar, tolerance]: [f64; 3],
    ) -> Result<Self, SiError> {
        let ratio = beta / beta_c;
        let delta = ratio - 1.0;
        if !(delta > 0.0 && action_gap > 0.0 && depth > 0.0) {
            return Err(SiError::runtime(
                "the orbit does not lie below the barrier on the cold side of the crossover",
            ));
        }
        let ln_a = ln_opening(ratio, action_gap);
        pes.check_orbit(&|angle| orbit.at_mapped(angle))?;
        let mut products = 0;
        pes.set_phase(Phase::Orbit);
        let path = (orbit.coeff.as_slice(), orbit.k_count, orbit.map);
        let moments = orbit_moments(
            pes,
            system.masses,
            path,
            beta,
            system.e_ts,
            CURVATURE_NODES,
            &mut products,
        )?;
        let at_saddle = -4.0 * PI * PI / beta_c;
        let mean = (at_saddle - moments.h) / depth;
        // The parabola through the orbit, the path halfway up and the top.
        let halfway = crate::goswami_factor::raised_curvature(
            &moments,
            system.masses,
            path,
            beta,
            0.5 * depth,
        )?;
        let here = halfway.map_or(mean, |halfway| {
            (4.0 * halfway - 3.0 * moments.h - at_saddle) / depth
        });
        let own = Self {
            ratio,
            ln_kappa,
            bar,
            tolerance,
            action_gap,
            ln_a,
            slope: beta_c * depth / action_gap - (1.0 + ratio) / (ratio * delta),
            h: transverse_share(ratio, ln_kappa, action_gap) / delta,
            next_order: mean / 24.0,
            next_order_here: here / 24.0,
            growth: 0.0,
            force_noise: None,
        };
        let read = [
            own.ln_a,
            own.slope,
            own.h,
            own.next_order,
            own.next_order_here,
        ];
        if read.iter().all(|value| value.is_finite()) {
            Ok(own)
        } else {
            Err(SiError::runtime(
                "the orbit gave a value that is not finite",
            ))
        }
    }

    /// The uniform rate at the temperature of this orbit. Only terms that
    /// fall like `e^{-ΔS}` against the plain rate are read off a model.
    ///
    /// Where a mode stiffens along the orbit and the rate with the second order
    /// of its zero-point energy lies further away than the bar, that rate takes
    /// over, without a step in the temperature. Elsewhere the distance between
    /// the two is a part of the bar.
    pub fn uniform(&self) -> Result<CrossoverRate, SiError> {
        let mut rate = self.of_this_orbit()?;
        if let Ok(moved) = self.moved().of_this_orbit() {
            let change = (moved.ln_kappa - rate.ln_kappa).abs();
            rate.bar.numerical = self.bar.max(self.tolerance + change);
        }
        Ok(rate)
    }

    /// The orbit with `ln κ` moved by its numerical bar without the tolerance.
    fn moved(&self) -> Self {
        let change = self.bar - self.tolerance;
        Self {
            ln_kappa: self.ln_kappa + change,
            h: self.h + change / (self.ratio - 1.0),
            ..*self
        }
    }

    fn of_this_orbit(&self) -> Result<CrossoverRate, SiError> {
        let shape = Shape::alone(self);
        let steady = Shape {
            ln_a: vec![self.ln_a],
            ..shape.clone()
        };
        faded(
            shape.held_weight(self.ratio),
            || self.held(&shape, &steady),
            || self.multiplied(&shape, &steady),
        )
    }

    /// What the rate of this orbit alone leaves out along the path.
    pub(crate) fn left_out(&self) -> f64 {
        self.next_order.abs() + self.next_order_here.abs() + self.growth
    }

    fn part(&self, change: f64, zero_point_push: f64) -> CrossoverBar {
        CrossoverBar {
            next_order: self.left_out(),
            continuation: ALONE_MARGIN * change,
            orbits: 0.0,
            zero_point_push,
            numerical: self.bar,
        }
    }

    fn held(&self, shape: &Shape, steady: &Shape) -> Result<CrossoverRate, SiError> {
        let (ln_kappa, zero_point_push) = shape.held(self.ratio)?;
        let change = shape.held_change(steady, self.ratio)?;
        Ok(CrossoverRate {
            ln_kappa,
            bar: self
                .part(change, shape.held_open(ln_kappa, self.ratio))
                .checked(change)?,
            zero_point_push,
            neighbours_plain: None,
            orbit: shape.orbit(self.ratio),
        })
    }

    /// The rate that multiplies with the factor, or with the second order of the
    /// zero-point energy.
    fn multiplied(&self, shape: &Shape, steady: &Shape) -> Result<CrossoverRate, SiError> {
        let deep = self.action_gap > DEEP_GAP;
        let push = shape.push(self.ratio);
        let with_push = if deep {
            Ok((self.ln_kappa + push, push))
        } else {
            shape.pushed(self.ratio)
        };
        let formula = if deep {
            Ok((self.ln_kappa, 0.0))
        } else {
            shape
                .uniform(self.ratio)
                .and_then(|value| Ok((value, (value - steady.uniform(self.ratio)?).abs())))
        };
        let stiffens = shape.across(self.ratio) < 0.0;
        let (pushed, share) = match (with_push, &formula) {
            (Err(_), Ok((value, _))) if !stiffens => (value + push, push),
            (with_push, _) => with_push?,
        };
        let (value, kept, change) = match formula {
            Ok((value, change)) => {
                let apart = (value - pushed).abs() / self.part(change, 0.0).total();
                let kept = if stiffens {
                    (2.0 - apart).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                (value, kept, change)
            }
            Err(_) if stiffens => (pushed, 0.0, 0.0),
            Err(error) => return Err(error),
        };
        let mut change = kept * change;
        if kept < 1.0 && !deep {
            change += (1.0 - kept) * (pushed - steady.pushed(self.ratio)?.0).abs();
        }
        let least = shape.least_push(self.ratio);
        let open = kept * (value - pushed).abs().max(least) + (1.0 - kept) * push;
        Ok(CrossoverRate {
            ln_kappa: if kept == 1.0 {
                value
            } else {
                pushed + kept * (value - pushed)
            },
            bar: self.part(change, open).checked(change)?,
            zero_point_push: (1.0 - kept) * share,
            neighbours_plain: None,
            orbit: shape.orbit(self.ratio),
        })
    }
}

/// `held` with its `weight`, and `colder` with the rest.
fn faded(
    weight: f64,
    held: impl FnOnce() -> Result<CrossoverRate, SiError>,
    colder: impl FnOnce() -> Result<CrossoverRate, SiError>,
) -> Result<CrossoverRate, SiError> {
    if weight == 0.0 {
        return colder();
    }
    let held = held()?;
    if weight == 1.0 {
        return Ok(held);
    }
    let colder = colder()?;
    let mean = |held: f64, colder: f64| colder + weight * (held - colder);
    let (own, other) = (held.bar, colder.bar);
    Ok(CrossoverRate {
        ln_kappa: mean(held.ln_kappa, colder.ln_kappa),
        bar: CrossoverBar {
            next_order: mean(own.next_order, other.next_order),
            continuation: mean(own.continuation, other.continuation),
            orbits: mean(own.orbits, other.orbits),
            zero_point_push: mean(own.zero_point_push, other.zero_point_push),
            numerical: mean(own.numerical, other.numerical),
        },
        zero_point_push: mean(held.zero_point_push, colder.zero_point_push),
        neighbours_plain: held.neighbours_plain,
        orbit: held.orbit,
    })
}

impl CrossoverFamily {
    /// `β/β_c` from which the orbit that runs three times counts.
    const REPEATED_FROM: f64 = 1.5;
    /// `β/β_c` from which the orbit of the temperature itself is used.
    pub const OWN_ORBIT_FROM: f64 = 1.0 + FAMILY[0];
    /// `β/β_c` from which that orbit is used where the family gives no rate.
    pub const OWN_ORBIT_CAN: f64 = NEAREST_ORBIT;
    /// Largest `β/β_c` a family can answer for.
    pub const COLDEST: f64 = 1.0 + FAMILY[FAMILY.len() - 1];
    /// The same for the family of [`CrossoverFamily::closer`].
    pub const COLDEST_CLOSER: f64 = 1.0 + CLOSER_FAMILY[CLOSER_FAMILY.len() - 1];

    pub fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta_c: f64,
        options: impl Fn() -> ColdOptions<'static>,
    ) -> Result<Self, SiError> {
        Self::at(pes, system, beta_c, None, options, &FAMILY, &[])
    }

    /// A family closer to the crossover, for a rate that the one of [`new`]
    /// refuses. `known` holds the orbits of that one, which are not solved again.
    ///
    /// [`new`]: CrossoverFamily::new
    pub fn closer<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta_c: f64,
        options: impl Fn() -> ColdOptions<'static>,
        known: &[OwnOrbit],
    ) -> Result<Self, SiError> {
        Self::at(pes, system, beta_c, None, options, &CLOSER_FAMILY, known)
    }

    /// [`new`], or [`closer`] with the orbits that are `known`, from a saddle that
    /// has been measured.
    ///
    /// [`new`]: CrossoverFamily::new
    /// [`closer`]: CrossoverFamily::closer
    pub(crate) fn of_saddle<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        saddle: &SaddleModes,
        options: impl Fn() -> ColdOptions<'static>,
        known: Option<&[OwnOrbit]>,
    ) -> Result<Self, SiError> {
        let beta_c = crossover_beta_of(saddle)?;
        let family = if known.is_some() {
            &CLOSER_FAMILY
        } else {
            &FAMILY
        };
        let known = known.unwrap_or_default();
        Self::at(pes, system, beta_c, Some(saddle), options, family, known)
    }

    fn at<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta_c: f64,
        saddle: Option<&SaddleModes>,
        options: impl Fn() -> ColdOptions<'static>,
        family: &[f64],
        known: &[OwnOrbit],
    ) -> Result<Self, SiError> {
        let mut orbits = vec![];
        let mut refused = vec![];
        let mut ladder = None;
        let mut paths = vec![];
        let mut noisy = false;
        for delta in family {
            if let Some(orbit) = known.iter().find(|orbit| orbit.is_at(1.0 + delta)) {
                orbits.push(*orbit);
                continue;
            }
            let beta = beta_c * (1.0 + delta);
            let mut first = options();
            let ladder = ladder.get_or_insert_with(|| {
                Ladder::takes(pes, &first)
                    .then(|| Ladder::new(pes, system, beta_c, saddle).ok())
                    .flatten()
            });
            // What the ladder refuses is left to the march from the saddle.
            if let Some(Ok((orbit, path))) = ladder
                .as_mut()
                .map(|ladder| ladder.climb(pes, *delta, first.reborrow(true)))
            {
                orbits.push(orbit);
                paths.push(path);
                continue;
            }
            let mut solve = |options: ColdOptions<'_>| {
                let (rate, target) = quieter_rate(pes, system, beta, options)?;
                let mut orbit = OwnOrbit::new(pes, system, beta, beta_c, &rate)?;
                // Noise of the forces can leave the orbit further away.
                orbit.tolerance = orbit.tolerance.min(0.5 * target);
                let path = SolvedOrbit::new(orbit.ratio, &rate, rate.hvps)?;
                Ok((orbit, path))
            };
            let orbit = solve(first).or_else(|error: SiError| {
                // The basis of a tighter orbit grows without a limit where the
                // surface is rough.
                if error.stays_on_a_tighter_orbit() {
                    return Err(error);
                }
                solve(ColdOptions {
                    certify: CertifyOptions {
                        strict: true,
                        jacobi_flow: false,
                        feast_hill: false,
                    },
                    // The interpolated one cannot be certified.
                    curvature: ColdCurvature::Surface,
                    ..options()
                })
                .map_err(|_| error)
            });
            match orbit {
                Ok((orbit, path)) => {
                    orbits.push(orbit);
                    paths.push(path);
                }
                Err(error) => {
                    refused.push((1.0 + delta, error.to_string()));
                    // Noise does not spare the orbits at the other temperatures.
                    let left = family.len() - refused.len();
                    noisy |= error.stays_on_a_tighter_orbit();
                    if noisy && left < LEAST_ORBITS {
                        break;
                    }
                }
            }
        }
        if orbits.len() < LEAST_ORBITS {
            let reasons: Vec<String> = refused
                .iter()
                .map(|(ratio, reason)| format!("{reason} at β/β_c = {ratio}"))
                .collect();
            return Err(SiError::runtime(format!(
                "only {} of {} orbits below the crossover were found: {}",
                orbits.len(),
                family.len(),
                reasons.join("; ")
            )));
        }
        Self::of(beta_c, orbits, refused, paths)
    }

    fn of(
        beta_c: f64,
        orbits: Vec<OwnOrbit>,
        refused: Vec<(f64, String)>,
        paths: Vec<SolvedOrbit>,
    ) -> Result<Self, SiError> {
        let fit = Shape::through(&orbits)?;
        let dropped = (0..orbits.len())
            .map(|skip| {
                let mut rest = orbits.clone();
                rest.remove(skip);
                Shape::through(&rest)
            })
            .collect::<Result<_, _>>()?;
        let moved = (0..orbits.len())
            .map(|at| {
                let mut moved = orbits.clone();
                moved[at] = moved[at].moved();
                Shape::through(&moved)
            })
            .collect::<Result<_, _>>()?;
        let line = |part: fn(&OwnOrbit) -> f64| {
            let points: Vec<_> = orbits.iter().map(|o| (o.ratio - 1.0, part(o))).collect();
            fit_polynomial(1, &points, &[])
        };
        let next_order = line(|orbit| orbit.next_order)?;
        let growth = line(|orbit| orbit.growth)?;
        Ok(Self {
            beta_c,
            orbits,
            refused,
            fit,
            dropped,
            moved,
            next_order,
            growth,
            paths,
        })
    }

    /// `ln κ` from the integral over the unstable mode of the barrier with its quartic part,
    /// `πρ / sin(πρ) √π φ erfcx(φ)` with `φ² = A δ² / ρ`. It takes only `A` from the fit, and
    /// is a check of [`Self::uniform`] for `ρ < 1 + 0.36`.
    pub(crate) fn soft_mode(&self, beta: f64) -> Result<f64, SiError> {
        // Both factors have a pole at `ρ = 1`, and their product has none.
        let delta = beta / self.beta_c - 1.0;
        let delta = if delta.abs() < 1e-7 { -1e-7 } else { delta };
        let ratio = 1.0 + delta;
        let ([ln_a, ..], _) = self.fit.at(delta);
        let phi = -delta * (0.5 * ln_a).exp() / ratio.sqrt();
        let pair = PI * ratio / (PI * ratio).sin() * PI.sqrt() * phi;
        if !(pair > 0.0 && pair.is_finite()) {
            return Err(SiError::runtime(
                "the unstable mode of the barrier has no thermal integral at this temperature",
            ));
        }
        Ok(pair.ln() + ln_erfcx(phi)?)
    }

    /// The uniform rate at any temperature, from the orbits of the family alone.
    /// From [`CrossoverFamily::OWN_ORBIT_FROM`] on it has the form of
    /// [`OwnOrbit::uniform`], and next to the crossover it meets that rate there.
    pub fn uniform(&self, beta: f64) -> Result<CrossoverRate, SiError> {
        let ratio = self.ratio(beta)?;
        if ratio < Self::OWN_ORBIT_FROM {
            return self.meeting(ratio, Self::near, self.last_shared());
        }
        self.colder(ratio)
    }

    /// The orbit at [`CrossoverFamily::OWN_ORBIT_FROM`].
    fn last_shared(&self) -> Option<&OwnOrbit> {
        self.orbits
            .iter()
            .find(|orbit| orbit.is_at(Self::OWN_ORBIT_FROM))
    }

    /// The form of [`OwnOrbit::uniform`] with the orbits of the family.
    fn colder(&self, ratio: f64) -> Result<CrossoverRate, SiError> {
        faded(
            self.fit.held_weight(ratio),
            || self.held(ratio),
            || self.near(ratio),
        )
    }

    /// `rate` at `ratio`, moved below the crossover so that it goes over into the
    /// rate from [`CrossoverFamily::OWN_ORBIT_FROM`] on without a step: that of `own`,
    /// the orbit there, or of the family where that orbit gives none. Nothing moves
    /// at the crossover.
    fn meeting(
        &self,
        ratio: f64,
        rate: impl Fn(&Self, f64) -> Result<CrossoverRate, SiError>,
        own: Option<&OwnOrbit>,
    ) -> Result<CrossoverRate, SiError> {
        let mut found = rate(self, ratio)?;
        let end = Self::OWN_ORBIT_FROM;
        if ratio > 1.0 && ratio < end {
            let colder = match own.map(OwnOrbit::uniform) {
                Some(Ok(own)) => Ok(own),
                _ => self.colder(end),
            };
            if let (Ok(colder), Ok(fit)) = (colder, rate(self, end)) {
                found.ln_kappa += (ratio - 1.0) / (end - 1.0) * (colder.ln_kappa - fit.ln_kappa);
            }
        }
        Ok(found)
    }

    fn held(&self, ratio: f64) -> Result<CrossoverRate, SiError> {
        let (ln_kappa, share) = self.fit.held(ratio)?;
        let change = |shape: &Shape| Ok((shape.held(ratio)?.0 - ln_kappa).abs());
        let continuation = self.fit.held_change(&self.fit.flat(), ratio)?;
        let mut orbits = 0.0_f64;
        for shape in &self.dropped {
            orbits = orbits.max(change(shape)?);
        }
        let numerical = self.numerical(change)?;
        let open = self.fit.held_open(ln_kappa, ratio);
        let rate = self.rate(ratio, ln_kappa, [continuation, orbits, numerical], open);
        CrossoverRate {
            zero_point_push: share,
            ..rate
        }
        .checked(continuation)
    }

    /// The formula where it and the integral agree, and else the integral.
    fn near(&self, ratio: f64) -> Result<CrossoverRate, SiError> {
        let rate = self.multiplied(ratio);
        if ratio >= Self::REPEATED_FROM {
            return rate;
        }
        let rate = match rate {
            Ok(rate) => rate,
            Err(error) => return Err(self.stiffened(ratio).err().unwrap_or(error)),
        };
        // Where the integral takes over does not depend on the noise of the fit.
        let bar = CrossoverBar {
            numerical: self.largest_bar(),
            ..rate.bar
        };
        let bar = bar.total() - bar.zero_point_push;
        let apart = rate.ln_kappa - self.fit.under_the_integral(ratio, 1.0)?;
        if apart.abs() <= bar {
            return Ok(rate);
        }
        // No step in the temperature where the integral takes over.
        let kept = (2.0 - apart.abs() / bar).clamp(0.0, 1.0) * apart;
        if kept == 0.0 {
            return self.alone_under(ratio);
        }
        let mut blend = self.integrated(ratio)?;
        blend.ln_kappa += kept;
        blend.bar.continuation += kept.abs();
        blend.bar.numerical = blend.bar.numerical.max(rate.bar.numerical);
        let share = (kept / apart).abs();
        blend.bar.zero_point_push += share * (rate.bar.zero_point_push - blend.bar.zero_point_push);
        Ok(blend)
    }

    /// The rate with the transverse factor under the integral over the energies.
    /// It answers where the factor grows so fast above the crossover that
    /// [`CrossoverFamily::uniform`] gives nothing.
    pub fn bounded(&self, beta: f64) -> Result<CrossoverRate, SiError> {
        self.meeting(self.ratio(beta)?, Self::alone_under, self.last_shared())
    }

    fn alone_under(&self, ratio: f64) -> Result<CrossoverRate, SiError> {
        if ratio >= Self::REPEATED_FROM {
            return Err(SiError::runtime(format!(
                "β/β_c = {ratio:.4} is too cold for the orbits that run once and twice alone"
            )));
        }
        self.stiffened(ratio)?;
        self.integrated(ratio)
    }

    fn integrated(&self, ratio: f64) -> Result<CrossoverRate, SiError> {
        let ln_kappa = self.fit.under_the_integral(ratio, 1.0)?;
        let change = |shape: &Shape, weight: f64| {
            shape
                .under_the_integral(ratio, weight)
                .map(|other| (other - ln_kappa).abs())
        };
        let flat = change(&self.fit.flat(), 1.0)?;
        // The share of a harmonic mode grows with `T` once the mode is
        // classical, and is constant while it is in its ground state.
        let classical = change(&self.fit, 1.0 / ratio.min(1.0))?;
        let mut orbits = 0.0_f64;
        for shape in &self.dropped {
            orbits = orbits.max(change(shape, 1.0)?);
        }
        let numerical = self.numerical(|shape| change(shape, 1.0))?;
        // The integral does not cure what the slope of `ln A` leaves open. That
        // keeps a barrier refused that narrows too fast.
        // Without modes across the path `h` is that slope.
        let mut barrier = self.fit.clone();
        barrier.h.fill(0.0);
        barrier.h[0] = barrier.ln_a[1];
        let slope = (barrier.uniform(ratio)? - barrier.flat().uniform(ratio)?).abs();
        let push = self.fit.push(ratio);
        self.rate(ratio, ln_kappa, [flat + classical, orbits, numerical], push)
            .checked(flat.max(classical).max(slope))
    }

    /// Lawrence's formula as it stands.
    fn multiplied(&self, ratio: f64) -> Result<CrossoverRate, SiError> {
        let ln_kappa = self.fit.uniform(ratio)?;
        let change = |shape: &Shape| shape.uniform(ratio).map(|other| (other - ln_kappa).abs());
        let continuation = change(&self.fit.flat())?;
        let mut orbits = 0.0_f64;
        for shape in &self.dropped {
            orbits = orbits.max(change(shape)?);
        }
        let numerical = self.numerical(change)?;
        let push = if ratio > 1.0 {
            (self.fit.pushed(ratio))
                .map_or(self.fit.push(ratio), |(other, _)| (other - ln_kappa).abs())
                .max(self.fit.least_push(ratio))
        } else {
            0.0
        };
        self.rate(ratio, ln_kappa, [continuation, orbits, numerical], push)
            .checked(continuation)
    }

    /// The measured noise of the forces that asks for the largest target.
    pub(crate) fn force_noise(&self) -> Option<ForceNoise> {
        (self.orbits.iter().filter_map(|orbit| orbit.force_noise))
            .max_by(|a, b| a.target.total_cmp(&b.target))
    }

    fn largest_bar(&self) -> f64 {
        self.orbits.iter().map(|o| o.bar).fold(0.0, f64::max)
    }

    /// What the numerical bars of the orbits make of the rate, from the `change`
    /// of it with a fit.
    fn numerical(&self, change: impl Fn(&Shape) -> Result<f64, SiError>) -> Result<f64, SiError> {
        let mut squares = 0.0;
        for shape in &self.moved {
            squares += change(shape)?.powi(2);
        }
        let tolerance = self.orbits.iter().map(|o| o.tolerance).fold(0.0, f64::max);
        Ok(self.largest_bar().max(tolerance + squares.sqrt()))
    }

    fn rate(
        &self,
        ratio: f64,
        ln_kappa: f64,
        [continuation, orbits, numerical]: [f64; 3],
        push: f64,
    ) -> CrossoverRate {
        let delta = ratio - 1.0;
        // Above the crossover the barrier transmits from its top, and an
        // error of the exponent there enters through `β`.
        let below = delta.max(0.0);
        let growth = horner(&self.growth, below).max(0.0);
        let next_order = (horner(&self.next_order, below).abs() + growth) * ratio.min(1.0);
        CrossoverRate {
            ln_kappa,
            bar: CrossoverBar {
                next_order: NEXT_ORDER_MARGIN * next_order,
                continuation,
                orbits,
                // None above the crossover, all of it where a row has its own
                // orbit, and no step between them.
                zero_point_push: push * (delta / FAMILY[0]).clamp(0.0, 1.0),
                numerical,
            },
            zero_point_push: 0.0,
            neighbours_plain: (delta > 0.0).then(|| self.fit.plain(ratio)),
            orbit: self.fit.orbit(ratio),
        }
    }

    fn stiffened(&self, ratio: f64) -> Result<(), SiError> {
        let taken = self.fit.taken(ratio);
        if taken <= TAKEN_LIMIT {
            return Ok(());
        }
        Err(SiError::runtime(format!(
            "a mode across the path is much stiffer along the orbits than at the saddle: at \
             β/β_c = {ratio:.3} it can take {:.0} % of the barrier away there, and the saddle \
             may no longer limit the rate",
            100.0 * taken
        )))
    }

    fn ratio(&self, beta: f64) -> Result<f64, SiError> {
        let ratio = beta / self.beta_c;
        if !(ratio > 0.0 && ratio.is_finite()) {
            return Err(SiError::value("the uniform rate needs a positive β"));
        }
        let farthest = self.orbits[self.orbits.len() - 1].ratio;
        if ratio > farthest {
            return Err(SiError::runtime(format!(
                "β/β_c = {ratio:.4} lies past the coldest orbit of the family at {farthest:.4}"
            )));
        }
        Ok(ratio)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::PesDeriv;

    /// `exp(-x²)` with an error in its products and none in its forces.
    struct NoisyProducts {
        noise: f64,
    }

    impl NoisyProducts {
        fn at(x: f64) -> [f64; 3] {
            let top = (-x * x).exp();
            [top, -2.0 * x * top, (4.0 * x * x - 2.0) * top]
        }

        fn product(&self, x: &[f64], v: &[f64], phase: f64) -> Vec<f64> {
            let noise = self.noise * (1.0e4 * x[0] + phase).sin();
            vec![(Self::at(x[0])[2] + noise) * v[0]]
        }
    }

    impl Pes for NoisyProducts {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let at: Vec<[f64; 3]> = xs[..n * d].iter().map(|x| Self::at(*x)).collect();
            let part = |order: usize| at.iter().map(|value| value[order]).collect();
            PesDeriv {
                energy: part(0),
                gradient: (deriv >= 1).then(|| part(1)),
                hessian: (deriv >= 2).then(|| part(2)),
            }
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(Self::product(self, x, v, 0.9))
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            Ok(Some(Self::product(self, x, v, 2.9)))
        }
    }

    fn quieter(
        noise: f64,
        curvature: ColdCurvature,
        noisy_forces: bool,
    ) -> Result<(ColdRate, f64), SiError> {
        let beta_c = 12.0;
        let system = ColdSystem {
            masses: &[2.0 * (beta_c / (2.0 * PI)).powi(2)],
            x_ts: &[0.0],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let options = ColdOptions {
            curvature,
            ln_kappa_target: 1.0e-2,
            noisy_forces,
            ..ColdOptions::default()
        };
        quieter_rate(
            &mut NoisyProducts { noise },
            &system,
            1.22 * beta_c,
            options,
        )
    }

    /// A first search that the noise ends without a rate sends it to the default
    /// target. The shared part of the bar then follows from that one. Some of the
    /// larger noises leave no rate.
    #[test]
    fn the_target_is_the_one_of_the_search_that_found_the_orbit() {
        let mut lowered = [0, 0];
        let noises = [2.0e-3, 4.0e-3, 1.45e-2, 1.55e-2, 1.63e-2, 1.88e-2, 1.9e-2];
        for noise in noises
            .into_iter()
            .chain((0..24).map(|at| 0.15 + 0.0175 * f64::from(at)))
        {
            let Ok((rate, target)) = quieter(noise, ColdCurvature::Surface, false) else {
                continue;
            };
            let again = rate.carried_fallback.is_some();
            let expected = if again {
                ColdOptions::default().ln_kappa_target
            } else {
                1.0e-2
            };
            assert_eq!(target, expected, "{noise:e}");
            lowered[usize::from(again)] += 1;
        }
        assert!(lowered.iter().all(|&rates| rates > 0), "{lowered:?}");
    }

    /// The first search ends at the default target, still with interpolated
    /// Hessians: at the smaller noise on a noisier orbit than the direct one, at
    /// the larger on a quieter one.
    #[test]
    fn a_search_with_a_smaller_target_is_followed_by_the_direct_one() -> Result<(), SiError> {
        for noise in [9.2e-3, 1.23e-2] {
            let (direct, _) = quieter(noise, ColdCurvature::Surface, false)?;
            let (kept, _) = quieter(noise, ColdCurvature::Interpolated, false)?;
            assert!(
                kept.bar <= direct.bar,
                "{noise:e}: {} {}",
                kept.bar,
                direct.bar
            );
        }
        Ok(())
    }

    /// Every search has the noise of the forces.
    #[test]
    fn noisy_forces_start_no_second_search() -> Result<(), SiError> {
        let (first, _) = quieter(8.0e-3, ColdCurvature::Interpolated, true)?;
        assert!(first.bar - first.orbit_bar > LARGE_NOISE);
        let (second, _) = quieter(8.0e-3, ColdCurvature::Interpolated, false)?;
        assert!(second.bar < first.bar, "{} {}", second.bar, first.bar);
        Ok(())
    }

    /// The part of the bar for the corrections of a family whose orbits have these
    /// first corrections and growths, at `delta` below the crossover.
    fn next_order_of(corrections: [f64; 4], growths: [f64; 4], delta: f64) -> f64 {
        let beta_c = 12.0;
        let system = ColdSystem {
            masses: &[2.0 * (beta_c / (2.0 * PI)).powi(2)],
            x_ts: &[0.0],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let mut surface = NoisyProducts { noise: 0.0 };
        let family = CrossoverFamily::new(&mut surface, &system, beta_c, ColdOptions::default)
            .expect("the usual orbits");
        let orbits: Vec<_> = (family.orbits.iter().zip(corrections).zip(growths))
            .map(|((orbit, next_order), growth)| OwnOrbit {
                next_order,
                growth,
                ..*orbit
            })
            .collect();
        assert_eq!(orbits.len(), FAMILY.len());
        let options = ColdOptions::default;
        let family = CrossoverFamily::at(
            &mut surface,
            &system,
            beta_c,
            None,
            options,
            &FAMILY,
            &orbits,
        )
        .expect("the same orbits");
        assert!(family.paths.is_empty());
        let rate = family.uniform(beta_c * (1.0 + delta)).expect("a rate");
        rate.bar.next_order
    }

    /// All orbits grow by the same, and their first corrections change sign between them.
    #[test]
    fn corrections_of_opposite_sign_leave_the_growth_in_the_bar() {
        let corrections = [-0.02, -0.01, 0.01, 0.02];
        for delta in [0.02, FAMILY[0], FAMILY[1]] {
            let without = next_order_of(corrections, [0.0; 4], delta);
            let with = next_order_of(corrections, [0.3; 4], delta);
            assert!(
                (with - without - NEXT_ORDER_MARGIN * 0.3).abs() < 1e-12,
                "{delta}: {without} {with}"
            );
        }
    }

    /// The line through the growths falls below zero towards the crossover, where only
    /// the coldest orbit has one.
    #[test]
    fn a_negative_growth_of_the_fit_takes_nothing_from_the_bar() {
        for corrections in [[0.02; 4], [-0.02; 4]] {
            let without = next_order_of(corrections, [0.0; 4], 0.02);
            let with = next_order_of(corrections, [0.0, 0.0, 0.0, 0.5], 0.02);
            assert!((without - NEXT_ORDER_MARGIN * 0.02).abs() < 1e-12);
            assert_eq!(with, without);
            let colder = FAMILY[3];
            let grown = next_order_of(corrections, [0.0, 0.0, 0.0, 0.5], colder);
            assert!(grown > next_order_of(corrections, [0.0; 4], colder) + 0.5);
        }
    }
}
