//! The rate through the crossover of a path whose bend is soft.
//!
//! Where a doubly degenerate bend loses its curvature along the orbit just below the
//! crossover, the orbits of [`CrossoverFamily`] are unstable against it, and `h` has
//! no value that continues above the crossover. Here the mean of the bend over the
//! imaginary time is held straight on every orbit. The shape through those orbits is
//! smooth, and the rate is the mean over the bend `z` at the saddle,
//!
//! ```text
//! κ = ∫d²z e^{-βV(z)} P(z) F(β ω(z)/2π) / ∫d²z e^{-βV₂(z)},
//! ```
//!
//! with `V` the energy of the bent saddle, `V₂` its harmonic part, `P` the other
//! modes across the path, `ω(z)` the frequency over the barrier and `F` the uniform
//! rate of the straight path.
//!
//! No part counts twice. For a harmonic bend whose `ω` changes little, the integral
//! gives exactly the part of `h` that holding the bend takes out of it: the mean of
//! `e^{ΔS(ω)}` over the bend is the curvature that the action loses along it. A strong
//! bend has another `A` and `h` than the straight path. Orbits with the bend held there
//! give both. The derivation is in `docs/derivations/uniform-crossover.md`.

use super::{
    crossover_beta_of, transverse_share, CrossoverFamily, CrossoverRate, OwnOrbit, Shape,
    SolvedOrbit, CLOSER_FAMILY, FAMILY, LEAST_ORBITS, NEAREST_ORBIT,
};
use crate::bend::{HeldBends, RestIntegral, SaddleBend, HELD_BENDS};
use crate::cbe::SaddleModes;
use crate::cold::{cold_ln_kappa_with_unstable_pair, ColdCurvature, ColdOptions, ColdRate, ColdSystem};
use crate::error::SiError;
use crate::pes::Pes;
use crate::step_error::Orbit;
use crate::CertifyOptions;

/// Curvature of the bend on an orbit, over the one at the saddle, below which the
/// harmonic bend no longer describes it.
const SOFT: f64 = 0.5;
/// Least `δh` of an orbit with a bend that soft. A pair with `SOFT` of its curvature
/// adds `-ln SOFT` to it, and stiffer modes take some of that away.
const SOFT_SHARE: f64 = 0.35;
/// Difference in `ln κ` that is rounding.
const SAME: f64 = 1.0e-9;
/// Distance `β/β_c - 1` past which the integral over the bend along the orbit
/// describes a soft one.
const FARTHEST_SOFT: f64 = FAMILY[1];

type HeldPair = [(f64, HeldBends); 2];

/// The straight path through the crossover, and its bend at the saddle.
#[derive(Clone, Debug)]
pub(crate) struct StraightFamily {
    family: CrossoverFamily,
    /// How `A` and `h` change with the bend, at two orbits next to the crossover, and their
    /// `β/β_c - 1`.
    held: HeldPair,
    /// Curvature of the bend at the saddle, in atomic units of a squared frequency.
    curvature: f64,
}

/// A rate integrated over the bend, by its distance from that of the straight path.
#[derive(Clone, Debug)]
pub(crate) struct OverBend {
    pub straight: CrossoverRate,
    /// Change of `ln κ` by the integral over the bend, and its error.
    pub shift: (f64, f64),
    /// What the uniform rate has beyond that of the single orbit at every bend, once
    /// both are integrated, and its error. `None` where some bend has no orbit.
    pub beyond_orbit: Option<(f64, f64)>,
    /// Curvature of the bend at the saddle, in atomic units of a squared frequency.
    pub curvature: f64,
}

/// `ln κ` of the orbit at `beta` with the mean of the bend held straight, in place of
/// a harmonic one. Also returns the orbit and the curvature of the bend over the one at
/// the saddle.
fn straight_orbit<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    bend: &SaddleBend,
    stiffest: f64,
    options: &impl Fn() -> ColdOptions<'static>,
) -> Result<(ColdRate, Orbit, f64), SiError> {
    let mut orbit = None;
    let mut solve = |options: ColdOptions<'_>| {
        cold_ln_kappa_with_unstable_pair(pes, system, beta, options, |coeff, k_count, map| {
            orbit = Some(Orbit::new(coeff, k_count, map));
            Ok(())
        })
    };
    let mut rate = solve(options()).or_else(|error| {
        if error.stays_on_a_tighter_orbit() {
            return Err(error);
        }
        solve(ColdOptions {
            certify: CertifyOptions {
                strict: true,
                jacobi_flow: false,
            },
            curvature: ColdCurvature::Surface,
            ..options()
        })
        .map_err(|_| error)
    })?;
    let orbit = orbit.ok_or_else(|| SiError::runtime("the cold solver returned no orbit"))?;
    let (left, error) = bend.along(pes, system, beta, stiffest, &orbit)?;
    // The pair adds half of the logarithm of its curvature for each direction.
    rate.log_kappa += left.abs().ln();
    rate.bar += error / left.abs();
    if rate.log_kappa.is_finite() {
        Ok((rate, orbit, left))
    } else {
        Err(SiError::runtime(
            "the orbit splits at this temperature, so its harmonic rate is not finite",
        ))
    }
}

/// Largest vibrational frequency of the saddle.
fn stiffest_of(saddle: &SaddleModes) -> f64 {
    (saddle.values.iter())
        .fold(0.0_f64, |a, v| a.max(v.abs()))
        .sqrt()
}

/// Whether the modes across the path of an orbit at `ratio` leave room for a bend
/// that the harmonic one no longer describes.
pub(crate) fn may_be_soft(ratio: f64, ln_kappa: f64, action_gap: f64) -> bool {
    transverse_share(ratio, ln_kappa, action_gap) > SOFT_SHARE
}

/// Whether the harmonic bend fails on an orbit where the bend has `left` of its curvature
/// at the saddle, and `share` is the `δh` with that bend harmonic. A bend that is
/// unstable there has no such share.
fn fails(left: f64, share: f64) -> bool {
    left <= 0.0 || (left < SOFT && share > SOFT_SHARE)
}

/// Whether the harmonic bend fails on the coldest orbit within [`FARTHEST_SOFT`], or on
/// the next one where that is not found.
fn is_soft<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    saddle: &SaddleModes,
    options: &impl Fn() -> ColdOptions<'static>,
) -> Result<bool, SiError> {
    let beta_c = crossover_beta_of(saddle)?;
    let bend = SaddleBend::new(pes, system, beta_c)?;
    let stiffest = stiffest_of(saddle);
    let mut at = |ratio: f64| {
        let (rate, _, left) =
            straight_orbit(pes, system, ratio * beta_c, &bend, stiffest, options)?;
        let harmonic = rate.log_kappa - left.abs().ln();
        Ok(fails(left, transverse_share(ratio, harmonic, -rate.action)))
    };
    at(1.0 + FARTHEST_SOFT).or_else(|_: SiError| at(1.0 + FAMILY[0]))
}

impl StraightFamily {
    /// The family where the harmonic bend fails on an orbit next to the crossover, and
    /// `None` elsewhere. The usual family has no say in it: whether it was built depends
    /// on the other rows, and it can hold the orbit that a soft bend splits off.
    pub(crate) fn where_soft<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        saddle: &SaddleModes,
        options: &impl Fn() -> ColdOptions<'static>,
    ) -> Result<Option<Self>, SiError> {
        if is_soft(pes, system, saddle, options).unwrap_or(false) {
            Self::new(pes, system, saddle, options).map(Some)
        } else {
            Ok(None)
        }
    }

    fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        saddle: &SaddleModes,
        options: &impl Fn() -> ColdOptions<'static>,
    ) -> Result<Self, SiError> {
        let beta_c = crossover_beta_of(saddle)?;
        let bend = SaddleBend::new(pes, system, beta_c)?;
        let stiffest = stiffest_of(saddle);
        let mut paths: Vec<(OwnOrbit, SolvedOrbit)> = vec![];
        let mut refused: Vec<(f64, String)> = vec![];
        // The closer orbits are for a surface on which the others were not found.
        for family in [FAMILY, CLOSER_FAMILY] {
            if paths.len() >= LEAST_ORBITS {
                break;
            }
            for ratio in family.map(|delta| 1.0 + delta) {
                let tried = (paths.iter().map(|(orbit, _)| orbit.ratio))
                    .chain(refused.iter().map(|(at, _)| *at))
                    .any(|at| at == ratio);
                if tried {
                    continue;
                }
                let beta = beta_c * ratio;
                let found = straight_orbit(pes, system, beta, &bend, stiffest, options).and_then(
                    |(rate, orbit, _)| {
                        let own = OwnOrbit::new(pes, system, beta, beta_c, &rate)?;
                        let hvps = rate.hvps;
                        Ok((own, SolvedOrbit { ratio, orbit, hvps }))
                    },
                );
                match found {
                    Ok(found) => paths.push(found),
                    Err(error) => refused.push((ratio, error.to_string())),
                }
            }
        }
        if paths.len() < LEAST_ORBITS {
            let reasons: Vec<String> = (refused.iter())
                .map(|(ratio, reason)| format!("{reason} at β/β_c = {ratio}"))
                .collect();
            return Err(SiError::runtime(format!(
                "only {} orbits with a straight bend were found below the crossover: {}",
                paths.len(),
                reasons.join("; ")
            )));
        }
        paths.sort_by(|(a, _), (b, _)| a.ratio.total_cmp(&b.ratio));
        let near = paths.partition_point(|(orbit, _)| orbit.ratio <= 1.0 + FARTHEST_SOFT);
        let mut held = vec![];
        for (orbit, path) in &paths[near.saturating_sub(2)..][..2] {
            let at = (orbit.ratio * beta_c, orbit.ratio, orbit.h);
            let bends = bend.held(pes, system, at, stiffest, &path.orbit)?;
            held.push((orbit.ratio - 1.0, bends));
        }
        let held = <[_; 2]>::try_from(held)
            .map_err(|_| SiError::runtime("no two orbits hold the bend"))?;
        let (orbits, paths) = paths.into_iter().unzip();
        Ok(Self {
            family: CrossoverFamily::of(beta_c, orbits, refused, paths)?,
            held,
            curvature: bend.curvature,
        })
    }

    pub(crate) fn family(&self) -> &CrossoverFamily {
        &self.family
    }

    /// Largest `β/β_c` it can answer for.
    pub(crate) fn coldest(&self) -> f64 {
        self.family.orbits[self.family.orbits.len() - 1].ratio
    }

    /// Whether the integral over the bend along the orbit exists at `ratio`, given
    /// enough distance to the crossover for an orbit.
    pub(crate) fn has_orbit(ratio: f64) -> bool {
        ratio >= NEAREST_ORBIT
    }

    /// The shape at `ratio` for a molecule with the `bend` whose barrier has `faster`
    /// times the frequency, and `β/β_c` of that barrier. The change with the bend is
    /// carried on in a line through the two orbits of `held`.
    fn bent(
        shape: &Shape,
        held: &HeldPair,
        ratio: f64,
        (bend, faster): (f64, f64),
    ) -> (Shape, f64) {
        let ([ln_a, ..], h) = shape.at(ratio - 1.0);
        let [(near, first), (far, second)] = held;
        let along = ((ratio - 1.0).clamp(0.0, *far) - near) / (far - near);
        let (first, second) = (first.at(bend), second.at(bend));
        let [more_a, more_h] = [0, 1].map(|i| first[i] + along * (second[i] - first[i]));
        let shape = Shape {
            ln_a: vec![ln_a + more_a],
            h: vec![h + more_h],
            flat: shape.flat,
        };
        (shape, ratio * faster)
    }

    fn held_by(&self, change: impl Fn(&HeldBends) -> HeldBends) -> HeldPair {
        self.held.each_ref().map(|(at, held)| (*at, change(held)))
    }

    /// The bend changes both orbits as it changes the nearest one.
    fn held_at_nearest(&self) -> HeldPair {
        self.held_by(|_| self.held[0].1.clone())
    }

    /// `ln κ` at `ratio` for the straight path with that `shape` and a bend, as in
    /// [`Self::bent`], with `share` of [`Shape::uniform`].
    pub(super) fn ln_factor(
        &self,
        shape: &Shape,
        ratio: f64,
        share: f64,
        held: (f64, f64),
    ) -> Result<f64, SiError> {
        let (shape, own) = Self::bent(shape, &self.held, ratio, held);
        shape.near(own, share)
    }

    /// The rate at `beta` integrated over the bend.
    pub(crate) fn rate<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
    ) -> Result<OverBend, SiError> {
        let ratio = self.family.ratio(beta)?;
        // No row reads one of these orbits alone, so the rate meets the family.
        let straight = if ratio < CrossoverFamily::OWN_ORBIT_FROM {
            self.family.meeting(ratio, CrossoverFamily::near, None)?
        } else {
            self.family.colder(ratio)?
        };
        let fit = &self.family.fit;
        let near = self.family.near(ratio).ok();
        let form = Form {
            multiplied: near.map_or(1.0, |near| fit.share_multiplied(ratio, near.ln_kappa)),
            held: fit.share_held(ratio),
        };
        let uniform = |shape: &Shape, held: &HeldPair| {
            let (shape, held) = (shape.clone(), held.clone());
            move |bend: f64, faster: f64| {
                let (shape, own) = Self::bent(&shape, &held, ratio, (bend, faster));
                shape.blended(own, form)
            }
        };
        let plain = |shape: &Shape, held: &HeldPair| {
            let (shape, held) = (shape.clone(), held.clone());
            move |bend: f64, faster: f64| -> Result<f64, SiError> {
                let (shape, own) = Self::bent(&shape, &held, ratio, (bend, faster));
                if own <= 1.0 {
                    return Err(SiError::runtime("this bend has no orbit"));
                }
                Ok(shape.plain(own))
            }
        };
        let rest = RestIntegral::new(pes, system, beta, uniform(fit, &self.held))?;
        let shift = |shape: &Shape, held: &HeldPair| -> Result<(f64, f64), SiError> {
            let factor = uniform(shape, held);
            let (mean, error) = rest.ln_mean(&factor)?;
            Ok((mean - factor(0.0, 1.0)?, error))
        };
        let beyond = |shape: &Shape, held: &HeldPair| -> Result<(f64, f64), SiError> {
            let (mean, error) = rest.ln_mean(uniform(shape, held))?;
            let (orbit, _) = rest.ln_mean(plain(shape, held))?;
            Ok((mean - orbit, error))
        };
        let with_error = |value: &dyn Fn(&Shape, &HeldPair) -> Result<(f64, f64), SiError>| {
            let (middle, quadrature) = value(fit, &self.held)?;
            let change = |shape: &Shape, held: &HeldPair| -> Result<f64, SiError> {
                Ok((value(shape, held)?.0 - middle).abs())
            };
            let mut orbits = 0.0_f64;
            for shape in &self.family.dropped {
                orbits = orbits.max(change(shape, &self.held)?);
            }
            let mut error = quadrature + orbits + change(&fit.flat(), &self.held)?;
            for held in [self.held_at_nearest(), self.held_by(HeldBends::on_beads)] {
                error += change(fit, &held)?;
            }
            let mut bends = 0.0_f64;
            for at in 0..HELD_BENDS - 1 {
                bends = bends.max(change(fit, &self.held_by(|held| held.without(at)))?);
            }
            Ok::<_, SiError>((middle, error + bends))
        };
        Ok(OverBend {
            straight,
            shift: with_error(&shift)?,
            beyond_orbit: Some(ratio)
                .filter(|ratio| *ratio > 1.0)
                .and_then(|_| with_error(&beyond).ok()),
            curvature: self.curvature,
        })
    }
}

impl Shape {
    /// How much of [`Self::uniform`] is in `ln_kappa`, which lies between that and
    /// the integral with the modes across the path under it.
    pub(super) fn share_multiplied(&self, ratio: f64, ln_kappa: f64) -> f64 {
        if ratio >= CrossoverFamily::REPEATED_FROM {
            return 1.0;
        }
        let forms = self
            .uniform(ratio)
            .ok()
            .zip(self.under_the_integral(ratio, 1.0).ok());
        match forms {
            // The two are nearly the same without modes across the path.
            Some((outside, under)) if (outside - ln_kappa).abs() > SAME => {
                ((ln_kappa - under) / (outside - under)).clamp(0.0, 1.0)
            }
            _ => 1.0,
        }
    }

    /// Weight of [`Self::held`] in the rate of the straight path. Below the crossover it
    /// grows until the family has the form of an orbit alone.
    fn share_held(&self, ratio: f64) -> f64 {
        let whole = CrossoverFamily::OWN_ORBIT_FROM;
        let grown = ((ratio - 1.0) / (whole - 1.0)).clamp(0.0, 1.0);
        grown * self.held_weight(ratio.max(whole))
    }

    /// The rate in the `form` of the straight path, which every bend has. Without a value
    /// of [`Self::uniform`] the integral stands for it.
    fn blended(&self, ratio: f64, form: Form) -> Result<f64, SiError> {
        if form.held == 1.0 {
            return Ok(self.held(ratio)?.0);
        }
        let near = self.near(ratio, form.multiplied)?;
        if form.held == 0.0 {
            return Ok(near);
        }
        Ok(near + form.held * (self.held(ratio)?.0 - near))
    }

    /// [`Self::uniform`] with that `share`, and the integral for the rest of it or where
    /// it has no value.
    pub(super) fn near(&self, ratio: f64, share: f64) -> Result<f64, SiError> {
        let outside = self.uniform(ratio);
        if ratio >= CrossoverFamily::REPEATED_FROM || (share == 1.0 && outside.is_ok()) {
            return outside;
        }
        let under = self.under_the_integral(ratio, 1.0)?;
        Ok(outside.map_or(under, |outside| under + share * (outside - under)))
    }
}

/// What the rate of the straight path is made of.
#[derive(Clone, Copy, Debug)]
struct Form {
    /// Share of [`Shape::uniform`], next to the integral with the modes under it.
    multiplied: f64,
    /// Share of [`Shape::held`].
    held: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(a: f64, h: f64) -> Shape {
        Shape {
            ln_a: vec![a.ln()],
            h: vec![h],
            flat: false,
        }
    }

    #[test]
    fn a_harmonic_bend_fails_where_it_is_soft_and_adds_much() {
        for (left, share, expected) in [
            (0.4, 0.5, true),
            (0.4, 0.3, false),
            (0.6, 0.5, false),
            (-2.0, 0.0, true),
        ] {
            assert_eq!(fails(left, share), expected, "{left} {share}");
        }
    }

    /// The straight molecule has the straight rate in the integral over the bend.
    #[test]
    fn a_bend_takes_the_form_of_the_straight_rate() {
        let shape = shape(9.0, 2.7);
        for ratio in [0.5, 0.9, 1.2] {
            let outside = shape.uniform(ratio).expect("a rate");
            let under = shape.under_the_integral(ratio, 1.0).expect("a rate");
            assert!((outside - under).abs() > 1.0e-3, "{outside} {under}");
            for share in [0.0, 0.3, 1.0] {
                let rate = under + share * (outside - under);
                let found = shape.share_multiplied(ratio, rate);
                assert!((found - share).abs() < 1.0e-9, "{found} {share}");
                let form = |held| Form {
                    multiplied: found,
                    held,
                };
                let blended = shape.blended(ratio, form(0.0)).expect("a rate");
                assert!((blended - rate).abs() < 1.0e-9, "{blended} {rate}");
                if ratio > 1.0 {
                    let held = shape.held(ratio).expect("a rate").0;
                    let blended = shape.blended(ratio, form(0.25)).expect("a rate");
                    let expected = rate + 0.25 * (held - rate);
                    assert!((blended - expected).abs() < 1.0e-9, "{blended} {expected}");
                }
            }
        }
    }
}
