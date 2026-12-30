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
//! give both, each at the same distance from the crossover of its own bent molecule.
//! The derivation is in `docs/derivations/uniform-crossover.md`.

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

/// How `A` and `h` change with the bend, with the distance `β/β_c - 1` of each bent
/// molecule from its own crossover, the nearest one first. There are at least two.
type HeldOrbits = Vec<(f64, HeldBends)>;

/// The straight path through the crossover, and its bend at the saddle.
#[derive(Clone, Debug)]
pub(crate) struct StraightFamily {
    family: CrossoverFamily,
    held: HeldOrbits,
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

/// Whether a harmonic bend describes the orbits next to the crossover.
pub(crate) enum SoftBend {
    /// It does, or the saddle has no bend. With the orbit that showed it.
    Harmonic(Option<SolvedOrbit>),
    /// It does not, and this holds the bend straight.
    Soft(Box<StraightFamily>),
    /// It does not, and nothing else was found.
    Refused(SiError),
}

/// Whether the harmonic bend fails on the coldest orbit within [`FARTHEST_SOFT`], or on
/// the next one where that is not found. Also returns that orbit.
fn is_soft<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    saddle: &SaddleModes,
    (beta_c, bend): (f64, &SaddleBend),
    options: &impl Fn() -> ColdOptions<'static>,
) -> Result<(bool, SolvedOrbit), SiError> {
    let stiffest = stiffest_of(saddle);
    let mut at = |ratio: f64| {
        let (rate, orbit, left) =
            straight_orbit(pes, system, ratio * beta_c, bend, stiffest, options)?;
        let harmonic = rate.log_kappa - left.abs().ln();
        let hvps = rate.hvps;
        let soft = fails(left, transverse_share(ratio, harmonic, -rate.action));
        Ok((soft, SolvedOrbit { ratio, orbit, hvps }))
    };
    at(1.0 + FARTHEST_SOFT).or_else(|_: SiError| at(1.0 + FAMILY[0]))
}

impl StraightFamily {
    /// The family where the harmonic bend fails on an orbit next to the crossover. The
    /// usual family has no say in it: whether it was built depends on the other rows, and
    /// it can hold the orbit that a soft bend splits off. It is an error where no orbit
    /// tells whether the bend is soft. `held` asks for the family whatever the bend is.
    pub(crate) fn where_soft<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        saddle: &SaddleModes,
        options: &impl Fn() -> ColdOptions<'static>,
        held: bool,
    ) -> Result<SoftBend, SiError> {
        let Ok(beta_c) = crossover_beta_of(saddle) else {
            return Ok(SoftBend::Harmonic(None));
        };
        let Ok(bend) = SaddleBend::new(pes, system, beta_c) else {
            return Ok(SoftBend::Harmonic(None));
        };
        if !held {
            let (soft, orbit) = is_soft(pes, system, saddle, (beta_c, &bend), options)?;
            if !soft {
                return Ok(SoftBend::Harmonic(Some(orbit)));
            }
        }
        let family = Self::new(pes, system, saddle, (beta_c, &bend), options);
        Ok(family.map_or_else(SoftBend::Refused, |family| SoftBend::Soft(Box::new(family))))
    }

    fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        saddle: &SaddleModes,
        (beta_c, bend): (f64, &SaddleBend),
        options: &impl Fn() -> ColdOptions<'static>,
    ) -> Result<Self, SiError> {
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
                let found = straight_orbit(pes, system, beta, bend, stiffest, options).and_then(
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
        for (orbit, path) in &paths[near.saturating_sub(2)..] {
            let at = (orbit.ratio * beta_c, orbit.ratio);
            match bend.held(pes, system, at, stiffest, &path.orbit) {
                Ok(bends) => held.push((orbit.ratio - 1.0, bends)),
                // The colder ones say how the change goes on, and it can do without.
                Err(_) if held.len() >= 2 => break,
                Err(error) => return Err(error),
            }
        }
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

    /// The shape for a molecule with the `bend` whose barrier has `faster` times the
    /// frequency, and `β/β_c` of that barrier where the straight one has `ratio`. The
    /// change with the bend goes in a line from each orbit of `held` to the next. The
    /// first of these lines is carried on to the crossover and above it. Past the last
    /// orbit the change stays as it is there: a line would let it grow without a limit,
    /// and a small part of the bends could then take over the integral.
    ///
    /// Everything counts from the crossover of the bent molecule. The strong bends of a
    /// barrier that they make thinner are below theirs where the straight molecule is
    /// above its own, and an orbit there needs no continuation. Past `end`, where the
    /// straight orbits end, the shape stays as it is there.
    fn bent(
        shape: &Shape,
        (held, end): (&HeldOrbits, f64),
        ratio: f64,
        (bend, faster): (f64, f64),
    ) -> (Shape, f64) {
        let own = ratio * faster;
        let colder = held.partition_point(|(at, _)| *at < own - 1.0).max(1);
        let (near, first) = &held[colder - 1];
        let first = first.at(bend);
        let next = held
            .get(colder)
            .map(|(far, second)| (far - near, second.at(bend)));
        let mut shape = shape.clone();
        for (which, fit) in [&mut shape.ln_a, &mut shape.h].into_iter().enumerate() {
            let slope = next.map_or(0.0, |(step, second)| (second[which] - first[which]) / step);
            fit.resize(fit.len().max(2), 0.0);
            fit[0] += first[which] - near * slope;
            fit[1] += slope;
        }
        if own - 1.0 > end {
            let ([ln_a, ..], h) = shape.at(end);
            shape.ln_a = vec![ln_a];
            shape.h = vec![h];
        }
        (shape, own)
    }

    fn held_by(&self, change: impl Fn(&HeldBends) -> HeldBends) -> HeldOrbits {
        (self.held.iter())
            .map(|(at, held)| (*at, change(held)))
            .collect()
    }

    /// The bend changes every orbit as it changes the nearest one.
    fn held_at_nearest(&self) -> HeldOrbits {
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
        let end = self.coldest() - 1.0;
        let (bent, own) = Self::bent(shape, (&self.held, end), ratio, held);
        let form = Form {
            multiplied: share,
            held: 0.0,
        };
        bent.blended_beside(shape, own, form)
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
        let end = self.coldest() - 1.0;
        let uniform = |shape: &Shape, held: &HeldOrbits| {
            let (shape, held) = (shape.clone(), held.clone());
            move |bend: f64, faster: f64| {
                let (bent, own) = Self::bent(&shape, (&held, end), ratio, (bend, faster));
                bent.blended_beside(&shape, own, form)
            }
        };
        let plain = |shape: &Shape, held: &HeldOrbits| {
            let (shape, held) = (shape.clone(), held.clone());
            move |bend: f64, faster: f64| -> Result<f64, SiError> {
                let (shape, own) = Self::bent(&shape, (&held, end), ratio, (bend, faster));
                if own <= 1.0 {
                    return Err(SiError::runtime("this bend has no orbit"));
                }
                Ok(shape.plain(own))
            }
        };
        let rest = RestIntegral::new(pes, system, beta, uniform(fit, &self.held))?;
        let shift = |shape: &Shape, held: &HeldOrbits| -> Result<(f64, f64), SiError> {
            let factor = uniform(shape, held);
            let (mean, error) = rest.ln_mean(&factor)?;
            Ok((mean - factor(0.0, 1.0)?, error))
        };
        let beyond = |shape: &Shape, held: &HeldOrbits| -> Result<(f64, f64), SiError> {
            let (mean, error) = rest.ln_mean(uniform(shape, held))?;
            let (orbit, _) = rest.ln_mean(plain(shape, held))?;
            Ok((mean - orbit, error))
        };
        let with_error = |value: &dyn Fn(&Shape, &HeldOrbits) -> Result<(f64, f64), SiError>| {
            let (middle, quadrature) = value(fit, &self.held)?;
            let change = |shape: &Shape, held: &HeldOrbits| -> Result<f64, SiError> {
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

    /// [`Self::blended`] for a bent molecule, where `straight` is the shape without the
    /// bend. Where the other motions stiffen along the orbit, a factor outside the
    /// integral over the energies grows without a limit above the crossover, and that of
    /// the orbit that runs twice does so above twice its time. Under the integral of
    /// [`Self::held`] it fades, and the smaller of the two is the rate. What the two forms
    /// differ by without the bend stays in it.
    fn blended_beside(&self, straight: &Self, ratio: f64, form: Form) -> Result<f64, SiError> {
        let outside = self.blended(ratio, form)?;
        let stiffens = |shape: &Self| shape.at(ratio - 1.0).1;
        if stiffens(self) >= stiffens(straight).min(0.0) {
            return Ok(outside);
        }
        let under = |shape: &Self| shape.held(ratio).map(|(rate, _)| rate);
        let under = under(self)? + straight.blended(ratio, form)? - under(straight)?;
        Ok(outside.min(under))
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
    use crate::bend::held_bends;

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

    /// A straight shape, and a change with the bend that is linear in the distance from
    /// the crossover: `[a, b, c, d]` for `a + bδ` in `ln A` and `c + dδ` in `h`.
    fn bent_shape([a, b, c, d]: [f64; 4]) -> (Shape, HeldOrbits) {
        let straight = Shape {
            ln_a: vec![2.0, -0.7, 0.4],
            h: vec![-0.5, 3.0],
            flat: false,
        };
        let held = [0.22, 0.36, 0.6, 1.0].map(|at| {
            let change = move |r: f64| [(a + b * at) * r * r, (c + d * at) * r * r];
            (at, held_bends(1.0, change))
        });
        (straight, held.to_vec())
    }

    /// `A` keeps its slope, so the action of the bent orbits is that of one family.
    #[test]
    fn a_bent_molecule_has_its_shape_at_its_own_crossover() {
        let (straight, held) = bent_shape([0.3, 0.8, -0.2, 1.5]);
        let at = |ratio: f64, bend: f64, faster: f64| {
            StraightFamily::bent(&straight, (&held, 1.0), ratio, (bend, faster))
        };
        let close = |found: f64, wanted: f64| {
            assert!((found - wanted).abs() < 1.0e-12, "{found} {wanted}");
        };
        for (ratio, faster) in [(0.8, 1.5), (0.9, 1.2), (1.1, 1.3), (0.9, 0.8)] {
            let (shape, own) = at(ratio, 1.0, faster);
            close(own, ratio * faster);
            let delta = own - 1.0;
            let ([ln_a, slope, second], h) = shape.at(delta);
            let ([ln_a_0, slope_0, second_0], h_0) = straight.at(delta);
            close(ln_a - ln_a_0, 0.3 + 0.8 * delta);
            close(slope - slope_0, 0.8);
            close(second, second_0);
            close(h - h_0, -0.2 + 1.5 * delta.max(0.0));
            // A straight molecule keeps the straight shape.
            let (shape, _) = at(ratio, 0.0, 1.0);
            assert_eq!(shape.at(0.3), straight.at(0.3));
        }
        // Past the coldest orbit nothing is carried on.
        let (shape, own) = at(1.5, 1.0, 1.6);
        let (last, _) = at(1.0, 1.0, 2.0);
        let ([ln_a, slope, _], h) = shape.at(own - 1.0);
        close(ln_a, last.at(1.0).0[0]);
        close(h, last.at(1.0).1);
        assert_eq!(slope, 0.0);
    }

    /// The change with the bend is what the orbits say it is at each of them, and past
    /// the last one it stays. Carried on in the line of the first two, `ln A` would grow
    /// here by 1.4 for each step in `β/β_c`, where the colder orbits see it level off.
    #[test]
    fn the_change_with_the_bend_goes_no_further_than_the_orbits_that_hold_it() {
        let (straight, _) = bent_shape([0.0; 4]);
        let measured = [
            (0.22, [-0.5, 0.8]),
            (0.36, [-0.3, 0.2]),
            (0.6, [-0.1, -1.0]),
            (1.0, [0.0, -3.0]),
        ];
        let held = measured.map(|(at, [a, h])| (at, held_bends(1.0, |r| [a * r * r, h * r * r])));
        let change = |orbits: usize, delta: f64| {
            let held = held[..orbits].to_vec();
            let (shape, own) =
                StraightFamily::bent(&straight, (&held, 1.0), 1.0 + delta, (1.0, 1.0));
            let (bent, straight) = (shape.at(own - 1.0), straight.at(own - 1.0));
            [bent.0[0] - straight.0[0], bent.1 - straight.1]
        };
        let close = |found: [f64; 2], wanted: [f64; 2]| {
            let apart = (found.iter().zip(&wanted)).map(|(x, y)| (x - y).abs());
            assert!(apart.fold(0.0, f64::max) < 1.0e-9, "{found:?} {wanted:?}");
        };
        for (orbit, (at, wanted)) in measured.into_iter().enumerate() {
            for orbits in 2..=held.len() {
                let last = measured[orbits - 1];
                let wanted = if orbit < orbits { wanted } else { last.1 };
                close(change(orbits, at), wanted);
                close(change(orbits, at + 1.0e-12), wanted);
            }
        }
        close(change(4, 0.48), [-0.2, -0.4]);
        // Above the crossover the line of the first two goes on.
        close(change(4, 0.0), change(2, 0.0));
    }

    /// The factor outside the integral over the energies grows with the distance above
    /// the crossover where the other motions stiffen.
    #[test]
    fn a_bent_molecule_far_above_its_own_crossover_has_no_large_rate() {
        let (straight, held) = bent_shape([1.0, 0.0, -10.0, 0.0]);
        let form = Form {
            multiplied: 1.0,
            held: 0.0,
        };
        let rates = |faster: f64, bend: f64| {
            let (bent, own) = StraightFamily::bent(&straight, (&held, 1.0), 0.8, (bend, faster));
            let beside = bent.blended_beside(&straight, own, form).expect("a rate");
            (beside, bent.blended(own, form).expect("a rate"))
        };
        let [above, below] = [-1.0e-9, 1.0e-9].map(|off| rates(1.25 + off, 1.0).0);
        assert!((above - below).abs() < 1.0e-6, "{above} {below}");
        // The second turn of the orbit has the same factor.
        let (found, alone) = rates(2.2, 1.0);
        assert!(found < alone && alone - found < 0.5, "{found} {alone}");
        let mut last = above;
        for faster in [1.0, 0.8, 0.6, 0.4] {
            let (found, alone) = rates(faster, 1.0);
            assert!(found < last && found < 1.0, "{found} {last}");
            assert!(alone > found + 1.0, "{alone} {found}");
            last = found;
            let (found, alone) = rates(faster, 0.0);
            assert_eq!(found, alone, "the straight molecule keeps its rate");
        }
    }
}
