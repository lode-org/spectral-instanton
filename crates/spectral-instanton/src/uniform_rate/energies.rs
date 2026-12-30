//! The energies behind the rate of one orbit, from the level of the reactants
//! up.
//!
//! A rate is `∫ N(E) e^{-βE} dE`, and the one of a single orbit is that
//! integral by steepest descent over every energy. `E` is the total energy: the
//! orbit, the vibrations across it and the rotation. Separate reactants have
//! none below their lowest level `E₀`. Where both sides of the barrier have a
//! well, orbits below `E₀` exist and the plain rate counts them.
//!
//! The orbits of the higher temperatures give `N(E)` from `E₀` up. The plain
//! rate at `b` is `√(2π) s(b) e^{G(b)}`, with `s²` the second derivative of the
//! action gap, and `e^{G(b)}` is `N(E) e^{-bE}` at `E = -G'(b)`. Without modes
//! across the path `N` is `e^{-W(E)}`. The modes spread the energy to
//! `σ² = G''(b)`, so `N` has the factor `s/σ` with them, and with
//! `dE = -σ² db` the integral is `∫ e^{G(b) + (b - β) E(b)} s(b) σ(b) db` up to
//! the `b` where `E = E₀`.

use super::outside::Factors;
use super::{fit_polynomial, horner, Outside, OwnOrbit};
use crate::bend::Spectrum;
use crate::error::SiError;
use crate::soft_mode::ln_erfcx;
use crate::spectral::{log_two_sinh, PI};

/// Distance from the reactant level, in spreads of the energy, from which on
/// the rate stays as it is.
pub const UNTOUCHED: f64 = 3.0;
/// Distance below which the energies are integrated.
const INTEGRATED: f64 = 2.0;
/// Spreads by which one orbit can miss the mean energy of a rate that is
/// integrated over a soft mode.
const SOFT_MARGIN: f64 = 1.0;
/// Orbits for the integral lie at `β/β_c` of `FIRST STEP^j`, so that several
/// temperatures share them.
const FIRST: f64 = 1.06;
const STEP: f64 = 1.25;
/// Closest that an orbit of that grid comes to the one of the row.
const APART: f64 = 1.08;
/// Fall of the logarithm of the integrand at which no warmer orbit is needed.
const FALL: f64 = 6.0;
/// The same for a colder one. A barrier without a well has no orbit at the
/// level, and each colder one costs more than the last.
const COLDER_FALL: f64 = 4.0;
const MOST_COLDER: usize = 2;
/// Orbits between the last one above the level and the first one below it, and
/// how close to the level, in spreads, the last one needs none.
const MOST_BETWEEN: usize = 2;
const CLOSE: f64 = 0.3;
const LEAST_ORBITS: usize = 3;
/// Degree of the polynomial for the modes across the path where the orbits show
/// the curvature of the gap less well than [`CURVATURE`], as the change of
/// `ln s` with the degree of the fit.
const ACROSS: usize = 2;
const CURVATURE: f64 = 3.0e-3;
/// Most that this polynomial may miss an orbit. Modes that change more than that
/// need the prefactor of each orbit.
const MOST_ACROSS: f64 = 0.1;
/// Most that the fit may miss the action gap of an orbit.
const MOST_MISS: f64 = 0.1;
const POINTS: usize = 2000;
/// Relative step in `β` of the derivatives.
const DIFFERENCE: f64 = 1.0e-2;
/// Largest energy, in spreads, at which the integral may end as if at the level.
const AT_LEVEL: f64 = 1.0e-2;

/// `N(E)` over the semiclassical one, as the mean between two energies above the
/// reactant level, and again for each way in which it can be wrong. The orbits
/// do not see the potential beside the barrier. Next to the level the wave there
/// is not semiclassical. Without a path out there it stays one, and
/// [`Rest::threshold`] stands for it.
fn threshold_factor(outside: Option<&Outside>, from: f64, to: f64) -> Factors {
    outside.map_or(Factors::default().map(|_| 1.0), |outside| {
        outside.mean(from, to)
    })
}

/// The saddle against the level of the reactants.
#[derive(Clone, Debug)]
pub struct Threshold {
    pub beta_c: f64,
    /// Saddle energy above the lowest level of the reactants.
    pub barrier: f64,
    /// Vibrations of the saddle, without the unstable one.
    pub frequencies: Vec<f64>,
    /// Half the number of rotations of the saddle whose energy is there for the
    /// reaction.
    pub half_rotations: f64,
}

/// What the prefactor of the orbits holds. It decides how close to the level the
/// mean energy that one orbit shows has to be for the integral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Reach {
    /// The Gaussian fluctuations.
    Gaussian,
    /// An integral over a soft mode. It changes fast with the temperature,
    /// which one orbit does not show, so the integral also runs
    /// [`SOFT_MARGIN`] further out.
    SoftMode,
}

impl Reach {
    fn untouched(self) -> f64 {
        match self {
            Self::Gaussian => UNTOUCHED,
            Self::SoftMode => UNTOUCHED + SOFT_MARGIN,
        }
    }

    fn integrated(self) -> f64 {
        match self {
            Self::Gaussian => INTEGRATED,
            Self::SoftMode => UNTOUCHED + SOFT_MARGIN,
        }
    }
}

/// What the integral leaves open. None is a bound.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rest {
    /// What the potential beside the barrier leaves open in the factor of the
    /// wave there. Where that factor is not known, what a level of a well next to
    /// the reactant level, or the reflection there, can change:
    /// `2 ln⟨√(1 + Q/ε)⟩` over the energies `ε` above the level, with
    /// `Q = ħ²ω²/4V` for the crossover frequency and the barrier above the
    /// level. The wave gives each side a factor between about `√(Q/ε)` and its
    /// inverse for `ε` below `Q`, and one above.
    pub threshold: f64,
    /// Largest change when one orbit is dropped, and the energies beyond the
    /// orbits.
    pub orbits: f64,
}

impl Rest {
    pub fn total(&self) -> f64 {
        self.threshold + self.orbits
    }
}

/// The energies of one plain rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Energies {
    /// Mean energy above the reactant level.
    pub mean: f64,
    pub spread: f64,
    /// Added to `ln κ` for the energies from the level up alone.
    pub shift: f64,
    pub rest: Rest,
    /// Part of `rest.threshold` for a mode that turns soft beside the barrier,
    /// see [`SOFT_LOSS`].
    pub soft: f64,
    /// An orbit of the integral lies below the level, so there is a well on
    /// both sides.
    pub below: bool,
    /// `β/β_c` of the further orbits.
    pub orbits_at: Vec<f64>,
    /// Why they were not where they should have been.
    pub refusal: Option<String>,
}

/// What is left of the error of `ln κ` for a mode that turns soft beside the
/// barrier. Such a mode is far from harmonic on the barrier, and the integral over
/// it takes only a part of that. The wave beside the barrier is not the reason: the
/// error is as large where every reactant is fast. Close coupling on models of an
/// atom and a rotor gave 0.15 to 0.36 at 60 and 40 K.
const SOFT_LOSS: f64 = 0.4;

impl Energies {
    fn allow_for_soft_mode(&mut self, outside: Option<&Outside>, weight: f64) {
        if outside.is_some_and(|outside| outside.soft) {
            self.soft = weight * SOFT_LOSS;
            self.rest.threshold += self.soft;
        }
    }

    /// What a level higher by `bar` changes, for a normal distribution of the
    /// energies. That is close, because `bar` is small against the spread.
    pub fn if_level_moves(&self, bar: f64) -> Result<f64, SiError> {
        if bar == 0.0 || self.spread == 0.0 {
            return Ok(0.0);
        }
        let share = |mean: f64| ln_share(mean / self.spread);
        Ok((share(self.mean - bar)? - share(self.mean)?).abs())
    }
}

/// The action gap of an orbit from its `ln A`, and the logarithm of the factor
/// before `e^G` in its `κ`.
fn gap_of(ln_a: f64, ratio: f64) -> f64 {
    ln_a.exp() * (ratio - 1.0).powi(2) / ratio
}

fn ln_prefactor(orbit: &OwnOrbit) -> f64 {
    ln_prefactor_of(orbit.ln_a, orbit.h, orbit.ratio)
}

fn ln_prefactor_of(ln_a: f64, h: f64, ratio: f64) -> f64 {
    0.5 * ((4.0 * PI / ratio).ln() + ln_a) + (ratio - 1.0) * h
}

/// `ln(√(2π) s)` for the second derivative of the gap in `β/β_c`.
fn ln_along(curvature: f64, ratio: f64) -> f64 {
    0.5 * (2.0 * PI * curvature).ln() + ratio.ln()
}

/// Some orbits as polynomials in `β_c/β`. `ln A` goes to a constant in the cold,
/// where a polynomial in `ln β` swings between and beyond orbits.
///
/// Along one coordinate the prefactor is `√(2π) s`, with `s²` the second
/// derivative of the gap. Its logarithm less that of `√(2π) s` is what the modes
/// across the path do. It enters the energies with two derivatives, so an error
/// of `s` counts much more there than in the rate.
struct Band {
    middle: f64,
    half: f64,
    ln_a: Vec<f64>,
    across: Across,
    /// Largest miss of the action gap at an orbit.
    miss: f64,
}

/// The modes across the path between the orbits.
enum Across {
    /// The `h` of each orbit, less the `s` of the gap. Right where the orbits
    /// show `s`, however fast a mode changes.
    Exact(Vec<f64>),
    /// One slow change through all orbits, which leaves out the error of `s`.
    Smooth(Vec<f64>),
}

impl Band {
    /// `smooth` as in [`Across`], or as the orbits show it.
    fn through(orbits: &[OwnOrbit], smooth: Option<bool>) -> Result<Self, SiError> {
        let ends = (1.0 / orbits[0].ratio, 1.0 / orbits[orbits.len() - 1].ratio);
        let (middle, half) = (0.5 * (ends.0 + ends.1), 0.5 * (ends.1 - ends.0));
        let at = |read: &dyn Fn(&OwnOrbit) -> f64| -> Vec<(f64, f64)> {
            orbits
                .iter()
                .map(|orbit| ((1.0 / orbit.ratio - middle) / half, read(orbit)))
                .collect()
        };
        let gap_to = |degree: usize| {
            fit_polynomial(
                degree,
                &at(&|orbit| orbit.ln_a),
                &at(&|orbit| -orbit.slope * orbit.ratio * orbit.ratio * half),
            )
        };
        let mut band = Self {
            middle,
            half,
            ln_a: gap_to(orbits.len() - 1)?,
            across: Across::Exact(fit_polynomial(
                orbits.len() - 1,
                &at(&|orbit| orbit.h),
                &[],
            )?),
            miss: 0.0,
        };
        let lower: Vec<f64> = (orbits.iter().map(|orbit| band.curvature(orbit.ratio))).collect();
        band.ln_a = gap_to(orbits.len())?;
        band.miss = (orbits.iter())
            .map(|orbit| (band.gap(orbit.ratio) - gap_of(orbit.ln_a, orbit.ratio)).abs())
            .fold(0.0, f64::max);
        if !(band.miss < MOST_MISS) {
            return Err(SiError::runtime(
                "the orbits of the different temperatures do not lie on one smooth curve",
            ));
        }
        let mut across = Vec::with_capacity(orbits.len());
        let mut error = 0.0_f64;
        for (orbit, lower) in orbits.iter().zip(lower) {
            let curvature = band.curvature(orbit.ratio);
            if !(curvature > 0.0) {
                return Err(not_falling());
            }
            let change = 0.5 * (lower / curvature).ln().abs();
            error = error.max(if change.is_nan() {
                f64::INFINITY
            } else {
                change
            });
            let along = ln_along(curvature, orbit.ratio);
            across.push((band.x(orbit.ratio), ln_prefactor(orbit) - along));
        }
        let slow = fit_polynomial(ACROSS.min(orbits.len() - 1), &across, &[])?;
        let follows =
            || (across.iter()).all(|(x, exact)| (horner(&slow, *x) - exact).abs() < MOST_ACROSS);
        if smooth.unwrap_or_else(|| error > CURVATURE && follows()) {
            band.across = Across::Smooth(slow);
        }
        Ok(band)
    }

    fn is_smooth(&self) -> bool {
        matches!(self.across, Across::Smooth(_))
    }

    fn x(&self, ratio: f64) -> f64 {
        (1.0 / ratio - self.middle) / self.half
    }

    fn gap(&self, ratio: f64) -> f64 {
        gap_of(horner(&self.ln_a, self.x(ratio)), ratio)
    }

    fn across(&self, ratio: f64) -> f64 {
        let x = self.x(ratio);
        match &self.across {
            Across::Smooth(across) => horner(across, x),
            Across::Exact(h) => {
                ln_prefactor_of(horner(&self.ln_a, x), horner(h, x), ratio)
                    - ln_along(self.curvature(ratio), ratio)
            }
        }
    }

    /// Second derivative of the gap in `β/β_c`.
    fn curvature(&self, ratio: f64) -> f64 {
        let step = DIFFERENCE * ratio;
        let near = [ratio + step, ratio, ratio - step];
        derivatives(near.map(|ratio| self.gap(ratio)), step)[1]
    }
}

fn not_falling() -> SiError {
    SiError::runtime("the energy of the orbits does not fall on cooling")
}

/// First and second derivative from three values `step` apart, colder first.
fn derivatives([colder, here, warmer]: [f64; 3], step: f64) -> [f64; 2] {
    [
        (colder - warmer) / (2.0 * step),
        (colder - 2.0 * here + warmer) / (step * step),
    ]
}

/// The rate at one `b`.
#[derive(Clone, Copy)]
struct Moments {
    /// `G`.
    ln_weight: f64,
    /// Mean energy above the level.
    mean: f64,
    /// `σ²` and `s²`.
    variance: f64,
    of_path: f64,
}

impl Moments {
    /// `ln` of `N(E) e^{-βE}` at the mean energy at `own_beta`.
    fn ln_density(&self, own_beta: f64, beta: f64) -> f64 {
        self.ln_weight + (own_beta - beta) * self.mean + 0.5 * (self.of_path / self.variance).ln()
    }
}

/// What one orbit alone tells, without the change of its prefactor with the
/// shape of the barrier.
#[derive(Clone, Copy)]
struct Rough {
    ln_weight: f64,
    mean: f64,
    variance: f64,
}

struct Integral {
    /// Against the plain rate of the row.
    ln: f64,
    threshold: f64,
    /// What the energies beyond the orbits leave open.
    open: f64,
    /// At the row, where it lies in the range.
    own: Option<Moments>,
    below: bool,
}

/// Largest change of `ln` from the first to the others.
fn widest(all: Factors) -> f64 {
    (all.iter()).fold(0.0, |most: f64, one| most.max((one / all[0]).ln().abs()))
}

/// `ln` of the part of a Gaussian above `-z` spreads from its mean.
pub(crate) fn ln_share(z: f64) -> Result<f64, SiError> {
    let x = z / 2.0_f64.sqrt();
    if x > 0.0 {
        let missing = 0.5 * (ln_erfcx(x)? - x * x).exp();
        return Ok((-missing).ln_1p());
    }
    Ok(ln_erfcx(-x)? - x * x - 2.0_f64.ln())
}

impl Threshold {
    /// Rate of the harmonic saddle against its reactant level, up to a constant
    /// and without the factor `1/β`.
    fn ln_harmonic(&self, beta: f64) -> Result<f64, SiError> {
        let mut ln = -self.half_rotations * beta.ln() - beta * self.barrier;
        for frequency in &self.frequencies {
            ln -= log_two_sinh(0.5 * beta * frequency)?;
        }
        Ok(ln)
    }

    /// Energy of the vibrations and rotations above their ground state.
    fn heat(&self, beta: f64) -> f64 {
        let vibrations = (self.frequencies.iter())
            .map(|frequency| frequency / (beta * frequency).exp_m1())
            .sum::<f64>();
        vibrations + self.half_rotations / beta
    }

    fn moments(&self, band: &Band, ratio: f64) -> Result<Moments, SiError> {
        let beta = ratio * self.beta_c;
        let step = DIFFERENCE * beta;
        let near = [1.0 + DIFFERENCE, 1.0, 1.0 - DIFFERENCE];
        let mut weights = [0.0; 3];
        for (weight, scale) in weights.iter_mut().zip(near) {
            *weight = self.ln_harmonic(beta * scale)?
                + band.gap(ratio * scale)
                + band.across(ratio * scale);
        }
        let [slope, variance] = derivatives(weights, step);
        let moments = Moments {
            ln_weight: weights[1],
            mean: -slope,
            variance,
            of_path: band.curvature(ratio) / (self.beta_c * self.beta_c),
        };
        let falls = moments.variance > 0.0 && moments.of_path > 0.0;
        if falls && moments.mean.is_finite() && moments.ln_weight.is_finite() {
            Ok(moments)
        } else {
            Err(not_falling())
        }
    }

    /// `ln` of the plain rate of an orbit, on the scale of [`Moments::ln_weight`].
    fn ln_rate(&self, orbit: &OwnOrbit) -> Result<f64, SiError> {
        let beta = orbit.ratio * self.beta_c;
        let gap = gap_of(orbit.ln_a, orbit.ratio);
        Ok(self.ln_harmonic(beta)? + gap + ln_prefactor(orbit) - beta.ln())
    }

    fn rough(&self, orbit: &OwnOrbit) -> Result<Rough, SiError> {
        let beta = orbit.ratio * self.beta_c;
        let step = DIFFERENCE * beta;
        let ln_a = |ratio: f64| {
            orbit.ln_a - orbit.slope * orbit.ratio * orbit.ratio * (1.0 / ratio - 1.0 / orbit.ratio)
        };
        let across = orbit.h - orbit.slope;
        let mut weights = [0.0; 3];
        for (weight, scale) in weights
            .iter_mut()
            .zip([1.0 + DIFFERENCE, 1.0, 1.0 - DIFFERENCE])
        {
            *weight = self.ln_harmonic(beta * scale)?
                + gap_of(ln_a(orbit.ratio * scale), orbit.ratio * scale)
                + across * (orbit.ratio * scale - 1.0);
        }
        let [slope, variance] = derivatives(weights, step);
        Ok(Rough {
            ln_weight: weights[1],
            mean: -slope,
            variance,
        })
    }

    /// Mean energy of the plain rate above the level and its spread, zero where
    /// one orbit does not show it.
    pub fn of_one_orbit(&self, orbit: &OwnOrbit) -> Result<[f64; 2], SiError> {
        let own = self.rough(orbit)?;
        Ok([own.mean, own.variance.max(0.0).sqrt()])
    }

    /// Energy below which the wave outside the barrier is not semiclassical.
    pub fn quantum(&self) -> f64 {
        let frequency = 2.0 * PI / self.beta_c;
        0.25 * frequency * frequency / self.top()
    }

    /// The barrier with the zero-point energies.
    fn top(&self) -> f64 {
        self.barrier + 0.5 * self.frequencies.iter().sum::<f64>()
    }

    /// Width of a barrier of that height and frequency, in mass-weighted length.
    pub fn width(&self) -> f64 {
        (2.0 * self.top()).sqrt() * self.beta_c / (2.0 * PI)
    }

    /// Whether the energies of the row come close enough to the level for the
    /// wave beside the barrier to matter.
    pub fn is_close(&self, orbit: &OwnOrbit, reach: Reach) -> Result<bool, SiError> {
        let [mean, spread] = self.of_one_orbit(orbit)?;
        Ok(spread <= 0.0 || mean < reach.untouched() * spread)
    }

    /// The energies of `orbit`, the one of the row. `solve` returns the orbit
    /// at a `β/β_c`.
    pub fn energies(
        &self,
        orbit: &OwnOrbit,
        reach: Reach,
        outside: Option<&Outside>,
        solve: impl FnMut(f64) -> Result<OwnOrbit, SiError>,
    ) -> Result<Energies, SiError> {
        let [mean, spread] = self.of_one_orbit(orbit)?;
        let beta = orbit.ratio * self.beta_c;
        // One orbit does not show how fast its energy falls where the barrier
        // ends, and a colder one than that is close to the level.
        let known = spread > 0.0;
        let z = mean / spread;
        let mut energies = Energies {
            mean,
            spread,
            shift: 0.0,
            rest: Rest::default(),
            soft: 0.0,
            below: mean < self.heat(beta),
            orbits_at: Vec::new(),
            refusal: None,
        };
        if known && z >= reach.untouched() {
            return Ok(energies);
        }
        if !known || z < reach.integrated() {
            match self.integrate(orbit, outside, solve, &mut energies) {
                Ok(()) => {
                    energies.allow_for_soft_mode(outside, 1.0);
                    return Ok(energies);
                }
                Err(error) if known => energies.refusal = Some(error.to_string()),
                Err(error) => return Err(error),
            }
        }
        let share = ln_share(z)?;
        let ([factor, open], threshold) = self.gaussian_threshold(outside, mean, spread);
        energies.rest = Rest {
            threshold: if outside.is_some() { open } else { threshold },
            orbits: share.abs(),
        };
        // From the integral to a rate that stays as it is without a step. What a
        // missing path leaves out has no value to go over to.
        let part = if z < reach.integrated() {
            1.0
        } else if outside.is_some() {
            reach.untouched() - z
        } else {
            0.0
        };
        energies.shift = part * (share + factor);
        energies.rest.threshold += (1.0 - part) * factor.abs();
        energies.allow_for_soft_mode(outside, part);
        Ok(energies)
    }

    /// For a Gaussian of energies above the level: `ln` of the factor beside the
    /// barrier with what it is known to, and the most that it could be without a
    /// path there.
    fn gaussian_threshold(
        &self,
        outside: Option<&Outside>,
        mean: f64,
        spread: f64,
    ) -> ([f64; 2], f64) {
        let (quantum, top) = (self.quantum(), mean.max(0.0) + 6.0 * spread);
        let (mut plain, mut bound, mut sums) = (0.0, 0.0, Factors::default());
        let width = top / POINTS as f64;
        for i in 0..POINTS {
            let energy = width * (i as f64 + 0.5);
            // The smallest square is taken out, or a mean far below the level
            // leaves nothing.
            let far = (energy - mean) / spread;
            let least = (-mean / spread).max(0.0);
            let weight = (0.5 * (least * least - far * far)).exp();
            let factor = threshold_factor(outside, energy - 0.5 * width, energy + 0.5 * width);
            plain += weight;
            bound += weight * (1.0 + quantum / energy).sqrt();
            for (sum, factor) in sums.iter_mut().zip(factor) {
                *sum += weight * factor;
            }
        }
        let factor = (sums[0] / plain).ln();
        ([factor, widest(sums)], 2.0 * (bound / plain).ln())
    }

    /// What an energy above the lowest level of the saddle, with all of its rotations,
    /// has above the reactant level.
    fn above_level(&self, beta: f64) -> f64 {
        self.top() + (self.half_rotations - 1.5) / beta
    }

    fn moments_of(&self, known: &Spectrum, beta: f64) -> [f64; 2] {
        let [mean, spread] = known.moments();
        [mean + self.above_level(beta), spread]
    }

    /// [`Threshold::is_close`] of a rate at `beta` whose energies are known.
    pub(crate) fn is_near(&self, known: &Spectrum, beta: f64) -> bool {
        let [mean, spread] = self.moments_of(known, beta);
        mean < UNTOUCHED * spread
    }

    /// [`Threshold::energies`] of a rate at `beta` whose energies are known. `known` has
    /// them above the lowest level of the saddle, with all of its rotations.
    pub(crate) fn of_spectrum(
        &self,
        known: &Spectrum,
        beta: f64,
        outside: Option<&Outside>,
    ) -> Result<Energies, SiError> {
        let up = self.above_level(beta);
        let [mean, spread] = self.moments_of(known, beta);
        let mut energies = Energies {
            mean,
            spread,
            shift: 0.0,
            rest: Rest::default(),
            soft: 0.0,
            below: mean < self.heat(beta),
            orbits_at: Vec::new(),
            refusal: None,
        };
        if !self.is_near(known, beta) {
            return Ok(energies);
        }
        let quantum = self.quantum();
        let (mut plain, mut inside, mut bound) = (0.0, 0.0, 0.0);
        let mut sums = Factors::default();
        for (energy, share) in &known.shares {
            plain += share;
            let to = energy + up + 0.5 * known.width;
            if to <= 0.0 {
                continue;
            }
            let from = (to - known.width).max(0.0);
            let share = share * (to - from) / known.width;
            inside += share;
            bound += share * (1.0 + quantum / (0.5 * (from + to))).sqrt();
            for (sum, factor) in sums.iter_mut().zip(threshold_factor(outside, from, to)) {
                *sum += share * factor;
            }
        }
        if !(sums[0] > 0.0) {
            return Err(SiError::runtime(
                "this rate has no energy above the reactant level",
            ));
        }
        // As in [`Threshold::energies`], without a step to a rate that stays as it is.
        let part = ((UNTOUCHED - energies.mean / spread) / (UNTOUCHED - INTEGRATED)).min(1.0);
        let shift = (sums[0] / plain).ln();
        energies.shift = part * shift;
        energies.rest.threshold = (1.0 - part) * shift.abs()
            + if outside.is_some() {
                part * widest(sums)
            } else {
                2.0 * (bound / inside).ln()
            };
        energies.allow_for_soft_mode(outside, part);
        Ok(energies)
    }

    fn integrate(
        &self,
        orbit: &OwnOrbit,
        outside: Option<&Outside>,
        mut solve: impl FnMut(f64) -> Result<OwnOrbit, SiError>,
        energies: &mut Energies,
    ) -> Result<(), SiError> {
        let beta = orbit.ratio * self.beta_c;
        let ln_density = |orbit: &OwnOrbit, rough: Rough| {
            rough.ln_weight + (orbit.ratio * self.beta_c - beta) * rough.mean
        };
        let own = self.rough(orbit)?;
        let mut orbits = vec![*orbit];
        let mut failed = None;

        let step_of = |ratio: f64| (ratio / FIRST).ln() / STEP.ln();
        let mut step = step_of(orbit.ratio / APART).floor();
        let mut highest = f64::NEG_INFINITY;
        if own.mean >= 0.0 {
            highest = ln_density(orbit, own);
        }
        while step >= 0.0 {
            let next = match solve(FIRST * STEP.powf(step)) {
                Ok(next) => next,
                Err(error) => {
                    failed = Some(error);
                    break;
                }
            };
            step -= 1.0;
            orbits.insert(0, next);
            let rough = self.rough(&next)?;
            if rough.mean < 0.0 {
                continue;
            }
            let ln = ln_density(&next, rough);
            highest = highest.max(ln);
            if ln < highest - FALL && orbits.len() >= LEAST_ORBITS {
                break;
            }
        }

        let mut step = step_of(orbit.ratio * APART).ceil();
        for _ in 0..MOST_COLDER {
            let coldest = &orbits[orbits.len() - 1];
            let rough = self.rough(coldest)?;
            if rough.mean <= 0.0 || ln_density(coldest, rough) < highest - COLDER_FALL {
                break;
            }
            match solve(FIRST * STEP.powf(step)) {
                Ok(next) => orbits.push(next),
                Err(error) => {
                    failed = Some(error);
                    break;
                }
            }
            step += 1.0;
        }
        // One orbit below the level closes the range, and the colder ones tell
        // nothing about the energies above it.
        let mut closes = None;
        let mut further: Vec<f64> = Vec::new();
        for (index, one) in orbits.iter().enumerate() {
            if self.rough(one)?.mean < 0.0 {
                closes = Some(index);
                break;
            }
        }
        if let Some(index) = closes {
            orbits.truncate((index + 1).max(LEAST_ORBITS));
            // The energies between the last orbit above the level and the first
            // below it can carry most of a cold rate.
            let mut first_below = index;
            for _ in 0..MOST_BETWEEN {
                if first_below == 0 {
                    break;
                }
                let above = &orbits[first_below - 1];
                let rough = self.rough(above)?;
                if ln_density(above, rough) < highest - COLDER_FALL
                    || rough.mean < CLOSE * rough.variance.max(0.0).sqrt()
                {
                    break;
                }
                // Orbits closer than that turn their noise into a slope.
                let between = (above.ratio * orbits[first_below].ratio).sqrt();
                if between < APART * above.ratio {
                    break;
                }
                let Ok(next) = solve(between) else { break };
                orbits.insert(first_below, next);
                further.push(next.ratio);
                if self.rough(&next)?.mean < 0.0 {
                    orbits.truncate((first_below + 1).max(LEAST_ORBITS));
                } else {
                    first_below += 1;
                }
            }
        }
        if orbits.len() < LEAST_ORBITS {
            return Err(failed.unwrap_or_else(|| {
                SiError::runtime("there are too few orbits between this one and the crossover")
            }));
        }
        if orbits[0].ratio >= orbit.ratio {
            return Err(failed.unwrap_or_else(|| {
                SiError::runtime("no warmer orbit shows the energies above those of this one")
            }));
        }

        // Where the energy flattens out above the level, the polynomials can turn
        // before the coldest orbit. Without it the tail beyond the next one
        // stands for those energies, and what it leaves open goes into the bar.
        let (whole, change) = loop {
            match self.with_change(&orbits, orbit, outside) {
                Ok(found) => break found,
                Err(error) => {
                    if let Some(ratio) = further.pop() {
                        if orbits.len() > LEAST_ORBITS {
                            orbits.retain(|one| one.ratio != ratio);
                        }
                        continue;
                    }
                    let colder = orbits[orbits.len() - 1].ratio > orbit.ratio;
                    if !colder || orbits.len() == LEAST_ORBITS {
                        return Err(error);
                    }
                    orbits.pop();
                }
            }
        };
        if let Some(own) = whole.own {
            energies.mean = own.mean;
            energies.spread = own.variance.sqrt();
        }
        energies.below = whole.below;
        energies.shift = whole.ln;
        energies.rest = Rest {
            threshold: whole.threshold,
            orbits: change + whole.open,
        };
        energies.orbits_at = (orbits.iter().map(|one| one.ratio))
            .filter(|ratio| *ratio != orbit.ratio)
            .collect();
        Ok(())
    }

    /// The integral, and the largest change when one orbit is dropped.
    fn with_change(
        &self,
        orbits: &[OwnOrbit],
        row: &OwnOrbit,
        outside: Option<&Outside>,
    ) -> Result<(Integral, f64), SiError> {
        let smooth = Band::through(orbits, None)?.is_smooth();
        let whole = self.over(orbits, smooth, row, orbits, outside)?;
        let mut change = 0.0_f64;
        if orbits.len() > LEAST_ORBITS {
            for skip in 1..orbits.len() - 1 {
                let mut fewer = orbits.to_vec();
                fewer.remove(skip);
                let other = self.over(&fewer, smooth, row, orbits, outside)?;
                change = change.max((other.ln - whole.ln).abs());
            }
        }
        Ok((whole, change))
    }

    /// Integral of `N(E) e^{-βE}` from the level to the energy at the coldest
    /// orbit, over its value there, and the most that it can be. `ln N` is
    /// concave, so its tangent is the most. The curvature at the orbit is close
    /// for a barrier without a well. The integral comes once for each of the
    /// factors of [`threshold_factor`].
    fn colder(
        &self,
        end: Moments,
        slope: f64,
        outside: Option<&Outside>,
    ) -> Result<(Factors, f64), SiError> {
        if end.mean <= 0.0 {
            return Ok((Factors::default(), 0.0));
        }
        let most = if slope * end.mean > 1.0e-9 {
            -(-slope * end.mean).exp_m1() / slope
        } else {
            end.mean
        };
        // `∫₀^m exp(-s x - x²/2σ²) dx`
        let scale = (2.0 * end.variance).sqrt();
        let start = 0.5 * slope * scale;
        let stop = start + end.mean / scale;
        let fall = (start * start - stop * stop).exp();
        let area = ln_erfcx(start)?.exp() - fall * ln_erfcx(stop)?.exp();
        let plain = 0.5 * PI.sqrt() * scale * area;
        if outside.is_none() {
            return Ok((Factors::default().map(|_| plain), most));
        }
        let (mut sums, mut all) = (Factors::default(), 0.0);
        let width = end.mean / POINTS as f64;
        for i in 0..POINTS {
            let energy = width * (i as f64 + 0.5);
            let down = end.mean - energy;
            let weight = (-slope * down - 0.5 * down * down / end.variance).exp();
            let factor = threshold_factor(outside, energy - 0.5 * width, energy + 0.5 * width);
            all += weight;
            for (sum, factor) in sums.iter_mut().zip(factor) {
                *sum += weight * factor;
            }
        }
        Ok((sums.map(|sum| plain * sum / all), most * sums[0] / all))
    }

    /// The integral over the energies of `range`, with `N` from `orbits`.
    fn over(
        &self,
        orbits: &[OwnOrbit],
        smooth: bool,
        row: &OwnOrbit,
        range: &[OwnOrbit],
        outside: Option<&Outside>,
    ) -> Result<Integral, SiError> {
        let band = Band::through(orbits, Some(smooth))?;
        let beta = row.ratio * self.beta_c;
        let unit = self.ln_rate(row)?;
        let ends = [range[0].ratio, range[range.len() - 1].ratio];
        let warmest = self.moments(&band, ends[0])?;
        let last = self.rough(&range[range.len() - 1])?;
        let mut coldest = self.moments(&band, ends[1]);
        let [warm, mut cold] = ends.map(f64::ln);
        // The polynomials can turn beyond the last energy that is needed.
        let past = |here: &Result<Moments, SiError>| match here {
            Ok(here) => here.mean < 0.0,
            Err(_) => last.mean < 0.0,
        };
        let crosses = past(&coldest);
        if crosses {
            let mut above = warm;
            for _ in 0..60 {
                let middle = 0.5 * (above + cold);
                if past(&self.moments(&band, middle.exp())) {
                    cold = middle;
                } else {
                    above = middle;
                }
            }
            cold = above;
            coldest = self.moments(&band, cold.exp());
        }
        let coldest = coldest?;
        if crosses && coldest.mean > AT_LEVEL * coldest.variance.sqrt() {
            return Err(not_falling());
        }
        let (quantum, width) = (self.quantum(), (cold - warm) / POINTS as f64);
        let (mut sums, mut bound) = (Factors::default(), [0.0; 2]);
        for i in 0..POINTS {
            let here = (warm + (i as f64 + 0.5) * width).exp();
            let moments = self.moments(&band, here)?;
            let half = 0.5 * moments.variance * here * self.beta_c * width;
            let factor = threshold_factor(outside, moments.mean - half, moments.mean + half);
            let own = here * self.beta_c;
            let weight = (moments.ln_weight - unit + (own - beta) * moments.mean).exp()
                * (moments.variance * moments.of_path).sqrt()
                * own
                * width;
            for (sum, factor) in sums.iter_mut().zip(factor) {
                *sum += weight * factor;
            }
            bound[0] += weight;
            bound[1] += weight * (1.0 + quantum / moments.mean.max(f64::MIN_POSITIVE)).sqrt();
        }
        let [hot, own_cold] = [ends[0], ends[1]].map(|end| end * self.beta_c);
        // Between nothing and this. The value takes the middle.
        let warmer = 0.5 * (warmest.ln_density(hot, beta) - unit).exp() / (beta - hot)
            * threshold_factor(outside, warmest.mean, warmest.mean)[0];
        let at_end = (coldest.ln_density(own_cold, beta) - unit).exp();
        let (likely, most) = if crosses {
            (Factors::default(), 0.0)
        } else {
            self.colder(coldest, own_cold - beta, outside)?
        };
        let most = most * at_end;
        let mut all = sums;
        for (sum, likely) in all.iter_mut().zip(likely) {
            *sum += likely * at_end + warmer;
        }
        let (inside, likely) = (all[0], likely[0] * at_end);
        if !(sums[0] > 0.0 && all.iter().all(|sum| sum.is_finite())) {
            return Err(SiError::runtime(
                "no orbit has an energy above the reactant level",
            ));
        }
        let own = (row.ratio <= ends[1]).then(|| self.moments(&band, row.ratio).ok());
        let below = last.mean < self.heat(own_cold) || self.rough(row)?.mean < self.heat(beta);
        Ok(Integral {
            ln: inside.ln(),
            threshold: if outside.is_some() {
                widest(all)
            } else {
                2.0 * (bound[1] / bound[0]).ln()
            },
            open: ((most - likely + warmer) / inside).ln_1p() + band.miss,
            own: own.flatten(),
            below,
        })
    }
}

#[cfg(test)]
mod tests;
