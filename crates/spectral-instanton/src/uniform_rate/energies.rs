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

use super::{fit_polynomial, horner, OwnOrbit};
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
const LEAST_ORBITS: usize = 3;
const POINTS: usize = 2000;
/// Relative step in `β` of the derivatives.
const DIFFERENCE: f64 = 1.0e-2;
/// Largest energy, in spreads, at which the integral may end as if at the level.
const AT_LEVEL: f64 = 1.0e-2;

/// `N(E)` over the semiclassical one, for `energy` above the reactant level.
/// The orbits do not see the potential outside the barrier. Next to the level
/// the wave there is not semiclassical, and [`Rest::threshold`] stands for that.
fn threshold_factor(_energy: f64) -> f64 {
    1.0
}

/// The saddle against the level of the reactants.
#[derive(Clone, Debug)]
pub struct Threshold {
    pub beta_c: f64,
    /// Saddle energy above the lowest level of the reactants.
    pub barrier: f64,
    /// Vibrations of the saddle, without the unstable one.
    pub frequencies: Vec<f64>,
    /// Half the number of rotations of the saddle.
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

/// What the integral leaves open. None is a bound.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rest {
    /// What a level of a well next to the reactant level, or the reflection
    /// there, can change: `2 ln⟨√(1 + Q/ε)⟩` over the energies `ε` above the
    /// level, with `Q = ħ²ω²/4V` for the crossover frequency and the barrier
    /// above the level. The wave gives each side a factor between about
    /// `√(Q/ε)` and its inverse for `ε` below `Q`, and one above.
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
    /// An orbit of the integral lies below the level, so there is a well on
    /// both sides.
    pub below: bool,
    /// `β/β_c` of the further orbits.
    pub orbits_at: Vec<f64>,
    /// Why they were not where they should have been.
    pub refusal: Option<String>,
}

impl Energies {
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

/// `ln A` and `h` of some orbits as polynomials in `β_c/β`. Both go to a constant
/// in the cold, where a polynomial in `ln β` swings between and beyond orbits.
struct Band {
    middle: f64,
    half: f64,
    ln_a: Vec<f64>,
    h: Vec<f64>,
}

impl Band {
    fn through(orbits: &[OwnOrbit]) -> Result<Self, SiError> {
        let ends = (1.0 / orbits[0].ratio, 1.0 / orbits[orbits.len() - 1].ratio);
        let (middle, half) = (0.5 * (ends.0 + ends.1), 0.5 * (ends.1 - ends.0));
        let at = |read: &dyn Fn(&OwnOrbit) -> f64| -> Vec<(f64, f64)> {
            orbits
                .iter()
                .map(|orbit| ((1.0 / orbit.ratio - middle) / half, read(orbit)))
                .collect()
        };
        Ok(Self {
            middle,
            half,
            ln_a: fit_polynomial(
                orbits.len(),
                &at(&|orbit| orbit.ln_a),
                &at(&|orbit| -orbit.slope * orbit.ratio * orbit.ratio * half),
            )?,
            h: fit_polynomial(orbits.len() - 1, &at(&|orbit| orbit.h), &[])?,
        })
    }

    fn alone(orbit: &OwnOrbit) -> Self {
        Self {
            middle: 1.0 / orbit.ratio,
            half: 1.0,
            ln_a: vec![orbit.ln_a, -orbit.slope * orbit.ratio * orbit.ratio],
            h: vec![orbit.h],
        }
    }

    /// The action gap, and `ln κ` without it.
    fn parts(&self, ratio: f64) -> [f64; 2] {
        let x = (1.0 / ratio - self.middle) / self.half;
        let (ln_a, delta) = (horner(&self.ln_a, x), ratio - 1.0);
        [
            ln_a.exp() * delta * delta / ratio,
            0.5 * ((4.0 * PI / ratio).ln() + ln_a) + delta * horner(&self.h, x),
        ]
    }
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

/// `ln` of the part of a Gaussian above `-z` spreads from its mean.
fn ln_share(z: f64) -> Result<f64, SiError> {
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
        let of_path = |scale: f64| {
            let gaps = near.map(|near| band.parts(ratio * scale * near)[0]);
            derivatives(gaps, step * scale)[1]
        };
        let mut weights = [0.0; 3];
        for (weight, scale) in weights.iter_mut().zip(near) {
            let [gap, factor] = band.parts(ratio * scale);
            *weight = self.ln_harmonic(beta * scale)? + gap + factor
                - (beta * scale).ln()
                - 0.5 * (2.0 * PI * of_path(scale)).ln();
        }
        let [slope, variance] = derivatives(weights, step);
        let moments = Moments {
            ln_weight: weights[1],
            mean: -slope,
            variance,
            of_path: of_path(1.0),
        };
        if moments.variance > 0.0 && moments.mean.is_finite() && moments.ln_weight.is_finite() {
            Ok(moments)
        } else {
            Err(SiError::runtime(
                "the energy of the orbits does not fall on cooling",
            ))
        }
    }

    /// `ln` of the plain rate of an orbit, on the scale of [`Moments::ln_weight`].
    fn ln_rate(&self, orbit: &OwnOrbit) -> Result<f64, SiError> {
        let beta = orbit.ratio * self.beta_c;
        let [gap, factor] = Band::alone(orbit).parts(orbit.ratio);
        Ok(self.ln_harmonic(beta)? + gap + factor - beta.ln())
    }

    fn rough(&self, orbit: &OwnOrbit) -> Result<Rough, SiError> {
        let beta = orbit.ratio * self.beta_c;
        let step = DIFFERENCE * beta;
        let band = Band::alone(orbit);
        let across = orbit.h - orbit.slope;
        let mut weights = [0.0; 3];
        for (weight, scale) in weights
            .iter_mut()
            .zip([1.0 + DIFFERENCE, 1.0, 1.0 - DIFFERENCE])
        {
            *weight = self.ln_harmonic(beta * scale)?
                + band.parts(orbit.ratio * scale)[0]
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
    fn quantum(&self) -> f64 {
        let top = self.barrier + 0.5 * self.frequencies.iter().sum::<f64>();
        let frequency = 2.0 * PI / self.beta_c;
        0.25 * frequency * frequency / top
    }

    /// The energies of `orbit`, the one of the row. `solve` returns the orbit
    /// at a `β/β_c`.
    pub fn energies(
        &self,
        orbit: &OwnOrbit,
        reach: Reach,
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
            below: mean < self.heat(beta),
            orbits_at: Vec::new(),
            refusal: None,
        };
        let (untouched, integrated) = match reach {
            Reach::Gaussian => (UNTOUCHED, INTEGRATED),
            Reach::SoftMode => (UNTOUCHED + SOFT_MARGIN, UNTOUCHED + SOFT_MARGIN),
        };
        if known && z >= untouched {
            return Ok(energies);
        }
        if !known || z < integrated {
            match self.integrate(orbit, solve, &mut energies) {
                Ok(()) => return Ok(energies),
                Err(error) if known => energies.refusal = Some(error.to_string()),
                Err(error) => return Err(error),
            }
        }
        let share = ln_share(z)?;
        energies.rest = Rest {
            threshold: self.gaussian_threshold(mean, spread),
            orbits: share.abs(),
        };
        if z < INTEGRATED {
            energies.shift = share;
        }
        Ok(energies)
    }

    fn gaussian_threshold(&self, mean: f64, spread: f64) -> f64 {
        let (quantum, top) = (self.quantum(), mean.max(0.0) + 6.0 * spread);
        let mut sums = [0.0; 2];
        for i in 0..POINTS {
            let energy = top * (i as f64 + 0.5) / POINTS as f64;
            // The smallest square is taken out, or a mean far below the level
            // leaves nothing.
            let far = (energy - mean) / spread;
            let least = (-mean / spread).max(0.0);
            let weight = (0.5 * (least * least - far * far)).exp();
            sums[0] += weight;
            sums[1] += weight * (1.0 + quantum / energy).sqrt();
        }
        2.0 * (sums[1] / sums[0]).ln()
    }

    fn integrate(
        &self,
        orbit: &OwnOrbit,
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
        for (index, one) in orbits.iter().enumerate() {
            if self.rough(one)?.mean < 0.0 {
                closes = Some(index);
                break;
            }
        }
        if let Some(index) = closes {
            orbits.truncate((index + 1).max(LEAST_ORBITS));
        }
        if orbits.len() < LEAST_ORBITS {
            return Err(failed.unwrap_or_else(|| {
                SiError::runtime("there are too few orbits between this one and the crossover")
            }));
        }

        // Where the energy flattens out above the level, the polynomials can turn
        // before the coldest orbit. Without it the tail beyond the next one
        // stands for those energies, and what it leaves open goes into the bar.
        let (whole, change) = loop {
            match self.with_change(&orbits, orbit) {
                Ok(found) => break found,
                Err(error) => {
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
    fn with_change(&self, orbits: &[OwnOrbit], row: &OwnOrbit) -> Result<(Integral, f64), SiError> {
        let whole = self.over(orbits, row, orbits)?;
        let mut change = 0.0_f64;
        if orbits.len() > LEAST_ORBITS {
            for skip in 1..orbits.len() - 1 {
                let mut fewer = orbits.to_vec();
                fewer.remove(skip);
                let other = self.over(&fewer, row, orbits)?;
                change = change.max((other.ln - whole.ln).abs());
            }
        }
        Ok((whole, change))
    }

    /// Integral of `N(E) e^{-βE}` from the level to the energy at the coldest
    /// orbit, over its value there, and the most that it can be. `ln N` is
    /// concave, so its tangent is the most. The curvature at the orbit is close
    /// for a barrier without a well.
    fn colder(&self, end: Moments, slope: f64) -> Result<[f64; 2], SiError> {
        if end.mean <= 0.0 {
            return Ok([0.0; 2]);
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
        Ok([0.5 * PI.sqrt() * scale * area, most])
    }

    /// The integral over the energies of `range`, with `N` from `orbits`.
    fn over(
        &self,
        orbits: &[OwnOrbit],
        row: &OwnOrbit,
        range: &[OwnOrbit],
    ) -> Result<Integral, SiError> {
        let band = Band::through(orbits)?;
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
            return Err(SiError::runtime(
                "the energy of the orbits does not fall on cooling",
            ));
        }
        let (quantum, width) = (self.quantum(), (cold - warm) / POINTS as f64);
        let mut sums = [0.0; 2];
        for i in 0..POINTS {
            let here = (warm + (i as f64 + 0.5) * width).exp();
            let moments = self.moments(&band, here)?;
            let own = here * self.beta_c;
            let weight = (moments.ln_weight - unit + (own - beta) * moments.mean).exp()
                * (moments.variance * moments.of_path).sqrt()
                * own
                * width
                * threshold_factor(moments.mean);
            sums[0] += weight;
            sums[1] += weight * (1.0 + quantum / moments.mean.max(f64::MIN_POSITIVE)).sqrt();
        }
        let [hot, own_cold] = [ends[0], ends[1]].map(|end| end * self.beta_c);
        // Between nothing and this. The value takes the middle.
        let warmer = 0.5 * (warmest.ln_density(hot, beta) - unit).exp() / (beta - hot);
        let at_end = (coldest.ln_density(own_cold, beta) - unit).exp();
        let beyond = if crosses {
            [0.0; 2]
        } else {
            self.colder(coldest, own_cold - beta)?
        };
        let [likely, most] = beyond.map(|part| part * at_end);
        let inside = sums[0] + likely + warmer;
        if !(sums[0] > 0.0 && inside.is_finite()) {
            return Err(SiError::runtime(
                "no orbit has an energy above the reactant level",
            ));
        }
        let own = (row.ratio <= ends[1]).then(|| self.moments(&band, row.ratio).ok());
        let below = last.mean < self.heat(own_cold) || self.rough(row)?.mean < self.heat(beta);
        Ok(Integral {
            ln: inside.ln(),
            threshold: 2.0 * (sums[1] / sums[0]).ln(),
            open: ((most - likely + warmer) / inside).ln_1p(),
            own: own.flatten(),
            below,
        })
    }
}

#[cfg(test)]
mod tests;
