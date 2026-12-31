//! The part of a rate below the level from how the rate goes on to colder
//! temperatures.
//!
//! With the energies counted from the level, `K(β) = ln ∫ N(E) e^{-βE} dE` is the
//! logarithm of the rate, `-K'` its mean energy and `K''` their variance. Every other
//! temperature gives the same distribution another tilt. The part below the level is
//! an integral of `e^{K(β + t) - K(β)}/t` whose saddle point is the temperature `β₀`
//! of the mean energy zero. Near and far from `β₀` it is
//! `Φ(w) + φ(w) (1/w - 1/u)` with `w² = 2 (K(β) - K(β₀))` and `u = (β - β₀) √K''(β₀)`,
//! both with the sign of `β - β₀`. That needs the rate at two temperatures and no form
//! of the distribution, and no orbit at the temperature itself.

use super::{threshold_factor, widest, Energies, Factors, Rest, Threshold, UNTOUCHED};
use crate::error::SiError;
use crate::soft_mode::ln_erfcx;
use crate::spectral::PI;
use crate::uniform_rate::{Outside, Source};

/// Step in `β/β_c` of the derivatives, which have five points.
const STEP: f64 = 0.01;
/// Error of the part below the level, against its size. The uniform rate leaves out
/// what `ħ` does to the barrier in the next order, and that changes a little with the
/// temperature. On `sech²` barriers of 16 to 60 `kT_c` with the level 6 to 9 `kT_c`
/// below the top it was up to 0.03 of the size, and never above 0.034.
const SOURCE: f64 = 0.05;
/// `|u|` below which `1/w - 1/u` comes from its series.
const NEAR: f64 = 0.2;
/// Largest `β/β_c` at which the search for `β₀` starts, and its steps.
const HOTTEST: f64 = 0.5;
const SEARCH: f64 = 0.02;
/// Least part above the level that the form can tell.
const LEAST: f64 = 1.0e-3;
const POINTS: usize = 400;
/// Spreads above the mean energy at which the mean of the wave factor may end.
const HIGHEST: f64 = 4.0;

/// `K` and its derivatives in `β/β_c`, so energies are in units of `1/β_c`.
struct Tilt {
    ln: f64,
    slopes: [f64; 4],
}

impl Tilt {
    fn mean(&self) -> f64 {
        -self.slopes[0]
    }

    fn variance(&self) -> Result<f64, SiError> {
        let variance = self.slopes[1];
        if variance > 0.0 && variance.is_finite() {
            return Ok(variance);
        }
        Err(SiError::runtime(
            "the mean energy of the uniform rate does not fall on cooling",
        ))
    }
}

/// The part of a distribution of energies that lies above the level, at the
/// temperature `at`, from the one at `β₀`.
fn part_above(at: f64, here: &Tilt, level_at: f64, level: &Tilt) -> Result<f64, SiError> {
    let spread = level.variance()?.sqrt();
    let u = (at - level_at) * spread;
    let square = 2.0 * (here.ln - level.ln);
    let (w, bracket) = if u.abs() < NEAR {
        let third = level.slopes[2] / spread.powi(3);
        let fourth = level.slopes[3] / spread.powi(4);
        let bracket = -third / 6.0 + u * (third * third / 24.0 - fourth / 24.0);
        (u / (1.0 + u * bracket).max(0.5), bracket)
    } else {
        if !(square > 0.0) {
            return Err(SiError::runtime(
                "the uniform rate has no smallest value where its mean energy is the level",
            ));
        }
        let w = u.signum() * square.sqrt();
        (w, 1.0 / w - 1.0 / u)
    };
    let density = (-0.5 * w * w).exp() / (2.0 * PI).sqrt();
    let x = w / 2.0_f64.sqrt();
    let above = if x > 0.0 {
        0.5 * (ln_erfcx(x)? - x * x).exp()
    } else {
        1.0 - 0.5 * (ln_erfcx(-x)? - x * x).exp()
    };
    let part = above - density * bracket;
    if part > LEAST && part.is_finite() {
        return Ok(part.min(1.0));
    }
    Err(SiError::runtime(
        "nearly all energies of the uniform rate lie below the level",
    ))
}

impl Threshold {
    fn ln_thermal(&self, ratio: f64, ln_kappa: f64) -> Result<f64, SiError> {
        let beta = ratio * self.beta_c;
        Ok(self.ln_harmonic(beta)? + ln_kappa - beta.ln())
    }

    /// Past the coldest temperature of `source` the mean energy goes on falling as it
    /// does there, for a normal distribution.
    fn tilt(&self, source: &Source, way: usize, ratio: f64) -> Result<Tilt, SiError> {
        let colder = ratio - source.coldest();
        if colder > 0.0 {
            let last = self.tilt(source, way, source.coldest())?;
            let variance = last.variance()?;
            return Ok(Tilt {
                ln: last.ln + colder * (last.slopes[0] + 0.5 * colder * variance),
                slopes: [last.slopes[0] + colder * variance, variance, 0.0, 0.0],
            });
        }
        // The orbits below the crossover and the continuation above it have a slope of
        // their own, so the five points lie on the side of `ratio`.
        let middle = if ratio < 1.0 {
            ratio.min(1.0 - 2.0 * STEP)
        } else {
            ratio.max(1.0 + 2.0 * STEP)
        };
        self.tilt_about(middle, ratio, |at| source.ln_kappa(way, at))
    }

    /// From five points of the rate `ln_kappa` about `middle`.
    fn tilt_about(
        &self,
        middle: f64,
        ratio: f64,
        ln_kappa: impl Fn(f64) -> Result<f64, SiError>,
    ) -> Result<Tilt, SiError> {
        let ln_thermal = |at: f64| self.ln_thermal(at, ln_kappa(at)?);
        let mut at = [0.0; 5];
        for (i, value) in at.iter_mut().enumerate() {
            *value = ln_thermal(middle + (i as f64 - 2.0) * STEP)?;
        }
        let [a, b, c, d, e] = at;
        let [first, second, third, fourth] = [
            (a - 8.0 * b + 8.0 * d - e) / (12.0 * STEP),
            (-a + 16.0 * b - 30.0 * c + 16.0 * d - e) / (12.0 * STEP.powi(2)),
            (-a + 2.0 * b - 2.0 * d + e) / (2.0 * STEP.powi(3)),
            (a - 4.0 * b + 6.0 * c - 4.0 * d + e) / STEP.powi(4),
        ];
        let away = ratio - middle;
        Ok(Tilt {
            ln: ln_thermal(ratio)?,
            slopes: [
                first + away * (second + away * (0.5 * third + away * fourth / 6.0)),
                second + away * (third + 0.5 * away * fourth),
                third + away * fourth,
                fourth,
            ],
        })
    }

    /// Mean energy above the level of the rate of `source` and its spread.
    pub fn of_source(&self, source: &Source, ratio: f64) -> Result<[f64; 2], SiError> {
        self.moments_of(&self.tilt(source, 0, ratio)?)
    }

    /// The same for a rate `ln_kappa` that is known from `ratio` on to the cold.
    pub fn of_colder(
        &self,
        ratio: f64,
        ln_kappa: impl Fn(f64) -> Result<f64, SiError>,
    ) -> Result<[f64; 2], SiError> {
        self.moments_of(&self.tilt_about(ratio + 2.0 * STEP, ratio, ln_kappa)?)
    }

    fn moments_of(&self, tilt: &Tilt) -> Result<[f64; 2], SiError> {
        Ok([tilt.mean(), tilt.variance()?.sqrt()].map(|energy| energy / self.beta_c))
    }

    /// `β₀/β_c`, where the mean energy is the level.
    fn reaches_level(&self, source: &Source, way: usize, ratio: f64) -> Result<f64, SiError> {
        let mean = |at: f64| Ok::<_, SiError>(self.tilt(source, way, at)?.mean());
        let mut warm = HOTTEST.min(0.5 * ratio);
        if mean(warm)? <= 0.0 {
            return Err(SiError::runtime(
                "the mean energy of the rate lies below the level far above the crossover too",
            ));
        }
        let mut cold = loop {
            if warm >= source.coldest() {
                let last = self.tilt(source, way, source.coldest())?;
                return Ok(source.coldest() + last.mean() / last.variance()?);
            }
            let next = (warm + SEARCH).min(source.coldest());
            if mean(next)? <= 0.0 {
                break next;
            }
            warm = next;
        };
        for _ in 0..50 {
            let middle = 0.5 * (warm + cold);
            if mean(middle)? > 0.0 {
                warm = middle;
            } else {
                cold = middle;
            }
        }
        Ok(0.5 * (warm + cold))
    }

    /// The energies of the uniform rate at `ratio`, on either side of the crossover.
    /// A rate whose level is out of reach keeps all of them, and says so in `refusal`.
    pub fn energies_of_source(
        &self,
        source: &Source,
        ratio: f64,
        outside: Option<&Outside>,
    ) -> Result<Energies, SiError> {
        let [mean, spread] = self.of_source(source, ratio)?;
        let mut energies = Energies {
            mean,
            spread,
            shift: 0.0,
            rest: Rest::default(),
            soft: 0.0,
            below: false,
            orbits_at: Vec::new(),
            refusal: None,
        };
        // From all of it to a rate that stays as it is without a step.
        let part = (UNTOUCHED + 1.0 - mean / spread).clamp(0.0, 1.0);
        if part == 0.0 {
            return Ok(energies);
        }
        let ln_above = |way: usize| -> Result<(f64, f64), SiError> {
            let level_at = self.reaches_level(source, way, ratio)?;
            let level = self.tilt(source, way, level_at)?;
            let here = self.tilt(source, way, ratio)?;
            Ok((part_above(ratio, &here, level_at, &level)?.ln(), level_at))
        };
        let (above, level_at) = match ln_above(0) {
            Ok(found) => found,
            Err(error) => {
                energies.refusal = Some(error.to_string());
                return Ok(energies);
            }
        };
        let (wave, bound) = self.wave_above(source, [ratio, level_at], outside)?;
        let factor = (wave[0] / wave[1]).ln();
        // No orbit has shown how the energy falls on to a level past the coldest one.
        let shown = |level_at: f64| level_at <= source.coldest();
        let mut change = if shown(level_at) { 0.0 } else { above.abs() };
        let mut flat = 0.0;
        for way in 1..source.ways() {
            // What cannot be read in another way is known to its size.
            let apart = match ln_above(way) {
                Ok((other, at)) if shown(at) => (other - above).abs(),
                Ok((other, _)) => (other - above).abs().max(above.abs()),
                Err(_) => above.abs(),
            };
            if way == Source::FLAT {
                flat = apart;
            } else {
                change = change.max(apart);
            }
        }
        energies.shift = part * (above + factor);
        energies.rest = Rest {
            threshold: part * bound + (1.0 - part) * factor.abs(),
            orbits: part * (change + flat + SOURCE * above.abs()) + (1.0 - part) * above.abs(),
        };
        let close = (UNTOUCHED - mean / spread).clamp(0.0, 1.0);
        energies.allow_for_soft_mode(outside, close);
        Ok(energies)
    }

    /// Mean of the factor of the wave beside the barrier over the energies above the
    /// level, times a weight and that weight, and what the mean is known to.
    fn wave_above(
        &self,
        source: &Source,
        [ratio, level_at]: [f64; 2],
        outside: Option<&Outside>,
    ) -> Result<([f64; 2], f64), SiError> {
        let here = self.tilt(source, 0, ratio)?;
        let quantum = self.quantum() * self.beta_c;
        // The tilt to an energy `n` spreads higher.
        let spread = here.variance()?.sqrt();
        let hot = (ratio.min(level_at) - HIGHEST / spread).max(0.3 * level_at);
        let width = (level_at - hot) / POINTS as f64;
        let top = Outside::HIGHEST * self.top() * self.beta_c;
        let (mut plain, mut bound, mut sums) = (0.0, 0.0, Factors::default());
        for i in 0..POINTS {
            let at = level_at - width * (i as f64 + 0.5);
            let tilt = self.tilt(source, 0, at)?;
            let (energy, variance) = (tilt.mean(), tilt.variance()?);
            if energy <= 0.0 {
                continue;
            }
            let weight = (tilt.ln - here.ln + (at - ratio) * energy).exp() * variance.sqrt();
            let half = 0.5 * variance * width;
            let [from, to] = [energy - half, energy + half].map(|energy| energy / self.beta_c);
            // The uniform rate has the top of the barrier itself. The table can go on far
            // above it, because one side keeps the wells of its soft modes filled.
            let factor = if energy < top {
                threshold_factor(outside, from, to)
            } else {
                Factors::default().map(|_| 1.0)
            };
            plain += weight;
            bound += weight * (1.0 + quantum / energy).sqrt();
            for (sum, factor) in sums.iter_mut().zip(factor) {
                *sum += weight * factor;
            }
        }
        if !(plain > 0.0 && sums[0] > 0.0 && bound.is_finite()) {
            return Err(SiError::runtime(
                "the uniform rate has no energies above the level",
            ));
        }
        let open = if outside.is_some() {
            widest(sums)
        } else {
            2.0 * (bound / plain).ln()
        };
        Ok(([sums[0], plain], open))
    }
}

#[cfg(test)]
mod tests;
