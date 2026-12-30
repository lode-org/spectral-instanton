//! The energies behind a rate that is known at several temperatures and belongs to no
//! single orbit, such as the one over two passes.
//!
//! With `F(b)` the logarithm of `∫ N(E) e^{-bE} dE`, the mean energy at `b` is
//! `E(b) = -F'(b)` and its square spread `σ² = F''(b)`. By steepest descent
//! `N(E) e^{-βE}` at `E(b)` is `e^{F(b) + (b - β) E(b)} / √(2π) σ`, and with
//! `dE = -σ² db` the rate from the level up is the integral of
//! `e^{F(b) + (b - β) E(b)} σ / √(2π)` over `b` up to where `E(b)` is the level.

use super::{
    derivatives, fit_polynomial, horner, ln_erfcx, not_falling, Energies, Integral, Moments, Reach,
    Rest, SiError, Threshold, DIFFERENCE, FIRST, INTEGRATED, PI, POINTS, STEP, UNTOUCHED,
};
use crate::family_inversion::Spline;

/// Closest that a rate of the grid comes to that of the row.
const APART: f64 = 1.08;
/// Rates next to that of the row that show its energies.
const WARMER: usize = 2;
const LEAST_RATES: usize = 3;
/// From so many on a cubic spline goes through them, and one can be left out from
/// one more on.
const LEAST_SPLINE: usize = 4;
/// Fall of the logarithm of the integrand at which no warmer rate is needed. The tail
/// beyond it is that of a normal distribution.
const FALL: f64 = 4.0;
const MOST_WARMER: usize = 12;
/// Part of the tails beyond the rates that they leave open.
const TAIL: f64 = 0.5;
/// How far beyond the row in `β` the energies have to fall.
const BEYOND: f64 = 1.02;

/// `ln κ` at one `β`.
#[derive(Clone, Copy, Debug)]
struct Known {
    beta: f64,
    ln_kappa: f64,
}

enum Curve {
    Quadratic { middle: f64, terms: Vec<f64> },
    Cubic(Spline),
}

impl Curve {
    /// `ln κ` over `ln β`.
    fn through(rates: &[Known]) -> Result<Self, SiError> {
        let at: Vec<f64> = rates.iter().map(|rate| rate.beta.ln()).collect();
        if rates.len() >= LEAST_SPLINE {
            let values = rates.iter().map(|rate| rate.ln_kappa).collect();
            return Ok(Self::Cubic(Spline::new(at, values)?));
        }
        let middle = at[at.len() / 2];
        let values: Vec<(f64, f64)> = (at.iter().zip(rates))
            .map(|(x, rate)| (x - middle, rate.ln_kappa))
            .collect();
        let terms = fit_polynomial(rates.len() - 1, &values, &[])?;
        Ok(Self::Quadratic { middle, terms })
    }

    fn at(&self, beta: f64) -> f64 {
        match self {
            Self::Quadratic { middle, terms } => horner(terms, beta.ln() - middle),
            Self::Cubic(spline) => spline.eval(beta.ln()).0,
        }
    }
}

/// The rates, warmest first, and where the grid goes on.
struct Rates {
    known: Vec<Known>,
    warmer: i32,
    colder: i32,
}

/// Integral of `√(1 + quantum/E)` over the energies from `least` to `most`. The root has no
/// bound at the level, and a value of it there says nothing about a step of the sum.
fn grown(quantum: f64, least: f64, most: f64) -> f64 {
    if most - least < 1.0e-6 * most {
        return (most - least) * (1.0 + quantum / most).sqrt();
    }
    let below = |energy: f64| {
        (energy * (energy + quantum)).sqrt() + quantum * (energy / quantum).sqrt().asinh()
    };
    below(most) - below(least)
}

impl Threshold {
    fn moments_of(&self, curve: &Curve, beta: f64) -> Result<Moments, SiError> {
        let mut ln = [0.0; 3];
        for (ln, scale) in ln.iter_mut().zip([1.0 + DIFFERENCE, 1.0, 1.0 - DIFFERENCE]) {
            let beta = beta * scale;
            *ln = self.ln_harmonic(beta)? - beta.ln() + curve.at(beta);
        }
        let [slope, variance] = derivatives(ln, DIFFERENCE * beta);
        Ok(Moments {
            ln_weight: ln[1],
            mean: -slope,
            variance,
            of_path: 0.5 / PI,
        })
    }

    fn grid(&self, step: i32) -> f64 {
        self.beta_c * FIRST * STEP.powi(step)
    }

    /// The rate of the row at `beta` and the closest ones around it.
    fn around(
        &self,
        beta: f64,
        ln_kappa: f64,
        solve: &mut impl FnMut(f64) -> Result<f64, SiError>,
    ) -> Result<Rates, SiError> {
        let step_of = |beta: f64| (beta / (self.beta_c * FIRST)).ln() / STEP.ln();
        let mut rates = Rates {
            known: vec![Known { beta, ln_kappa }],
            warmer: step_of(beta / APART).floor() as i32,
            colder: step_of(beta * APART).ceil() as i32,
        };
        let mut failed = None;
        for _ in 0..WARMER {
            if let Err(error) = self.add_warmer(&mut rates, solve) {
                failed = Some(error);
                break;
            }
        }
        if let Err(error) = self.add_colder(&mut rates, solve) {
            failed = Some(error);
        }
        if rates.known.len() < LEAST_RATES {
            return Err(failed.unwrap_or_else(not_falling));
        }
        Ok(rates)
    }

    fn add_warmer(
        &self,
        rates: &mut Rates,
        solve: &mut impl FnMut(f64) -> Result<f64, SiError>,
    ) -> Result<(), SiError> {
        let beta = self.grid(rates.warmer);
        let ln_kappa = solve(beta / self.beta_c)?;
        rates.known.insert(0, Known { beta, ln_kappa });
        rates.warmer -= 1;
        Ok(())
    }

    fn add_colder(
        &self,
        rates: &mut Rates,
        solve: &mut impl FnMut(f64) -> Result<f64, SiError>,
    ) -> Result<(), SiError> {
        let beta = self.grid(rates.colder);
        let ln_kappa = solve(beta / self.beta_c)?;
        rates.known.push(Known { beta, ln_kappa });
        rates.colder += 1;
        Ok(())
    }

    /// Mean energy above the level and its spread, for a rate of `ln_kappa` at `beta`. `solve`
    /// returns `ln κ` at a `β/β_c`. The spread is zero where the rates do not show it.
    pub(crate) fn of_rates(
        &self,
        beta: f64,
        ln_kappa: f64,
        mut solve: impl FnMut(f64) -> Result<f64, SiError>,
    ) -> Result<[f64; 2], SiError> {
        let rates = self.around(beta, ln_kappa, &mut solve)?;
        let own = self.moments_of(&Curve::through(&rates.known)?, beta)?;
        Ok([own.mean, own.variance.max(0.0).sqrt()])
    }

    /// The energies of that rate, with the shift that takes out those below the level.
    pub(crate) fn energies_of_rates(
        &self,
        beta: f64,
        ln_kappa: f64,
        mut solve: impl FnMut(f64) -> Result<f64, SiError>,
    ) -> Result<Energies, SiError> {
        let mut rates = self.around(beta, ln_kappa, &mut solve)?;
        let own = self.moments_of(&Curve::through(&rates.known)?, beta)?;
        let spread = own.variance.max(0.0).sqrt();
        let known = spread > 0.0;
        let z = own.mean / spread;
        let mut energies = Energies {
            below: own.mean < self.heat(beta),
            ..Energies::untouched([own.mean, spread])
        };
        if known && z >= UNTOUCHED {
            return Ok(energies);
        }
        if !known || z < INTEGRATED {
            let unit = own.ln_weight;
            let found = self
                .reach_out(&mut rates, beta, &mut solve)
                .and_then(|()| self.above_the_level(&rates.known, beta, unit));
            match found {
                Ok((whole, change)) => {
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
                    energies.orbits_at = (rates.known.iter())
                        .filter(|rate| rate.beta != beta)
                        .map(|rate| rate.beta / self.beta_c)
                        .collect();
                    return Ok(energies);
                }
                // A normal distribution has less in its tail than a rate far below the level.
                Err(error) if known && z >= 0.0 => energies.refusal = Some(error.to_string()),
                Err(error) => return Err(error),
            }
        }
        self.cut_normal(None, Reach::Gaussian, &mut energies)?;
        Ok(energies)
    }

    /// Warmer rates until the integrand has fallen, and a colder one where none has the
    /// energy of the level yet. One that cannot be had ends that side.
    fn reach_out(
        &self,
        rates: &mut Rates,
        beta: f64,
        solve: &mut impl FnMut(f64) -> Result<f64, SiError>,
    ) -> Result<(), SiError> {
        for _ in 0..MOST_WARMER {
            let curve = Curve::through(&rates.known)?;
            let mut highest = f64::NEG_INFINITY;
            let mut warmest = None;
            for rate in &rates.known {
                let here = self.moments_of(&curve, rate.beta)?;
                let ln =
                    (here.mean > 0.0).then_some(here.ln_weight + (rate.beta - beta) * here.mean);
                warmest.get_or_insert(ln);
                highest = highest.max(ln.unwrap_or(highest));
            }
            let fell = (warmest.flatten()).is_some_and(|ln| ln < highest - FALL);
            if fell && rates.known.len() >= LEAST_SPLINE {
                break;
            }
            if self.add_warmer(rates, solve).is_err() {
                break;
            }
        }
        let curve = Curve::through(&rates.known)?;
        let coldest = rates.known[rates.known.len() - 1].beta;
        if self.moments_of(&curve, coldest)?.mean > 0.0 {
            // The tail stands for a colder rate that cannot be had.
            let _ = self.add_colder(rates, solve);
        }
        Ok(())
    }

    /// The integral, and its largest change when one rate is left out.
    fn above_the_level(
        &self,
        rates: &[Known],
        beta: f64,
        unit: f64,
    ) -> Result<(Integral, f64), SiError> {
        let whole = self.over_rates(rates, beta, unit)?;
        let mut change = 0.0_f64;
        if rates.len() > LEAST_SPLINE {
            for skip in (1..rates.len() - 1).filter(|skip| rates[*skip].beta != beta) {
                let mut fewer = rates.to_vec();
                fewer.remove(skip);
                // Too few rates for the bend of the curve say nothing about the others.
                if let Ok(other) = self.over_rates(&fewer, beta, unit) {
                    change = change.max((other.ln - whole.ln).abs());
                }
            }
        }
        Ok((whole, change))
    }

    fn over_rates(&self, rates: &[Known], beta: f64, unit: f64) -> Result<Integral, SiError> {
        let curve = Curve::through(rates)?;
        let [hot, cold] = [rates[0].beta, rates[rates.len() - 1].beta];
        let width = (cold / hot).ln() / POINTS as f64;
        let quantum = self.quantum();
        let (mut sum, mut bound) = (0.0, 0.0);
        let mut end: Option<(f64, Moments)> = None;
        let mut crosses = false;
        for i in 0..POINTS {
            let own = hot * ((i as f64 + 0.5) * width).exp();
            let here = self.moments_of(&curve, own)?;
            if !(here.variance > 0.0) {
                // The energies stop above the level, and the tail has the rest.
                if own <= BEYOND * beta {
                    return Err(not_falling());
                }
                break;
            }
            if here.mean < 0.0 {
                crosses = true;
                break;
            }
            let wide = here.variance * own * width;
            let density = (here.ln_density(own, beta) - unit).exp();
            let least = (here.mean - 0.5 * wide).max(0.0);
            sum += density * wide;
            bound += density * grown(quantum, least, here.mean + 0.5 * wide);
            end = Some((own, here));
        }
        let Some((last, coldest)) = end else {
            return Err(SiError::runtime(
                "no rate has a mean energy above the reactant level",
            ));
        };
        let warmest = self.moments_of(&curve, hot)?;
        if !(warmest.variance > 0.0) {
            return Err(not_falling());
        }
        let start = (beta - hot) * (0.5 * warmest.variance).sqrt();
        let warmer = (0.5 * PI * warmest.variance).sqrt()
            * (warmest.ln_density(hot, beta) - unit + ln_erfcx(start)?).exp();
        let at_end = (coldest.ln_density(last, beta) - unit).exp();
        let mut inside = sum;
        let colder = if crosses {
            // The level can lie inside the last cell.
            let left = coldest.mean - 0.5 * coldest.variance * last * width;
            bound += at_end * grown(quantum, 0.0, left.max(0.0));
            inside += at_end * left;
            at_end * left
        } else {
            at_end * self.colder(coldest, (last - beta).max(0.0), None)?.0[0]
        };
        let all = sum + colder + warmer;
        if !(sum > 0.0 && all > 0.0 && all.is_finite()) {
            return Err(SiError::runtime(
                "no rate has a mean energy above the reactant level",
            ));
        }
        let tails = warmer + if crosses { 0.0 } else { colder };
        let own = Some(self.moments_of(&curve, beta)?).filter(|own| own.variance > 0.0);
        Ok(Integral {
            ln: all.ln(),
            threshold: 2.0 * (bound / inside).ln(),
            open: (TAIL * tails / all).ln_1p(),
            own,
            below: own.is_some_and(|own| own.mean < self.heat(beta)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A barrier of `HEIGHT` along one coordinate that is flat `WELL` below the reactants,
    /// with the frequency 0.0046 at the top.
    const HEIGHT: f64 = 0.012;
    const WELL: f64 = 0.004;
    const BETA_C: f64 = 2.0 * PI / 0.0046;

    /// Exact `ln κ` with the energies from `least` up.
    fn exact(beta: f64, least: f64) -> f64 {
        let deep = HEIGHT + WELL;
        let wide = 2.0 * PI * (2.0 * deep).sqrt() / 0.0046;
        let action = |energy: f64| 2.0_f64.sqrt() * wide * (energy + WELL).sqrt();
        let top = (2.0 * deep * wide * wide - 0.25 * (2.0 * PI).powi(2)).sqrt();
        let (n, step) = (40_000, 2.0e-6);
        let sum: f64 = (0..n)
            .map(|i| least + (f64::from(i) + 0.5) * step)
            .map(|energy| {
                let open = action(energy).cosh();
                let through = (open - 1.0) / (open + top.cosh());
                through * (-beta * (energy - HEIGHT)).exp()
            })
            .sum();
        (beta * sum * step).ln()
    }

    fn threshold() -> Threshold {
        Threshold {
            beta_c: BETA_C,
            barrier: HEIGHT,
            frequencies: vec![],
            half_rotations: 0.0,
        }
    }

    fn with_all(ratio: f64) -> Result<f64, SiError> {
        Ok(exact(ratio * BETA_C, -WELL))
    }

    #[test]
    fn the_growth_over_a_step_is_that_of_its_parts() {
        let quantum = 3.0e-4;
        let parts = |from: f64, to: f64| -> f64 {
            let at = |i: usize| from + (to - from) * i as f64 / 7.0;
            (0..7).map(|i| grown(quantum, at(i), at(i + 1))).sum()
        };
        for (from, to) in [(0.0, 1.0e-5), (1.0e-3, 1.4e-3), (0.0, 0.02)] {
            let whole = grown(quantum, from, to);
            assert!((whole - parts(from, to)).abs() < 1.0e-9 * whole, "{from}");
        }
        assert!((grown(quantum, 0.0, 1.0e-5) / 1.0e-5 - 11.015_008).abs() < 1.0e-6);
        let narrow = grown(quantum, 1.0e-2, 1.0e-2 + 1.0e-9) / 1.0e-9;
        assert!((narrow - 1.03_f64.sqrt()).abs() < 1.0e-6);
    }

    /// The step of the sum that has the level in it is a part of the bar like the others.
    #[test]
    fn the_bar_does_not_depend_on_where_the_points_lie() {
        let beta = 3.0 * BETA_C;
        let bar = |warmest: f64| {
            let known = |ratio: &f64| Known {
                beta: ratio * BETA_C,
                ln_kappa: exact(ratio * BETA_C, -WELL),
            };
            let ratios = [warmest, 1.06, 1.325, 1.656, 2.07, 2.588, 3.0];
            let rates: Vec<Known> = ratios.iter().map(known).collect();
            let curve = Curve::through(&rates).expect("curve");
            let own = threshold().moments_of(&curve, beta).expect("moments");
            let found = threshold().over_rates(&rates, beta, own.ln_weight);
            found.expect("integral").threshold
        };
        let mut bars = [0.85, 0.8502, 0.8504, 0.8506, 0.8508].map(bar);
        bars.sort_by(f64::total_cmp);
        assert!(bars[4] - bars[0] < 0.01, "{bars:?}");
    }

    #[test]
    fn rates_at_other_temperatures_take_out_the_energies_below_the_level() {
        for ratio in [1.3, 1.7, 2.3, 3.0] {
            let beta = ratio * BETA_C;
            let whole = exact(beta, -WELL);
            let wrong = whole - exact(beta, 0.0);
            let found = (threshold().energies_of_rates(beta, whole, with_all)).expect("energies");
            let off = wrong + found.shift;
            assert!(
                off.abs() < 0.05_f64.max(0.1 * wrong) && off.abs() < found.rest.total() + 1.0e-3,
                "{ratio}: {wrong} too high, then {off}: {found:?}"
            );
        }
    }

    #[test]
    fn a_rate_far_above_the_level_takes_three_others_and_stays() {
        let (beta, mut calls) = (0.8 * BETA_C, 0);
        let threshold = Threshold {
            barrier: HEIGHT + 0.02,
            ..threshold()
        };
        let found = threshold
            .energies_of_rates(beta, exact(beta, -WELL), |ratio| {
                calls += 1;
                with_all(ratio)
            })
            .expect("energies");
        assert_eq!((found.shift, found.rest.total(), calls), (0.0, 0.0, 3));
    }

    #[test]
    fn a_rate_with_too_few_others_is_refused() {
        let beta = 2.5 * BETA_C;
        let none = |_| Err(SiError::runtime("no path"));
        let error = threshold().energies_of_rates(beta, exact(beta, -WELL), none);
        assert!(error.expect_err("too few").to_string().contains("no path"));
    }

    #[test]
    fn energies_that_do_not_fall_on_cooling_are_refused() {
        // A single energy below the level.
        let single = |ratio: f64| {
            let beta = ratio * BETA_C;
            Ok(beta.ln() + beta * (HEIGHT + 1.0e-3))
        };
        let beta = 2.0 * BETA_C;
        let ln_kappa = single(2.0).expect("a rate");
        assert!((threshold().energies_of_rates(beta, ln_kappa, single)).is_err());
    }
}
