//! What the instanton of a molecule misses, as far as its harmonic surfaces show it.
//!
//! An instanton is the leading order of an integral over the time, at the time that makes the
//! action stationary. When the bends of the two states are very unequal, the whole trace of the
//! correlation function has its stationary time elsewhere. With a bend of the product seven times
//! softer the rate was too low by a factor of 2 at 1000 K, with an error of the path of 0.06.
//!
//! On the harmonic surfaces of the crossing point the whole integral is known, and the instanton
//! over it shows this miss. It is no correction: a straight step of a bend stretches the bonds, so
//! the harmonic surfaces have a ratio of their own. In 45 models of three atoms the rate over the
//! ratio was twice as far from the classical integral as the rate. So the ratio is a part of the
//! error.

use rgsafemath_core::{exp_certified, ln_certified};

use super::fixed_energy::NoResult;

/// Most that the logarithm of the ratio and the error of the path lack of the miss. It is chosen
/// and not derived: in 268 rows of models of three atoms with a known rate it was 0.066.
const REST: f64 = 0.07;
/// The same for the integral of a path on the surfaces of engines, whose fluctuations and partition
/// function are not harmonic. In 40 models of a Morse bond whose product falls far out it was 0.082
/// where nothing comes back, and the partition function alone was up to 0.27 from the harmonic one.
const REST_OF_ENGINES: f64 = 0.12;
/// Factor between the instanton and the integral, in either direction, from which on the instanton
/// is no rate. On cooling from 80 to 50 K such a one rose by 200 times where the exact rate is flat.
pub(super) const USELESS: f64 = 10.0;

/// The instanton of the harmonic surfaces over their integral over the time.
#[derive(Clone, Copy)]
pub(super) struct Miss {
    /// Its logarithm, where it is known.
    pub log_ratio: Option<f64>,
    /// Whether the integral ends when the function has died out for the first time, because it
    /// does not converge or the function comes back.
    pub of_first_pass: bool,
}

impl Miss {
    /// For a rate that has the integral, where only the rest is open.
    pub fn of_integral() -> Self {
        Self {
            log_ratio: None,
            of_first_pass: false,
        }
    }

    /// The part of the error of `ln k`.
    pub fn log_error(self, has_engines: bool) -> f64 {
        let rest = if has_engines { REST_OF_ENGINES } else { REST };
        rest + self.log_ratio.map_or(0.0, f64::abs)
    }

    /// Refuses an instanton that is far from the integral.
    pub fn require_rate(self) -> Result<Self, NoResult> {
        let Some(ratio) = self
            .log_ratio
            .filter(|log| log.abs() > ln_certified(USELESS))
        else {
            return Ok(self);
        };
        let integral = if self.of_first_pass {
            "the first pass of the integral"
        } else {
            "the integral"
        };
        Err(NoResult::new(
            "far-from-integral",
            format!(
                "on the harmonic surfaces the instanton is {:.2e} times {integral} over the time, \
                 so it says nothing about the rate. The curvatures of the two states differ too \
                 much for this temperature",
                exp_certified(ratio)
            ),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ratio_in_either_direction_is_in_the_error_and_a_large_one_is_no_rate() {
        let miss = |ratio: Option<f64>| Miss {
            log_ratio: ratio.map(f64::ln),
            of_first_pass: true,
        };
        assert_eq!(miss(None).log_error(false), REST);
        assert_eq!(miss(None).log_error(true), REST_OF_ENGINES);
        for ratio in [0.5, 2.0] {
            let known = miss(Some(ratio));
            assert!((known.log_error(false) - 2.0_f64.ln() - REST).abs() < 1e-15);
            assert!(known.require_rate().is_ok());
        }
        assert!(miss(None).require_rate().is_ok());
        for ratio in [0.05, 107.0] {
            let refusal = miss(Some(ratio)).require_rate().err().unwrap().refusal();
            assert_eq!(refusal.kind, "far-from-integral");
            assert!(refusal.reason.contains("first pass"), "{}", refusal.reason);
        }
    }
}
