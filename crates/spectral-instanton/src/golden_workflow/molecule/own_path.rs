//! The rate of the crossing point of the files where the integral over the time has another path.
//!
//! In the inverted regime the trace over two quadratic surfaces converges on one path. That is not
//! always the one of the crossing point: the surfaces can cross again at a lower energy where the
//! molecule has no crossing at all. The path that is followed from the crossing point at a high
//! temperature stays that of the molecule. It has one more unstable direction than a path on which
//! the trace converges, and no integral to compare it with.
//!
//! Such a path can merge with another one on the way to a lower temperature. No instanton is left
//! then, and the rate comes from those above the end. With the energies `E` from the lowest level
//! of the reactant,
//!
//! ```text
//! k(T) Z(T) = 1 / (2 pi hbar) int N(E) exp(-E / k_B T) dE,    N(E) >= 0,
//! ```
//!
//! which cannot rise when the temperature falls. In the cold it hardly falls either, because the
//! lowest levels carry it. So the rate is the smallest `k(T') Z(T') / Z(T)` of the temperatures `T'`
//! above the end. It is no strict bound: `k(T')` is an instanton with an error of its own. `Z` is
//! that of the vibrations, because the partition functions of the rotation at the crossing point
//! and at the minimum have a ratio that does not depend on the temperature.

use super::*;

/// Largest difference of the times of two paths that are one, as a part of `beta`.
const SAME_TIME: f64 = 1e-6;
/// Inverse temperatures from which the rate beyond the end of a path comes, as parts of that of the
/// end. The two closest ones count where the rate still falls at the end. Where the path merges
/// with another one, its prefactor grows without limit there, and a warmer one gives less.
const WARMER: [f64; 10] = [
    0.99, 0.97, 0.85, 0.7225, 0.614, 0.522, 0.444, 0.377, 0.321, 0.272,
];

/// With engines a path closer to the end than this is left out. A finer mesh loses it, and the
/// search took 700 000 calls for five atoms where the next one took 40 000.
const CLOSE_TO_THE_END: f64 = 0.9;

/// The path of the crossing point at a temperature.
pub(super) enum OwnPath {
    /// The integral over the time belongs to it, or nothing else is known.
    OfIntegral,
    /// The integral belongs to another path or does not exist.
    Separate(QuadraticPath),
    /// The same, and it exists up to this inverse temperature only.
    Ended(f64),
}

/// What the error of a rate has because no integral over the time belongs to its path.
#[derive(Clone, Copy, Debug)]
pub(super) enum WithoutIntegral {
    /// Logarithm of the instanton over the classical rate.
    Instanton(f64),
    Ended {
        /// Logarithm of the rate over the classical one.
        raised: f64,
        /// [`Self::Instanton`] at the temperature that the rate comes from, or the logarithm of the
        /// instanton over the integral over the time where that belongs to it.
        quantum: f64,
        /// The inverse of the lowest temperature with a path.
        coldest: f64,
        /// Part of the time on the product at a temperature with a path.
        share: f64,
    },
}

impl WithoutIntegral {
    pub fn ln_error(self) -> f64 {
        match self {
            Self::Instanton(quantum) => quantum.abs(),
            Self::Ended {
                raised, quantum, ..
            } => raised.abs() + quantum.abs(),
        }
    }

    pub fn has_path(self) -> bool {
        matches!(self, Self::Instanton(_))
    }

    /// Part of the time on the product where the path is one at a higher temperature.
    pub fn warm_share(self) -> Option<f64> {
        match self {
            Self::Instanton(_) => None,
            Self::Ended { share, .. } => Some(share),
        }
    }

    /// For a row that `has_error` or has none, because another part of it is unknown.
    pub fn warning(self, has_error: bool) -> String {
        let error = self.ln_error();
        let factor = if error < ln_certified(1e3) {
            format!("{:.2}", exp_certified(error))
        } else {
            format!("10^{:.1}", error / ln_certified(10.0))
        };
        let open = if has_error {
            format!(
                "The error has the whole difference to the classical rate, a factor of {factor}"
            )
        } else {
            "The row has no error, because another part of it is not known".to_string()
        };
        match self {
            Self::Instanton(_) => format!(
                "the integral over the time on the harmonic surfaces converges on another path than \
                 the instanton of the crossing point. {open}"
            ),
            Self::Ended { coldest, .. } => format!(
                "the crossing point has an instanton only above {:.1} K. The rate is an estimate \
                 from those above that temperature: the rate times the partition function of the \
                 reactant hardly changes in the cold. It is not a strict bound. {open}",
                1.0 / (KB_HARTREE * coldest)
            ),
        }
    }
}

/// The rate of a crossing point whose path has ended.
pub(super) struct PastTheEnd {
    /// The coldest path that was found.
    pub path: LobattoGoldenRate,
    /// Logarithm of the rate of one crossing point, in atomic units of time.
    pub log_rate: f64,
    pub open: WithoutIntegral,
    /// Logarithm of the integral over the time that would have this rate.
    pub log_leading: Option<f64>,
}

impl Channel<'_> {
    /// Engines have a path of their own, and their quadratic surfaces are only a start for it.
    pub(super) fn own_path(&self, correlation: &Correlation) -> OwnPath {
        let share = self.start_on_product();
        if self.molecule.engines.is_some() || is_normal(share) {
            return OwnPath::OfIntegral;
        }
        let Some((coldest, path)) = correlation.coldest_path(share) else {
            return OwnPath::OfIntegral;
        };
        let beta = correlation.beta();
        let of_integral = if coldest == beta {
            correlation.convergent_path()
        } else {
            (self.correlation(coldest)).and_then(|correlation| correlation.convergent_path())
        };
        let same = |other: QuadraticPath| (other.time - path.time).abs() <= SAME_TIME * coldest;
        if of_integral.is_ok_and(same) {
            OwnPath::OfIntegral
        } else if coldest == beta {
            OwnPath::Separate(path)
        } else {
            OwnPath::Ended(coldest)
        }
    }

    /// Whether the integral over the time at `beta` belongs to another path than that of the
    /// crossing point.
    pub(super) fn is_without_integral(&self, beta: f64) -> bool {
        let correlation = self.correlation(beta);
        correlation.is_ok_and(|own| !matches!(self.own_path(&own), OwnPath::OfIntegral))
    }

    /// The inverse of the lowest temperature with a path of the crossing point, where `beta` is
    /// beyond it.
    pub(super) fn end_of_path(&self, beta: f64) -> Option<f64> {
        match self.own_path(&self.correlation(beta).ok()?) {
            OwnPath::Ended(coldest) => Some(coldest),
            _ => None,
        }
    }

    /// Logarithm of the classical rate of one crossing point without the bends close to a line.
    fn log_classical(&self, beta: f64, coupling: f64) -> Result<f64, SiError> {
        let rate = self.molecule.classical(self, beta, coupling)?;
        Ok(rate.log_na_tst_rate)
    }

    /// What the instanton with the rate `log_rate` leaves open. `None` when an integral belongs to
    /// its path.
    pub(super) fn without_integral(
        &self,
        log_rate: f64,
        beta: f64,
        coupling: f64,
    ) -> Result<Option<WithoutIntegral>, SiError> {
        if !self.is_without_integral(beta) {
            return Ok(None);
        }
        let quantum = log_rate - self.log_classical(beta, coupling)?;
        Ok(Some(WithoutIntegral::Instanton(quantum)))
    }

    /// What the integral over the time belongs to where the crossing point has no path.
    pub(super) fn check_past_the_end(
        &self,
        beta: f64,
        log_leading: Option<f64>,
    ) -> Result<QuadraticCheck, SiError> {
        let correlation = self.correlation(beta)?;
        Ok(QuadraticCheck {
            log_first_pass: None,
            returned: None,
            falls_apart: false,
            integral: (self.other_crossing(&correlation)).unwrap_or(Integral::Unknown),
            log_leading,
            reactant_bends_down: correlation.bends_down(0),
        })
    }

    /// The rate at `beta` where the path has ended at a higher temperature, which is that of
    /// `coldest`. This is `beta` itself where the program finds no path that the quadratic
    /// surfaces still have, and then the first temperature with one is the end.
    pub(super) fn past_the_end(
        &self,
        beta: f64,
        coupling: f64,
        coldest: f64,
        log_partition: impl Fn(f64) -> Result<f64, SiError>,
    ) -> Result<PastTheEnd, SiError> {
        let levels = |beta: f64| log_vibrational_partition(&self.molecule.frequencies, beta);
        // The trace over the reactant with energies from its minimum, as the surfaces have them.
        let lowest = 0.5 * self.molecule.frequencies.iter().sum::<f64>();
        let trace = |beta: f64| levels(beta) - beta * lowest;
        let mut leading = None;
        let mut limits = Vec::new();
        let mut found = None;
        let mut refusal = None;
        let engines = self.molecule.engines.is_some();
        for part in WARMER
            .into_iter()
            .filter(|part| !engines || *part < CLOSE_TO_THE_END)
        {
            let warm = coldest * part;
            let path = match instanton(self, warm, coupling) {
                Ok(path) => path,
                Err(error) => {
                    refusal.get_or_insert(error);
                    continue;
                }
            };
            let log = path.log_rate_times_zr - log_partition(warm)? + self.log_extra_turn();
            let limit = log + levels(warm) - levels(beta);
            let quantum = if self.is_without_integral(warm) {
                None
            } else {
                let check = self.quadratic_check(warm, &mut Cost::default());
                check.ok().and_then(|check| check.log_ratio())
            };
            let quantum = match quantum {
                Some(quantum) => quantum,
                None => log - self.log_classical(warm, coupling)?,
            };
            limits.push((limit, quantum));
            if found.is_none() {
                let correlation = self.correlation(warm)?;
                let there = correlation.log_leading(self.stationary_path(&correlation)?.time);
                leading = there.map(|there| there - trace(warm) - log + trace(beta));
                found = Some((path, warm));
            }
        }
        let least = limits.into_iter().min_by(|a, b| a.0.total_cmp(&b.0));
        match (found, least, refusal) {
            (Some((path, first)), Some((log_rate, quantum)), _) => Ok(PastTheEnd {
                log_rate,
                open: WithoutIntegral::Ended {
                    raised: log_rate - self.log_classical(beta, coupling)?,
                    quantum,
                    coldest: if coldest < beta { coldest } else { first },
                    share: 1.0 - path.orbit.tau() / first,
                },
                path,
                log_leading: leading.map(|leading| leading + log_rate),
            }),
            (_, _, Some(error)) => Err(error),
            _ => Err(SiError::runtime(
                "the crossing point has no path at a higher temperature",
            )),
        }
    }
}
