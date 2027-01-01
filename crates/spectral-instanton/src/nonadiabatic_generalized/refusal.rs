//! Reasons for a missing value.

use std::fmt;

use super::{Branch, RefusedBranch, LARGEST_LEVEL_COUPLING};
use crate::error::{SiError, SpdRefusal};

/// Why there is no rate.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum GeneralizedNaRefusal {
    /// An input outside its range, or a result outside the range of `f64`.
    Invalid(SiError),
    /// No branch has a rate at the position `x_alpha` of the dividing surface.
    NoRate {
        x_alpha: f64,
        refused: Vec<RefusedBranch>,
    },
    /// The action of these branches has no maximum in the imaginary time, or one that is
    /// too close to the path at rest on the barrier. Their `share` of `c(0)`, without the
    /// paths that stay on one state, is too large to leave them out of the rate.
    NoMaximum {
        branches: Vec<Branch>,
        share: f64,
        x_alpha: f64,
    },
    /// The quantum fluctuations of the path reach places where the diabatic potentials are
    /// not harmonic, and the rate would change by about the fraction `change`. The largest
    /// part comes from the potential around `x`.
    Anharmonic { change: f64, place: Place, x: f64 },
    /// The action is stationary at the fraction `path` of the imaginary time, but with the
    /// fluctuations `c(0)` has its minimum at `minimum`, and the rate is too large. It would
    /// change by about the fraction `change`, which is negative.
    ImaginaryTime {
        change: f64,
        path: f64,
        minimum: f64,
    },
    /// Both wells are closed, and the correlation function still has the fraction `remaining`
    /// of its size when they have moved for half a period `half_period`. It then comes back
    /// before it is gone, so its integral over time has no value and there is no rate.
    NoDecay { remaining: f64, half_period: f64 },
    /// The next order of the integral over time is `next_order` times the rate.
    TimeIntegral { next_order: f64 },
    /// The correlation functions of the branches fall so differently in real time that one
    /// Gaussian does not give the integral of their sum. The next order is `spread` times the
    /// rate from these differences alone, and no distant surface holds.
    TimeSpread { spread: f64 },
    /// Only paths of the golden rule have a rate, and the coupling is too strong for it: this
    /// is the Landau--Zener exponent of the hop and the relative change of the rate by the
    /// higher orders of the coupling.
    StrongCoupling { hop_exponent: f64, change: f64 },
    /// The coupling of `quanta` vibrational quanta of the reactant is too strong for the sum over
    /// its levels, and nothing stands in for it: no path has a rate, for the reason in `path`, or
    /// only a growth has one, which does not hold where the levels replace it.
    StrongLevels {
        quanta: f64,
        path: Option<Box<GeneralizedNaRefusal>>,
    },
    /// These branches have no value at the position `x_alpha` of the dividing surface, so
    /// their part of the rate is unknown.
    Unresolved {
        x_alpha: f64,
        refused: Vec<RefusedBranch>,
    },
    /// The contributions of the branches cancel.
    Cancelled { x_alpha: f64 },
    /// The rate still changes by the fraction `change` when the elements of a panel are
    /// halved to this number. It is infinite when a path has no value on one of the meshes.
    Mesh { elements: usize, change: f64 },
}

impl GeneralizedNaRefusal {
    /// The reason why no path has a rate, where the levels have none either.
    pub fn of_the_path(&self) -> &Self {
        match self {
            Self::StrongLevels {
                path: Some(path), ..
            } => path,
            other => other,
        }
    }
}

impl fmt::Display for GeneralizedNaRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(error) => write!(f, "{error}"),
            Self::NoRate { x_alpha, refused } => {
                write!(f, "no branch has a rate at x_alpha = {x_alpha:.6e}")?;
                write_branches(f, refused)
            }
            Self::Unresolved { x_alpha, refused } => {
                write!(
                    f,
                    "the rate would miss branches without a value at x_alpha = {x_alpha:.6e}"
                )?;
                write_branches(f, refused)
            }
            Self::NoMaximum {
                branches,
                share,
                x_alpha,
            } => {
                f.write_str(
                    "the action has no maximum in tau clear of the top of the barrier for the branches",
                )?;
                branches.iter().try_for_each(|b| write!(f, " {b}"))?;
                write!(
                    f,
                    ", which are {:.1} % of c(0) without the paths on one state at x_alpha = {x_alpha:.6e}",
                    100.0 * share
                )
            }
            Self::Anharmonic { change, place, x } => write!(
                f,
                "{place} is not harmonic over the quantum fluctuations of the path around x = {x:.6e}, \
                 which changes the rate by about {:+.0} %",
                100.0 * change
            ),
            Self::ImaginaryTime {
                change,
                path,
                minimum,
            } => write!(
                f,
                "the path is stationary at {path:.2} of the imaginary time, but with its quantum \
                 fluctuations c(0) is smallest at {minimum:.2}, which changes the rate by about \
                 {:+.0} %",
                100.0 * change
            ),
            Self::NoDecay {
                remaining,
                half_period,
            } => write!(
                f,
                "the correlation function does not decay: it still has {:.0} % of its size after \
                 half a period of the wells, at t = {half_period:.6e}, and then comes back, so a \
                 rate is not defined",
                100.0 * remaining
            ),
            Self::TimeIntegral { next_order } => write!(
                f,
                "the next order of the integral over time is {next_order:+.1} times the rate, so \
                 the expansion around the path does not give the rate"
            ),
            Self::TimeSpread { spread } => write!(
                f,
                "the correlation functions of the paths near the crossing fall too differently in \
                 real time for one Gaussian, with a next order of {:.1} % of the rate, and no \
                 distant surface holds in its place",
                100.0 * spread
            ),
            Self::StrongCoupling {
                hop_exponent,
                change,
            } => write!(
                f,
                "the surface leaves only the golden rule, and the coupling is too strong for it: \
                 the Landau-Zener exponent of the hop is {hop_exponent:.2}, and the higher orders \
                 of the coupling change the rate by {:.0} %",
                100.0 * change
            ),
            Self::StrongLevels { quanta, path } => {
                write!(
                    f,
                    "the coupling is {quanta:.2} vibrational quanta of the reactant, and the sum \
                     over its levels is refused above {LARGEST_LEVEL_COUPLING:.1}, because it has \
                     their energies and widths only to second order in the coupling. "
                )?;
                match path {
                    Some(path) => write!(f, "The path has no rate either: {path}"),
                    None => f.write_str(
                        "The golden rule times its growth does not hold for so low an energy of \
                         the path or so low a barrier",
                    ),
                }
            }
            Self::Cancelled { x_alpha } => write!(
                f,
                "the contributions of the branches cancel at x_alpha = {x_alpha:.6e}"
            ),
            Self::Mesh { elements, change } => write!(
                f,
                "the rate changes by {change:.1e} when the mesh is refined to {elements} elements per panel"
            ),
        }
    }
}

fn write_branches(f: &mut fmt::Formatter<'_>, refused: &[RefusedBranch]) -> fmt::Result {
    refused
        .iter()
        .try_for_each(|r| write!(f, "; {}: {}", r.branch, r.reason))
}

impl std::error::Error for GeneralizedNaRefusal {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Invalid(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SiError> for GeneralizedNaRefusal {
    fn from(error: SiError) -> Self {
        Self::Invalid(error)
    }
}

impl From<GeneralizedNaRefusal> for SiError {
    fn from(refusal: GeneralizedNaRefusal) -> Self {
        match refusal {
            GeneralizedNaRefusal::Invalid(error) => error,
            other => Self::runtime(other.to_string()),
        }
    }
}

/// Part of the potentials along a path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    ReactantWell,
    ProductWell,
    Barrier,
}

impl fmt::Display for Place {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ReactantWell => "the reactant well",
            Self::ProductWell => "the product well",
            Self::Barrier => "the barrier",
        })
    }
}

/// Why a branch has no value.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// The electronic amplitude vanishes on the path.
    NoAmplitude,
    /// The action has no minimum near the path.
    Unstable,
    /// The action does not change in one direction of the path, as for the moment of a hop at
    /// low temperature, so the path has no Gaussian fluctuations.
    Free,
    /// The Newton iteration stopped with this decrement, in units of the square root of
    /// `hbar`.
    NotConverged { decrement: f64 },
    /// The elements are too long for the negative curvature along the path.
    CoarseMesh,
    /// A matrix of the fluctuation integral was refused.
    Algebra(String),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAmplitude => f.write_str("the electronic amplitude vanishes on the path"),
            Self::Unstable => f.write_str("the action has no minimum near the path"),
            Self::Free => f.write_str("the action does not change in one direction of the path"),
            Self::NotConverged { decrement } => {
                write!(
                    f,
                    "the Newton iteration stopped at decrement {decrement:.3e}"
                )
            }
            Self::CoarseMesh => {
                f.write_str("the elements are too long for the negative curvature along the path")
            }
            Self::Algebra(reason) => write!(f, "fluctuation matrix: {reason}"),
        }
    }
}

impl From<SpdRefusal> for Refusal {
    fn from(error: SpdRefusal) -> Self {
        Self::Algebra(SiError::Spd(error).to_string())
    }
}

/// Why a path has no rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoRate {
    /// The action has no maximum in the imaginary time, or with the fluctuations the
    /// correlation function of the path grows in real time or falls much more slowly than
    /// that of the others.
    NoMaximum,
    /// The path stays on one diabatic state, and the projection on the other well holds
    /// it on the dividing surface. Its time integral vanishes.
    OneState,
    /// A projection holds the path on the dividing surface, and most of the electronic
    /// amplitude visits the other state. The action has no maximum in the imaginary
    /// time, and the time integral is not zero.
    Held,
    /// Both halves of the path are mostly on the same diabatic state. It is a fluctuation
    /// inside one well that a flux operator or a projection takes to the other state for a
    /// moment, and its part of the rate is unknown.
    OneWell,
}
