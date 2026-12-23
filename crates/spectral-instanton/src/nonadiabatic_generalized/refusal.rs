//! Reasons for a missing value.

use std::fmt;

use crate::error::{SiError, SpdRefusal};

/// Why a branch has no value.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// The electronic amplitude vanishes on the path.
    NoAmplitude,
    /// The action has no minimum near the path.
    Unstable,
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
