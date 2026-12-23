//! Reasons for a missing value.

use std::fmt;

use crate::error::{SiError, SpdRefusal};

/// Why a branch has no value.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// The action has no minimum near the path.
    Unstable,
    /// A matrix of the fluctuation integral was refused.
    Algebra(String),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unstable => f.write_str("the action has no minimum near the path"),
            Self::Algebra(reason) => write!(f, "fluctuation matrix: {reason}"),
        }
    }
}

impl From<SpdRefusal> for Refusal {
    fn from(error: SpdRefusal) -> Self {
        Self::Algebra(SiError::Spd(error).to_string())
    }
}
