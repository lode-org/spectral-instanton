//! Instanton rates on a caller-supplied potential, by two independent routes.
//!
//! [`rate`] and [`rate_sweep`] write the periodic orbit as a cosine series,
//! take its fluctuation determinant in the same Fourier basis and return
//! `ln κ` with an error bar. Their matrices are dense, for up to 64
//! coordinates.
//!
//! [`refine_index1`] and [`continue_beta`] optimise a ring of beads on its
//! action, and [`barrier_factor`] or [`rate_from_well`] scores it with the
//! determinant of the ring at the same number of beads. The ring is factored
//! bead by bead, which reaches hundreds of coordinates.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::fmt;

use gauss_jacobi_quad::SpectralError;

#[path = "rate.rs"]
mod bead_rate;
mod block_score;
mod hill;
mod instanton;
mod logdet;
mod pes;
mod relative;
mod ring;
mod separation;
mod structured;
mod turning;

/// Typed error returned by `generic-pes-rate` routines.
#[derive(Debug)]
pub enum GenericPesError {
    /// Underlying dense linear-algebra or eigensolver error from `rgsaddle`.
    Saddle(rgsaddle::SaddleError),
    /// A checked spectral quadrature or transform rejected its input.
    Spectral(SpectralError),
    /// Invalid caller input (dimensions, bead count).
    InvalidInput(String),
    /// The potential returned less than it was asked for.
    Surface(String),
    /// A Schur-complement block required pivot regularization in a strict call.
    RegularizedPivot(String),
    /// Quasimode / inertia window certification failed.
    SpectralExclusion(String),
    /// Rotational generator rank is degenerate or does not match the declared frame.
    DegenerateRotationBasis(String),
    /// Stationary-point condition was not satisfied.
    NotStationary { grad_norm: f64 },
    /// A certified Morse index differs from the required sector.
    Index { expected: usize, found: usize },
    /// A determinant factor cannot be represented safely.
    Numerical(String),
    /// Iterative solver (Newton / bracket / uniform integral) did not converge.
    Solver(String),
}

impl Clone for GenericPesError {
    fn clone(&self) -> Self {
        match self {
            Self::Saddle(err) => Self::Saddle(err.clone()),
            Self::Spectral(err) => Self::Spectral(*err),
            Self::InvalidInput(s) => Self::InvalidInput(s.clone()),
            Self::Surface(s) => Self::Surface(s.clone()),
            Self::RegularizedPivot(s) => Self::RegularizedPivot(s.clone()),
            Self::SpectralExclusion(s) => Self::SpectralExclusion(s.clone()),
            Self::DegenerateRotationBasis(s) => Self::DegenerateRotationBasis(s.clone()),
            Self::NotStationary { grad_norm } => Self::NotStationary {
                grad_norm: *grad_norm,
            },
            Self::Index { expected, found } => Self::Index {
                expected: *expected,
                found: *found,
            },
            Self::Numerical(s) => Self::Numerical(s.clone()),
            Self::Solver(s) => Self::Solver(s.clone()),
        }
    }
}

impl fmt::Display for GenericPesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Saddle(err) => write!(f, "{err}"),
            Self::Spectral(err) => write!(f, "{err}"),
            Self::InvalidInput(msg)
            | Self::Surface(msg)
            | Self::RegularizedPivot(msg)
            | Self::SpectralExclusion(msg)
            | Self::DegenerateRotationBasis(msg)
            | Self::Numerical(msg)
            | Self::Solver(msg) => f.write_str(msg),
            Self::NotStationary { grad_norm } => {
                write!(
                    f,
                    "instanton is not stationary, projected gradient {grad_norm}"
                )
            }
            Self::Index { expected, found } => {
                write!(f, "Morse index {found}, expected {expected}")
            }
        }
    }
}

impl std::error::Error for GenericPesError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Saddle(err) => Some(err),
            Self::Spectral(err) => Some(err),
            _ => None,
        }
    }
}

impl From<rgsaddle::SaddleError> for GenericPesError {
    fn from(err: rgsaddle::SaddleError) -> Self {
        Self::Saddle(err)
    }
}

impl From<SpectralError> for GenericPesError {
    fn from(err: SpectralError) -> Self {
        Self::Spectral(err)
    }
}

pub use bead_rate::{
    barrier_factor, beta_from_kelvin, collapsed_reactant, crossover_temperature,
    masses_from_dalton, rate_from_well, translations_or_empty, Jacobian, RateReport, AMU_AU,
    AU_TIME_S, KB_HARTREE,
};
pub use block_score::spring_ring_kept_log;
pub use instanton::{rate, rate_sweep, RateError, RatePoint, RateSweep, Station, CERTIFIED_BAR};
pub use logdet::{
    assemble_cyclic, block_work, dense_logabs, dense_ring_allocations, jacobi_sym,
    logdet_cyclic_blocks, logdet_cyclic_strict, reset_block_work, reset_dense_ring_allocations,
    solve_cyclic_blocks, BlockWork, Spectrum,
};
pub use pes::{Pes, PesOut};
pub use ring::{
    continue_beta, cosine_warm_start, fluctuation, frame_atoms, global_translations, max_abs,
    optimize, potential_index1, project_gradient, reference_spectrum, refine_index1,
    rigid_mode_count, rigid_translations, time_shift_vector, unstable_mode, RefineReport,
    RigidFrame, Ring,
};
pub use separation::{separation_quadrature, tangent_jacobian, SeparationScore};
pub use structured::{
    logdet_auto, logdet_circulant_spikes, logdet_constant_ring, logdet_ring_plus_spikes,
    LogdetRoute, LOGDET_CROSSOVER,
};
pub use turning::{bond_difference, turning_observable, BondPair, OrthoCell};

/// Harmonic partition `1 / (2 sinh(β ω / 2))` at `ℏ = 1`.
pub fn harmonic_exact_log_q(omega: f64, beta: f64) -> f64 {
    -instanton::log_two_sinh(0.5 * beta * omega)
}

/// Finite-bead harmonic partition from the ring eigenvalues, one degree of freedom.
pub fn harmonic_bead_log_q(omega: f64, beta: f64, beads: usize) -> f64 {
    let beta_n = beta / beads as f64;
    let spring = 1.0 / beta_n.powi(2);
    let mut log_det = 0.0;
    for j in 0..beads {
        let lam = omega * omega
            + 4.0
                * spring
                * rgsafemath_core::sin_certified(std::f64::consts::PI * j as f64 / beads as f64)
                    .powi(2);
        log_det += rgsafemath_core::ln_certified(lam);
    }
    -(beads as f64) * rgsafemath_core::ln_certified(beta_n) - 0.5 * log_det
}

#[cfg(test)]
mod tests {
    use super::GenericPesError;

    #[test]
    fn index_error_display_names_both_counts() {
        assert_eq!(
            GenericPesError::Index {
                expected: 1,
                found: 3,
            }
            .to_string(),
            "Morse index 3, expected 1"
        );
    }
}
