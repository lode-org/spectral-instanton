//! Finite Störmer/Neville determinant of one CoupledWell Chebyshev polynomial.
//!
//! The certificate encloses that retained extrapolant. Orbit error, the
//! Bernstein remainder, continuum truncation, and the other cold-rate terms
//! stay outside that interval.

#[cfg(feature = "certify_mpfr")]
use rug::ops::DivAssignRound;

#[cfg(feature = "certify_mpfr")]
use crate::error::{CertifiedQuantity, SiError, Uncertified};
#[cfg(feature = "certify_mpfr")]
use crate::hvp_cheb::LobattoCurvature;
#[cfg(feature = "certify_mpfr")]
use crate::pes::{BernsteinOrbit, Pes};
#[cfg(feature = "certify_mpfr")]
use crate::sector_det::SectorModes;

/// Inputs of one Lobatto request. The panel schedule is the one the historical
/// sector determinant retained.
#[cfg(feature = "certify_mpfr")]
pub(crate) struct LobattoInput<'a> {
    pub beta: f64,
    pub masses: &'a [f64],
    pub basis: &'a [f64],
    pub dim: usize,
    pub tau_star: f64,
    pub dirichlet: &'a SectorModes,
    pub neumann: &'a SectorModes,
    pub removed: usize,
    pub coeff: &'a [f64],
    pub k_count: usize,
    pub theta_star: f64,
    pub sigma: f64,
    pub levels: usize,
    pub coarse: usize,
    pub quarter: bool,
    pub continuum_estimate: f64,
    pub curvature: LobattoCurvature,
}

/// How the Neumann lattice correction enters the finite determinant.
#[cfg(feature = "certify_mpfr")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeumannCorrectionCertificate {
    /// One frozen shift per retained level, shared by both sectors.
    FrozenCommonControlVariate,
}

/// Assumptions left outside the finite-determinant interval.
#[cfg(feature = "certify_mpfr")]
#[derive(Debug, Clone)]
pub struct DeterminantAssumptions {
    /// The supplied orbit coefficients and chirp map are exact binary inputs.
    pub given_orbit_binary_inputs: bool,
    /// Panel counts of every retained finite Störmer level.
    pub finite_stormer_levels: Vec<usize>,
    pub neumann_correction: NeumannCorrectionCertificate,
    /// Orbit error is outside the interval.
    pub excludes_orbit_error: bool,
    /// Continuum Störmer truncation is outside the interval.
    pub excludes_continuum_truncation: bool,
    /// Binary64 beta is an exact input.
    pub treats_f64_beta_as_exact: bool,
    /// Binary64 masses are exact inputs. One square root per mass is shared
    /// by the sample directions and the back-projection.
    pub treats_f64_masses_as_exact: bool,
    /// The binary64 sector basis is an exact input.
    pub treats_f64_basis_as_exact: bool,
    /// Binary64 zero-mode data are exact inputs.
    pub treats_f64_zero_modes_as_exact: bool,
    /// Binary64 matching data are exact inputs.
    pub treats_f64_matching_data_as_exact: bool,
    /// Binary64 CoupledWell parameters are exact inputs.
    pub treats_f64_surface_parameters_as_exact: bool,
    /// The bordered expression is the retained first-order zero-mode formula.
    pub excludes_error_beyond_first_order_zero_mode_formula: bool,
    /// The historical f64 estimate selected the retained levels.
    pub panel_levels_selected_by_estimate: bool,
    /// Historical estimate of the retained-to-continuum gap. Not a proof.
    pub continuum_truncation_estimate: f64,
    /// Derived arithmetic precision.
    pub arithmetic_required_bits: u32,
    pub mpfr_precision_bits: u32,
    pub chebyshev_degree: usize,
    pub bernstein_rho: f64,
    pub ellipse_hessian_majorant: f64,
    pub real_segment_hessian_bound: f64,
    pub sampled_mass_weighted_hvp_radius: f64,
    pub required_mass_weighted_eta: f64,
    /// Proved interpolation remainder, excluded from the determinant interval.
    pub excluded_chebyshev_hvp_remainder: f64,
}

/// Slot carried beside the historical rate. Empty unless `certify_mpfr` is on.
#[cfg(feature = "certify_mpfr")]
pub(crate) type CertificateSlot = Option<DeterminantCertificate>;

/// Slot carried beside the historical rate. Empty unless `certify_mpfr` is on.
#[cfg(not(feature = "certify_mpfr"))]
pub(crate) type CertificateSlot = Option<()>;

/// Interval around one retained finite Neville determinant.
#[cfg(feature = "certify_mpfr")]
#[derive(Debug, Clone)]
pub struct DeterminantCertificate {
    /// Nearest binary64 projection of the interval midpoint.
    pub value: f64,
    /// MPFR midpoint.
    pub midpoint: rug::Float,
    /// MPFR radius about `midpoint`.
    pub radius: rug::Float,
    /// Radius when `value` is used as the centre.
    pub binary64_projection_radius: f64,
    pub assumptions: DeterminantAssumptions,
}

/// Upper bound of `peak / sqrt(mass)`.
///
/// The square root is rounded down and the quotient is rounded up, then the
/// binary64 image is rounded up again. A zero peak stays zero. Any other
/// non-finite or non-positive input returns `+∞`.
#[cfg(feature = "certify_mpfr")]
fn mass_scaled_radius(peak: f64, mass: f64) -> f64 {
    if !(peak.is_finite() && peak >= 0.0 && mass.is_finite() && mass > 0.0) {
        return f64::INFINITY;
    }
    if peak == 0.0 {
        return 0.0;
    }
    let mut root = rug::Float::with_val(53, mass);
    root.sqrt_round(rug::float::Round::Down);
    let mut quotient = rug::Float::with_val(53, peak);
    quotient.div_assign_round(&root, rug::float::Round::Up);
    quotient.to_f64_round(rug::float::Round::Up)
}

/// Bits of precision that `steps` Störmer steps of an interval frame cost.
///
/// A step takes the pair `(y₋, y)` to `(y, 2y − y₋ + h² W y)`. If every entry
/// has the radius `r`, the new pair has an error of Frobenius norm at most
/// `2 √(1 + (3 + √2 h² K)²) r`, with `K` the curvature bound. The verified QR
/// of `mpfr_sector` turns an error `e` into the radius `2e / σ`, where `σ` is
/// the smallest singular value of the step. The step has the determinant one,
/// so `1 / σ` is its largest singular value, `(a + √(a² + 4)) / 2` with
/// `a = 2 + h² K`. The radius therefore grows by a fixed factor on every step,
/// also where the frame itself does not grow.
#[cfg(feature = "certify_mpfr")]
fn frame_widening_bits(curvature_bound: f64, h: f64, steps: usize) -> f64 {
    let curvature = h * h * curvature_bound;
    let error =
        2.0 * rgsafemath_core::hypot_certified(1.0_f64, 3.0 + std::f64::consts::SQRT_2 * curvature);
    let largest = 2.0 + curvature;
    let inverse_sigma = 0.5 * (largest + rgsafemath_core::hypot_certified(largest, 2.0));
    rgsafemath_core::log2_certified(2.0 * error * inverse_sigma) * steps as f64
}

#[cfg(feature = "certify_mpfr")]
pub(crate) fn finite_determinant<P: Pes>(
    pes: &mut P,
    input: LobattoInput<'_>,
) -> Result<DeterminantCertificate, SiError> {
    if input.dim != 2 || input.masses.len() != 2 || input.basis.len() != 4 {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::CoupledWellFrame,
        )));
    }
    let ellipse = input.curvature.ellipse();
    let tolerance = input.curvature.tolerance();
    let orbit = BernsteinOrbit {
        rho: ellipse.rho(),
        coeff: input.coeff,
        k_count: input.k_count,
        dim: input.dim,
        theta_star: input.theta_star,
        sigma: input.sigma,
    };
    let max_norm = pes.certified_bernstein_hessian_bound(&orbit)?;
    let real_max_norm = pes.certified_real_hessian_bound(&orbit)?;
    let v0 = pes.coupled_well_mpfr_v0()?;
    if input.levels == 0 || input.coarse < 2 {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::PanelSchedule,
        )));
    }
    let panel_levels: Vec<usize> = (1..=input.levels)
        .map(|level| {
            input.coarse.checked_mul(level).ok_or_else(|| {
                SiError::uncertified(Uncertified::Overflow(CertifiedQuantity::PanelCount))
            })
        })
        .collect::<Result<_, _>>()?;
    let total_panels = panel_levels.iter().try_fold(0usize, |sum, panels| {
        sum.checked_add(*panels).ok_or_else(|| {
            SiError::uncertified(Uncertified::Overflow(CertifiedQuantity::PanelCount))
        })
    })?;
    let certified_ellipse = crate::hvp_cheb::CertifiedEllipse {
        rho: ellipse.rho(),
        max_norm,
        real_max_norm,
    };
    let scale = crate::hvp_cheb::comparison(input.masses, 0.5 * input.beta, &certified_ellipse)?;
    // Degree and precision sizing. K sets the growth factor and the widening of
    // the frames, and M(rho) sets the Bernstein remainder. Neither quantity
    // enters the determinant interval. M(rho) weights the cosine coefficient k
    // with a power that grows with k, so the last coefficients, which are
    // rounding noise, decide it: the degree can differ by a few between machines.
    let round_trip_growth = crate::hvp_cheb::exp_upper(scale.curvature_bound.sqrt() * input.beta)?;
    let panel_pairs = total_panels.checked_mul(total_panels).ok_or_else(|| {
        SiError::uncertified(Uncertified::Overflow(CertifiedQuantity::PairedPanelCount))
    })?;
    let eta_nearest = tolerance / round_trip_growth / panel_pairs as f64;
    if eta_nearest.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        || !eta_nearest.is_finite()
    {
        return Err(SiError::uncertified(Uncertified::Invalid(
            CertifiedQuantity::SizingBudget,
        )));
    }
    let required_eta = f64::next_down(eta_nearest);
    let degree = crate::hvp_cheb::chebyshev_degree(&certified_ellipse, required_eta, &scale, 1)?;
    let half = 0.5 * input.beta;
    let n_star = if input.quarter {
        (input.coarse / 2) as f64
    } else {
        (input.tau_star / half * input.coarse as f64).round()
    };
    let anchor_panels: Vec<usize> = panel_levels
        .iter()
        .map(|panels| {
            let anchor = n_star * (*panels / input.coarse) as f64;
            if !(anchor > 0.0 && anchor < *panels as f64) {
                return Err(SiError::uncertified(Uncertified::Invalid(
                    CertifiedQuantity::MatchingPoint,
                )));
            }
            Ok(anchor as usize)
        })
        .collect::<Result<_, _>>()?;
    let eta_bits = (-rgsafemath_core::log2_certified(required_eta)).ceil();
    if !(eta_bits.is_finite() && eta_bits > 0.0 && eta_bits <= u32::MAX as f64) {
        return Err(SiError::uncertified(Uncertified::Overflow(
            CertifiedQuantity::PrecisionCount,
        )));
    }
    let eta_bits = eta_bits as u32;
    let operation_count = degree
        .checked_add(1)
        .and_then(|count| count.checked_mul(total_panels))
        .and_then(|count| count.checked_mul(input.k_count))
        .and_then(|count| count.checked_mul(input.dim))
        .and_then(|count| count.checked_mul(input.levels))
        .ok_or_else(|| {
            SiError::uncertified(Uncertified::Overflow(CertifiedQuantity::OperationCount))
        })?;
    let accumulation_bits = rgsafemath_core::log2_certified(operation_count as f64).ceil();
    if !(accumulation_bits.is_finite()
        && accumulation_bits >= 0.0
        && accumulation_bits <= u32::MAX as f64)
    {
        return Err(SiError::uncertified(Uncertified::Overflow(
            CertifiedQuantity::BarycentricPrecision,
        )));
    }
    let accumulation_bits = accumulation_bits as u32;
    let widening_bits = panel_levels
        .iter()
        .zip(&anchor_panels)
        .map(|(&panels, &anchor)| {
            let steps = anchor.max(panels - anchor);
            frame_widening_bits(scale.curvature_bound, half / panels as f64, steps)
        })
        .fold(0.0_f64, f64::max)
        .ceil();
    if !(widening_bits.is_finite() && widening_bits <= u32::MAX as f64) {
        return Err(SiError::uncertified(Uncertified::Overflow(
            CertifiedQuantity::PrecisionCount,
        )));
    }
    let required_bits = eta_bits
        .checked_add(accumulation_bits.checked_mul(2).ok_or_else(|| {
            SiError::uncertified(Uncertified::Overflow(
                CertifiedQuantity::BarycentricPrecision,
            ))
        })?)
        .and_then(|bits| bits.checked_add(2))
        .and_then(|bits| bits.checked_add(widening_bits as u32))
        .ok_or_else(|| {
            SiError::uncertified(Uncertified::Overflow(CertifiedQuantity::PrecisionCount))
        })?;
    let context = crate::mpfr_cheb::MpfrContext::new(required_bits)?;
    let orbit_mp = crate::mpfr_cheb::ChirpedCosineOrbit {
        coeff: input.coeff,
        k_count: input.k_count,
        theta_star: input.theta_star,
        sigma: input.sigma,
    };
    let well = crate::mpfr_cheb::CoupledWellSpec::new(v0)?;
    // One binary64 weight per basis entry. Sampling and back-projection both
    // read this vector, so the two algebraic forms of the mass quotient stay
    // the same number.
    let sqrt_mass = [input.masses[0].sqrt(), input.masses[1].sqrt()];
    let mut mass_weight = [0.0_f64; 4];
    for atom in 0..2 {
        for column in 0..2 {
            mass_weight[2 * atom + column] = input.basis[2 * atom + column] / sqrt_mass[atom];
        }
    }
    let mut interpolants = Vec::with_capacity(2);
    for column in 0..2 {
        let direction = [mass_weight[column], mass_weight[2 + column]];
        interpolants.push(crate::mpfr_cheb::sample_coupled_well_hvp(
            context, well, &orbit_mp, direction, degree,
        )?);
    }
    let sampled_peak = interpolants
        .iter()
        .flat_map(crate::mpfr_cheb::CoupledWellHvpInterpolant::samples)
        .flat_map(|sample| sample.iter())
        .map(|entry| {
            entry
                .to_ball()
                .map(|ball| ball.radius().to_f64_round(rug::float::Round::Up))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .fold(0.0_f64, f64::max);
    let sampled_hvp_radius = mass_scaled_radius(sampled_peak, scale.m_min);
    if sampled_hvp_radius.partial_cmp(&required_eta) != Some(std::cmp::Ordering::Less) {
        return Err(SiError::uncertified(Uncertified::SampledRadius {
            radius: sampled_hvp_radius,
            required_eta,
            degree,
            precision: context.precision(),
        }));
    }
    let rho = context.exact_f64(ellipse.rho())?;
    let m_bound = context.exact_f64(max_norm)?;
    let remainder = crate::mpfr_cheb::bernstein_remainder(context, &m_bound, &rho, degree)?
        .div(&context.exact_f64(scale.m_min)?)?;
    let remainder_f64 = remainder.upper().to_f64_round(rug::float::Round::Up);
    let beta = context.exact_f64(input.beta)?;
    let modes = |source: &SectorModes| -> Result<crate::mpfr_sector::MpfrSectorModes, SiError> {
        let convert = |values: &[f64]| {
            values
                .iter()
                .map(|value| context.exact_f64(*value))
                .collect::<Result<Vec<_>, _>>()
        };
        Ok(crate::mpfr_sector::MpfrSectorModes {
            value: convert(&source.psi)?,
            derivative: convert(&source.psi_dot)?,
            norm: convert(&source.norm)?,
            count: source.count,
        })
    };
    let dirichlet = modes(input.dirichlet)?;
    let neumann = modes(input.neumann)?;
    let four = context.exact_f64(4.0)?;
    let one = context.exact_f64(1.0)?;
    let precision = context.precision();
    let result = crate::mpfr_sector::coupled_well_sector_ratio(
        crate::mpfr_sector::CoupledWellSectorProblem {
            context,
            beta: beta.clone(),
            panel_levels: &panel_levels,
            anchor_panels: &anchor_panels,
            dirichlet,
            neumann,
            removed_modes: input.removed,
            hvp: move |tau: &crate::mpfr_cheb::MpfrInterval,
                       reduced: &crate::mpfr_sector::Vector|
                  -> Result<
                crate::mpfr_sector::Vector,
                crate::mpfr_error::MpfrSectorError,
            > {
                let u = four.mul(tau)?.div(&beta)?.sub(&one)?;
                let first = interpolants[0].evaluate_including_exact_nodes(&u)?;
                let second = interpolants[1].evaluate_including_exact_nodes(&u)?;
                let zero = context.exact_f64(0.0)?;
                let mut physical = [zero.clone(), zero.clone()];
                for atom in 0..2 {
                    physical[atom] = first[atom]
                        .mul(&reduced[0])?
                        .add(&second[atom].mul(&reduced[1])?)?;
                }
                let mut output = [zero.clone(), zero];
                for column in 0..2 {
                    for atom in 0..2 {
                        let projection = context.exact_f64(mass_weight[2 * atom + column])?;
                        output[column] = output[column].add(&projection.mul(&physical[atom])?)?;
                    }
                }
                Ok(output)
            },
        },
    )
    .map_err(|fault| {
        SiError::uncertified(Uncertified::Sector {
            fault,
            degree,
            precision,
            sampled_radius: sampled_hvp_radius,
            required_eta,
        })
    })?;
    // The historical rate keeps its own product count. This count belongs to
    // the interval frames and stays out of that rate.
    let _ = result.products;
    Ok(DeterminantCertificate {
        value: result.log_det,
        midpoint: result.midpoint,
        radius: result.radius,
        binary64_projection_radius: result.binary64_projection_radius,
        assumptions: DeterminantAssumptions {
            given_orbit_binary_inputs: true,
            finite_stormer_levels: panel_levels,
            neumann_correction: NeumannCorrectionCertificate::FrozenCommonControlVariate,
            excludes_orbit_error: true,
            excludes_continuum_truncation: true,
            treats_f64_beta_as_exact: true,
            treats_f64_masses_as_exact: true,
            treats_f64_basis_as_exact: true,
            treats_f64_zero_modes_as_exact: true,
            treats_f64_matching_data_as_exact: true,
            treats_f64_surface_parameters_as_exact: true,
            excludes_error_beyond_first_order_zero_mode_formula: true,
            panel_levels_selected_by_estimate: true,
            continuum_truncation_estimate: input.continuum_estimate,
            arithmetic_required_bits: required_bits,
            mpfr_precision_bits: precision,
            chebyshev_degree: degree,
            bernstein_rho: ellipse.rho(),
            ellipse_hessian_majorant: max_norm,
            real_segment_hessian_bound: real_max_norm,
            sampled_mass_weighted_hvp_radius: sampled_hvp_radius,
            required_mass_weighted_eta: required_eta,
            excluded_chebyshev_hvp_remainder: remainder_f64,
        },
    })
}

#[cfg(all(test, feature = "certify_mpfr"))]
mod tests {
    use super::*;
    use crate::doublewell::{coupled_masses, CoupledWell};
    use crate::hvp_cheb::HillHessian;
    use crate::mpfr_error::{MpfrSectorError, SectorKind};
    use crate::sector_det::SectorModes;
    use rug::Float;

    /// Precision of `rotated_proton_frame`.
    const PRECISION: u32 = 99;

    /// Two-degree proton frame, ellipse parameter 1.2, beta 2.4, tolerance `1e-16`.
    fn rotated_proton_frame(norm: f64) -> Result<DeterminantCertificate, SiError> {
        let mut pes = CoupledWell::new(1.0);
        let masses = coupled_masses();
        let theta = 2.0_f64 * std::f64::consts::PI / 180.0;
        let (sin, cos) = rgsafemath_core::sincos_certified(theta);
        let basis = [cos, -sin, sin, cos];
        let period = 1.2_f64;
        let tau_star = 0.4_f64;
        let angle = std::f64::consts::PI * tau_star / period;
        let dirichlet = SectorModes {
            psi: vec![rgsafemath_core::sin_certified(angle), 0.0],
            psi_dot: vec![
                (std::f64::consts::PI / period) * rgsafemath_core::cos_certified(angle),
                0.0,
            ],
            norm: vec![norm],
            count: 1,
        };
        let curvature = match HillHessian::lobatto(1.2, 1.0e-16).expect("ellipse") {
            HillHessian::Lobatto(curvature) => curvature,
            HillHessian::SectorProducts => {
                panic!("the Lobatto constructor stores a Lobatto curvature")
            }
        };
        finite_determinant(
            &mut pes,
            LobattoInput {
                beta: 2.4,
                masses: &masses,
                basis: &basis,
                dim: 2,
                tau_star,
                dirichlet: &dirichlet,
                neumann: &SectorModes::none(),
                removed: 0,
                coeff: &[0.15, 0.02, 0.04, -0.03],
                k_count: 2,
                theta_star: 1.0,
                sigma: 3.0,
                levels: 1,
                coarse: 4,
                quarter: false,
                continuum_estimate: 0.0,
                curvature,
            },
        )
    }

    #[test]
    fn rotated_proton_frame_encloses_the_shared_mass_weight() {
        let certificate = rotated_proton_frame(0.8).expect("rotated proton frame");
        assert_eq!(certificate.assumptions.finite_stormer_levels, vec![4]);
        assert_eq!(certificate.assumptions.mpfr_precision_bits, PRECISION);
        assert_eq!(certificate.assumptions.chebyshev_degree, 187);
        // scripts/coupled_well_frame_mpmath.py, with the exact Hessian.
        let reference = Float::with_val(
            160,
            Float::parse("3.229165041697253408295729680561528").expect("mpmath reference"),
        );
        let midpoint = Float::with_val(160, &certificate.midpoint);
        let radius = Float::with_val(160, &certificate.radius);
        let low = Float::with_val(160, &midpoint - &radius);
        let high = Float::with_val(160, &midpoint + &radius);
        assert!(
            low <= reference && reference <= high,
            "ball [{low}, {high}] excludes the reference {reference}"
        );
        let projection_center = Float::with_val(160, certificate.value);
        let projection_radius = Float::with_val(160, certificate.binary64_projection_radius);
        let projection_low = Float::with_val(160, &projection_center - &projection_radius);
        let projection_high = Float::with_val(160, &projection_center + &projection_radius);
        assert!(
            projection_low <= reference && reference <= projection_high,
            "binary64 ball [{projection_low}, {projection_high}] excludes {reference}"
        );
        let radius_f64 = certificate.radius.to_f64_round(rug::float::Round::Up);
        assert!(
            radius_f64 < 1.0e-20,
            "determinant radius {radius_f64:.6e} exceeded 1e-20"
        );
    }

    #[test]
    fn a_refusal_of_the_sector_determinant_names_its_sizing() {
        let error = rotated_proton_frame(0.0).expect_err("a zero mode without a norm");
        match &error {
            SiError::Uncertified(Uncertified::Sector {
                fault:
                    MpfrSectorError::DeterminantContainsZero {
                        sector: SectorKind::Dirichlet,
                        panels: 4,
                        ..
                    },
                degree: 187,
                precision: PRECISION,
                ..
            }) => {}
            other => panic!("expected the refusal of the Dirichlet norm, got {other}"),
        }
        let text = error.to_string();
        assert!(text.contains("sampled mass-weighted HVP radius"), "{text}");
        assert!(text.contains("required eta"), "{text}");
    }
}
