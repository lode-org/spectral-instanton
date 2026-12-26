//! Morse index from Sturm oscillation counting along the Jacobi shoot.
//!
//! The conjugate points of the periodic instanton are read from zeros of the
//! fundamental Jacobi field propagated with the same local transfers as
//! [`crate::shooting::primed_log_det`]. That count certifies the negative
//! index without a nearest-zero eigen-deflation. The phase zero mode is
//! counted from the analytic border. The Maslov index records sign changes at
//! conjugate crossings for the fluctuation prefactor.

use crate::chirp::ChirpMap;
use crate::error::SiError;
use crate::pes::Pes;
use crate::shooting::{self, FluctuationDet};

/// Certified Morse data on an instanton orbit at one temperature.
#[derive(Clone, Debug, PartialEq)]
pub struct MorseCertificate {
    /// Negative modes of the bordered fluctuation operator.
    pub negative: usize,
    /// Zero modes removed by the analytic border (phase plus any rigid slots).
    pub zero: usize,
    /// Imaginary-time locations of conjugate points along the shoot.
    pub conjugate: Vec<f64>,
    /// Maslov index: one increment at each conjugate sign crossing.
    pub maslov: usize,
    /// Sturm oscillation total over all vibrational coordinates.
    pub oscillations: usize,
}

/// Prefactor phase sign from the Maslov index: `(-1)^maslov`.
pub fn maslov_sign(maslov: usize) -> f64 {
    if maslov % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Semiclassical phase offset `μ π/2` carried into the rate assembly.
pub fn maslov_phase(maslov: usize) -> f64 {
    maslov as f64 * crate::spectral::PI * 0.5
}

/// Continuation guard built from successive Morse certificates.
#[derive(Clone, Debug)]
pub struct IndexTracker {
    anchor: Option<MorseCertificate>,
}

impl IndexTracker {
    pub fn new() -> Self {
        Self { anchor: None }
    }

    /// Observe a certificate; refuse when the negative or zero counts drift.
    pub fn observe(&mut self, report: &MorseCertificate) -> Result<(), SiError> {
        if let Some(expected) = &self.anchor {
            if report.negative != expected.negative {
                return Err(SiError::index(expected.negative, report.negative));
            }
            if report.zero != expected.zero {
                return Err(SiError::zero_modes(expected.zero, report.zero));
            }
        } else {
            self.anchor = Some(report.clone());
        }
        Ok(())
    }

    pub fn anchor(&self) -> Option<&MorseCertificate> {
        self.anchor.as_ref()
    }
}

impl Default for IndexTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Build shooting samples, propagate the Jacobi field, and assemble a certificate.
pub fn morse_certificate<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    times: &[f64],
    geom: &[f64],
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
    map: Option<ChirpMap>,
) -> Result<(MorseCertificate, FluctuationDet), SiError> {
    let (samples, n, det) = shooting::fluctuation_samples_and_det(
        coeff, k_count, beta, times, geom, masses, pes, n_remove, map,
    )?;
    let nulls = shooting::NullEnds::of_orbit(coeff, k_count, beta, masses, n_remove, map)?;
    let mono = shooting::jacobi_monodromy_of_orbit(&samples, n, &nulls)?;
    let sturm = shooting::sturm_oscillations(&samples, n, beta)
        .map_err(shooting::ConjugateError::into_si)?;
    let negative = mono.unstable;
    let zero = n_remove;
    let oscillations = sturm.total;
    let conjugate = sturm.conjugate;
    let maslov = sturm.maslov;
    let cert = MorseCertificate {
        negative,
        zero,
        conjugate,
        maslov,
        oscillations,
    };
    Ok((cert, det))
}

/// Malonaldehyde has no Morse arm on this build.
///
/// `rgpot-core` dispatches a caller-supplied callback, and `RgpotPes`
/// is that adapter. No GFN2-xTB or dxtb evaluator is linked, so there is no
/// surface to shoot. A stored saddle Hessian is a constant ring, not this orbit.
pub fn malonaldehyde_morse_index() -> Result<MorseCertificate, SiError> {
    Err(SiError::RouteUnavailable {
        surface: std::borrow::Cow::Borrowed("malonaldehyde"),
        detail: std::borrow::Cow::Borrowed(
            "rgpot has no GFN2-xTB evaluator; RgpotPes is a callback and dxtb is not linked",
        ),
    })
}

/// Require exactly one negative and one zero mode on the standard instanton.
pub fn certify_instanton(report: &MorseCertificate) -> Result<(), SiError> {
    if report.negative != 1 {
        return Err(SiError::index(1, report.negative));
    }
    if report.zero != 1 {
        return Err(SiError::zero_modes(1, report.zero));
    }
    Ok(())
}

/// Sign and log-magnitude of the Maslov factor `(-1)^maslov`.
///
/// The factor is a pure sign, so the magnitude is 1 and its logarithm is 0.
/// The sign is carried beside that logarithm: `ln` of a negative sign is not
/// a real value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaslovLog {
    pub sign: i32,
    pub log_magnitude: f64,
}

/// Maslov factor split into a sign and a log-magnitude.
pub fn maslov_log_sign(maslov: usize) -> MaslovLog {
    let sign = if maslov % 2 == 0 { 1 } else { -1 };
    MaslovLog {
        sign,
        log_magnitude: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::{DirectionalProduct, Pes, PesDeriv};
    use crate::shooting::{fold_half_period, primed_log_det};

    struct Curvature(f64);

    impl Pes for Curvature {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let value: Vec<f64> = v.iter().map(|component| self.0 * component).collect();
            let scale = value
                .iter()
                .fold(0.0_f64, |acc, entry| acc.max(entry.abs()));
            Ok(DirectionalProduct::quadratic(
                value,
                v.len() as u64,
                scale.max(self.0.abs()),
            ))
        }
    }

    fn constant_path(beta: f64, count: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut coeff = vec![0.0; 2];
        coeff[0] = 0.2;
        let times: Vec<f64> = (0..count).map(|j| j as f64 * beta / count as f64).collect();
        let geom = vec![coeff[0]; count];
        (coeff, times, geom)
    }

    #[test]
    fn stable_curvature_has_no_conjugate_points() {
        let beta = 4.0;
        let omega2 = 0.25;
        let (coeff, times, geom) = constant_path(beta, 32);
        let mut pes = Curvature(omega2);
        let (cert, _) =
            morse_certificate(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0, None)
                .expect("certificate");
        assert_eq!(cert.negative, 0);
        assert_eq!(cert.zero, 0);
        assert!(cert.conjugate.is_empty());
        assert_eq!(cert.maslov, 0);
    }

    struct DiagCurvature(Vec<f64>);

    impl Pes for DiagCurvature {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let value: Vec<f64> = v
                .iter()
                .zip(&self.0)
                .map(|(component, curvature)| curvature * component)
                .collect();
            let scale = value
                .iter()
                .fold(0.0_f64, |acc, entry| acc.max(entry.abs()));
            Ok(DirectionalProduct::quadratic(value, v.len() as u64, scale))
        }
    }

    fn uniform_path(beta: f64, count: usize, d: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut coeff = vec![0.0; 2 * d];
        for a in 0..d {
            coeff[a] = 0.2;
        }
        coeff[d] = 0.15;
        let times: Vec<f64> = (0..count).map(|j| j as f64 * beta / count as f64).collect();
        let geom = vec![coeff[0]; count * d];
        (coeff, times, geom)
    }

    #[test]
    fn one_unstable_mode_is_certified_on_the_barrier() {
        // β = 4, λ = -4, ω = 2, α = βω/(2π) = 4/π is not an integer.
        // The periodic index is 2⌊α⌋+1 = 3. The positive curvature adds nothing.
        let beta = 4.0;
        let (coeff, times, geom) = uniform_path(beta, 32, 2);
        let mut pes = DiagCurvature(vec![-4.0, 0.25]);
        let (cert, det) = morse_certificate(
            &coeff,
            2,
            beta,
            &times,
            &geom,
            &[1.0, 1.0],
            &mut pes,
            1,
            None,
        )
        .expect("certificate");
        assert_eq!(cert.negative, 3);
        assert_eq!(cert.zero, 1);
        assert_eq!(cert.oscillations, 2);
        assert_eq!(cert.maslov, 2);
        assert_eq!(cert.conjugate.len(), 2);
        let _ = det;
    }

    #[test]
    fn periodic_index_one_still_certifies() {
        // λ = -1, ω = 1, β = 4, α = 2/π < 1, so the periodic index is 1.
        let beta = 4.0;
        let (coeff, times, geom) = uniform_path(beta, 32, 2);
        let mut pes = DiagCurvature(vec![-1.0, 0.25]);
        let (cert, _) = morse_certificate(
            &coeff,
            2,
            beta,
            &times,
            &geom,
            &[1.0, 1.0],
            &mut pes,
            1,
            None,
        )
        .expect("certificate");
        assert_eq!(cert.negative, 1);
        assert_eq!(cert.zero, 1);
        certify_instanton(&cert).expect("index one certifies");
        assert_eq!(cert.oscillations, 1);
        assert_eq!(cert.maslov, 1);
        assert!((cert.conjugate[0] - crate::spectral::PI).abs() < 1.0e-6);
    }

    #[test]
    fn short_steps_keep_the_closed_form_index() {
        let beta = 4.0;
        let (coeff, times, geom) = uniform_path(beta, 256, 1);
        let mut pes = DiagCurvature(vec![-4.0]);
        let (cert, _) =
            morse_certificate(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0, None)
                .expect("certificate");
        assert_eq!(cert.negative, 3);
        assert_eq!(cert.oscillations, 2);
    }

    #[test]
    fn harmonic_index_matches_the_closed_form() {
        let beta = 4.0;
        let cases = [
            0.5_f64,
            1.0,
            1.5,
            2.0,
            crate::spectral::PI * 0.5,
            crate::spectral::PI,
        ];
        for omega in cases {
            let (coeff, times, geom) = uniform_path(beta, 48, 1);
            let mut pes = DiagCurvature(vec![-(omega * omega)]);
            let (cert, _) =
                morse_certificate(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0, None)
                    .expect("certificate");
            assert_eq!(
                cert.negative,
                harmonic_periodic_index(omega, beta),
                "ω={omega}"
            );
        }
    }

    #[test]
    fn long_period_flat_mode_keeps_the_scalar_index() {
        use crate::shooting::{jacobi_curvature_samples, jacobi_monodromy};
        // A parked zero mode sits on the Neumann cut for the whole half-period.
        // Crossing the cut must stay on the oscillating mode. The index is read
        // from the Jacobi field; the bordered fluctuation determinant is singular
        // for this zero mode and is not part of the count.
        let beta = 200.0;
        let omega = 1.0;
        let (coeff, times, geom) = uniform_path(beta, 64, 2);
        let mut pes = DiagCurvature(vec![-(omega * omega), 0.0]);
        let (samples, n, _) =
            jacobi_curvature_samples(&coeff, 2, beta, &times, &geom, &[1.0, 1.0], &mut pes, None)
                .expect("samples");
        let mono = jacobi_monodromy(&samples, n).expect("monodromy");
        assert_eq!(mono.unstable, harmonic_periodic_index(omega, beta));
    }

    #[test]
    fn exact_integer_alpha_is_a_kernel_not_a_refusal() {
        // α = βω/(2π) = 1 exactly. The endpoint focal point is a kernel.
        let beta = 2.0 * crate::spectral::PI;
        let (coeff, times, geom) = uniform_path(beta, 64, 1);
        let mut pes = DiagCurvature(vec![-1.0]);
        let (cert, _) =
            morse_certificate(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0, None)
                .expect("kernel");
        assert_eq!(cert.negative, 1);
        assert_eq!(cert.oscillations, 1);
    }

    #[test]
    fn degenerate_crossing_counts_both_modes() {
        let beta = 4.0;
        let (coeff, times, geom) = uniform_path(beta, 32, 2);
        let mut pes = DiagCurvature(vec![-4.0, -4.0]);
        let (cert, _) = morse_certificate(
            &coeff,
            2,
            beta,
            &times,
            &geom,
            &[1.0, 1.0],
            &mut pes,
            0,
            None,
        )
        .expect("certificate");
        assert_eq!(cert.negative, 6);
        assert_eq!(cert.oscillations, 4);
        assert_eq!(cert.maslov, 4);
    }

    #[test]
    fn rotated_constant_curvature_adds_the_scalar_indices() {
        use crate::shooting::{jacobi_monodromy, sturm_oscillations, JacobiSample};
        let beta = 4.0;
        let c = 0.6;
        let s = 0.8;
        let unstable = -4.0;
        let stable = -1.0;
        let w00 = c * c * unstable + s * s * stable;
        let w01 = c * s * (unstable - stable);
        let w11 = s * s * unstable + c * c * stable;
        let samples = vec![JacobiSample {
            duration: beta,
            tau: 0.5 * beta,
            curvature: vec![w00, w01, w01, w11],
        }];
        let mono = jacobi_monodromy(&samples, 2).expect("monodromy");
        let sturm = sturm_oscillations(&samples, 2, beta).expect("sturm");
        assert_eq!(mono.unstable, 4);
        assert_eq!(sturm.total, 3);
        assert_eq!(sturm.maslov, 3);
    }

    #[test]
    fn odd_maslov_keeps_a_finite_log_magnitude() {
        let odd = maslov_log_sign(1);
        assert_eq!(odd.sign, -1);
        assert_eq!(odd.log_magnitude, 0.0);
        assert!(odd.log_magnitude.is_finite());
        let even = maslov_log_sign(2);
        assert_eq!(even.sign, 1);
        assert_eq!(even.log_magnitude, 0.0);
    }

    #[test]
    fn near_endpoint_crossing_is_refused() {
        use crate::shooting::{ConjugateError, JacobiSample};
        let beta = crate::spectral::PI + 2.0e-2;
        let samples = vec![JacobiSample {
            duration: beta,
            tau: 0.5 * beta,
            curvature: vec![-1.0],
        }];
        match shooting::sturm_oscillations(&samples, 1, beta) {
            Err(ConjugateError::Ambiguous(hit)) => {
                assert!(hit.gap > 0.0);
                assert!(hit.gap < hit.tolerance);
                assert!(hit.slope.is_finite());
                match ConjugateError::Ambiguous(hit.clone()).into_si() {
                    SiError::AmbiguousCrossing {
                        tau,
                        gap,
                        slope,
                        tolerance,
                    } => {
                        assert_eq!(tau, hit.tau);
                        assert_eq!(gap, hit.gap);
                        assert_eq!(slope, hit.slope);
                        assert_eq!(tolerance, hit.tolerance);
                    }
                    other => panic!("expected a typed crossing, got {other}"),
                }
            }
            Ok(_) => panic!("expected an ambiguous crossing"),
            Err(ConjugateError::Failed(error)) => panic!("expected ambiguous, got {error}"),
        }
    }

    fn harmonic_periodic_index(omega: f64, beta: f64) -> usize {
        let alpha = beta * omega / (2.0 * crate::spectral::PI);
        let nearest = alpha.round();
        if (alpha - nearest).abs() < 1.0e-8 {
            if nearest <= 0.0 {
                0
            } else {
                (2.0 * nearest - 1.0) as usize
            }
        } else if alpha > 0.0 {
            (2.0 * alpha.floor() + 1.0) as usize
        } else {
            0
        }
    }

    #[test]
    fn maslov_sign_flips_once_per_conjugate_crossing() {
        assert_eq!(maslov_sign(0), 1.0);
        assert_eq!(maslov_sign(1), -1.0);
        assert_eq!(maslov_sign(2), 1.0);
    }

    #[test]
    fn index_tracker_refuses_a_change() {
        let a = MorseCertificate {
            negative: 1,
            zero: 1,
            conjugate: vec![1.0],
            maslov: 1,
            oscillations: 1,
        };
        let b = MorseCertificate {
            negative: 0,
            zero: 1,
            conjugate: vec![],
            maslov: 0,
            oscillations: 0,
        };
        let mut tracker = IndexTracker::new();
        tracker.observe(&a).expect("first");
        assert!(matches!(
            tracker.observe(&b),
            Err(SiError::Index {
                expected: 1,
                found: 0,
                ..
            })
        ));
        let mut wrong_zero = a.clone();
        wrong_zero.zero = 2;
        assert!(matches!(
            tracker.observe(&wrong_zero),
            Err(SiError::ZeroModes {
                expected: 1,
                found: 2,
            })
        ));
    }

    #[test]
    fn instanton_certificate_requires_one_negative_and_one_zero_mode() {
        let certificate = MorseCertificate {
            negative: 1,
            zero: 1,
            conjugate: vec![1.0],
            maslov: 1,
            oscillations: 1,
        };
        certify_instanton(&certificate).expect("index-one certificate");

        let mut wrong_negative = certificate.clone();
        wrong_negative.negative = 2;
        assert!(matches!(
            certify_instanton(&wrong_negative),
            Err(SiError::Index {
                expected: 1,
                found: 2,
                ..
            })
        ));

        let mut wrong_zero = certificate;
        wrong_zero.zero = 7;
        assert!(matches!(
            certify_instanton(&wrong_zero),
            Err(SiError::ZeroModes {
                expected: 1,
                found: 7,
            })
        ));
    }

    #[test]
    fn malonaldehyde_route_is_unavailable() {
        match malonaldehyde_morse_index() {
            Err(SiError::RouteUnavailable { surface, detail }) => {
                assert_eq!(surface, "malonaldehyde");
                assert!(detail.contains("rgpot"));
                assert!(detail.contains("dxtb"));
            }
            Ok(_) => panic!("malonaldehyde returned a certificate"),
            Err(other) => panic!("expected RouteUnavailable, got {other}"),
        }
    }

    #[test]
    fn primed_det_still_runs_beside_the_certificate() {
        let beta = 4.0;
        let (coeff, times, geom) = constant_path(beta, 16);
        let mut pes = Curvature(0.25);
        let got = primed_log_det(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0).expect("det");
        let (cert, det) =
            morse_certificate(&coeff, 2, beta, &times, &geom, &[1.0], &mut pes, 0, None)
                .expect("certificate");
        assert!((got.log_det - det.log_det).abs() <= got.bar + det.bar);
        assert_eq!(cert.negative, 0);
    }

    struct RecordingCurvature {
        points: Vec<f64>,
    }

    impl Pes for RecordingCurvature {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.points.push(x[0]);
            Ok(DirectionalProduct::quadratic(
                v.to_vec(),
                v.len() as u64,
                f64::EPSILON,
            ))
        }
    }

    #[test]
    fn chirped_shoot_follows_the_physical_time_trajectory() -> Result<(), SiError> {
        let beta = 7.0;
        let count = 8usize;
        let k_count = 3usize;
        let coeff = vec![0.2, 0.7, -0.1];
        let map = ChirpMap::new(0.8, 0.05).expect("chirp");
        let times: Vec<f64> = (0..count)
            .map(|index| beta * index as f64 / count as f64)
            .collect();
        let phases: Vec<f64> = times
            .iter()
            .map(|tau| map.forward(fold_half_period(2.0 * crate::spectral::PI * tau / beta)))
            .collect::<Result<_, _>>()?;
        let geom = crate::spectral::cosine_at(&coeff, k_count, 1, &phases);
        let mut pes = RecordingCurvature { points: Vec::new() };
        morse_certificate(
            &coeff,
            k_count,
            beta,
            &times,
            &geom,
            &[1.0],
            &mut pes,
            0,
            Some(map),
        )
        .expect("chirped certificate");

        let h = beta / count as f64;
        let offset = h / (2.0 * 3.0_f64.sqrt());
        let mut expected = Vec::with_capacity(2 * count);
        for index in 0..count {
            let center = (index as f64 + 0.5) * h;
            for shifted in [center - offset, center + offset] {
                let tau = if shifted >= beta {
                    shifted - beta
                } else {
                    shifted
                };
                let phase =
                    map.forward(fold_half_period(2.0 * crate::spectral::PI * tau / beta))?;
                expected.push(
                    coeff
                        .iter()
                        .enumerate()
                        .map(|(mode, amplitude)| amplitude * (mode as f64 * phase).cos())
                        .sum::<f64>(),
                );
            }
        }
        assert_eq!(pes.points.len(), expected.len());
        for (got, physical) in pes.points.iter().zip(expected) {
            assert!(
                (got - physical).abs() <= 8.0 * f64::EPSILON,
                "shoot point {got} differs from physical trajectory {physical}"
            );
        }
        Ok(())
    }
}
