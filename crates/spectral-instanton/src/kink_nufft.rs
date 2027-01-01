//! Full Hill prefactor on a reflection-reduced uniform imaginary-time grid.
//!
//! Every curvature column is one exact [`Pes::directional`] product. Cosine
//! reflection supplies the second half of the period. The grid doubles until
//! two successive full Hill determinants agree inside their Fourier-tail
//! bounds; no path-averaged curvature or cutoff extrapolation enters the value.

#[cfg(test)]
use rustfft::num_complex::Complex;

#[cfg(test)]
use crate::dct::forward_inplace;
use crate::error::SiError;
use crate::pes::Pes;
#[cfg(test)]
use crate::pes::{DirectionalProduct, PesDeriv};
use crate::spectral::PI;

/// Certified primed Hill log-determinant.
#[derive(Debug, Clone)]
pub struct KinkPrefactor {
    pub log_det: f64,
    pub bar: f64,
    pub products: u64,
    /// Products on the grid that was kept.
    pub final_products: u64,
    /// Products spent certifying the kept grid: the coarser grids and the
    /// Morse-certificate Hessian products.
    pub certificate_products: u64,
    pub nodes: usize,
    /// Maslov index from Sturm conjugate counting on the shooting grid.
    pub maslov: usize,
}

fn resolved_orbit_modes(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
) -> Result<usize, SiError> {
    let d = masses.len();
    if k_count < 2 || coeff.len() != k_count * d || !(beta > 0.0) {
        return Err(SiError::value("kink orbit"));
    }
    let omega = 2.0 * PI / beta;
    let mut power = vec![0.0; k_count];
    for mode in 1..k_count {
        let fac = (omega * mode as f64).powi(2) * (beta / 2.0);
        for a in 0..d {
            let c = coeff[mode * d + a];
            power[mode] += masses[a] * fac * c * c;
        }
    }
    let total: f64 = power.iter().sum();
    if !(total > 0.0) {
        return Err(SiError::runtime("the orbit has no kinetic weight"));
    }
    let ops = (k_count * d * 4) as f64;
    let bar = ops * f64::EPSILON * total;
    let mut tail = total;
    let mut modes = k_count;
    for mode in 1..k_count {
        tail -= power[mode];
        if tail <= bar {
            modes = mode + 1;
            break;
        }
    }
    if tail > bar {
        return Err(SiError::runtime(
            "the orbit series does not resolve the kink",
        ));
    }
    Ok(modes)
}

struct Evaluated {
    log_det: f64,
    bar: f64,
    products: u64,
    nodes: usize,
}

fn evaluate_shooting_once<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
    nodes: usize,
) -> Result<Evaluated, SiError> {
    let d = masses.len();
    let times: Vec<f64> = (0..nodes)
        .map(|index| beta * index as f64 / nodes as f64)
        .collect();
    let path = crate::spectral::cosine_path(coeff, k_count, d, beta, &times);
    let value = crate::shooting::primed_log_det(
        coeff, k_count, beta, &times, &path, masses, pes, n_remove,
    )?;
    Ok(Evaluated {
        log_det: value.log_det,
        bar: value.bar,
        products: value.products,
        nodes: value.nodes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::{DirectionalProduct, Pes, PesDeriv};
    use crate::spectral::KB_DEFAULT;

    struct Spring(f64);

    impl Pes for Spring {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let mut value = vec![0.0; x.len()];
            for (slot, component) in value.iter_mut().zip(v) {
                *slot = self.0 * *component;
            }
            let scale = self
                .0
                .abs()
                .max(value.iter().fold(0.0_f64, |m, c| m.max(c.abs())));
            Ok(DirectionalProduct::quadratic(value, x.len() as u64, scale))
        }
    }

    struct CrossingDirections {
        amplitude: f64,
        width: f64,
    }

    impl Pes for CrossingDirections {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let signed = (x[0] / self.width).tanh();
            let value = vec![
                -self.amplitude * signed * v[0],
                self.amplitude * signed * v[1],
            ];
            Ok(DirectionalProduct::quadratic(
                value,
                x.len() as u64,
                self.amplitude,
            ))
        }
    }

    fn assert_index_two(error: SiError) {
        assert!(matches!(
            error,
            SiError::Index {
                expected: 1,
                found: 2,
                ..
            }
        ));
    }

    #[test]
    fn public_prefactors_refuse_crossing_directions_with_periodic_index_two() {
        let beta = 4.0;
        let coeff = [0.0, 0.0, 0.3, 0.0];
        let masses = [1.0, 1.0];
        let nodes = 256usize;
        let times: Vec<f64> = (0..nodes)
            .map(|index| beta * index as f64 / nodes as f64)
            .collect();
        let path = crate::spectral::cosine_path(&coeff, 2, 2, beta, &times);
        for amplitude in [1.0, 3.0] {
            let mut pes = CrossingDirections {
                amplitude,
                width: 0.1,
            };
            for n_remove in [0usize, 1] {
                let (certificate, _) = crate::morse_index::morse_certificate(
                    &coeff, 2, beta, &times, &path, &masses, &mut pes, n_remove, None,
                )
                .expect("periodic Morse certificate");
                assert_eq!(certificate.negative, 2);

                assert_index_two(
                    kink_prefactor(&coeff, 2, beta, &masses, &mut pes, n_remove)
                        .expect_err("kink prefactor must refuse index two"),
                );
                assert_index_two(
                    direct_prefactor(&coeff, 2, beta, &masses, &mut pes, n_remove)
                        .expect_err("direct prefactor must refuse index two"),
                );
                assert_index_two(
                    production_prefactor(&coeff, 2, beta, &masses, &mut pes, n_remove)
                        .expect_err("production prefactor must refuse index two"),
                );
                assert_index_two(
                    uniform_column(&coeff, 2, beta, &masses, &mut pes, n_remove, nodes)
                        .expect_err("uniform column must refuse index two"),
                );
            }
        }
    }

    #[test]
    fn a_constant_curvature_matches_the_matsubara_product() {
        let beta = 4.0;
        let omega2 = 0.25;
        let mut coeff = vec![0.0; 2];
        coeff[1] = 0.3;
        let masses = [1.0];
        let mut pes = Spring(omega2);
        let kink = converged_prefactor_with_requirement(
            &coeff,
            2,
            beta,
            &masses,
            &mut pes,
            0,
            PrefactorQuery {
                requirement: IndexRequirement::Exact(0),
                limit: PrefactorLimit::default(),
            },
        )
        .expect("kink");
        let direct = converged_prefactor_with_requirement(
            &coeff,
            2,
            beta,
            &masses,
            &mut pes,
            0,
            PrefactorQuery {
                requirement: IndexRequirement::Exact(0),
                limit: PrefactorLimit::default(),
            },
        )
        .expect("direct");
        let (analytic, _) = crate::detprime::matsubara_raw(&[omega2], beta, 0).expect("analytic");
        let closed = -crate::spectral::log_two_sinh(0.5 * beta * omega2.sqrt()).expect("sinh");
        let form = (analytic - closed).abs();
        let form_bar = 16.0 * f64::EPSILON * closed.abs();
        assert!(
            form <= form_bar,
            "kink reference {analytic} is not −ln(2 sinh) {closed} bar {form_bar}"
        );
        let gap = (kink.log_det - analytic)
            .abs()
            .max((direct.log_det - analytic).abs());
        let bar = kink.bar + direct.bar;
        eprintln!(
            "spring kink {:.8e} direct {:.8e} analytic {analytic:.8e} gap {gap:.3e} bar {bar:.3e} nodes {} / {} hvp {} / {}",
            kink.log_det,
            direct.log_det,
            kink.nodes,
            direct.nodes,
            kink.products,
            direct.products
        );
        assert!(gap <= bar, "gap {gap} bar {bar}");
    }

    struct CountedSpring {
        curvature: f64,
        calls: u64,
    }

    impl Pes for CountedSpring {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.calls = self
                .calls
                .checked_add(1)
                .expect("oracle Hessian-product count wrapped");
            let mut value = vec![0.0; x.len()];
            for (slot, component) in value.iter_mut().zip(v) {
                *slot = self.curvature * *component;
            }
            let scale = self
                .curvature
                .abs()
                .max(value.iter().fold(0.0_f64, |m, c| m.max(c.abs())));
            Ok(DirectionalProduct::quadratic(value, x.len() as u64, scale))
        }
    }

    #[test]
    fn reported_product_counts_equal_the_morse_certificate_oracle() {
        let beta = 4.0;
        let mut coeff = vec![0.0; 2];
        coeff[1] = 0.3;
        let masses = [1.0];
        let mut pes = CountedSpring {
            curvature: 0.25,
            calls: 0,
        };
        let kink = converged_prefactor_with_requirement(
            &coeff,
            2,
            beta,
            &masses,
            &mut pes,
            0,
            PrefactorQuery {
                requirement: IndexRequirement::Exact(0),
                limit: PrefactorLimit::default(),
            },
        )
        .expect("kink");
        assert!(pes.calls > kink.final_products);
        assert_eq!(
            kink.products, pes.calls,
            "kink products {} omitted Morse-certificate Hessian calls {}",
            kink.products, pes.calls
        );
        assert_eq!(
            kink.products,
            kink.final_products + kink.certificate_products
        );

        pes.calls = 0;
        let column = uniform_column_with_requirement(
            UniformRequest {
                coeff: &coeff,
                k_count: 2,
                beta,
                masses: &masses,
                n_remove: 0,
                nodes: kink.nodes,
            },
            &mut pes,
            IndexRequirement::Exact(0),
        )
        .expect("uniform column");
        assert!(pes.calls > 0);
        assert_eq!(
            column.products, pes.calls,
            "uniform products {} omitted Morse-certificate Hessian calls {}",
            column.products, pes.calls
        );
    }

    #[test]
    fn public_prefactors_refuse_a_zero_index_path() {
        let beta = 4.0;
        let coeff = [0.0, 0.3];
        let masses = [1.0];
        let mut pes = Spring(0.25);
        match kink_prefactor(&coeff, 2, beta, &masses, &mut pes, 0) {
            Err(SiError::Index {
                expected: 1,
                found: 0,
                ..
            }) => {}
            Err(error) => panic!("zero-index prefactor returned {error}"),
            Ok(_) => panic!("zero-index prefactor was accepted"),
        }
    }

    fn tanh_profile(gamma: f64) -> Result<Vec<f64>, SiError> {
        let mut panels = 8usize;
        let mut previous: Option<Vec<f64>> = None;
        let mut previous_diff: Option<f64> = None;
        loop {
            let coeff = project_tanh(gamma, panels)?;
            if let Some(before) = &previous {
                let keep = before.len().min(coeff.len());
                let mut diff = 0.0_f64;
                for k in 0..keep {
                    diff = diff.max((before[k] - coeff[k]).abs());
                }
                let scale = coeff.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let bar = (panels * keep) as f64 * f64::EPSILON * scale;
                if diff <= bar {
                    return Ok(trim_profile(&coeff));
                }
                if let Some(earlier) = previous_diff {
                    if diff >= earlier {
                        return Err(SiError::runtime(
                            "the kink profile did not settle in the cosine basis",
                        ));
                    }
                }
                previous_diff = Some(diff);
            }
            previous = Some(coeff);
            panels = panels
                .checked_mul(2)
                .ok_or_else(|| SiError::runtime("kink profile grid overflowed"))?;
        }
    }

    fn project_tanh(gamma: f64, panels: usize) -> Result<Vec<f64>, SiError> {
        let modes = panels / 2;
        let mut samples = vec![Complex::new(0.0, 0.0); panels];
        for j in 0..panels {
            let theta = 2.0 * PI * j as f64 / panels as f64;
            samples[j].re = (gamma * theta.cos()).tanh();
        }
        forward_inplace(&mut samples)?;
        let mut coeff = vec![0.0; modes];
        let inv = 1.0 / panels as f64;
        coeff[0] = samples[0].re * inv;
        for k in 1..modes {
            coeff[k] = samples[k].re * (inv + inv);
        }
        Ok(coeff)
    }

    fn trim_profile(coeff: &[f64]) -> Vec<f64> {
        // Drop a suffix only when its pointwise sum sits inside the cosine
        // rounding. An energy tail can be tiny while the sum of the
        // coefficients still moves the path.
        let scale = coeff.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let roundoff = (coeff.len() as f64) * f64::EPSILON * scale;
        let mut discarded = 0.0_f64;
        let mut keep = coeff.len();
        for k in (2..coeff.len()).rev() {
            let next = discarded + coeff[k].abs();
            if next > roundoff {
                break;
            }
            discarded = next;
            keep = k;
        }
        coeff[..keep].to_vec()
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn cbe_kink_matches_the_direct_prefactor_down_to_five_kelvin() {
        let _serial = crate::cbe::CBE_TEST_LOCK.lock().expect("CBE test lock");
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let pes = crate::cbe::CbePes::open_located().expect("libcbe");
        let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("saddle");
        let mut saddle = vec![0.0; bytes.len() / 8];
        for (slot, chunk) in saddle.iter_mut().zip(bytes.chunks_exact(8)) {
            *slot = f64::from_le_bytes(chunk.try_into().expect("f64"));
        }
        let masses = crate::cbe::masses();
        let beta_cold = 1.0 / (KB_DEFAULT * 5.0);
        let width = beta_cold / 300.0;
        let shift = 0.25;
        let mut recorded = Record {
            inner: pes,
            queries: Vec::new(),
        };
        for temperature in [150.0_f64, 50.0, 5.0] {
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let gamma = beta / (PI * width);
            let profile =
                tanh_profile(gamma).unwrap_or_else(|err| panic!("{temperature} K profile: {err}"));
            let mut coeff = vec![0.0; profile.len() * saddle.len()];
            coeff[..saddle.len()].copy_from_slice(&saddle);
            for k in 1..profile.len() {
                coeff[k * saddle.len()] = shift * profile[k];
            }
            eprintln!("{temperature} K gamma {gamma:.3} cosines {}", profile.len());
            recorded.queries.clear();
            let kink_started = std::time::Instant::now();
            let kink = converged_prefactor_with_requirement(
                &coeff,
                profile.len(),
                beta,
                &masses,
                &mut recorded,
                crate::cbe::HILL_REMOVE,
                PrefactorQuery {
                    requirement: IndexRequirement::Measure,
                    limit: PrefactorLimit::default(),
                },
            )
            .unwrap_or_else(|err| panic!("{temperature} K kink: {err}"));
            let kink_wall = kink_started.elapsed().as_secs_f64();
            let kink_queries = std::mem::take(&mut recorded.queries);
            let direct_started = std::time::Instant::now();
            let direct = uniform_column_with_requirement(
                UniformRequest {
                    coeff: &coeff,
                    k_count: profile.len(),
                    beta,
                    masses: &masses,
                    n_remove: crate::cbe::HILL_REMOVE,
                    nodes: kink
                        .nodes
                        .checked_mul(2)
                        .expect("CBE reference grid overflow"),
                },
                &mut recorded,
                IndexRequirement::Measure,
            )
            .unwrap_or_else(|err| panic!("{temperature} K direct: {err}"));
            let direct_wall = direct_started.elapsed().as_secs_f64();
            let direct_queries = std::mem::take(&mut recorded.queries);
            let gap = (kink.log_det - direct.log_det).abs();
            let bar = kink.bar + direct.bar;
            eprintln!(
                "{temperature} K kink ln det {:.8e} direct {:.8e} gap {gap:.3e} bar {bar:.3e} kink_hvp {} = final {} + certificate {} direct_hvp {} kink_nodes {} direct_nodes {} kink_wall_s {kink_wall:.3} direct_wall_s {direct_wall:.3}",
                kink.log_det,
                direct.log_det,
                kink.products,
                kink.final_products,
                kink.certificate_products,
                direct.products,
                kink.nodes,
                direct.nodes
            );
            assert!(gap <= bar, "{temperature} K gap {gap} bar {bar}");
            assert!(
                !kink_queries.is_empty(),
                "{temperature} K production made no products"
            );
            assert!(
                !direct_queries.is_empty(),
                "{temperature} K reference made no products"
            );
            assert!(
                direct.nodes > kink.nodes,
                "{temperature} K reference did not refine the production grid"
            );
        }
    }

    /// The serial proton-well case that collapsed during column propagation.
    #[test]
    fn proton_well_shooting_matches_the_doubled_grid_oracle() {
        for temperature in [150.0_f64, 100.0, 50.0, 20.0, 5.0] {
            let beta = 1.0 / (KB_DEFAULT * temperature);
            if temperature <= 20.0 {
                match crate::doublewell::solved_coupled_orbit(beta) {
                    Err(SiError::Coupled(crate::error::CoupledRefusal::UnresolvedMorseIndex {
                        residual,
                        roundoff,
                        ..
                    })) => assert!(residual <= roundoff),
                    Err(error) => panic!("{temperature} K unexpected orbit refusal: {error}"),
                    Ok(_) => panic!("{temperature} K returned an unresolved-index orbit"),
                }
                continue;
            }
            let orbit = match crate::doublewell::solved_coupled_orbit(beta) {
                Ok(orbit) => orbit,
                Err(error) => panic!("{temperature} K proton-well orbit: {error}"),
            };
            assert_eq!(orbit.index, 1, "{temperature} K index {}", orbit.index);
            let mut pes = crate::doublewell::CoupledWell::new(1.0);
            let produced = match production_prefactor(
                &orbit.coeff,
                orbit.k_count,
                beta,
                &orbit.masses,
                &mut pes,
                1,
            ) {
                Ok(produced) => produced,
                Err(error) => panic!("{temperature} K stable-shooting prefactor: {error}"),
            };
            let reference_nodes = produced
                .nodes
                .checked_mul(2)
                .expect("proton-well reference grid overflow");
            let reference = match uniform_column(
                &orbit.coeff,
                orbit.k_count,
                beta,
                &orbit.masses,
                &mut pes,
                1,
                reference_nodes,
            ) {
                Ok(reference) => reference,
                Err(error) => panic!("{temperature} K refined reference: {error}"),
            };
            let gap = (produced.log_det - reference.log_det).abs();
            let bar = produced.bar + reference.bar;
            eprintln!(
                "{temperature} K proton-well shooting ln {:.9} reference {:.9} gap {gap:.3e} bar {bar:.3e} products {} nodes {}",
                produced.log_det,
                reference.log_det,
                produced.products,
                produced.nodes
            );
            assert!(gap <= bar, "{temperature} K gap {gap} bar {bar}");
        }
    }

    /// The host prefactor on a solved two-coordinate orbit, at physical
    /// periods, against a grid refined beyond the production certificate.
    #[test]
    fn host_prefactor_follows_the_mass_weighted_speed_down_to_five_kelvin() {
        for temperature in [150.0_f64, 50.0, 5.0] {
            let started = std::time::Instant::now();
            let beta = 1.0 / (KB_DEFAULT * temperature);
            if temperature == 5.0 {
                match crate::doublewell::solved_coupled_orbit(beta) {
                    Err(SiError::Coupled(crate::error::CoupledRefusal::UnresolvedMorseIndex {
                        residual,
                        roundoff,
                        ..
                    })) => assert!(residual <= roundoff),
                    Err(error) => panic!("{temperature} K unexpected orbit refusal: {error}"),
                    Ok(_) => panic!("{temperature} K returned an unresolved-index orbit"),
                }
                continue;
            }
            let orbit = match crate::doublewell::solved_coupled_orbit(beta) {
                Ok(orbit) => orbit,
                Err(err) => panic!("{temperature} K orbit: {err}"),
            };
            assert_eq!(orbit.index, 1, "{temperature} K index {}", orbit.index);
            let mut pes = crate::doublewell::CoupledWell::new(1.0);
            // The phase mode, the same removal count the host passes.
            let n_remove = 1usize;
            let produced = match production_prefactor(
                &orbit.coeff,
                orbit.k_count,
                beta,
                &orbit.masses,
                &mut pes,
                n_remove,
            ) {
                Ok(produced) => produced,
                Err(err) => panic!("{temperature} K mass-weighted speed was not certified: {err}"),
            };
            let dense_coarse = produced.nodes;
            let dense_fine = dense_coarse.checked_mul(2).expect("dense grid overflow");
            let coarse = uniform_column(
                &orbit.coeff,
                orbit.k_count,
                beta,
                &orbit.masses,
                &mut pes,
                n_remove,
                dense_coarse,
            )
            .expect("coarse uniform reference");
            let fine = uniform_column(
                &orbit.coeff,
                orbit.k_count,
                beta,
                &orbit.masses,
                &mut pes,
                n_remove,
                dense_fine,
            )
            .expect("fine uniform reference");
            let step = (fine.log_det - coarse.log_det).abs();
            let dense_bar = fine.bar + coarse.bar;
            let gap = (produced.log_det - fine.log_det).abs();
            let bar = produced.bar + dense_bar;
            let wall = started.elapsed().as_secs_f64();
            eprintln!(
                "{temperature} K host ln det {:.8e} bar {:.3e} products {} = final {} + certificate {} nodes {} coarse {:.8e} products {} fine {:.8e} products {} step {:.3e} direct_bar {:.3e} gap {:.3e} bar {:.3e} wall_s {wall:.3}",
                produced.log_det,
                produced.bar,
                produced.products,
                produced.final_products,
                produced.certificate_products,
                produced.nodes,
                coarse.log_det,
                coarse.products,
                fine.log_det,
                fine.products,
                step,
                dense_bar,
                gap,
                bar
            );
            assert!(
                step <= dense_bar,
                "{temperature} K dense step {step} bar {dense_bar}"
            );
            assert!(gap <= bar, "{temperature} K gap {gap} bar {bar}");
        }
    }

    #[test]
    fn optional_nodes_ceiling_matches_uncapped_and_refuses_when_too_low() {
        let beta = 1.0 / (KB_DEFAULT * 150.0);
        let orbit = match crate::doublewell::solved_coupled_orbit(beta) {
            Ok(orbit) => orbit,
            Err(error) => panic!("orbit: {error}"),
        };
        let mut pes = crate::doublewell::CoupledWell::new(1.0);
        let uncapped = match production_prefactor(
            &orbit.coeff,
            orbit.k_count,
            beta,
            &orbit.masses,
            &mut pes,
            1,
        ) {
            Ok(produced) => produced,
            Err(error) => panic!("uncapped prefactor: {error}"),
        };
        let mut pes = crate::doublewell::CoupledWell::new(1.0);
        let at_ceiling = match production_prefactor_with_limit(
            &orbit.coeff,
            orbit.k_count,
            beta,
            &orbit.masses,
            &mut pes,
            1,
            PrefactorLimit {
                nodes_ceiling: Some(uncapped.nodes),
                ..PrefactorLimit::default()
            },
        ) {
            Ok(produced) => produced,
            Err(error) => panic!("at-ceiling prefactor: {error}"),
        };
        assert_eq!(at_ceiling.log_det.to_bits(), uncapped.log_det.to_bits());
        assert_eq!(at_ceiling.nodes, uncapped.nodes);
        let low = uncapped.nodes / 2;
        let mut pes = crate::doublewell::CoupledWell::new(1.0);
        match production_prefactor_with_limit(
            &orbit.coeff,
            orbit.k_count,
            beta,
            &orbit.masses,
            &mut pes,
            1,
            PrefactorLimit {
                nodes_ceiling: Some(low),
                ..PrefactorLimit::default()
            },
        ) {
            Err(SiError::GridCeiling { requested, ceiling }) => {
                assert_eq!(ceiling, low);
                assert!(requested > low);
                assert_eq!(
                    SiError::grid_ceiling(requested, ceiling).to_string(),
                    format!("hill_grid_ceiling:requested={requested}:ceiling={ceiling}")
                );
            }
            other => panic!("expected GridCeiling, got {other:?}"),
        }
    }

    /// The coupled well and a third proton coordinate, whose curvature rises
    /// in a strip around the barrier top. The first grids step over the
    /// strip, so the determinant changes by more than its rounding until the
    /// nodes resolve it.
    struct StiffStrip {
        well: crate::doublewell::CoupledWell,
        curvature: f64,
        height: f64,
        width: f64,
    }

    impl Pes for StiffStrip {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: None,
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let mut product = self.well.directional(&x[..2], &v[..2])?;
            let across = x[0] / self.width;
            let strip = self.height * (-across * across).exp();
            let slope = -2.0 * across / self.width * strip;
            let bend = (4.0 * across * across - 2.0) / (self.width * self.width) * strip;
            product.value.push((self.curvature + strip) * v[2]);
            product.cubic[0] += slope * v[2] * v[2];
            product.cubic.push(2.0 * slope * v[0] * v[2]);
            product.quartic[0] += 3.0 * bend * v[0] * v[2] * v[2];
            product.quartic.push(3.0 * bend * v[0] * v[0] * v[2]);
            product.ops += 30;
            product.scale = product.scale.max(self.curvature + strip);
            Ok(product)
        }
    }

    #[test]
    fn a_tolerance_ends_the_refinement_and_is_charged() {
        let beta = 1.0 / (KB_DEFAULT * 150.0);
        let orbit = crate::doublewell::solved_coupled_orbit(beta).expect("orbit");
        let mut masses = orbit.masses.clone();
        masses.push(masses[0]);
        // The third coordinate rests at zero along the whole path.
        let coeff: Vec<f64> = orbit
            .coeff
            .chunks_exact(2)
            .flat_map(|mode| [mode[0], mode[1], 0.0])
            .collect();
        let surface = || StiffStrip {
            well: crate::doublewell::CoupledWell::new(1.0),
            curvature: 0.32,
            height: 5.12,
            width: 0.025,
        };
        let solve = |tolerance: Option<f64>| {
            production_prefactor_with_limit(
                &coeff,
                orbit.k_count,
                beta,
                &masses,
                &mut surface(),
                1,
                PrefactorLimit {
                    tolerance,
                    ..PrefactorLimit::default()
                },
            )
        };
        let full = solve(None).expect("full refinement");
        let short = solve(Some(0.1)).expect("refinement to the tolerance");
        assert!(
            short.nodes < full.nodes,
            "{} nodes against {}",
            short.nodes,
            full.nodes
        );
        let grid = |nodes: usize| {
            uniform_column(
                &coeff,
                orbit.k_count,
                beta,
                &masses,
                &mut surface(),
                1,
                nodes,
            )
            .expect("one grid")
        };
        let (coarse, fine) = (grid(short.nodes / 2), grid(short.nodes));
        let rounding = coarse.bar + fine.bar;
        let last = (fine.log_det - coarse.log_det).abs();
        assert!(last > rounding, "last change {last:.3e} in {rounding:.3e}");
        assert!(
            (short.bar - (rounding + last)).abs() <= 1.0e-12 * short.bar,
            "bar {:.6e} against {rounding:.6e} and {last:.6e}",
            short.bar
        );
        // Rounding alone does not reach the resolved determinant.
        let change = (short.log_det - full.log_det).abs();
        assert!(
            change > rounding + full.bar && change <= short.bar + full.bar,
            "change {change:.3e}, bars {:.3e} and {:.3e}, rounding {rounding:.3e}",
            short.bar,
            full.bar
        );
        for refused in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = solve(Some(refused)).expect_err("tolerance");
            assert_eq!(
                error.to_string(),
                "the ln kappa target must be finite and positive"
            );
        }
    }

    #[test]
    fn coupled_shooting_matches_cold_rate_and_sector_determinant() {
        for temperature in [150.0_f64, 100.0, 50.0] {
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let shooting = match crate::doublewell::coupled_rate_candidate(beta) {
                Ok(shooting) => shooting,
                Err(error) => panic!("{temperature} K shooting candidate: {error}"),
            };
            let masses = crate::doublewell::coupled_masses();
            let x_ts = [0.0, 0.0];
            let mut cold_pes = crate::doublewell::CoupledWell::new(1.0);
            let e_ts = cold_pes.evaluate(&x_ts, 1, masses.len(), 0).energy[0];
            let system = crate::cold::ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts,
                molecule: false,
                periodic: false,
            };
            let cold = crate::cold::cold_ln_kappa(&mut cold_pes, &system, beta)
                .unwrap_or_else(|error| panic!("{temperature} K cold: {error}"));
            let rate_gap = (shooting.log_kappa - cold.log_kappa).abs();
            let rate_bar = shooting.bar + cold.bar;
            assert!(
                rate_gap <= rate_bar,
                "{temperature} K shooting {} cold {} gap {rate_gap} bar {rate_bar}",
                shooting.log_kappa,
                cold.log_kappa
            );
            let determinant_gap = (shooting.log_det - cold.log_det).abs();
            let determinant_bar = shooting.bar + cold.bar;
            assert!(
                determinant_gap <= determinant_bar,
                "{temperature} K shooting determinant {} sector determinant {} gap {determinant_gap} bar {determinant_bar}",
                shooting.log_det,
                cold.log_det
            );
        }
    }
}

/// Surface that records every directional query. The CBE kink test reads them.
#[cfg(test)]
struct Record<P> {
    inner: P,
    queries: Vec<Vec<f64>>,
}

#[cfg(test)]
impl<P: Pes> Pes for Record<P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.inner.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.queries.push(x.to_vec());
        self.inner.directional(x, v)
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.inner.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.inner.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
        self.inner.rigid_symmetry(x, masses)
    }
}

#[derive(Clone, Copy)]
enum IndexRequirement {
    Exact(usize),
    #[cfg(test)]
    Measure,
}

/// Index requirement and node ceiling of one adaptive Hill prefactor.
#[derive(Clone, Copy)]
struct PrefactorQuery {
    requirement: IndexRequirement,
    limit: PrefactorLimit,
}

fn converged_prefactor<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
    limit: PrefactorLimit,
) -> Result<KinkPrefactor, SiError> {
    converged_prefactor_with_requirement(
        coeff,
        k_count,
        beta,
        masses,
        pes,
        n_remove,
        PrefactorQuery {
            requirement: IndexRequirement::Exact(1),
            limit,
        },
    )
}

fn converged_prefactor_with_requirement<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
    query: PrefactorQuery,
) -> Result<KinkPrefactor, SiError> {
    let PrefactorQuery { requirement, limit } = query;
    if limit
        .tolerance
        .is_some_and(|tolerance| !(tolerance.is_finite() && tolerance > 0.0))
    {
        return Err(SiError::value(
            "the ln kappa target must be finite and positive",
        ));
    }
    let settled = |change: f64, rounding: f64| {
        change <= rounding || limit.tolerance.is_some_and(|tolerance| change <= tolerance)
    };
    let highest = resolved_orbit_modes(coeff, k_count, beta, masses)? - 1;
    let nyquist = highest
        .checked_mul(2)
        .ok_or_else(|| SiError::runtime("uniform grid size overflowed"))?;
    let mut nodes = pow2_at_least(nyquist)?;
    refuse_if_exceeds_ceiling(nodes, limit)?;
    let mut current = evaluate_shooting_once(coeff, k_count, beta, masses, pes, n_remove, nodes)?;
    nodes = current.nodes;
    let mut previous: Option<(f64, f64)> = None;
    loop {
        let next_nodes = nodes
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("fluctuation node count overflowed"))?;
        refuse_if_exceeds_ceiling(next_nodes, limit)?;
        let next = evaluate_shooting_once(coeff, k_count, beta, masses, pes, n_remove, next_nodes)?;
        let diff = (next.log_det - current.log_det).abs();
        let bar = next.bar + current.bar;
        if !diff.is_finite() || !bar.is_finite() || !next.log_det.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("prefactor"),
            });
        }
        eprintln!(
            "prefactor nodes {} -> {} ln {:.8e} change {:.3e} bar {:.3e}",
            current.nodes, next.nodes, next.log_det, diff, bar
        );
        let products = current
            .products
            .checked_add(next.products)
            .ok_or_else(|| SiError::runtime("fluctuation product count wrapped"))?;
        if let Some((before, before_bar)) = previous {
            if settled(before, before_bar) && settled(diff, bar) {
                // Rounding does not explain a larger change, so the grid does.
                let bar = if diff <= bar { bar } else { bar + diff };
                let times: Vec<f64> = (0..next.nodes)
                    .map(|index| beta * index as f64 / next.nodes as f64)
                    .collect();
                let path = crate::spectral::cosine_path(coeff, k_count, masses.len(), beta, &times);
                let (maslov, certificate_hessian) = match requirement {
                    IndexRequirement::Exact(expected) => {
                        let (morse, det) = crate::morse_index::morse_certificate(
                            coeff, k_count, beta, &times, &path, masses, pes, n_remove, None,
                        )?;
                        if morse.negative != expected {
                            return Err(SiError::index(expected, morse.negative));
                        }
                        (morse.maslov, det.products)
                    }
                    #[cfg(test)]
                    IndexRequirement::Measure => {
                        let (samples, width, _) = crate::shooting::fluctuation_samples_and_det(
                            coeff, k_count, beta, &times, &path, masses, pes, n_remove, None,
                        )?;
                        let maslov = crate::shooting::sturm_oscillations(&samples, width, beta)
                            .map_err(crate::shooting::ConjugateError::into_si)?
                            .maslov;
                        (maslov, 0)
                    }
                };
                let products = products
                    .checked_add(certificate_hessian)
                    .ok_or_else(|| SiError::runtime("fluctuation product count wrapped"))?;
                let certificate_products = products
                    .checked_sub(next.products)
                    .ok_or_else(|| SiError::runtime("fluctuation product count wrapped"))?;
                return Ok(KinkPrefactor {
                    log_det: next.log_det,
                    bar,
                    products,
                    final_products: next.products,
                    certificate_products,
                    nodes: next.nodes,
                    maslov,
                });
            }
        }
        let spacing = beta / next.nodes as f64;
        if !(spacing > beta * f64::EPSILON) {
            return Err(SiError::runtime(
                "the fluctuation grid is finer than the period rounding and the determinant has not settled",
            ));
        }
        previous = Some((diff, bar));
        nodes = next.nodes;
        current = next;
        current.products = products;
    }
}

fn pow2_at_least(n: usize) -> Result<usize, SiError> {
    let mut p = 1usize;
    while p < n {
        p = p
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("uniform grid size overflowed"))?;
    }
    Ok(p)
}

/// A full Hill prefactor with its doubled-grid convergence accounting.
#[derive(Debug, Clone)]
pub struct ProductionPrefactor {
    pub log_det: f64,
    pub bar: f64,
    pub products: u64,
    pub final_products: u64,
    pub certificate_products: u64,
    pub nodes: usize,
    pub maslov: usize,
}

/// One uniform-grid Matsubara evaluation, with its rounding bar.
#[derive(Debug, Clone)]
pub struct UniformColumn {
    pub log_det: f64,
    pub bar: f64,
    pub products: u64,
    pub nodes: usize,
}

struct UniformRequest<'a> {
    coeff: &'a [f64],
    k_count: usize,
    beta: f64,
    masses: &'a [f64],
    n_remove: usize,
    nodes: usize,
}

/// Primed log-determinant on exactly `nodes` uniform times.
pub fn uniform_column<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
    nodes: usize,
) -> Result<UniformColumn, SiError> {
    uniform_column_with_requirement(
        UniformRequest {
            coeff,
            k_count,
            beta,
            masses,
            n_remove,
            nodes,
        },
        pes,
        IndexRequirement::Exact(1),
    )
}

fn uniform_column_with_requirement<P: Pes>(
    request: UniformRequest<'_>,
    pes: &mut P,
    requirement: IndexRequirement,
) -> Result<UniformColumn, SiError> {
    let UniformRequest {
        coeff,
        k_count,
        beta,
        masses,
        n_remove,
        nodes,
    } = request;
    if k_count < 2 || masses.is_empty() || coeff.len() != k_count * masses.len() {
        return Err(SiError::value("uniform fluctuation grid"));
    }
    let evaluated = evaluate_shooting_once(coeff, k_count, beta, masses, pes, n_remove, nodes)?;
    let times: Vec<f64> = (0..evaluated.nodes)
        .map(|index| beta * index as f64 / evaluated.nodes as f64)
        .collect();
    let path = crate::spectral::cosine_path(coeff, k_count, masses.len(), beta, &times);
    let mut products = evaluated.products;
    match requirement {
        IndexRequirement::Exact(expected) => {
            let (morse, det) = crate::morse_index::morse_certificate(
                coeff, k_count, beta, &times, &path, masses, pes, n_remove, None,
            )?;
            if morse.negative != expected {
                return Err(SiError::index(expected, morse.negative));
            }
            products = products
                .checked_add(det.products)
                .ok_or_else(|| SiError::runtime("fluctuation product count wrapped"))?;
        }
        #[cfg(test)]
        IndexRequirement::Measure => {}
    }
    Ok(UniformColumn {
        log_det: evaluated.log_det,
        bar: evaluated.bar,
        products,
        nodes: evaluated.nodes,
    })
}

/// Optional limits on adaptive Hill prefactor grid refinement.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefactorLimit {
    /// Maximum uniform Hill nodes while the shooting grid refines. `None`
    /// leaves the adaptive path uncapped and matches [`PrefactorLimit::default`].
    pub nodes_ceiling: Option<usize>,
    /// Change of the log-determinant from one grid to the next that ends the
    /// refinement when two changes in a row stay within it. The last change
    /// then joins the bar. `None` refines until the changes lie inside the
    /// rounding bars.
    pub tolerance: Option<f64>,
}

fn refuse_if_exceeds_ceiling(requested: usize, limit: PrefactorLimit) -> Result<(), SiError> {
    if let Some(ceiling) = limit.nodes_ceiling {
        if requested > ceiling {
            return Err(SiError::grid_ceiling(requested, ceiling));
        }
    }
    Ok(())
}

/// Stable multiple-shooting prefactor on an adaptively refined uniform grid.
pub fn production_prefactor<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
) -> Result<ProductionPrefactor, SiError> {
    production_prefactor_with_limit(
        coeff,
        k_count,
        beta,
        masses,
        pes,
        n_remove,
        PrefactorLimit::default(),
    )
}

/// [`production_prefactor`] with the limits of its grid refinement.
pub fn production_prefactor_with_limit<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
    limit: PrefactorLimit,
) -> Result<ProductionPrefactor, SiError> {
    let kink = kink_prefactor_with_limit(coeff, k_count, beta, masses, pes, n_remove, limit)?;
    Ok(ProductionPrefactor {
        log_det: kink.log_det,
        bar: kink.bar,
        products: kink.products,
        final_products: kink.final_products,
        certificate_products: kink.certificate_products,
        nodes: kink.nodes,
        maslov: kink.maslov,
    })
}

/// Primed log-determinant from stable cyclic shooting on a uniform grid.
pub fn kink_prefactor<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
) -> Result<KinkPrefactor, SiError> {
    kink_prefactor_with_limit(
        coeff,
        k_count,
        beta,
        masses,
        pes,
        n_remove,
        PrefactorLimit::default(),
    )
}

/// [`kink_prefactor`] with an optional uniform-grid node ceiling.
pub fn kink_prefactor_with_limit<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
    limit: PrefactorLimit,
) -> Result<KinkPrefactor, SiError> {
    converged_prefactor(coeff, k_count, beta, masses, pes, n_remove, limit)
}
/// Primed log-determinant on a uniform grid doubled to the same bar.
pub fn direct_prefactor<P: Pes>(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut P,
    n_remove: usize,
) -> Result<KinkPrefactor, SiError> {
    converged_prefactor(
        coeff,
        k_count,
        beta,
        masses,
        pes,
        n_remove,
        PrefactorLimit::default(),
    )
}
