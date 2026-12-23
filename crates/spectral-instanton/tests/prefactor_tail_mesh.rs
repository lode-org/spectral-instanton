//! Measurements and verification of the generic prefactor mesh-convergence
//! certificate and improved tail treatments on:
//! 1. Proton (`CoupledWell`). The only independent pure-`mpmath` Gel'fand–Yaglom
//!    referees are 20 K (`14647.750782643439461`) and 10 K
//!    (`30268.254155744762329`). 50 K (`5274.948415490536`) and 5 K
//!    (`61508.567754766846`) are code-owned regression pins, the same f64
//!    values the cold proton ladder records.
//! 2. H + CH4 (`CbePes`, 18 DoF) against code-owned bead and CBE regression
//!    pins. The certificate bar and the pin bar are summed. These pins are
//!    not referees.

use std::path::PathBuf;

use spectral_instanton::{
    action_tolerance, cbe_masses, certify_gy_clustered_prefactor, certify_prefactor_sequence,
    cosine_orbit_kink_center, cosine_path, coupled_masses, derive_gy_mesh_schedule,
    derive_hill_mesh_schedule, eckart_basis, estimate_orbit_omega_max, evaluate_hill_rung,
    find_instanton, gy_clustered_sector_prefactor, imaginary_mode, kinetic_integrals, log_abs_det3,
    log_two_sinh, logdet_tolerance, ExternalMotion, pre_codata_kelvin, solve_coupled_orbit_only,
    thermal_phase, ts_terms, CallCounter, CbePes, ChirpMap, CosineSectorContext, CoupledWell,
    ExtrapolationErrorKind, GaussJacobiMeshKind, HillOrbit, HillTailMode, MorseCountBounds, Pes,
    Phase, PrefactorCertPolicy, PrefactorRefusal, SiError, HILL_REMOVE, KB_DEFAULT,
    LN_KAPPA_CERTIFICATION_BAR,
};

fn cbe_saddle() -> (CbePes, Vec<f64>, f64) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open_located().expect("libcbe");
    let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("cbe saddle");
    let x_ts: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("8 bytes")))
        .collect();
    let e_ts = *pes
        .evaluate(&x_ts, 1, x_ts.len(), 0)
        .energy
        .first()
        .expect("saddle energy");
    (pes, x_ts, e_ts)
}

fn cbe_rotational_piece(
    path: &[f64],
    nq: usize,
    masses: &[f64],
    x_ts: &[f64],
) -> Result<f64, SiError> {
    let d = masses.len();
    let n_atom = d / 3;
    let m_atom: Vec<f64> = (0..n_atom).map(|a| masses[a * 3]).collect();
    let mut i_avg = [0.0; 9];
    for frame in 0..nq {
        let pos = &path[frame * d..(frame + 1) * d];
        let total: f64 = m_atom.iter().sum();
        let mut com = [0.0; 3];
        for a in 0..n_atom {
            for c in 0..3 {
                com[c] += m_atom[a] * pos[3 * a + c] / total;
            }
        }
        for a in 0..n_atom {
            let r = [
                pos[3 * a] - com[0],
                pos[3 * a + 1] - com[1],
                pos[3 * a + 2] - com[2],
            ];
            let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            for p in 0..3 {
                for q in 0..3 {
                    let delta = if p == q { r2 } else { 0.0 };
                    i_avg[p * 3 + q] += m_atom[a] * (delta - r[p] * r[q]);
                }
            }
        }
    }
    for slot in &mut i_avg {
        *slot /= nq as f64;
    }
    let log_det = log_abs_det3(&i_avg)?;
    let (_, log_i_ts, _) = eckart_basis(x_ts, masses)?;
    Ok(0.5 * (log_det - log_i_ts))
}

#[test]
fn proton_50k_hill_tail_modes_and_coarse_mesh_refusal() {
    let temperature = 50.0;
    // Code-owned proton value (same f64 as the cold ladder). Not a referee.
    let code_owned_50k = 5_274.948_415_490_536_f64;
    let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
    let solved = solve_coupled_orbit_only(beta).expect("proton 50 K orbit");
    let masses = coupled_masses();
    let d = masses.len();
    let mut pes = CoupledWell::new(1.0);
    let (_, b_int) = kinetic_integrals(&solved.orbit.coeff, solved.orbit.k_count, d, beta, &masses);
    let phase = thermal_phase(b_int).expect("phase");
    let h_ts = pes
        .evaluate(&[0.0, 0.0], 1, d, 2)
        .hessian
        .expect("coupled saddle Hessian");
    let omega_ts = (h_ts[3] / masses[0]).sqrt();
    let log_2sinh = log_two_sinh(0.5 * beta * omega_ts).expect("log_2sinh");
    let common = phase + log_2sinh - solved.action;
    let tau_star =
        cosine_orbit_kink_center(&solved.orbit.coeff, solved.orbit.k_count, beta, &masses)
            .expect("tau_star");
    let orbit = HillOrbit {
        coeff: &solved.orbit.coeff,
        k_count: solved.orbit.k_count,
        masses: &masses,
        beta,
        n_remove: 1,
    };

    // Coarse StandardMean nodes. The bordered determinant refuses with
    // `SiError::Index { expected: 1, found: 0, flow: None, projected_hvps: None, flow_hvps: None }`
    // when the negative mode is absent, before a rung exists for
    // `certify_prefactor_sequence`.
    // That typed refusal is the result. A ladder that does come back must
    // still be refused for a lost mode or an excessive tail fraction.
    let strict_policy = PrefactorCertPolicy::hill(LN_KAPPA_CERTIFICATION_BAR, Some(1));
    let mut coarse_rungs = Vec::new();
    let mut coarse_index_refusal = false;
    for nq in [256usize, 512, 1024] {
        match evaluate_hill_rung(
            &orbit,
            nq,
            nq / 8,
            tau_star,
            HillTailMode::StandardMean,
            &mut pes,
        ) {
            Ok(rung) => {
                eprintln!(
                    "PROTON_50K_HILL_STD nq={} modes={} raw={:.12} ln_kappa={:.12} gap={:.3e} tail_shift={:.6e} rem={:.3e} neg={:?} hvps={}",
                    rung.nodes,
                    rung.nodes / 8,
                    rung.value,
                    rung.value + common,
                    (rung.value + common - code_owned_50k).abs(),
                    rung.tail_shift,
                    rung.tail_remainder_estimate,
                    rung.negative_modes,
                    rung.hvps
                );
                coarse_rungs.push(rung);
            }
            Err(SiError::Index {
                expected: 1,
                found: 0,
                flow: None,
                projected_hvps: None,
                flow_hvps: None,
            }) => {
                coarse_index_refusal = true;
                eprintln!(
                    "PROTON_50K_HILL_STD nq={nq} refused Index {{ expected: 1, found: 0, flow: None, projected_hvps: None, flow_hvps: None }}"
                );
            }
            Err(err) => panic!("coarse {nq}-node Hill rung returned {err:?}"),
        }
    }
    if coarse_rungs.len() >= 3 {
        let coarse_refusal = certify_prefactor_sequence(&coarse_rungs, &strict_policy);
        assert!(
            matches!(
                coarse_refusal,
                Err(SiError::Prefactor(
                    PrefactorRefusal::LostNegativeMode { .. }
                        | PrefactorRefusal::ExcessiveTailFraction { .. }
                ))
            ),
            "coarse 50 K Hill sequence must be refused, got {coarse_refusal:?}"
        );
        let no_neg_policy = PrefactorCertPolicy::hill(LN_KAPPA_CERTIFICATION_BAR, None);
        let tail_refusal = certify_prefactor_sequence(&coarse_rungs, &no_neg_policy);
        eprintln!("PROTON_50K_COARSE_REFUSAL_NO_NEG={tail_refusal:?}");
        assert!(
            matches!(
                tail_refusal,
                Err(SiError::Prefactor(
                    PrefactorRefusal::ExcessiveTailFraction { .. }
                ))
            ),
            "coarse 50 K Hill sequence must fail derived tail fraction, got {tail_refusal:?}"
        );
    } else {
        assert!(
            coarse_index_refusal,
            "coarse 50 K Hill ladder neither built three rungs nor refused the missing negative mode"
        );
    }

    // 2. Compare all 4 Hill tail treatments at the same mesh ladder (1024, 2048, 4096).
    let (omega_max, _) = estimate_orbit_omega_max(
        &solved.orbit.coeff,
        solved.orbit.k_count,
        beta,
        &masses,
        tau_star,
        &mut pes,
    )
    .expect("omega_max");
    let sched = derive_hill_mesh_schedule(
        &solved.orbit.coeff,
        solved.orbit.k_count,
        beta,
        &masses,
        omega_max,
        action_tolerance(),
        3,
    )
    .expect("hill schedule");
    eprintln!(
        "PROTON_50K_HILL_SCHEDULE base={} rungs={:?} bw={} omega_max={:.6e} matsubara_scale={}",
        sched.base_nodes,
        sched.rungs,
        sched.orbit_bandwidth,
        sched.omega_max,
        sched.matsubara_scale
    );

    for (label, mode) in [
        ("StandardMean", HillTailMode::StandardMean),
        ("TurningPointHarmonic", HillTailMode::TurningPointHarmonic),
        (
            "LocalHarmonicAsymptotic",
            HillTailMode::LocalHarmonicAsymptotic,
        ),
        (
            "GaussJacobiClusteredTurningPoint",
            HillTailMode::GaussJacobiClusteredTurningPoint,
        ),
    ] {
        let mut rungs = Vec::new();
        let mut index_refusal = false;
        for nq in [1024usize, 2048, 4096] {
            match evaluate_hill_rung(&orbit, nq, nq / 8, tau_star, mode, &mut pes) {
                Ok(rung) => {
                    eprintln!(
                        "PROTON_50K_COMPARE mode={label} nq={} raw={:.12} ln_kappa={:.12} gap={:.3e} tail_shift={:.6e} rem={:.3e} neg={:?} hvps={}",
                        rung.nodes,
                        rung.value,
                        rung.value + common,
                        (rung.value + common - code_owned_50k).abs(),
                        rung.tail_shift,
                        rung.tail_remainder_estimate,
                        rung.negative_modes,
                        rung.hvps
                    );
                    rungs.push(rung);
                }
                Err(SiError::Index {
                    expected: 1,
                    found: 0,
                    flow: None,
                    projected_hvps: None,
                    flow_hvps: None,
                }) => {
                    index_refusal = true;
                    eprintln!(
                        "PROTON_50K_COMPARE mode={label} nq={nq} refused Index {{ expected: 1, found: 0, flow: None, projected_hvps: None, flow_hvps: None }}"
                    );
                    break;
                }
                Err(err) => panic!("proton 50 K {label} rung nq={nq} returned {err:?}"),
            }
        }
        if rungs.len() == 3 {
            let cert_res = certify_prefactor_sequence(&rungs, &strict_policy);
            eprintln!("PROTON_50K_CERT mode={label} result={cert_res:?}");
            match (label, cert_res) {
                (
                    "StandardMean" | "TurningPointHarmonic" | "GaussJacobiClusteredTurningPoint",
                    Err(SiError::Prefactor(PrefactorRefusal::ExcessiveTailFraction {
                        rung: 2,
                        nodes: 4096,
                        ..
                    })),
                ) => {}
                (
                    "LocalHarmonicAsymptotic",
                    Err(SiError::Prefactor(PrefactorRefusal::PreasymptoticOrder {
                        previous_order: None,
                        current_order: Some(order),
                        theoretical_order,
                        previous_tolerance: None,
                        current_tolerance: Some(current_tolerance),
                    })),
                ) => {
                    assert_eq!(theoretical_order, strict_policy.theoretical_order);
                    assert!(current_tolerance.is_finite());
                    assert!(
                        (order - theoretical_order).abs() > current_tolerance,
                        "proton 50 K {label} order {order} inside tolerance {current_tolerance}"
                    );
                }
                (label, Ok(certificate)) => {
                    let gap = (certificate.extrapolated_value + common - code_owned_50k).abs();
                    panic!(
                        "proton 50 K {label} returned Ok with gap {gap:.3e} and bar {:.3e}",
                        certificate.error_bar
                    );
                }
                (label, other) => {
                    panic!("proton 50 K {label} fine ladder returned {other:?}")
                }
            }
        } else {
            assert!(
                index_refusal,
                "proton 50 K {label} ladder was short without an index refusal"
            );
        }
    }
}

#[test]
fn proton_clustered_gy_matches_referees_and_code_owned_pins() {
    // `referee` is true only for the independent pure-mpmath Gel'fand–Yaglom
    // values. 50 K and 5 K repeat the cold proton ladder and are regression pins.
    let cases = [
        (50.0_f64, 5_274.948_415_490_536_f64, false),
        (20.0_f64, 14_647.750_782_643_44_f64, true),
        (10.0_f64, 30_268.254_155_744_762_f64, true),
        (5.0_f64, 61_508.567_754_766_846_f64, false),
    ];
    let masses = coupled_masses();
    let d = masses.len();
    let policy = PrefactorCertPolicy::gelfand_yaglom_fourth_order(LN_KAPPA_CERTIFICATION_BAR);

    for (temperature, pin, referee) in cases {
        let beta = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
        let solved = solve_coupled_orbit_only(beta).expect("proton orbit");
        let mut pes = CoupledWell::new(1.0);
        let (_, b_int) =
            kinetic_integrals(&solved.orbit.coeff, solved.orbit.k_count, d, beta, &masses);
        let phase = thermal_phase(b_int).expect("phase");
        let h_ts = pes
            .evaluate(&[0.0, 0.0], 1, d, 2)
            .hessian
            .expect("coupled saddle Hessian");
        let omega_ts = (h_ts[3] / masses[0]).sqrt();
        let log_2sinh = log_two_sinh(0.5 * beta * omega_ts).expect("log_2sinh");
        let common = phase + log_2sinh - solved.action;

        let ctx = CosineSectorContext::from_cosine_orbit(
            &solved.orbit.coeff,
            solved.orbit.k_count,
            beta,
            &masses,
            false,
        )
        .expect("sector context");
        let (omega_max, _) = estimate_orbit_omega_max(
            &solved.orbit.coeff,
            solved.orbit.k_count,
            beta,
            &masses,
            ctx.tau_star,
            &mut pes,
        )
        .expect("omega_max");
        let problem = ctx.as_problem(&solved.orbit.coeff, solved.orbit.k_count, omega_max);
        let bw = spectral_instanton::orbit_kinetic_bandwidth(
            &solved.orbit.coeff,
            solved.orbit.k_count,
            beta,
            &masses,
            action_tolerance(),
        )
        .expect("orbit bandwidth");
        let theta_star = 2.0 * std::f64::consts::PI * ctx.tau_star / beta;
        let sigma = std::f64::consts::PI / bw as f64;
        let chirp_map = ChirpMap::new(theta_star, sigma).expect("chirp map");

        let proton_orbit = HillOrbit {
            coeff: &solved.orbit.coeff,
            k_count: solved.orbit.k_count,
            masses: &masses,
            beta,
            n_remove: 1,
        };
        let morse_bounds = MorseCountBounds {
            certified_negative: solved.orbit.index as usize,
            unresolved: 0,
        };
        if temperature == 50.0 {
            let preasymptotic = certify_gy_clustered_prefactor(
                &problem,
                &mut pes,
                &[8, 16, 32],
                GaussJacobiMeshKind::ChirpClustered(chirp_map),
                morse_bounds,
                &policy,
            );
            eprintln!("PROTON_GY_PREASYMPTOTIC T=50K result={preasymptotic:?}");
            assert!(matches!(
                preasymptotic,
                Err(SiError::Prefactor(PrefactorRefusal::InsufficientMeshes {
                    found: 3,
                    required: 4,
                }))
            ));
        }
        for (mesh_label, mesh_kind) in [
            (
                "TurningPointJacobi",
                GaussJacobiMeshKind::TurningPointJacobi,
            ),
            (
                "ChirpClustered",
                GaussJacobiMeshKind::ChirpClustered(chirp_map),
            ),
            ("UniformHalfPeriod", GaussJacobiMeshKind::UniformHalfPeriod),
        ] {
            let sched =
                derive_gy_mesh_schedule(&proton_orbit, omega_max, action_tolerance(), mesh_kind, 4)
                    .expect("gy schedule");
            let cert = certify_gy_clustered_prefactor(
                &problem,
                &mut pes,
                &sched.rungs,
                mesh_kind,
                morse_bounds,
                &policy,
            );
            match &cert {
                Ok(c) => {
                    let ln_kappa_extrap = c.extrapolated_value + common;
                    let ln_kappa_finest = c.finest_value + common;
                    let gap_extrap = (ln_kappa_extrap - pin).abs();
                    let gap_finest = (ln_kappa_finest - pin).abs();
                    let role = if referee { "referee" } else { "code-owned" };
                    eprintln!(
                        "PROTON_GY T={temperature}K mesh={mesh_label} schedule={:?} extrap_ln_kappa={ln_kappa_extrap:.15} finest_ln_kappa={ln_kappa_finest:.15} {role}={pin:.15} gap_extrap={gap_extrap:.3e} gap_finest={gap_finest:.3e} bar={:.3e} obs_p={:?} hvps={}",
                        sched.rungs,
                        c.error_bar,
                        c.observed_order,
                        c.total_hvps
                    );
                    assert_eq!(c.error_kind, ExtrapolationErrorKind::ConvergenceEstimate);
                    assert!(
                        gap_extrap <= c.error_bar,
                        "proton {temperature} K {mesh_label} {role} gap {gap_extrap:.3e} exceeded the certificate bar {:.3e}",
                        c.error_bar
                    );
                }
                Err(err) => {
                    // Inspect individual rungs for diagnostic clarity if refused.
                    for &p in &sched.rungs {
                        let r = gy_clustered_sector_prefactor(&problem, &mut pes, p, mesh_kind)
                            .expect("gy rung");
                        eprintln!(
                            "PROTON_GY_RUNG T={temperature}K mesh={mesh_label} panels={p} ln_kappa={:.15} gap={:.3e} log_kink={:.6} hvps={}",
                            r.raw + common,
                            (r.raw + common - pin).abs(),
                            r.log_kink_wronskian,
                            r.hvps
                        );
                    }
                    panic!("proton {temperature} K {mesh_label} refused: {err}");
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum CbeHillExpect {
    /// Each mesh rung refuses this turning-point eigenvalue.
    NegativeTurning(f64),
    /// The 256-node rung exceeds the tail-fraction limit.
    ExcessiveTail,
    /// The three-rung ladder observes this order against theoretical order 2.
    Preasymptotic(f64),
}

fn cbe_hill_expect(temperature: f64, label: &str) -> CbeHillExpect {
    let turning = if temperature == 300.0 {
        -5.968_179_414_900_925e-6
    } else if temperature == 150.0 {
        -9.662_254_816_291_214e-7
    } else if temperature == 100.0 {
        -9.217_169_385_171_114e-7
    } else {
        panic!("no H+CH4 Hill expectation at {temperature} K");
    };
    let order = if temperature == 300.0 {
        4.769_397_670_734_923
    } else if temperature == 150.0 {
        3.571_918_956_303_135
    } else if temperature == 100.0 {
        8.563_389_006_729_809
    } else {
        panic!("no H+CH4 Hill expectation at {temperature} K");
    };
    match label {
        "TurningPointHarmonic" | "GaussJacobiClusteredTurningPoint" => {
            CbeHillExpect::NegativeTurning(turning)
        }
        "StandardMean" => CbeHillExpect::ExcessiveTail,
        "LocalHarmonicAsymptotic" => CbeHillExpect::Preasymptotic(order),
        _ => panic!("no H+CH4 Hill expectation for {label}"),
    }
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn cbe_hch4_300k_150k_100k_hill_and_clustered_gy_measurements() {
    let (mut pes, x_ts, e_ts) = cbe_saddle();
    let masses = cbe_masses();
    let d = masses.len();
    // Code-owned bead and CBE regression pins, not independent referees.
    // 300 K is the repository bead 2.27340607912810677, stored as its nearest
    // f64. The literal 2.273405554780679 sat 5.24e-7 below that bead; the mesh
    // tracks the bead, so the pin is the bead and the pin bar is the 1e-7
    // ln κ target rather than 8.4e-7.
    // 150 K is 11.45022621209. Truncating it to 11.4502261 drops 1.12e-7,
    // which is wider than this 1e-7 pin, so the pin stores the full code-owned
    // value instead of widening the bar.
    // 100 K is the unchirped cold value 28.543903951198.
    let cases = [
        (300.0_f64, 2.273_406_079_128_106_8_f64, 1.0e-7_f64),
        (150.0_f64, 11.450_226_212_09_f64, 1.0e-7_f64),
        (100.0_f64, 28.543_903_951_198_f64, 1.0e-7_f64),
    ];
    let gy_policy = PrefactorCertPolicy::gelfand_yaglom_fourth_order(LN_KAPPA_CERTIFICATION_BAR);
    let hill_policy = PrefactorCertPolicy::hill(LN_KAPPA_CERTIFICATION_BAR, Some(1));

    for (temperature, pin, pin_bar) in cases {
        let t_pre = pre_codata_kelvin(temperature);
        let beta = 1.0 / (KB_DEFAULT * t_pre);
        let mut counter = CallCounter::default();
        pes.set_phase(Phase::Saddle);
        let mut h_ts = vec![0.0; d * d];
        let mut basis = vec![0.0; d];
        for col in 0..d {
            basis[col] = 1.0;
            let prod = pes.directional(&x_ts, &basis).expect("CBE saddle HVP");
            basis[col] = 0.0;
            for row in 0..d {
                h_ts[row * d + col] = prod.value[row];
            }
        }
        for row in 0..d {
            for col in (row + 1)..d {
                let mean = 0.5 * (h_ts[row * d + col] + h_ts[col * d + row]);
                h_ts[row * d + col] = mean;
                h_ts[col * d + row] = mean;
            }
        }
        let (mode, _) = imaginary_mode(&h_ts, &masses).expect("imaginary mode");
        let curv = pes.directional(&x_ts, &mode).expect("CBE rayleigh HVP");
        let rayleigh: f64 = mode.iter().zip(&curv.value).map(|(a, b)| a * b).sum();
        let motion = ExternalMotion::Molecule { linear: false };
        let ts = ts_terms(&x_ts, &h_ts, &masses, beta, motion).expect("ts terms");
        let inst = find_instanton(
            &x_ts,
            e_ts,
            rayleigh,
            &mode,
            &masses,
            motion,
            beta,
            &mut pes,
            &mut counter,
            action_tolerance(),
        )
        .expect("CBE instanton");

        let nq_act = inst.k_count * 4;
        let tau_act: Vec<f64> = (0..nq_act)
            .map(|i| i as f64 * beta / nq_act as f64)
            .collect();
        let path_act = cosine_path(&inst.coeff, inst.k_count, d, beta, &tau_act);
        let e_act = pes.evaluate(&path_act, nq_act, d, 0).energy;
        let pot_sum: f64 = e_act.iter().map(|e| e - e_ts).sum();
        let (kinetic, b_int) = kinetic_integrals(&inst.coeff, inst.k_count, d, beta, &masses);
        let action = pot_sum * (beta / nq_act as f64) + kinetic;
        let phase = thermal_phase(b_int).expect("phase");
        let log_rot =
            cbe_rotational_piece(&path_act, nq_act, &masses, &x_ts).expect("rotational piece");
        let common = phase + log_rot + ts.log_2sinh - action;

        pes.set_phase(Phase::Hill);
        let ctx =
            CosineSectorContext::from_cosine_orbit(&inst.coeff, inst.k_count, beta, &masses, true)
                .expect("CBE sector context");
        let (omega_max, _) = estimate_orbit_omega_max(
            &inst.coeff,
            inst.k_count,
            beta,
            &masses,
            ctx.tau_star,
            &mut pes,
        )
        .expect("CBE omega_max");

        // 1. Compare Hill tail modes on CBE at coarse & derived grids.
        let hill_orbit = HillOrbit {
            coeff: &inst.coeff,
            k_count: inst.k_count,
            masses: &masses,
            beta,
            n_remove: HILL_REMOVE,
        };
        let hill_sched = derive_hill_mesh_schedule(
            &inst.coeff,
            inst.k_count,
            beta,
            &masses,
            omega_max,
            action_tolerance(),
            3,
        )
        .expect("CBE hill schedule");
        eprintln!(
            "CBE_HILL_SCHEDULE T={temperature}K k={} base={} rungs={:?} bw={} omega_max={:.6e} matsubara_scale={}",
            inst.k_count,
            hill_sched.base_nodes,
            hill_sched.rungs,
            hill_sched.orbit_bandwidth,
            hill_sched.omega_max,
            hill_sched.matsubara_scale
        );
        // Compact 3-rung Hill comparison, capped at 256 nodes. Each tail has
        // one expected refusal: a turning-point eigenvalue on every mesh, the
        // tail fraction on StandardMean, or the three-rung order on
        // LocalHarmonicAsymptotic.
        let hill_nodes: Vec<usize> = [64usize, 128, 256].to_vec();
        for (label, mode) in [
            ("StandardMean", HillTailMode::StandardMean),
            ("TurningPointHarmonic", HillTailMode::TurningPointHarmonic),
            (
                "LocalHarmonicAsymptotic",
                HillTailMode::LocalHarmonicAsymptotic,
            ),
            (
                "GaussJacobiClusteredTurningPoint",
                HillTailMode::GaussJacobiClusteredTurningPoint,
            ),
        ] {
            let expect = cbe_hill_expect(temperature, label);
            let mut rungs = Vec::new();
            let mut negative_rungs = 0usize;
            for &nq in &hill_nodes {
                match (
                    expect,
                    evaluate_hill_rung(&hill_orbit, nq, nq / 8, ctx.tau_star, mode, &mut pes),
                ) {
                    (
                        CbeHillExpect::NegativeTurning(expected),
                        Err(SiError::Prefactor(PrefactorRefusal::NegativeTurningCurvature {
                            eigenvalue,
                        })),
                    ) => {
                        assert!(
                            (eigenvalue - expected).abs() < 1.0e-15,
                            "CBE Hill {temperature} K {label} nq={nq} eigenvalue {eigenvalue:.16e}"
                        );
                        negative_rungs += 1;
                        eprintln!(
                            "CBE_HILL T={temperature}K mode={label} nq={nq} NegativeTurningCurvature eigenvalue={eigenvalue:.16e}"
                        );
                    }
                    (CbeHillExpect::ExcessiveTail | CbeHillExpect::Preasymptotic(_), Ok(rung)) => {
                        eprintln!(
                            "CBE_HILL T={temperature}K mode={label} nq={} modes={} raw={:.12} ln_kappa={:.12} gap={:.3e} tail_shift={:.6e} rem={:.3e} neg={:?} hvps={}",
                            rung.nodes,
                            rung.nodes / 8,
                            rung.value,
                            rung.value + common,
                            (rung.value + common - pin).abs(),
                            rung.tail_shift,
                            rung.tail_remainder_estimate,
                            rung.negative_modes,
                            rung.hvps
                        );
                        rungs.push(rung);
                    }
                    (_, other) => {
                        panic!("CBE Hill {temperature} K {label} nq={nq} returned {other:?}")
                    }
                }
            }
            match expect {
                CbeHillExpect::NegativeTurning(_) => {
                    assert_eq!(negative_rungs, hill_nodes.len());
                    assert!(rungs.is_empty());
                }
                CbeHillExpect::ExcessiveTail => {
                    assert_eq!(rungs.len(), hill_nodes.len());
                    match certify_prefactor_sequence(&rungs, &hill_policy) {
                        Err(SiError::Prefactor(PrefactorRefusal::ExcessiveTailFraction {
                            rung: 2,
                            nodes: 256,
                            tail_fraction,
                            max_fraction,
                            ..
                        })) => {
                            assert!(tail_fraction > max_fraction);
                            eprintln!(
                                "CBE_HILL_CERT T={temperature}K mode={label} ExcessiveTailFraction rung=2 nodes=256 tail_fraction={tail_fraction:.6e} max_fraction={max_fraction:.6e}"
                            );
                        }
                        other => panic!("CBE Hill {temperature} K {label} returned {other:?}"),
                    }
                }
                CbeHillExpect::Preasymptotic(expected_order) => {
                    assert_eq!(rungs.len(), hill_nodes.len());
                    match certify_prefactor_sequence(&rungs, &hill_policy) {
                        Err(SiError::Prefactor(PrefactorRefusal::PreasymptoticOrder {
                            previous_order: None,
                            current_order: Some(order),
                            theoretical_order,
                            previous_tolerance: None,
                            current_tolerance: Some(tolerance),
                        })) => {
                            assert_eq!(theoretical_order, 2.0);
                            // The band of the Hill core may leave out a tenth
                            // of `logdet_tolerance` in ln|det|. Half of that
                            // reaches a rung, two rungs form a gap, and the
                            // order is the base-2 logarithm of a ratio of gaps.
                            let gap = |i: usize| (rungs[i + 1].value - rungs[i].value).abs();
                            let resolution =
                                0.1 * logdet_tolerance() * (1.0 / gap(0) + 1.0 / gap(1))
                                    / std::f64::consts::LN_2;
                            assert!(
                                (order - expected_order).abs() < resolution,
                                "observed order {order} against {expected_order} +- {resolution:.1e}"
                            );
                            assert!((order - theoretical_order).abs() > tolerance);
                            eprintln!(
                                "CBE_HILL_CERT T={temperature}K mode={label} PreasymptoticOrder order={order:.12} tolerance={tolerance:.6e}"
                            );
                        }
                        other => panic!("CBE Hill {temperature} K {label} returned {other:?}"),
                    }
                }
            }
        }

        // 2. Certified Gauss-Jacobi clustered Gel'fand-Yaglom vs Uniform GY on CBE.
        let problem = ctx.as_problem(&inst.coeff, inst.k_count, omega_max);
        let morse_bounds = MorseCountBounds {
            certified_negative: inst.index as usize,
            unresolved: 0,
        };
        let cbe_bw = spectral_instanton::orbit_kinetic_bandwidth(
            &inst.coeff,
            inst.k_count,
            beta,
            &masses,
            action_tolerance(),
        )
        .expect("CBE orbit bandwidth");
        let cbe_theta_star = 2.0 * std::f64::consts::PI * ctx.tau_star / beta;
        let cbe_sigma = std::f64::consts::PI / cbe_bw as f64;
        let cbe_chirp = ChirpMap::new(cbe_theta_star, cbe_sigma).expect("CBE chirp map");
        let mut gy_certified = 0usize;
        for (mesh_label, mesh_kind) in [
            (
                "TurningPointJacobi",
                GaussJacobiMeshKind::TurningPointJacobi,
            ),
            (
                "ChirpClustered",
                GaussJacobiMeshKind::ChirpClustered(cbe_chirp),
            ),
            ("UniformHalfPeriod", GaussJacobiMeshKind::UniformHalfPeriod),
        ] {
            let sched =
                derive_gy_mesh_schedule(&hill_orbit, omega_max, action_tolerance(), mesh_kind, 4)
                    .expect("CBE GY schedule");
            let cert = certify_gy_clustered_prefactor(
                &problem,
                &mut pes,
                &sched.rungs,
                mesh_kind,
                morse_bounds,
                &gy_policy,
            );
            let cert = match cert {
                Ok(cert) => cert,
                Err(err @ SiError::Prefactor(PrefactorRefusal::PreasymptoticOrder { .. }))
                    if temperature == 150.0 && mesh_label == "TurningPointJacobi" =>
                {
                    eprintln!(
                        "CBE_GY_REFUSED T={temperature}K mesh={mesh_label} schedule={:?} result={err:?}",
                        sched.rungs
                    );
                    continue;
                }
                Err(err) => panic!("CBE GY {temperature} K {mesh_label} returned {err:?}"),
            };
            gy_certified += 1;
            let ln_kappa_extrap = cert.extrapolated_value + common;
            let ln_kappa_finest = cert.finest_value + common;
            let gap_extrap = (ln_kappa_extrap - pin).abs();
            let gap_finest = (ln_kappa_finest - pin).abs();
            eprintln!(
                "CBE_GY T={temperature}K mesh={mesh_label} schedule={:?} extrap_ln_kappa={ln_kappa_extrap:.15} finest_ln_kappa={ln_kappa_finest:.15} code-owned={pin:.15} gap_extrap={gap_extrap:.3e} gap_finest={gap_finest:.3e} bar={:.3e} obs_p={:?} hvps={}",
                sched.rungs,
                cert.error_bar,
                cert.observed_order,
                cert.total_hvps
            );
            let summed = cert.error_bar + pin_bar;
            assert!(
                gap_extrap <= summed,
                "CBE {temperature} K {mesh_label} gap {gap_extrap:.3e} exceeded summed bars {summed:.3e}"
            );
        }
        assert!(
            gy_certified > 0,
            "every H+CH4 GY ladder refused at {temperature} K"
        );
    }
}
