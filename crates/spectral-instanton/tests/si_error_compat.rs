//! `SiError` is `#[non_exhaustive]`: a crate outside this one names every
//! variant it knows and keeps a wildcard arm for the variants added later.
//! On an exhaustive enum that wildcard would be an unreachable pattern.
#![deny(unreachable_patterns)]

use spectral_instanton::{
    Acc1xRefusal, BudgetRefusal, CertifiedQuantity, CheckpointRefusal, DtnRefusal, KrylovRefusal,
    NumericRefusal, Pes, PreconditionerRefusal, PrefactorRefusal, RpiPcRefusal, SectorRefusal,
    ShapeContext, ShapeRefusal, SiError, SpdRefusal, Uncertified,
};

fn known(e: &SiError) -> &'static str {
    match e {
        SiError::Value { .. }
        | SiError::Runtime { .. }
        | SiError::Continuation { .. }
        | SiError::Coarse { .. }
        | SiError::Spectral { .. }
        | SiError::SpectralExclusion { .. }
        | SiError::OutsidePredictionSupport { .. }
        | SiError::Resumed { .. }
        | SiError::Index { .. }
        | SiError::SingularInertia
        | SiError::UnresolvedMorse { .. }
        | SiError::ColdContinuation { .. }
        | SiError::ZeroModes { .. }
        | SiError::SingularDeterminant { .. }
        | SiError::Gamma2 { .. }
        | SiError::Coupled { .. }
        | SiError::MorseIndex { .. }
        | SiError::Golden { .. }
        | SiError::Sector { .. }
        | SiError::Dtn { .. }
        | SiError::Quadrature { .. }
        | SiError::MorseBorder { .. }
        | SiError::UnresolvedKinkSign { .. }
        | SiError::ConditioningSvd
        | SiError::RigidRankMismatch { .. }
        | SiError::RotationalRankMismatch { .. }
        | SiError::NonFiniteInertia
        | SiError::UnrepresentableInertiaFloor
        | SiError::NonFiniteCurvature
        | SiError::NonFinite { .. }
        | SiError::UnanchoredGrid
        | SiError::AsymmetricGrid
        | SiError::AsymmetricOperator { .. }
        | SiError::RouteUnavailable { .. }
        | SiError::OptimizerNotConverged { .. }
        | SiError::OrbitSearch { .. }
        | SiError::Symmetry { .. }
        | SiError::Nodal { .. }
        | SiError::UntrainedCurvature { .. }
        | SiError::BudgetExhausted { .. }
        | SiError::ValidationRefused { .. }
        | SiError::NextOrder { .. }
        | SiError::SurfaceInUse { .. }
        | SiError::TwoLoop { .. }
        | SiError::FdJet { .. }
        | SiError::NoDirectional
        | SiError::RpiPc { .. }
        | SiError::Acc1x { .. }
        | SiError::Shape { .. }
        | SiError::Spd { .. }
        | SiError::Preconditioner { .. }
        | SiError::Krylov { .. }
        | SiError::UnresolvedSpectrum { .. }
        | SiError::AmbiguousCrossing { .. }
        | SiError::InstantonCertificate { .. }
        | SiError::MorseDrift { .. }
        | SiError::IndexDisagreement { .. }
        | SiError::Degenerate
        | SiError::FrameMismatch { .. }
        | SiError::CosineGate { .. }
        | SiError::Numeric { .. }
        | SiError::Checkpoint { .. }
        | SiError::Prefactor(_)
        | SiError::GridCeiling { .. }
        | SiError::NonMonotonicInstantonRate { .. }
        | SiError::UnsettledCurvature { .. }
        | SiError::DftSocketTimeout { .. }
        | SiError::DftResponseTooLong { .. }
        | SiError::ReactantRigidCount { .. }
        | SiError::InconsistentTsProduct { .. }
        | SiError::KinkTail { .. }
        | SiError::CosineLimit { .. }
        | SiError::ForceNoise { .. }
        | SiError::OrbitFloor { .. }
        | SiError::UnstableReactant { .. }
        | SiError::InconsistentCurvature { .. }
        | SiError::Budget(_)
        | SiError::UnpricedColumnRoundoff { .. }
        | SiError::Uncertified(_)
        | SiError::UnresolvedHillMode { .. }
        | SiError::UncertifiedNodalModel { .. } => "known",
        #[cfg(feature = "thimble")]
        SiError::Thimble(_) => "known",
        _ => "later",
    }
}

#[test]
fn a_downstream_match_keeps_a_wildcard_arm() {
    assert_eq!(known(&SiError::value("x")), "known");
    assert_eq!(known(&SiError::NonFiniteCurvature), "known");
}

#[test]
fn variants_on_this_enum_are_not_filed_as_later() {
    let current = [
        SiError::zero_modes(1, 0),
        SiError::SingularDeterminant { factor: 0.0 },
        SiError::sector(SectorRefusal::NonFiniteGap { level: 4 }),
        SiError::dtn(DtnRefusal::StrictCertification),
        SiError::UnresolvedKinkSign {
            value: 0.0,
            radius: 1.0,
        },
        SiError::ConditioningSvd,
        SiError::RigidRankMismatch {
            orbit_rank: 3,
            ts_rank: 5,
        },
        SiError::RotationalRankMismatch {
            orbit_rot_rank: 2,
            ts_rot_rank: 3,
        },
        SiError::NonFiniteInertia,
        SiError::UnrepresentableInertiaFloor,
        SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("norm"),
        },
        SiError::NoDirectional,
        SiError::RpiPc(RpiPcRefusal::MissingJet),
        SiError::unresolved_spectrum("saddle", 0.0, 1.0),
        SiError::AmbiguousCrossing {
            tau: 0.25,
            gap: 1e-8,
            slope: -1e-6,
            tolerance: 1e-7,
        },
        SiError::InstantonCertificate {
            negative: 2,
            zero: 0,
        },
        SiError::MorseDrift {
            from_negative: 1,
            from_zero: 1,
            to_negative: 2,
            to_zero: 0,
        },
        SiError::IndexDisagreement {
            projected: 1,
            flow: 2,
            projected_hvps: 3,
            flow_hvps: 4,
        },
        SiError::degenerate(),
        SiError::FrameMismatch {
            molecule: true,
            periodic: false,
            surface_periodic: true,
        },
        SiError::cosine_gate(1.0e-6, 1.0e-5, 2, 5.0e-5),
        SiError::numeric(NumericRefusal::NonFiniteStoredRate),
        SiError::checkpoint(CheckpointRefusal::Model),
        SiError::checkpoint(CheckpointRefusal::System),
        SiError::checkpoint(CheckpointRefusal::Corrupt),
        SiError::prefactor(PrefactorRefusal::InvalidInput { detail: "named" }),
        SiError::grid_ceiling(4, 1),
        SiError::AsymmetricOperator {
            row: 1,
            column: 2,
            difference: 1.0e-6,
            bound: 1.0e-8,
        },
        SiError::acc1x(Acc1xRefusal::NonFiniteDeficit { reduced_beta: 1.0 }),
        SiError::shape(ShapeRefusal::Overflow {
            context: ShapeContext::GmresProduct,
        }),
        SiError::Spd(SpdRefusal::DimensionOverflow),
        SiError::preconditioner(PreconditionerRefusal::NonFinite),
        SiError::krylov(KrylovRefusal::NonPositiveRestart),
        SiError::NonMonotonicInstantonRate {
            temperature_k: 100.0,
            ln_k_s: 1.0,
            prev_temperature_k: 150.0,
            prev_ln_k_s: 0.5,
        },
        SiError::UnsettledCurvature {
            worst_ratio: 2.0,
            passes_run: 1,
            probes_added: 0,
        },
        SiError::DftSocketTimeout { waited_ms: 1 },
        SiError::DftResponseTooLong { limit: 8 },
        SiError::ReactantRigidCount {
            near_zero: 1,
            rigid: 6,
        },
        SiError::InconsistentTsProduct { shift: 1.0e-4 },
        SiError::kink_tail(0.5, 0.5, -1.0),
        SiError::cosine_limit(8192),
        SiError::ForceNoise {
            noise: 1.0e-4,
            allowed: 1.0e-7,
            target: 0.2,
        },
        SiError::OrbitFloor {
            size: 5.0e-7,
            target: 5.0e-9,
            corrections: 7,
        },
        SiError::unstable_reactant(-0.5, 1.5e-8),
        SiError::InconsistentCurvature {
            gap: 1.0e-6,
            allowance: 1.0e-8,
        },
        SiError::budget(BudgetRefusal::GenerationRestarts {
            restarts: 9,
            limit: 8,
        }),
        SiError::budget(BudgetRefusal::ColumnPayload {
            bytes: Some(128),
            budget: 64,
        }),
        SiError::budget(BudgetRefusal::ColumnPayload {
            bytes: None,
            budget: 32,
        }),
        SiError::UnpricedColumnRoundoff {
            route: "fairgrieve-jepson",
        },
        SiError::sector(SectorRefusal::Uncertified {
            injected: 1.0e-8,
            lower: 0.0,
        }),
        SiError::uncertified(Uncertified::Invalid(CertifiedQuantity::BernsteinEllipse)),
        SiError::orbit_search(1.25e-6, 0),
        SiError::UnresolvedHillMode {
            smallest: 1.0e-8,
            floor: 1.0e-6,
        },
        SiError::UncertifiedNodalModel {
            model_bar: 2.0e-3,
            block: 1.9e-3,
            jacobian: 1.0e-4,
            limit: 1.0e-4,
        },
    ];
    for error in &current {
        assert_eq!(known(error), "known", "{error}");
    }
}

#[cfg(feature = "thimble")]
#[test]
fn a_thimble_refusal_is_not_filed_as_later() {
    let error = SiError::Thimble(spectral_instanton::ThimbleRefusal::Grid);
    assert_eq!(known(&error), "known");
    assert_eq!(error.to_string(), "thimble_refusal:grid");
}

/// 30 K on the coupled well keeps a Hill eigenvalue inside the removed-mode
/// floor. That is the refusal `SiError::UnresolvedHillMode`.
#[test]
fn a_kept_hill_mode_inside_the_floor_is_unresolved() {
    let masses = spectral_instanton::coupled_masses();
    let mut pes = spectral_instanton::CoupledWell::new(1.0);
    let x_ts = [0.0, 0.0];
    let e_ts = pes.evaluate(&x_ts, 1, 2, 0).energy[0];
    let system = spectral_instanton::ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    };
    let beta = 1.0 / (spectral_instanton::KB_DEFAULT * spectral_instanton::pre_codata_kelvin(30.0));
    let err = spectral_instanton::cold_ln_kappa_with_curvature(
        &mut pes,
        &system,
        beta,
        spectral_instanton::ColdOptions::default(),
        spectral_instanton::ColdCurvature::Secant(spectral_instanton::NodalUpdate::Powell),
    )
    .expect_err("30 K keeps a Hill mode inside the floor");
    match err {
        SiError::UnresolvedHillMode { smallest, floor } => {
            assert!(smallest <= floor, "{smallest} {floor}");
        }
        other => panic!("expected UnresolvedHillMode, got {other:?}"),
    }
}
