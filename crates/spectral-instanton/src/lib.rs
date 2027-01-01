//! Spectral instanton in Rust.
//!
//! The public surface is the Python contract: a [`Pes`] batch
//! `evaluate(xs, n_geom, n_dof, deriv)` and [`find_instanton`].
//! [`hill_log_ratio`] scores the fluctuation operator.
//! Nothing on this path calls Python.
//!
//! v1 is serial. A paper wall is one core, and the linked BLAS should be
//! the reference library or a threaded BLAS pinned to one thread.
//! `Pes::evaluate` is the batch a device surface (rsx, CPMD through rgpot)
//! can own later. The cosine Jacobian is one dense contraction in
//! `galerkin`, which is the host kernel a later device port would replace.
//!
//! Enable the `rgpot` feature for `pes::RgpotPes` and `gpridge` for `pes::GpMeanPes`.
//! Enable the `thimble` feature for the real-line Kemble integrator.
//!
//! Rates are computed on one thread ([`THREAD_POLICY`]). Calculations of many
//! independent pieces use the threads of rayon: [`converged_eckart_morse`],
//! [`GreenTransfer`], [`chirped_kernel`] and [`coherent_certificate`] as many
//! as `RAYON_NUM_THREADS` says, [`hpc`] and [`enzyme_ad`] as many as their
//! caller asks for. The pieces are added in a fixed order, so the number of
//! threads does not change a result. The exceptions are the last digits of
//! [`coherent_certificate::ldl_residual_bound`], which is a bound for any
//! number, and of the LAPACK backends of [`hpc`], which use a threaded BLAS.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

mod acc1x;
mod action;
mod anharmonic;
mod bead_times;
mod bend;
mod bend_channels;
mod product_error;
mod rotation;
mod bound;
mod outer_path;
mod outward;
mod cartesian;
mod cbe;
pub mod cbe_ring;
pub mod flags;
mod certified_math;
mod climb;
mod crossover_orbits;
mod force_error;
mod force_jump;
mod forcegate;
mod index;
mod interpolated;
mod node_hessians;
mod orbit_hessians;
mod jet;
mod kink_nufft;
mod morse_index;
mod newton;
pub use kink_nufft::{
    direct_prefactor, kink_prefactor, kink_prefactor_with_limit, production_prefactor,
    production_prefactor_with_limit, uniform_column, KinkPrefactor, PrefactorLimit,
    ProductionPrefactor, UniformColumn,
};
mod bordered;
mod carried;
mod chirp;
pub mod chirped_hill;
pub mod chirped_kernel;
pub mod dlpack;
pub mod enzyme_ad;
pub mod gpu;
pub mod hpc;
#[cfg(feature = "capnp-wire")]
#[allow(dead_code, clippy::all, non_snake_case)]
pub mod SpectralRate_capnp {
    include!(concat!(env!("OUT_DIR"), "/SpectralRate_capnp.rs"));
}
#[cfg(feature = "capnp-wire")]
#[allow(dead_code, clippy::all, non_snake_case)]
pub mod SpectralBench_capnp {
    include!(concat!(env!("OUT_DIR"), "/SpectralBench_capnp.rs"));
}
#[cfg(feature = "capnp-wire")]
pub mod capnp_io;
mod cold;
pub mod pulse;
pub use pulse::{
    NonlinearChirpMap, PulseBasis, PulseGrid, SpectralTailJet, TruncationBar, TruncationInput,
};
pub use cold::cold_ln_kappa_from_orbit;
pub use interpolated::{cold_ln_kappa_interpolated, DeterminantRoute, InterpolatedRate};
pub use orbit_hessians::OrbitRoute;
mod counter;
mod dct;
mod fft;
mod saddle_noise;
mod sector_det;
mod transverse_gy;
pub use bordered::{
    central_difference_hessian, Anchor, AnchorBlockPreconditioner, AnchorRule, BorderedIteration,
    BorderedObserver, BorderedOperator, BorderedPreconditioner, BorderedSolver, Forcing, Restart,
};
mod dtn_chain;
mod sector_dtn;
pub use cold::{
    cold_asymptotic_ladder, cold_ladder, cold_ladder_checkpoint, cold_ladder_resume,
    cold_ladder_with_options, cold_ln_kappa, cold_ln_kappa_from_uniform,
    cold_ln_kappa_from_uniform_on_map, cold_ln_kappa_hill, cold_ln_kappa_jacobi,
    cold_ln_kappa_step_pair, cold_ln_kappa_with_curvature, cold_ln_kappa_with_observer,
    cold_ln_kappa_with_options, cold_ln_kappa_with_orbit, cold_ln_kappa_with_preconditioner,
    cold_ln_kappa_with_sector_options, cold_ln_kappa_with_solver, cold_ln_kappa_with_symmetry,
    cold_orbit_from_uniform, jacobi_orbit, read_cold_ladder_checkpoint,
    write_cold_ladder_checkpoint, AmplitudeMode, CarriedFallback, CertifyOptions, ChirpedOrbit,
    ColdCheckpoint, LadderCheckpoint, ColdCurvature, ColdDeterminant, ColdFluctuation, ColdGridMap,
    accept_nodal_model_bar, ColdHill, ColdLadderRoute, ColdMap, ColdOptions, ColdPreconditioner,
    ColdRate, ColdRotors, ColdSecantRate, ColdSystem, EstimatorOptions, ForceNoise, JacobiOrbit,
    JacobiRate, NodalUpdate, PeriodTransfer, QuarterSymmetry, StepPairRate,
};
pub use cold::{cold_ln_kappa_from_uniform_with_seed_beta, UniformSeed};
mod trace;
pub use trace::{SolverEvent, SolverTraceSink};
/// The forcing rule of [`Forcing::EisenstatWalker`].
pub use rgmin::EisenstatWalker;
mod detprime;
pub mod dft;
mod doublewell;
mod energy_fit;
mod error;
#[cfg(feature = "certify_mpfr")]
pub mod mpfr_cheb;
pub mod mpfr_error;
mod factorized;
mod fold;
mod galerkin;
mod gamma2;
mod hvp_cheb;
mod lobatto_cert;
#[cfg(feature = "certify_mpfr")]
mod mpfr_sector;
mod hvp_jet;
mod next_order;
mod held;
mod held_action;
mod pinned_flux;
mod reaction_measure;
mod green_transfer;
pub mod tensor_prefix;
pub mod log_jet;
pub mod feshbach;
pub mod soft_mode;
pub mod certified_orbit;
pub mod symbol_tail;
pub mod ohtst_response;
pub mod kubo_mori;
pub mod variational_schur;
pub mod dissipative_hill;
mod complex_special;
mod spd_chol;
pub mod transmission_enclosure;
pub mod isotope_transport;
pub mod channel_operator;
pub mod cap_slab_channels;
pub mod coherent_certificate;
pub mod optical_bounds;
pub mod goal_acquisition;
pub mod soft_doublet;
mod matched_molecule;
mod matched_thermal;
mod qnf;
mod resonant_blocks;
mod scattering_composition;
mod semiseparable;
pub use reaction_measure::{
    compression_rank, cumulative_certificate, lanczos, log_laplace, thermal_bracket, Atoms, Jacobi,
};
pub use matched_molecule::{
    log_partition, matched_leading, pes_normal_form, ClampedSpline, FamilyNode, LeadingPrimitive,
    MolecularMatched, PesNormalForm,
};
pub use matched_thermal::{
    endpoint_mismatch, first_amplitude, matched_thermal, principal_part, MatchedThermal, Primitive,
};
pub use qnf::{
    saddle_normal_form, saddle_thermal_form, NormalForm, QnfRefusal, ThermalForm, ThermalTrace,
};
pub use resonant_blocks::{logistic_slope, logistic_transmission, thermal_coefficients, ResonantBlock};
pub use scattering_composition::{
    coherent_range, delta_barrier, free_segment, phase_averaged, Complex, ScatteringBlock,
};
pub use green_transfer::{
    forced_orbit_laplacian, ChainNlo, ChainNode, FactoredSite, GreenTransfer, ProjectedHill,
    RadialPairJet, SignedBorder,
};
pub use semiseparable::{ordered_loops, OrderedLoops, Sample};
mod projected_nlo;
pub use projected_nlo::{
    projected_nlo, ActionChart, Amplitude, BoundaryChart, Jet, JetSource, NloDiagnostics,
    NloOptions, NloRefusal, NloResult, NloTerms, PinnedBasis, ProjectedNlo, SampledAction,
    SurfaceChart,
};
pub use hvp_jet::{hvp_tower_from_force, HvpTower, Tay};
pub use next_order::{
    action_diagrams, apply_first_order, quartic_hvp_coefficient, quartic_window_gamma,
    spectral_second_derivative, ActionDiagrams, DiagramBoundary, DiagramPath, FirstOrderRate,
};
pub use pinned_flux::{
    assemble_gamma1, eckart_appendix_c, eckart_pinned_correction, eckart_pinned_extrapolated,
    reactant_correction_1d_scattering, EckartAppendix, ExtrapolatedPinned, PinnedEckart,
};
mod diabatic_states;
mod bridge_state;
mod golden;
pub mod quad;
pub mod nonadiabatic_lobatto;
pub mod nonadiabatic_generalized;
mod family_inversion;
mod fluctuation_sampling;
pub use family_inversion::{InvertedBarrier, OrbitDatum, OrbitFamily};
pub use fluctuation_sampling::{
    anharmonic_fluctuation_factor, annealed_fluctuation_factor, AnharmonicFactor, AnnealedFactor,
};
mod goswami_factor;
pub use goswami_factor::{dunham_family, effective_w2_dynamic, DunhamFactor, DunhamFamily, OrbitSample};
pub use rgmin::laplace_quad::{DynamicTier, LaplaceQuadEstimate, LaplaceQuadOptions};
pub use golden::{
    certified_many_atom_diabatic, golden_rule_rate, golden_rule_rate_single_rung, DiabaticPair,
    GoldenOptions, GoldenRuleRate, GoldenSeed, SegmentBasis,
};
pub use nonadiabatic_lobatto::{
    dtn_scaling_stability_probe, lobatto_golden_rule_broken_orbit, lobatto_golden_rule_orbit,
    lobatto_golden_rule_path_rate, lobatto_golden_rule_prefactor, lobatto_golden_rule_rate,
    lobatto_golden_rule_surrogate_orbit, lobatto_golden_rule_surrogate_rate, na_tst_and_wc_rate,
    rpi_golden_rule_rate, BranchCrossing, BranchPart, CrossingPoint, Curvature, CurvatureLevel,
    CurvatureSample, DtnStabilityRow, DtnTwoPanelResult, HessianSource, LobattoGoldenOptions,
    LobattoGoldenOrbit, LobattoGoldenRate, LobattoGoldenSeed, LobattoSurrogateOptions,
    LogRateError, NaTstWcRate, OrbitCurvature, PathCurvatureOptions, PathCurvatureRate,
    PathHessians, PathPoint, ReactantCheck, ReactantWell, RpiGoldenRate, SurfaceCalls,
};
pub use nonadiabatic_generalized::{
    any_coupling_na_rate, bo_instanton_1d, bo_instanton_1d_rate_zr,
    exact_two_channel_flux_side_rate, exact_two_channel_scattering_rate, eyring_tst_rate_zr,
    golden_rule_analytic_rate_zr, lobatto_generalized_na_rate, marcus_rate_zr,
    rpi_generalized_na_rate, ExactFluxSideOptions, ExactFluxSideRate, ExactScatteringOptions,
    GeneralizedLobattoOptions, GeneralizedNaModel, GeneralizedNaRate, GeneralizedNaRefusal,
    RateWay, ZarotiadisDoubleHarmonic,
};
pub use quad::{
    gauss_jacobi_rule, gauss_legendre_rule, gauss_lobatto_rule, legendre_p_and_deriv,
    lobatto_shapes_at, LobattoShapes, QuadratureRule,
};
#[cfg(test)]
pub use gamma2::quartic_coefficient;
pub use gamma2::{
    cumulant_resummed_estimate, cumulant_resummed_first_order, eckart_penetration,
    eckart_quadrature_estimate_ln_kappa, eckart_semiclassical, orbit_wick_chirped_estimate,
    orbit_wick_chirped_reduced_estimate, orbit_wick_estimate, orbit_wick_reduced_estimate,
    quartic_relative, quartic_relative_second, quartic_two_loop, CumulantCorrection,
    Gamma2Estimate, Gamma2System,
};
mod diffusion;
mod dual;
#[cfg(feature = "gpridge")]
mod gp_local;
#[cfg(feature = "gpridge")]
mod gpridge;
mod gpridge_abi;
mod hill;
mod hill_band;
mod prefactor_cert;
mod inertia;
mod linalg;
mod line;
mod memory;
pub use linalg::solve as dense_solve;
mod log_domain;
mod two_word;
mod fdjet;
mod metrics;
mod net_saddle;
mod odd_wkb;
mod orbit;
mod orbit_energy;
mod orbit_file;
pub use orbit_file::{write_orbit_file, OrbitFile};
mod orbit_response;
mod path_derivatives;
mod pbc;
mod pes;
mod preconditioner;
#[cfg(feature = "pyo3")]
mod python;
mod quantum_rate;
mod kemble;
mod resurgence;
mod rigid;
mod rpipc;
mod shooting;
mod spectral;
mod step_error;
mod stiff_modes;
mod surface;
mod surrogate;
pub use surrogate::{surrogate_ln_kappa, Noise, SurrogateOptions, SurrogateRate, SurrogateStep};
mod twoloop;
#[cfg(feature = "thimble")]
mod thimble;
mod uniform_crossover;
mod uniform_rate;
mod ward;
pub use fdjet::{FdJetPes, HessianStepPair};
pub mod units;
mod potlibc;
pub use potlibc::{PotlibcConfig, PotlibcStatesConfig, SurfaceCharge};
pub mod workflow;
pub mod any_coupling_workflow;
pub mod golden_workflow;
mod fast_modes;
mod degenerate_pair;
mod loose_modes;
mod lower_adiabatic;
mod mean_field;
pub mod spin_boson;
pub mod crossed_lines;
mod state_count;
pub mod laplace_inversion;
pub mod rearrangements;
#[cfg(feature = "conf")]
pub mod conf;

#[doc(hidden)]
pub use linalg::{eigh, eigvalsh_values, ldl_logabs_inertia, lu_logabs};
pub use units::{ANGSTROM_TO_BOHR as BOHR_PER_ANGSTROM, EV_TO_HARTREE as HARTREE_PER_EV};

pub use acc1x::{
    asymmetric_eckart_rate, converged_1d_scattering, converged_asymmetric_scattering,
    converged_eckart_morse, converged_symmetric_scattering, eckart_morse_adiabatic_ln_ratio,
    continuum_eckart_transmission, eckart_morse_rate, exact_asymmetric_eckart_ln_kappa,
    morse_reactant_gamma, paper_eckart, paper_tst_rate, rank_absolute_errors, resolve_error_sign,
    symmetric_eckart_rate, transverse_jet, transverse_jet_at_nodes, uncoupled_transmission,
    Acc1xErrorSign, Acc1xRanking, Acc1xRate, Acc1xTerm, PaperEckart, ScatteringRate, TransverseJet,
};
pub use action::{action_solver_step, choose_action_stepper, ActionStepper};
pub use cartesian::{cartesian_lbfgs_steps, PesObjective};
pub use bend::{bend_integrated_rate, BendBar, BendRate, BendSettings, GaussianOrbit, OtherPairs};
pub use rotation::{
    rotation_integrated_rate, Rotation, RotationBar, RotationOrbit, RotationRate, RotationSettings,
};
pub use cbe::{
    cbe_hill_grid, cbe_ln_kappa, hill_grid, uniform_ln_kappa, uniform_ln_kappa_with_orbit,
    uniform_ln_kappa_refined, uniform_ln_kappa_refined_with, masses as cbe_masses, spectral_kappa,
    spectral_kappa_from, spectral_kappa_seeded, CbeFactor, CbeHillGrid, CbeLnKappa, CbePes, AMU,
    HESS_STEP, HILL_REMOVE, locate_cbe_library, CBE_LIBRARY_ENV,
};
pub use chirp::ChirpMap;
pub use climb::{relax_minimum, OrbitMethod, OrbitSplit, TemperatureClimb, WarmSession};
pub use counter::{CallCounter, SurfaceLedger};
pub use doublewell::{
    coupled_ln_kappa, coupled_ln_kappa_whole_space, coupled_ln_kappa_with_orbit,
    coupled_ln_kappa_with_surface, coupled_masses, solve_coupled, solve_coupled_orbit_only,
    solve_coupled_whole_space, solved_coupled_orbit, spectral_splitting, splitting, well,
    CoupledLnKappa, CoupledOrbit, CoupledSolve, CoupledWell, DoubleWell, Split, Well,
    AMU_IN_ELECTRON_MASSES,
};
pub use dual::{directional_force, Dual};
pub use error::{
    Acc1xRefusal, BudgetRefusal, CertifiedQuantity, CheckpointRefusal, ContinuationFailure,
    CoupledRefusal, DtnRefusal, DtnStage, FdJetRefusal, Gamma2Refusal, GoldenRefusal,
    GoldenRuleRefusal, InertiaStage, KrylovRefusal, MorseIndexRefusal, NextOrderRefusal,
    NodalRefusal, NumericRefusal, PathCurvatureRefusal, PreconditionerRefusal, PrefactorRefusal,
    RpiPcRefusal, SectorRefusal, ShapeContext, ShapeRefusal, SiError, SpdRefusal, SymmetryRefusal,
    TwoLoopRefusal, Uncertified, MissingBound,
};
#[cfg(feature = "certify_mpfr")]
pub use lobatto_cert::{DeterminantAssumptions, DeterminantCertificate, NeumannCorrectionCertificate};
pub use hvp_cheb::{BernsteinEllipse, HillHessian, LobattoCurvature};
pub use inertia::{rayleigh_jacobi_weyl_inertia, InertiaCertificate, InertiaFailure};
pub use factorized::{
    harmonic_factorized_log_q, richardson_in_beads, Factorization, FactorizationRefusal,
    FactorizedRing,
};
pub use sector_det::{
    forman_tangent_trace, FormanTangentProblem, FormanTangentTrace, SectorModes, SectorOptions,
    SectorProblem, SymplecticIntegrator,
};
pub use transverse_gy::{
    transverse_monodromy_log_det, transverse_monodromy_log_det_with_options, TransverseDet,
    TransverseOptions, TransverseProblem, TransverseStability,
};
pub use fold::{exact_sum, si_graphs, tabulated_cosine, CcTable, SiGraph};
pub use forcegate::RgpotGate;
pub use galerkin::ORBIT_STEPS;
pub use hill_band::HillSectorWork;
pub use hill::{
    action_tolerance, hill_bordered_core_perturbation_bound, hill_eigenvalues,
    hill_eigenvalues_feast, hill_log_ratio, hill_round_off_floor, hill_log_ratio_bordered,
    hill_log_ratio_bordered_translation_tail, hill_log_ratio_harmonic_tail,
    hill_log_ratio_local_harmonic, hill_log_ratio_tol, hill_low_rank_audit, hill_matrix_audit,
    logdet_tolerance, ln_kappa_target, HillOptions, HarmonicTailHillRatio, HillAudit,
    HillLowRankAudit, HillOrbit, HillRatio, HillWindow, SignedCorePerturbationBound,
    LN_KAPPA_CERTIFICATION_BAR, LN_KAPPA_TARGET,
};
pub use ward::{
    ward_complete_from_internal_hvps, ward_hessian_from_pes, ward_project_hessian,
    ward_rigid_basis, FiniteDiffStencil, WardHessian, WardRigidBasis,
};
pub use prefactor_cert::{
    build_clustered_half_period_edges, certify_gy_clustered_prefactor, certify_hill_prefactor,
    certify_prefactor_sequence, cosine_orbit_kink_center, derive_gy_mesh_schedule,
    derive_hill_mesh_schedule, derived_tail_fraction_limit, estimate_orbit_omega_max,
    evaluate_hill_rung, gauss_jacobi_fourier_blocks, gy_clustered_sector_prefactor,
    orbit_kinetic_bandwidth, CosineSectorContext, ExtrapolationErrorKind, GaussJacobiFourier,
    GaussJacobiMeshKind, GyTailPrefactorResult, HillTailMode, MorseCountBounds,
    PrefactorCertPolicy, PrefactorCertificate, PrefactorMeshRung, PrefactorMeshSchedule,
};
pub use index::{lowest_mode, saddle_index, vibrational_spectrum, VibrationalSpectrum};
pub use jet::{fluctuation_jet, saddle_vibration, FluctuationJet, JetField};
pub use linkcell::{
    halo, halo_width, hilbert_key, mesh_cut, partition, CellGrid, MeshCut, Method, PartRequest,
};
pub use metrics::{rows_for_budget, BatchMetrics};
pub use morse_index::{
    certify_instanton, malonaldehyde_morse_index, maslov_log_sign, maslov_phase, maslov_sign,
    morse_certificate, IndexTracker, MaslovLog, MorseCertificate,
};
pub use net_saddle::{
    comparison_claim, comparison_edge, comparison_transmission, continuum_threshold,
    eckart_actions, eckart_comparison_rate, eckart_exact_transmission, eckart_net_rate,
    eckart_probability_bound, eckart_quadratic_log_bound, eckart_transmission,
    fourth_order_discrepancy, gaussian_actions, gaussian_fourth, phase_corrected_transmission,
    uniform_eckart_factor, uniform_transmission, ActionPair, ComparisonRefusal, ContinuumRefusal,
    Entrance, NetRate, StationError, Transmission, UniformEckartFactor,
};
pub use newton::{
    ColdNewtonTelemetry, GmresSample, KrylovSolver, LinearResidual, NewtonHistory, NewtonIterate,
    StepMetric,
};
pub use preconditioner::{HessianSample, NodeHessianPreconditioner};
pub use odd_wkb::{
    instanton_periods, odd_ln_kappa, odd_periods, odd_riccati, sum_phase, tail_length,
    weber_ground_shift, Asymptotes, Connection, ContourOptions, GaussianBarrier, Line,
    LogisticEckart, OddRate, OddRefusal, Periods, Phase as OddPhase, PhaseSum, ThermalOptions,
};
pub use orbit::{
    bracket_amplitude, find_instanton, find_instanton_continue, find_instanton_from,
    find_instanton_with, fluctuation_nq, solve_orbit, solve_orbit_with, surrogate_orbit,
    AmplitudeRoot, Instanton, OrbitFrame, OrbitOptions, OrbitSeed, COSINE_LIMIT,
    INTERMEDIATE_RUNG_FACTOR,
};
pub use orbit_response::OrbitResponse;
pub use pbc::{
    box_cell, con_box, con_cell, displacement, prepare_cell, ring_neighbours, shifted_pairs,
    ShiftedPair, VerletSkin,
};
pub use pes::{
    dense_hessian, cartesian_rigid_symmetry, CallbackPes, CurvatureBudget, DirectionalProduct,
    BernsteinOrbit, EnclosedProduct, FreeCartesian, Pes, PesDeriv, Phase, RigidSymmetry,
    TaylorRefusal,
};
pub use kemble::{
    kemble_barrier_ln_kappa, kemble_ln_kappa, KembleCurvature, KembleQuery, KembleRate,
    KembleRefusal,
};
pub use quantum_rate::{
    cold_eckart_rate, cold_eckart_rate_erf_truncated, cold_eckart_rate_with_options,
    cold_rate_erf_truncated, error_function_crossover_truncation, exact_eckart_rate,
    semiclassical_eckart_rate, semiclassical_eckart_rate_erf_truncated, shooting_eckart_rate,
    AsymmetricEckart, ColdEckartRate, Eckart, ErrorFunctionTruncation, ExactQuantumRate,
    ShootingRate,
};
pub use uniform_rate::{CrossoverBar, CrossoverFamily, CrossoverRate, OwnOrbit};
pub use uniform_crossover::{opening_from_jet, CrossoverRow, EckartFamily, UniformRefusal};
pub use resurgence::{
    median_borel_pade, BorelBracket, BorelEnclosure, Bracket, Convergent, Enclosure, Hypothesis,
    MedianSum, Refusal, Series, SeriesEnd, StieltjesWitness,
};
pub use rpipc::{
    bead_extrapolate, crossover_beta, ln_tst_flux, resolving_beads, rpipc_ladder, rpipc_on_beads,
    saddle_normal, spectral_orbit, DividingSurface, LadderEstimate, Reactant, RpiPcLadder,
    RpiPcSystem, RpiPcTerms,
};
pub use sector_dtn::{DtnDet, DtnGauge, DtnInertia};
pub use spectral::{
    cartesian_atoms, cell_motion, cosine_path, cosine_velocity, eckart_basis, external_motion,
    fluctuation_samples, fluctuation_samples_at, frame_atoms, imaginary_mode, initial_coefficients,
    kinetic_integrals, log_abs_det3, log_two_sinh, molecule_is_linear, moment_floor,
    pre_codata_kelvin, principal_axes, principal_inertia, projection_basis, rigid_modes,
    rotation_axes, thermal_phase, ts_terms, ExternalMotion, PrincipalInertia, RigidModes,
    KB_DEFAULT,
};
pub use surface::{adjacency_from_shifts, hessian_on_pairs, PesBand, PesPoint, RgpotForcePes};
pub use twoloop::{
    two_loop, two_loop_from_seed, uniform_rate, uniform_rate_from_seed, Jets, Laplace, Tilted,
    TwoLoop, Uniform,
};
pub use twoloop::AsymmetricEckart as TwoLoopAsymmetricEckart;

#[cfg(feature = "gpridge")]
pub use gp_local::{
    local_gp_rate, seed_from_mode_scan, AcquisitionCriterion, ChartedOracle, ChartedPes,
    CurvatureSource, LinearChart, LocalGpOptions, LocalGpReport, LocalGpRound, LocalGpValidation,
    MemoPes, SurrogateView, TrueView,
};
#[cfg(feature = "gpridge")]
pub use gpridge::{
    GpAtomsSpec, GpCurvaturePes, GpStats, GpTraining, GpTimers, GprModelConfig, HillPolicy,
    RefitPolicy,
};
#[cfg(feature = "gpridge")]
pub use pes::GpMeanPes;
#[cfg(feature = "rgpot")]
pub use pes::RgpotPes;
#[cfg(feature = "thimble")]
pub use error::ThimbleRefusal;
#[cfg(feature = "thimble")]
pub use thimble::{thimble_rate, FamilyGrid, FamilyPoint, HalfFamily, ThimbleRate};

/// The threads behind a rate, as a report names them.
pub const THREAD_POLICY: &str = "serial";

pub use galerkin::{
    bordered_matvec, certify_cosine_galerkin_index_whole_space, cosine_index_seed, dealias_m,
    galerkin_cc, jacobian_matvec, krylov_bordered_solve, potential_integral, projected_residual,
    quadrature_self_check, reorthogonalize, rigid_generators, MeasuredHessians, KrylovSolve,
};

#[cfg(test)]
mod failopen_probe;
#[cfg(test)]
mod h3lsth;
