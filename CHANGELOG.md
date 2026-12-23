# Changelog

The notes are built from `newsfragments/` with towncrier.

<!-- towncrier release notes start -->

## spectral-instanton 0.16.0 (2026-12-23)

### Features

- Add Gauss-Lobatto and Gauss-Jacobi rules, hierarchical Lobatto shapes and barycentric interpolation to `quad`. `--features gjp-native` takes the rules from the Fortran backend of `gauss-jacobi-quad`.
- Add `GpCurvaturePes::new_with_gradient`, which puts the quadratic prior of the surrogate at a point with a gradient, such as the crossing point of two diabatic surfaces.
- Add `nonadiabatic_generalized`, the instanton rate of a two-state model at any diabatic coupling from the generalized dividing surface of Zarotiadis, Lawrence and Richardson, J. Chem. Phys. 163, 044114 (2025), doi:10.1063/5.0279454. The ring has four panels of Gauss-Lobatto elements or the beads of a ring polymer. Every pair of flux operators is taken at the maximum of its own action in the imaginary time, with the fluctuations inside the bounds of the projections. For the double harmonic oscillator of the reference the rates are 5 to 8 % below the exact ones at couplings from 1e-4 to 3. `GeneralizedNaRate` says how far the rate can be trusted: it has the residual of the paths, the change of the rate when the elements are halved, the share of `c(0)` without a rate, and the action between the paths and the path at rest on the barrier. Where there is no rate, a `GeneralizedNaRefusal` gives the reason; for the model of the reference this begins at a coupling of 6.1. The exact two-channel scattering rate, the Born-Oppenheimer instanton, and the Marcus, Eyring and golden-rule rates of the one-dimensional model are there for comparison.
- Add `nonadiabatic_lobatto`, a golden-rule instanton with one panel of Gauss-Lobatto elements on each diabatic surface. The hop lies on an element boundary, so the action and the rate converge exponentially in the degree. The fluctuation factor comes from Dirichlet-to-Neumann sweeps that add the logarithms of the element pivots and count the unstable fluctuations; a path with one is refused as `GoldenRefusal::OrbitIndex`. `lobatto_golden_rule_surrogate_orbit` finds the path on surfaces that learn and accepts it by the true gradient, and `lobatto_golden_rule_path_rate` takes the prefactor from true Hessians at nested points of the path with an estimate of its error. `rpi_golden_rule_rate` is the ring polymer for the same rate, `na_tst_and_wc_rate` gives the classical and weak-coupling limits, and `golden_rule_rate` reaches the solver through `SegmentBasis::Lobatto`.
- Add `ward_project_hessian`, which replaces the rigid rows and columns of a Hessian by the exact ones of a free molecule with the same gradient.
- The bars of the uniform rates (`uniform_ln_kappa`, `cbe_ln_kappa`, `spectral_kappa_seeded`) cover what the residual of the orbit does to the fluctuation determinant, the phase and the rotation. All three answer the residual at first order, while the action answers it at second order, and only the action had a share of the bar. For the coupled proton well at 50 K a residual of 8e-7 moves `ln kappa` by 0.49 through the small eigenvalue of the kink separation. The orbit solve now returns its first-order distance to the solution as `Instanton::correction`, one solve with the factor that counts the index, and `CbeLnKappa::orbit_response` and `CbeFactor::orbit_response` hold the change of each part along it. Norms decide first whether the derivative of the Hessian is worth measuring. For H + CH4 it costs 162 products at 300 K and none at 150 K and 100 K, and the bars grow by less than half a percent there. A residual that leaves the sign of an eigenvalue open is refused.
- The bordered Hill determinant factors the cosines and the sines of an even Hessian on their own and eliminates the high modes of each in a band; the lowest modes and the kernel vectors of the border stay in a dense remainder. A bound on the couplings the band drops is part of `HillRatio::third_order` and stays within a tenth of the log-determinant tolerance, which also sets the widths. A sector where a band saves nothing is factored whole. `HillRatio::sectors` lists the rows, the width, the operations and the bound of each sector. For H + CH4 the matrix of 3,762 rows at 150 K takes 0.09 s instead of 0.79 s, and the one of 6,426 rows at 100 K takes 0.35 s instead of 3.3 s.

### Fixes

- The Hill cutoff of a free molecule no longer depends on rounding noise. Since 0.15.0 the price of an omitted harmonic diverges when it couples to a channel of zero mean curvature, and the three translations have such a curvature up to rounding of either sign. For H + CH4 at 300 K `uniform_ln_kappa_refined` refused the cutoff, and `spectral_kappa_seeded` doubled its grid up to a million nodes. The sums past the cutoff now leave the translations out whenever the border holds rigid motions beside the phase mode. A curvature at a Matsubara pole is reported as one and no longer as a coarse grid.
- The first-order term of the harmonic tail in the Hill determinant now sums the exterior Green function to rounding. Its asymptotic part left out the end corrections that the tail of the determinant itself has, an error of `2 (beta / 2 pi)^2 / (12 u^3)` with `u = 8 M + 407.5` for `M` kept modes: 1.3e-9 in units of `(beta / 2 pi)^2` at twelve modes. Both tails share one set of sums.
- The uniform rates refine their Hill grid when no cutoff meets the tolerance on it, up to eight times the grid that the bandwidth of the orbit asks for, and measure only the new nodes. They refused such an orbit before, while `spectral_kappa_seeded` refined. The coupled proton well at 50.5 K needs four times the first grid, although at 50 K that grid is enough.
- A strict rate below the crossover (`CertifyOptions::strict`) is read from the orbit that its contraction diagnostic describes. The softest eigenvalue of the orbit's Jacobian falls as `exp(-omega beta / 2)`, so a residual inside its target does not place the orbit: in the coupled proton well at 50 K the accepted coefficients were 2e-6 from the solution, with a diagnostic of 8e-10. The solver now returns the point at which it measured the last correction. Once the corrections are as small as the rounding of the residual allows, it judges them by the root mean square of up to 32 of them. One draw decided before: among temperatures within a relative 1e-11 of each other it refused the proton rate at 50 K for one in twenty and at 80 K for two in three. A refusal names the size at which the corrections stop and the target.

### Changed

- The crate resolves one version of each library it shares with its dependencies: `rgmin` 1.8.0, `rgsaddle` 2.1.0, `rginstanton` 0.7.0, `rgpot-core` 3.8.0, `gauss-jacobi-quad` 0.6.0, `rgsafemath-core` 0.10.1, `eindir-core` 0.6.0, `linkcell` 0.4.2, `minimage` 0.2.3 and `readcon-core` 0.26.0. All of them come from crates.io. `gauss-jacobi-quad` has its own `rgsafemath-core` 0.11.0 inside. Four revisions of `rgmin`, from 0.7.0 to 1.1.1, were linked before. `rgmin` compensates its inner products and sums since 1.6, so rates move in their last digits, far inside their bars, and some solves take a few iterations more or less. The `G_dyn` of `si-goswami-factor` changes inside its sampling error, up to 4 percent, in the rows whose tier is `slice-bridge`: the slice sampler of `rgmin` 1.7 applies the acceptance test that the doubling procedure needs (Neal, Ann. Stat. 31, 705 (2003), doi:10.1214/aos/1056562461). The seed of `si-lineb-2018` now follows a valley that bends: the comparison rate of H + CH4 at 300 K takes 8,635 surface calls instead of 10,162 and moves from `ln κ` 2.3203 to 2.3218.
- The gpridge bridge needs C ABI 1.18, the first version with the solver field of its configuration structure. A judged refit policy selects the Cholesky factor that its appends need. A batch with the wrong number of coordinates is an error and no longer a panic.
- Three more changes of the interface can need an edit in calling code. `GoldenRefusal` has the new variant `OrbitIndex` and `SegmentBasis` the new variant `Lobatto`, so a `match` without a wildcard arm needs one for each. `WardRigidBasis` has the new public field `generators`. The closure given to `GpCurvaturePes::set_full_gradient_hook` has to be `Send`.
- `OrbitOptions` holds the choices of an orbit solve: the rungs of the continuation in `β` and their spacing, the tolerance of the orbits before the last period, the predictor in `sqrt(β − β_c)`, the secant update of the factored Jacobian, and the first factor from the Hessians of the previous solve. `solve_orbit_with` and `uniform_ln_kappa_refined_with` take it. The entry points without it use the defaults and return the same coefficients as before. The two loops now come from `rgmin::continuation` and `rgmin::chord`. A Newton trial whose kinetic integral has collapsed is refused before the surface is asked, so a solve that meets such trials calls it less often.

### Removals

- `set_intermediate_rungs`, `set_intermediate_rung_factor`, `intermediate_rung_factor`, `set_root_predictor`, `set_orbit_secant_jacobian` and `set_chord_hessian_carry` are gone. They changed every orbit solve of the process. Set `rungs` and `sqrt_spacing`, `rung_factor`, `root_predictor`, `secant_jacobian` or `carry_hessians` in an `OrbitOptions` and pass it to `solve_orbit_with` or `uniform_ln_kappa_refined_with`. `surrogate_orbit` solves on the surrogate with the defaults.


## spectral-instanton 0.15.1 (2026-12-20)

### Fixes

- Harden scalar numerical kernels with `rgsafemath-core` 0.10.1 (`log_sum_exp_certified` in `acc1x`, `two_sum`/`two_prod_fma` in `hvp_cheb`, `erfcx_certified` in `soft_mode`), Kahan Citardauq quadratic root formulas in `dissipative_hill` and `goswami_factor`, and a `-inf`-safe `log1p`-based `log_add_exp` in `quantum_rate`.


## spectral-instanton 0.15.0 (2026-12-20)

### Features

- Add `hill_log_ratio_bordered_translation_tail`, an opt-in bordered Hill determinant evaluator that applies an atom-space Householder reflector to strip the three kinetic-only translation channels from exterior Fourier harmonics alone while leaving the finite bordered determinant and free normalization unchanged, plus `hill_bordered_core_perturbation_bound` for the signed first-variation bordered core perturbation diagnostic.
- Add a feature-gated `rgconf` v0.6.0 overlay bridge (`conf` module) for resolving and applying structured configuration overrides.
- Add off-stationary Ward-identity rigid-column Hessian completion (`ward_rigid_basis`, `ward_complete_from_internal_hvps`, `ward_hessian_from_pes`, and `FiniteDiffStencil::{Central, FivePointD5, SevenPointD7}`), reconstructing the translation and rotational Hessian columns from the gradient and requiring only `d - r` internal directional finite differences per measured geometry.

### Fixes

- Repair removable lag coincidences in the nonzero-lag negative-negative Matsubara pair sum (`dimensionless_pair`) via a range-reduced `sinpi`/`sinc` divided difference while preserving true integer-pole and absolute-charge guards, and replace the subtractive `full - interior` evaluation in `exterior_matrix_closed` with a subtraction-free wing-reflected Laurent / Hurwitz-zeta series to avoid large-window cancellation.
- The Fourier tail selectors of the Hill ratio sum the omitted power on positive curvature directions directly. The old code subtracted the nonpositive power from the total, and a small soft harmonic beside a large stiff one rounded to zero. Each omitted harmonic is charged at its own lag from one reverse suffix sum. A grid of 128 points with a harmonic of amplitude `2^-28` at lag 17 on a curvature of `2^-45` stopped the vertex sum at harmonic 1 and moved the raw log ratio by `1.7e-6`. It now keeps harmonic 17.


## spectral-instanton 0.14.0 (2026-12-17)

### Features

- The cold solver takes a time map and an amplitude profile `1 + a cos(2 phi)` with `|a| <= 1/2`. `ColdOptions.map` is `ColdMap::Chirp`, the default, or `ColdMap::Plain`, and `ColdOptions.amplitude` is `AmplitudeMode::None`, the default, `AmplitudeMode::Envelope`, or `AmplitudeMode::WeightedGram`, with `a` in `ColdOptions.amplitude_coefficient`. `ColdRate` stores the representation it was solved on. The chirped Wick route and the continuum threshold return `SiError::RouteUnavailable` for any representation other than the chirp with no amplitude. A ladder checkpoint that stores another representation is version 10, and the chirp with a zero amplitude stays version 9. The prefix checkpoint is written as version 11, which earlier releases do not read, and version 2 files still resume.
- The malonaldehyde rgpot driver uses an engine's analytic Hessian-vector product when `analytic_hvp` is advertised, and the fixed Richardson force difference otherwise. A supplied analytic matrix replaces the gate's finite-difference Hessian. The default route stays the 100 K half and automatic quarter-symmetry run and still returns success when that run prints `status=refused`. The `transfer` route prints, for each requested temperature, `ln kappa`, the nominal solver bar, the half-step solver bar, the Richardson step sensitivity, the combined bar, the curvature source and the step. A zero direction is an exact zero; a non-finite direction is an error. On `transfer`, a refusal, including a combined bar above `1e-4`, makes the process exit non-zero after every requested temperature has been printed.
- `AcquisitionCriterion::RateDirected` buys orbit nodes for the local surrogate by the drop each causes in the variance of the orbit action, from the joint posterior covariance of the node energies and gradients, and stops when the action deviation is within the bar. `GpCurvaturePes::posterior_covariance` and `goal_acquisition::select_rate_directed_nodes` are its two parts. It needs gpridge C ABI 1.27.

### Fixes

- The CBE 300 K test compared `spectral_kappa` with `cbe_ln_kappa` bit for bit and failed by 32 units in the last place on an AVX-512 host. It now holds the two to a relative 1e-12.
- The collinear H+H2 Sato LEPS Hessian now keeps the mixed second derivatives of the exchange term, so the saddle has one negative mass-weighted curvature. A nonlinear frame on that collinear geometry is refused when it disagrees with the linear rotor, and the strict cold rate at three quarters of the crossover is finite.
- The malonaldehyde rgpot driver reads the error latched by a failed batch evaluation. Finite zero placeholders are not reported as a rate. The latch keeps the original error variant.

### Changed

- Every chirp action term goes through one rounding boundary, and the cold bar is the outward sum of its pieces. `ln kappa` is unchanged. The reported total bar is a few units in the last place wider, and the determinant and roundoff pieces carry that widening, so the four pieces still sum to the total. A total that passes `1e-4` only because of the enclosed action width is `NumericRefusal::UncertifiedRate`. An inexact Hessian step gap rounds outward before it is added, so a step pair that met the bar only by rounding is `FdJetRefusal::HessianStepBar`. `orbit_wick_chirped_estimate` and `orbit_wick_chirped_reduced_estimate` take the `ColdRate` in place of its coefficients, cosine count, `theta_star` and `sigma`. A struct literal of `ColdOptions` must set `map`, `amplitude` and `amplitude_coefficient`, and one of `ColdRate` must set `map`, `amplitude_mode` and `amplitude`. `spectral_instanton::ChirpMap` is now this crate's type, its methods return `SiError`, and `GaussJacobiMeshKind::ChirpClustered` and `pulse::NonlinearChirpMap::from_linear` take it in place of `gauss_jacobi_quad::ChirpMap`.
- The optional MPFR feature is now spelled `certify_mpfr`. A build that passed `--features certify-mpfr` must pass `--features certify_mpfr`.


## spectral-instanton 0.13.0 (2026-12-12)

### Features

- Add `set_chord_hessian_carry`: a chord Newton then builds its first factor from the Hessians the previous solve measured on the same nodes at the same period. The refinement that precedes the determinant needs no sweep of its own, and a carried factor whose step is rejected or contracts by less than a half is replaced by a measured one. On H + CH4 at 150 K a rate calculation makes 1,170 fewer Hessian products (36,329 gradient equivalents instead of 39,710); with `set_root_predictor`, `set_orbit_secant_jacobian` and `set_hill_interpolation` it takes 21,122 instead of 24,503, and 100 K takes 42,538 instead of 49,247. `ln κ` stays within the stated bar. Off by default.
- Add `set_root_predictor`: a saddle-seeded continuation then steps the odd cosines of each rung along their tangent in `sqrt(β − β_c)` instead of in `β`, since past the crossover the bounce amplitude grows as that root and a `β`-linear step overshoots it by `(u₁ + u₀) / (2u₀)`. On H + CH4 the first rung at 150 K takes 9 Newton steps instead of 30 (27,492 gradient equivalents instead of 37,919; 22,884 with `set_hill_interpolation`), and 100 K takes 55,895 instead of 100,708. `ln κ` stays within the stated bar. Off by default.
- The Hill stage of `uniform_ln_kappa_refined` now takes the Cartesian Hessians that the bordered Jacobian of the final orbit index measured on the same orbit, and measures only the remaining Hill nodes. On H + CH4 at 150 K this removes 2,322 Hessian-vector products (37,919 gradient equivalents instead of 42,563), and with `set_hill_interpolation` the Hill stage needs no new Hessians (33,311). `ln κ` moves at rounding level. An orbit that is corrected after its index is taken, as at 300 K, is unaffected. `set_hill_hessian_reuse(false)` restores the previous measurement.

### Fixes

- The tests that enter a `BlasThreadScope` now hold the lock of the H + CH4 tests. The scope changes the BLAS thread count of the whole process, and a factorization running on another test thread at that moment returned a wrong determinant, which failed `cbe_rates_keep_the_100_and_150_kelvin_certificates` in about one full run in eight. The scope's documentation now states that it must not be entered while another thread is inside BLAS.

### Changed

- A rate calculation that continues from a seed period no longer refines the seed orbit for a determinant. The seed only starts the continuation, so it is carried as a predictor and the determinant refinement is left to the last rung. A solve that starts at the requested period is unchanged.


## spectral-instanton 0.12.0 (2026-12-11)

### Features

- Add `soft_doublet`: the plane integral of a symmetry-protected soft `E` doublet on a `C3v` orbit with the cubic invariant `r³ cos 3θ` and the hard-relaxed quartic (`C3vDoubletJet`), the strict coercivity condition `σ² < 8κħ/p` for its moments under an uncertain curvature, a two-sided value bracket and a one-gradient signed completion for the hard elimination, an interpolation bound for the signed log-determinant along a chart, the nearest symmetric Hessian obeying the rigid-motion Ward identity, and the `si-cbe-doublet` driver that finds the doublet on the H + CH4 ring and integrates the hard-stationary disk.
- Move potlibc engine configuration onto `rgpot_core::engine::PotlibcConfig` (pinning `rgpot-core` at `174071195`), drop raw `libpotlibc.so` `dlopen` bindings and H3 benchmark constants from the library crate (keeping them private to `si-cci-certificate`), and rename the surface-agnostic scattering modules `cci_channels` and `cci_optical_bounds` to `cap_slab_channels` and `optical_bounds`.


## spectral-instanton 0.11.0 (2026-12-11)

### Features

- `CollinearCci` exposes the collinear CCI surface as a `Pes` with exact potlibc Hessians, so `find_instanton` reproduces the archived saddle, crossover and orbit action. `LocalClosed`, the threshold seed rule and `diatom_levels` port the remaining archived comparison scripts, and an exact complex-rational test checks the Galerkin identity.


## spectral-instanton 0.10.0 (2026-12-11)

### Features

- Add response-enriched passive channels for finite-difference complex absorbing potential scattering (`cci_channels`) and a global coherent-channel error enclosure (`coherent_certificate`). Weighted Haynsworth inertia and dyadic energy panels certify the omitted resolvent. Directed-rounding intervals verify the inertia of the represented matrix. Exact optical QR elimination removes the wings, and a primal-dual bound carries the transmission error through Simpson weights to thermal rate intervals. `si-cci-certificate` reproduces the CCI H3 evidence on the potlibc `cci` surface, directly or through rgpot's potlibc engine. A whole-grid sparse direct flux (`FullSparse`) serves as a same-problem baseline. A composite Clenshaw–Curtis rule from gauss-jacobi-quad (`clenshaw_curtis_rule`, `rule_rates`) carries the certificate onto a rule whose energy-quadrature error is below the certified bounds.
- Add `cci_optical_bounds` with model-free certified bounds for coherent-channel scattering: positive optical trace tail bounds and gap-weighted Combes–Thomas FD4 locality slopes (`schur_resolvent_bound`, `positive_optical_tail_bound`, `combes_thomas_fd4_slope`, `combes_thomas_fd4_gamma`), matrix-free Chebyshev minimax high-complement inversion (`ChebMinimaxInverse`), graph-block two-block M-matrix majorants and telescoping energy-jet response vectors (`TwoBlockMajorant`, `nested_optical_trace_enclosure`, `energy_jet_coefficients`), `O(n log n)` exact nearest-pole lower-envelope Voronoi meshes and composite Gauss–Legendre quadrature (`nearest_pole_cells`, `pole_metric_mesh`, `pole_metric_quadrature`), variable-shift Cayley–Stein absorption enclosures (`cayley_absorption_bracket`), and adaptive Cauchy-disk upper-contour quadrature with signed separator-flux dual ADI brackets (`validated_window_contour`, `signed_hermitian_split`, `separator_flux_bracket`).
- Add LAPACK thin QR (`linalg::qr_thin`) and optimize `linalg::singular_vector_residual` to a single BLAS GEMM; accelerate `tensor_prefix` via thin-QR left-orthogonalization, BLAS GEMM contractions, and direct `O(m d²)` CP vector transport; accelerate `hill` via split real/imaginary BLAS harmonic rotations cached across mode trials, symmetric BLAS third-order diagram contraction, and hoisted `O(modes · nmax · d²)` Matsubara bound evaluation.

### Fixes

- Re-export `INTERMEDIATE_RUNG_FACTOR`, `intermediate_rung_factor`, `set_intermediate_rung_factor`, and `set_intermediate_rungs` at the crate root, gate optional `sha2` behind the `capnp-wire` feature, and resolve formatting, dead-code, and clippy warnings across `spectral-instanton` and `generic-pes-rate`.


## spectral-instanton 0.9.0 (2026-12-11)

### Features

- Cold solver options can carry a borrowed trace sink for Newton residual, GMRES sweep, and trust-region events. That sink is mutable and carries no `Send` bound, so `ColdOptions` has a lifetime and is no longer `Clone`, `Copy`, `PartialEq`, `Eq`, `Send`, or `Sync`. The trace sink also drops `UnwindSafe` and `RefUnwindSafe` on the affected types. Its `Debug` implementation reports whether a sink is attached.
- The saddle-seeded continuation converges its intermediate rungs to ten times the action tolerance (`set_intermediate_rung_factor`), and the uniform and Chebyshev-seed routes accept a cosine count by the two-grid estimate by default. On H + CH4 at 150 K the rate takes 42,563 gradient equivalents instead of 61,271, and ln kappa moves by 3e-9; from 100 K to 200 K every shift stays within the solver's ln kappa bar. The two-grid curvature bound is now per thread.

### Fixes

- The secant amplitude unit test no longer sets the process-wide amplitude root finder and bracket, which an orbit solve running in parallel could pick up.


## spectral-instanton 0.8.0 (2026-12-11)

### Features

- Add positive spectral isotope equal-action ray and harmonic-whitened transport (`isotope_transport`), optical Schur CAP coherent channel-operator scattering with observable-specific PSD tail compression and uniform isotope scaling (`channel_operator`), and observable-directed on-shell GP rate acquisition with signed indefinite log-determinant remainder bounds and on-orbit transverse-curvature identifiability witnesses (`goal_acquisition`), wired into `si_transfers` schema `v4`.
- Add OH-TST finite-temperature geometric relaxation response (`ohtst_response`), noncommutative Kubo–Mori Goswami-factor composition and fourth-order positive Gauss–Lobatto spectrum compression (`kubo_mori`), variational closed-sector Schur complement with Hutch++ positive trace (`variational_schur`), exact-bound positive rational Ohmic bath approximant and continuum dissipative Hill Fredholm determinant (`dissipative_hill`), monotone forbidden-region Volterra transmission enclosures and Boonserm–Visser / amplitude-tilt bounds (`transmission_enclosure`), and two-pass selected-covariance scalar-terminal chain elimination (`log_jet::eliminate_chain_scalar_terminal`), wired into `si_transfers` schema `v3`.
- Add compositional logarithmic Gaussian jet calculus extensions: multi-stage depth-free `TelescopingLedger`, Nelson hypercontractivity intermediate bound (`nelson_intermediate_q_bound`), eigenvector-free `signed_factor_coupling`, validated radii-polynomial orbit certification and DWR output corrections (`certified_orbit`), and two-solve on-shell temporal elimination (`on_shell_temporal_nlo`).
- Add periodic Hill Feshbach–Schur elimination (`eliminate_hill_samples`), associative Wiener-chaos binary elimination trees (`ChainEdgeFactor`, `eliminate_chain_tree`), nonperturbative Lyapunov–Schmidt relaxed reduced-action crossover quadrature (`relaxed_reduced_action_integral`, `EckartSoftModeModel`, `CoupledSaddleSoftMode`), and the reproducible `si_transfers` verification driver.
- `log_jet::chaos_norm_sq` gives the Gaussian second moment of a Taylor-form polynomial from its Wiener–Hermite chaos kernels, and `log_jet::compression_bound` certifies how far a compressed jet can move the NLO coefficient, `e2 + ½ e1 (‖P‖ + ‖P̃‖)`, a bound that adds over the truncations of an elimination tree.

### Fixes

- The Hill route takes an accepted cosine orbit on to a hundredth of the action's residual target, or to the residual floor of the surface, before it reads the fluctuation determinant. The residual stop bounds the action at second order, but the determinant moves at first order in the orbit error, and the chord Newton that reuses one factor per cosine level contracts linearly, so it can stop just inside the target. Only the returned orbit is converged this far, after its tail trim; on H + CH4 this costs one residual sweep, 33 forces, at 300 K and 150 K.
- The carried-curvature cold route takes its orbit a hundredth below the action's residual target, by surface Newton, before reading the fluctuation determinant. The determinant moves at first order in the orbit error, and a carried orbit that stopped just inside the action target could miss its reported bar: on the pre-CODATA 50 K proton, `ln κ` was off by 1.6e-4 against a bar of 5.6e-5. When that extra Newton step is rejected, the route falls back to the surface route as it does at other branch points.


## spectral-instanton 0.7.0 (2026-12-10)

### Features

- `GreenTransfer::new_constrained_hill` factors a cyclic Hessian bordered by collective gauge columns with a signed Schur complement, returning the projected log determinant and inertia from the same elimination. `contract_factored_sites_tt` and `contract_radial_pairs_tt` contract the cubic sunset through a tensor-train prefix with a truncation bound, and `FactoredSite::from_hessian_jets` builds the cubic carrier from d directional Hessian derivatives per site.
- `InvertedBarrier::from_orbit_moments` inverts an orbit family that also carries the first time moment of a signed coordinate. Each branch is placed at the midpoint plus or minus half the width, both Abel inverses of the family, so no square root and no symmetry threshold decide the side of each slope. A family whose moments do not give two monotone branches is refused, and the curvature integral is reported as an independent residual.
- `feshbach::eliminate` removes the high modes of a symmetric operator by a truncated Neumann resolvent about a positive diagonal reference and returns deterministic bounds on the resolvent, the retained Schur complement, its inertia, its inverse and both log-determinants. The bounds include the coupling between high and retained modes.
- `log_jet::LogJet` carries the cubic and quartic log polynomials of a Gaussian fluctuation integral and integrates out any block of variables exactly: the odd part becomes its conditional mean and the even part gains half the conditional variance, which stays quartic. Eliminating blocks in sequence gives the same NLO coefficient as eliminating them together, and the determinants compose.
- `si-cbe-ring` computes the H + CH4 bead reference ladder with Hessians from the forward-mode jet of the analytic gradient, and brackets the limit with the even-power tail.
- `soft_mode` gives the effective quartic of a soft direction after its hard modes relax, `Q − 3 cᵀH⁻¹c`, and the exact log of the plane integral of `a r²/2 + b r⁴/4`, finite through `a = 0` and on the unstable side, with a log-safe `erfcx` for every finite argument.


## spectral-instanton 0.6.1 (2026-12-10)

### Features

- The coupled Eckart–Morse oracle propagates its energies in parallel and sums them afterwards in panel order, so the record is bit-identical at any thread count and a refusal names the first failing energy. The full `si-acc1x` record takes 316 s on 16 cores.


## spectral-instanton 0.6.0 (2026-12-10)

### Features

- `GreenTransfer` contracts the quartic, tadpole and sunset sums of a block cyclic tridiagonal Hill operator in a covariance gauge whose transfers have norm at most one, so the prefix never grows on a stiff orbit. The anchor node and any signed low-rank border join as extra columns, and `contract_chunked` splits the chain into pieces contracted in parallel and joined exactly. `forced_orbit_laplacian` checks that the Laplacian of the Hill log determinant along forced orbits is the quartic minus tadpole minus sunset sum. The `si-green-transfer` driver times it against the chain length and the thread count.
- `GreenTransfer::contract_radial_pairs` contracts a chain whose vertices are radial pair terms `f(|x_i − x_j|²)` through the pair covariance and response, with the cubic vertex as five exact signed cubes per pair, so the local `d³` and `d⁴` tensors are never formed. A chunked piece moves its suffix through the factored vertex, every mode product acts only on the leading `d × d` block of the transfer, and the constructor is linear in the chain length: on 16 cores the contraction of 32768 nodes takes 0.23 s against 8.5 s for the first one-pass version.
- `NormalForm::thermal_trace` and `thermal_ratio` sum every transverse occupation of the block thermal transform in closed form.
- `matched_molecule` runs the matched thermal transform on a molecular surface at leading order. `pes_normal_form` builds the saddle normal form from central differences of exact Hessian–vector products extrapolated in the step, and `LeadingPrimitive` inverts every orbit of a bounce family through the stationary point of the energy integral, with the transverse partition function divided out at the canonical `τ`. The `si-matched-cbe` driver runs it on the H + CH₄ surface from 200 to 460 K.
- `saddle_thermal_form` keeps the purely transverse cubic out of the generator and adds its second-order thermal effect through the imaginary-time Duhamel integral, so a 2:1 transverse resonance, exact or near, enters the block thermal ratio as a finite term. Away from resonance it equals the eliminated form.

### Fixes

- Tests that pinned exact bits of values computed through BLAS now compare in units in the last place, or relatively where the value is a small difference, so they hold across BLAS builds.
- The coupled Eckart–Morse oracle extrapolates its step on two levels, integrates in energy on Gauss–Legendre panels cut at the channel thresholds, and carries 16 channels against 12 and 240 grid points against 180. Its uncoupled row now meets the closed-form Eckart factor to 9e-9, and `eckart_morse_adiabatic_ln_ratio` is the exact wide-coupling shift: channels closed in the reactant carry no flux, which the ratio of Morse partition functions had counted, 1.7e-4 too high in `ln κ`. The oracle reaches that limit as `1/σ_e²` to 9e-8.
- The high-frequency symbol tail of the chirped Hill determinant uses the full projected perturbation at each node: its off-diagonal entries enter at second order and were dropped. `symbol_tail` sums it exactly through Hurwitz sums with no peel count, no cutoff on the symbol and no difference step, and refuses a shifted symbol that is not positive instead of skipping it. `euler_maclaurin_wkb_tail` and `euler_maclaurin_wkb_tail_order3` are removed.
- `symbol_tail` sums the regularised orders above `L` as a series over words in the perturbation, with every word of fewer than `m` letters `A` removed by a recurrence and the scale `‖A‖^m` kept apart, and stops on a majorant of all remaining terms. The previous series stopped at a coefficient that vanished, and the difference of the spectra of `B` and `B + A` returned a positive order-2 tail for a small perturbation.
- The sector determinant certifies an extrapolant whose diagonal gap stalls or leaves the geometric series under the rounding floor set by the conditioning of the sector products and the Lebesgue constant of the extrapolation set, with that floor as its bar, as long as the floor stays inside the rate certification bar. The proton barrier at 50 K now returns a rate there instead of refusing.


## spectral-instanton 0.5.0 (2026-12-10)

### Features

- Add `matched_thermal`: the deep aggregate primitive plus the regular part of the block thermal transform, with the crossover poles removed by exact Laurent algebra. On the Eckart barrier and on a separable transverse channel sum it converges at second order in ħ through τ = 2π/λ. `first_amplitude` inverts a canonical first-order coefficient onto the microcanonical amplitude.
- Add `projected_nlo`: the first correction in ħ on a finite chart. Polarization of directional gradient jets gives every Wick term in r² + r calls, and no third- or fourth-derivative tensor is formed. A negative mode enters the contraction when its Morse index is declared. The kernel refuses jets from finite differences, from Hessian-vector products alone, or from a surrogate mean nobody requested. `SampledAction`, `PinnedBasis` and `BoundaryChart` pull the jets back through a chirped spectral path with pinned dividing-plane endpoints.
- Add `reaction_measure`, `scattering_composition`, `resonant_blocks` and `semiseparable`: Gauss and left-Radau rules of the reaction measure that bound the partition function from below and above at every temperature, the Redheffer product of flux-normalized scattering blocks with its phase-averaged resistance law, the block-trace transmission and thermal coefficients of degenerate transverse blocks, and an ordered prefix contraction of the arc loop integrals that is linear in the number of time samples.
- Add `saddle_normal_form`: the resonant quartic normal form of a saddle from its third and fourth derivatives, with the Moyal constant and Weyl ordering. A cubic resonance is refused. A 1:1 transverse coupling is reported and left out of the block traces, where it vanishes. On a coupled three-dimensional potential the blocks reproduce full quantum scattering to 0.0092 % at ħ = 0.03.
- Add the `si-nlo-evidence` binary. One run prints a JSON record of every check on the new kernels, from the projected first-order term to the matched thermal transform.
- The dense Hill step factors in place by Bunch-Kaufman LDLᵀ and reads the negative count from the pivot blocks by Sylvester inertia, with no eigensolve and no copy. On one Genoa node the serial H/Ta(110) orbit drops from 2.148 s to 1.374 s, and the results stay bit-identical to the serial baseline.


## spectral-instanton 0.4.5 (2026-12-08)

### Features

- Add `chirped_hill`: chirp schedules for the half orbit (uniform, centred and barrier sinh, and the deformed-cosine sinh sweep), the chirped cosine Hill fluctuation operator with its Euler-Lagrange residual and a Lobatto aliasing check, a desingularized turning-point quadrature, deep-tunnelling endpoint tails, and the fixed-energy Goswami factor with its action-period consistency check.
- MPFR intervals enclose a CoupledWell Chebyshev Hessian-vector sample, and a Bernstein remainder sizes the degree. A non-finite input or result is refused. The determinant certificate is not in this change.


## spectral-instanton 0.4.4 (2026-12-07)

### Added

- Documentation chapter `docs/src/gpridge-abi.md` (wired into `docs/src/SUMMARY.md`)
  covering `TheochemUI/gpridge` C ABI `1.18–1.26` integration, `use_hssvd_backend`,
  checked batch Hessians (`hessian_batch`), and exact Hessian trace variance
  (`hessian_trace_variance`).
- Runnable synthetic anharmonic dimer example
  `crates/spectral-instanton/examples/gpridge_batch_hessian.rs`
  (`required-features = ["gpridge"]`), measured dataset
  `docs/measurements/gpridge-abi-126.tsv`, plotting script
  `scripts/make_gpridge_abi_figure.py`, and figure
  `docs/src/figures/gpridge-batch-hessian.{svg,png}`.

## spectral-instanton 0.4.3 (2026-12-06)

### Fixed

- Added trailing ABI 1.18+ field `use_hssvd_backend: c_int` to
  `gpridge::GprModelConfig` matching `gpr/capi/gpr_optim_c.h`.
- Fixed 11-argument FFI signatures on `ModelMeanHessianBatchChecked` and
  `ModelHessianTraceVarianceChecked` (ABI 1.20–1.26) and verified live against
  `libgpridge.so` (`36/36` `gpridge::tests`).
- Replaced hardcoded Debian `/lib/x86_64-linux-gnu/libc.so.6` test path with
  portable `"libc.so.6"`.

## spectral-instanton 0.4.2 (2026-12-06)

### Fixed

- `acc1x::converged_1d_scattering`: referenced the thermal rate exponent to the
  reactant asymptote `v_left` rather than `max(v_left, v_right)` so endoergic
  barriers compute the exact forward thermal rate in the public API.
- `si_goswami_factor.rs`: updated module documentation comment to name the
  implemented `lorentz2` family (`(1 + x²)^{-2}`).

## spectral-instanton 0.4.1 (2026-12-06)

### Changed

- Removed the empirical `w_c = 2.5` linear-Voros cutoff (`below_voros_linear` /
  `log_flux_voros_linear` / `log_g_voros_linear`) from `goswami_factor` and
  `si-goswami-factor`; all thermal Goswami factors are now strictly
  zero-parameter (`G` and conformal/drift `G_dyn` via `rgmin::laplace_quad` `v1.1.1`).
- Replaced hardcoded Boltzmann energy cutoffs and inversion tolerances in
  `goswami_factor.rs` and `chirped_hill.rs` with `f64::EPSILON`-derived bounds
  (`-f64::EPSILON.ln() / beta`, `64.0 * f64::EPSILON`) and the exact two-moment
  sextic ratio `(5/16)/(1/128)`.
- Upgraded `rgmin-laplace` pin to immutable release tag `v1.1.1`.

## spectral-instanton 0.4.0 (2026-12-06)

### Architecture & Refactoring

- Removed the crate-local `dynamic_goswami` module (`1,056` lines of generic
  1D Laplace, quadrature, PSIS, slice MCMC, and bridge sampling) and delegated
  all Laplace-anchored integration directly to `rgmin::laplace_quad` (`rgmin`
  `1.1.0`), keeping `spectral-instanton` focused strictly on periodic-orbit
  spectral instanton physics and the conformal/drift `effective_w2_dynamic`
  resummation.
- Re-exported `rgmin::laplace_quad::{DynamicTier, LaplaceQuadEstimate, LaplaceQuadOptions}`
  from `spectral_instanton` and migrated `DunhamFactor::dynamic` and
  `si-goswami-factor` directly onto `LaplaceQuadEstimate`.

### Documentation & Examples

- Added runnable example `crates/spectral-instanton/examples/goswami_eckart.rs`
  benchmarking symmetric Eckart (`α = 12`, `T_c = 300 K`) rates across
  crossover and deep-tunnelling temperatures.
- Added the mdBook background chapter `docs/src/goswami.md` (linked in
  `docs/src/SUMMARY.md`) with multisystem comparison figure
  `docs/src/figures/goswami-multisystem.{png,svg}` and plotting script
  `docs/scripts/plot_goswami_multisystem.py`.

## spectral-instanton 0.3.0 (2026-12-06)

### Features

- Added the zero-parameter conformal/drift Padé-[1/1] second quantum period
  `effective_w2_dynamic(w2, w2_top)` to `goswami_factor`, exact through
  `O(ħ²)`, identical to `W_2` on parabolic and Eckart barriers, and reducing
  deep-tunnelling (`ρ = 3`) Gaussian overshoot by 20.2× (`α = 12`) and 10.9×
  (`α = 6`).
- Extended `si-goswami-factor` Cap'n Proto serialization (`SpectralBench.capnp`)
  to emit Laplace, PSIS `k̂`, ESS, Bridge RRMSE, posterior mode/skewness, and
  adaptive tier diagnostics across all 8 physical barrier families.

## spectral-instanton 0.2.0 (2026-11-29)

### Features

- A cold-ladder prefix can be sealed in an SICD file. Reading it refuses a bad checksum, a different model or system, and a non-finite stored rate. An overflowing cold seed width is a separate refusal from a coefficient buffer of the wrong length.
- A mapped orbit is enriched until its phase eigenvalue lies under the kernel floor, the potential's null space is the invariance count, and a pitchfork is continued from the roots of the reduced bifurcation equation. Above the crossover the rate uses only the harmonic transmission.
- A one-dimensional free molecule, a periodic cell, or a pure translation supplies the cold translation count. Dimension three stays on the ColdSystem frame, which already certifies linear rotors and periodic cells. A free molecule in a declared dimension other than one or three is refused once two atoms are separated, because that geometry has a rotation.
- A rigid generator is omitted only when the Cartesian gradient is invariant and its Matsubara residual lies under the next kept eigenvalue, and that span is projected before the floor test. An index-0 orbit is refused. The cosine march starts just below the crossover, steps only toward lower temperature, and returns the reason when a step is not accepted.
- A temperature below 8 K is continued from the converged 8 K orbit, and a rigid motion is removed only when the gradient ladder says the potential is invariant under it. The Stark–Werner sources are vendored with their checksums; an HTTP error from the archive fails the test, and only an unreachable host is skipped.
- An opt-in Takahashi--Imada finite-bead action evaluates stationarity and the matching fluctuation operator from rgpot gradients and directional products, while unsupported Suzuki and Chin compositions return typed refusals.
- Below 8 K the residual floor is the force noise times the Jacobian condition, and the period slack is the gap that moves the residual by less than that floor. A shortened Newton step is kept while the residual falls, and the map parameter scales with the period so the cold kink stays resolved.
- CPMD job frames are written by readcon-core's ConFrameWriter.
  The readcon-core pin stays at 17d1a1e2 until the v0.24.0 tag is cut and its CI is green, and then the pin moves to that tag.
- Each timing record names the commit of code/si, whether its tracked files differed, and the versions of the interpreter and array libraries.
- Every size in code/worked_eckart.py follows from the decay rate of the closed-form orbit and the machine epsilon.
  Both Newton loops run to the rounding floor.
  The exterior pair sum of the Hill determinant is a closed form, so the example runs in seconds.
- Golden-rule instanton rates for a constant diabatic coupling, with a piecewise spectral orbit, signed fluctuation determinants, and the inverted regime.
- Molecule log κ keeps the saddle vibrations and the rotational inertia, and a cold orbit that the uniform cosine Newton rejects is marched in the sinh-mapped basis instead of being scored unconverged.
- One `rate(pes, saddle, minima, temperatures)` entry for any potential, from above the crossover down toward 5 K, with the certified cosine-tail stop and the tangent Jacobian.
- Spatial shares use linkcell's Hilbert partition, halo, and halo width.
  The local Skilling key and cell dilation in domain.rs are gone.
- Stark–Werner F+H2 is fetched by checksum at build time and differentiated through its three distances, so the bent stationary point is index 1 with six rigid zeros. A pitchfork step holds the bend amplitude and frees the period, which is pseudo-arclength through the bifurcation rather than a fixed-temperature Newton step.
- The Hill assembly can leave rigid modes in the curvature or project them out, selected by one flag, and an orbit is scored only when its projected action gradient is under 1e-6.
- The Hill determinant omits the phase mode and the rigid motions counted from the geometry, and only when each omitted eigenvalue is a numerical zero on the scale of the spectrum. A kept eigenvalue on that floor is refused as a near-bifurcation. A branch pair found past that point contributes its symmetry number.
- The Hill kernel is the eigenvalue each rigid column overlaps, so a truncated column residual no longer leaves those zeros in the F+H2 determinant. A pitchfork step that has already converged is kept when a longer cosine basis leaves the Newton basin.
- The cold Hill window is extended by a block-banded factorisation until a doubling of the determinant is under 1e-3. A degenerate negative pair is continued in the plane of its two eigenvectors.
- The cold mapped residual is scored on a grid where the quadrature of the gradient roundoff lies under the convergence gate, and a march that leaves the index-1 sheet is reseeded from the crossover.
- The crate builds on maryada 0.2.1 and rustc 1.89; maryada's exp, log, tanh, cosh and sinh enclosures are now tighter.
- The directory code/si contains the drivers that write the H + CH4, Eckart and double-well records.
  The script code/si/pes/build.sh compiles the surface.
- The driver code/si/src/retime_block.py times the spectral calculation, the bead methods, the Eckart barrier and the double well in one interleaved block of fresh processes.
  The median of the six sorted times is the mean of the 3rd and the 4th, and the record stores the type-7 interquartile range.
- The driver code/si/src/retime_costs.py times the temperature curve, the malonaldehyde spectral run and the block-Thomas factorization at 128 beads together, as fresh processes.
  Ice rows print a type-7 quartile gap, and the 128-bead median takes the place of the unfinished 342 s pass.
- The driver code/si/src/run_h2h.py runs the ring-polymer head-to-head on one thread.
  It writes data/h2h-analytic.json with the host block of every other record, the order statistics that bound each median, and their coverage.
- The driver code/si/src/run_malo.py finds the malonaldehyde instanton at 100 K from the saddle with orbit.find_instanton and writes data/malo-spectral.json.
  It uses the GFN2-xTB surface of the bead ladder.
  Each geometry is one unbatched dxtb call, and the calls of one evaluation run in one single-threaded process per core.
- The driver code/si/src/run_malo.py writes one line to stderr for each evaluation, with the elapsed time, the number of geometries, and the derivative order.
- The fluctuation series gains a Borel-Laplace enclosure, `Series::prove_borel`: the Borel transform of the double-well and Eckart top series is a Stieltjes function by an explicit positive measure, so the Laplace integral of its S-fraction convergents encloses the factor from the same coefficients, 5 to 623 times tighter than the direct S-fraction at equal coefficient counts, measured on the double-well and Eckart toy tops only. `Series::borel_bracket` is the conditional form. A kit and a measurement record the Borel-Pade-Laplace resummation of the exact-Eckart hbar series.
- The golden-rule mode bar is the certified cubic remainder of the computed rate, and a slower or flat step is a typed refusal.
- The golden-rule prefactor reads a smooth nonzero coupling at the hopping point, including a third rgpot scalar, and refuses a zero. A constant coupling is unchanged.
- The mapped series stops when the omitted eigenvalues agree under refinement. A resonant saddle block no longer blows up the Newton–Krylov preconditioner, and a pitchfork is declared only for a physical near-equal pair.
- The module code/figstyle.py sets one theme for every figure, and code/make_figures.py draws the timing, worked-example and structure figures.
- The module code/si/src/orbit.py solves every orbit with full Newton steps, a start from the saddle, continuation in beta and stops derived from the machine epsilon.
- The phase eigenvalue is removed by its overlap with the orbit velocity, not by an eigenvalue-size floor. A pitchfork step displaces along the new negative eigenvector by the normal-form amplitude and continues only when that orbit is index 1. The kink–antikink weight is ln(J/√(2π)) plus the integral of exp(−ΔS) over the separation, and only when the mode scales as 1/nq² and the peak velocities have opposite sign.
- The rate driver writes the code commit, the library versions and the host into its record, as every timed driver does.
- The script code/build.sh builds the manuscript and the Supporting Information until their cross-references settle.
- The script code/make_figures.py sets the limits, ticks and label positions of every figure from the plotted records.
  The malonaldehyde panel of the convergence figure reads data/malo-spectral.json.
  The structure panels draw the 64-cosine orbits that the recorded runs saved.
- The script code/make_numbers.py prints the malonaldehyde factor from data/malo-spectral.json.
  The settings table lists every recorded Newton solve.
  An exact Mann-Whitney table compares the timings of each method with the spectral runs.
  The ranks and the coverage of the timing intervals come from data/h2h-analytic.json.
  Each rate of the worked example is the slope between the two sizes on either side of the tolerance.
  The ring lists of the bead tables come from the records.
  The script checks each statement of the text about the record blocks, the threads and the repeats against the records.
- The script code/make_numbers.py writes every printed number, table and CSV file from the records.
- The script code/si/src/check_malo_saddle.py rebuilds the stored malonaldehyde Hessians at their geometries and writes their largest element differences and the sinh sum of the saddle to data/records/malo-saddle-hessian.json.
- The script code/worked_eckart.py solves the worked Eckart example of the manuscript and writes data/worked-eckart.json.
- The struct PrefactorLimit carries an optional node ceiling for the adaptive Hill prefactor grid, and its default leaves the grid uncapped. A finite production_prefactor or kink_prefactor returns the bits it returned before, and a non-finite directional roundoff returns SiError::NonFinite.
  The functions production_prefactor_with_limit and kink_prefactor_with_limit take that limit, and they return the new error SiError::GridCeiling, which names the requested node count and the ceiling, when a refinement would pass it.
  The flag --nq-max of si-gpridge-cpmd sets the ceiling for the shooting prefactor, for each rung of the CPMD ladder, and for the shared CBE climb, and a ceiling of zero is refused with exit code 2 before the output directory, the saddle or the engine is touched.
  It does not restore unwrap_or(64) and never returns a coarse determinant.
- The zero-mode factor is counted once. A seed that falls back onto the saddle or leaves index 1 is rejected, and its amplitude is the cubic root along the unstable mode. A collinear cold orbit whose bends leave index 1 is refused when no bent branch exists. F + H2 is the London surface passed to the same rate call.
- Timing records list the CPU cores each run was allowed to use.
- `ColdPreconditioner::NodalHessian`, selected through the new entry point `cold_ln_kappa_with_preconditioner`, preconditions the cold orbit's Newton-Krylov solves with the absolute value of the orbit's own Jacobian, assembled from the Hessian at every node: `d` products per node, or `d - 6` on a nonlinear molecule, whose rigid columns come from the gradient. `ColdOptions` and the existing entry points are unchanged and use the saddle blocks, so no default result moves (bit-identical on Netlib and OpenBLAS at every row measured). The accepted corrections, and so the step and force counts, can differ between the two preconditioners; the rate is certified by its own bar under either. The operator is refused with a typed error when a physical eigenvalue is not above `n * eps * ||A||_2`, the conventional rank tolerance, with the norm taken from the operator's own eigenvalues. It spends fewer total products than the saddle blocks on the coupled well at 150 to 50 K and on H+CH4 at 150 and 100 K, and more on H+CH4 at 300 K (19.0 percent) and on malonaldehyde through the rgpot XTB engine at 250 and 200 K (27.3 and 26.7 percent with Netlib), so it is opt-in per system. A linear molecule has five independent rigid directions and costs `d` products per node.
- `GpCurvaturePes::with_refit_policy(RefitPolicy::Judged { sigmas })` and `si-gpridge-cbe --refit judged --judge-sigmas Z` are an opt-in alternative to refitting on every batch. After the first fit each new row is judged, in order, against the posterior that holds the rows before it (the energy and every gradient component within `sigmas` posterior standard deviations of the mean, from `gpr_model_predict_batch_checked`), and an explained row is appended at the fitted hyperparameters with `gpr_model_append_fixed_checked`. A contradicted row, a posterior that cannot take an append (the HS-SVD posterior of the default model refuses with `GPR_ERR_UNSUPPORTED`) or a variance that cannot vouch for the row refits cold on every row. The policy is gated with `gpr_abi_check(1, 13)`, so a library that does not publish the append is a typed error. The default stays `RefitPolicy::Cold`.
- `NewtonIterate` reports each correction in two more norms, `state_step_norm` (`‖α δc‖₂` in the units of the coefficients) and `weighted_step_norm` (`‖α M^{1/2} δc‖₂`).
  It names the Krylov method that solved the step in `krylov_solver` and gives `krylov_final_relative_residual`, which is `None` where no Krylov iteration ran instead of zero.
  `KrylovSolver::Fgmres` names the flexible GMRES that the bordered cold step runs when its `BorderedSolver` sets a preconditioner or a restart.
  The `NewtonHistory` trait reads these as columns, and `ColdRate`, `CbeLnKappa`, `CoupledLnKappa`, `CoupledSolve`, `Instanton` and `TemperatureClimb` return their records from `newton_history`.

  `NewtonIterate` is now `#[non_exhaustive]`, so code outside the crate reads it and cannot build it with a struct literal.

  A cold step whose recycled start already meets the forcing term records the residual and right-hand side norm of the recycled correction, where it recorded zero, and reports no Krylov solver.
- `Pes::taylor_jet` returns interval enclosures of the exact Taylor coefficients of a surface along a line, and refuses with a type on every surface until the rgpot-core Taylor jets are released and pinned. `fluctuation_jet` contracts those jets over a weighted field, `Series::from_jet` turns them into a fluctuation series that stops where an enclosure contains zero, and the S-fraction enclosure is `Bracket::Proven` only with a Stieltjes witness and `Bracket::Conditional` otherwise. `Series::from_coefficients` accepts an externally computed series.
- `cold_asymptotic_ladder` is an opt-in dilute-kink ladder. Its tail frequency is the soft mass-weighted reactant mode along the approach. A cosine doubling past the cosine limit is a refusal, and the cosine gate returns `CosineGate` instead of an uncertified rate.
- `hvp_tower_from_force` is one-dimensional and refuses any other number of coordinates. `eckart_pinned_correction` evaluates the thermal correction of Dušek, Lawrence and Richardson, arXiv:2509.01454, for that one coordinate. HTML (11) is `Γ_1 = Γ_x + Γ_t − Γ_r` and HTML (12) is `k_inst,1 = k_inst,0 [1 + ℏ Γ_1]`. The spatial diagrams are (35a–c), including the flux prefactor (35c). The temporal diagrams are (36a–c), converted by the Cauchy–Riemann relation (37). The imaginary-time period is `βℏ`, so the orbit, Hessian, diagrams, crossover and leading rate follow that period. The one-dimensional scattering reactant term is identically zero. A non-positive eigenvalue of the pinned fluctuation operator is refused. Appendix C tests (80c), (80d) and (80e); (80b) is the leading rate. `action_diagrams` remains the kink collective-coordinate contraction and is not those formulas. `gamma2` still refuses to certify the sum as a rate.
- `jacobi_orbit` solves the periodic orbit at a prescribed energy with the period as an unknown, by Newton on the symmetric bordered Jacobi system with MINRES, for any `Pes`. `cold_ln_kappa_jacobi` reaches a temperature by Newton in the energy and returns the unchanged scorer's certified rate at the orbit's own period, with the move to the requested temperature as a separate `PeriodTransfer` estimate that carries no bar. Both are opt-in; the default cold path is bit-identical.
- `si-gpridge-local` (feature `gpridge`) computes the cold rate from a gpridge surface refined by true points along the instanton orbit, and it is a cost result, not a speed-up.
  The loop reports `converged` only after a true-engine validation pass: the true engine corrects the settled orbit and recomputes `ln kappa`, the two rates must agree to within the bar, and the true engine's rate is the one reported.
  A pass that disagrees adds its true points to the fit and the loop goes on; after `--max-validations` passes it returns `SiError::ValidationRefused`, never a rate.
  On H + CH4 at 300 K (six runs per BLAS) the validated stop is within 3.3e-7 of the direct engine's `ln kappa` with 227 true forces and 10608 true Hessian products for the default `conservative` criterion (453 and 30779 with `--acquire energy-scale`), against 827 and 5997 direct, validation included.
  It takes about 540 times the direct wall with OpenBLAS (286 s against 0.53 s) and about 850 times with Netlib for the default criterion, and about 200 times for `energy-scale`.
  Without the validation the `energy-scale` rate was 3.18e-4 (OpenBLAS) and 1.87e-4 (Netlib) from the direct engine's and was reported as converged.
  On H + CH4 at 150 K and 100 K and on the proton well the loop did not settle in the measured runs, so no rate was reported and no validation was reached.
  A rate whose fluctuation curvature would come from gpridge Hessians the model was never trained on is refused with `SiError::UntrainedCurvature`, and a surrogate solve that exhausts its round budget stops with `SiError::BudgetExhausted`.
  The measured numbers, as a CSV with the hashes of the raw logs, are in `docs/measurements/gp-local-cost.md` and `docs/measurements/gp-local-cost/run6/`; they were measured before the series was moved onto the current develop and were not repeated there.
- `si-uniform-crossover` evaluates Lawrence's erfc connection through \(T_c\) for the symmetric and asymmetric Eckart barriers.
- `symmetric_eckart_rate`, `asymmetric_eckart_rate` and `eckart_morse_rate` add the order-ħ instanton correction on the full fluctuation operator, with the cumulant `exp(Γ₁)` beside the linear factor. A non-converged transverse jet and a near-crossover action deficit are `Acc1xRefusal`.

### Fixes

- A Gamma2 certificate request is refused. The Richardson bead step remains a diagnostic and is not added to a rate, because observed gaps do not bound the Matsubara tail. `si-gpridge-cpmd --gamma2`, `--gamma2-proton`, and `--gamma2-cbe` no longer print a per-temperature Gamma2 JSON record. A multi-temperature run exits 2 at the first Wick diagnostic.
- A cold continuation step that falls below the resolution of the branch is refused with the typed `SiError::ColdContinuation(ContinuationFailure::StepBelowBranchResolution { step, beta, cosines })` instead of a free-text `SiError::Runtime`. The step, the β reached and the cosine count are fields, so callers match the variant and not the message. The CoupledWell 450 K row, just below the crossover, is pinned against the pure-mpmath Gel'fand-Yaglom referee for both the default and the strict route, and the referee's negative-mode bracket is a helper in `proton_gy_referee.py` that the 450 K script calls directly.
- A cold-ladder resume keeps a refused rung and rewrites the checkpoint after every new station. A recycled rung uses the caller's strict flag and the seed's chirp map. A tangent rung uses the caller's strict flag and refits on the caller's chirp map. An SICD file CRC covers the version word plus the payload, and its temporary file is created exclusively.
- A converged orbit whose Morse index is not one is refused with the typed `SiError::Index` on the public cosine, Hill, and CBE routes. A surrogate pass above the true residual tolerance is not certified: the caller falls back to the direct solve, or refuses, instead of turning that pass into an index error that skips the fallback. A zero-mode count mismatch, `SiError::ZeroModes`, is a morse-index refusal. A kept primed pivot inside the eigensolver roundoff band is an unresolved Morse index, and the reported Hill product counts include the Morse-certificate Hessian products.
- A log-derivative step, energy, curvature, or Morse width that is not finite is refused, and the march does not return a probability for a step that fails to advance.
- A mapped continuation that is refused no longer fails a temperature the cosine series then converges. Muller-Brown at 20 K in a sweep to 5 K again returns its rate.
- A non-finite instanton action deficit is `Acc1xRefusal::NonFiniteDeficit`. On the asymmetric Eckart row the linear and cumulant corrections are unresolved within the summed oracle bar.
- A non-finite right-hand side or operator product is refused with `SiError::NonFinite` by MINRES, the open GMRES, the restarted GMRES and the bordered cold solve.
  MINRES returned `Ok` with a NaN iterate, the open GMRES a singular-Hessenberg `SiError::Runtime`, and the restarted GMRES `Ok` with a zero step.

  `projected_residual` now returns a `Result` and refuses a non-finite residual entry.
  The non-finite action residual, step and norm refusals of the temperature climb, the cosine Newton and the coupled-well Newton are `SiError::NonFinite`, where some were `SiError::Runtime`.
- A projected-column log-determinant bound is summed into the certified sector bar, a column build refuses a generation restart past its cap, and a positive column defect on the Fairgrieve-Jepson route is refused rather than omitted.
- A sector-determinant gap is certified only when the last three successive gap ratios are each below one, with the largest of them charged to the geometric tail; an open-segment value held at level 2 or 3 is charged every later gap in full, and a sector refusal inside the local-GP loop is recorded instead of ending the run.
- A strict fixed-beta refusal now reports a Morse index only after the residual has reached its own convergence bar. A nonstationary predictor or intermediate Newton iterate keeps the typed runtime refusal, while a converged noncontracting point runs the nested Morse classification.
- A surface that returns no gradient for a gradient batch, or no Hessian for a Jacobian batch, is refused by the Galerkin residual and by the Cartesian L-BFGS steps, instead of being read as zeros.
- A terminal fixed-beta jump whose first Newton step does not decrease the merit is now rejected with the trust radius reduced, as a rejected arclength step is, and the continuation retakes it in shorter rungs. It returned `SiError::Runtime("fixed-beta Newton did not decrease the merit")` before, which ended the solve, so a `Runtime` error becomes a retry here. The rejection is counted in `ColdRate::rejected`. The seeded ladder route still returns an error when its single fixed-beta corrector is rejected.

  No measured saddle-block default row moves: proton 150, 100, 50, 20, 10 and 5 K and CBE 150, 100, 50 and 40 K return the same Newton, product and force counts and the same rates and refusal classes with and without this change, on Netlib and OpenBLAS. The path is reached on the default solve only where a terminal jump stalls, which none of these rows does.
- An arclength rung that corrects to a beta beyond the target is dropped, and the step is retaken as the terminal jump from the last branch point. Such a rung was refined with cosine doublings at a beta that is not wanted, and the terminal step then ran backwards from it. The dropped rung is counted in `ColdRate::rejected`, which therefore also counts overshoots. This changes default-path results where the overshoot occurs, and no row whose rungs stay below the target moves.

  Moved rows, saddle-block default, Newton steps / orbit products / total products / forces at the raw temperature:
  proton 100 K goes from 35 / 32488 / 35900 / 4424 to 36 / 22707 / 26119 / 3007, and its rate moves by 6e-10 at the pre-CODATA temperature (3e-10 at the raw one) against a bar of 5.4e-5;
  proton 5 K goes from 79 / 293585 / - / 33157 with a sector-extrapolation `SiError::Runtime` to 80 / 294039 / - / 29700 with an `SiError::Index` refusal. Neither returns a rate. The orbit sits at a near-zero eigenvalue of the projected index, so which refusal is returned is not a property of the row;
  malonaldehyde 200 K (GFN2-xTB, measured on the previous base commit 42a8d26b) takes 2 more Newton steps and about 1.5 percent fewer total products and 2.5 percent fewer forces (16 / 2516 / 12782 / 951 to 18 / 2325 / 12591 / 927), and its rate moves by 2e-7 against a bar of 5.3e-5.
  Proton 150, 50, 20 and 10 K and CBE 150, 100, 50 and 40 K keep their counts, rates and refusal classes on Netlib and OpenBLAS. Malonaldehyde 250 and 150 K and H+CH4 300 K were measured on the previous base commit and keep their counts, up to the 1e-11 reproducibility of the GFN2 surface; malonaldehyde 100 K did not finish in either build.
- Both crates build on a clean machine. The rgpot unit constants are pinned in source at rgpot `d8b35c25`, so no build script searches the cargo git cache or compiles a C++ probe, and `generic-pes-rate` has no build script. The H + CH4 surface library is built only with the new `cbe-surface` feature, into `OUT_DIR`; the library, the research programs and the tests find it at run time (`SPECTRAL_INSTANTON_CBE_LIB`, the feature build, `build/libcbe.so` above the working directory, or beside the executable), and tests that need it are ignored without the feature.
- Correct benchmark ladder restarts, constants, and accuracy reporting.
- Every PDF carries SOURCE_DATE_EPOCH as its creation date, so a rebuild reproduces SHA256SUMS.
- The Eckart–Morse oracle bar includes `β` times the DVR ground-state miss, and a certified `ln κ` whose summed bar exceeds the certification line is `Acc1xRefusal::UncertifiedRateBar`.
- The H + CH4 reactant converges to the rounding floor of the analytic gradient, with the incoming hydrogen at a distance set by eps.
- The binaries that parse their own command line refuse a flag they do not read, a valued flag with no value, and a stray positional argument with exit status 2, instead of running the default; `si-goswami-factor` also refuses an unknown family name.
- The chirped cold solver no longer assigns a Morse sign to eigenvalues within
  its scale-aware dense-eigensolve rounding allowance. Such rows return a typed
  `UnresolvedMorse` refusal with the measured tolerance and smallest eigenvalue.
- The closed Hill tail of `hill_log_ratio`, the saddle `ln(2 sinh)` sums of `ts_terms`, `si-gpridge-cpmd` and `si_lineb_2018`, and in `generic-pes-rate` the transverse sum of `rate`, the closed Hill tail and `harmonic_exact_log_q` stay finite for a stiff mode at low temperature, where `sinh` overflows. Where `sinh` is finite the Hill tail is unchanged to the bit.
- The deterministic Gamma2 correction now encloses Ritz and reduced-Green arithmetic, evaluates the cubic sunset with a high-Fourier bound, labels discretization refinements as estimates, and returns typed refusals for unbounded collective-mode deflation.
- The driver code/si/src/run_malo.py takes the saddle Hessian from code/si/data/malo_saddle.npz, the one every ring of the bead ladder uses, in place of a rebuild.
  The spectral factor and the bead enclosure now share the sinh sum of the saddle.
- The golden-rule mode term is the tail a noisy step can hide, and a many-atom diabatic rate without a shipped surface is `GoldenRefusal::ManyAtomUncertified`.
- The golden-rule monodromy panel count is the Störmer half-radius, and a quadrature below the Hill aliasing order is `GoldenRefusal::QuadratureBelowNyquist`.
- The i-PI launcher starts driver.x only once the i-PI socket accepts connections, and it stops i-PI when the driver fails.
  A refused connection no longer hangs a timing session.
- The opt-in whole-space Morse-index gate now encloses the coupled-well constants and refuses non-finite coefficients, invalid masses, non-finite nominal products and invalid potential scales.
- The projected-column log-determinant bound counts every kept singular direction and returns the outward product kept·ρ/(1−ρ), where ρ = ‖E‖₂/σ_min. A product that ignores that count sits under the change in ln|det| and under the certification bar.
- The public uniform logarithm above twice the crossover is a typed refusal: that leading sum is not a certified quantum correction.
- The secant amplitude root (`AmplitudeRoot::Secant`) no longer projects a
  regula falsi proposal onto a point one per cent inside the bracket. A proposal is
  taken only when it is finite and lies farther than the root tolerance's amplitude
  resolution from both bracket ends; otherwise the step bisects. The default
  bisection root is unchanged.
- The uniform Eckart rate stays finite at the asymmetric tenth, the erfcx correction no longer rounds a representable tail to zero, and an overflowing above-crossover orbit contributes its erfc tail rather than the instanton weight.
- The uniform Eckart rate stays finite through each crossover pole, through cold endothermic orbits, and through a representable log-rate whose exponential overflows. The jet opening keeps the cubic second harmonic.
- The uniform rate's scaled sum keeps a later residual after the running sum cancels exactly to zero.
- `CbePes` refuses a batch whose coordinate buffer does not hold 18 values per geometry before it reaches the Fortran surface, which reads that many values and returns no status.
- `GpCurvaturePes` keeps the symmetric part of the saddle Hessian it is given, so the saddle quadratic's energy and gradient are derivatives of one another (a symmetric Hessian is kept to the bit), and refuses a non-finite saddle. A training row with a non-finite geometry, energy or gradient no longer marks its geometry as seen before it is checked: it joins nothing, the next fit reports it once (`GpStats::rows_refused` counts it), and the same geometry can be learned again with corrected values.
- `dense_hessian` and the saddle quadratic of `GpCurvaturePes` no longer overflow while taking the symmetric part or judging a pair. Two finite rounding bounds whose sum is not finite used to make every asymmetry pass; that sum is now an error. Two finite entries of one sign whose sum overflows now have a finite mean, formed as `0.5 * a + 0.5 * b` only when `a + b` is not finite, so every pair that did not overflow keeps its bits. A symmetric part that is not finite refuses the saddle expansion with `SiError::Value` before anything is built from it.
- `generic_pes_rate::rate` refuses a zero, negative, infinite or NaN temperature. A zero was scored on the previous row's orbit and labelled 0 K, and a NaN was dropped from the output.
- `scripts/regenerate_sha256sums.sh` writes paths in byte-sorted order and exits if a row is unreadable, duplicated, missing, or not a regular file. The manifest is left in place when that happens.
- `si-gpridge-cbe` builds its saddle Hessian from the CBE surface's Hessian-vector products (`dense_hessian`) and reports a refused or non-finite product as an error, where it used to stop on a missing dense Hessian. `dense_hessian` keeps the rounding bound of every column, refuses an operator whose mirrored entries differ by more than the two columns' bounds together (the new `SiError::AsymmetricOperator` variant; a `match` on `SiError` without a wildcard arm needs one more arm), and returns the symmetric part, so the saddle quadratic's energy and gradient agree. `si-gpridge-cbe` now exits nonzero when the solver fails, where it used to print `failed:` and exit 0.
- `si-gpridge-cpmd` rejects an unknown flag, a duplicate flag, and a value flag with no value. `--kink-nufft` and `--kink-compare` are not accepted. On the CPMD path `--nq-max` is the shooting-grid ceiling and caps the action grid, `--hill-modes` sets the Hill border, and `--hill-tol` replaces the ln κ target. `--ladder` reads `--nq-max` and refuses `--hill-modes` and `--hill-tol`. `--dft` refuses all three.
- `spectral-instanton rate|orbit|scan` writes its report and then exits with status 3 when every configured temperature was refused; a refused configuration still exits 2.

### Removals

- The manuscript, its Supporting Information, the records under `data/` and `logs/`, the Python reference code and drivers under `code/`, the verification records (`VERIFY.md`, `VALIDATION.md`, `AXIOMS.md`, `PROOFS.md`, `lean/`, `certify/`), `CONSTANTS.tsv`, `CLAIMS.md`, the `Snakefile`, the Python benchmarks and `SHA256SUMS` moved, with their history, to the paper repository `HaoZeke/spectral_instanton_jcp`. The H + CH4 surface sources that the `cbe-surface` feature compiles moved into the crate, under `crates/spectral-instanton/cbe-surface/`, so that feature no longer needs a repository checkout.
- The 150 K warm start code/si/data/cbe150_n160.npy is gone.
- The module code/si/src/bead.py no longer carries the folded half-ring Newton solver.
- The records of earlier runs that no script reads are gone.
  They are `data/cc-solve.json`, `data/convergence.json`, `data/printed-numbers.json`, `data/table-strings.json`, `data/variants-v7.json`, `data/malo_coeff.npy` and `data/records/gfn2-runs.json`.
  `data/records/newton-caps.json` went with the per-stage step caps, which the full-step test of the Newton driver replaces.
  The 64-cosine orbits that the figures draw replace `data/orbit-cbe150-k48.npy` and `data/orbit-malo100-k40.npy`.
  `data/csv/malonaldehyde-windows.csv` replaces `data/csv/malonaldehyde-hill.csv`.
- `SiError` is now `#[non_exhaustive]`, and it gains the `TwoLoop` and `FdJet` refusals. A `match` on `SiError` outside the crate needs a wildcard arm; with that arm, later variants no longer break downstream code.

### Documentation

- CITATION.cff describes the software (type, version, licence, repository) and keeps the article as the preferred citation; .zenodo.json, both crate manifests and the Python package carry the licence, repository and description, and `crates/generic-pes-rate` has a README.
- Measurement notes, logs and scripts no longer carry machine paths or the names of review files that are not in the repository; scripts take the checkout and the scratch directory from `REPO` and `TMPDIR`. VERIFY.md, VALIDATION.md, AXIOMS.md and PROOFS.md mark the recorded logs and hashes they cite as not deposited.
- The docstring of code/si/src/pes_gfn2.py gives the measured agreement of GFN2-xTB values between a worker process and the parent process.
- The manuscript now gives the kernel shift that `hill.py` uses, the square root of the machine epsilon times the mean absolute diagonal.
  The Supporting Information lists the dxtb settings that the malonaldehyde rings and the spectral run share.
- The measurement note docs/measurements/bead-multigrid.md records a negative result for a nested-iteration route in the cosine basis.
  The route was not merged and is pinned to unmerged author commit 3f49adfd and tree 71b58104dfc60c63ec223d393e969758ddc987a6.
  Its matched successes were independent fallbacks, it shifted existing BetaRecycled bits on Netlib and OpenBLAS, and for a fixed chirp map its prolongation equals the existing zero-padding to roundoff.
- The sources main.tex and si.tex put each sentence on its own line, and snapper accepts both in its latex, org and markdown modes.
- The sources main.tex and si.tex replace the verbs that the prose linter reports as vague, and they spell out the multiconfiguration time-dependent Hartree method and Coordinated Universal Time.
  The first person appears in 3.4 % of the sentences of the manuscript and in 2.0 % of those of the Supporting Information.
- The Supporting Information judges its matched timings against the same bracketed bead references as the main text and keeps the even-power extrapolation as a separate check, says that the bead methods ran on H + CH4 for the main comparison, drops the surrogate Hill-grid values that have no record, and CONSTANTS.tsv states which Boltzmann constant the records and the release use. SHA256SUMS covers every manuscript input.
- `LICENSE-MIT` and `LICENSE-APACHE` hold the licence texts named by `MIT OR Apache-2.0` in both crate manifests, and the Python package declares the same licence.
- The README describes the software, its prerequisites, installation and an analytic quickstart with the output of a real run; the manuscript build moved to docs/manuscript.md. QUICKSTART.md states the prerequisites, the working directory and the cargo features, and what each optional example needs. An mdBook under docs/src (`mdbook build`) covers installation, the configuration and output schemas, the Python interface, environment variables, the method and its limitations.
