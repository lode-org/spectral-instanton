# Ranked gaps and implementation plans

Ranking balances scientific coverage, likelihood of exposing a qualitatively
new result, amount of reusable code already present, and availability of an
independent quantum referee. It does not rank marketing value.

## Priority summary

The ranking is the one of the survey of 19 November 2026. Parts of all five plans
now exist: rank 1 on model surfaces, rank 2 for the Eckart barrier, rank 3 except
for the branch points of the inverted regime, rank 4 for one coordinate and rank 5
for one coordinate and two states. `gap-matrix.md` says what each still misses.

| Rank | Missing regime | Impact | Feasibility | Gate for a publishable claim |
|---:|---|---|---|---|
| 1 | Complete thermal RPI+PC | High: directly tests whether the present leading-order rates are accurate, not merely converged | High: directional third/fourth derivatives and Green actions already exist | Nonstatic collective term and reactant subtraction reproduce exact model-rate asymptotics and JCP 164, 024104 |
| 2 | Uniform all-temperature canonical rate | High: closes the known crossover divergence and the repository's largest temperature-domain hole | High for smooth second-order crossover | One expression agrees with exact Eckart/two-dimensional quantum rates on both sides of \(T_c\), without switching formulas |
| 3 | Golden-rule instanton, normal and Marcus limits | Very high: opens electron transfer, spin crossover, and two-surface tunnelling | Medium: requires a new piecewise orbit and prefactor architecture | Exact spin-boson/Marcus and two-state crossing rates at fixed weak coupling |
| 4 | Microcanonical / density-of-states instanton | High for unimolecular kinetics and a stringent derivative check on canonical theory | Medium-high after canonical continuation | Thermal integration recovers the canonical result and exact low-dimensional cumulative reaction probabilities |
| 5 | Arbitrary-coupling nonadiabatic RPI | Broad: bridges golden-rule and Born–Oppenheimer regimes | Lower; should build on rank 3 | Correct weak/strong-coupling limits and exact two-state scattering across a coupling sweep |

The GPR/on-the-fly path is not ranked as a missing physical regime because it
already exists as infrastructure. It should be used in every plan under a
common oracle-call protocol.

## 1. Complete thermal RPI+PC

### Equation set

For action coordinates \(z\) (beads or a converged spectral quadrature), write

\[
S(z+\xi)=S_0+\tfrac12S^{(2)}_{ij}\xi_i\xi_j+
{1\over3!}S^{(3)}_{ijk}\xi_i\xi_j\xi_k+
{1\over4!}S^{(4)}_{ijkl}\xi_i\xi_j\xi_k\xi_l+\cdots .
\]

On the complement of exact zero modes, \(G=(S^{(2)})^{\prime-1}\). The
first post-Gaussian term is the sum of the quartic, cubic-sunset, and
cubic-tadpole Wick contractions already represented in
`gamma2.rs:orbit_wick_*_estimate`, plus the collective-coordinate Jacobian
term generated when the time-translation zero mode is replaced by its group
coordinate. The rate correction must be formed as a complete instanton minus
reactant contribution and combined with the leading rate in the convention
of JCP 164, 024104, DOI
[10.1063/5.0300435](https://doi.org/10.1063/5.0300435). The current static
formula cannot simply be evaluated after deleting the smallest eigenvalue.

### Spectral implementation

1. Differentiate the cosine or chirped path with respect to time translation
   analytically in coefficient space.
2. Construct an exact discrete group action on the chosen quadrature, then
   derive its Faddeev–Popov/collective Jacobian and first normal derivatives.
3. Apply the projected Green operator through the existing HVP/Krylov path;
   never materialize \(S^{(3)}\) or \(S^{(4)}\).
4. Contract directional cubic and quartic jets in Fourier blocks with
   dealiasing and an explicit tail/refinement estimate.
5. Compute the reactant correction with the same PES derivatives, units,
   mode exclusions, and numerical tolerance.
6. Preserve typed refusal when the collective-mode perturbation bound is not
   met. Do not relabel the present `Gamma2Estimate` as an RPI+PC rate.

### Canonical-stack reuse

- PES and directional derivatives: `rgpot`; extend its Taylor-jet contract if
  needed instead of adding a private potential ABI.
- Reactant minimization: `gamma2.rs` calls
  `cartesian::canonical_minimum`, which invokes `rgmin::minimize_method`;
  retain that route.
- Saddle and sparse curvature work: `rgsaddle`; no local saddle optimizer.
- Surrogate jets/actions: the existing `gpridge` C API; do not introduce a
  Rust-only GP implementation.

### Referees and fair test

- Analytic quartic double well coefficient \(-71/72\): unit-level asymptotic
  referee, not a thermal-rate proof.
- Symmetric Eckart: exact transmission integral in
  `quantum_rate.rs:exact_eckart_rate`, including the first asymptotic
  correction and endpoint limits.
- The collinear model series used in DOI 10.1063/5.0300435: reproduce the
  paper's potentials and exact quantum rates before using new systems.

Run leading RPI and RPI+PC on the identical converged orbit and PES data.
Report absolute \(\Delta\ln k\), relative rate error, force/HVP/jet calls, and
wall time. Tune neither method per system; fix one convergence protocol before
unblinding the exact result.

## 2. Uniform all-temperature canonical rate

### Equation set

Near a smooth second-order crossover, the transition-state saddle and the
periodic-orbit saddle coalesce at an integration endpoint. A quartic
Matsubara normal form is useful for extracting local branch data, but it is
not itself the target rate formula: a naive truncated Gaussian gives a
dividing-surface-dependent erfc factor (DOI 10.1063/5.0237368, Eq. (35)).
Use the paper's Bleistein mapping, Eqs. (36)–(47), and its central
multidimensional multi-orbit expression, Eq. (51):

\[
\begin{split}
k \sim k_{\rm m\text{-}pb}
{}+
 \sum_{n=1}^{\infty}(-1)^{n+1}
\operatorname{sgn}(\tau-n\tau_c)k_{n,\mathrm{inst}}
{e^{-\Delta S_n/\hbar}\over\sqrt{4\pi\Delta S_n/\hbar}}\\
{}+\sum_{n=1}^{\infty}(-1)^{n+1}k_{n,\mathrm{inst}}
{1\over2}\operatorname{erfc}\!\left[
\operatorname{sgn}(n\tau_c-\tau)\sqrt{\Delta S_n/\hbar}
\right],
\end{split}
\]

where \(S_{n,\mathrm{inst}}(\tau)=nS_{\mathrm{inst}}(\tau/n)\) and
\(\Delta S_n=\tau V^\ddagger-S_{n,\mathrm{inst}}(\tau)\), Eqs. (52)–(53).
The alternating multi-orbit sum cancels every repeated parabolic-barrier
pole, not just the first crossover divergence. DOI:
[10.1063/5.0237368](https://doi.org/10.1063/5.0237368), Eqs. (47), (51)–(53).

### Spectral implementation

1. Reuse `orbit.rs:crossover_beta` and branch tangents from `cold.rs` to
   sample the coalescing branch in \((c,\ln\beta)\).
2. Obtain \(\Phi(a;\beta)\), its derivatives, and transverse determinant on
   the rigid/time complement using `galerkin`, `sector_det`, and
   `fluctuation_jet`.
3. Evaluate the normal-form integral directly in scaled variables. Do not
   splice `uniform_kappa` and `cold_ln_kappa` at a chosen temperature.
4. Add a branch-topology refusal for first-order crossover, bifurcation, or
   more than one soft mode.

### Canonical-stack reuse

Use `rgpot` for all PES evaluations, `rgsaddle` for the index-one transition
state and unstable mode, `rgmin` only through its canonical APIs, and the
`gpridge` C API for optional local surrogate evaluations. No local copies of
their minimizers, saddle searches, or GP kernels.

### Referees and fair test

- Exact symmetric Eckart transmission: dense temperature grid from
  \(0.5T_c\) to \(1.5T_c\), with extra points approaching \(T_c\) from both
  sides.
- A two-dimensional separable Eckart model checks transverse normalization.
- A coupled two-dimensional barrier with converged DVR/MST rate checks that
  the result is not accidentally one-dimensional.

Use one expression and one fixed tolerance across the whole sweep. Compare
ordinary instanton, the existing parabolic integral, and the uniform result
to exact rates; report maximum and RMS \(|\Delta\ln k|\), refusals, and work.

## 3. Golden-rule instanton and Marcus limits

### Equation set

For weak diabatic coupling \(\Delta(x)\), the golden-rule path consists of
two Euclidean trajectories:

\[
S_{\rm GR}[x_0,x_1,\tau]
=S_0[x_0; \beta\hbar-\tau]+S_1[x_1;\tau],
\]

\[
m\ddot x_n=\nabla V_n(x_n),\quad
x_0(0)=x_1(\tau),\quad
x_1(0)=x_0(\beta\hbar-\tau).
\]

Stationarity in both hop geometries gives momentum matching (with the
orientation convention made explicit), and stationarity in \(\tau\) gives
equal segment energies. The rate has the golden-rule factor
\(2\pi|\Delta|^2/\hbar\), the reactant partition, \(e^{-S_{\rm GR}/\hbar}\),
the hopping-time saddle factor, and the determinant of coupled segment
fluctuations. The foundational continuous and ring-polymer derivations are
DOIs [10.1063/1.4932361](https://doi.org/10.1063/1.4932361) and
[10.1063/1.4932362](https://doi.org/10.1063/1.4932362).

### Spectral implementation

1. Represent each surface segment by its own endpoint-aware cosine/Chebyshev
   expansion on a unit interval. Share explicit hop coordinates; do not force
   either segment to be periodic.
2. Optimize coefficients, the two hop geometries, and
   \(u=\operatorname{logit}(\tau/\beta\hbar)\) in one bordered system.
3. Assemble Jacobian/HVP actions segmentwise through `rgpot`, with low-rank
   endpoint and hopping-time couplings.
4. Compute the primed determinant by a block Schur complement that retains
   the \(\tau\) saddle and removes only proven symmetries.
5. Support coordinate-dependent \(\Delta(x)\) only after constant coupling
   passes all referees.

### Canonical-stack reuse

Define a two-state adapter over canonical `rgpot` surfaces and couplings.
Use `rgsaddle` for crossing-seam/MECP seeds and `rgmin` for minima and
well-defined constrained minimizations. Reuse the `gpridge` C API with one
model per scalar field (two energies and, later, coupling); no local GP.

### Referees and fair test

- Classical harmonic Marcus rate in the high-temperature/linear-response
  limit.
- Exact golden-rule spin-boson rate from the analytically specified spectral
  density, including detailed balance.
- One- and multidimensional anharmonic crossing models from the two 2015
  papers, solved by converged DVR/diagonalization.
- Normal-to-inverted model sweep from DOI
  [10.1063/1.5137823](https://doi.org/10.1063/1.5137823), after the normal
  implementation is locked.

Keep \(\Delta\) weak enough that the exact reference is demonstrably
quadratic in coupling. Use identical diabatic potentials, masses, coupling,
partition convention, and temperature. Report rate divided by
\(\Delta^2\), \(\Delta\ln k\), path action, prefactor pieces, and calls.

## 4. Microcanonical and density-of-states instanton

### Equation set

Build a family of periodic orbits labelled by energy or period. Along the
stationary family,

\[
{\partial S(\beta)\over\partial\beta}=\hbar E_I,\qquad
W(E_I)=S(\beta)-\beta\hbar E_I
\]

where \(\tau=\beta\hbar\), as in Eqs. (22)–(23) of DOI
[10.1039/D2FD00063F](https://doi.org/10.1039/D2FD00063F). Form the
cumulative reaction probability or microcanonical rate from \(W(E_I)\) and the
transverse density of states; then require

\[
k(\beta)Q_r(\beta)
={1\over2\pi\hbar}\int dE\,e^{-\beta E}N(E)
\]

to recover the canonical theory. The target Richardson-group formulations
are DOIs [10.1039/C6FD00119J](https://doi.org/10.1039/C6FD00119J),
[10.1021/acs.jctc.0c01118](https://doi.org/10.1021/acs.jctc.0c01118), and
[10.1039/D2FD00063F](https://doi.org/10.1039/D2FD00063F).

### Spectral implementation

1. Reuse \(\beta\)-continuation coefficients and tangents from
   `find_instanton_continue`/`cold_ln_kappa`.
2. Evaluate \(dS/d\beta\) by the envelope theorem and verify it against
   branch tangents; do not finite-difference independently converged rates.
3. Extract stability parameters from the existing Hill/sector operator.
4. Build transverse densities by a canonical shared state-counting module,
   with exact separable-oscillator tests.
5. Integrate \(N(E)\) back to the canonical rate and use disagreement as a
   mandatory refusal/uncertainty diagnostic.

### Canonical-stack reuse

Use `rgpot` for the PES, `rgsaddle` for transition-state data, `rgmin` for
reactant minima, and `gpridge` C for optional branch acceleration. State
counting may be new, but potential, minimization, and surrogate machinery may
not be reimplemented locally.

### Referees and fair test

Use analytic one-dimensional Eckart \(N(E)=P(E)\), separable harmonic
transverse modes, and converged 2-D DVR cumulative reaction probabilities.
Then reproduce the specific model systems of the three target papers.
Compare \(N(E)\), thermally integrated rates, and cost over an identical
energy window; report both pointwise and integrated errors.

## 5. Arbitrary-coupling nonadiabatic RPI

### Equation set

Start only after rank 3 is stable. Introduce the generalized dividing surface
and electronic-state path variable of the nonadiabatic RPI derivation, then
find stationary paths of the full two-state imaginary-time action. The
implementation must satisfy two non-negotiable limits:

\[
\lim_{\Delta\to0} k_{\rm NRPI}=k_{\rm GR},\qquad
\lim_{\Delta\to\infty} k_{\rm NRPI}=k_{\rm BO}
\]

in the conventions of DOI
[10.1063/5.0279454](https://doi.org/10.1063/5.0279454). Interpolation of two
separately computed rates is a comparator, not implementation of NRPI.

### Spectral implementation

1. Reuse the piecewise two-surface basis and endpoint conditions from the
   golden-rule implementation.
2. Add the generalized nuclear/electronic dividing-surface parameters as
   border variables with variational optimization.
3. Enumerate and optimize distinct instanton topologies; deduplicate by
   symmetry and action, then sum amplitudes/rates according to the derivation.
4. Continue in coupling from both limits and detect branch exchange rather
   than assuming one path remains dominant.
5. Use matrix-free block HVPs and low-rank electronic couplings; preserve
   explicit inertia and zero-mode accounting.

### Canonical-stack reuse

The same canonical `rgpot` two-state adapter, `rgsaddle` seeds, `rgmin`
minima, and `gpridge` C models as rank 3 are mandatory. A new electronic path
layer is justified; new local PES, optimizer, saddle, or GP stacks are not.

### Referees and fair test

- Exact one-dimensional two-state scattering across at least six decades of
  coupling.
- Spin-boson HEOM or analytic-limit rates in weak, intermediate, and strong
  coupling.
- The model suite in DOI 10.1063/5.0279454.
- Compare with the Lawrence interpolation formula using exactly the same
  golden-rule and Born–Oppenheimer inputs.

Pre-register the coupling grid and convergence criteria. Report limit ratios,
\(\Delta\ln k\), number of distinct instantons, and total PES calls. Charge
the interpolation comparator for both endpoint calculations and NRPI for all
optimized paths; neither may reuse hidden exact information.

## Common head-to-head rules

1. **Same Hamiltonian:** masses, isotope labels, PES(s), coupling, bath,
   boundary conditions, and zero of energy must be byte-identical.
2. **Same observable:** compare \(kQ_r\), \(k\), \(\kappa\), \(N(E)\), or a
   splitting only after writing the normalization algebra.
3. **Independent referee:** exact scattering, DVR/MST, HEOM, or an analytic
   limit. Agreement between two instanton discretizations is not exact
   validation.
4. **Converge before compare:** basis/beads, quadrature, determinant,
   optimizer, and referee discretization each get an explicit ladder.
5. **One stopping policy:** no per-system tuning after exact answers are
   inspected.
6. **Count information:** energies, gradients, HVPs, full Hessians,
   third/fourth directional jets, electronic couplings, and training calls
   are separate currencies.
7. **Measure fairly:** same host, core/thread policy, precision, compiler,
   BLAS, warm/cold cache policy, and number of samples.
8. **Report failures:** branch loss, wrong index, multiple paths, collective
   ambiguity, and surrogate refusal remain rows in the result table.
9. **Separate errors:** physical semiclassical error, path discretization,
   fluctuation algebra, surrogate error, and electronic-structure error may
   not be combined into an unexplained bar.
10. **No representation victory by default:** fewer coefficients is useful
    only if it reduces time or oracle information at matched observable error.
