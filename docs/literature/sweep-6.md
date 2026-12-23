# Literature sweep 6

Cutoff: 21 November 2026. Code anchors are from `develop`
`fe79477ff2bb0d9e1b4839c93c18fcf5cb93b3dd`. Entries name functions or types in the tree by path and
symbol. Line numbers are kept only for statements inside a function.
If the mechanism is not in the tree, the entry says so and treats
the change as a proposal.

Scope is methods that could make this spectral instanton code faster
or more accurate than a finite-bead ring-polymer instanton and than
standard one-loop instanton theory below the crossover. The bead
referee is `crates/generic-pes-rate/src/ring.rs` (`optimize`) and
`crates/generic-pes-rate/src/rate.rs` (`barrier_factor`). The
spectral orbit is `crates/spectral-instanton/src/orbit.rs`
(`find_instanton`). On this commit the CBE rate
`crates/spectral-instanton/src/cbe.rs` (`cbe_ln_kappa`) takes its
fluctuation determinant from `hill_log_ratio_bordered` in
`cbe_ln_kappa` (`cbe.rs:840`; `ratio.raw` at `cbe.rs:857`). The cold rate
`crates/spectral-instanton/src/cold.rs` (`cold_ln_kappa`) reaches
`sector_ratio_with_verified_reflection` or `sector_ratio_with_options`
inside `finish` (`cold.rs:3367`); `cold_ln_kappa_with_sector_options`
calls `finish` at `cold.rs:1605`, with the sector assembly at
`cold.rs:3683-3690`.

Each citation below was resolved on this date. Journal DOIs were read
back as CSL-JSON from `doi.org` or as a Crossref works record. arXiv
ids were read back from `arxiv.org/abs`. A source that did not resolve
to a DOI or an arXiv id was dropped. The 1983 Voros survey of exact WKB
is in that dropped set; the exact-WKB entry uses the expansion paper
that did resolve. “Synthesis” means a mapping from that source onto
this code, which the source itself does not state. Numeric gains are
either a figure read from the fetched paper or an in-tree measurement.
They are not a prediction for CBE or malonaldehyde.

Difficulty means the size of the change against the referees already
in the tree (`quantum_rate.rs:304`, `exact_eckart_rate`;
`quantum_rate.rs:448`, `cold_eckart_rate`):

| Rating | Meaning |
|---|---|
| Low | One function, and an existing Eckart or bead test can score it. |
| Moderate | One new numerical kernel in a module that already has a referee. |
| High | A new rate formula, or several modules, with a referee only in one dimension. |
| Research | Contour, resurgence, or many-dimensional exact WKB, with no in-tree exact referee for the new term. |

## Chemical instanton theory

### Richardson–Althorpe ring-polymer instanton

Jeremy O. Richardson and Stuart C. Althorpe, “Ring-polymer molecular
dynamics rate-theory in the deep-tunneling regime: Connection with
semiclassical instanton theory,” *J. Chem. Phys.* **131**, 214106 (2009).
[10.1063/1.3267318](https://doi.org/10.1063/1.3267318).

This is the finite-bead theory the spectral path is measured against.
The bead action and fluctuation product are
`crates/generic-pes-rate/src/ring.rs` (`optimize`),
`crates/generic-pes-rate/src/rate.rs` (`barrier_factor`), and
`crates/generic-pes-rate/src/rate.rs` (`rate_from_well`). The comment at `rate.rs:143-147`
states that global translations are removed and that rotations are not.
Re-coding the 2009 discretization as the production rate would replace
the `hill_log_ratio_bordered` call in `cbe_ln_kappa` (`cbe.rs:840`;
`ratio.raw` at `cbe.rs:857`) with that bead Hessian.

**Win.** None for the spectral production rate. The paper is the
baseline later rows have to beat.
**Difficulty.** Low to keep the bead path as the referee. High to add
the rotations `rate.rs:146` says are absent.

### Richardson–Althorpe tunnelling splittings

Jeremy O. Richardson and Stuart C. Althorpe, “Ring-polymer instanton
method for calculating tunneling splittings,” *J. Chem. Phys.* **134**,
054109 (2011).
[10.1063/1.3530589](https://doi.org/10.1063/1.3530589).

The bead kink, the collapsed-well determinant, and the tunnelling-matrix
assembly are the splitting analogue of the 2009 rate. This tree scores
a spectral kink in `crates/spectral-instanton/src/doublewell.rs` (`spectral_splitting`) and
`crates/spectral-instanton/src/doublewell.rs` (`splitting`). A molecular tunnelling matrix is
absent from `doublewell.rs`.

**Win.** Speed on a smooth kink, from the representation already in
`spectral_splitting`. Reimplementing the bead kink does not add a
further gain. Accuracy stays at the same one-loop instanton order.
**Difficulty.** Low as a comparison target. High for the missing
tunnelling matrix.

### All-temperature microcanonical instanton

Jeremy O. Richardson, “Microcanonical and thermal instanton rate theory
for chemical reactions at all temperatures,” *Faraday Discuss.* **195**,
49–67 (2016).
[10.1039/C6FD00119J](https://doi.org/10.1039/C6FD00119J).

`orbit.rs:642-645`, inside `find_instanton`, returns an error when
`beta` is not below the crossover computed at `orbit.rs:48`
(`crossover_beta`). The one-dimensional parabolic bridge on that other
side is the private integral `crates/generic-pes-rate/src/instanton.rs:397`
(`uniform_kappa`). Its comment at `instanton.rs:391-396` says transverse
vibrations are outside that integral. `net_saddle.rs:2252`
(`uniform_transmission`) returns the comparison image from
`comparison_transmission` (`net_saddle.rs:2188`), and the comment at
`net_saddle.rs:2247-2250` says a domain refusal is not replaced by
another formula.

A thermal integral of a transmission is already in the tree.
`dunham_family` (`goswami_factor.rs:250`) builds the orbit family, and
`DunhamFamily::factor` (`goswami_factor.rs:676`) evaluates \(G(\beta)\)
and the uniform and Kemble fluxes. The module comment at
`goswami_factor.rs:3-5` writes the flux as
\(\kappa = \beta \int e^{-\beta(E-V^\ddagger)} N(E)\,dE\) with
\(N = 1/(1+\exp[W_0+W_2])\). The comment at `goswami_factor.rs:15-16`
puts the collapsed orbit at \(\beta_c\) on that family.

The abstract defines an instanton approximation to the microcanonical
rate and integrates it numerically to a thermal rate at any temperature.
It also says the step is data analysis of standard instanton
calculations. In the body, that probability uses the abbreviated action
and the imaginary barrier frequency. That cumulative probability is not
what `factor` evaluates.

**Code.** Proposal. Compare `factor` with that microcanonical
probability on `crates/spectral-instanton/src/quantum_rate.rs` (`exact_eckart_rate`). Leave
`uniform_kappa` as the parabolic integral at `instanton.rs:397`.

**Win.** A comparison of the flux already computed at
`goswami_factor.rs:676` with the 2016 cumulative probability, through
the crossover `find_instanton` refuses. The integral is not a missing
routine.
**Difficulty.** High where the probability needs transverse stability
data that `factor` does not store. The Eckart score uses the referee
already in the tree.

### Divide-and-conquer van Vleck prefactor

Pierre Winter and Jeremy O. Richardson, “Divide-and-Conquer Method for
Instanton Rate Theory,” *J. Chem. Theory Comput.* **15**, 2816–2825
(2019).
[10.1021/acs.jctc.8b01267](https://doi.org/10.1021/acs.jctc.8b01267).

Short imaginary-time blocks each carry a van Vleck determinant, and
the full-period fluctuation determinant is their composition. That
composition is absent. The production determinants are the bordered
Hill ratio from `hill_log_ratio_bordered` in `cbe_ln_kappa`
(`cbe.rs:840`; `ratio.raw` at `cbe.rs:857`) and the sector ratio at
`cold.rs:3683-3690`. The comment at `shooting.rs:1304-1308`, on
`crates/spectral-instanton/src/shooting.rs` (`multiple_shooting_log_abs`),
already splits transfers into blocks whose condition stays bounded and
takes the periodic determinant without multiplying those blocks into one
collapsed monodromy. `crates/spectral-instanton/src/shooting.rs`
(`primed_log_det`) calls that routine at `shooting.rs:305`. It is not the CBE or cold rate. The
non-test call is `kink_nufft.rs:1757`, reached from `uniform_column`
(`kink_nufft.rs:2762`), `kink_prefactor` (`kink_nufft.rs:2805`),
`direct_prefactor` (`kink_nufft.rs:2816`), and `production_prefactor`
(`kink_nufft.rs:2784`, which returns the `kink_prefactor` value).
Other `primed_log_det` calls are tests.

**Code.** Proposal. A van Vleck composition would be new code. The
open-segment product that still exists is `segment_monodromy`
(`sector_det.rs:2105`), whose non-test caller is `golden.rs:1237`.
That is the golden-rule segment, not `cbe_ln_kappa`.

**Win.** None on the CBE or cold production prefactor, which does not
form the single monodromy this method would replace. A possible
stability gain is confined to `golden.rs:1237`.
**Difficulty.** Moderate for the golden-rule segment. It is not a
prerequisite for the Hill or sector determinants.

### Perturbatively corrected ring-polymer instanton

Jindra Dušek, Joseph E. Lawrence, and Jeremy O. Richardson,
“Perturbatively corrected ring-polymer instanton rate theory rigorously
captures anharmonicity and deep tunneling,” *J. Chem. Phys.* **164**,
024104 (2026).
[10.1063/5.0300435](https://doi.org/10.1063/5.0300435).

Standard instanton theory and plain ring-polymer instantons stop at
the Gaussian fluctuation operator. This paper’s title states a
correction that keeps anharmonicity in the deep-tunneling rate.
`crates/spectral-instanton/src/gamma2.rs` (`orbit_wick_estimate`) and `jet.rs:48`
(`fluctuation_jet`) build cubic and quartic diagrams. The module
returns `Gamma2Refusal::ApproximateCollectiveMode` for a rigid-body
generator at `gamma2.rs:3685` and for time translation at
`gamma2.rs:3722`. `cbe.rs` and `cold.rs` contain no call to
`orbit_wick_estimate` or `fluctuation_jet`.

**Code.** Proposal. After those refusals accept a collective-mode
treatment, add the corrected factor inside `crates/spectral-instanton/src/cbe.rs` (`cbe_ln_kappa`)
(`cbe_ln_kappa`) and `crates/spectral-instanton/src/cold.rs` (`cold_ln_kappa`), and score
\(\ln\kappa\) against `crates/spectral-instanton/src/quantum_rate.rs` (`exact_eckart_rate`).

**Win.** Accuracy beyond the harmonic prefactor, including deep
tunneling. No speed claim. This sweep did not re-extract a numeric
error table from the paper; the title is the claim used here.
**Difficulty.** High. The refusals at `gamma2.rs:3685` and
`gamma2.rs:3722` are the blocker.

### Locating instantons in many degrees of freedom

Judith B. Rommel, T. P. M. Goumans, and Johannes Kästner, “Locating
Instantons in Many Degrees of Freedom,” *J. Chem. Theory Comput.* **7**,
690–698 (2011).
[10.1021/ct100658y](https://doi.org/10.1021/ct100658y).

Kästner’s search is a quadratically convergent instanton optimization
in a high-dimensional bead space. The spectral Newton is
`crates/spectral-instanton/src/galerkin.rs` (`newton_cc`), called from `orbit.rs:264` inside `solve_orbit`.
Diagnostics live on `crates/spectral-instanton/src/newton.rs` (`NewtonIterate`). A second Newton
on beads would duplicate `crates/generic-pes-rate/src/ring.rs` (`optimize`).

**Code.** Proposal. Where the cosine seed fails, use a mode-following
start to build the first coefficient vector inside
`crates/spectral-instanton/src/orbit.rs` (`find_instanton`) and
`crates/spectral-instanton/src/climb.rs`
(`TemperatureClimb::continue_beta`). No such start is present.

**Win.** Speed only as fewer failed searches when the saddle-mode seed
is poor. A successful search still has the same one-loop rate as a
ring-polymer instanton.
**Difficulty.** Moderate for the seed. Low value once `newton_cc`
converges from the present seed.

### Dual-level instanton

Jan Meisner and Johannes Kästner, “Dual-Level Approach to Instanton
Theory,” *J. Chem. Theory Comput.* **14**, 1865–1872 (2018).
[10.1021/acs.jctc.8b00068](https://doi.org/10.1021/acs.jctc.8b00068).

The arXiv record of this DOI,
[arXiv:2009.04309](https://arxiv.org/abs/2009.04309), gives the journal
reference as this paper. It optimizes the instanton on the basic
potential and calculates the Hessians on that same potential. Those
Hessians supply the fluctuation eigenvalues. The refined potential is
used only for single-point energies of the images and of the reactant,
which replace the potential part of the action. The record says there
is no geometry optimization on the refined potential. The fluctuation
eigenvalues are not recomputed there.

A second surface is absent from
`crates/spectral-instanton/src/climb.rs` (`TemperatureClimb::at_beta`)
and from `crates/spectral-instanton/src/cbe.rs` (`cbe_ln_kappa`).

**Code.** Proposal. Keep `find_instanton`
(`crates/spectral-instanton/src/orbit.rs`) and the
bordered Hill ratio in `cbe_ln_kappa` (`cbe.rs:840`; `ratio.raw` at
`cbe.rs:857`) on the low-level surface. Evaluate
the path energies at `cbe.rs:863` that enter the action at `cbe.rs:870` on a second
`Pes`. Do not recompute `hill_log_ratio_bordered` on that surface.

**Win.** Speed when the high-level method returns energies and does not
return Hessians. Laude, Calderini, Tew, and Richardson, in the
Gaussian-process paper cited below, report that this correction cannot
always be relied on when the pathway itself depends on the surface.
That is an accuracy risk, and it is why the Gaussian-process row is
ranked and this one is not.
**Difficulty.** Moderate.

### Periodic-orbit instanton

William H. Miller, “Semiclassical limit of quantum mechanical transition
state theory for nonseparable systems,” *J. Chem. Phys.* **62**,
1899–1906 (1975).
[10.1063/1.430676](https://doi.org/10.1063/1.430676).

The abstract derives the semiclassical limit without assuming
separability along a reaction coordinate. In place of the vibrational
frequencies of an activated complex, the rate uses characteristic
frequencies of a periodic classical trajectory. That is the
periodic-orbit instanton. It is not a derivative expansion about the
saddle, and it is not the later theory built from good action variables.

The periodic orbit in this tree is `find_instanton`
(`crates/spectral-instanton/src/orbit.rs`).
`crates/spectral-instanton/src/cbe.rs` (`cbe_ln_kappa`) evaluates the one-loop rate on that
orbit.

**Win.** None as a new formula. The paper is the periodic-orbit theory
the spectral rate already discretizes.
**Difficulty.** Low as a reference for `find_instanton`.

### Semiclassical transition-state theory

William H. Miller, “Semi-classical theory for non-separable systems:
Construction of ‘good’ action-angle variables for reaction rate
constants,” *Faraday Discuss. Chem. Soc.* **62**, 40–46 (1977).
[10.1039/DC9776200040](https://doi.org/10.1039/DC9776200040).

William H. Miller, Rigoberto Hernandez, Nicholas C. Handy, Dylan
Jayatilaka, and Andrew Willetts, “Ab initio calculation of anharmonic
constants for a transition state, with application to semiclassical
transition state tunneling probabilities,” *Chem. Phys. Lett.* **172**,
62–68 (1990).
[10.1016/0009-2614(90)87217-F](https://doi.org/10.1016/0009-2614(90)87217-F).

Rigoberto Hernandez and William H. Miller, “Semiclassical transition
state theory. A new perspective,” *Chem. Phys. Lett.* **214**, 129–136
(1993).
[10.1016/0009-2614(93)90071-8](https://doi.org/10.1016/0009-2614(93)90071-8).

The 1977 abstract gives the bimolecular rate from the good action
variables of the classical Hamiltonian in the saddle region, for a
non-separable saddle as well as a separable one. The 1990 paper
calculates anharmonic constants at that transition state and uses them
in the tunneling probabilities. The 1993 paper is the later form of
that saddle-point theory. None of the three is the 1975 periodic-orbit
formula.

The saddle data in the tree are `crates/spectral-instanton/src/spectral.rs` (`ts_terms`) and
`crates/spectral-instanton/src/jet.rs` (`fluctuation_jet`). An anharmonic factor built from those
good action variables, placed next to `instanton.rs:397`
(`uniform_kappa`), is absent.

**Code.** Proposal, and only above the crossover. `orbit.rs:642-645`
already keeps `find_instanton` on the deep-tunneling side of
\(\beta_c\).

**Win.** Accuracy near and above the crossover, where the orbit has
collapsed and the correction is the anharmonicity at the saddle. Below
the crossover the orbit from `find_instanton` is the corner-cutting
path, and this saddle expansion does not replace it.
**Difficulty.** Moderate for a one-dimensional barrier. High for a
state sum over transverse modes.

### Kryvohuz multidimensional instanton

Maksym Kryvohuz, “Semiclassical instanton approach to calculation of
reaction rate constants in multidimensional chemical systems,”
*J. Chem. Phys.* **134**, 114103 (2011).
[10.1063/1.3565425](https://doi.org/10.1063/1.3565425).

The rate is assembled from the Euclidean action and the stability
parameters of one periodic orbit. That is the same one-loop order as
standard instanton theory. `cbe_ln_kappa` does not assemble those
parameters. It calls `hill_log_ratio_bordered` from `cbe_ln_kappa`
(`cbe.rs:840`; `ratio.raw` at `cbe.rs:857`).
`jacobi_monodromy` (`shooting.rs:335`) multiplies a full-period
product at `shooting.rs:341-347`. Its library caller outside tests is
`morse_certificate` (`morse_index.rs:82`), at `morse_index.rs:96`. `jacobi_monodromy` test calls at `cbe.rs:1680` and `cold.rs:4409` sit
under `#[cfg(test)]` (`cbe.rs:1089`, `cold.rs:3828`).
`segment_monodromy` (`sector_det.rs:2105`) is called
from the golden-rule path at `golden.rs:1237`, not from `cbe_ln_kappa`.
`signed_log_abs_det` (`sector_det.rs:2289`) is a dense determinant of a
supplied matrix.

**Code.** Proposal. A stability-parameter formula for `cbe_ln_kappa`
would be new. It would not be a switch that turns off the Hill window
in favour of `jacobi_monodromy`, because that function is the
Morse-index lane.

**Win.** None at the present one-loop order against a converged
ring-polymer prefactor. Speed against the Hill section appears only
after a new, stable multiplier assembly exists. Pointing
`cbe_ln_kappa` at `jacobi_monodromy` would replace a bordered Hill
determinant with the full product `shooting.rs:341-347` forms.
**Difficulty.** High, because the assembly is absent.

### Cao–Voth centroid dynamics

Jianshu Cao and Gregory A. Voth, “The formulation of quantum statistical
mechanics based on the Feynman path centroid density. II. Dynamical
properties,” *J. Chem. Phys.* **100**, 5106–5117 (1994).
[10.1063/1.467176](https://doi.org/10.1063/1.467176).

Centroid molecular dynamics propagates the path centroid with a
centroid potential of mean force. Hele, Willatt, Muolo, and Althorpe
later identify that dynamics as a mean-field truncation of Matsubara
dynamics: “Communication: Relation of centroid molecular dynamics and
ring-polymer molecular dynamics to exact quantum dynamics,”
*J. Chem. Phys.* **142**, 191101 (2015),
[10.1063/1.4921234](https://doi.org/10.1063/1.4921234).

No centroid coordinate is present. `crates/spectral-instanton/src/factorized.rs:98`
(`FactorizedRing`) stores bead positions in `FactorizedRing::positions`, and the action and gradient
of that ring are `crates/spectral-instanton/src/factorized.rs:157` (`FactorizedRing::action`) and
`crates/spectral-instanton/src/factorized.rs:192`.

**Code.** Proposal. A centroid constraint on `FactorizedRing` would be
new. It does not enter `crates/spectral-instanton/src/orbit.rs` (`find_instanton`).

**Win.** A fast high-temperature comparator. The deep-tunneling rate
stays on the instanton. Replacing `crates/spectral-instanton/src/cold.rs` (`cold_ln_kappa`)
with centroid dynamics would drop the corner cut.
**Difficulty.** High for a real-time centroid run. Low value for this
rate code.

### Hele–Althorpe Matsubara dynamics

Timothy J. H. Hele, Michael J. Willatt, Andrea Muolo, and Stuart C.
Althorpe, “Boltzmann-conserving classical dynamics in quantum
time-correlation functions: ‘Matsubara dynamics’,” *J. Chem. Phys.*
**142**, 134103 (2015).
[10.1063/1.4916311](https://doi.org/10.1063/1.4916311).

The fetched abstract keeps the smooth Matsubara modes of a free ring
polymer inside an otherwise classical Liouvillian, and says the
resulting dynamics is too expensive for complex systems. The free
Matsubara factor in this tree is `crates/spectral-instanton/src/spectral.rs` (`log_two_sinh`).
`crates/spectral-instanton/src/orbit.rs` (`fluctuation_nq`) sizes one fluctuation grid. The Hill
section already chooses a mode count in `crates/spectral-instanton/src/hill.rs` (`select_modes`),
applied at `hill.rs:1039-1044`, and adds a sinh tail at `hill.rs:1070-1073`.
Real-time Matsubara dynamics is absent.

**Code.** Proposal. A further frequency cutoff would change
`crates/spectral-instanton/src/cbe.rs` (`hill_grid`), which `cbe_ln_kappa`
calls at `cbe.rs:829`,
and `crates/spectral-instanton/src/orbit.rs` (`fluctuation_nq`).
`spectral_kappa_seeded` (`crates/spectral-instanton/src/cbe.rs`
(`spectral_kappa_seeded`)) calls `surrogate_orbit` at `cbe.rs:581`
(`orbit.rs:882`) and sizes the grid with `fluctuation_nq` at
`cbe.rs:594`. It would not replace a determinant
the Hill path does not form.

**Win.** Speed only if that cutoff drops modes `select_modes` still
keeps. The paper’s real-time correlation is a different observable
from the instanton rate.
**Difficulty.** Moderate for a cutoff on top of `select_modes`.
Research if the goal is the real-time Matsubara correlation itself.

## Uniform asymptotics, exact WKB, and resurgence

### Uniform smoothing of a Stokes jump

Michael Victor Berry, “Uniform asymptotic smoothing of Stokes’s
discontinuities,” *Proc. R. Soc. Lond. A* **422**, 7–21 (1989).
[10.1098/rspa.1989.0018](https://doi.org/10.1098/rspa.1989.0018).

The abstract says that across a Stokes line, where one exponential in
an asymptotic expansion maximally dominates another, the multiplier of
the small exponential changes, and that if the series is truncated near
its least term the change is an error function of the singulant. That
is a Stokes jump between a dominant series and a subdominant
exponential. It is not the uniform approximation for two saddles that
coalesce.

`crates/spectral-instanton/src/net_saddle.rs` (`uniform_transmission`) returns one comparison
image or the refusal from `comparison_transmission`
(`net_saddle.rs:2188`). That refusal is the edge of the comparison
domain. `comparison_edge` (`net_saddle.rs:2262`) only bisects the
domain predicate. The meeting of the instanton with the barrier saddle
is a different uniform problem, and this paper does not treat it.
`DunhamFamily::factor` (`goswami_factor.rs:676`) evaluates \(G(\beta)\)
and the uniform and Kemble fluxes. A blend of `uniform_transmission`
with `uniform_kappa` (`instanton.rs:397`) is absent, and it would not
be an application of this paper.

**Code.** Proposal, and only as a smoothing of a subdominant
exponential in a series. The series object in the tree is
`Series::borel_bracket` (`resurgence.rs:246`). Nothing there calls an
error function of a singulant. Do not replace `uniform_transmission`
with this smoother.

**Win.** A smoother for the jump of a subdominant series, if such a
series is supplied. No claim about the rate at the crossover. The
identification with coalescing saddles is not in the paper.
**Difficulty.** High.

### Exact semiclassical expansions

Eric Delabaere, Hervé Dillinger, and Frédéric Pham, “Exact semiclassical
expansions for one-dimensional quantum oscillators,” *J. Math. Phys.*
**38**, 6126–6184 (1997).
[10.1063/1.532206](https://doi.org/10.1063/1.532206).

The verified exact-WKB source for this sweep. The title and venue fix
the scope: one-dimensional oscillators, all-order semiclassical
expansions. `goswami_factor.rs:4-5` defines the transmission through
\(W_0+W_2\) and stops at that second period. `dunham_family` is
`goswami_factor.rs:250`. `resurgence.rs:201`
(`Series::from_coefficients`) can hold a longer coefficient list.
Nothing in `goswami_factor.rs` calls it.

**Code.** Proposal. On a one-dimensional barrier, extend the period
loop in `dunham_family` past \(W_2\), store the coefficients in
`Series::from_coefficients`, and compare the transmission with
`crates/spectral-instanton/src/quantum_rate.rs` (`exact_eckart_rate`).

**Win.** Accuracy on one-dimensional barriers, past the second-order
Dunham factor, with an exact referee already in the tree. A
many-dimensional molecular rate is outside the paper’s stated setting.
**Difficulty.** High in one dimension. Research beyond that.

### Resurgent trans-series

Gerald V. Dunne and Mithat Ünsal, “Uniform WKB, multi-instantons, and
resurgent trans-series,” *Phys. Rev. D* **89**, 105009 (2014).
[10.1103/PhysRevD.89.105009](https://doi.org/10.1103/PhysRevD.89.105009).

The fetched abstract says that, for eigenvalues of a quantum problem
with degenerate harmonic wells, the perturbative series plus a global
eigenvalue condition determines the multi-instanton trans-series.
`resurgence.rs:1-29` describes the object the module actually holds:
coefficients \(\Gamma_n\), an S-fraction, and a Borel enclosure.
`Series::from_coefficients` is `resurgence.rs:201`,
`Series::borel_bracket` is `resurgence.rs:246`, and
`Series::prove_borel` is `resurgence.rs:257`. Every call of
`from_coefficients` and `borel_bracket` is in
`crates/spectral-instanton/tests/resurgence_hvp.rs` (the first of each
is at lines 71 and 172). `jet.rs:24` imports `Series` and does not call
those methods. `doublewell.rs` does not call them.
`crates/spectral-instanton/src/doublewell.rs` (`spectral_splitting`) is a single-kink splitting.
Multi-instanton sectors are absent.

**Code.** Proposal. Feed a splitting series into
`Series::from_coefficients`, and add the multi-instanton sectors before
reporting `crates/spectral-instanton/src/doublewell.rs` (`splitting`). Both the feed and the
sectors are new.

**Win.** Accuracy of a symmetric-well splitting beyond one instanton.
Synthesis: the paper’s observable is an eigenvalue. No speed claim.
**Difficulty.** Research.

### Picard–Lefschetz thimbles

Edward Witten, “Analytic Continuation of Chern-Simons Theory,”
[arXiv:1001.2933](https://arxiv.org/abs/1001.2933), AMS/IP Studies in Advanced Mathematics, pp. 347–446
(2011).
[10.1090/amsip/050/19](https://doi.org/10.1090/amsip/050/19).

The arXiv record names the author and states the framework: continue
an oscillatory path integral by replacing the real cycle with
steepest-descent cycles, and let Stokes jumps change which critical
points are attached. The DOI record confirms the title, the year, and
the pages.

No saddle list, action-crossing test, or contour-attachment function
exists in `resurgence.rs`. The module header at `resurgence.rs:1-29`
and the constructors at `resurgence.rs:201`, `resurgence.rs:246`, and
`resurgence.rs:257` are coefficient series, an S-fraction, and
Borel/Stieltjes witnesses. Picard–Lefschetz attachment is new
infrastructure, not a change to a hook already in that file.

What does exist on the golden-rule path is propagation of a signed
duration. `sector_det.rs:2045-2046` says a negative `duration` reverses
the Störmer step, and `golden.rs:2013-2015` (`durations_usable`)
accepts any finite nonzero split of the period. `golden.rs:366`
(`golden_rule_rate`) is the public entry. Those lines are not
intersection numbers. `crates/spectral-instanton/src/net_saddle.rs` (`uniform_transmission`) is
a real-axis comparison image, not a thimble sum.

**Code.** Proposal. Add an attachment rule that decides which saddles
contribute, and with what integer weight, when a duration changes sign
or two actions meet. The rule has no present function to edit.

**Win.** Accuracy of the contour. The Chern–Simons setting is not a
molecular rate. There is no in-tree exact referee for an inverted
molecular golden-rule rate.
**Difficulty.** Research.

## Functional determinants

### Gelfand–Yaglom

I. M. Gel'fand and A. M. Yaglom, “Integration in Functional Spaces and
its Applications in Quantum Physics,” *J. Math. Phys.* **1**, 48–69
(1960).
[10.1063/1.1703636](https://doi.org/10.1063/1.1703636).

The fetched abstract is a survey of Wiener and Feynman integration.
Later determinant papers, including Kirsten and McKane below, cite this
DOI as the source of the functional-determinant idea.
`crates/spectral-instanton/src/shooting.rs` (`primed_log_det`) does not store
`jacobi_monodromy`. It calls `multiple_shooting_log_abs` at
`shooting.rs:305`. The cold prefactor is the sector ratio at
`cold.rs:3683-3690`, not this shoot. Inside the Hill ratio the free
Matsubara piece is the product at `hill.rs:1064-1069`, and the modes
past the section are `sinh_tail` (`hill.rs:140`), added at
`hill.rs:1070-1073`. `log_two_sinh` (`spectral.rs:93`) is a different
term: `saddle_log_2sinh` is called at `cbe.rs:796`, and `cbe_ln_kappa`
adds that saddle factor at `cbe.rs:873`.

**Code.** A ratio of Jacobi solutions inside `primed_log_det` would
change the call at `kink_nufft.rs:1757` and the tests of
`primed_log_det`. It would not change `cold_ln_kappa` or
`cbe_ln_kappa`. Treating that edit as the cold-path overflow fix is
the wrong call site.

**Win.** None for the cold or CBE production rates on this commit.
**Difficulty.** Moderate for `uniform_column`. No production-rate
priority.

### Forman boundary determinant

Robin Forman, “Functional determinants and geometry,” *Invent. Math.*
**88**, 447–493 (1987).
[10.1007/BF01391828](https://doi.org/10.1007/BF01391828).
Correction, same author and title, *Invent. Math.* **108**, 453–454
(1992),
[10.1007/BF02100614](https://doi.org/10.1007/BF02100614).
The fetched erratum says the error is in part 2 of Lemma 3.1 of the
1987 paper, and that the corrected statement is the case of odd order.
The rest of the lemma is unchanged. The even-order case is not the
correction.

The 1987 abstract states the usable fact: the zeta-regularized
determinant is determined by the boundary values of the solutions, and
on a finite interval that is the determinant of a finite matrix.
`forman_tangent_trace` (`sector_det.rs:621`) evaluates tangent traces
of a moving kernel. The comment at `sector_det.rs:615-620` takes the
Morse index from the inertia of the border \(L+K\). That border is not
Forman’s boundary matrix. The golden-rule endpoint
block that does exist is the private `endpoint_det` at `golden.rs:1716`.
`jacobi_monodromy` (`shooting.rs:335`) is the Morse-index product, not
the CBE determinant.

**Code.** Proposal. Build Forman’s boundary matrix, apply the 1992
correction in the odd-order case, and use it from `golden.rs:1716`.
Sharing it with the periodic CBE rate would also replace the Hill call at
`cbe.rs:840`, which is a separate decision. The matrix is absent.

**Win.** One determinant for the golden-rule endpoints and, only if
the second replacement is made, for the periodic rate. Speed is
secondary.
**Difficulty.** High. The 1992 correction to part 2 of Lemma 3.1 for odd
order has to be in the implementation, and the two callers are
different operators today.

### Kirsten–McKane zero-mode extraction

Klaus Kirsten and Alan J. McKane, “Functional determinants for general
Sturm–Liouville problems,” *J. Phys. A* **37**, 4649–4670 (2004).
[10.1088/0305-4470/37/16/014](https://doi.org/10.1088/0305-4470/37/16/014).

The fetched abstract covers systems of Sturm–Liouville operators with
general boundary conditions, negative eigenvalues, and the determinant
with a zero mode removed. The proof route named there is the zeta
function. That zeta extraction is absent.

The CBE production path already removes the time-translation mode with
analytic mass-weighted Fourier coefficients. The comment is at
`hill.rs:966-967`, and the call to `bordered_primed_logabs` is at
`hill.rs:1057-1059`, inside `hill_log_ratio_bordered` (`hill.rs:968`),
which `cbe_ln_kappa` calls at `cbe.rs:840` and `score_at`
(`cbe.rs:1028`) calls at `cbe.rs:1064`.
`bordered_primed_logabs` (`linalg.rs:739`) uses the algebraic border
identity in the comment at `linalg.rs:732-733`. `primed_logabs`
(`linalg.rs:668`) drops the `n_remove` eigenvalues nearest zero
(`linalg.rs:663-664`). `hill.rs:1062` calls `primed_logabs` only when
`hill_log_ratio_tol_impl` has no phase (`hill.rs:1053`).
`hill_log_ratio_bordered` always passes a phase (`hill.rs:989`), so
`cbe_ln_kappa` does not take the `primed_logabs` branch.
`cancelled_shift_logdet` (`linalg.rs:789`) is a different routine. Its
caller outside tests is `detprime.rs:282`.
`shooting.rs:1364-1376` phase-aligns the translation mode when
`n_remove == 1`, through `phase_mode` (`shooting.rs:1717`).

**Code.** Proposal. A zeta-function formula would be new code beside
`sector_ratio_impl` (`sector_det.rs:1929`). The cold path reaches it
through `sector_ratio_with_options` (`sector_det.rs:1902`) or
`sector_ratio_with_verified_reflection` (`sector_det.rs:1915`). It is
not a repair of a missing border on `cbe_ln_kappa`.

**Win.** None as a fix for the CBE zero mode: that border is already
`hill.rs:1057-1059`. An alternate cold determinant is a research
comparison against the sector ratio, not a demonstrated low-temperature
error in the current rate.
**Difficulty.** High. The production border should stay while any
comparison is scored.

### Bornemann Nyström–Fredholm quadrature

Folkmar Bornemann, “On the numerical evaluation of Fredholm
determinants,” *Math. Comp.* **79**, 871–915; the DOI record is dated
2009 and the arXiv journal reference says 2010.
[10.1090/S0025-5718-09-02280-7](https://doi.org/10.1090/S0025-5718-09-02280-7),
[arXiv:0804.2543](https://arxiv.org/abs/0804.2543).

The fetched abstract and paper text prove that a Nyström discretization
with Gauss–Legendre or Clenshaw–Curtis quadrature approximates a
Fredholm determinant with an error of the same order as the quadrature
error on the kernel, exponentially small for an analytic kernel. The
CBE fluctuation matrix is the Fourier section built at `hill.rs:1051`
(`real_hill_matrix`) and reduced at `hill.rs:1059`. A Nyström matrix
for a second-kind integral operator is absent.
`crates/spectral-instanton/src/galerkin.rs` (`quadrature_self_check`) checks a spectral
quadrature weight, not a Fredholm determinant.

**Code.** Proposal. Convert \(-d^2/d\tau^2+W(\tau)\) to a second-kind
integral operator and evaluate that determinant in place of the section
at `hill.rs:1051`, which is the matrix behind `cbe.rs:840`.

**Win.** Speed and accuracy of the CBE prefactor when \(W\) is
analytic, if the Nyström size is smaller than the Fourier section
`select_modes` (`hill.rs:783`) keeps. Same one-loop rate as a converged
ring-polymer instanton. The Hill matrix is not already Bornemann’s
kernel.
**Difficulty.** Moderate.

## Trace formulas

### Gutzwiller periodic-orbit trace

Martin C. Gutzwiller, “Periodic Orbits and Classical Quantization
Conditions,” *J. Math. Phys.* **12**, 343–358 (1971).
[10.1063/1.1665596](https://doi.org/10.1063/1.1665596).

The trace formula writes a spectral density as a sum over periodic
orbits and their repetitions, with a Maslov phase. The phase helper in
the tree is `crates/spectral-instanton/src/morse_index.rs` (`maslov_phase`). A one-orbit
truncation was measured in
`docs/measurements/trace-formula-rate-2-closed.md` (lines 9–18): the
alternating repetition sum collapses to Kemble’s factor and reproduces
the existing Eckart thermal rate, with no gain. Lines 25–31 of that
note say the stored rows off the symmetric Eckart barrier are not a
trace-formula rate. No trace-formula entry point remains in
`quantum_rate.rs`.

**Code.** Proposal. A sum over distinct orbits would be new. The
measurement note says the phase used for the one-orbit sum was not
established by the abstracts checked there.
`crates/spectral-instanton/src/doublewell.rs` (`spectral_splitting`) is a single-kink splitting,
not that sum.

**Win.** None on the symmetric Eckart thermal rate already compared
with Kemble in the measurement note.
**Difficulty.** Research.

## Spectral and rational approximation

### AAA rational approximation

Yuji Nakatsukasa, Olivier Sète, and Lloyd N. Trefethen, “The AAA
Algorithm for Rational Approximation,” *SIAM J. Sci. Comput.* **40**,
A1494–A1522 (2018).
[10.1137/16M1106122](https://doi.org/10.1137/16M1106122),
[arXiv:1612.00337](https://arxiv.org/abs/1612.00337).

The abstract introduces a barycentric rational approximant, with greedy
support points and no user parameters. It does not mention Froissart
doublets. The body does. It says numerical Froissart doublets usually
do not appear, and that when they do they can usually be removed by one
further least-squares step.
Temperature ladders re-solve the orbit at `climb.rs:1279`
(`TemperatureClimb::continue_beta`) and `orbit.rs:1027`
(`find_instanton_continue`). AAA is absent. The series enclosure in
`resurgence.rs` is an S-fraction (`resurgence.rs:16-20`), exposed as
`Series::bracket` at `resurgence.rs:225` and as `Series::borel_bracket`
at `resurgence.rs:246`. `crates/spectral-instanton/src/goswami_factor.rs` (`clenshaw`) evaluates
a Chebyshev fit.

**Code.** Proposal. Approximate \(S(\beta)\) and the prefactor from
solved rungs inside `continue_beta`. The body’s cleanup, one further
least-squares step when a numerical doublet is present, is absent.
The abstract does not make that cleanup a required part of the
algorithm.

**Win.** Speed of a temperature ladder: intermediate temperatures
become evaluations of the rational function. Accuracy is the accuracy
of that fit. The paper treats the approximation problem, not chemical
rates.
**Difficulty.** Moderate.

### Chebyshev chopping

Jared L. Aurentz and Lloyd N. Trefethen, “Chopping a Chebyshev Series,”
*ACM Trans. Math. Softw.* **43**(4), Article 33, pp. 1–21 (2017).
[10.1145/2998442](https://doi.org/10.1145/2998442).

The fetched abstract defines the Chebfun rule: round a function to a
working tolerance by building a Chebyshev series and chopping it where
the tail is noise. `orbit.rs:855-857`, inside `truncate_to_tail`
(`orbit.rs:841`), halves the cosine count while that count is even and
at least 8 and the tail of the dropped half is below `eta`. The result
can be 4. The comment at `orbit.rs:837-838` calls the same cut a
power-of-two length. `trim_tail` (`orbit.rs:817`) uses the same loop at
`orbit.rs:831-833`. The surrogate path calls `truncate_to_tail` at
`orbit.rs:975`. `dealias_m`
(`galerkin.rs:15-17`) returns twice the cosine count.
`soft_cosine_count` (`galerkin.rs:1324`) keeps higher cosines while
their kinetic diagonal does not exceed the reactant curvature
(`galerkin.rs:1334-1336`). The chopping rule itself is absent.

**Code.** Proposal. Replace the halving test at `orbit.rs:855-857`
with the chopping rule, and pass that length to `dealias_m`
(`galerkin.rs:15`) and to `crates/spectral-instanton/src/galerkin.rs` (`newton_cc`), called from
`orbit.rs:264`).

**Win.** Speed. The cosine degree would track the tolerance instead of
repeated halving, which is the spectral advantage over a bead count
that grows with \(\beta\). Accuracy depends on the chop keeping the
signal.
**Difficulty.** Low.

### Floquet–Fourier–Hill spectrum

Bernard Deconinck and J. Nathan Kutz, “Computing spectra of linear
operators using the Floquet–Fourier–Hill method,” *J. Comput. Phys.*
**219**, 296–321 (2006).
[10.1016/j.jcp.2006.03.020](https://doi.org/10.1016/j.jcp.2006.03.020).

The method puts a Floquet exponent into a Fourier series for the
eigenfunction and truncates the resulting Fourier–Galerkin matrix. It
does not insert a Floquet multiplier into a collocation grid.
`hill_log_ratio_bordered` builds the μ=0 real section through
`real_hill_matrix` at `hill.rs:1051` (`hill.rs:417`) and, because it
passes a phase at `hill.rs:989`, returns the bordered log-determinant
from `hill.rs:1059`. It does not return Floquet exponents. The cold and
CBE rates do not call `segment_monodromy`.

**Code.** Proposal. Add a Floquet–Fourier–Hill eigenvalue readout;
nothing in `hill.rs` currently extracts exponents from
`real_hill_matrix` at `hill.rs:417`. Pass the finite part, after the
free Matsubara piece, back into `cbe_ln_kappa`
(`cbe.rs:840`; `ratio.raw` at `cbe.rs:857`). That is an alternate output
of the production Hill matrix, not a replacement of a monodromy
product the rate does not form.

**Win.** Unproven on this commit. It is worth a comparison with the
bordered log-det if the section at large mode counts loses digits. It
is not a low-temperature overflow fix for `cold_ln_kappa`.
**Difficulty.** Moderate.

## Verified numerics

### Interval Newton existence test

R. E. Moore, “A Test for Existence of Solutions to Nonlinear Systems,”
*SIAM J. Numer. Anal.* **14**, 611–615 (1977).
[10.1137/0714040](https://doi.org/10.1137/0714040).

The fetched abstract gives a sufficient condition for a solution of a
nonlinear system, using the interval Newton operator of Krawczyk, with
a guaranteed error bound. That operator is the one in the next entry:
it needs the interval Jacobian on the whole box, not a point matvec and
not an interval residual alone. The orbit Newton records steps on
`crates/spectral-instanton/src/newton.rs` (`NewtonIterate`) and solves in `crates/spectral-instanton/src/galerkin.rs` (`newton_cc`)
(`newton_cc`). The interval Jacobian is absent. Interval `exp` and
`log` in `certified_math.rs` are behind `#[cfg(test)]` at
`certified_math.rs:26` and `certified_math.rs:31` (the functions are
lines 27 and 32).

**Code.** Proposal. After one accepted step of `newton_cc`, evaluate
Krawczyk’s operator. The interval Jacobian of that map is new. An
interval residual is not the test.

**Win.** A certificate that the discrete orbit exists in a box. The
present Newton reports a residual (`newton.rs:61-65`), which is a
different statement. The certificate does not by itself move
\(\ln\kappa\) closer to `exact_eckart_rate`.
**Difficulty.** High. The interval Jacobian has to be formed through
`Pes`.

### Krawczyk operator

R. Krawczyk, “Newton-Algorithmen zur Bestimmung von Nullstellen mit
Fehlerschranken,” *Computing* **4**, 187–201 (1969).
[10.1007/BF02234767](https://doi.org/10.1007/BF02234767).

The operator is
\(\tilde y - Y f(\tilde y) + (I - Y F'([x]))([x] - \tilde y)\).
\(F'([x])\) is an interval enclosure of the Jacobian on the box. \(Y\)
is a point matrix that approximates the inverse of the Jacobian.
Moore’s test is this operator. `jacobian_matvec`
(`crates/spectral-instanton/src/galerkin.rs`) multiplies the point action
Hessian by one direction at `galerkin.rs:321`. The function comment
starts at `galerkin.rs:315`. That product is not \(F'([x])\) and it is not
\(Y\). No Krawczyk update is present in `newton.rs`.

**Code.** Proposal. The update needs both \(Y\) and \(F'([x])\). A point
factorization can be a candidate for \(Y\). `jacobian_matvec` does not
supply either matrix. The interval residual of \(f\) is only the term
\(f(\tilde y)\).

**Win.** The same existence certificate as the Moore test. It does not
move \(\ln\kappa\).
**Difficulty.** High. The interval Jacobian is the same missing object
that makes the Moore test High. An interval residual alone does not
lower the rating.

## Periodic Schur and shooting

### Periodic Schur decomposition

Adam W. Bojanczyk, Gene H. Golub, and Paul Van Dooren, “Periodic Schur
decomposition: algorithms and applications,” *Proc. SPIE* **1770**,
31–42 (1992). The DOI record gives the first page. The publisher record
for this article is 12 pages, so the range runs through 42.
[10.1117/12.130915](https://doi.org/10.1117/12.130915).

The decomposition is a unitary reduction of a sequence of matrices that
returns the eigenvalues of their product without forming the product.
Kurt Lust, “Improved numerical Floquet multipliers,” *Int. J.
Bifurcation Chaos* **11**, 2389–2410 (2001),
[10.1142/S0218127401003486](https://doi.org/10.1142/S0218127401003486),
reports that an explicit monodromy loses accuracy on very large and
very small multipliers, and that the periodic Schur form recovers them
up to the time-discretization error.

On this commit the production rates do not form that product.
`cbe_ln_kappa` uses `hill_log_ratio_bordered` at `cbe.rs:840` (`ratio.raw`
at `cbe.rs:857`).
`cold_ln_kappa` uses the sector ratio (`cold.rs:3683-3690`).
`multiple_shooting_log_abs` (`shooting.rs:1309`) states at
`shooting.rs:1304-1308` that local transfers are split before their
condition number reaches the orthogonality resolution and that the
periodic determinant is taken without a collapsed monodromy. The
within-block products are the multiplies at `shooting.rs:1346-1358`.
The full-period product is `jacobi_monodromy` (`shooting.rs:335-347`),
used by `morse_certificate` (`morse_index.rs:82`) at `morse_index.rs:96`.
The golden-rule
segment product is `segment_monodromy` (`sector_det.rs:2105`), called
at `golden.rs:1237`.

**Code.** Proposal, and only for those products: the within-block
factors at `shooting.rs:1346-1358`, the Morse product at
`shooting.rs:341-347`, and the golden-rule segment at `golden.rs:1237`.
Periodic Schur is absent. Applying it inside `cbe_ln_kappa` or
`cold_ln_kappa` has no monodromy argument to replace.

**Win.** None for the CBE or cold low-temperature rate as those
functions are written. A stability gain is possible for
`morse_certificate` and for `golden.rs:1237`, where a product is
actually formed.
**Difficulty.** Moderate for the \(2d\times 2d\) factors that do exist.
It is not the first production change.

### Floquet shooting without the circuit matrix

Thomas F. Fairgrieve and Allan D. Jepson, “O. K. Floquet Multipliers,”
*SIAM J. Numer. Anal.* **28**, 1446–1462 (1991).
[10.1137/0728075](https://doi.org/10.1137/0728075).

The fetched abstract names two accuracy losses: a multiplier at 1 that
is nearly defective, and multipliers that are large. The proposed fix
avoids building the circuit matrix and uses the known multiplier at 1.
The spectral shoot already avoids the collapsed circuit matrix
(`shooting.rs:1304-1308`) and, when `n_remove == 1`, phase-aligns the
translation mode (`shooting.rs:1364-1376`) with the analytic
`phase_mode` at `shooting.rs:1717`. `crates/generic-pes-rate/src/ring.rs` (`time_shift_vector`)
is the bead ring’s time-shift vector, consumed by `rate.rs:128` and
`rate.rs:171`. It is not the phase mode of the spectral shoot.

**Code.** No change that routes the spectral shoot through
`time_shift_vector`. A remaining proposal is to extend phase alignment
inside `multiple_shooting_log_abs` from the `n_remove == 1` branch
(`shooting.rs:1364`) to `n_remove > 1`. That would widen
`phase_aligned_transfers` (`shooting.rs:1432`). The Hill path already
drops six rigid modes and the reaction coordinate. The comment is
`cbe.rs:23` and `HILL_REMOVE` is `cbe.rs:24`, passed into
`analytic_kernel_vectors` at `hill.rs:1057-1058`. Widening the shoot
does not touch `cbe_ln_kappa`.

**Win.** None on the CBE Hill border, which removes the translation
mode at `hill.rs:1057-1059`. The bead vector at `ring.rs:132` is
already the zero mode of the bead fluctuation.
**Difficulty.** Moderate for a wider phase alignment inside
`multiple_shooting_log_abs`. Low value for the production rates.

## Multigrid in imaginary time

Wolfhard Janke and Tilman Sauer, “Path integral Monte Carlo using
multigrid techniques,” *Chem. Phys. Lett.* **201**, 499–505 (1993).
[10.1016/0009-2614(93)85108-Z](https://doi.org/10.1016/0009-2614(93)85108-Z).

The fetched paper treats Euclidean path integrals. Local Metropolis
updates have autocorrelation times that grow as the square of the
number of beads in the continuum limit. For the W-cycle with piecewise
constant interpolation on a quadratic potential, the paper states that
the autocorrelation times are independent of the bead count, and hence
that cycle removes the critical slowing down. On the convex potential
the text says this elimination appears complete at least for the even
moment, and that the V-cycle exponent seems to approach a value close
to 1. On the double well the text says the W-cycle eliminates the
slowing down, while the V-cycle gives values of \(z\) a little less
than 1. The V-cycle reduces the exponent. It does not remove the
slowing down. The instanton solve is a minimization, so the Monte Carlo
acceptance step does not transfer.
No multigrid preconditioner is present.
`crates/spectral-instanton/src/galerkin.rs` (`minres_preconditioned`)
takes a positive diagonal `stiffness` (`galerkin.rs:592-595`).
`crates/generic-pes-rate/src/ring.rs` (`optimize`) and
`crates/spectral-instanton/src/factorized.rs` (`FactorizedRing::gradient`)
do not build a coarse time grid.

**Code.** Proposal. A coarse-grid kinetic operator is new. The present
MINRES argument is the diagonal, so the operator does not fit
`minres_preconditioned` until that signature grows. The same hierarchy
could smooth `optimize`. Synthesis: the hierarchy is the one in the
path-integral paper; the acceptance step is not.

**Win.** Speed of the bead referee `crates/generic-pes-rate/src/ring.rs`
(`optimize`). The spectral orbit already drops high cosines in
`truncate_to_tail` (`crates/spectral-instanton/src/orbit.rs`).
No accuracy change in the converged rate.
**Difficulty.** Moderate for a W-cycle on the bead kinetic piece, once
the MINRES argument can be more than the diagonal at `galerkin.rs:592-595`.
The V-cycle is the cycle that only reduces the exponent. High for a
nonlinear multigrid of the orbit.

## Chirped pulse-shape bases

D. Goswami, “Decoherence control in quantum computing with simple
chirped pulses,” *Pramana* **59**, 235–242 (2002).
[10.1007/s12043-002-0113-5](https://doi.org/10.1007/s12043-002-0113-5).
The same author’s shaping review is D. Goswami, “Optical pulse shaping
approaches to coherent control,” *Phys. Rep.* **374**, 385–481 (2003),
[10.1016/S0370-1573(02)00480-5](https://doi.org/10.1016/S0370-1573(02)00480-5).

The 2002 paper, read from the journal text, uses a linearly chirped
pulse and phase-modulated overlapped Gaussians as the concrete shapes.
The 2003 review is the catalogue of optical pulse-shaping bases by the
same D. Goswami. Neither paper discusses imaginary-time instantons.
The Dunham factor in `goswami_factor.rs:250` is a different author and
a different object.

The cold map in the tree is the arcsinh reparametrization documented at
`chirp.rs:1-13`. `crates/spectral-instanton/src/chirp.rs` (`evaluate`) and `chirp.rs:232`
(`fitted_map`) evaluate and fit that map. `crates/spectral-instanton/src/cold.rs` (`cold_ln_kappa`) is the rate that consumes it. A linearly chirped
Gaussian, with a quadratic spectral phase, is absent.

**Code.** Proposal. Add that shape as another map beside the arcsinh
map, and select it from `cold_ln_kappa` when the kink width is the
sweep parameter.

**Win.** Speed if a two-parameter chirped envelope matches a localized
kink that the arcsinh series still resolves with many coefficients.
Accuracy is unknown on an asymmetric barrier and has to be scored
against `crates/spectral-instanton/src/quantum_rate.rs` (`cold_eckart_rate`) before the map
becomes the default. Synthesis throughout the transfer from optics to
the Euclidean orbit.
**Difficulty.** Moderate. The grid and the referee exist. The shape
does not.

## Gaussian-process surrogates for rates

Gabriel Laude, Danilo Calderini, David P. Tew, and Jeremy O. Richardson,
“Ab initio instanton rate theory made efficient using Gaussian process
regression,” *Faraday Discuss.* **212**, 237–258 (2018).
[10.1039/C8FD00085A](https://doi.org/10.1039/C8FD00085A).

The fetched paper fits a local Gaussian process around the tunnelling
path, in rotationally invariant internals, trains on energies,
gradients, and Hessians, and iterates until the rate matches the
on-the-fly instanton. For H + CH\(_4\) the text reports fewer than 50
potentials and gradients, an order-of-magnitude reduction in gradient
evaluations, Hessians reduced from 64 to 8, and rates within 1% of the
on-the-fly ab initio instanton. Those figures are for that reaction
and that electronic-structure protocol.

The tree has a different loop. `crates/spectral-instanton/src/orbit.rs` (`surrogate_orbit`)
refits and returns to the true surface when the true residual stalls.
The stall ratio is `crates/spectral-instanton/src/orbit.rs`
(`set_surrogate_stall_ratio`; `orbit.rs:873`).
`crates/spectral-instanton/src/gpridge.rs` (`GpCurvaturePes::learn_points`;
`gpridge.rs:314`) takes energies and gradients. Rotationally invariant internals, Hessian training, and
a stop on path agreement are absent.

**Code.** Proposal, inside `surrogate_orbit` and `learn_points`. Add
the missing coordinates and Hessian training, and stop on the paper’s
path test. Keep a final true-surface call to the bordered Hill ratio
at `cbe.rs:840` inside `cbe_ln_kappa`.

**Win.** Speed of an on-the-fly rate, at the paper’s reported cost
ratio when the same protocol applies. The converged value is the
instanton rate, so the accuracy gain against a plain ring-polymer
instanton is the removal of surrogate bias.
**Difficulty.** Moderate. The surrogate hook exists. The coordinate
system and the Hessian training do not.

## Ranked implementation list

Ranked by what would move `cbe_ln_kappa`, `cold_ln_kappa`, or
`find_instanton` relative to a finite-bead ring-polymer instanton and
to one-loop instanton theory, given the lines above. Periodic Schur,
the Fairgrieve circuit matrix, and a Kirsten–McKane replacement of the
CBE border are not in this list. Those three do not change the
determinants the production rates call.

| Rank | Method | First change | Win | Difficulty |
|---:|---|---|---|---|
| 1 | Chebyshev chopping | `orbit.rs:855-857`, inside `truncate_to_tail` | Speed: chop to the tolerance instead of halving | Low |
| 2 | 2016 microcanonical probability beside the existing flux | `goswami_factor.rs:250` and `goswami_factor.rs:676`; the integral is not absent | Comparison with the 2016 cumulative probability | High |
| 3 | Laude local Gaussian process | `crates/spectral-instanton/src/orbit.rs` (`surrogate_orbit`); Hessian training is absent | Speed of on-the-fly rates at the same instanton value | Moderate |
| 4 | Bornemann Fredholm quadrature | `hill.rs:1051`, the matrix behind the `cbe_ln_kappa` call at `cbe.rs:840` | CBE prefactor cost for analytic curvature | Moderate |
| 5 | Perturbative instanton correction | `gamma2.rs:3685` and `gamma2.rs:3722`, then `crates/spectral-instanton/src/cbe.rs` (`cbe_ln_kappa`) | Accuracy beyond the harmonic prefactor | High |
| 6 | AAA continuation in \(\beta\) | `crates/spectral-instanton/src/climb.rs` (`continue_beta`); AAA is absent | Speed of temperature ladders | Moderate |
| 7 | Berry Stokes smoothing of a series | `resurgence.rs:246`; not the coalescence at `net_saddle.rs:2252` | Smoother for a subdominant exponential | High |
| 8 | Exact WKB past \(W_2\) | `goswami_factor.rs:4-5` and `goswami_factor.rs:250` | One-dimensional accuracy against `exact_eckart_rate` | High |
| 9 | D. Goswami chirped pulse shape | Absent beside `chirp.rs:1-13`; wire from `crates/spectral-instanton/src/cold.rs` (`cold_ln_kappa`) | Possible cold-path speed; score before adopting | Moderate |
| 10 | Krawczyk existence test | Interval Jacobian absent. `galerkin.rs:321` (`jacobian_matvec`) is not \(Y\) and not \(F'([x])\) | A certificate of a coefficient box | High |

Rank 1 is the cheapest change on the spectral orbit that is actually
open: the tail cut is the halving loop at `orbit.rs:855-857`. Rank 2
compares the flux at `goswami_factor.rs:676` with the 2016
microcanonical probability. Rank 3 is the ab initio speed change and
does not alter the rate formula. Rank 4 is the proposal that touches
the CBE fluctuation matrix. Rank 5 waits on the collective-mode
refusals. Rank 6 is continuation in \(\beta\). Rank 7 smooths a
subdominant series and is not the crossover coalescence. Rank 8 is a
longer one-dimensional period. Rank 9 is a second shape beside the
arcsinh map at `chirp.rs:1-13`, accepted only if `cold_eckart_rate`
says so. Rank 10 is the same interval Jacobian as the Moore test. It
does not move \(\ln\kappa\).
