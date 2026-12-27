# Recurrence-matched chirp and cosine-tail grid measurements

Base: `95e6708daf5fbf9a0f5bf6442c4a67fb376d16c6`, which contains
`42a8d26b4cc6fecbba702c023119871cbab90922`.
The measurements used rustc 1.88.0, one test thread, and one BLAS thread.

## What the recurrence paper actually optimizes

Goodson, Goswami, Rabitz, and Warren write the laboratory field as
`E(t) = A(t) exp(i omega(t) t)` and define
`omega(t) = omega_0 + phi_dot(t)` in Eq. (3).  Equation (4) expresses the
same field through the rotating-frame offset.  Their construction is not an
action-angle map.  Equations (9)--(11) propagate the ground and target
packets backward from the desired recurrence time.  If
`Phi(t) = <Psi_E(t)|Psi_G(t)>`, Eq. (12) gives the forward optimal field as
the conjugate of the temporally inverted overlap.

For the model calculation, Eqs. (13) and (14) define the Morse potential and
its range parameter.  Equation (15),

`E_v = omega_e (v + 1/2) - omega_e chi_e (v + 1/2)^2`,

implies the adjacent spacing
`E_(v+1) - E_v = omega_e [1 - 2 chi_e (v + 1)]`.
Equation (16) relates `chi_e` to the Morse parameters.  The text following
Fig. 2 says that higher levels have longer periods and therefore must be
populated first.  The nearly linear negative chirp is an observed result of
the overlap optimization, not a separately imposed level-spacing equation.

These equations do not transfer to an instanton as a local-frequency rule.
A fixed-energy periodic orbit has one action-angle frequency
`Omega(E) = 2 pi / beta`; using it as `d phi / d tau` gives the identity map.
A pointwise “local period” is not an action-angle quantity and becomes
singular at turning points.  Candidate (a) therefore adds no node adaptation.

The Taylor phase in Eq. (1) of Goswami's open phase-modulation papers,
`phi(t) = sum_n b_n t^n` and
`phi_dot(t) = sum_(n>=1) n b_n t^(n-1)`, parameterizes a laser detuning.
Odd and even polynomial terms do not supply the endpoint parity and
monotonicity required by the half-period cosine grid.  Candidate (b) would
add parameters without an instanton objective.

Candidate (c) is the direct analogue of Eq. (12): optimize the represented
object against the desired final objective.  The implementation retains the
existing analytic arcsinh map and the kinetic-moment centre.  It selects
among width factors `0.5, 0.75, 1, 1.5, 2` by minimizing

`J = sum_(k >= 3K/4,a) m_a k^2 c_(k,a)^2 /
     sum_(k >= 1,a) m_a k^2 c_(k,a)^2`.

Each candidate uses the existing reprojection routine and makes no surface
call.  `ColdGridMap::CosineDecay` and CLI option
`--grid-map cosine-decay` are opt-in; the default is unchanged.

## Supported rows

Counts below exclude the CLI's minimum and saddle prelude, matching the
provided baseline convention.  “Tail” is `J` on the returned basis.

| system | K | map | cosines | Newton | HVPs | forces | tail |
|---|---:|---|---:|---:|---:|---:|---:|
| proton | 150 | base | 48 | 27 | 9,341 | 2,122 | 1.808e-16 |
| proton | 150 | cosine decay | 24 | 28 | 8,361 | 1,641 | 1.273e-13 |
| proton | 100 | base | 96 | 35 | 35,900 | 4,424 | 6.232e-26 |
| proton | 100 | cosine decay | 96 | 32 | 38,604 | 4,373 | 4.508e-29 |
| proton | 50 | base | 192 | 39 | 55,466 | 5,847 | 3.821e-23 |
| proton | 50 | cosine decay | 96 | 36 | 68,035 | 3,934 | 6.314e-15 |
| CBE | 150 | base | 48 | 24 | 21,458 | 2,065 | 1.933e-13 |
| CBE | 150 | cosine decay | 48 | 25 | 18,806 | 1,802 | 1.465e-14 |
| CBE | 100 | base | 96 | 34 | 51,467 | 3,947 | 2.172e-16 |
| CBE | 100 | cosine decay | 96 | 34 | 50,690 | 3,947 | 1.328e-17 |

CBE 100 K is the regression-free row: 777 fewer HVPs, unchanged forces and
Newton count, and a smaller returned tail fraction.  CBE 150 K saves 2,652
HVPs and 263 forces but adds one Newton step.  Proton 150 K saves 980 HVPs
and 481 forces but adds one Newton step and has a larger returned tail
fraction because it stops at 24 rather than 48 cosines.  Proton 100 and 50 K
save forces and Newton steps but increase HVPs.  The option should therefore
be selected per rate row rather than made the default.

## Real-system arms

The CBE analytic surface is the H + CH4 reaction model.  The production
solver was also run at 300 K, where the independent i-PI value is
`kappa = 9.7126498`, and at 150 K.  These rows include the full orbit and
determinant calculation.

| system | K | map | ln kappa | cosines | Newton | HVPs | forces | tail |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| H + CH4 | 300 | kinetic moments | 2.2734063036154235 | 12 | 14 | 6,272 | 827 | 1.945e-9 |
| H + CH4 | 300 | cosine decay | 2.2734073218386506 | 12 | 12 | 5,895 | 645 | 3.181e-10 |
| H + CH4 | 150 | kinetic moments | 11.450259563994736 | 48 | 24 | 21,458 | 2,065 | 1.933e-13 |
| H + CH4 | 150 | cosine decay | 11.450259544321117 | 48 | 25 | 18,806 | 1,802 | 1.465e-14 |

At 300 K, cosine decay saves 377 HVPs, 182 forces, and two Newton steps.
At 150 K, it saves 2,652 HVPs and 263 forces while adding one Newton step.
It is a win on H + CH4 at both requested temperatures.

These rows use the default `ColdCurvature::Surface` route.

With the opt-in `ColdCurvature::Carried` route, the same arms count:

| BLAS | K | map | cosines | Newton | HVPs | forces |
|---|---:|---|---:|---:|---:|---:|
| Netlib | 300 | kinetic moments | 12 | 19 | 5,768 | 916 |
| Netlib | 300 | cosine decay | 12 | 20 | 5,599 | 749 |
| Netlib | 150 | kinetic moments | 48 | 29 | 18,659 | 2,160 |
| Netlib | 150 | cosine decay | 48 | 33 | 18,459 | 1,924 |
| OpenBLAS | 300 | kinetic moments | 12 | 23 | 5,624 | 1,031 |
| OpenBLAS | 300 | cosine decay | 12 | 25 | 5,624 | 967 |
| OpenBLAS | 150 | kinetic moments | 48 | 33 | 16,607 | 2,272 |
| OpenBLAS | 150 | cosine decay | 48 | 33 | 18,468 | 1,912 |

When the carried orbit cannot be built, the rate is recomputed from the
start on the surface route, and `ColdRate::carried_fallback` records the
reason and the abandoned attempt's forces and HVPs.  Where the Weyl gap does
not settle the enclosed index of the final orbit, the test of the surface route
takes over on that orbit, and the same field records it.  The other refusals at
the final orbit (the index, the saddle enclosure, the bar) are returned, not
retried.  At the pre-CODATA proton 50 K row under OpenBLAS,
the carried continuation reaches a branch point whose surface Newton step
is rejected from a predictor that already meets the residual target.  The
rate is then the surface route's bit for bit, after 29,812 abandoned forces
and 349,102 abandoned HVPs.  Under Netlib the same row converges on the
carried route with 24,436 forces and 283,531 HVPs.

The Rust solver has no GFN2-xTB process adapter.  Running thousands of
`dxtb` analytic HVPs through an ad hoc adapter would not measure this
implementation.  The malonaldehyde arm therefore uses the deposited
converged GFN2-xTB paths of the malonaldehyde arm (the path files are not
deposited in this repository).  Each uniform
cosine path was re-expanded with the production `fitted_map`,
`decay_fitted_map`, and `reproject` routines on the production dealiasing
grid.  `K_eta` is the smallest retained mode count for which the omitted
mass-weighted derivative energy is at most `2e-6` of the total.  `J` is the
production last-quarter objective.  The rates are the deposited rates of
the same physical paths; they were not recomputed after reparameterization.

| system | K | map | K_eta | J | kappa |
|---|---:|---|---:|---:|---:|
| malonaldehyde 250 K | 8 | kinetic moments | 6 | 1.488e-7 | 11.288820541858824 |
| malonaldehyde 250 K | 8 | cosine decay | 6 | 1.379e-9 | 11.288820541858824 |
| malonaldehyde 200 K | 16 | kinetic moments | 6 | 3.524e-11 | 17.61769291275569 |
| malonaldehyde 200 K | 16 | cosine decay | 8 | 1.348e-11 | 17.61769291275569 |
| malonaldehyde 150 K | 16 | kinetic moments | 8 | 1.038e-9 | 57.02764189793841 |
| malonaldehyde 150 K | 16 | cosine decay | 8 | 9.126e-11 | 57.02764189793841 |
| malonaldehyde 100 K | 64 | kinetic moments | 10 | 2.728e-15 | 726.2989735100039 |
| malonaldehyde 100 K | 64 | cosine decay | 10 | 1.382e-16 | 726.2989735100039 |

Cosine decay lowers `J` at all four malonaldehyde temperatures, but it
does not reduce `K_eta` and raises it from 6 to 8 at 200 K.  It is therefore
not a demonstrated malonaldehyde cost win and should not be selected for
that system.  The 100 K deposited rate differs from the bead midpoint
`726.298992530546` by `2.62e-8` relatively.

## Referees and deep temperature

At temperatures rescaled to the pre-CODATA Boltzmann constant, the opt-in
map returned:

| system | K | `ln kappa` | summed bar | referee | absolute gap |
|---|---:|---:|---:|---:|---:|
| proton | 150 | 1114.3970945298397 | 5.239e-5 | 1114.3970945219859 | 7.85e-9 |
| proton | 100 | 2150.6218435737474 | 5.442e-5 | 2150.6218435445658 | 2.92e-8 |
| proton | 50 | 5274.9484167853361 | 7.012e-5 | 5274.9484154905357 | 1.29e-6 |
| CBE | 150 | 11.450226167201565 | 5.296e-5 | 11.45022621209 | 4.49e-8 |
| CBE | 100 | 28.543903767896531 | 5.833e-5 | 28.543903951198 | 1.83e-7 |

All five gaps are below both the summed bar and `1e-4`.  Both the default
KineticMoments arm at CBE 50 K and the CosineDecay arm at CBE 50 K and 40 K
return `SiError::Index`.  Proton 20 K, 10 K, and 5 K do not produce rates:
the cosine-decay trajectories pass the index check but the sector
determinant extrapolation refuses.  The opt-in map therefore does not extend
the certified deep-temperature range.

## Verification

The release suite ran serially against netlib BLAS/LAPACK 3.12.0 and
OpenBLAS with all library thread counts set to one.  Both runs passed all 150
library tests and all integration and documentation tests.  The allowed
`crossover_roundoff_refuses_the_instanton` failure did not occur.
Release clippy passed for all targets with the repository's
`-A clippy::erasing_op` setting.

## Citations

- B. M. Goodson, D. Goswami, H. Rabitz, W. S. Warren, *J. Chem. Phys.*
  **112**, 5081--5090 (2000), DOI `10.1063/1.481062`.
- D. Goswami, *Phys. Rep.* **374**, 385--481 (2003), DOI
  `10.1016/S0370-1573(02)00480-5`.
- S. A. Hosseini and D. Goswami, arXiv `physics/0102088`, DOI
  `10.1103/PhysRevA.64.033410`.
- D. Goswami, *J. Opt. B* **7**, S265--S269 (2005), PMCID `PMC1839073`.
