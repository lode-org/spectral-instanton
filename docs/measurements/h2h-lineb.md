# Fixed-energy LI-NEB head-to-head

The held `h2h-lineb-1` result and the dimensionless Müller–Brown surface are
not used here. This comparison uses the CBE H + CH4 surface and the physical
coupled proton double well, both in atomic units.

## Protocol

The comparison arm is labelled exactly
`our reimplementation of the 2018 method (Asgeirsson, Arnaldsson and Jonsson, JCP 148, 102334)`.
It uses ten fixed-energy LI-NEB images, the improved tangent, uniform springs,
the endpoint energy restraint, and global velocity-projection velocity
Verlet. Every PES evaluation passes through `rgpot`; LI-NEB and cubic
interpolation come from `rgsaddle`. The published controls are converted from
angstrom/eV coordinates to the absolute mass-scaled atomic-unit chart.
The NP-1 product is evaluated as the determinant of the ring matrix bordered
by the normalized time-translation direction. This removes that direction
exactly at finite replica count rather than assuming the sampled tangent is
an exact discrete null vector. Replica \(j\) is placed at the published
\(t_j=j\tau/P\), including the first turning point.

The first continuation path is at \(E=V^\ddagger-0.05\) eV. Later energies are
secant or false-position proposals from the requested temperature and the
measured half period; there is no fixed energy lattice. The temperature is
\(T=\hbar/(k_B\tau)\), where \(\tau\) is twice the inverted-potential travel
time. There is no Boltzmann integral over energy.

After temperature inversion selects a path, and not at every trial energy,
the comparison computes central finite-difference Hessians at its ten images.
Every displaced gradient counts as a force call. Coordinates, parallel
forces, and Hessian elements use the canonical cubic interpolator. HQTST
Eq. 6 uses the dimensionless Eq. 7 ring spectrum, all \(NP-1\) factors, and
removes the time-translation zero mode. The small border correction is
evaluated by both its symmetric spectrum and pivoted elimination. Replica
count doubles without a cap; the leading ring-discretization \(P^{-2}\) error is
Richardson-cancelled, and successive extrapolates within either algebraically
equivalent evaluation must agree inside the row's reference uncertainty.

The host is the landed production API without benchmark-side changes. The
CBE certified rows use the landed `TemperatureClimb` continuation route and
its certified \(\ln\kappa\) values; H + CH4 calls `cbe_ln_kappa`; the cold
proton rows call `cold_ln_kappa`. The host remains matrix-free: it forms no
full Hessian. A host force is a gradient call; directional curvature products
are reported separately and are not gradient calls. The comparison budget is
exactly ten times the median host gradient count. It includes every LI-NEB
image gradient at every proposed energy and every gradient used by a
finite-difference Hessian. Reaching the budget records a loss; it does not
impose a per-step or wall-time cutoff.

The host forces of the `cbe_ln_kappa` rows are too high. Up to release 0.16.0
the uniform route counted each Hessian-vector product of the orbit as a
gradient too. On the current code the H + CH4 surface answers with a gradient
516 times at 300 K. The budgets of those rows were therefore larger than ten
times the true count.

Each reported arm has six fresh repetitions. Each process was pinned to one
core with OpenMP, OpenBLAS, MKL, and NumExpr restricted to one thread. Values
below are type-7 medians with \([Q_1,Q_3]\) error bars. A dash means that the
comparison exhausted its force budget before it could select the target path
and therefore did not evaluate Eq. 6.
All six values of each reported \(\ln\kappa\), difference, and force count
were identical at the displayed precision; where brackets are omitted, both
quartiles therefore equal the displayed value.

## Results

| System | T (K) | host route | host ln κ | 2018 ln κ | Δ ln κ | host forces | 2018 forces | host wall (s) | 2018 wall (s) | result |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| CBE certified curve | 150 | `TemperatureClimb` continuation | 11.45022602722 ± 2.0e-7 | — | — | 1,702 [1,702, 1,702] | 17,020 [17,020, 17,020] | 1.4482 [1.4474, 1.4487] | 0.0714 [0.0711, 0.0715] | budget loss |
| CBE certified curve | 100 | `TemperatureClimb` continuation | 28.54390380708 ± 1.1e-7 | 29.37243684218 | +0.82853303510 | 3,254 [3,254, 3,254] | 26,737 [26,737, 26,737] | 4.2955 [4.2910, 4.2985] | 76.9349 [76.8786, 77.0510] | accuracy loss |
| H + CH4 | 300 | `cbe_ln_kappa` | 2.273406076058 ± 5.103006e-8 | 2.301549857592 | +0.028143781534 | 2,262 [2,262, 2,262] | 11,497 [11,497, 11,497] | 0.3634 [0.3626, 0.3642] | 4.8371 [4.8330, 4.8403] | accuracy loss |
| H + CH4 | 150 | `cbe_ln_kappa` | 11.45022621209 ± 1.244172e-7 | 11.86919582697 | +0.41896961488 | 20,424 [20,424, 20,424] | 22,087 [22,087, 22,087] | 17.6244 [17.5635, 17.6559] | 37.9948 [37.9917, 38.0075] | accuracy loss |
| coupled proton well | 150 | `cold_ln_kappa` | 1114.397094522 ± 6.533716e-8 | — | — | 2,334 [2,334, 2,334] | 23,340 [23,340, 23,340] | 0.0102 [0.0102, 0.0103] | 0.0216 [0.0216, 0.0217] | budget loss |
| coupled proton well | 50 | `cold_ln_kappa` | 5274.948415518 ± 6.886105e-8 | — | — | 5,658 [5,658, 5,658] | 56,580 [56,580, 56,580] | 0.2564 [0.2562, 0.2571] | 0.0516 [0.0514, 0.0516] | budget loss |

The CBE 150 K row and the two proton rows each completed the initial
\(V^\ddagger-0.05\) eV path, but the next target-derived energy path exhausted
the global budget. Consequently, none has a comparison \(\ln\kappa\) or
difference to quote; treating any of them as an accuracy match would be
incorrect. At CBE 100 K and both H + CH4 temperatures, by contrast, the
comparison completed within budget but missed the certified host value, so
those rows are accuracy losses.

## Dependency provenance

The fixed-energy LI-NEB series is published on
`OmniPotentRPC/rgsaddle` branch `feat/line-neb-fixed-energy` at revision
`e856a515189be36085576859281db692b6351f4d`, based on
`c0838c9efde82858bd154f91215bdef2d8c557f1`.
