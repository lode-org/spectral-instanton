# The cosine route

`rate` and `rate_sweep` follow the periodic orbit from the crossover to each
temperature and score it. All formulas are at `ħ = 1`, with `s = β/2π` and
`θ = τ/s`.

## Orbit

The orbit runs from one turning point to the other and back, so it is a cosine
series `x(θ) = Σ_(n<K) c_n cos nθ`. Newton's method finds the stationary point
of the action in the coefficients, with the exact Hessian of the action and on
a grid fine enough that no product of three series is aliased into the first
`K` cosines.

Next to the crossover the period hardly tells one orbit from the next, and where
a barrier is steeper than its parabola it falls before it rises. So the first
orbits are followed by their size, the part of the first cosine along the
unstable mode of the saddle, with the period as an unknown of a bordered linear
system. From 1.5 times the period of the crossover on, the period itself takes
steps of at most 15 percent, and shorter ones where Newton's method fails.

## Determinant

With the mass-weighted curvature `W̃(θ) = s² M^(-1/2) H M^(-1/2)` along the
orbit, the fluctuation operator is `n² + W̃(θ)` in units of `1/s²`. Because
`W̃` is even in `θ`, cosines and sines do not mix. The two real symmetric
blocks on the Fourier indices `|n| ≤ M` are diagonalised: Hill's method
(Deconinck and Kutz, doi:10.1016/j.jcp.2006.03.020; its convergence is analysed
by Curtis and Deconinck, doi:10.1090/S0025-5718-09-02277-7).

The determinant of the window alone converges like `1/M`, because each index
outside contributes `tr W̃/n²`. These indices are summed in closed form: to
every order in the part of `W̃` that is local in `θ`, and to second order in the
rest, including the coupling to the window. What is left out falls like
`M^(-6)`.

The whole spectrum of the window is at hand, which is why this method was chosen
for few coordinates. The velocity of the orbit names the eigenvalue of the time
translation, exactly one other eigenvalue has to be negative, and none may be
lost in the rounding. Integrating the variational equation over a period
(Forman, doi:10.1007/BF01391828) needs no window, but its solutions grow like
`exp(βω)` and show none of this; the tests use it as a check.

## Rate

`D` is the logarithm of the product of all `|λ|` but that of the time
translation, relative to `Π_(n≠0) n^(2d)`. With `B = ∫ m ẋ² dτ` and
`S = ∫ (V − V‡) dτ + B/2`,

```
ln κ = −D/2 − (d − 1) ln 2π + ½ ln(2πB) − S + Σ ln(2 sinh(βω_i/2))
```

A periodic cell is scored in coordinates relative to its centre of mass, which
removes the three translations before the determinant is taken.

## Error bar

`K` and `M` double together until `ln κ` changes by at most `1e-7` or by no more
than its rounding error. The bar is the last change plus that rounding error,

```
½ (|λ_t| + √N ε ‖λ‖) Σ 1/|λ|  +  the rounding of the action,
```

with the eigenvalue `λ_t` of the time translation, which is zero without
rounding, and the order `N` of the matrix. The change is the error of the coarser
level; the finer one is about 64 times better.

## Above the crossover

`κ = β e^(βV) ∫₀^∞ P(E) e^(−βE) dE` with `P = 1/(1 + e^(2π(V − E)/ω))`, by the
trapezoidal rule in `β(E − V)`. The number of panels doubles until the result
settles.

## Checks

The tests in `tests/rate.rs` compare `rate` with results that share none of its
steps.

| Compared with | Range | Largest error of `ln κ` |
|---|---|---|
| `sech²` barrier, closed form: alone, beside one to three harmonic coordinates, and in rotated axes with unequal masses | `T_c/T` from 1.0001 to 20 | 7e-10 |
| the period and the action of the orbit as functions of its energy: a cubic well, a double well and a barrier steeper than its parabola | `T_c/T` from 1.0001 to 3 | 3e-8 |
| the decay rate of a cubic well at zero temperature (Caldeira and Leggett, doi:10.1016/0003-4916(83)90202-6) | `βω` from 31 to 251 | 1e-9 |
| the integral above the crossover, as a series | `T/T_c` from 1.1 to 3 | 3e-8 |
| rings of 64, 128 and 256 beads on a curved orbit, extrapolated twice | `T_c/T` of 1.6 and 2.5 | 6e-6, where the rings are good to 6e-5 |

Every error is inside its bar. The same holds on 1800 other temperatures of the
first barrier in one to three coordinates, down to `T_c/T = 60` in one; the
largest ratio of error to bar was 0.12 there.

# The ring of beads

`refine_index1` refines a cosine warm start to a stationary ring.
The refinement is an index-1 Newton step on the bead action.
The phase direction and the translations are projected out of the step.
The negative curvature stays in the Hessian, so the search does not fall
into a minimum of the action.
The step is taken in the coordinates `sqrt(m) x`, where the spring between
two beads is the same for every mass.
The linear solve is the cyclic block factorization of `rgsaddle`.
It has no coordinate cap at 1024.

## Measure

Richardson and Althorpe, J. Chem. Phys. 131, 214106 (2009), give

```
k Q_r = (1/beta_N) sqrt(S0 / (2 pi))
        * product' (beta_N |eta|)^{-1} * exp(-S)
```

at `hbar = 1`.
`S0` is the kinetic invariant `sum m |Delta x|^2 / beta_N`.
`|eta|` is the square root of an eigenvalue of the mass-weighted ring
Hessian.
The product omits the time-shift mode.
The v1 bead weight uses the phase `1/2 ln(2 pi S0)` and a factor `P` for
the removed mode.
That weight equals the expression above times `2 pi beta`.

`barrier_factor` reports `log_kappa`.
For a one-dimensional barrier,

```
k_TST Q_r = exp(-beta V_b) / (2 pi beta)
```

so `kappa = k / k_TST` and

```
log_kappa = log(k Q_r) + beta V_b + ln(2 pi beta)
```

when the action inside `k Q_r` uses the reactant asymptote as the energy
zero.
`log_kappa` is dimensionless.
The report leaves `k_per_s` empty for that call.
`rate_from_well` then divides that same `k Q_r` by the harmonic ring
polymer at the reactant, at the same bead count and the same `beta`.
The result is `log_k_au`, the logarithm of the rate in atomic units.
The conversion to reciprocal seconds is
`k_per_s = k_au / 2.4188843265857e-17`, and it is applied only to that
rate.

## External flux check

The symmetric Eckart transmission integral supplies an absolute `k Q_r`
that does not use the ring determinant.
At `beta = 24` and 64 beads the ring value is `-20.849`.
The flux value is `-20.651`.
The difference is `-0.198`.
The same difference appears between `log_kappa = 8.167` and the exact
transmission logarithm `8.365`.
A missed factor `2 pi beta` would have moved the logarithm by about
`5.02`.
The remaining gap is the semiclassical error of the instanton against
the exact flux.

## Bead convergence at beta = 24

The closed steepest-descent logarithm is `8.16139`.
The action error and the prefactor remainder, after that action error is
removed, are

```
P=64   action error -0.00634   prefactor remainder +0.0120
P=128  action error -0.00158   prefactor remainder +0.00299
P=256  action error -0.00040   prefactor remainder +0.00075
```

Each doubling cuts both remainders by about four.
The two-point extrapolation that left `+0.0175` does not survive at 256
beads.

## Why 64-bead log kappa moved from 8.180189 to 8.167049

The action on that row is unchanged, `-6.006337`.
v1 `fluctuation` formed the dense ring, took its LU logarithm, and
subtracted `ln|λ|` of the QL eigenvalue of the time-shift vector.
At 64 beads that eigenvalue was about `-4.4e-13`.
v2 replaced that subtraction with the LU logarithm of the complement of
the same eigenvector (`complement_logabs`).
The two kept products differ by `0.013140` in `log_kappa`.
The block score in this deposit uses a shifted block factorization whose
64-bead value is `8.167049`, on the v2 side of that split.
The orbit is unchanged.
The kept product is what moved.

## Bead convergence at beta = 48

The closed value is `28.81482`.
At 128 beads the action error is `-0.00538` and the prefactor remainder
is `+0.01067`.
At 256 beads they are `-0.00134` and `+0.00266`.
The prefactor remainder falls by about four, as it does at `beta = 24`.
A 32-bead row at this period is still refused by the time-shift gap.

## Partition and the rate per second

The one-dimensional biased well has a library reactant weight.
After `beta V` of the minimum is removed, that weight matches the
independent Matsubara product `harmonic_bead_log_q` to `1e-14`.
`k_per_s = exp(log_k_au) / 2.4188843265857e-17`.
Call the bead-partition rate
`k_old` and the exact-oscillator rate `k_new`.
Then `k_new / k_old = Q_bead / Q_exact`.
On this fixture the ratio is `1.09241822449447`.
`k_old` is `3.9341262573321325e15` s^-1 and `k_new` is
`4.297711220971852e15` s^-1.
The barrier is of order one hartree, so those reciprocal-second figures
are the unit conversion of the fixture.

The symmetric Eckart barrier defines `k Q_r`, not a bound reactant.
The independent flux is `k Q_r = (1 / 2π) ∫ T(E) exp(-β E) dE` at
`ħ = 1`, with `T(E)` the exact transmission.
Dividing by the stated oscillator `Q_r = 1 / (2 sinh(β ω / 2))` at
`ω = 1` gives `k`.
At `β = 24` that partition has log `-12`, the flux rate has log
`-8.651176658212712`, and the reciprocal-second value is
`7.231470433585626e12`.
The same division applied to the bead `log(k Q_r)` differs from the flux
by the semiclassical gap, about `-0.198`.

## Projectors and the block score

`rate_from_well` and `refine_index1` call the block score.
A counter on full-ring assembly stays at zero through that public path
on a 24-bead, 6-dof ring (144 coordinates) whose bead Hessians couple
the two atoms.
Three translations are removed by a bead-wise basis change when each
bead Hessian annihilates them.
Their phonon copies stay in the product through the closed spring-ring
formula.
A diagonal entry the block factorization would replace by ±1 is refused.
That replacement changes later Schur complements, so it is not reported
as an exact inertia.

A ring without a time motion, that of a reactant, has to be free of zeros
altogether.
The elimination does not see one: its last block is then rounding and is
compared with its own size.
So the eigenvalues below `+2w` and below `−2w` are counted first, and the ring
is refused if the counts differ.
`w` is how far the elimination can displace an eigenvalue:

`w = 7 (n + 2) ε ‖M‖`, `‖M‖ ≤ max_i ‖D_i‖ + 2 s`

with `n` coordinates, the spring `s = (P/β)²`, the rounding unit
`ε = 2.2e-16` and `‖D_i‖` the largest row sum of a diagonal block.
If no bead has a negative curvature, `D_i ≥ 2 s`, every block
`F_i = D_i − s² F_(i−1)⁻¹` lies between `s` and `D_i`, and nothing grows
along the ring.
The seven are three for a block (its eigenvalues, its inverse, the
difference), two for the closing block and two for the matrix itself (the
masses and the change of the basis).
An eigenvalue up to `w` is refused for certain, and one above `3 w` is not
refused.
Two assumptions are in it: that the eigenvalues of a block are off by no more
than `(n + 2) ε ‖D_i‖`, which is the usual rule and not proven for the
eigensolver, and that no bead has a negative curvature.
In 2300 random rings of 1 to 30 coordinates and 8 to 2048 beads the
displacement was at most `0.017 w`.

Off its minimum a reactant that can turn freely has no such zero, because the
force `g` that is left gives the turn a curvature.
A motion `v = ω × r + t` of some atoms as one piece that costs no energy
satisfies `H v = ω × g` at every geometry, so `rate_from_well` tests, with
masses, the smallest value of

`|H v − ω × g| / |v|`

over all `ω` and `t`, for all atoms and for every group that single linkage by
the distances finds.
The reactant is refused if this is no larger than `2w`, or than the noise of the
Hessian for these atoms: the norm of `(H − Hᵀ)/2` over their columns, or that of
`H t` for the translations `t` that are taken out, scaled to all coordinates.

A linear group does not move when it turns about its own axis, but that turn has
a part in `ω × g`.
With any amount of it a force can account for the curvature of a weak vibration.
So `(0.03 · 2w)² (|ω|² + |t|²)` is added to the square of the numerator, in units
in which a turn across the group has `|ω| = |v|`.
It leaves out a linear molecule less than 1.7 degrees from the axis about which
it turns freely.

With exact Hessians, 0 to 1e-4 bohr off the minimum, all 27000 free turns of
molecules of two to five atoms were refused.
Of 135000 cases in which 1 to 300 cm-1 held the molecule, 322 were refused:
molecules of two atoms, held by 1 or 3 cm-1, 1e-7 bohr or more off the minimum.

The time quasimode carries a residual `r = ‖(M − ρ I) v‖`.
Block inertia of `M − σ I` and `M + σ I` counts eigenvalues in
`[-σ, σ)`.
After the translation projectors are removed, that count has to be 1.
`σ` is half of `(|ρ_next| − r_next)`.
Every other eigenvalue has absolute value at least `σ`.
With `δ = σ − |ρ|` and `r < δ`, the eigenvalue error is at most
`r² δ / (δ² − r²)`.
That error has to sit well below the shift `τ`.
The shift moves each kept logarithm by at most `τ / (|λ| − τ)`.
The sum of those moves is at most `n_kept τ / (σ − τ)`.
The logged shift bound, including the uncertainty in `ln|λ_t + τ|`,
stays at most `1e-4`.
A second eigenvalue inside the window changes the inertia count.
The rate is refused.
The index stored on the rate is the negative count of the shifted block
factorization.
On the 2048-bead Eckart ring that count is 1.

`rgmin::Solver` minimizes.
The spectral crate uses it for coefficient steps and for lowering a
double well.
A minimum step follows the negative curvature off the instanton.
For the bead saddle this crate takes only vector products from `rgmin`.

The bead saddle needs a full Cartesian Hessian on every bead.
For 762 degrees of freedom that block is `762` by `762`.
Springs are the only coupling between beads.
No 254-atom surface is evaluated.
OpenBLAS `dsyev` diagonalized one indefinite 4-bead ring.
Each block is `762` by `762`, the ring has a time quasimode and three
translations, and the dense matrix has `3048` coordinates.
The structured scalar-chain spectrum and that dense spectrum differ by
`5e-14`.
The block score's kept logarithm agrees with the structured product to
`2e-9`, with one kept negative and four modes removed.
The same shape at 64 beads, through
`refine_index1` and `rate_from_well`, finished in about `300` s with a
high-water mark of `2.80` GB.
That public path allocated no dense ring, removed four modes, and kept
one negative eigenvalue.
It is not a molecular rate.

## Scope

The reactant in `rate_from_well` is the harmonic ring polymer.
No bath spectral density is added.
The generic run uses an asymmetric bond, two harmonic transverse bonds,
and three translations.
It starts from a single cosine about the potential saddle and continues
in `beta`.
It is stationary at 32 beads and at 64 beads, with one negative mode
kept and four modes removed.
A 762 by 64 molecular surface is not run.
