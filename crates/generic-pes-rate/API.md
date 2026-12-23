# Inputs, outputs and refusals

Coordinates are in bohr, energies in hartree, masses in electron masses and
temperatures in kelvin. `Pes::evaluate` returns the gradient `dV/dx`, not the
force, and the full Cartesian Hessian of each geometry.

# The cosine route

## Inputs

`rate` and `rate_sweep` take the potential, the saddle, the reactant minima,
the temperatures and the rigid motions to remove. The energy of the lowest
minimum is the zero of the barrier; a constant added to the surface changes
nothing. For a barrier without a bound reactant, pass a point far out on the
flat side.

Every call of the potential asks for energies, gradients and Hessians of all
geometries of a path at once. A single temperature takes about 300 geometries
next to the crossover and about 18 000 at a twentieth of it, whatever the
number of coordinates. A surface that evaluates a batch in parallel gains from
it.

## Outputs

| field of `RatePoint` | meaning |
|---|---|
| `log_kappa` | `ln κ` as defined in the README |
| `uncertainty` | its numerical error: the change at the last doubling plus the rounding error |
| `certified` | `uncertainty` is at most `CERTIFIED_BAR` |
| `cosines` | cosines of the orbit on the finest level, zero above the crossover |
| `regime` | `"above"` or `"below"` the crossover |
| `error` | why there is no rate |

`RateSweep` adds the frequency `omega` of the unstable mode, the other
frequencies `stable` of the saddle, the height `barrier` and `crossover_k`.

## Refusals

The whole call is refused when

- a component of the gradient at the saddle or at a minimum exceeds `1e-6`
  hartree/bohr,
- the saddle has another index than one, or a minimum another than zero,
- the saddle is not above the lowest minimum,
- a mass or a temperature is not finite and positive.

A single temperature is refused when

- no orbit of its period is found by continuation from the crossover,
- the orbit has another index than one. `rate` ends the call then,
  `rate_sweep` keeps the other rows,
- an eigenvalue besides that of the time translation vanishes within the
  rounding error,
- the bar exceeds `1e-2`,
- the frame is a free molecule and the temperature below the crossover, or
  there are more than 64 coordinates.

# The ring of beads

## Refinement

`cosine_warm_start` places
`x = x_saddle + amplitude * mode * cos(2 pi tau / beta)`.
`refine_index1` runs an index-1 Newton iteration.
Translations and the time-shift direction are projected out of the step.
The negative curvature is kept.
`continue_beta` repeats that refinement while the period grows.
The solve and the rate product are cyclic block factorizations.
A diagonal entry that would be replaced by ±1 is refused.
The time quasimode is accepted only when its residual error lies well
below the determinant shift, and block inertia at `±σ` finds exactly one
eigenvalue in the exclusion window.
`rgmin::Solver` minimizes and is not called for this saddle.

## Inputs

Every bead needs its full Cartesian Hessian, `762` by `762` when the
system has 762 degrees of freedom.
Springs alone couple the beads.
Masses are in atomic units.
`masses_from_dalton` repeats `dalton * 1822.8885` on each Cartesian
component, and the dynamical matrix applies that factor once.
A periodic cell passes three whole-ring translations.
Rotations stay in the product.
The reactant geometry goes to `collapsed_reactant`.
Atom indices and the orthorhombic cell go to the bond callback.

## Outputs

`barrier_factor` fills `log_kappa` and `log_k_qr`.
`log_kappa` is the dimensionless ratio to one-dimensional
transition-state theory.
`log_k_qr` is `ln(k Q_r)` in atomic units, with `hbar = 1`.
That call leaves `log_k_au` and `k_per_s` empty.

`rate_from_well` divides by the harmonic reactant partition at the same
bead count and the same `beta`.
It fills `log_k_au`.
The reciprocal-second rate is

`k_per_s = k_au / 2.4188843265857e-17`.

`beta_from_kelvin` is `1 / (k_B T)` with the constant of CODATA 2018,
`k_B = 3.1668115634556e-6` hartree per kelvin.
`crossover_temperature` is `|omega| / (2 pi k_B)`.

## Refusals

A projected gradient above `1e-6` is refused before a rate is returned.
A time-shift overlap below `0.99`, or a gap ratio below `100`, returns
an error.
