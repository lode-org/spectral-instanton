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
- a mass or a temperature is not finite and positive,
- the potential returns less at one of these points than it was asked for.

A single temperature is refused when

- no orbit of its period is found by continuation from the crossover,
- the orbit has another index than one. `rate` ends the call then,
  `rate_sweep` keeps the other rows,
- an eigenvalue besides that of the time translation vanishes within the
  rounding error,
- the bar exceeds `1e-2`,
- the potential returns less than it was asked for,
- the frame is a free molecule and the temperature below the crossover, or
  there are more than 64 coordinates.

# The command

```
generic-pes-rate INPUT [--temperatures KELVIN,...] [--format json|csv] [--output PATH]
```

It runs `rate_sweep` on the surface that the input file names. The README has
an example for each kind of surface and the exchange with a program.

## Input

A TOML file. An unknown key is an error. An option takes the place of the key
of the same name; the path in `--output` starts at the working directory.

| key | default | meaning |
|---|---|---|
| `schema_version` | `1` | must be 1 |
| `temperatures` | | kelvin; not needed beside `--temperatures` |
| `system.name` | | a label for the report |
| `system.masses_amu` | | dalton, one mass for each coordinate, or one for each atom if `pes.frame` is not `"internal"` |
| `pes.kind` | | `"eckart"` or `"command"` |
| `output.format` | `"json"` | or `"csv"` |
| `output.path` | `"-"` | a file for the report, from the directory of the input file; `"-"` is standard output |

`kind = "eckart"` is the barrier `barrier · sech²(x/width)` in one coordinate:

| key | meaning |
|---|---|
| `pes.barrier` | hartree |
| `pes.width` | bohr |

`kind = "command"` is another program:

| key | default | meaning |
|---|---|---|
| `pes.command` | | the program and its arguments. It runs in the directory of the input file, and a path to it starts there |
| `pes.saddle` | | coordinates of the saddle in bohr |
| `pes.minima` | | a list with the coordinates of each minimum of the reactant |
| `pes.frame` | `"internal"` | the rigid motions to remove: none for `"internal"`, translations for `"periodic"`, translations and rotations for `"molecule"` and `"linear-molecule"` |
| `pes.timeout_s` | `86400.0` | the longest time in seconds that may pass without a line of an answer. A program that writes all lines at the end of a request needs a limit for the whole request |

## Report

The JSON report is one object. Frequencies and energies are in atomic units.

| field | meaning |
|---|---|
| `schema_version` | 1 |
| `crate_version` | version of the program |
| `system` | `system.name` |
| `pes` | the table of the input file |
| `saddle` | `unstable_frequency`, `stable_frequencies`, `barrier` and `crossover_temperature_k` |
| `evaluations` | `calls` of the surface and `geometries` in all of them, each with a gradient and a Hessian |
| `results` | one row per temperature, from warm to cold |

| field of a row | meaning |
|---|---|
| `temperature_k`, `beta`, `regime` | as in `RatePoint` |
| `status` | `"ok"` or `"refused"` |
| `ln_kappa`, `uncertainty` | the rate and its error bar, null if it was refused |
| `certified` | as in `RatePoint` |
| `cosines` | null above the crossover and if the rate was refused |
| `refusal` | null, or `kind` and `reason` |

The CSV report has a header and a line per row with the columns
`system,temperature_k,beta,regime,status,ln_kappa,uncertainty,certified,cosines,refusal_kind,refusal_reason`.
What is null in JSON is empty there.

| `refusal.kind` | meaning |
|---|---|
| `invalid-input` | the route does not serve this frame, this number of coordinates or a coordinate without a force |
| `surface` | the program ended, wrote no line for `pes.timeout_s` or answered with something else than the numbers it was asked for |
| `morse-index` | the orbit has another index than one |
| `non-convergence` | no orbit of this period was found, or its bar stayed above `1e-2` |
| `numerical-refusal` | an eigenvalue besides that of the time translation vanishes within the rounding error |

## Exit status

| status | meaning |
|---|---|
| 0 | the report has a rate for one temperature or more |
| 2 | the input was refused or the report could not be written |
| 3 | every temperature was refused, and the report says why |

A program that fails at the saddle or at a minimum leaves nothing to report,
which is status 2. One that fails later leaves the rates that were done.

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
Rotations stay in the product, see "Directions without a restoring force".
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

## Directions without a restoring force

A direction in which the energy does not change has the eigenvalue zero, and
a determinant with a zero in it is no rate.
`rate_from_well`, `logdet_cyclic_blocks` and `logdet_cyclic_strict` refuse
such a ring with `GenericPesError::RegularizedPivot`, whose text names the
flat direction as the reason.
What to do depends on the direction:

- **The whole system moves.** Pass the translations: `global_translations`
  with `RigidFrame::Periodic` returns the three of them. The orbit and the
  reactant have an argument each.
- **The system rotates.** A ring cannot take a rotation out, because the
  rotation differs from bead to bead, and passing `RigidFrame::Molecule` does
  not help. For a free molecule use the `spectral-instanton` command, which has
  the rotational factor.
- **One part moves freely,** for example a molecule far from a surface. Give
  it a restoring force, or leave the coordinate out and multiply the rate by
  the partition function of the free motion.

Refused is what rounding cannot tell from zero, a vibration below about

`1.1e-7 * sqrt(n + 2) * (beads / beta)` hartree

with `n` coordinates. In wavenumbers at 300 K:

| coordinates | 64 beads | 256 beads | 4096 beads |
|---|---|---|---|
| 2 | 0.003 | 0.012 | 0.19 |
| 30 | 0.008 | 0.034 | 0.54 |
| 300 | 0.026 | 0.10 | 1.7 |

It is proportional to the temperature and to the number of beads. Where the
springs do not outweigh the stiffest vibration, few beads at a low
temperature, it is somewhat higher. A soft vibration of 10 cm-1 is far above
it.

**Off the minimum.** A force that is left on the reactant gives a free rotation
a small eigenvalue, and the determinant would depend on how exactly the minimum
was found. `rate_from_well` therefore takes the effect of this force off and
refuses a reactant in which some atoms can turn or move freely as one piece.
The error names the atoms, counted from 1.

- **Which atoms are tried:** all of them, and every group that is closer
  together than to the rest, such as a molecule in front of a surface or a
  methyl group. A molecule that the edge of a periodic cell cuts in two is not
  found, so keep its atoms together.
- **Which coordinates:** three for each atom, with the same mass. Other
  coordinates are left to the ring alone.
- **A noisy Hessian** cannot tell a weak vibration from none, and the reactant is
  refused with this reason. The noise is measured from the difference between
  the two halves of the Hessian and from the translations that you pass. With
  differences of gradients the limit is often 5 to 30 cm-1. Exact second
  derivatives help, or tighter gradients with a step that suits them. With an
  error of 1e-6 in each gradient a longer step helps: the limit fell from 260 to
  80 cm-1 between 0.001 and 0.01 bohr. With gradients exact to rounding a shorter
  one does: it fell from 25 to 2 cm-1 the other way. An average of the two halves
  hides the noise, and a free rotation can then pass: hand over the Hessian as it
  was computed.
- **A two-atom molecule that is held by less than about 3 cm-1** can be refused
  too if it is more than 1e-7 bohr off its minimum. Find the minimum more
  exactly.
- **A linear molecule within 2 degrees of the axis about which it turns freely**
  is not found.

## Refusals

A projected gradient above `1e-6` is refused before a rate is returned.
A time-shift overlap below `0.99`, or a gap ratio below `100`, returns
an error.
