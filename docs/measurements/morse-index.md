# Measurement: periodic Morse index (hv4f-d)

Stacked on `origin/develop` `812d06fd4fea6d47d15a3ecf1f132bcfa7f67cf2`. hv4f-b-r2 is not in that commit; its mailbox was applied first (`base-hv4f-b-r2.mbox`, sha256 `74ac49c6b33dae8ec098e4c1dba026bc4d38ba16e4fba7144bbec9c5250c0a1c`) and this count sits on that stack. The periodic index is the Neumann plus Dirichlet spectral flow of the Jacobi field on the half period. Conjugate points and the Maslov index are the Dirichlet crossings on the whole orbit. A mode that ends on the cut with a vanishing singular value is a kernel. A phase that stops in the open gray window is refused. A non-finite curvature, a grid whose first piece does not start at τ = 0, and a profile that is not mirror-symmetric are typed refusals (`NonFiniteCurvature`, `UnanchoredGrid`, `AsymmetricGrid`).

`morse_certificate` takes the chirp map and shoots that trajectory. The proton and CBE referee rows pass the map the cold solver stored and use `beta = 1/(KB_DEFAULT * pre_codata_kelvin(T))`. H+CH4 at 300 K is the unchirped cosine orbit from `solve_orbit`, and the CBE 50 K and 40 K rows use plain `KB_DEFAULT * T`. Those three rows have no pre-CODATA referee.

The Neumann–Dirichlet gap lies in `0..=n`.

## Finite cosine-Galerkin whole-space gate

`certify_cosine_galerkin_index_whole_space` is the explicit opt-in gate for the
complete retained cosine-Galerkin Hessian. It encloses the Rayleigh matrix in
intervals and counts the signs of two LDLT factorizations by `rgmin`, shifted up
and down by more than the error of the matrix and of the factorization. It is
not a claim about omitted continuum modes. Nodes, weights, basis values, coefficient synthesis, kinetic terms and
surface products are evaluated with outward interval arithmetic.

The gate refuses before evaluating the surface when a coefficient is not
finite or a mass is not finite and strictly positive. It also refuses a
non-finite nominal component returned beside an enclosed product. A surface
without an interval directional jet returns
`MorseIndexRefusal::MissingProductEnclosure`. The coupled-well implementation
constructs its `1/5` and `8/25` constants through interval operations and
returns `InvalidPotentialScale` unless `v0` is finite and strictly positive.

The legacy Lanczos gate remains the default path. The whole-space coupled rate
path calls only the finite-Galerkin certificate and returns a typed refusal
when either inertia or the final rate bar is unresolved.

## Malonaldehyde

There is no malonaldehyde instanton arm. `malonaldehyde_morse_index` returns `SiError::RouteUnavailable`: pinned rgpot-core only dispatches a caller-supplied callback, `RgpotPes` is that adapter, and no GFN2-xTB or dxtb evaluator is linked. A stored saddle Hessian on a constant ring is not this orbit and is not reported as an instanton index.

## Host

The counts below are what the release tests assert. Shooting walls are whatever those tests print; they are not copied from an older tree.

## Proton, chirped orbit, pre-CODATA kelvin

| T (K) | periodic index | conjugate points | Maslov | cold rate |
|---:|---:|---:|---:|---|
| 150 | 1 | 1 | 1 | projected index 1 |
| 100 | 1 | 1 | 1 | projected index 1 |
| 50 | 1 | 1 | 1 | projected index 1 |

At 20 K the cold rate has projected index 1. The conjugate-point count loses the soft crossing in rounding and gives 0, so with `jacobi_flow` on the rate is refused as `SiError::IndexDisagreement`.

## CBE, chirped orbit

| T (K) | beta | periodic index | conjugate points | Maslov | cold rate |
|---:|---|---:|---:|---:|---|
| 150 | pre-CODATA | 1 | 1 | 1 | projected index 1 |
| 100 | pre-CODATA | 1 | 1 | 1 | projected index 1 |
| 50 | `KB_DEFAULT * T` | 3 | 3 | 3 | `SiError::Index` |
| 40 | `KB_DEFAULT * T` | 3 | 3 | 3 | `SiError::Index` |

## H+CH4 at 300 K

Unchirped cosine orbit, plain `KB_DEFAULT * 300`. Periodic index 1, one conjugate point, Maslov 1. The projected orbit index is 1.

## H+H2

The Cartesian LEPS saddle has one negative mass-weighted curvature and five rigid zeros. `solve_orbit` at 300 K with a nonlinear frame returns `RotationalRankMismatch`: the geometry is collinear, and the linear rotor keeps two rotations. The periodic index of that constant saddle Hessian on the 300 K period is 5, with 5 conjugate points and Maslov 5. The classified cold rate at three quarters of the crossover is finite, with orbit index 1.
