# Malonaldehyde rgpot driver

`si-malonaldehyde-rgpot` is a driver, not a `Pes` implementation. It sends
every energy and force request through rgpot's generic engine ABI and places
that evaluator behind the same `RgpotGate` used by the physical-model runs.
The committed CON frames are the archived dxtb minimum and saddle.

Build rgpot with RPC and XTB enabled. Encode the engine configuration with the
schema from that same rgpot checkout:

```text
capnp encode CppCore/rgpot/rpc/Potentials.capnp BuiltinParams \
  < crates/spectral-instanton/testdata/malonaldehyde_xtb.capnp.txt \
  > malonaldehyde-xtb.bin
```

`malonaldehyde_xtb.capnp.txt` sets `accuracy = 0.0001`. The numbers below were
taken with the earlier value, 0.01.

Then run the default route, or name a temperature:

```text
cargo +1.89.0 run --release \
  --manifest-path crates/spectral-instanton/Cargo.toml \
  --features con --bin si-malonaldehyde-rgpot -- \
  /path/to/libxtb_engine.so malonaldehyde-xtb.bin \
  /path/to/instanton-rev13/malonaldehyde half 150

cargo +1.89.0 run --release \
  --manifest-path crates/spectral-instanton/Cargo.toml \
  --features con --bin si-malonaldehyde-rgpot -- \
  /path/to/libxtb_engine.so malonaldehyde-xtb.bin \
  /path/to/instanton-rev13/malonaldehyde half 100
```

The default route is `both`: the half-period rate, then the automatic
quarter-symmetry rate, on one engine. `half` or `auto` selects one of those.
The temperature is the fifth positional argument, as in the commands above, or
`--temperature KELVIN`; giving both is refused. It defaults to 100. Away from
100 K a result line carries the Morse index of the orbit, and the
automatic-symmetry line the Newton step count. `--preconditioner saddle|nodal`
(default `saddle`) may follow the positional arguments; `ARCHIVE_ROOT` may be
`-` to skip the Hessian comparison. The half-period route calls
`cold_ln_kappa_with_preconditioner`, and `nodal` is accepted with the `half`
route only, because the automatic-symmetry entry point takes no
preconditioner. With none of these flags the half route is the saddle-block run at
100 K. The half rate line carries `ln kappa`, its bit pattern and the bar; the
archived 100 K kappa and referee are compared only when the temperature is
100 K. A 100 K refusal is printed as `status=refused` and the process still
returns success. Batch evaluation cannot return an error, so a failed force or
Hessian is latched and the batch is filled with finite zeros. Each cold solve
reads that latch. A latched error refuses the route, including when the solver
returned a finite rate. The nodal comparison is in `docs/measurements/mhz-precond-2.md`.

`--schedule products|powell|bofill` (default `products`) picks the curvature
schedule. `powell` and `bofill` run `ColdCurvature::Secant` on the `half` route
with the saddle preconditioner. They take that route when none is given and
refuse any other. The run prints `cold_force_calls` and `cold_hvps`, then a line
with `ln_kappa`, `bar`, `hill_tail`, `curvature_spread`, `hill_resolution`,
`hill_nq`, `hill_modes`, `secant_applied` and `secant_skipped`. A refused rate
is printed as `status=refused` with the error, and the process still returns
success.

The H-transfer certificate is the separate `transfer` route. It does not take
a temperature: the temperatures are 250 K, 200 K and 150 K.

```text
cargo +1.89.0 run --release \
  --manifest-path crates/spectral-instanton/Cargo.toml \
  --features con --bin si-malonaldehyde-rgpot -- \
  /path/to/libxtb_engine.so malonaldehyde-xtb.bin \
  /path/to/instanton-rev13/malonaldehyde transfer
```

Both routes report station energies and maximum gradients, and, when an
archive is given, maximum elementwise differences from the archived dense
Hessians. They also report whether curvature is the engine's analytic
Hessian-vector product or the Richardson fallback. `transfer` then reports,
at 250 K, 200 K and 150 K, `ln kappa`, the nominal solver bar, the half-step
solver bar, the step sensitivity, the combined bar, force calls, Hessian
calls, Hessian-vector calls, wall time and any typed refusal. A
capability-query error is reported rather than treated as a missing analytic
product. On `transfer`, any requested temperature that is refused, including
a combined bar above `1e-4`, makes the process exit non-zero after the
remaining temperatures have been printed.

## Surface identity and current limitation

rgpot already supplies generic GFN2-xTB backends through libxtb and tblite.
The accompanying rgpot patch makes `libxtb_engine` honor its structured XTB
configuration instead of silently using defaults. On the archived structures
the driver's energies differ from dxtb 0.4.0 by less than `6e-7 Ha`. The
earlier revision of this note also recorded differences below `6e-7 au` in the
mass-weighted Hessian eigenvalues and of at most `5 cm-1` in frequency; those
figures are not reproduced by the driver's output. The library the driver links
is libxtb 6.6.1, not the 6.7.1 that the earlier revision named:
`libxtb_engine.so` resolves `libxtb.so.6` to
`/usr/lib/x86_64-linux-gnu/libxtb.so.6.6.1` (Ubuntu `libxtb6` and `libxtb-dev`
6.6.1-1), and `/proc/PID/maps` of every running driver in the runs of
`docs/measurements/mhz-precond-2.md` lists that file (`logs/libxtb-proof.txt`).
The driver's energies against the `energy_dxtb` of the archive are
`-5.886383e-7 Ha` at the minimum and `-5.900076e-7 Ha` at the saddle.

The driver rotates coordinates by one fixed proper SO(3) matrix before every
engine call and rotates forces back. This avoids an analytic gradient defect
for out-of-plane displacements of a molecule lying exactly in a coordinate
plane, recorded by the earlier revision against what it named libxtb 6.7.1. The
defect was not re-tested on the 6.6.1 that is linked. The former `4.4e-2
Ha/bohr2` Hessian discrepancy was this coordinate-plane defect, not a
difference between the libxtb and dxtb energy surfaces.

When `rgpot_engine_caps` advertises `analytic_hvp`, curvature is that product,
rotated back to host bohr, and a dense Hessian is one product per unit
direction. Otherwise curvature stays the normalized-direction, four-point
Richardson force difference at `h = 5e-3 bohr`; the scale is fixed before
the run and is not adjusted to the result. A successful Richardson solve on
`transfer` is repeated at `h/2 = 2.5e-3 bohr` on a newly loaded engine with an
empty geometry cache, so the comparison does not inherit the nominal solve's
SCC history. The reported bar is the nominal solver bar plus the half-step
solver bar plus `|ln κ(h) − ln κ(h/2)|`. The temperature is refused when that
sum exceeds `1e-4`, and also when the half-step solve itself refuses. An
analytic product has sensitivity zero, so its bar is the solver bar. A
non-finite matrix or a non-positive Hessian step is refused. libxtb's
`xtb_hessian` is a finite difference, so the xtb engine keeps
`analytic_hvp = 0` and this driver uses the Richardson fallback. The CON
component masses are read by `readcon-core`, so the mass-weighted Hamiltonian
uses the archived `O = 15.9994`, `C = 12.0107`, and `H = 1.00794` dalton
values. On the serial OpenBLAS run, energy errors are `-5.886383e-7 Ha` at
the minimum and `-5.900076e-7 Ha` at the saddle. Maximum gradient magnitudes
are `1.020441e-8` and `8.743522e-9 Ha/bohr`; maximum elementwise dense-Hessian
differences are `7.544219e-6` and `7.861827e-6 Ha/bohr2`. The serial Netlib
run prints `7.544218e-6` and `7.861826e-6` for the Hessian differences and
`8.743524e-9` for the saddle gradient.

That numerical agreement does not make the surfaces identical. The archived
run used Torch autograd Hessians from dxtb 0.4.0. The public libxtb and tblite
C APIs expose energy and force, but no analytic Hessian or HVP, so rgpot
correctly advertises no analytic HVP for either backend. The corrected 100 K
OpenBLAS run reaches the final cold continuation rung and completes its
fixed-beta correction. The sector gap falls to `3.757e-4` at level 5, above
the `1.0e-4` acceptance threshold, then rises to `8.993e-4` at level 6 (an
earlier revision of this note recorded `2.060e-4` and `3.413e-4`). The
solver refuses with `the sector extrapolation stopped converging at level 6`.
It spends 129,942 engine force calls and 32,147 Richardson HVP requests,
versus the archived completed run's 2,302 energy, 1,532 gradient, and 757
analytic-Hessian evaluations. No certified 100 K rate is therefore claimed.
The serial Netlib run also refuses at level 6: its gap falls to `8.239e-4` at
level 5 and rises to `1.269e-3`. Thus neither BLAS arm returns `ln(kappa)` or
an error bar to compare with the referee `6.5879617660`. Those 100 K
counts and gaps are the earlier corrected run, and 100 K was not run again
with the `transfer` driver. The default route remains half then auto on one loaded
engine, and a printed refusal there does not change the process status.

The missing canonical component is a generic dxtb engine in rgpot that owns a
persistent dxtb calculator and exports `rgpot_engine_hvp` using Torch
autograd. Until rgpot owns that engine, reproducing the archived rate through
the Rust cold solver is blocked; adding dxtb/Torch calls to
spectral-instanton would create the local PES layer this lane forbids.
`scripts/dxtb_force_server.py` is that out-of-process force server and is not
a local PES inside this crate.

## H-transfer at 250 K, 200 K and 150 K

None of the three temperatures is a certified rate. This table is the record
from PR #164; xTB was not run again after it. The acceptance threshold
stays `1.0e-4`. Curvature in that record is the Richardson fallback at
`h = 5.0e-3` bohr. Each solve, including the half-step probe, loads a new
engine and starts from an empty geometry cache. The reported bar is the
nominal solver bar plus the half-step solver bar plus
`|ln κ(h) − ln κ(h/2)|`. A half-step that itself refuses, or whose bar is not
finite, leaves the sum unbounded.

Serial OpenBLAS, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`. The driver
printed `curvature=richardson step_bohr=5.000000e-3`. Station checks were
`minimum_energy_ha=-16.552266964792420`,
`saddle_energy_ha=-16.546278154765361`, maximum gradients
`1.020441352e-8` and `8.743522425e-9 Ha/bohr`, and maximum Hessian
differences `7.544219484e-6` and `7.861827273e-6 Ha/bohr2`. The station used
218 force calls and 54 Richardson products. The process exited 1. Wall
times were 74.001 s and 70.632 s at 250 K, 99.394 s and 128.067 s at 200 K,
and 190.273 s at 150 K. That record named libxtb 6.7.1; the library this tree
links, above, is 6.6.1.

| T (K) | ln kappa | solver bar | half-step bar | sensitivity | bar | forces | half-step forces | refusal |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 250 | 2.4237268442526014 | 5.975921e-5 | 7.152187e-5 | 1.215912e-4 | 2.528722e-4 | 38178 | 38178 | bar exceeds 1e-4 |
| 200 | 2.8688436847585175 | 5.068385e-5 | unbounded | unbounded | inf | 51911 | 65827 | half-step sector level 6 |
| 150 | refused | | | | | 99814 | | sector level 6 |

The 250 K nominal and half-step each used 9402 Hessian-vector products and 0
Hessian calls. The 200 K nominal used 12777 products; the half-step used
16256 and stopped with `gap 4.510e-4 after 2.002e-4`, so its bar is
unbounded. The 150 K refusal is `the sector extrapolation stopped converging
at level 6: gap 3.676e-4 after 1.327e-4`. The process returned one runtime
error listing the three temperatures and exited 1.

The same binary on reference Netlib (`libblas.so.3.12.0`,
`liblapack.so.3.12.0`, no `libopenblas`) prints the same curvature line.
Station forces are 218. Energies are
`minimum_energy_ha=-16.552266964792420` and
`saddle_energy_ha=-16.546278154765346`. Gradients are `1.020441236e-8` and
`8.743524097e-9`. Maximum Hessian differences are `7.544218087e-6` and
`7.861826200e-6 Ha/bohr2`. The process exited 1. Wall times were 76.051 s
and 74.007 s at 250 K, 106.217 s and 100.828 s at 200 K, and 199.618 s at
150 K.

| T (K) | ln kappa | solver bar | half-step bar | sensitivity | bar | forces | half-step forces | refusal |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 250 | 2.4236604501711332 | 5.984251e-5 | 5.926528e-5 | 7.729980e-5 | 1.964076e-4 | 38178 | 38178 | bar exceeds 1e-4 |
| 200 | 2.8687563648674312 | 5.702359e-5 | 5.860084e-5 | 6.240428e-5 | 1.780287e-4 | 51811 | 51811 | bar exceeds 1e-4 |
| 150 | refused | | | | | 99814 | | sector level 6 |

The Netlib 150 K refusal is `the sector extrapolation stopped converging at
level 6: gap 2.468e-4 after 1.683e-4`. The OpenBLAS and Netlib 250 K nominal
values differ by `6.6394081468246213e-5`. The 200 K nominal values differ by
`8.7319891086234946e-5`. Every finite bar is larger than the split it would
have to cover, and every bar is above `1.0e-4`, so none of the six solves is
certified. The 200 K OpenBLAS half-step does not converge, so that
temperature has no finite bar.

Hessian calls during every solve stay 0. The xtb engine does not advertise
an analytic Hessian. The fix for a certified molecular rate is an engine
that registers a true analytic Hessian-vector product. This driver already
prefers that product, and an rgpot engine can serve a dense Hessian from it.
libxtb's `xtb_hessian` is a numerical difference and is not that product.
