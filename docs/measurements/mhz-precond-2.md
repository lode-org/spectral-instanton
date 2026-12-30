# MHz-averaged preconditioner, second pass

Author: Rohit Goswami. The idea follows S. Dinda, S. N. Bandyopadhyay, and
D. Goswami, *OSA Continuum* **2**, 1386 (2019), DOI `10.1364/OSAC.2.001386`.

This note stacks on `docs/measurements/mhz-precond.md` (the opt-in
`ColdPreconditioner::NodalHessian`) and on the continuation fixes of
`mhz-rung-fix-1`, which are on `develop` for the default path: a terminal
fixed-β jump that fails its merit test is rejected with a smaller radius, and
an arclength rung that corrects past the target is retaken as the terminal
jump. Every product, residual, Morse index and determinant is computed by the
same code under both preconditioners; a Jacobian product is whatever the
surface's directional derivative gives, and for an XTB engine it is a finite
difference of forces. The preconditioner is the operator that preconditions the
Krylov solves of the Newton corrections. The corrections are solved inexactly
to a tolerance, so a different preconditioner can change the accepted
corrections, and with them the Newton-step and force counts and the low digits
of the rate. Each rate carries its own error bar under either choice, and on
the rows measured the two rates agree inside the summed bars; no claim is made
that either bar bounds the error of the rate.

## How the nodal preconditioner is selected

`ColdOptions` and the existing entry points (`cold_ln_kappa`,
`cold_ln_kappa_with_options`) are unchanged from `develop` and use the saddle
blocks. The nodal operator is chosen with a new entry point,
`cold_ln_kappa_with_preconditioner(pes, system, beta, options,
ColdPreconditioner::NodalHessian)`. `ColdPreconditioner` is
`#[non_exhaustive]`, a new type, so it breaks no downstream code. `SiError` is
a public enum that is not `#[non_exhaustive]`, and `SiError::Nodal(NodalRefusal)`
is a new variant of it, so a downstream `match` on `SiError` without a wildcard
arm stops compiling. `NodalRefusal` is a new type.
`the_existing_entry_points_use_the_saddle_blocks` solves with each entry point
and compares the bits.

## Counts

Counts are Newton steps / orbit products / total products / forces at the raw
temperature, one thread, `OPENBLAS_NUM_THREADS=1`. Orbit products include
every product spent building a preconditioner. The tables are Netlib
(`logs/harness/{proton,cbe}-{saddle,nodal}-strict0-netlib.log`; the OpenBLAS logs are beside
them). The saddle-block column is the default path of `develop`, which carries
`mhz-rung-fix-1`. `proton` is the two-coordinate coupled well of the test module; `cbe`
is the 18-coordinate CBE-2008 H+CH4 surface, run as a molecule.

OpenBLAS gives the same counts on every row that returns a rate except nodal
proton 150 K (26 / 4045 / 6185 / 2097), and the nodal proton 10 K row ends on
`Runtime` (the sector extrapolation) where Netlib ends on `Index`. The CBE
rows are the same on both libraries. A refused row carries its refusal and no
counts: a refusal prints none.

| row | saddle blocks | nodal Hessian | total products, nodal against saddle |
| --- | --- | --- | --- |
| proton 150 K | 27 / 6123 / 8263 / 2122 | 26 / 3898 / 6038 / 2097 | −26.9% |
| proton 100 K | 36 / 19570 / 22982 / 3007 | 32 / 6705 / 10117 / 3042 | −56.0% |
| proton 50 K | 39 / 36189 / 48305 / 5847 | 32 / 13865 / 25981 / 5252 | −46.2% |
| proton 20 K | refused, `Index` | refused, `Index` | |
| proton 10 K | refused, `Runtime` | refused, `Index` | |
| proton 5 K | refused, `Index` | refused, `Index` | |
| CBE 300 K | 14 / 1761 / 5997 / 827 | 13 / 2898 / 7134 / 802 | +19.0% |
| CBE 150 K | 24 / 8704 / 20086 / 2065 | 20 / 7653 / 19035 / 1917 | −5.2% |
| CBE 100 K | 34 / 27005 / 45065 / 3947 | 28 / 15074 / 33134 / 3653 | −26.5% |
| CBE 50 K | refused, `Index` | refused, `Index` | |
| CBE 40 K | refused, `Index` | refused, `Index` | |

The rates agree with the saddle blocks inside the summed bars on every row that
returns a rate (on Netlib the largest difference is 2.96e-7 at CBE 300 K, against summed
bars of 1.05e-4).

The nodal build spends `(d − 6) · nodes` products per corrector on a molecule,
the saddle blocks spend none, and the saddle blocks need more Krylov
iterations as the temperature falls. The two costs cross on the H+CH4 surface:
nodal costs 19.0% more total products at 300 K, a short warm orbit where the
saddle blocks need few iterations, and 5.2% and 26.5% fewer at 150 and 100 K.
That is a property of this surface and these temperatures. It is the reason the
opt-in is per system and the default stays the saddle blocks: nodal is not
cheaper at every row. The forces are lower at every row of the CBE table that
returns a rate and at every proton row that returns a rate but 100 K (3042
against 3007); the difference is a difference of trajectory, since the
two preconditioners give different merit values and the trust radius accepts
and rejects different rungs.

## Default outputs are unchanged

The saddle-block path is the default. Against `develop` at `5fe8cd80`, which
this branch is merged with, the `MEASURE-ROW` lines of the saddle-block run
carry the same bit patterns of `ln κ` and of the bar and the same counts at
every row (proton 150 to 5 K, CBE 300 to 40 K), on Netlib and on OpenBLAS, with
`ColdOptions::default()` (`certify.strict = false`) and with
`certify.strict = true`. The comparison is `diff` of
`logs/harness/develop-{proton,cbe}-saddle-strict{0,1}-{netlib,openblas}.log`
against `logs/harness/{proton,cbe}-saddle-strict{0,1}-{netlib,openblas}.log`;
the harness prints the bits. `develop` now skips the strict contraction solve
until the residual and merit gates pass, which lowers the product counts of
both columns against an earlier revision of this note; the saddle column is
`develop`'s own. The malonaldehyde runs were measured on this branch only.
The non-strict nodal and saddle rows are those of the table above.

## Strict certification

`ColdOptions.certify.strict` selects the tighter orbit tolerance and is
independent of the preconditioner; `cold_ln_kappa_with_preconditioner` passes
it through unchanged, and the strict contraction diagnostic uses the
preconditioner of the call: the one the corrector already holds or, if it holds
none, one it builds and keeps for its Newton steps. A corrector therefore
assembles the nodal operator at most once. Before this change the diagnostic
assembled a second one at the final point after the Newton steps had assembled
the first. With the saddle blocks the operator is the same either way, since it
depends on the grid, which a fixed-β corrector does not move, and the saddle
rows are bit-identical to `develop` (below). With the nodal Hessian the
diagnostic's Krylov solves are conditioned by the operator of the corrector's
first Newton step, as its Newton steps are; no Jacobian product changes.
`a_strict_nodal_corrector_assembles_its_operator_once` counts the products the
surface is asked along a coordinate axis, which only the assembly asks, and
requires exactly `nodes · d` for a converged start and for a perturbed start
that takes a Newton step. Reverting to the second assembly fails it with twice
that count (`logs/mutation/build-twice-diagnostic-*.log`). With
`strict = true` the proton 10 K nodal row ends on the contraction refusal on
both libraries. Total products (`hvps`) of nodal against
saddle with `strict = true`, Netlib (OpenBLAS in brackets where it differs, to
one decimal):

| Surface | T (K) | nodal against saddle |
| --- | --- | --- |
| coupled well | 150 | -60.6 percent (-60.4) |
| coupled well | 100 | -77.5 percent (-77.7) |
| coupled well | 50 | saddle certifies; nodal refused, the fixed-β step did not decrease the merit |
| CBE | 300 | +13.5 percent |
| CBE | 150 | -12.7 percent |
| CBE | 100 | -36.7 percent (-36.8) |
| CBE | 50 | both refused, `Index { expected: 1, found: 3 }` |
| CBE | 40 | saddle `Index { expected: 1, found: 3 }`; nodal refused at the merit test |

The coupled well at 20, 10 and 5 K is refused by both preconditioners under
`strict = true`. The nodal refusal at 50 K on the coupled well is a result of
the strict tolerance on this system: it is not selected away, and the saddle
blocks remain the default. Logs: `logs/harness/{proton,cbe}-{saddle,nodal}-strict1-*.log`.

## The CBE 50 and 40 K refusals

On CBE 50 and 40 K the saddle blocks reach the collinear sheet and
`projected_morse_index` refuses it with `SiError::Index`. The first-pass nodal
run returned `SiError::Runtime("fixed-β Newton did not decrease the merit")`
before it got there. The terminal fixed-β step now reports such a failure as a
rejected step (`mhz-rung-fix-1`), and the continuation retakes the jump in
shorter rungs, so both preconditioners end on the typed refusal. Both
libraries return `SiError::Index { expected: 1, found: 3 }` for both
preconditioners at both rows (the `MEASURE-ROW cbe 50` and `cbe 40` lines of
the CBE logs), so the sheet carries three negative eigenvalues of the
projected second variation where the instanton has one.

The permanent test
`nodal_preconditioner_refuses_the_collinear_cbe_sheets_with_index` does not
name the refused temperatures. At each of 150, 100, 50 and 40 K it runs the
saddle blocks and the nodal Hessian. Where the saddle blocks give a rate the
nodal rate must agree inside the summed bars. Where the saddle blocks are
refused by the index check the nodal path must return `SiError::Index` with
the same expected value, a found value that differs from it, and the same
found tally. A rate on one side and a refusal on the other, or any other
error, fails. It counts the typed refusals and fails unless there is at least
one, so a surface that stopped refusing anywhere could not pass it. The variant
and its fields are matched; no error text is compared.

Two mutations of the index check in `finish` fail it on both libraries
(`logs/mutation/index-*.log`). Replacing `index_one_count != 1` by
`index_one_count != 1 && false`, a check that never holds, fails at `no
temperature was refused by the index check`, after all four sheets return
rates. Replacing it by `true`, so that every sheet is refused, fails at the
`found != expected` assertion at 150 K, where the found tally equals the
expected one.

## Rigid columns of a molecule

The potential is invariant under translations and rotations, so `H(x) g = 0`
for a translation `g`, and differentiating `∇V(x) · (e × x) = 0` gives
`H(x)(e × x) = e × ∇V(x)`. `chirp::evaluate` keeps the gradient at every node,
and `node_hessian` takes the six rigid columns from it and asks the surface for
`d − 6` products along an orthonormal completion of the rigid directions
(greedy pivoting over the Cartesian unit vectors, no tolerance). A system
without `molecule` set asks `d` products.
`node_hessian_from_rigid_identities_matches_the_unit_products` compares the
assembled node Hessian with `d` unit products on a displaced CBE geometry to
`1e-9` of its supremum (a chosen tolerance, not a derived one) and checks that
exactly `d − 6` products were asked.

### Linear molecules cost `d`, not `d − 6`

The saving needs the six rigid directions to be independent at the node. On a
linear molecule they are not: the rotation about the axis is no direction, so
there are five. `node_hessian` tests the independence of the six generators
(`d ε` times the generator's norm before orthogonalisation) and, where they are
dependent, drops the rigid columns and asks all `d` Cartesian directions. The
Hessian is the same; the cost is not. The per-node cost is `d` products
against `d − 6`, a factor `d / (d − 6)`: 2 for a four-atom molecule, 1.5 for
`d = 18`.

`a_linear_molecule_node_costs_every_direction` builds the Hessian of a
four-atom pair-spring molecule (`d = 12`) at a linear and at a bent geometry
and checks the Hessian against the closed form. The surface's own product
counter reads, in `logs/linear/linear-{netlib,openblas}.log`:

| node | `d` | products asked |
| --- | --- | --- |
| linear | 12 | 12 |
| bent | 12 | 6 |

An orbit whose nodes all lie on a line has dependent rigid generators for the
whole orbit, and `rigid_basis` refuses it with `SiError::Runtime` under either
preconditioner (`a_collinear_orbit_is_refused_at_its_rigid_generators`). A node
that is nearly but not exactly linear keeps the `d − 6` route; the rigid
columns then divide by the small norm of the nearly dependent generator, and
the error enters the preconditioner only, since every Jacobian product is
exact. No full orbit of a linear molecule was run, so no whole-solve cost for
that case is stated here.

## The 5 K and 10 K refusal class

The proton rows at 5 to 10 K return no rate on either preconditioner, and which
refusal comes back is not a property of the row: the nodal row at 10 K ends on
`SiError::Index` with Netlib and on the sector-extrapolation
`SiError::Runtime` with OpenBLAS. Both are refusals. The cause of the
difference was not isolated here, and no certificate margin is claimed for the
projected Morse index on either path; that is a separate issue and not part of
this change. No test pins the 5 or 10 K class. The rows pinned as `Index` are
CBE 50 and 40 K (by the test above) and proton 20 K.

## Malonaldehyde (GFN2-xTB through rgpot)

The malonaldehyde rows are measured by `si-malonaldehyde-rgpot`
(`crates/spectral-instanton/src/bin/si_malonaldehyde_rgpot.rs`, described in
`docs/measurements/malonaldehyde-rgpot.md`), which runs
`cold_ln_kappa_with_preconditioner` at one raw temperature
(`--temperature KELVIN --preconditioner saddle|nodal`) on the committed
archived minimum and saddle. The surface is rgpot's generic XTB engine,
`libxtb_engine`, built from the rgpot revision pinned in `Cargo.toml` against
libxtb 6.6.1 (the library each run maps, per `/proc/PID/maps`:
`logs/libxtb-proof.txt`) with `-Dwith_xtb=true -Dwith_rpc=true`, configured with
`testdata/malonaldehyde_xtb.capnp.txt` (GFN2, `d = 27`, run as a molecule). Every
energy and force is an rgpot engine call. libxtb has no analytic Hessian, so a
product `H v` is the driver's four-point Richardson difference of engine
forces, four forces per product. The count of engine force calls is therefore
about four times the product count, and the tables give both. One run, one
thread, one process per row;
`logs/malonaldehyde/head-{250,200,150,100}-{saddle,nodal}-{netlib,openblas}.log`.

Every row is run with the archive root given, so the dense Hessians of the two
stations are evaluated through the engine before the cold solve. The counts
depend on that call history: with the archive argument `-` the engine's
evaluations differ in the low digits and the 250 K saddle-block row is
15 / 999 / 9177 / 684 on Netlib, and the OpenBLAS saddle-block row at 100 K is
refused at level 7 instead of level 6
(`logs/malonaldehyde/head-noarch-250-saddle-netlib.log`,
`logs/malonaldehyde/head-noarch-100-saddle-openblas.log`).

Counts are Newton steps / orbit products / total products / forces, and the
last columns are the nodal Hessian's orbit-product ratio, its change in total
products and its change in engine force calls, against the saddle blocks.
Netlib:

| row | saddle blocks | nodal Hessian | orbit products | total products | engine force calls |
| --- | --- | --- | --- | --- | --- |
| 250 K | 14 / 972 / 9150 / 671 | 17 / 3467 / 11645 / 710 | 3.57× | +27.3% | +26.9% |
| 200 K | 19 / 2161 / 12427 / 940 | 19 / 5480 / 15746 / 934 | 2.54× | +26.7% | +26.3% |

OpenBLAS gives the same counts on both rows. The rates agree between the two
preconditioners inside the summed bars (differences 2.0e-7 at 250 K and 1.3e-9
at 200 K on Netlib; summed bars 1.20e-4 and 1.14e-4), and between the two
libraries inside them too (1.0e-5 and 2.0e-5, against summed bars of 1.20e-4
and 1.01e-4 on OpenBLAS, 1.20e-4 and 1.14e-4 on Netlib). The two rows are not far from the archived `log_kappa_instanton` of the
dxtb 0.4.0 run (`data/rate_vs_T.csv` of the archive): the differences are at
most 4.9e-5 at 250 K and 3.1e-5 at 200 K, but the archived run is a different
surface evaluator, so no agreement of the surfaces is claimed beyond that of
`malonaldehyde-rgpot.md`.

The nodal preconditioner costs more products on this surface at both
temperatures, and more engine force calls. The ratio of orbit products falls
with the temperature, as on the CBE surface above.

The 150 and 100 K rows are refused by both preconditioners on both libraries
with the `SiError::Runtime` of the sector extrapolation, which has no variant of
its own: at level 6 on
every row but one, level 7 for the nodal preconditioner at 100 K with OpenBLAS.
The refusal comes from the determinant's sector extrapolation, which runs after
the orbit is solved and does not depend on the preconditioner; at 150 K the
two preconditioners report the same gap on each library. The rows are
refused, not measured. With Richardson products from forces the extrapolation
does not converge at these temperatures, the failure that
`malonaldehyde-rgpot.md` records for the saddle blocks at 100 K. The
preconditioner comparison therefore stops at 200 K on this surface, and no
crossing is measured for malonaldehyde.

## The root's rank tolerance

The nodal operator is `A = M^{-1/2} J M^{-1/2}`, assembled from the node
Hessians. Its preconditioner is `|A|^{-1/2}` by a dense symmetric
eigendecomposition. The rigid generators `q` span a null space of `A` that no
vector meeting the preconditioner has a part in, so the assembly projects it
off and puts an eigenvalue on it to keep the matrix invertible.

That inserted eigenvalue is the Frobenius norm of the projected operator, which
is at least its spectral norm: it is of the operator's own scale, not a unit.
`AbsoluteRoot::new` takes the `rigid` eigenvalues nearest the shift as the
inert ones, after checking that they lie within `n ε max(‖A_phys‖₂, shift)` of
it, and takes the physical norm `‖A_phys‖₂` from the other eigenvalues alone.
It refuses, with `SiError::Nodal(NodalRefusal)`, a non-finite matrix entry
(checked before the eigensolver, so the refusal does not depend on what LAPACK
returns for NaN: `NonFinite`), a non-finite eigenvalue (`NonFinite`), rigid
generators that fill the space (`NoComplement`), a shift that is not positive
(`RigidShift`), a rigid eigenvalue off its shift by more than the tolerance
(`RigidEigenvalue`), and any physical eigenvalue of magnitude not above
`n ε ‖A_phys‖₂` (`UnresolvedEigenvalue`). Each variant carries the numbers of
the refusal, and the tests match the variant and its fields, not a message.
The threshold is therefore a
function of the operator's own norm and machine epsilon, and the inserted
shift sets neither the norm nor the threshold. In particular a well-conditioned
operator whose whole spectrum is far below one is no longer refused for the
inserted rigid scale.

`n ε ‖A‖₂` is the conventional rank tolerance of a symmetric eigenproblem of
order `n`: a backward-stable solver perturbs the spectrum by about
`p(n) ε ‖A‖₂`, here with `p(n) = n`. It is not derived for this operator, and
it does not bound the error of assembling `A` from `nodes · d` surface
products. It guards the preconditioner only, because every Jacobian product
is computed by the same code under either preconditioner, against an eigenvalue that is roundoff, whose `|λ|^{-1/2}` would
amplify noise. An accepted eigenvalue is not altered, so there is no floor.

`the_rank_tolerance_follows_the_operator_at_any_scale` multiplies an operator
with a rigid null space and a negative, a small and a large physical eigenvalue
by `1e-14`, `1e-6`, `1` and `1e6`. At every scale it must return the exact
root (inside 8 ε relative) and must refuse an eigenvalue at `1e-17` of the
scale. With a unit inserted eigenvalue counted in the norm, the earlier
design, the test fails with `SiError::Nodal(UnresolvedEigenvalue { magnitude:
1e-17, resolution: 1.1102230246251565e-15 })` at the smallest scale, where the
`1e-3 · scale` eigenvalue lies below `n ε` of the unit norm
(`logs/mutation/unit-shift-{netlib,openblas}.log`).
`the_absolute_root_refuses_a_broken_rigid_block` covers rigid
eigenvalues away from the shift and generators that leave no complement.

## The size of the dense operator

The nodal operator is a dense matrix of order `n = cosines · d`, and its
eigendecomposition is LAPACK `dsyevd` with eigenvectors, whose workspace is
`1 + 6n + 2n²` entries and is passed as a 32-bit integer. An order whose
workspace is not representable in that integer is refused with
`SiError::Nodal(NodalRefusal::OrderBeyondEigensolver { cosines, coordinates })`
before the surface is asked for a product and before any matrix is allocated.
The bound is derived from that interface, not from a memory budget: it is the
largest order for which `1 + 6n + 2n² ≤ i32::MAX`, found by the test and not
written into the code, and the product `cosines · d` is checked for overflow.
An order below it can still exhaust memory, which this does not test. The
guard is the first check of the assembly and of the assembled root.
`a_dense_operator_beyond_the_eigensolver_integer_range_is_refused` takes the
largest accepted order from the workspace formula, requires it to be accepted
as `n × 1` and `1 × n` and the next order to be refused, with the counts in the
refusal, and includes products that overflow and that wrap to zero.
`the_nodal_assembly_refuses_an_oversized_operator_before_any_product` calls the
assembly with a coordinate count one past the largest accepted and requires the
refusal with the surface's product counter unchanged. Three mutants fail them on
both libraries (`logs/mutation/size-guard-*.log`): the guard not called, the
integer check removed, and the overflow check replaced by a wrapping product.

## Tests

- `nodal_preconditioner_refuses_the_collinear_cbe_sheets_with_index` (150, 100,
  50 and 40 K; at least one typed refusal; saddle and nodal decide alike)
- `the_existing_entry_points_use_the_saddle_blocks`
- `node_hessian_from_rigid_identities_matches_the_unit_products`
- `a_linear_molecule_node_costs_every_direction`,
  `a_collinear_orbit_is_refused_at_its_rigid_generators`
- `the_rank_tolerance_follows_the_operator_at_any_scale`,
  `the_absolute_root_refuses_a_broken_rigid_block`,
  `the_absolute_root_refuses_non_finite_input`,
  `the_absolute_root_inverts_the_magnitude_and_drops_the_sign`,
  `the_absolute_root_accepts_a_small_eigenvalue_it_can_resolve`
- `nodal_preconditioner_keeps_the_cbe_rates`
- `a_resumed_accepted_point_builds_no_nodal_operator`,
  `a_strict_nodal_corrector_assembles_its_operator_once`
- `a_dense_operator_beyond_the_eigensolver_integer_range_is_refused`,
  `the_nodal_assembly_refuses_an_oversized_operator_before_any_product`

## Reproducing the rows

The CBE and coupled-well counts come from a measurement patch,
`measure-harness.patch` in the kit, applied to the tree. It adds
`zz_measure_proton` and `zz_measure_cbe` to the test module
(`MHZ_MODE=saddle|nodal`, `MHZ_T` a comma list of temperatures) and prints one
`MEASURE-ROW` line per temperature. Run it with
`cargo test --release --lib --no-run`, then
`OPENBLAS_NUM_THREADS=1 MHZ_MODE=nodal <test exe> --test-threads=1 --nocapture zz_measure_cbe`,
with `LD_LIBRARY_PATH` set to the Netlib or the OpenBLAS directory.

The malonaldehyde rows are one run of `si-malonaldehyde-rgpot` each, as in
`docs/measurements/malonaldehyde-rgpot.md`, with `--temperature` and
`--preconditioner` after the three positional arguments.
