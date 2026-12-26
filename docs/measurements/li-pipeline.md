# LI cosine warm start: measured closed

Base: `19f96880b265900416784311490d3e1b01763810`.

This is a measured-closed record. The LI loss rests on one real system,
H + CH4 on `CbePes`, one potential, and one family setting: the first shell
at \(V^\ddagger - 0.05\,\mathrm{eV}\), the paper controls, a 5% period gap,
and the serial protocol. It is not a general verdict. The coupled proton
well and the collinear CBE sheet at 50 K and 40 K are toys. The proton LI
family is the cap-hit example. No warm-start API, error variant, or
production switch is added.

The rows were produced by the li-pipeline-1 patch series `li-pipeline-1.mbox`,
which is not deposited in this repository
(commit `6c75ee5d`, tree `3559e040e2f38945055a6571dd2186af1361c8bf`, parent
`95e6708d`). That kit is not on a branch of this repository. Its harness and
the fixed-energy walk live only there. The kit calls `rgsaddle` revision
`e856a515189be36085576859281db692b6351f4d`, which has
`fixed_energy_mep_seed`, `LineNebConfig`, `LineNebSession`, `LineNebStatus`,
and `NaturalCubic`. The fixed-energy line method has since moved from
`rgsaddle` to `rginstanton`, which `si_lineb_2018` uses together with
`rgsaddle::Spline` and its natural ends.

## Result

On H + CH4, one fixed-energy LI family plus a cosine Newton at
300/250/200/150/100 K is more expensive than the cold start and more
expensive than beta continuation. The comparison counts each geometry once
and each directional product once. One shared saddle-energy geometry is
omitted from every arm.

| arm | OpenBLAS primitives | Netlib primitives |
|---|---:|---:|
| cold | 115,682 | 115,682 |
| beta continuation | 134,893 | 136,180 |
| LI family + refine | 138,757 | 138,757 |

Those sums split into geometries and directional products. Cold is 9,820
and 105,862 on both libraries. Continuation is 30,019 and 104,874 on
OpenBLAS, and 31,306 and 104,874 on Netlib. The LI sweep is 83,905 and
54,852 on both libraries.

The LI family row contributes 75,876 geometry evaluations: 73,688 gradient
geometries and 2,188 energy-only geometries, plus 13 directional products
for the unstable mode. The primitive table is the sum of the per-row `geom`
and `prod` columns in the recount files, not a stored constant.

The largest LI minus cold difference in \(\ln\kappa\) is `1.131122e-6` at
300 K, on both BLAS libraries. Every H + CH4 bar in the archived rows is
inside \(10^{-4}\).

## Why the earlier total was larger

The kit's harness rows store `CallCounter.gradient` and
`CallCounter.hessian`. The published lane added those two fields. At the
base revision `product_jacobian_matvec` evaluates one `pes.product` at each node
and then calls `counter.add(nodes, 2)` (`galerkin.rs`). `CallCounter::add`
with `deriv == 2` increments `energy`, `gradient`, and `hessian` by the same
node count. Adding `gradient` to `hessian` therefore counts those products
twice.

That overlapping sum is 115,682 for cold on both libraries, 211,248 for
OpenBLAS continuation, 212,535 for Netlib continuation, and 165,841 for the
LI sweep on both libraries. Cold agrees with the primitive recount.
Continuation and LI do not. Under the overlapping sum, LI looked cheaper
than continuation. Under the primitive recount, LI is behind both.

`docs/measurements/li-pipeline/check_record.py` recomputes the overlapping
sums and the 300 K gap from the archived counter rows, and adds the per-row
`geom` and `prod` columns to obtain the primitive totals. It does not call a
potential, and it does not read a table of primitive constants.

## H + CH4 rates

Six repetitions of each arm were identical on a given BLAS, so both type-7
quartiles equal the median. OpenBLAS \(\ln\kappa\):

| T (K) | cold | LI | LI − cold |
|---:|---:|---:|---:|
| 300 | 2.273406303615 | 2.273407434737 | 1.131122e-6 |
| 250 | 2.933130976809 | 2.933130984708 | 7.899e-9 |
| 200 | 5.244088862067 | 5.244088850002 | −1.2065e-8 |
| 150 | 11.450259563995 | 11.450259566273 | 2.278e-9 |
| 100 | 28.543969128580 | 28.543969275051 | 1.46471e-7 |

The i-PI referee \(\kappa(300\,\mathrm{K}) = 9.7126498\) is
\(\ln\kappa = 2.273429139\). The cold value is \(2.28\times 10^{-5}\) below
it. Literal-kelvin cold sits \(3.34\times 10^{-5}\) and \(6.52\times 10^{-5}\)
above the pre-CODATA CBE referees 11.45022621209 (150 K) and 28.543903951198
(100 K). The 150 K subtraction is \(3.3352\times 10^{-5}\), which rounds to
\(3.34\times 10^{-5}\).

The archived projection diagnostics are \(7.275\times 10^{-4}\),
\(1.413\times 10^{-4}\), \(1.241\times 10^{-4}\), \(5.837\times 10^{-4}\),
and \(0.942\) from 300 K to 100 K. The 100 K value is a diagnostic from that
run. It is not a certificate of the projection.

## Toy proton, cap hit

The coupled well at the pre-CODATA 150/100/50 K labels is a toy. Cold
certifies \(\ln\kappa\) 1114.397094433745, 2150.621843573652, and
5274.948416798045 on OpenBLAS. Netlib 50 K is 5274.948416792260. Against
the referees 1114.3970945219859, 2150.6218435445658, and
5274.9484154905357, the OpenBLAS gaps are \(-8.82409\times 10^{-8}\),
\(+2.90862\times 10^{-8}\), and \(+1.3075093\times 10^{-6}\). The Netlib
50 K gap is \(+1.3017243\times 10^{-6}\). Force and HVP counts match
across BLAS: 2,122/9,341, 4,424/35,900, and 5,847/55,466.

The LI walk in the kit hit its 24-path cap after 500,081 gradient
evaluations and 11,132 energy evaluations and still returned `Ok`. The
nearest shells were projected and Newton-refined. Each temperature came back
with Morse index 1 and projection diagnostics 4.752, 5.000, and 5.000. The
index is a result: the kit's refine returns an index error unless the orbit
index is 1. The empty \(\ln\kappa\) is a harness choice. On every `Ok` path
of the proton continuation and of the proton LI score, the kit writes
`ln_kappa: None` and does not evaluate a rate. The uncovered-temperature
refusal was not returned.

## Toy collinear CBE at 50 K and 40 K

The collinear sheet is a toy. Both BLAS libraries record the same statuses.
The cold solver returns
`SiError::Index` at both temperatures. The LI Newton returns
`SiError::Runtime`, after 4,485 gradients and 3,510 directional products at
50 K and 2,990 gradients and 2,340 directional products at 40 K. The cold
failure rows do not carry a force count.

## Reopening prerequisites

A later lane can add the capability only after all of the following hold.

1. The kit is ported to `rginstanton`, which exports
   `fixed_energy_mep_seed`, `LineNebConfig`, `LineNebSession` and
   `LineNebStatus`.
2. An uncovered temperature is a typed refusal. In the kit, a path cap, a
   failed optimisation, a failed shell, or a stalled period still returned
   `Ok`, and the nearest shell was selected with no check of the 5% period
   gap. The uncovered-temperature refusal was never constructed. The period
   guard increments when the new period is not strictly larger. It stops
   the walk when the guard exceeds 4, and that check happens before the
   path is appended. Four non-monotone paths are kept. The fifth is dropped
   and the walk still returns success.
3. The projection quantity is either a proved bound or it is named as a
   diagnostic. The published `bound` added a nodal gap to the movement
   between a fine series and a coarse series. That movement is an estimator.
   `tail_uniform` was omitted from `bound`. One test only required
   `bound + 1 > nodal_uniform`. The H + CH4 100 K diagnostic is about 0.942.
4. Non-finite input fails closed. `uniform_gap`, `tail_uniform`, and
   `positive_scale` kept a finite result when a NaN comparison was false.
   `project_endpoint` read `energy[0]` without a shape check. Endpoint and
   image energies were accepted without a finiteness check.
5. The added Rust is `rustfmt --check` clean.
6. Tests cover the family walk, warm-start preparation, nearest-path
   selection, the warm refine, temperature coverage, and the uncovered
   refusal. The four tests on the kit's module covered the shell integral,
   a cosine projection, and the disabled switch.
7. Any enable switch is consulted by the production route that it claims to
   gate. The kit's enable flag was read by the inventory printer and its
   own test.
8. At least one real system wins under this primitive count. An earlier
   one-target figure, cold at 300–150 K and LI only at 100 K, was reported
   as 169,210 primitives, of which the cold 300–150 K counter sum in this
   archive is 60,268. The remaining pieces, 80,729 and 28,200, are not in
   the per-row recount and this check does not derive them.
9. On the toy collinear sheet, a temperature that the cold solver refuses
   with `SiError::Index` is refused with that same variant by the reopened
   route. The kit's LI Newton returned `SiError::Runtime` at 50 K and 40 K.
   That sheet is a toy, and the result is not a default-path regression.

## Archive

`docs/measurements/li-pipeline/data/` holds the six-repetition counter rows
and the one-repetition recount rows. Each recount row carries `geom` and
`prod` for that arm. `check_record.py` adds those columns.
`docs/measurements/li-pipeline/recount.patch` is the kit patch that records
them. It applies to the li-pipeline-1 tree above, not to this branch.
