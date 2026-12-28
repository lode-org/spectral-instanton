# Measurement: exact fluctuation jets and the S-fraction enclosure

Base `d1cf6a7d4028874ef5b8c557dcfe09cd25acc88f`. Rustc 1.88.0, serial
(`--test-threads=1`). Correctness runs only; no timings.

## Verdict

**Proven on the analytic targets; no surface jet in this crate until
rgpot-core's is pinned.**

- The fluctuation jet takes interval enclosures of the exact Taylor
  coefficients of a surface along a line. No derivative is differenced and
  no step or rung is chosen; a surface without an exact jet is refused.
- On the double-well top and the Eckart tops the enclosure of the
  fluctuation factor is a theorem (`Bracket::Proven`): the model is a
  Stieltjes function by an explicit positive measure, and every series
  coefficient computed from the closed-form top jet meets the model's.
- The interval Taylor arithmetic and the CH5 2008 jet live in rgpot-core
  (`rgpot_core::taylor`, `rgpot_core::ch5_2008`), delivered as
  `rgpot-taylor-jet-1` on rgpot `develop` and specified in
  `docs/specs/rgpot-taylor-jet.md`. This crate keeps no copy and pins no
  unmerged rgpot head, so every surface's `Pes::taylor_jet`, CBE included,
  refuses with `TaylorRefusal::NoJet`.
- The CBE quantity is a **projected single-mode diagnostic**, one saddle
  vibration held along the orbit. It is not a rate factor and is not added
  to `ln κ`; it is `Conditional` at best, and today it is refused at the
  jet.

## What is computed

- `Pes::taylor_jet(x, v, order)` returns enclosures of
  `c_k = D^k V(x)[v^k] / k!`. Its default is `Err(TaylorRefusal::NoJet)`,
  and no surface overrides it. `TaylorRefusal` also names a shape that does
  not fit, a branch whose enclosure contains its threshold and an argument
  at the edge of an analytic domain, matching rgpot-core's `JetError`.
- `fluctuation_jet` contracts `J_k = Σ_j w_j k! c_k(x_j, ψ_j)` over a
  weighted field and adds a kinetic term to `J_2`. `Series::from_jet`
  takes the Gaussian moments of the expanded exponential. `Γ_n` needs
  `J_3 … J_{2n+2}`, and the series runs until the data stop it:
  - the next `J_k` is past the jet (`SeriesEnd::Jet`);
  - the next `J_k` encloses zero without being exactly zero
    (`SeriesEnd::JetSign`);
  - `Γ_n` encloses zero (`SeriesEnd::GammaSign`). That `Γ_n` is dropped.
- `Series::bracket` and `Series::prove` build the S-fraction
  `Γ_0 / (1 + a_1 / (1 + a_2 / …))` and return its last two convergents:
  the even one, `[j/j]`, above the sum, and the odd one, `[j/j+1]`, below
  it. Each `a_k` must be positive: a negative one is `NotStieltjes`, and
  one whose enclosure contains zero is `Undetermined`.
  - `bracket` returns `Conditional`.
  - `prove` takes a `StieltjesWitness` and returns `Proven`. The quartic
    top's witness is `E exp(-z s⁴)`, whose density is completely monotone;
    the `sech²` top's is `E[1/(1 + s²/(2c))]`.
- `Series::from_coefficients` takes coefficients from another producer.
  It is the interface for the uniform O(ħ) lane's all-mode `Γ_1`.

## Analytic targets

The arithmetic tests moved with the arithmetic: rgpot-core's
`tests/taylor.rs` checks every recurrence against exact rational series and
two compositions (`sech²` and the quartic well) against closed forms.

`tests/resurgence_hvp.rs` checks the series and enclosures. The top jets
are built in the test from closed forms: the quartic's `J_2` and `J_4` as
rationals, and `sech²` from the Bernoulli numbers. The Eckart references
are Sollya-rounded (`certify/resurgence_hvp.sollya`). The quartic reference
is from mpmath, by the Bessel form and by quadrature, which agree to 1e-30
(`code/test_resurgence_hvp.py`). That script also checks:

- the Gaussian-moment recurrence against closed rationals, in exact
  fractions;
- the sign of every S-fraction convergent, for Eckart `c` = 1, 2, 5, 12 and
  for the quartic.

| case | series | enclosure of `F` | kind | reference |
|---|---|---|---|---|
| double well `V_0 = 2`, top, jet order 20 | `Γ_0 … Γ_9`, end `Jet { order: 21 }` | [0.934197521764, 0.934261319854] from [4/5], [4/4] | proven | 0.934220772604 |
| double well, minimum | `Γ_1 > 0` | refused: `NotStieltjes { index: 1 }` | | real Borel singularity |
| Eckart top `c = 2`, jet order 22 | `Γ_0 … Γ_10` | [0.842667879683, 0.842777441189] from [4/5], [5/5] | proven | 0.842738458576 |
| Eckart top `c = 12`, jet order 22 | `Γ_0 … Γ_10` | [0.962690314931, 0.962690317374] | proven | 0.962690316878 |
| exact Eckart series `c = 12`, 12 terms | | [0.962690316745, 0.962690317374] | proven | 0.962690316878 |
| exact Eckart series `c = 2`, without a witness | | conditional; `log_factor` refused | conditional | |

The refusals each have a test:

- an `a_k` straddling zero gives `Undetermined`, and a negative `a_k` gives
  `NotStieltjes`;
- a witness for another model gives `WitnessMismatch`;
- a one-coefficient series gives `Order`;
- a flat quartic gives `Curvature`;
- a surface without a jet gives `Jet(NoJet)`, and the double well, coupled
  well and Eckart surfaces are such surfaces;
- a straddling `J_3` or `J_5` gives `JetSign`, and a harmonic jet gives
  `GammaSign` at `Γ_1 = 0`.

## CBE jet in rgpot-core

`rgpot_core::ch5_2008` is `POT` of `code/si/pes/pot/ch52008.f` on
`rgpot_core::taylor`, with every literal at its compiled value; `ANUZERO`
is a default-real literal, so it is the binary32 value
`-0.7098324298858643`. Its test compares `c_0` and the odd and even parts
of the order-16 jet with energies of the compiled source at the saddle and
two displaced points, within the source's declared roundoff
`ops * eps * max(scale, |E|)`. The worst gap is 3.5e-16 against bars of
3e-13 to 4e-12.

The compiled gradient is not a reference. It converts with the truncated
factor `0.0201723` where the energy uses `0.03812 * 0.52918 =
0.0201723416`, a relative offset of -2.06e-6. `ch52008.f` in this repository
has the exact factor since.

## Reference cells (`tests/resurgence_cells.rs`)

Along the soft saddle vibration of the proton coupled well and of CBE (rank
1 in the Eckart-projected Lanczos spectrum; rank 0 is asserted negative and
rank 1 positive), `fluctuation_jet` stops at the first node with
`Refusal::Jet(TaylorRefusal::NoJet)`, and the tests assert exactly that.
The hvp-2 diagnostic values came from the local transcription that rgpot
now owns; they are not reproduced here.

## Interface for the uniform O(ħ) lane

The beyond-Gelfand-Yaglom term needs the τ-dependent fluctuation Green
function, the cubic and quartic all-mode contractions, the zero-mode
Jacobian and the reactant counterpart, with no double counting against the
determinant. That term belongs to the uniform O(ħ) lane. Its coefficients
enter here as `Series::from_coefficients(vec![Γ_0, Γ_1, …])`. A one-term
series is enclosed by `[1 / (1 - Γ_1), 1]`. The enclosure is `Conditional`
unless that lane supplies a Stieltjes witness for the full term.

## Gaps

- No CBE enclosure is proven or, today, computed. With the CH5 jet (in
  hvp-2, from the transcription rgpot now owns) its `a_1 … a_5` were
  positive, which is consistent with a Stieltjes factor but does not prove
  one, and `Γ_5 / Γ_4 ≈ -6.8` is the growth of an asymptotic series.
- No surface in this crate has a jet until an rgpot release with
  `rgpot_core::taylor` and `rgpot_core::ch5_2008` is pinned. Then the
  double well, coupled well and Eckart evaluate their energies on
  `rgpot_core::taylor::Taylor`, `CbePes::taylor_jet` calls `Ch52008`, and
  `RgpotPes::taylor_jet` forwards to `rgpot_potential_taylor_jet`.
- The single-mode diagnostic replaces the orbit integral by its node sum,
  and holds the mode fixed along the orbit. It is not the all-mode
  correction and carries no rate claim.
