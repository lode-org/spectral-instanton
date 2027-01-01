# acc1x: first-order instanton correction

Code-owned rows are the stdout of `si-acc1x` (release, `OPENBLAS_NUM_THREADS=1`).
The systems run in parallel. `RAYON_NUM_THREADS` sets the number of threads;
the order of the rows and their digits do not depend on it.
`ln κ` is `ln(k/k_TST)`. The error columns are `ln κ_approx − ln κ_exact`.
A negative error is a rate below the exact rate. Bars are sums of the named
pieces. No bar in this file is a maximum of its pieces. The stdout appends
`rank_lin_cum`, `sign_cum`, `rank_lo_lin` and `rank_lo_cum`. Oracle lines
are marked `uncertified`: that logarithm is not a certified rate. The phrase
`unresolved within bar` means the gap does not exceed the summed bar. The
row does not pick the smaller central absolute error.

The order-ħ coefficient is `two_loop`: the cosine Wick sum on the resolvent
of the full periodic fluctuation operator. The negative eigenvalue stays in
that resolvent. A second, periodic discretisation of the same orbit removes
only the time-translation mode and is required to keep one negative
eigenvalue (`neg` below). A count of zero is refused and is not a rate.
The cumulant is `apply_first_order`, `ln κ_inst + Γ₁`. The linear row is
`ln κ_inst + ln(1+Γ₁)`.

On the coupled Eckart–Morse surface the instanton lies on `y = 0`, the
Hessian is diagonal there, and every mixed third derivative vanishes. The
transverse cubic and quartic diagrams use the harmonic Green function at
`V_yy = m ω²` with the same three weights, and the reactant Morse series is
subtracted. `Γ₁` is the longitudinal coefficient plus that transverse shift.

`Acc1xRefusal::NearCrossover` is returned when `β ≤ β_c` or the action
deficit `β(V‡−E)−W` is not above 1, so the omitted barrier-top sector is
not smaller than `e^{−1}`. The deficit is recorded only when it was
computed; otherwise the field is absent. For the symmetric Eckart barrier
the computed deficit is `γ(b−1)²/b`. `Acc1xRefusal::JetNotConverged` is a
diagram ladder that misses `LN_KAPPA_CERTIFICATION_BAR`.
`Acc1xRefusal::UncertifiedRateBar` is a summed bar on a certified `ln κ`
above that line. The scattering rows are an uncertified oracle, not that
certified rate.

## Symmetric Eckart, γ = 12

Exact column: `exact_eckart_rate`, the analytic continuum transmission and
its Boltzmann integral. Its bar is the nested-midpoint gap, the omitted
tail, and summation roundoff. `Γ₁ = 0.205617` against `π²/(4γ) = π²/48`,
inside `bar_g1` at every accepted `b`. `neg = 1`.

| b | ln κ LO | ln κ +1 | ln κ cum | ln κ exact | err LO | err +1 | err cum | bar cum | bar exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4/3 | refusal `NearCrossover`, deficit 1 | | | | | | | | |
| 1.2 | refusal `NearCrossover`, deficit 0.4 | | | | | | | | |
| 1.5 | 4.305233 | 4.492224 | 4.510850 | 4.453346 | −0.14811 | +0.03888 | +0.05750 | 1.05e−7 | 4.43e−8 |
| 2 | 8.161392 | 8.348383 | 8.367009 | 8.364754 | −0.20336 | −0.01637 | +0.00225 | 8.53e−8 | 5.24e−8 |
| 3 | 17.958659 | 18.145651 | 18.164276 | 18.160461 | −0.20180 | −0.01481 | +0.00382 | 1.37e−6 | 7.92e−8 |
| 6 | 51.612086 | 51.799077 | 51.817703 | 51.772023 | −0.15994 | +0.02705 | +0.04568 | 3.94e−5 | 2.71e−8 |

`bar cum` is `bar_leading + bar_gamma1`. The absolute-log-error gap between
the linear term and the cumulant is 0.0186 at `b = 1.5`, 0.0141 at `b = 2`,
0.0110 at `b = 3` and 0.0186 at `b = 6`. Each gap exceeds the summed bar on
that row (the two correction bars plus `bar exact`). The largest of those
sums is 7.28062143e−5 at `b = 6`, from `bar_lin` 3.34178351e−5, `bar_cum`
3.93612899e−5 and `bar exact` 2.70893039e−8. The cumulant is closest at
`b = 2` and `b = 3`. The linear
correction is closer at `b = 1.5` and `b = 6`. Both corrections beat the
leading order at all four accepted temperatures: the smaller of those gaps
is 0.0906, outside the summed bar. The two refused temperatures are the
near-crossover neighbourhood, where the truncation is not the rate.

At the paper temperature `b = 2` the code-owned rates, in units of
`10^{−11}` and normalised by the paper TST factor at `m = 1836`,
`a = 0.6604`, are leading 2.39895, linear 2.89221, cumulant 2.94659,
analytic exact 2.93995. Dušek, Lawrence and Richardson, J. Chem. Phys. 164,
024104 (2026), Table II, quote 2.40, 2.88, 2.95 and 2.94 in the same units.
The difference is the continuum diagram against their `N = 1024` bead
truncation.

A separate log-derivative oracle, `converged_symmetric_scattering`, agrees
with the analytic `ln κ` inside its own summed step, range and quadrature
bar: the gaps are 1.2e−4 at `b = 1.5` (bar 3.1e−4), 1.8e−4 at `b = 2`
(bar 6.0e−4), 1.1e−3 at `b = 3` (bar 4.2e−3) and 6.4e−3 at `b = 6`
(bar 2.0e−2).

## Asymmetric Eckart at β = 2 β_c

`V∞ = −18/π`, `V0 = 13.5/π`, `a = 8/√(3π)`, `m = 1`, `β = 4π`. Longitudinal
`Γ₁ = 0.09979` (9.98%). `neg = 1`. The exact column is
`converged_asymmetric_scattering`: a scalar log-derivative integral whose
bar is the sum of the step, range and quadrature gaps on `ln κ`.

| | ln κ | err vs oracle | rate / 10^{−8} |
| --- | --- | --- | --- |
| leading | 9.065136 | −0.10072 | 3.67431 |
| linear | 9.160252 | −0.00561 | 4.04096 |
| cumulant | 9.164922 | −0.00094 | 4.05988 |
| oracle | 9.165859 | 0 | 4.06368 |

The oracle bar is the summed step, range and quadrature gap, 4.78e−3. The
absolute-log-error gap between the linear term and the cumulant is 4.67e−3,
so the +1 and cumulant are not resolved from each other within the oracle
bar on that row (`unresolved within bar`). The cumulant error −0.00094 does
not exceed the bar, so its sign is not resolved. Only the leading-order gap
0.101 is outside the bar. J. Chem. Phys. 164,
024104 (2026), Table I, quotes 3.674, 4.04 and 4.056 in the same units, and
relative errors −9% and −0.4% for the leading and linear rates. Those quoted
rates sit inside the oracle bar: `ln(4.056/4.06368) = −0.0019`.

## Eckart–Morse at β = 2 β_c

Longitudinal piece: the symmetric Eckart instanton at `b = 2` (`m = 1` in
`two_loop`; `ln κ` does not depend on that mass). Transverse piece:
`transverse_jet`. Rates below use the paper TST factor at `m = 1836`, so
the leading order is 2.39895×10^{−11} on every row. `neg = 1`.

The exact column is `converged_eckart_morse`, an uncertified oracle.
Asymptotic Morse channels are a Colbert–Miller sinc DVR (240 points on
`y ∈ [−8, 28]`, 16 channels). The log-derivative matrix is propagated in `x`
with the potential constant over each step, so `ln κ(h) = ln κ + c h² + c′h⁴`;
the reported value is the Richardson extrapolant of `(h/2, h/4)`, and its
change from the extrapolant of `(h, h/2)` is the step bar. The thermal
integral runs on order-8 Gauss–Legendre panels cut at the channel thresholds
`u = β(ε_n − ε_0)`, where the integrand has a kink. The bar sums the step
bar, the gaps from shortening the range to 0.75 of `x_max`, halving the
energy panels, dropping to 12 channels and to 180 DVR points, and `β` times
the ground DVR miss.

Two limits are closed. The uncoupled row is separable, and its `ln κ` is the
one-dimensional Eckart factor from the closed transmission,
8.364754238581662; the oracle gives 8.36475422970568 (`9e−9`, bar `1e−7`).
For `σ_e → ∞` channel `n` crosses the barrier on a plateau
`ε_n(χ₀) − ε_n(χ_∞) < 0`, so its flux is the Eckart transmission at
`E − ε_n(χ₀)` above its reactant threshold `ε_n(χ_∞)` and zero below:

```text
κ(∞)/κ(0) = Σ_n e^{−βε_n(χ₀)} ∫_{Δ_n}^∞ P(E′)e^{−βE′}dE′ / [Q(χ_∞) ∫_0^∞ P(E′)e^{−βE′}dE′],
Δ_n = ε_n(χ_∞) − ε_n(χ₀),
```

`eckart_morse_adiabatic_ln_ratio`, 0.19042986913546. The ratio of Morse
partition functions, 0.19059647031383, counts the closed strip and is
1.7e−4 too high: deep tunnelling weights the lowest energies, where the strip
sits. The oracle shift converges as `1/σ_e²` (successive differences shrink
by 4.00), and Richardson from `σ_e = 64, 128` gives 0.1904297855, `9e−8`
from the closed form. The test `a_wide_coupling_reaches_the_adiabatic_limit`
holds the `σ_e = 256` row to the limit within the summed bar.

| σ_e | oracle / 10^{−11} | ln κ | bar | err LO | err +1 | err cum | Table II | ln(Table II / oracle) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uncoupled | 2.93995 | 8.364754 | 9.8e-08 | -0.20336 | -0.01637 | +0.00225 | 2.94 | +0.0000 |
| 1/4 | 3.00145 | 8.385456 | 3.0e-07 | -0.22406 | -0.02204 | -0.00019 | 3.00 | -0.0005 |
| 1/2 | 3.17871 | 8.442838 | 9.5e-07 | -0.28145 | -0.02617 | +0.00937 | 3.18 | +0.0004 |
| 1 | 3.42293 | 8.516859 | 2.1e-06 | -0.35547 | -0.04814 | +0.00432 | 3.42 | -0.0009 |
| 2 | 3.52233 | 8.545483 | 2.6e-05 | -0.38409 | -0.05775 | +0.00180 | 3.52 | -0.0007 |
| 4 | 3.54804 | 8.552757 | 9.3e-05 | -0.39137 | -0.05979 | +0.00179 | 3.68 | +0.0365 |
| 8 | 3.55449 | 8.554573 | 4.2e-06 | -0.39318 | -0.06027 | +0.00184 | 3.57 | +0.0044 |
| 16 | 3.55612 | 8.555031 | 3.8e-06 | -0.39364 | -0.06039 | +0.00185 | 3.61 | +0.0150 |
| 32 | 3.55653 | 8.555146 | 3.8e-06 | -0.39375 | -0.06042 | +0.00186 | 3.63 | +0.0204 |
| 64 | 3.55663 | 8.555174 | 3.9e-06 | -0.39378 | -0.06043 | +0.00186 | 3.63 | +0.0204 |
| 128 | 3.55665 | 8.555182 | 3.7e-06 | -0.39379 | -0.06043 | +0.00186 | 3.64 | +0.0232 |

J. Chem. Phys. 164, 024104 (2026), Table II, quotes the exact column in the
last two columns. It agrees with the oracle to its printed rounding for
`σ_e ≤ 2` (`|Δ ln κ| ≤ 9e−4`) and departs by 0.004 to 0.037 for every
`σ_e ≥ 4`. There it meets neither limit: it is not monotone at `σ_e = 4`,
and its wide value 3.64 implies a shift `ln(3.64/2.94) = 0.214` from its own
uncoupled row, 0.023 above the closed-form limit. The cumulant errors quoted
there for `σ_e ≥ 4` (−3.1% at `σ_e = 4`, about −2% beyond) are errors of that
column; against the oracle the cumulant is within 0.0019 in `ln κ` on every
row from `σ_e = 2` on.

## Not computed

Collinear H + H₂, D + D₂ and T + T₂ use the CCI surface of the paper's
Ref. 62. That surface is not in this tree, and no rate was invented for it.
Table III of J. Chem. Phys. 164, 024104 (2026) quotes relative errors
(err₀ / err₁ / err₁c, percent) at `β = 2 β_c`: H −45 / −22 / −16,
D −35 / −15 / −12, T −28 / −11 / −8.4, with crossover temperatures
343.86 K, 243.24 K and 198.77 K. Those figures are quotations, not
measurements of this crate.
