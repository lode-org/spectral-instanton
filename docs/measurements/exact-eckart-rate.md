# Exact Eckart normalization audit

Status: open test oracle. The implementation is based on
`aeaf0aaaf49a27522b2652676fe6097876926322`. The preserved six-temperature
stable-shooting record below predates that base update; the 50--5 K rerun from
the new base, including the chirped cold solver, is in
`cold-eckart-rate.md`.

## Protocol

The opacity is 12 and the crossover temperature is 300 K. Each method was run
six times in one process, serially, with
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1`.
The command was:

```text
si-quantum-eckart --samples 6 --temperatures 150,100,50,20,10,5 \
  --opacity 12 --crossover 300 \
  --summary-csv docs/measurements/exact-eckart-summary.csv \
  --samples-csv docs/measurements/exact-eckart-samples.csv
```

The exact column evaluates the analytic continuum transmission and its
Boltzmann integral. Its reported bar combines the nested-grid change, the
bounded omitted tail, and summation roundoff. The value now drops the first
term of the midpoint error, which moves the numbers below by at most a third of
their bar. From the crossover temperature on the command prints the exact
columns alone. Shooting uses the same atomic
units, mass, barrier, width, beta, and HVP-only surface. Times are medians and
IQRs. Force and HVP counts are deterministic per sample.

## Common quantity

Both columns now report the same classical-TST-normalized one-dimensional
scattering rate, with \(\hbar=1\):

\[
kQ_r={1\over2\pi}\int_0^\infty e^{-\beta E}P(E)\,dE,\qquad
k_{\rm TST}^{\rm cl}Q_r={e^{-\beta V^\ddagger}\over2\pi\beta},
\]

\[
\ln\kappa=\beta V^\ddagger+
\ln\int_0^\infty e^{-u}P(u/\beta)\,du .
\]

The opacity is
\(\alpha=2\pi V^\ddagger/\omega_b=12\), with
\(\omega_b=\sqrt{2V^\ddagger/(ma^2)}\). The constructor derives \(a\) from
the same \(m\), \(V^\ddagger\), and 300 K crossover beta passed to shooting.

## Root cause

The held table compared the exact scattering expression with the molecular
formula

\[
\ln\kappa_{\rm QTST}=\ln D_\parallel+\tfrac12\ln(2\pi B)-S.
\]

Two conversions were missing:

1. Dividing by the one-dimensional reactant translational partition removes
   the longitudinal primed determinant, contributing
   \(-\ln D_\parallel\).
2. Conversion from the molecular path-norm zero mode to the canonical
   scattering energy saddle contributes
   \(-\tfrac12\ln(b-1)\), where \(b=\beta/\beta_c\).

The converted result is

\[
\ln\kappa_{\rm SCI}=\ln\kappa_{\rm QTST}
-\ln D_\parallel-\tfrac12\ln(b-1)
=\ln\!\left(2\sqrt{\pi\alpha/b}\right)
+{\alpha(b-1)^2\over b}.
\]

The new unit test evaluates a nontrivial \(b=3\) case and requires the
converted shooting result to match this analytic expression within the
orbit-derived bar.

## Corrected results

| T (K) | exact ln κ ± bar | shooting ln κ ± bar | shooting − exact | \(|\Delta\ln\kappa|/|\ln\kappa|\) | exact wall, IQR (s) | shooting wall, IQR (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 150 | 8.3647542561 ± 5.24e-8 | 8.1613919181 ± 1.00e-7 | -0.2033623380 | 2.431e-2 | 0.001053, 0.000016 | 0.010063, 0.000112 |
| 100 | 18.1604608489 ± 7.92e-8 | 17.9586593012 ± 1.00e-7 | -0.2018015477 | 1.111e-2 | 0.001904, 0.000003 | 0.048145, 0.000085 |
| 50 | 51.7720229545 ± 2.70e-8 | 51.6120857138 ± 1.00e-7 | -0.1599372407 | 3.089e-3 | 0.007074, 0.000081 | 0.199876, 0.000134 |
| 20 | 157.9298956282 ± 6.81e-8 | 157.9539403478 ± 1.00e-7 | 0.0240447197 | 1.522e-4 | 0.007684, 0.000062 | 10.804430, 0.080043 |
| 10 | 336.9500994961 ± 9.07e-8 | 337.2073667575 ± 1.00e-7 | 0.2572672615 | 7.635e-4 | 0.008406, 0.000043 | 10.708274, 0.006026 |
| 5 | 696.1184497469 ± 2.61e-8 | 696.6607931673 ± 1.00e-7 | 0.5423434204 | 7.791e-4 | 0.016756, 0.000106 | 82.784537, 0.227998 |

Shooting used 256, 512, 1,024, 2,048, 4,096, and 8,192 final prefactor nodes
in descending temperature order. The exact quadrature used 8,192 through
131,072 panels; it made no force or HVP calls and formed no Hessian.

| T (K) | forces | HVPs | QTST ln κ | \(-\ln D_\parallel\) | energy-saddle conversion |
|---:|---:|---:|---:|---:|---:|
| 150 | 1,818 | 1,350 | 8.1613923192 | -0.0000004011 | 0.0000000000 |
| 100 | 3,298 | 2,567 | 17.9586593058 | 0.3465735857 | -0.3465735903 |
| 50 | 7,835 | 4,874 | 51.6120856733 | 0.8047189967 | -0.8047189562 |
| 20 | 28,647 | 12,111 | 157.9539401756 | 1.3195288370 | -1.3195286648 |
| 10 | 23,261 | 18,570 | 337.2073605187 | 1.6836541538 | -1.6836479150 |
| 5 | 47,806 | 37,003 | 696.6607791777 | 2.0387827115 | -2.0387687220 |

The corrected McKane--Tarlie decomposition changes only the intermediate
`qtst_ln_kappa`, `shooting_log_det`, and `longitudinal_conversion` columns.
Their determinant terms cancel in the final scattering conversion, so the
stored `shooting_ln_kappa` column is bit-for-bit unchanged.

## Remaining semiclassical error

The 6.1--20.8 log-unit discrepancy is gone. The near-crossover 150 and 100 K
errors are the expected nonuniformity of leading canonical instanton theory.
The relative log error falls by more than a factor of 30 by 20 K.

The absolute log difference does not tend to zero at fixed opacity in the
5--20 K endpoint regime. This is now an identified physical asymptotic factor,
not an unknown normalization: exact Eckart transmission has \(P(E)\propto E\)
as \(E\to0\), giving \(\kappa_{\rm exact}\propto e^{\beta V}/\beta\), whereas
the interior steepest-descent instanton gives
\(\kappa_{\rm SCI}\propto e^{\beta V}/\sqrt{\beta}\). A uniform endpoint
correction is needed to remove the remaining factor proportional to
\(\sqrt{\beta}\). The exact implementation remains the oracle for that future
correction and for a matrix-free flux-correlation implementation.

## CSV records

- `exact-eckart-summary.csv` SHA-256:
  `c4ed7d7d437a351bb20dbb7a8e27c95f0861cc7433fca380c7877eb59916c5af`
- `exact-eckart-samples.csv` SHA-256:
  `8a6f94df6f779543283c739007200f114dadd71e0e4e8d26ddf6c01e003e292a`
