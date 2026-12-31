# Golden-rule scoreboard

Instanton rates from `golden_rule_rate` against referees that do not call
the Rust solver. The spin-boson stationary phase, the Marcus limit and the
Whittaker continuum are `crates/spectral-instanton/tests/golden_rule_referee.py`.
The same stationary phase is also evaluated inside the unit tests, and the
two transcriptions agree to the last digit stored below. Every instanton
number below is the twelve-mode cosine sample recorded for that row. The
solver now returns the cubic extrapolation of the \(n\) and \(n+2\) rates
when the step is resolved, with a mode term that bounds the step noise can
hide. The digits in this table are the earlier \(n+2\) samples.

The model for the harmonic rows is one undamped mode,
\(V_0=\tfrac12 m\omega^2(x+\xi)^2\),
\(V_1=\tfrac12 m\omega^2(x-\xi)^2-\varepsilon\),
with \(m=\omega=\xi=1\), \(\Delta=0.05\) and \(\hbar=1\) except the last row.
The reorganization energy is \(\lambda=2\). The exact column is the
stationary-phase reduction, Eq. (62) of Richardson, Bauer and Thoss,
J. Chem. Phys. **143**, 134115 (2015), doi:10.1063/1.4932361, which that
paper shows is identical to the instanton. It is not a smoothed line
spectrum.

| Case | Instanton | Bar | Stationary phase | \(\lvert\Delta k\rvert/k\) |
|---|---:|---:|---:|---:|
| \(\beta=2\), \(\varepsilon=0\) | 1.906253722642998e-3 | 2.360e-9 | 1.906255870669721e-3 | 1.13e-6 |
| \(\beta=4\), \(\varepsilon=0\) | 1.839780114370263e-3 | 9.772e-9 | 1.839789290800964e-3 | 4.99e-6 |
| \(\beta=8\), \(\varepsilon=0\) | 3.366561054840385e-3 | 1.148e-7 | 3.366451306993246e-3 | 3.26e-5 |
| \(\beta=4\), \(\varepsilon=0.5\) (normal bias) | 3.475180411540256e-3 | 2.633e-8 | 3.475205228918481e-3 | 7.14e-6 |
| \(\beta=4\), \(\varepsilon=4\) (inverted, \(\tau_1<0\)) | 1.466791438464712e-3 | 2.752e-8 | 1.466765330362303e-3 | 1.78e-5 |
| \(\beta=4\), \(\hbar=0.7\) | 1.856991102551101e-3 | 6.280e-9 | 1.856996970449152e-3 | 3.16e-6 |

Each gap is inside the instanton bar. The inverted row has reactant time
4.679415 against the closed form 4.679380, and hop \(-2.000024\) against
\(-2\). The chirped basis at \(\sigma=3\), on the \(\beta=4\), \(\varepsilon=0\)
row, gives 1.839779587425034e-3 with bar 1.032e-8. It differs from the cosine
result by 5.27e-10, inside the sum of the two bars.

## Marcus limit

The classical limit is
\[
k_{\mathrm{cl}}=\frac{\Delta^2}{\hbar}\sqrt{\frac{\pi\beta}{\lambda}}
\exp\bigl(-\beta(\lambda-\varepsilon)^2/(4\lambda)\bigr),
\]
Eq. (42) of Richardson, J. Chem. Phys. **143**, 134116 (2015),
doi:10.1063/1.4932362. These rows request ten modes and report the computed
twelve-mode sample. The instanton still matches
the stationary phase inside its bar. The remaining gap is the approach of
that common value to Marcus theory.

| \(\beta\) | Instanton | Bar | Marcus | Relative gap |
|---:|---:|---:|---:|---:|
| 0.2 | 1.269063749241839e-3 | 7.791e-11 | 1.267901445089934e-3 | 9.16e-4 |
| 0.05 | 6.833619156148427e-4 | 3.410e-11 | 6.833254362730803e-4 | 5.34e-5 |

## Smoothed stick spectrum

A single undamped mode has a line spectrum. Smoothing the Franck–Condon
progression at \(\beta=4\), \(\Delta=0.05\), Huang–Rhys factor 2, with a
Gaussian of width \(\sigma\), gives

| \(\sigma\) | Smoothed density |
|---:|---:|
| 0.15 | 5.653889920447460e-3 |
| 0.25 | 3.394609462872709e-3 |
| 0.40 | 2.306495127991930e-3 |

The spread of those three densities is 3.347e-3, larger than the stationary
phase itself. The \(\sigma=0.25\) density differs from the instanton by 45.8%
of the density. That is the semiclassical replacement of a stick spectrum by
its stationary-phase approximation, and it is not part of the numerical bar.
A Colbert–Miller DVR of the same harmonic pair reproduces the \(\sigma=0.25\)
density to \(4.2\times10^{-16}\), so the density is not a discretisation
artefact. The instanton is required to match the stationary phase, not this
density.

## Predissociation

The anharmonic pair is Eqs. (23)–(24) of Richardson and Thoss,
J. Chem. Phys. **141**, 074106 (2014), doi:10.1063/1.4892865, which are
Eqs. (36a)–(36b) of doi:10.1063/1.5137823:
\(V_0=\tfrac12 x^2\), \(V_1=2\mathrm{e}^{-0.4(x-5)}-\varepsilon\),
\(\beta=3\), \(\Delta=0.01\), \(\hbar=1\). The reorganization energy is
\(2\mathrm{e}^{2}\approx14.78\), so \(\varepsilon=0\) is normal and
\(\varepsilon=20\) is inverted.

The referee integrates the Appendix B energy-normalised continuum of
arXiv:1406.3144 against the harmonic reactant functions. Its bar is the
change from 10 states and 900 points to 8 states and 500 points, plus the
last state's contribution. At \(\varepsilon=0\) it also adds the difference
from an independent Colbert–Miller DVR on \([-40,40]\) with 900 points and
smoothing width 0.08. The \(\varepsilon=20\) box DVR does not converge with
the box and is not used. The instanton requests ten cosine modes and reports
the computed twelve-mode sample, from a classical slope seed. The library
does not special-case this potential.

| \(\varepsilon\) | Instanton | Bar | Whittaker | Referee bar | \(\lvert\Delta k\rvert/k\) | Inside the summed bars |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 5.454204523042916e-10 | 1.099e-14 | 5.453484136882096e-10 | 3.188e-12 | 1.32e-4 | yes |
| 20 | 2.462377721341208e-5 | 1.423e-10 | 2.462608563393732e-5 | 3.020e-16 | 9.37e-5 | no |

At \(\varepsilon=0\) the gap is smaller than the referee bar, so the
semiclassical error is not resolved. At \(\varepsilon=20\) the gap exceeds
the summed numerical bars and the relative semiclassical error is
\(9.37\times10^{-5}\). The regression gate on that relative error is
\(10^{-3}\). Reactant times are 1.06038 and 3.18183, and the hops are
2.98977 and \(-0.79573\).

## Published numbers that this run does not contain

These are locators, not acceptance thresholds.

- Debye bath, 12 modes, \(T=300\,\mathrm{K}\), \(\lambda=40\,\mathrm{kcal/mol}\),
  \(\omega_c=500\,\mathrm{cm}^{-1}\), bias \(10\,\mathrm{kcal/mol}\): the
  semiclassical rate is \(36.3\,k_{\mathrm{cl}}\) and the quantum golden-rule
  integral is \(36.6\,k_{\mathrm{cl}}\). Richardson, J. Chem. Phys. **143**,
  134116 (2015), doi:10.1063/1.4932362, Sec. VI after Eq. (42), and Table 1,
  row \(\infty\). The command `spectral-instanton golden-rule` reproduces both
  numbers with its shipped example.
- Predissociation scan: maximum relative error 0.1% between the instanton and
  the exact golden-rule rate. Heller and Richardson, J. Chem. Phys. **152**,
  034106 (2020), doi:10.1063/1.5137823, Sec. V.2, Fig. 7. Fig. 8 of that
  paper is a photodissociation cross section, not this rate.
