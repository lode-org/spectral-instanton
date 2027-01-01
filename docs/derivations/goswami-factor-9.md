# Dunham–Kemble uniform flux factor \(G(\beta)\)

This note derives the correction factor implemented in
`crates/spectral-instanton/src/goswami_factor.rs` (`dunham_family`,
`DunhamFamily::factor`) and records how it scores. The driver is
`si-goswami-factor`. Units are \(\hbar=1\), and coordinates are mass-weighted.
\(E\) is measured from the saddle energy \(V^\ddagger\).

## What earlier rounds ruled out

Earlier goswami-factor rounds tried several constructions:

- a complex-continued second-order period;
- a Forman–Bleistein uniform kit, which was reverted;
- several cumulant and Borel–Padé resummations of the steepest-descent series.

Two lessons came out of them. First, a resummation of the steepest-descent
series alone cannot fix the crossover region, because the series is singular
at \(\beta_c\). Second, complex continuation of orbit data is fragile on
molecular surfaces. This round avoids both. It uses only real Euclidean
orbits, and it replaces the steepest-descent step by the full energy integral
that the instanton approximates.

## The flux integral

The thermal flux factor is
\[
\kappa(\beta)=\beta\int e^{-\beta E}\,N(E)\,dE .
\]
The quadratic-in-\(\hbar\) uniform transmission is
\[
N(E)=\frac{1}{1+\exp[W_0(E)+W_2(E)]} .
\]
\(W_0(E)=\oint p\,ds\) is the barrier-penetration action. \(W_2\) is the
second quantum period. With \(W_2=0\), this is Kemble's formula (Kemble 1935).
For a parabolic barrier, \(W_0\) alone is exact. The \(W_2\) term is Dunham's
second-order correction (Dunham 1932). Its use on a barrier follows Miller
(1975) and the exact-WKB connection formulas (Voros 1983; Kawai and Takei
2005). In that picture the uniform transmission is \(1/(1+e^{\Theta})\), with
\(\Theta\) the all-orders Voros period for the pair of turning points. The
formula keeps the period through second order.

## The second period on real Euclidean orbits

The second term of the formal WKB period is
\[
W_2(E)=\frac{1}{24}\frac{d}{dE}\oint\frac{V''(s)}{|p(s)|}\,ds
\]
(Bender and Orszag 1978, ch. 10). Here the contour encircles the two turning
points of the classically forbidden segment.

On the real Euclidean orbit of energy \(E\) we have \(d\tau=ds/|p|\). So
\[
W_2=\frac{1}{24}\frac{dH}{dE},\qquad H(E)=\oint V_{ss}\,d\tau ,
\]
and the integral runs over one period \(\beta(E)\) of the orbit. An
integration by parts gives \(H=dF/dE\), with \(F=\oint V_s^2\,d\tau\), so
\(W_2=F''/24\). Both forms are computed; they agree to the quadrature
estimate.

The two moments are regular at the turning points. They are plain
quadratures along the cold solver's chirp-phase grid:
\[
\oint=2\int_0^\pi\frac{d\varphi}{r},\qquad r=\frac{\omega}{g}.
\]
This is the reason to work on the Euclidean side. The \(1/|p|\) singularity
of the Minkowski form is absorbed into \(d\tau\).

In several dimensions, \(s\) is arclength along the orbit \(q(\tau)\). The
second derivative of the potential along that curve is
\[
V_{ss}=\hat t^{\mathsf T}\mathbf H\,\hat t+\nabla V\cdot
\frac{\ddot q-(\ddot q\cdot\hat t)\,\hat t}{|\dot q|^2},
\qquad \hat t=\dot q/|\dot q|.
\]
The second term is the curvature of the path. Each node therefore costs one
Hessian–vector product and one gradient. This is the longitudinal sector
only. The transverse fluctuations enter the instanton prefactor, and they
cancel in \(G\) (see below). Their own \(\hbar^2\) corrections are not
included.

### Checks

- **Parabolic barrier.** \(H=-2\pi\omega\) is constant, so \(W_2=0\).
- **Symmetric Eckart.** \(W_2=-\pi^2/(4\alpha)\) at every energy. This is the
  \(\hbar^2\) term of the exact Eckart transmission.
  `eckart_second_period_is_constant_and_the_flux_beats_kemble` reproduces it
  to \(10^{-4}\) on a 12-interval family. The 24-interval driver family
  reproduces it to about \(10^{-5}\).
- **Gaussian barrier \(V=e^{-x^2}\).** At the top, \(W_2=-3\pi\omega/32\).
  This is the barrier-top \(\hbar^2\) shift of Upadhyayula and Pollak
  (2024). It is checked in
  `gaussian_top_period_is_the_upadhyayula_pollak_shift`.

## The factor

Let \(I\) be the energy integral above and \(I_{\rm SD}\) its own
steepest-descent value. The stationarity condition \(\beta=-W_0'(E^*)\)
picks out the instanton orbit. Then
\[
I_{\rm SD}=\sqrt{\frac{2\pi}{W_0''(E^*)}}\;e^{-\beta E^*-W_0(E^*)},
\qquad W_0''=-\frac{d\beta}{dE}=-\frac{\beta}{E_\lambda},
\]
with \(\lambda=\ln\beta\) and \(E_\lambda=dE/d\lambda\). The factor and the
corrected rate are
\[
G=\frac{I}{I_{\rm SD}},\qquad
\ln\kappa_{\rm DK}=\ln\kappa_{\rm inst}+\ln G .
\]

\(I_{\rm SD}\) is the one-dimensional instanton along the orbit. So the
transverse partition, the reactant partition and the instanton normalisation
all cancel. \(G\) depends only on longitudinal data along the family.

The Eckart driver checks this cancellation. It compares
\(\ln\kappa_{\rm inst}+\ln G\), using the repo's cold instanton, with the
direct flux integral. The two agree to \(5\times10^{-5}\) or better.

Above crossover (\(\beta<\beta_c\)) there is no stationary orbit. There the
flux integral itself is the result, \(\ln\kappa_{\rm DK}=\ln(\beta I)\).

## The orbit family

The family is built as follows:

- **Nodes.** One cold orbit sits at each Chebyshev–Lobatto node in
  \(\lambda=\ln\beta\) on \([\ln\beta_c,\ln\beta_{\max}]\). The node at
  \(\beta_c\) is analytic: \(E=0\), \(W_0=0\), \(H=\beta_c\lambda_{\min}\).
- **Energy.** Each solved node gives \(E=(S-b_{\rm int})/\beta\) from the
  cold solver's action \(S\) and its internal \(\beta\)-integral.
- **Action.** \(W_0\) is not read off each orbit. It is integrated from the
  energy curve, \(W_0=-\int e^\lambda E_\lambda\,d\lambda\). This way the
  uniform integral and its steepest-descent value read one consistent action.
  The driver reports the gap to the orbit's own \(\oint\dot q^2\,d\tau\) as
  `w0_consistency`. It is below \(6\times10^{-5}\) on every system.
- **Refusals.** The family refuses non-monotone energy curves. It also
  refuses nodes that do not tunnel, that is, \(E\ge0\), \(b_{\rm int}\le0\)
  or \(F\le0\).
- **Near-crossover window.** Next to \(\beta_c\) the cold solver starts from
  the amplitude that the quartic expansion at the saddle predicts, and it
  refuses an orbit that it cannot tell from the saddle. Index refusals in the
  window next to \(\beta_c\) are skipped and listed in `skipped`. Any refusal
  elsewhere is an error.
- **Above the barrier.** \(W_0\) is continued by its cubic Taylor polynomial
  at the top, using \(b_1=b/E_\lambda\) and
  \(b_2=b(E_\lambda-E_{\lambda\lambda})/E_\lambda^3\). \(W_2\) is continued
  linearly. The continuation stops where the period model reaches
  \(\beta_c/2\), and \(N=1\) beyond that.

### Bars

The bars are estimates, not enclosures. Each is a sum of:

- the change when every other node is dropped;
- the change on half as many orbit-quadrature nodes;
- the change on half as many energy panels;
- a convexity tail for energies below the family's deepest orbit, which a
  known energy floor can cap;
- the change between first- and third-order continuations above the barrier.

None of them estimates the truncation of the \(\hbar\) series. That is the
dominant error deep below crossover; see the scores.

## Fourth order: a negative result

The next period follows from the same expansion as \(W_2\). In the basis
\(G_1=\oint V_{ss}^2\,d\tau\), \(G_2=\oint V_{ssss}\,d\tau\) it is
\[
W_4=-\frac{7}{5760}\,\partial_E^3 G_1+\frac{1}{1152}\,\partial_E^2 G_2 .
\]

It was evaluated pointwise on the Eckart barrier. For \(\alpha=12\) at
\(E/V^\ddagger=0.5\), adding \(W_4\) shrinks the gap to the exact
transmission from \(2.3\times10^{-3}\) to \(-9.5\times10^{-5}\). Near the
threshold, however, \(W_4=-0.64\) at \(E=0.02\) for \(\alpha=12\), and
\(-5.1\) for \(\alpha=6\). The series is asymptotic, and its terms grow
where the barrier is thick.

The thermal integral at low temperature is dominated by exactly those
energies. So \(W_4\) is not used, and the uniform formula stops at
\(W_2\).

## The first-order comparator \(\Gamma_1\)

The fair competitor to \(G\) is the instanton with its own first correction
in \(\hbar\). Expanding \(\ln I\) about \(E^*\), with
\(N\approx e^{-W_0-W_2}\), gives
\[
\ln I=\ln I_{\rm SD}+\Gamma_1+O(\hbar^2),\qquad
\Gamma_1=-W_2(E^*)+C_1 ,
\]
\[
C_1=-\frac{f_4}{8f_2^2}+\frac{5f_3^2}{24f_2^3},\qquad f_n=W_0^{(n)}(E^*).
\]
The derivatives are \(f_2=-b'\), \(f_3=-b''\) and \(f_4=-b'''\), where
\(b(E)\) is the period and primes are \(d/dE\):
\[
b'=\frac{b}{E_\lambda},\qquad
b''=\frac{b\,(E_\lambda-E_{\lambda\lambda})}{E_\lambda^3},\qquad
b'''=\frac{b\,[E_\lambda-E_{\lambda\lambda\lambda}
-3(E_\lambda-E_{\lambda\lambda})E_{\lambda\lambda}/E_\lambda]}{E_\lambda^4}.
\]
These come from up to three Chebyshev derivatives of the same family. On
Eckart, \(W_0\propto\sqrt{V_0}-\sqrt{V_0+E}\) makes \(C_1\) vanish. The
family gives \(|C_1|\lesssim4\times10^{-4}\), and \(\Gamma_1=\pi^2/(4\alpha)\)
to \(10^{-4}\).

The driver scores two forms on every row: the linear form
\(\ln\kappa_{\rm inst}+\ln(1+\Gamma_1)\) and the cumulant form
\(\ln\kappa_{\rm inst}+\Gamma_1\). The repo's `semiclassical_eckart_rate`
with `eckart_penetration` is the cumulant form with an extra
\(-\tfrac12\ln(\rho-1)\). That is not a fair comparator away from
\(\rho=2\), so it was dropped from the scoreboard.

Deep below crossover, \(\ln G\to\Gamma_1\). The family shows this: on
Eckart \(\alpha=6\) at \(\rho=6\), \(\ln G=0.427\) against
\(\Gamma_1=0.411\). So far from \(\beta_c\), \(G\) is the cumulant form plus
small Kemble and tail effects.

## Scores

\(\rho=\beta/\beta_c\). Errors are in \(\ln\kappa\), as a percentage of the
exact \(\kappa\). "inst" is the repo's cold instanton on Eckart. On the
Gaussian it is the family's own \(I_{\rm SD}\). The instanton is refused for
\(\rho\le1\).

The Eckart exact rates are `exact_eckart_rate`. The Gaussian referee is the
thermal integral of a DOP853 transmission at rtol \(10^{-12}\) on 64
Gauss–Legendre panels; its quadrature changes are about \(10^{-14}\).

**Eckart, \(\alpha=6\).** DK wins 5 rows and loses 3.

| \(\rho\) | DK | inst | linear \(\Gamma_1\) | cumulant \(\Gamma_1\) | Kemble |
|---|---|---|---|---|---|
| 0.8 | **−0.37** | — | — | — | −23.0 |
| 1 | **−0.37** | — | — | — | −26.2 |
| 1.2 | **−0.30** | +16.0 | +63.7 | +75.0 | −28.6 |
| 4/3 | **−0.21** | −3.4 | +36.3 | +45.7 | −29.8 |
| 1.5 | **−0.034** | −16.4 | +18.0 | +26.1 | −30.9 |
| 2 | +0.91 | −29.1 | **+0.021** | +6.9 | −32.1 |
| 3 | +4.36 | −30.6 | **−2.04** | +4.73 | −30.7 |
| 6 | +19.7 | −21.9 | **+10.3** | +17.9 | −20.6 |

**Eckart, \(\alpha=12\).** DK wins 6 rows, ties 1 and loses 1.

| \(\rho\) | DK | inst | linear \(\Gamma_1\) | cumulant \(\Gamma_1\) | Kemble |
|---|---|---|---|---|---|
| 0.8 | **−0.060** | — | — | — | −13.4 |
| 1 | **−0.071** | — | — | — | −15.5 |
| 1.2 | **−0.078** | +12.4 | +35.5 | +38.0 | −17.0 |
| 4/3 | **−0.079** | −5.0 | +14.5 | +16.6 | −17.7 |
| 1.5 | **−0.078** | −13.8 | +3.97 | +5.93 | −18.2 |
| 2 | **−0.033** | −18.4 | −1.62 | +0.23 | −18.6 |
| 3 | +0.377 | −18.3 | −1.47 | +0.383 | −18.3 |
| 6 | +4.46 | −14.8 | **+2.74** | +4.67 | −15.0 |

**Gaussian, \(\alpha=6\).** DK wins 5 rows and loses 2.

| \(\rho\) | DK | inst | linear \(\Gamma_1\) | cumulant \(\Gamma_1\) | Kemble |
|---|---|---|---|---|---|
| 0.8 | **−1.27** | — | — | — | −23.3 |
| 1 | **−1.05** | — | — | — | −27.9 |
| 1.2 | **−0.075** | +8.85 | +48.1 | +56.1 | −31.8 |
| 4/3 | **+1.13** | −11.1 | +24.6 | +32.7 | −33.8 |
| 1.5 | **+3.31** | −23.8 | +10.5 | +19.5 | −35.9 |
| 2 | +14.2 | −36.0 | **+2.21** | +16.2 | −38.9 |
| 3 | +50.0 | −37.6 | **+17.5** | +51.0 | −37.3 |

**Gaussian, \(\alpha=12\).** DK wins 6 rows and loses 1.

| \(\rho\) | DK | inst | linear \(\Gamma_1\) | cumulant \(\Gamma_1\) | Kemble |
|---|---|---|---|---|---|
| 0.8 | **−0.108** | — | — | — | −11.8 |
| 1 | **−0.206** | — | — | — | −14.6 |
| 1.2 | **−0.363** | +7.9 | +27.3 | +29.2 | −17.3 |
| 4/3 | **−0.466** | −9.3 | +8.9 | +10.9 | −19.1 |
| 1.5 | **−0.502** | −17.8 | +0.65 | +2.90 | −21.3 |
| 2 | **+0.958** | −24.9 | −2.57 | +1.13 | −26.0 |
| 3 | +11.7 | −27.4 | **+4.70** | +13.0 | −28.4 |

Across the 30 one-dimensional rows, DK wins 22, ties 1 and loses 7. The tie
is Eckart \(\alpha=12\), \(\rho=3\), where DK and the cumulant form differ by
less than the DK bar.

- **Crossover window** (\(0.8\le\rho\le1.5\), 20 rows). DK wins every row,
  with errors of 0.03–3.3%. The instanton has 3–24% errors, or refuses, and
  both \(\Gamma_1\) forms are worse than the bare instanton. This is the
  window the factor was built for.
- **Deep tunnelling.** At \(\alpha=6\), DK loses every row with
  \(\rho\ge2\). At \(\alpha=12\), it loses Eckart \(\rho=6\) and Gaussian
  \(\rho=3\). In each of these rows, DK loses to the linear \(\Gamma_1\) form.
  DK tends to the cumulant form there and overshoots, because the next
  \(\hbar\) order (see the \(W_4\) result) is missing.

The linear form's win at Eckart \(\alpha=6\), \(\rho=2\) (0.021%) is partly
coincidental. Its neighbours at \(\rho=1.5\) and \(\rho=3\) are 18% and
−2.0%. Still, it is a real loss for DK.

The bars (`factor_bar`) are \(10^{-5}\)–\(10^{-2}\). Deep rows have errors
far larger than their bars. The bars measure only numerical changes, not the
missing \(\hbar\) orders.

## Real systems

Neither system has an exact referee. The given referees are instanton-level,
and the base rate reproduces them. So \(G\) is a prediction here, not a
validated correction; it cannot be identified against these numbers.

**Coupled-well proton.** The base `cold_ln_kappa` matches the referees to
about \(10^{-7}\).

| T (K) | \(\rho\) | \(\ln G\) | bar |
|---|---|---|---|
| 150 | 3.13 | +0.0279 | 0.012 |
| 100 | 4.69 | +1.39 | 2.96 (unreliable) |
| 50 | 9.38 | refused | — |

The family has to stop at \(1.3\,\beta(100\,{\rm K})\). By \(\rho\approx4\),
the orbit energy saturates at the well bottom, \(E\to-V^\ddagger\). The
thermal integral then runs into energies far below the reactant zero-point
energy, where the energy-integral picture of a single barrier crossing does
not hold. The proton is outside the method's domain below about 150 K.

**H + CH4 (CBE).** The base is `spectral_kappa`, \(\ln\kappa=2.273406076\)
at 300 K against the referee 2.273406079.

| T (K) | \(\rho\) | \(\ln G\) | bar |
|---|---|---|---|
| 300 | 1.136 | −0.296 | \(1.6\times10^{-3}\) |
| 250 | 1.363 | −0.0036 | \(5.7\times10^{-4}\) |
| 200 | 1.704 | +0.130 | \(1.9\times10^{-3}\) |

When this table was made, the family skipped two nodes within 2% of
\(\beta_c\). The top value is
\(W_2=-0.233\). The 300 K row lies in the crossover window, where the
one-dimensional tests favour DK strongly. Its \(-0.30\) is the same sign and
size as the Eckart and Gaussian \(\ln G\) at \(\rho=1.2\).

## What is new against round 2

On symmetric Eckart, this factor reduces to the same constant \(W_2\) as the
round-2 construction. The differences are:

- no complex continuation;
- a real cold-orbit family on any `Pes`;
- the path-curvature term for several dimensions;
- an action read consistently from the energy curve;
- a family-based \(\Gamma_1\) comparator.

## References

- J. L. Dunham, Phys. Rev. 41, 713 (1932).
- E. C. Kemble, Phys. Rev. 48, 549 (1935).
- W. H. Miller, J. Chem. Phys. 62, 1899 (1975).
- W. H. Miller, S. D. Schwartz and J. W. Tromp, J. Chem. Phys. 79, 4889
  (1983).
- A. Voros, Ann. Inst. Henri Poincaré A 39, 211 (1983).
- T. Kawai and Y. Takei, Algebraic Analysis of Singular Perturbation Theory,
  AMS (2005).
- C. M. Bender and S. A. Orszag, Advanced Mathematical Methods for Scientists
  and Engineers, McGraw-Hill (1978).
- S. Upadhyayula and E. Pollak, J. Phys. Chem. Lett. (2024).
- J. O. Richardson, Int. Rev. Phys. Chem. 37, 171 (2018).
- Dušek, Lawrence and Richardson (2026).
