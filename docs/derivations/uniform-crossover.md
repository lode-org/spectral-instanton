# Uniform rate through the crossover

This note derives the opt-in rate in
`crates/spectral-instanton/src/uniform_crossover.rs`. The driver is
`si-uniform-crossover`. The last section carries the formula to surfaces of any
dimension, where the `rate` command uses it. The one-dimensional code does not replace `cold_ln_kappa`,
`semiclassical_eckart_rate`, or the Dunham–Kemble factor in
`goswami_factor.rs`. Those stay on their own domains. The one-dimensional
parabolic integral `uniform_kappa` in `generic-pes-rate` is a different
object and is not spliced in here.

## What breaks at \(T_c\)

The instanton exists for \(\beta>\beta_c=2\pi/\omega_b\). Its Gaussian
fluctuation prefactor uses a positive eigenvalue for every Matsubara mode.
At \(\beta_c\) the softest spring \((2\pi/\beta)^2\) cancels the barrier
curvature, the eigenvalue is zero, and
`Series::from_jet` returns `Refusal::Curvature`. The parabolic-barrier
transmission \(\kappa_{\mathrm{pb}}=(\beta\omega_b/2)/\sin(\beta\omega_b/2)\)
has a pole at the same point, and again at every \(\beta=n\beta_c\).

## The connection

Lawrence, J. Chem. Phys. **161**, 184115 (2024), Eq. (51)
([10.1063/5.0237368](https://doi.org/10.1063/5.0237368)) is one expression on
both sides of \(T_c\). In the normalization used by
`semiclassical_eckart_rate`, where classical TST is \(\kappa\to 1\) and
\(\hbar=1\),

\[
\begin{aligned}
\kappa &\sim \kappa_{\mathrm{pb}}
+\sum_{n=1}^{\infty}(-1)^{n+1}\operatorname{sgn}(\beta-n\beta_c)
\frac{\kappa_{n}\,e^{-\Delta S_n}}{\sqrt{4\pi\Delta S_n}}\\
&\quad+\sum_{n=1}^{\infty}(-1)^{n+1}\kappa_{n}\,
\frac12\operatorname{erfc}\!\left[
\operatorname{sgn}(n\beta_c-\beta)\sqrt{\Delta S_n}
\right].
\end{aligned}
\]

The \(n\)-orbit is the one-orbit at period \(\beta/n\):
\(S_n(\beta)=n S(\beta/n)\), \(\Delta S_n=n\Delta S_1(\beta/n)\), and
\(\kappa_n=\sqrt{n}\,\kappa_1(\beta/n)\exp[(n-1)\Delta S_1(\beta/n)]\).
For a one-dimensional barrier the transverse partition function is empty, so
\(\kappa_1=\beta e^{\Delta S}\sqrt{2\pi/W''(E)}\) with \(W'(E)=-\beta\) and
\(\Delta S=\beta(V^\ddagger-E)-W(E)\). The complementary error function is the
parabolic-cylinder connection for an endpoint coalescence. An Airy connection
would be a fold, and this formula does not cover it.

Deep below an orbit's own crossover the boundary term is exponentially small
and \(\operatorname{erfc}(-\sqrt{\Delta S_n})\to 2\), so the \(n=1\) piece
tends to \(\kappa_{\mathrm{inst}}\) (Lawrence Eq. (61)). Above that orbit's
crossover the same two pieces cancel down to the subdominant remainder in
Eq. (63). The implementation subtracts that shared \(1/(\phi\sqrt{\pi})\) tail
before multiplying by the prefactor, because each piece separately overflows
while the difference falls as \(1/n^2\) and alternates.

## The pole

At \(\beta=n\beta_c\) both \(\kappa_{\mathrm{pb}}\) and the boundary term
diverge. Lawrence Eqs. (56)–(60) expand them. In one dimension there is no
transverse partition function, so its temperature derivative drops out and
the finite part of the pair is

\[
(-1)^{n+1}\frac{\beta_c}{3}\frac{S'''(\beta_c)}{S''(\beta_c)}
=(-1)^{n+1}\frac{\beta_c\, s_3}{3 s_2},
\]

with \(s_2=\mathrm{d}^2\Delta S/\mathrm{d}\beta^2=1/W''(V^\ddagger)\) and
\(s_3=W'''(V^\ddagger)/W''(V^\ddagger)^3\). The error function at zero
contributes an extra half of the collapsed instanton,
\((-1)^{n+1}\kappa_n/2\), and \(\kappa_n=\sqrt{n}\,\beta_c\sqrt{2\pi s_2}\).
The code uses this limit when \(\beta/\beta_c\) is an integer, instead of
subtracting the two divergent values. It also uses the limit when the
period solver returns the barrier, \(\Delta S=0\). For \(T/T_c=1/10\) the
reduced period is the integer 10, but \(\beta/10\) differs from \(\beta_c\)
by an ulp, so an equality on the period misses the collapsed orbit and the
zero gap was refused as an unbracketed root.

Off an integer the identity
\(\pi z/\sin(\pi z)=(-1)^n z/\delta+(-1)^n z\,g(\delta)\) with
\(\delta=z-n\) and \(g(\delta)=\pi/\sin(\pi\delta)-1/\delta\) removes the
same pole from the boundary. \(g\) is \(\pi(x-\sin x)/(x\sin x)\) for
\(x=\pi\delta\), and the Bernoulli series of \(x\csc x\) when that quotient
cancels. The boundary's finite piece is the power series of
\((n-|\delta|M)/\delta\) in the period deficit, with the constant fixed by
the Laurent limit above. The tenths grid keeps the direct sum when that
sum and this pair agree to within an ulp of the rate. A neighbourhood of
each pole, down to \(10^{-12}\), is covered by a regression test.

Above twice the crossover, \(z=\beta/\beta_c<1/2\), the nearest integer is
0. The local series about \(n=1\) is outside its radius, so agreement with
that series is not an accuracy certificate. The direct sum is still finite:
\(\kappa_{\mathrm{pb}}\) is regular and tends to 1. Its logarithm is a
different question. The parabolic departure from 1 begins at \(O(z^2)\),
while the exact Eckart correction is larger, and on this family the leading
sum at \(T/T_c=100\) is negative where the exact logarithm is positive. The
public function therefore returns `Uncontrolled` for \(T/T_c>2\). The erfc
tail of an orbit above its own crossover is unchanged; it is not published
as \(\ln\kappa\) in that window.

The on-shell gap is \(\Delta S=\beta(1-E)-W(E)\). Near \(E=V^\ddagger\) those
two terms cancel, so the error is an ulp of \(2\gamma\) and of \(\beta E\),
not an ulp of the remainder. When the subtraction is not strictly larger
than that error the code uses the identity
\(\Delta S=(c/2)(1-E)^2 Q(E)\), with
\[
Q(E)=\frac{1}{\sqrt{E}(1+\sqrt{E})^2}
+\frac{1}{\sqrt{E-A}(\sqrt{1-A}+\sqrt{E-A})^2},
\]
which is exact for \(E>A\), including above the barrier.

The period bracket starts from \((c/\beta)^2\). For an endothermic barrier
that seed falls below \(A\) once \(\beta>c/\sqrt{A}\) (about \(0.54\,T_c\)
at \(A=1/4\), \(\gamma=12\)). The bracket is then lifted to
\(A+(c/\beta)^2\) and the gap above \(A\) is doubled. A root whose period
residual is at most \(|W''|\) times one ulp of \(E\) is accepted: the energy
is resolved, and the colder asymmetric orbits are not refused.

A below-crossover weight \(\mathrm{e}^{\Delta S_n}\) overflows while
\(\ln\kappa\) is still representable. The sum is accumulated as a scaled
signed logarithm and the public function returns that logarithm. When the
running sum cancels exactly, the scale follows the next nonzero term: the
cancelled partial sum does not set the scale of the residual. On that
side \(\operatorname{erfc}(-\phi)/2\to 1\), so the logarithm of the full
instanton weight is the contribution. An overflow is a typed non-finite
refusal, not an infinity.

Above the orbit's own crossover the same overflow is not the instanton.
The two Lawrence pieces cancel down to
\[
(-1)^{n+1}\frac{\mathrm{bare}}{2}\left(
\mathrm{e}^{\phi^2}\operatorname{erfc}(\phi)-\frac{1}{\phi\sqrt{\pi}}
\right),
\]
with \(\phi=\sqrt{\Delta S_n}\). When \(\ln(\mathrm{bare})+\Delta S_n\)
exceeds \(\ln\) of the largest finite value, the code adds this tail, in
value or as \(\ln|\mathrm{bare}|+\ln|\mathrm{gap}|-\ln 2\). Substituting
the instanton logarithm there inserts a term of size \(\mathrm{e}^{\Delta S_n}\).

The product \(\mathrm{e}^{\phi^2}\operatorname{erfc}(\phi)\) is used while
both factors are finite and nonzero. Its absolute error is an ulp of the
product plus an ulp of the leading term. Past the overflow of
\(\mathrm{e}^{\phi^2}\) the continued fraction
\[
D=1+\frac{1/2}{\phi^2+\frac{1}{1+\frac{3/2}{\phi^2+\cdots}}}
\]
is evaluated with every power scaled by \(1/\phi^2\), so a finite \(\phi\)
cannot overflow an intermediate square. The correction is
\(-\mathrm{lead}\cdot\mathrm{tail}/(1+\mathrm{tail})\). The form
\(\mathrm{lead}\,(1-D)/D\) is the same expression and rounds a representable
tail to zero once the tail drops below half an ulp; that zero is a typed
non-finite refusal whenever the first asymptotic term
\(-\mathrm{lead}/(2\phi^2)\) is a nonzero finite value. A zero correction is
returned only when that term itself underflows. Successive even convergents
bound the truncation. There is no fixed switch at \(\phi=4\). The two-term
asymptotic at that point differs from libm by \(1.12\times 10^{-8}\).

## The jet

The branch is read from the static fluctuation jet at the barrier top,
\(J_2=V''\), \(J_3=V'''\), \(J_4=V''''\), stored as a `FluctuationJet`.
The soft amplitude is
\(q_0+\sqrt{2}\rho\cos(\omega\tau)+\sqrt{2}\sigma\cos(2\omega\tau)\).
The cubic drives \(\sigma\). At collapse the second-harmonic spring is
\(\lambda_2=J_2+4\omega^2=-3J_2\). Eliminating \(q_0\) and \(\sigma\) leaves

\[
A_4=\frac{J_4}{16}-\frac{5 J_3^2}{48 J_2}.
\]

The constant-shift-only quartic \(J_4/16-J_3^2/(8 J_2)\) drops the
\(J_3^2/(48 J_2)\) piece. Because \(J_2<0\), that piece lowers \(A_4\), and
the shorter formula can be positive while the full quartic is not. \(A_4\le 0\),
or a curvature that is not strictly negative, is a typed `FirstOrder` or
`Curvature` refusal. A cubic whose square overflows is a typed non-finite
refusal, not a zero opening. The opening implied by the full quartic is
\(s_2=\omega^4/(2 A_4\beta_c)\). On this Eckart family it equals
\(1/W''(V^\ddagger)\) to roundoff, which is the value that cancels the
parabolic pole. The rate uses that action opening. The jet remains the gate.

The Eckart family does not implement `Pes::taylor_jet`. The analytic
surfaces already refuse that call, and this note does not change them. The
jet here is built from the closed derivatives of
\(V=(A+B)u-Bu^2\), \(u=\xi/(1+\xi)\).

## Eckart comparison

The benchmark family is \(V^\ddagger=1\), opacity \(\gamma=12\), product
asymptote \(A=0\) or \(A=1/4\), the same barrier as
`certify/beyond_rpi_scoreboard.py` and `notes/net-saddle.md`. The reduced
action is \(W(E)=2\gamma-2\pi L(\sqrt{E}+\sqrt{E-A})\) with
\(L=\gamma/(\pi\sqrt{B})\) and \(B=2-A+2\sqrt{1-A}\). Above \(T_c\) the
Eckart \(W\) is still real for \(E>V^\ddagger\), so the benchmark uses that
Legendre transform on both sides. Lawrence Eq. (75) is the continuation
when a general surface only supplies the jet at the barrier; it is not
needed for this family.

The instanton column is \(\ln\kappa_1\) and is refused for \(T\ge T_c\).
The symmetric RPI+PC column adds `eckart_penetration`, which is
\(-\frac12\ln(b-1)+\pi^2/(4\gamma)\) and is the correction already on
develop. The asymmetric column adds the Laplace \(\Gamma_1\) of the same
scoreboard,

\[
\Gamma_1=\frac{\pi^2}{4\gamma}-\frac{W''''}{8(W'')^2}+\frac{5(W''')^2}{24(W'')^3},
\]

and is likewise refused once the steepest-descent saddle reaches the
barrier. Neither correction is extended above \(T_c\).

The exact column is a separate mpmath quadrature of the thermal
transmission, `scripts/exact_eckart_crossover.py`. The Rust driver does not
compute it.

## Any dimension, from computed orbits

`crates/spectral-instanton/src/uniform_rate.rs` evaluates Eq. (51) for a
surface that has no closed form. The `rate` command prints it. Here
\(\kappa\) is the factor on the harmonic transition-state rate, the factor of
`cold_ln_kappa`.

With \(\rho=\beta/\beta_c\) and \(\delta=\rho-1\) write the action gap and the
prefactor of the single orbit as

\[
\Delta S=\frac{A\,\delta^2}{\rho},\qquad
\ln\kappa_1-\Delta S=\frac12\ln\frac{4\pi A}{\rho}+\delta h .
\]

\(A\) and \(h\) are smooth through \(\delta=0\). The symmetric Eckart barrier
has a constant \(A\) and \(h=0\). The boundary term of the formula then becomes

\[
\operatorname{sgn}(\delta)\,
\frac{\kappa_1 e^{-\Delta S}}{\sqrt{4\pi\Delta S}}=\frac{e^{\delta h}}{\delta},
\]

so its pole is \(1/\delta\) and it cancels the pole of the parabolic barrier,
\(-1/\delta\), without a numerical limit. The remainder is
\((e^{\delta h}-1)/\delta-1-\rho\,g(\delta)\) with the \(g\) of the section on
the pole.

**Orbits.** Every orbit gives \(A\) and \(h\), and through its energy
\(\mathrm{d}\Delta S/\mathrm{d}\beta=V^\ddagger-E\) also the slope of \(\ln A\):

\[
\frac{\mathrm{d}\ln A}{\mathrm{d}\rho}
=\frac{\beta_c(V^\ddagger-E)}{\Delta S}-\frac{1+\rho}{\rho\,\delta}.
\]

Four orbits at \(\delta=0.22,0.36,0.6,1.0\) fix polynomials for \(\ln A\) and
\(h\). From \(\delta=0.22\) on, a temperature uses the orbit of its own plain
rate, and the model enters only terms that fall like \(e^{-\Delta S}\) against
it. Above the crossover there is no orbit. \(\ln A\) is continued with its slope
at \(\delta=0\), and \(h\) with its value.

Orbits closer to the crossover are not used first. Their action gap is below one, so
they see only the tip of the barrier, while the particle is spread over more
than that. On \(e^{-x^2-0.45x^4}\) with \(\gamma=12\) the \(A\) of the orbit at
\(\delta=0.09\), continued with its slope, gives a \(\ln\kappa\) that is 0.45 too
low. The four orbits give one that is 0.28 too low, and the formula without its
first correction in \(\hbar\) accounts for that. Where no set of orbits gives a rate,
one orbit from \(\delta=0.06\) on can still do so, with a larger bar. Closer in, the
bifurcating eigenvalue is too small for the index test of the solver.

A mode across the path that changes fast along the orbit is the opposite case: its
share at the crossover does not follow from orbits as far away as \(\delta=1\).
For collinear D + D\(_2\) the four orbits leave \(\ln\kappa\) open by 0.3 to 0.6
above the crossover. Where the four orbits give no rate, orbits at
\(\delta=0.06,0.12,0.22,0.36\) are therefore tried, with the same limit on what they
may leave open. Up to \(\delta=0.22\) they go before the orbit of the temperature, and
from there on after it. They meet it only there: where it came in before, \(\ln\kappa\)
of collinear H + H\(_2\) on BKMP2 would fall by 0.17 between 304 and 302 K. For
D + D\(_2\) at twice the crossover temperature they give \(0.63\pm0.53\), where exact
scattering gives 0.38. Barriers that narrow fast stay refused.

**How the orbits are found.** With \(v=\delta/(1+\delta)\) the cosines of the orbit
at \(\delta\) are \(c_k=v^{k/2}y_k(v)\), with \(v\) for \(k=0\), and \(y_k\) is smooth
through the crossover. The first orbit is solved for a given amplitude of the
unstable mode, with \(\omega^2\) unknown, because at a given temperature the path
at rest is a solution too. Each later one starts from the cubic in \(v\) through
the last two orbits and their derivatives. Newton's method then takes two or three
steps with model Hessians and the forces of the surface.

The Hessians of the surface are measured at 9 and 17 Chebyshev--Lobatto points of
the length of the finished path, and at 33 or 65 where \(\ln\kappa\) still changes by
more than \(5\times10^{-3}\). The bar of the orbit has twice the last change. On H +
CH4, H + H\(_2\), D + D\(_2\) and seven barriers of one dimension the error against
129 points was at most 0.9 of the change, and mostly far less. A few extra points
between those of one level are no replacement: on H + H\(_2\) they changed
\(\ln\kappa\) by less than \(10^{-6}\) where the error was \(1.3\times10^{-3}\).

For H + CH4 the four orbits cost 1,861 gradients, with two for a product, and
29,125 when each is solved from the saddle. The uniform rate at 300 K changes by
\(3\times10^{-4}\).

**A third derivative that jumps.** \(A\) is smooth only where the potential is.
A surface written with an odd power of \(|q|\), such as BKMP2 for H + H\(_2\),
has a jump of \(V'''\) where \(q=0\), and a symmetric orbit crosses this place at
its barrier. For \(V=1-q^2-c|q|^3\) the period changes linearly with the
amplitude and not with its square, so \(\Delta S\) goes like \(\delta^3\), and
\(\ln A\) runs away for \(\delta\to 0\). The orbits next to the crossover show this.
The four that are used first lie farther out and do not.

**A mode that is stiffer along the orbit.** Its frequency is higher away from the
saddle, so \(h<0\), and the factor \(e^{n\delta_n h}\) of the \(n\)-fold orbit,
\(\delta_n=\rho/n-1\), grows above the crossover. It grows most in the term with
\(n=2\), which should fade there. With \(h=-4.3\) at twice the crossover temperature,
that term adds 7.8 to a \(\kappa\) of 1.35. The factor stands in front of a
Gaussian integral over the depth \(u\) of the energy below the top. Left under it,
with \(s=\mathrm{d}\ln A/\mathrm{d}\rho\) at \(\delta_n\) and
\(r_n^2=n^2A(\delta_n)/\rho\), the term is

\[
I_n=\int_0^\infty
\exp\!\left[\delta_n u-\frac{u^2-2f_nu}{4r_n^2}\right]\mathrm{d}u
=\sqrt\pi\,r_n\,\operatorname{erfcx}\!\left(-r_n\delta_n-\frac{f_n}{2r_n}\right),
\qquad f_n=nh-(n-1)s ,
\]

and for \(\rho<3/2\)

\[
\kappa=I_1-1-\rho\,g(\delta)-\left[I_2-\frac1{1-\rho/2}\right].
\]

The factor now shifts the energy that counts most, where before it multiplied the
integral. The two agree to first order in \(h\), and what the formula has beyond that
is of a higher order in \(\hbar\) than the rest of it. For \(h<0\) this form stays
bounded. It lacks the first correction in \(\hbar\) too, and was between 0.17 too low
and 0.15 too high in 60 models with one such mode.

Up to \(\rho=1.22\) the formula stays where the two differ by no more than its own bar. From one to two
bars the rate goes over to the integral, whose bar also holds the change when the
modes across the path are classical (\(h/\rho\) for \(h\)) and what is left of the
distance between the two. Where no choice of orbits gives a rate, the integral is
tried last. The slope of \(\ln A\) has to pass the same limit as before there, so
barriers that narrow fast stay refused.

At the saddle the modes take the share \(-h/A\) of the barrier away, and
\(-h/(\rho A)\) once they are classical. From a share of about one on the saddle may no
longer limit the rate, and the bar failed in tests. The integral alone is therefore
refused above a share of 0.75.

**What the zero-point energy does to the path.** \(h\) is the change of the
transverse factor on a fixed orbit. A zero-point energy that changes along the path
also changes the barrier, and the orbit follows it. With
\(\tilde h=h-\mathrm{d}\ln A/\mathrm{d}\rho\), which is zero on a barrier without
modes across the path, that adds

\[
s=\frac{\tilde h^2}{4A}
\]

to \(\ln\kappa\) at every temperature below the crossover. It is of the order
\(\hbar\), like \(W_2\), and always positive. The formula lacks it. On a barrier
with \(\gamma=20\) and \(h=-4.3\) it is 0.23.

There is also a fault. In the term of the orbit that runs twice the factor
\(e^{2\delta_2h}\) grows below the crossover temperature too, as long as
\(\rho<2\). At 0.9 of that temperature, with \(\gamma=34.7\) and \(h=-10\), the
formula gave \(\ln\kappa=5.79\) where scattering gives 1.90.

A second rate has neither fault. It takes the terms \(n=1\) and \(n=2\) of the
formula as \(I_1\) and \(I_2\), and gives \(I_1\) the factor
\(\exp[s-h^2\rho/(4A)]\). Far below the crossover \(I_1\) contains
\(h^2\rho/(4A)\) by itself, so that exactly \(s\) is left.

Where a row has its own orbit and \(\tilde h<0\), the value is the one of the next
section up to \(\rho=3/2\). From \(\rho=2\) on the formula stays the value as long
as the two differ by no more than its bar without this part. From one to two bars the
value goes over to the second rate. The bar gets the distance between the two while the
formula is the value, \(s\) where the second rate is, and a mean in between. For
\(\tilde h>0\) the formula always stays, because in all models it held the exact
value. The rate of the four orbits keeps its value too, and its bar gets the same part,
which falls to zero at the crossover temperature.

An anharmonic correction of second order around the orbit contains \(s\).
`CrossoverRate::zero_point_push` is what the value has of it, and such a correction has
to take that off first. The integral over a soft bend contains it for the bend. Where a
rate is moved by that integral, the share goes from the value into the bar.

**One form on both sides of \(\rho=1.22\).** Next to the crossover the four orbits give
the rate with the factor of a stiffening mode under the integral, and farther below it
the orbit of the temperature gave the rate with the factor in front. The two forms do not
meet. On collinear H + H\(_2\) and BKMP2 \(\ln\kappa\) went from 1.158 at 278 K to
1.652 at 276 K, and of 265 barriers 35 had such a step above 0.1. Where
\(\tilde h<0\), the rate of one orbit therefore has

\[
I_n-\left[I_n-M_n\right]_{h=\mathrm{d}\ln A/\mathrm{d}\rho}
\]

in place of the term \(M_n\) of the formula for every \(n\), not only for the orbits that
run three times or more (below). The bracket is what the change of the form would do to a
barrier without modes across the path, so that such a barrier keeps its rate. \(I_1\)
contains most of \(s\) by itself. The part of the bar for \(s\) is the distance from the
second rate above, and never less than \(s\).

This form counts fully up to \(\rho=3/2\) and fades out until \(\rho=2\). In the cold the
formula goes over into the plain rate, which has the factor in front. From
\(\rho=1.22\) on the four orbits use the same form where a row has no orbit of its own.
Between the crossover and there the rate of the four orbits gets
\((\rho-1)/0.22\) times what the two differ by at 1.22. At the crossover itself nothing
changes.

**A mode that is softer than the barrier.** The formula keeps every mode across
the path harmonic twice. Its partition function at the saddle is that of a parabola,
and the path is relaxed in it without a limit. A soft bend has a potential of its own
over the width that the temperature gives it. Near a straight shape that potential is
quartic, and the volume of the rotations changes along it. Near the crossover the rate
of such a molecule was up to 1.2 too high in \(\ln\kappa\).

Two sizes measure this from the third and fourth derivatives of \(V\) at the saddle, in
mass-weighted normal coordinates. The first is the integral over the mode \(q\) with
the curvature \(\lambda\) and the other modes \(l\) relaxed:

\[
s_1=\ln\frac{\int J(q)\,e^{-\beta V(q)}\,\mathrm{d}q}
{\int e^{-\beta\lambda q^2/2}\,\mathrm{d}q},\qquad
V=\frac{\lambda q^2}{2}+\frac{V'''q^3}{6}
+\frac{q^4}{24}\Bigl(V''''-3\sum_l\frac{V_{qql}^2}{\lambda_l}\Bigr)
\]

\(J\) is the determinant of the inertia that is linear in \(q\), over its value at the
saddle.

About an axis of three or more equal positions two bends have one curvature, and their
directions are arbitrary. The program looks for axes of up to 12 positions. On a model with a threefold axis \(V''''-3\sum_l
V_{qql}^2/\lambda_l\) of one direction was 8 or \(-16\), in units of
\(\lambda^{3/2}\), depending on how the molecule was turned, because the other
direction is among the modes \(l\). So \(s_1\) of a pair is the integral over the
plane, and only the modes across it relax:

\[
V=\frac{\lambda r^2}{2}+\frac{c\,r^3\cos3\phi}{6}
+\frac{(q+p\cos4\phi)\,r^4}{24}
\]

with \(c\) only about an axis of three positions and \(p\) only about one of four. The
bend of a linear molecule has neither, and \(J=1\). The path is symmetric about the axis,
so \(t_k=0\) for both modes of a pair.

The rotation of the molecule finds a pair, and the curvatures do not: noise splits a pair,
and another mode can lie as close. The rotation takes a mode of a pair partly into the
other one and a single mode to itself or its reverse. The Hessian of the modes that lie
within 20 % of the next one is averaged over the rotation before that. An atom counts as turned
into another one within 0.1 bohr, because noise moves the saddle too. A fixed frame, such
as a surface site, has an axis that the atoms given to the program do not show, and its
modes still count one by one.

The second is the part of the path. A path \(a\cos\nu\tau\) along the unstable mode
\(F\) has the action \(\beta v a^4/64\) of fourth order, and

\[
v=V_{FFFF}-\sum_k t_k,\qquad
t_k=V_{FFk}^2\left(\frac{2}{\lambda_k}+\frac{1}{\lambda_k+4\omega^2}\right),\qquad
A=\frac{4\beta_c\omega^4}{v}
\]

\(s_2\) is the change of the uniform rate, with \(\varphi=(1-\rho)\sqrt{A/\rho}\), when
\(v\) becomes \(v+t_k\), so that the mode does not follow the path. Below the crossover
it is taken at the crossover.

The bar gets \((|s_1|+|s_2|)\,x/\sinh x\) with \(x=\beta\sqrt\lambda/2\), summed over the
modes and the pairs with \(\lambda<\omega^2\). The last factor leaves out what a mode in its ground
state has as zero-point energy. The value does not change. The derivatives take two
forces for each of these modes and two along the path. A pair takes four, six about an
axis of four positions, and two about one of more. Where a coupled path has
\(v\le0\), the size does not exist and the rate has no bar.

A force error \(\varepsilon\) makes a fourth derivative of about \(6\varepsilon/s^3\)
over one step \(s\). A surface whose Hessian-vector products are differences of forces
therefore has six steps, each twice as long as the last. The change from one step to the next, over
that of \(s^2\), has no error of the saddle point and of \(\lambda\), and two of these
changes give one without the next order in \(s^2\). The noise falls by four or more with
each step and the orders that are left grow by sixteen, so the derivative is the one that
differs least from the next. That takes six times as many forces. For a mode that is
mostly quartic the longer steps can give the wrong derivative and the short one the right
one. The short step is one of the six, so the bar has the larger of the two sizes, and
none where one of them does not exist.

The frequency of the barrier changes along the mode as well. That is not in the bar,
because \(h\) has it: put on top of the formula it made the rates worse near the
crossover. For the same reason \(s_1\) stays in the bar of a rate with the integral over
the bend. That integral lets the top of the barrier move with the bend, of which \(h\)
has the harmonic part, so together they count it twice. On four models with a
threefold axis such rates were too low by up to 0.4 against path-integral values.

This is a size and not an expansion with a known remainder. It looks at the saddle, so
a mode that is softer on the orbit than at the saddle is not in it.

**The orbit that runs three times.** From \(\rho=3/2\) on the term with \(n=3\)
counts, first as an orbit above its own crossover. The factor \(e^{3\delta_3h}\)
of a mode that stiffens grows there with every repetition, and the sum does not
converge. In collinear D + D2 the third term alone was larger than the rate, which
was refused from 162 to 135 K. For \(n\ge3\) and \(\tilde h<0\) both rates therefore
have

\[
I_n-\left[I_n-M_n\right]_{h=\mathrm{d}\ln A/\mathrm{d}\rho}
\]

in place of the term \(M_n\) of the formula, where the factor multiplies, also in the cold. The
bracket is what the change would do to a barrier without modes across the path. It is
taken off, so that such a barrier keeps its rate and nothing jumps at
\(\tilde h=0\).

The two rates can cross there, and their distance then says nothing. The part of the
bar from it is at least \(s\,\min(1,2\rho-3)\). Far below the crossover the formula is
the plain rate, which leaves all of \(s\) out.

**Repetitions.** The \(n\)-fold orbit has the action \(n\,\Delta S(\beta/n)\).
Its prefactor takes the ratio \(R\) of the transverse partition functions of
orbit and saddle to the power \(n\), and the single orbit already holds one
\(R\). At \(\beta/n\), with \(\delta=\beta/(n\beta_c)-1\),

\[
\ln R=\delta h-\frac12\ln\!\left[\frac{\rho^3}{2A}
\frac{\mathrm{d}^2\Delta S}{\mathrm{d}\rho^2}\right],
\]

because the prefactor of a one-dimensional barrier is
\(\beta\sqrt{2\pi\,\mathrm{d}^2\Delta S/\mathrm{d}\beta^2}\) and the rest of
\(\kappa_1\) is \(R\). On a one-dimensional barrier \(R=1\).

**Error estimate.** The formula is the leading order in \(\hbar\) on both sides.
Along the path the first correction to \(-\ln\kappa\) is close to

\[
W_2=\frac{\oint V_{ss}\,\mathrm{d}\tau-\beta_c V^{\ddagger}_{ss}}{24\,(E-V^\ddagger)},
\]

with the mass-weighted curvature \(V_{ss}\) along the path. It is exact for the
symmetric Eckart barrier. The correction itself is the derivative
\(\tfrac1{24}\,\mathrm{d}/\mathrm{d}E\oint V_{ss}\,\mathrm{d}\tau\) at the energy
of the orbit, and \(W_2\) is its mean from there to the top. For a barrier that
narrows faster than its parabola the derivative grows with the depth, and
\(2|W_2|\) is too small. The bar of one orbit is therefore the sum of the two
sizes. The derivative comes from a parabola through \(\oint V_{ss}\,\mathrm{d}\tau\)
at the orbit, at the top, and halfway up along the path of the orbit, which needs
no further call to the surface. The bar of the four orbits carries \(2|W_2|\),
scaled with \(\rho\) above the crossover. The bar adds the change when
\(\ln A\) is continued without its slope, three times for one orbit alone, the
largest change when one orbit is left out, and the numerical error of the orbits.

An error \(\varepsilon_i\) of \(\ln\kappa\) of one orbit changes \(h\) there by
\(\varepsilon_i/\delta_i\), and the fit runs through the four values of \(h\).
Noise of the surface is therefore magnified next to the crossover. For H + CH4
the four changes of the rate are \(2.13\), \(-1.52\), \(0.32\) and \(-0.02\)
times \(\varepsilon_i\) at the crossover, and \(-0.14\), \(1.00\), \(-0.27\) and
\(0.02\) times at 300 K. The bar takes the errors as independent and adds their
squares. The tolerance of the orbit search, which all orbits share, is added once.
The bar is not below the largest one of the orbits. An orbit of the four may carry
noise of up to 0.1 and not 0.01 as a single one: without one of them the rate at
300 K moves by 0.009.

Where a model changes \(\ln\kappa\) by more than 0.3 the rate is refused. Of the
anharmonicity of the modes across the path the bar has only \(s\).

**A bend that the orbit makes soft.** A linear path has a doubly degenerate bend.
Where the barrier is thinner for a bent molecule, the bend costs less action on the
orbit than at the saddle. With \(\lambda\) its curvature at the saddle and
\(\lambda_\mathrm{eff}\) the one of the action along the mean of the bend over the
imaginary time, all other modes relaxed, \(\lambda_\mathrm{eff}\) can fall to zero
close to the crossover. Then \(h\) has a pole there and no orbit gives it. For
NH\(_3^+\) + H\(_2\), with a crossover at 150.6 K,
\(\lambda_\mathrm{eff}/\lambda\) is 0.30 at \(\rho=1.06\) and −0.30 at 1.12.

The two directions of the pair add \(-\ln(\lambda_\mathrm{eff}/\lambda)\) to
\(\ln\kappa_1\). Taken off, the rest \(h_0\) is smooth. The rate is then the mean over
the bend \(z\) of the molecule at rest,

\[
\kappa=\frac{\int\mathrm{d}^2z\;e^{-\beta V(z)}\,P(z)\,
F\!\left(\rho\,\frac{\omega(z)}{\omega(0)};A(z),h_0(z)\right)}
{\int\mathrm{d}^2z\;e^{-\beta\lambda z^2/2}} ,
\]

with \(V\) the energy of the bent saddle, \(P\) the quantum factor of the other modes
across the path, \(\omega\) the frequency over the barrier and \(F\) the uniform
formula above.

**The shape at a bend.** \(A(z)\) and \(h_0(z)\) come from orbits with the mean of the
bend held at \(z\). Here \(\rho\) counts from the crossover of the bent molecule
itself: its orbits at \(\rho=1.22\), 1.36, 1.6 and 2 have the imaginary time
\(\rho\beta_c\,\omega(0)/\omega(z)\), which is shorter where the bend makes the barrier
thinner. Their action \(S(z)\) gives \(\Delta S(z)=\beta V(z)-S(z)\) and with it
\(A(z)\). Their prefactor over that of the bent molecule at rest gives \(h_0(z)\). Both
enter as the change against the straight orbit on the same ring, so that most of the
error of the ring drops out. The change is taken at five bends, as a polynomial in
\(z^2\), and goes in a line in \(\rho\) from each orbit to the next, on top of the shape of
the straight orbits at the same \(\rho\). The line through the first two is carried on
to the crossover and above it. Past the last orbit the change stays as it is there. A strongly bent molecule can so be below its own
crossover, with the shape of its orbits, where the straight one is above its own.

With orbits of the straight molecule's imaginary time in place of these, the shape at a
strong bend belongs to another distance from the crossover. On a barrier that a bend
makes thinner \(\ln\kappa\) then comes out up to 2.7 too high just above the crossover.

The colder two orbits matter for strong bends, which are far below their own crossover.
The change of \(\ln A\) with the bend levels off there, while a line through the first two
orbits rises on. On a model it gave the coldest orbit twice the \(A\) that it has, and so
twice the action that a strong bend saves. A few strongly bent molecules then took over
the integral from just below the crossover on, and \(\ln\kappa\) came out about 10 too
high at 0.8 times the crossover temperature. Where the bend cannot be held on a colder
orbit, the change stays from the last one that holds it.

**Stiffer motions above the crossover.** Where \(h_0(z)<0\), the factor
\(e^{\delta h_0}\) outside the integral over the energies grows without a limit with the
distance above the crossover, also that of the orbit that runs twice. A strong bend
that makes the barrier thicker is far above its own crossover, so its weight would grow
with the bend. The form with the factor under the integral fades there. For a bend with
\(h_0(z)\) below zero and below that of the straight molecule the rate is the smaller of
the two, and what the two forms differ by for the straight molecule stays in it.

**Its error.** The bar of the shift is a sum of what \(\ln\kappa\) changes by, each
time integrated anew: with a radial rule of lower order, with one of the straight orbits
left out, with \(A\) constant above the crossover, with the nearest of the held orbits
alone, with the finer ring in place of the limit of many beads, and with one of the
five bends left out. The last one shows a rough surface. The estimate
`uniform.bar.soft_modes` leaves out both directions of this bend, because it stands for
the error of a harmonic one. With a threefold axis no term is linear in the bend along the
path, so the bend takes nothing from the quartic part of the barrier either.

The straight path does not know this shape. On NH\(_3^+\) + H\(_2\) \(h_0\) falls from
2.7 to below zero with the bend, because a molecule that is already bent has no soft
bend left. With \(h_0\) and the growth of \(A\) taken from the straight orbits,
\(\ln\kappa\) is 0.3 too high at 200 K and 2 at 140 K.

**Bends that the orbits don't show.** \(\lambda_\mathrm{eff}\) belongs to small bends. A
barrier that changes with the fourth power of the bend leaves it as it is, and still
the bent molecules carry the rate. Take the path of the straight molecule with the length
\(s\) along it, bend the molecule by \(z\) at every point and let the modes that are stiffer
than twice the bend follow. This gives the barrier \(V(s;z)\) with
the top \(V(z)\). In one coordinate it has

\[
\kappa(z)=\beta\int\mathrm{d}E\;\frac{e^{-\beta(E-V(z))}}{1+e^{W(E;z)}},\qquad
W(E;z)=2\int\mathrm{d}s\,\sqrt{2\,(V(s;z)-E)} .
\]

The harmonic bend knows of \(\kappa(z)\) only its change with small bends. With
\(n(z)=e^{-\beta(V(z)-V(0))}\) the estimate of what it leaves out is

\[
M=\ln\frac{\int\mathrm{d}^2z\;n(z)\,\kappa(z)/\kappa(0)}
{\int\mathrm{d}^2z\;n(z)\,e^{cz^2}} ,\qquad
c=\left.\frac{\mathrm{d}\ln\kappa}{\mathrm{d}z^2}\right|_{0} .
\]

The path is the orbit at \(\rho=1.36\). It cuts the corner of the true one, so its lengths are
stretched until the top has the frequency of the saddle. Above the top \(W\) goes on as that
of a parabola. Below the ends of the path it goes on in a line that is at least as steep as
that of the straight molecule. \(M\) up to a quarter of the bar changes nothing, up to half
of it it goes into the bar, and beyond that the bend is held as above. \(M\) decides and
widens the bar, but never moves the rate, because it has no error of its own.

**No part counts twice.** The formula with the full \(h\) already holds the change of
\(\omega\) with the bend. On an orbit held at the bend \(z\) the action is
\(\beta V(z)-\Delta S(z)\), so that its curvature is

\[
\beta\lambda_\mathrm{eff}=\beta\lambda-\frac{\mathrm{d}^2\Delta S}{\mathrm{d}z^2},
\qquad
-\ln\frac{\lambda_\mathrm{eff}}{\lambda}
=\ln\frac{\int\mathrm{d}^2z\,e^{-\beta\lambda z^2/2+\Delta S(z)-\Delta S(0)}}
{\int\mathrm{d}^2z\,e^{-\beta\lambda z^2/2}} .
\]

Left and right are the same quantity in the harmonic limit: once as the softer bend of
the orbit, once as the mean over bent molecules with a thinner barrier. The integral
over \(\omega(z)\) therefore belongs to \(h_0\) and not to \(h\). With \(h\) it stands
in the rate twice. The integral over \(V\) alone, with \(\omega\) as at the saddle,
goes with the full \(h\), and is what other rows have at and above the crossover.

**Where this ends.** \(\ln F\) grows with \(\omega\), and \(\omega\) with the bend. The
mean over the bend exists only while \(\beta V(z)\) grows faster than
\(\ln F(\rho\,\omega(z)/\omega(0))\). A negative \(\lambda_\mathrm{eff}\) does not
break this: it says that the integrand rises first, not that it never falls. What
counts is how far \(\omega\) goes on rising. With \(A\) and \(h_0\) of the straight
path and \(\rho=1.36\), the limits are these. If \(\omega^2\) grows in proportion to
the energy of the bend, an energy of \(k_BT_c\) may raise \(\omega\) by up to 48, 28
and 16 % at \(A=6\), 9 and 14. If \(\omega\) grows exponentially with that energy, the
limit is 5, 4 and 3 %. Past it the bend is no longer a mode around a straight path, no
mean of it is bound, and `rate` refuses the row: the integral over the bend has no
end. It also refuses where the barrier vanishes for a bent molecule, where fewer than
three straight orbits are found, and where more than the mean of the bend is unstable
on an orbit. A row that has another value then keeps it without a bar, and says why.
Below the coldest straight orbit the usual formula takes over.

**When it is used.** Only for a molecule with a doubly degenerate bend, and only if
\(\lambda_\mathrm{eff}\) is less than half of \(\lambda\) on an orbit at
\(\rho\le1.36\). All other rows keep their formula. Which one a row has does not depend
on the other temperatures of the input. From
\(\rho=1.06\) on, where the integral over the bend along the orbit exists, that
integral is the value, plus what the uniform formula has beyond the single orbit.
\(F\) has the form of the other rows on both sides of \(\rho=1.22\), for the bent molecule
too. It is always read from the four straight orbits and never from the one orbit of the
temperature.

**No first-order correction yet.** `[anharmonic]` gives no corrected value for these
rows. Its integral over the energy next to the crossover takes the modes across the
path at each energy, and the mean over the bend here is taken at the temperature. The
two do not fit together. Tried on H + CH\(_4\) at 300 K, whose bend is not soft, this
formula with its first order gives \(\ln\kappa=1.65\). The usual one gives 1.88, and
all orders, sampled, 1.91.

**Test.** Six models of an atom and a rigid rotor with a threefold axis, whose barrier
frequency rises or falls with the bend, have exact rates from close coupling at six
temperatures from 0.91 to 2 times that of the crossover. None of these bends is soft
on the orbit, so `rate` takes the usual formula for them. With this one forced on, 18 of
the 36 rows have a value of it, off by 0.25 at most and all inside their bars. It
refuses the other 18, all of them where the frequency changes strongly with the bend:
the orbits of the bent molecules then give a shape for which the integral over the
energies is not positive. The formula with \(h\) and the integral over \(V\) alone is
off by up to 0.44, with 12 values outside. Where \(\omega\) hardly changes with the bend, the usual
formula is the better one: 0.04 against 0.08 in the root mean square.

On 400 models with a barrier of 15 to 40 kJ/mol, a bend that makes it thinner or thicker
and a crossover between 130 and 178 K, drawn at random, 175 rows at 200 K have this
formula and a bar. The root mean square error is 0.15 and the largest 0.38, and two exact
rates lie outside the bar, by 0.03 and 0.01. Nearly all of them are above the rate, by 0.12
in the middle. The second order of the barrier itself, which no crossover formula here has,
is about \((\hbar\omega)^2/16Dk_BT\) for these barriers of height \(D\) and explains most
of that.

NH\(_3^+\) + H\(_2\) on the surface of 2025 has 5.0e-13 cm\(^3\)/s at 300 K, with a bar
of 0.21 in \(\ln\kappa\), against 5.1e-13 from ring polymers. Across 141 K, where the
integral along the orbit takes over, neighbouring rows go on smoothly within their bars.

**Checks.** \(\ln\kappa\) of the symmetric Eckart barrier with
\(\gamma=12\) and a crossover at 300 K:

| \(T\) (K) | exact | uniform | bar | plain |
|---|---|---|---|---|
| 330 | 1.487 | 1.332 | 0.37 | none |
| 300 | 1.817 | 1.651 | 0.41 | none |
| 270 | 2.280 | 2.102 | 0.41 | 2.589 |
| 240 | 2.956 | 2.768 | 0.41 | 2.996 |

H + CH4 has its crossover at 340.7 K. At 300 K the uniform rate is 1.658 with a
bar of 0.46, the plain one is 2.273, and MCTDH on the same surface gives 1.486.
At 250 K the three are 2.737 with a bar of 0.31, 2.933 and 2.623.

On an Eckart barrier with \(\gamma=12\) and a mode of frequency
\((17.6-8.6\operatorname{sech}^2x)/\beta_c\) across it, against two-dimensional
scattering:

| \(T/T_c\) | exact | formula | uniform | bar |
|---|---|---|---|---|
| 3 | 0.130 | 2.125 | refused | |
| 2 | 0.298 | 2.109 | 0.234 | 0.32 |
| 1.5 | 0.509 | 2.022 | 0.434 | 0.37 |
| 1.25 | 0.715 | 1.944 | 0.638 | 0.40 |
| 1 | 1.096 | 1.862 | 1.020 | 0.41 |
| 0.91 | 1.320 | 1.854 | 1.430 | 0.99 |

The same with \(\gamma=30\) and a mode of frequency
\((30-14\operatorname{sech}^2x)/\beta_c\), below the crossover:

| \(\beta/\beta_c\) | exact | formula | uniform | bar |
|---|---|---|---|---|
| 1.11 | 2.011 | 1.995 | 1.995 | 0.37 |
| 1.22 | 2.594 | 3.226 | 2.592 | 0.57 |
| 1.35 | 3.468 | 3.426 | 3.495 | 0.57 |
| 1.49 | 4.670 | 4.254 | 4.739 | 0.57 |

On \(e^{-x^2-0.45x^4}\), smooth and narrower than its parabola, with
\(\gamma=12\):

| \(\beta/\beta_c\) | exact | uniform | bar |
|---|---|---|---|
| 1.12 | 3.142 | 2.842 | 0.41 |
| 1.22 | 3.904 | 3.551 | 0.41 |
| 1.30 | 4.570 | 4.189 | 0.51 |
| 1.40 | 5.461 | 5.055 | 0.57 |
| 1.60 | 7.385 | 6.938 | 0.67 |

H + H\(_2\) on BKMP2 has its crossover at 345.2 K. The exact rate constants are
those of Vaníček, Miller, Castillo and Aoiz, J. Chem. Phys. 123, 054108 (2005),
in cm³/s:

| \(T\) (K) | exact | uniform | bar on \(\ln\kappa\) |
|---|---|---|---|
| 200 | 2.01e-18 | 2.24e-18 | 0.37 |
| 250 | 3.67e-17 | 3.60e-17 | 0.69 |
| 300 | 3.24e-16 | 2.75e-16 | 1.06 |
| 400 | 6.30e-15 | 5.54e-15 | 0.89 |
| 600 | 1.57e-13 | 1.32e-13 | 0.72 |
| 1000 | 2.69e-12 | 2.25e-12 | 0.62 |

On the same surface D + D\(_2\), H + DH and H + HD \(\to\) H\(_2\) + D were
compared at ten temperatures each from 200 K to 1000 K. Every exact value lies
inside the bar, and the largest difference in \(\ln\kappa\) is 0.19.

## Energies from the reactant level up

A thermal rate is \(\beta\int N(E)\,e^{-\beta E}\,\mathrm dE\), and the plain rate is
that integral by steepest descent over all \(E\). Two free reactants have no total
energy below their lowest level \(E_0\). A barrier with a well on both sides has orbits
below \(E_0\), and in the cold the plain rate is made of them.

Let \(E\) be the total energy above \(E_0\) and write the plain rate as
\(\sqrt{2\pi}\,s(b)\,e^{G(b)}\), with \(s^2=\mathrm d^2\Delta S/\mathrm db^2\). Then

\[
E(b)=-G'(b),\qquad \sigma^2(b)=G''(b),\qquad
N(E)\,e^{-bE}=\frac{s}{\sigma}\,e^{G(b)} .
\]

Without modes across the path \(s=\sigma\) and \(N=e^{-W(E)}\). With
\(\mathrm dE=-\sigma^2\,\mathrm db\) the rate from the level up is

\[
\kappa_{E>0}=\int^{b_0} e^{G(b)+(b-\beta)E(b)}\,s(b)\,\sigma(b)\,\mathrm db,
\qquad E(b_0)=0 .
\]

\(G\) comes from the orbit of the temperature and from orbits at
\(\beta/\beta_c=1.06\times1.25^j\), through polynomials for \(\ln A\) and \(h\) in
\(1/\beta\). Both go to a constant in the cold. Up to two more orbits lie between the
last one above the level and the first one below it. The energies beyond the warmest
orbit are bounded by their tangent. Those between the coldest one and the level are a
Gaussian with the curvature there, and the bar has the difference to the tangent.

\(G\) has \(-\ln s\), so its second derivative has the fourth derivative of
\(\Delta S\). Along one coordinate the prefactor is \(\sqrt{2\pi}\,s\) and the two
cancel, but not where the polynomial for \(\ln A\) misses \(s\). Where one degree less
changes \(\ln s\) by more than 0.003 at an orbit, the difference of the prefactor and
\(\ln\sqrt{2\pi}\,s\) is therefore a parabola in \(1/\beta\) through all orbits. It keeps
the change with the modes across the path and leaves out the error of \(s\). A parabola
that misses an orbit by 0.1 or more is not used.

\(E/\sigma\) at the temperature itself decides. From 3 on nothing changes, and below 2
the integral replaces the steepest descent. In between the change is that of a Gaussian
of energies, with a weight that falls from one to zero.

**Above and just below the crossover** there are not enough orbits for that integral. A
Gaussian is not good enough there. The energies behind the rate of a rounded barrier have
a longer tail to the low side than to the high one, so a Gaussian counts too much below a
level next to the mean energy and too little below one far from it. The rate itself has
what is needed. With \(E\) counted from the level let

\[
K(\beta)=\ln\int N(E)\,e^{-\beta E}\,\mathrm dE,\qquad
\langle E\rangle=-K'(\beta),\qquad \sigma^2=K''(\beta).
\]

Another temperature only tilts the same distribution, so \(K\) at the colder temperatures
is its cumulant function. The part below the level is an integral over \(t\) of
\(e^{K(\beta+t)-K(\beta)}/t\) whose saddle point is the temperature \(\beta_0\) at which
the mean energy is the level, \(K'(\beta_0)=0\). The uniform form of that integral is

\[
q=\Phi(w)+\varphi(w)\Bigl(\frac1w-\frac1u\Bigr),\qquad
w=\operatorname{sgn}(\beta-\beta_0)\sqrt{2\,[K(\beta)-K(\beta_0)]},\qquad
u=(\beta-\beta_0)\sqrt{K''(\beta_0)} ,
\]

with the normal distribution \(\Phi\) and its density \(\varphi\) (Lugannani and Rice,
Adv. Appl. Probab. 12, 475 (1980)). The bracket stays finite at \(\beta_0\). For a
Gaussian it vanishes, and for gamma distributions of shape 9 to 40 the form is right to
0.0003. The rate from the level up is \(e^{K(\beta)}(1-q)\).

\(K\) is the uniform rate with the partition function of the modes across the path, and
the integral over a soft bend where the rate has one. It is one function on both sides
of the crossover. It comes from orbits at fixed \(\beta/\beta_c\), so a rate does not
depend on the other temperatures of the input. Up to \(\beta/\beta_c=1.06\) it is used
alone, and up to 1.22 it hands over to the integral over the orbits. From three to four
spreads above the level the change goes over to zero.

The wave factor \(f\) below is the mean over the energies above the level. Their density
comes from the same \(K\) by steepest descent. It counts up to 0.8 of the top of the
barrier above the level and is one from there on, where the uniform rate has the barrier
itself.

The bar has the changes with one orbit left out and with a flat continuation above the
crossover. It also has a twentieth of the change itself for the error of the uniform
rate. On \(\operatorname{sech}^2\) barriers of 16 to 60 \(kT_c\) with the level 6 to 9
\(kT_c\) below the top, the part below the level was off by 0.034 at most.

A level that lies far below the top is reached by none of these orbits. Past the coldest
one, at \(\beta_1\), the energies then count as a normal distribution:
\(\beta_0=\beta_1+\langle E\rangle/\sigma^2\) with both taken at \(\beta_1\). No orbit
has shown that, so the bar has the whole change, also where only the reading with one
orbit left out goes past the coldest one. A rate whose
mean energy does not fall on cooling keeps the energies below the level and has a
warning, and so does one whose soft bend has no integral at the colder temperatures.

Exact rates on \(\operatorname{sech}^2\) barriers of depth \(\gamma\) that end in a flat
potential 8.4 \(kT_c\) below the top, with the end four widths from it:

| \(\gamma\) | \(T/T_c\) | exact | all energies | from the level up | bar |
|---|---|---|---|---|---|
| 30 | 0.92 | 2.376 | 2.765 | 2.353 | 0.191 |
| 30 | 1.02 | 1.886 | 2.050 | 1.860 | 0.177 |
| 30 | 1.20 | 1.315 | 1.335 | 1.288 | 0.146 |
| 45 | 0.92 | 2.574 | 3.152 | 2.560 | 0.152 |
| 45 | 1.02 | 2.015 | 2.246 | 2.000 | 0.131 |
| 45 | 1.20 | 1.377 | 1.413 | 1.360 | 0.102 |
| 60 | 0.92 | 2.483 | 3.454 | 2.445 | 0.138 |
| 60 | 1.02 | 1.959 | 2.380 | 1.929 | 0.115 |
| 60 | 1.20 | 1.351 | 1.459 | 1.325 | 0.081 |

**Next to the level** the wave outside the barrier is not semiclassical, and no orbit
shows that. The wave that grows out of the barrier on one side ends as a sine of wave
number \(k\) and amplitude \(a\) where the potential is flat. With
\(q=2(V-E)\) the flux through that side, against the semiclassical one, is

\[
f(E)=\frac{4\sqrt{q(0)}}{k\,a^2}\,\exp\Bigl(2\int\!\sqrt q\,\mathrm ds\Bigr),
\]

from the saddle to the turning point. It is small where slow particles are reflected and
large where the well is about to get a level or just has one. If both wells are at that
point, \(N\) goes as \(1/E\) almost to zero, and every decade of the energy counts.

The potential \(V\) comes from the path: steepest descent from the saddle into the well,
from there on the two species move apart and everything else relaxes. It has the
zero-point energy of the modes across the path. Far out, the modes that turn one species
against the other become free rotations. Their zero-point energy is then the smaller one
of the harmonic value and the mean of the potential over all orientations, with a smooth
change between them. Where a mode falls below three quarters of its last frequency, its
zero-point energy makes a well of its own. One curve has no coupling to the excited
states of that mode, which weakens this well. The value leaves such a well out, and the
bar has the changes with half of it and with all of it. A mode that softens there is far
from harmonic on the barrier too, and the integral over it takes only a part of that. The
bar has 0.4 more for it, a little above the largest error in models with an exact rate.
The error is as large in models where no reactant is slow, so the wave beside the barrier
is not its reason.

Two species meet with every angular momentum \(l\), and \(l(l+1)B\) with \(B=1/2I\)
along the path is part of \(V\). The energy \(E\) of all of them starts at the level.
The factor of the two sides is

\[
M(E)=\frac{\sum_l(2l+1)\,f_l(E)\,f'_l(E)\,e^{-W(E)}}
{\sum_l(2l+1)\,e^{-W(E-\bar B\,l(l+1))}},
\]

where \(f_l f'_l\) is the product for one \(l\), taken against \(e^{-W(E)}\) of
\(l=0\), and \(\bar B\) the mean of \(B\) under the barrier. The product has to be inside
the sum: both sides have the same \(l\) and \(E\).

Without such a path the value takes the factor as one. For a \(\operatorname{sech}^2\)
barrier of width \(a\) and particle mass \(m\) equal to \(\hbar^2/2ma^2\), with
\(Q=\hbar^2\omega_c^2/4V\), it lies between about \((1+Q/\varepsilon)^{-1/2}\) and
\((1+Q/\varepsilon)^{1/2}\) at the energy \(\varepsilon\) above the level. The bar
therefore gets

\[
2\ln\bigl\langle\sqrt{1+Q/\varepsilon}\,\bigr\rangle
\]

for the two sides, as a mean over the energies of the rate. This is an estimate, not a
bound.
