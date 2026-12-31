# First-order anharmonic correction of the rate

`rate` with `[anharmonic]` gives the first order in \(\hbar\) of every vibration
and of the rotation in \(\ln\kappa\), beside the rate. The method is that of J. E. Lawrence,
J. Dušek and J. O. Richardson, J. Chem. Phys. **159**, 014111 (2023),
[`10.1063/5.0155579`](https://doi.org/10.1063/5.0155579), and of
Dušek, Lawrence and Richardson, J. Chem. Phys. **164**, 024104 (2026),
[`10.1063/5.0300435`](https://doi.org/10.1063/5.0300435). This page has the
form in which it is calculated here, how it goes through the crossover
temperature \(T_c\), and what shows that it does not hold.

Mass-weighted coordinates are used, \(\hbar=1\), and \(\beta_c=1/k_BT_c\).

## One path

The action of a closed path of \(N\) beads is expanded about its stationary
point. With \(G\) the inverse of its Hessian \(S''\) in the directions that no
symmetry leaves free,

\[
\Gamma=-\tfrac18 S^{(4)}GG+\tfrac18 (S^{(3)}G)G(S^{(3)}G)
+\tfrac1{12}S^{(3)}S^{(3)}GGG
-\tfrac12\,p\,G(S^{(3)}G)
+\tfrac12\Bigl[pGp-\sum_{ab}x_{ab}Gx_{ba}\Bigr].
\]

The last two terms come from the volume of the free directions: translation and
rotation, and on an orbit the origin of imaginary time. \(p\) and \(x_{ab}\) are
the first derivatives of that volume. \(\Gamma\) is extrapolated in \(1/N^2\).

**Derivatives at a few times.** The surface is differentiated at \(M+1\) equal steps
of the mapped time of the orbit, and cosine series carry the second and third
derivatives to the beads. The beads lie on the orbit and not on the stationary ring.
The two differ by \(O(1/N^2)\), which the extrapolation removes. So a ring with more
beads costs no surface call.

That difference is small across the path and can be large along it. In the cold a motion
along the path that changes the energy of the orbit costs almost no action, and the
ring moves far for a small force. Beads at equal times then need many doublings. The
beads therefore sit at the angles

\[
\theta_k=s_k+\sum_{j=1}^{8}b_j\sin js_k,\qquad s_k=\pi\,(k+\tfrac12)/N,
\]

with \(\theta=2\pi\tau/\beta\) and \(N\) distinct beads. One Newton step of the ring
gives the displacement of every bead, with \(V'=\ddot x\) on the orbit, and a least-squares fit
to its part along the path gives the change of \(b\). This is repeated until the angles
stay. It costs no surface call either. Where the beads would crowd or the steps do not
end, they keep equal times, and two such rings are never extrapolated with others. The
limit is the same for both.

\(M\) starts at 8 and doubles until \(\Gamma\) changes by
less than \(2\times10^{-3}\). On a surface without third and fourth derivatives of its
own a change below the error of the difference step is enough, up to \(10^{-2}\). The last
change is part of the bar, so noise of the surface in these derivatives shows there.

Of the fourth derivatives only \(V^{(4)}:G\otimes G\) enters, with the propagator
\(G\) of a time to itself. In the eigenvectors \(q_s\) of \(G\) across the rigid
motions this needs no term with four different vectors. With
\(F(v)=V^{(4)}(v,v,v,\cdot)\),

\[
P_{st}=\tfrac13\,[F(q_s+q_t)-F(q_s)-F(q_t)]=V^{(4)}(s,s,t,\cdot)+V^{(4)}(s,t,t,\cdot),
\]
\[
V^{(4)}(s,s,t,u)=\tfrac12\,[P_{st}(u)+P_{su}(t)-P_{tu}(s)],\qquad
V^{(4)}(s,s,t,t)=P_{st}(s)-F(q_s)(t).
\]

The same \(m(m+1)/2\) directions give all third derivatives between \(m=3N_\mathrm{atoms}-6\)
vibrations. Derivatives along a rigid motion \(g=s+Lx\) follow from
\(V(x+\varepsilon g)=V(x)\):

\[
V^{(4)}(g,b,c,d)=-V^{(3)}(Lb,c,d)-V^{(3)}(b,Lc,d)-V^{(3)}(b,c,Ld),
\]

and in the same way for the third ones. The fourth-derivative term is the integral
over the times by the trapezoidal rule, with the density \(ds/d\theta\) of the beads. A fitted surface that joins two forms has a
narrow peak in its fourth derivative there, which a few beads can miss.

The correction of \(\ln\kappa\) is \(\Gamma\) of the orbit less that of the
reactants, each a path at rest. The harmonic transition-state rate has no
correction, because \(\kappa\) is a factor on it.

Where the bend or an internal rotation is integrated, `path_of_integrated_mode`
is what \(\Gamma\) loses when that mode is held. It is taken off, so that the
integral and the first order count every mode once.

At and above \(T_c\) the bend is integrated at the saddle, classically and without
the change of the barrier frequency with the bend. Its first order is then that of
this integral alone. With \(u\) the harmonic action of the bend, the action
\(u+au^2+cu^{3/2}\) and the prefactor \(e^{bu}\) give \(b-2a+3c^2\) as the mean over
the directions. The quantum part of the bend and its coupling to the barrier are not
in the integral and stay in \(\Gamma_\mathrm{top}\).

**Check.** Three models with a bend and an exact rate from coupled channels, from 0.99
to 1.32 \(T_c\). The integral of the bend is −0.01 to −0.06. \(\ln\kappa\) less the
exact value is −0.05 to −0.14 without the correction and at most 0.02 with it, in all
15 rows. On six models with a very soft bend the integral through the crossover changes
by 0.26 or more when one orbit is left out, and the report withholds the corrected
\(\ln\kappa\). The part of the bend alone is above the limit there as well.

At the barrier top the flux \(\tfrac12\omega/\sin(\tfrac12\beta\omega)\) takes the
place of \(1/\sin(\tfrac12\beta\omega)\), and the first-order change of \(\omega\) is
part of \(\Gamma\).

## Through the crossover

Neither sum can be used close to \(T_c\). The orbit exists only below it. The
barrier top has \(\Gamma\) with a double pole at \(T_c\), and the uniform formula
holds one shape of the orbits above \(T_c\), which is wrong at the order of the
correction. Two forms with a switch between them differ by 0.24 in
\(\ln\kappa\) on H + CH\(_4\).

The energy of the orbits is a coordinate that is smooth on both sides. An orbit
of energy \(V^\ddagger-\varepsilon\) has the abbreviated action
\(W(\varepsilon)\) and the period \(W'(\varepsilon)\). With \(\rho=\beta/\beta_c\),

\[
\kappa=\beta\int_0\mathrm{d}\varepsilon\,
e^{\beta\varepsilon-W(\varepsilon)+h(\varepsilon)+g(\varepsilon)}
+\frac{\pi\rho}{\sin\pi\rho}\,(1+\Gamma_\mathrm{top})
-\frac{\rho}{1-\rho}\,(1+\Gamma_\mathrm{end}).
\]

\(h\) is the change of the transverse partition function along the family of
orbits, and \(g\) the first order in \(\hbar\) at a fixed energy.

*Below \(T_c\)* the integral is taken about its stationary point, which is the
orbit of period \(\beta\). To first order it gives the plain rate times
\(e^{C+g}\), where

\[
C=\frac{h''+h'^2}{2W''}-\frac{h'W'''}{2W''^2}-\frac{W''''}{8W''^2}
+\frac{5W'''^2}{24W''^3}.
\]

So every orbit gives \(W\), \(h\) from its plain rate, and
\(g=\Gamma_\mathrm{orbit}-C\). Any error of \(C\) cancels to this order when the
integral is taken again.

*Above \(T_c\)* the integral is governed by its end at \(\varepsilon=0\). With
\(a=\beta_c-\beta\) it is \(\beta/a\,(1+\Gamma_\mathrm{end})\),

\[
\Gamma_\mathrm{end}=g(0)+\frac{h'(0)}{a}-\frac{W''(0)}{a^2},
\]

which the last term takes off. What is left is the barrier top with its own first
order.

The error of the difference step is systematic: it moves every orbit and every barrier
top at once, and every row has them with weights of its own. So the integral is taken
again with \(\Gamma\) of the shorter step alone in all of them, and the bar of a row has
the change of its own \(\ln\kappa\).
At a barrier top the frequency changes with the step as well as the sum over the ring.

**Derivatives that do not exist.** A term \(k|x|^3\) at a point at rest has no fourth
derivative, and the extrapolated difference with the steps \(h\) and \(2h\) gives
\(14k/h\). The change with the shorter step alone is \(2k/h\), so it misses most of that
error. The points at rest are therefore taken with the steps \((h,2h)\), \((2h,4h)\) and
\((4h,8h)\), and each of the three goes through the whole correction. With a smooth surface
the changes between them shrink with the step, and the first value stays, with the larger one of
its change and the error above. With the kink they are in the ratio \(2:1\) and grow as the
step gets shorter. The last value then has the smallest change, and that change is as large as
what the kink still adds to it. A value that does not exist, because no integral over the
energy goes through its barrier tops, has no finite change.

*At \(T_c\)* the poles of the last two terms cancel. This is used to read
\(W''(0)\), \(h'(0)\) and \(g(0)\) from the poles of \(\Gamma_\mathrm{top}\), and
they are the values at \(\varepsilon=0\) of the functions that the orbits give
elsewhere. No limit is taken numerically.

The functions are polynomials in \(z=1-\beta_c/\beta\), fitted to eight orbits
between \(\beta/\beta_c=1.06\) and 2.7. They do not depend on the temperature of
the row. On a barrier of one to three quanta with a flat foot the energy of the orbits
levels off at the foot, and \(\Gamma\) of the coldest ones grows without limit. Such
orbits say nothing about the energies above them, and the polynomials would carry them
into every row. An orbit past 1.6 with \(|\Gamma|>1\) is therefore left out with every
colder one, and three at 1.16, 1.29 and 1.45 take their place. This replaces the integral over the amplitude of the soft ring mode,
\(\tfrac12e^{B_1}\mathrm{erfcx}(\varphi_1)\) in the uniform formula; it is not
added to it. The path that goes round twice has its pole at \(\rho=2\). It is
only in \(\pi\rho/\sin\pi\rho\), and from \(\rho=1.5\) on the correction is
\(\Gamma\) of the orbit itself on the uniform rate.

*The reactants are taken off at the temperature of each orbit.* \(g\) and
\(\Gamma_\mathrm{top}\) are those of the path less \(\Gamma\) of the reactants at the
same \(\beta\). At one energy the first order belongs to the orbit of that energy, and
its period is \(\beta\) of that orbit and not of the row. A vibration that the path and
the reactants share then cancels at every energy, and does not change the rate.
Taken off once, at \(\beta\) of the row, it leaves its change between the two
temperatures. On a barrier with eight stretches of 3000 cm⁻¹ beside it, that take no part,
this made \(\ln\kappa\) up to 0.08 too high at 600 K.

*The push of the zero-point energy counts once.* \(\Gamma\) contains the push of the
orbit to another energy, \(h'^2/2W''\). The uniform rate can hold the same term as
\(s=\tilde h^2/4A\) ([derivation](uniform-crossover.md)), where a mode across the path
stiffens along the orbit. What it has of \(s\) is taken off before the correction is
formed, at every temperature, so that the correction and its size do not depend on it.

**Check.** \(\ln\kappa\) of asymmetric Eckart barriers less the exact value.
\(V_1/k_BT_c\) and \(V_\infty/V_1\) name the barrier. The shape of these orbits
changes with temperature, which the symmetric barrier does not test.

| Barrier | without, \(2.5\,T_c\) to \(0.5\,T_c\) | corrected, largest error | largest step at \(\rho=1.5\) |
|---|---|---|---|
| 12, −1 | −0.05 to −0.14 | 0.010 | 0.008 |
| 22, −3 | −0.02 to −0.05 | 0.003 | 0.003 |
| 12, 0.5 | −0.10 to −0.27 | 0.027 | 0.021 |
| 7, −1 | −0.08 to −0.23 | 0.021 | 0.018 |
| 30, 0.3 | −0.04 to −0.09 | 0.004 | 0.003 |

Two quartic barriers that go on flat beyond their minima, less the exact transmission.
The coldest rows are above the limits below and have no corrected rate, so the size is
that of the correction in the warning.

| Quanta | \(\rho\) = 0.8 | 0.95 | 1.1 | 1.3 | 1.5 |
|---|---|---|---|---|---|
| 1.25, without | −0.18 | −0.26 | −0.33 | −0.41 | −0.50 |
| 1.25, corrected | −0.01 | −0.04 | −0.06 | −0.04 | +0.02 |
| 2, without | −0.07 | −0.12 | −0.19 | −0.31 | −0.40 |
| 2, corrected | +0.02 | −0.01 | −0.06 | −0.12 | −0.15 |

## Stiff vibrations across the path

Let \(X\) be the vibrations in which the path never moves, by symmetry those that are not
totally symmetric. They enter through their determinant alone, whose change along the path
is a force \(f_X=\tfrac12S^{(3)}G_X\) on it. With \(X\) integrated for every path, the
effective action \(S+\tfrac12\ln\det S''_{XX}\) is stationary on another path \(q^*\).
There \(\nabla S+f_X=0\), and the curvature is \(S''+D\) with
\(D=\tfrac12S^{(4)}G_X-\tfrac12S^{(3)}G_XG_XS^{(3)}\).

The first order has \(f_X\) and \(D\) once. For stiff vibrations that change much along the
path its terms are large and cancel. `anharmonic.stiff_vibrations` is the rest,

\[
B=\bigl[W_D(q^*)-W(q_0)\bigr]
-\bigl[\tfrac12f_XGf_X+f_XG(f-f_X)-\tfrac12\operatorname{Tr}GD\bigr],
\]

with the orbit \(q_0\), the plain rate \(W\) about a path, the whole force \(f\) of first
order, and the second bracket as `stiff_first_order`. \(B\) has no first order, so nothing
counts twice. Without such vibrations it is absent, and it is dropped below 0.01.

\(q^*\) is found by turning the force on in steps. Where that does not end in a path of the
same index there is no corrected rate. The bar takes a quarter of \(|B|\) for what the term
leaves out: the change of \(f_X\) beyond \(D\), and the products of \(X\) with the other
modes. That quarter is a rounded guess.

## When it does not hold

No term of this order measures the next one. The report gives the size of the
largest part as `next_order`, an estimate. The error of the corrected rate,
`ln_kappa_bar`, is this and the numerical error together. The correction stands in fields of its
own, and the recommended rate does not contain it. The bar of the recommended rate is
at least as large as the correction and as \(\Gamma\) of the reactants. Where the
orbits give no correction, \(\Gamma\) of the orbit nearest in temperature takes its
place. The report leaves the corrected \(\ln\kappa\) out where the numerical error is above 0.1, or where one of
these sizes is above 0.5:

- the part of one soft mode, also where the sum is small. Near a temperature at
  which a mode softens two such parts can cancel;
- the correction;
- the push of the zero-point energy across the path on the path itself,
  \(\tfrac12fGf\) with \(f\) the force along the path that the propagators
  across it exert.

On H + CH\(_4\) the first order of the bend can be compared with the integral
over the bend. It misses that by 0.03 where it is −0.34, by 0.13 at −0.55 and by
0.40 at −0.99.

**These limits do not tell where the first order is enough.** On two models with
an exact rate, both with the bend integrated, every row is below them, and the
exact value is outside the bar in four of seven rows. This is why the correction
is not recommended:

| Model | \(T\) (K) | without the correction | with it | bar |
|---|---|---|---|---|
| bend and a stiff mode that changes along the path | 150 | −0.61 | −0.36 | 0.25 |
| | 125 | −0.36 | −0.04 | 0.33 |
| | 100 | +0.13 | +0.59 | 0.46 |
| bend alone, two quartic terms | 150 | −0.11, −0.14 | −0.03, −0.03 | 0.08, 0.11 |
| | 100 | −0.18, −0.22 | −0.17, −0.14 | 0.09, 0.08 |

The values are \(\ln k\) less the exact one. The correction makes six of the seven
better. The push is below 0.1 on both models and does not tell them apart. On
H + CH\(_4\) at 100 K a path integral on the same surface is 0.97 ± 0.3 below the
first order. There the size of the correction, 0.90, is above the limit.

The table is without \(B\) of the section on stiff vibrations. With it the first model is
−0.05, +0.01 and +0.07 from the exact value at 150, 125 and 100 K, and at 100 K \(B\) is
above the limit of 0.5, so there is no corrected rate. The gaps of the second model stay,
and nothing that was calculated explains them.

**A soft bend in the cold.** Four more models, from 150 to 60 K with \(T_c=341\) K, tested
this with a rule that was fixed beforehand. The correction failed. On the model with the
bend of H + CH\(_4\) the error grows from −0.03 at 150 K to −0.48 at 60 K, and from 80 K down
it is larger than without the correction. A size limit does not help: the largest part is
0.31 on a good row and 0.17 on a bad one. What is left is a limit on the temperature, about
\(0.6\,T_c\). It was chosen after seeing the data.

**A real surface.** Collinear D + D\(_2\) on the CCI surface has an exact quantum
rate that uses no orbit: scattering in hyperspherical coordinates, then the
Boltzmann integral. The crossover is at 243.2 K. The correction has \(\Gamma\) of D\(_2\), so
the exact rate is taken over the real D\(_2\) and not over the harmonic one. The two differ
by 0.033 in \(\ln\kappa\) at 500 K and by 0.081 at 200 K. \(\ln\kappa\) less the exact
value, without the correction for the recommended rate, which has a harmonic D\(_2\):

| \(T\) (K) | without the correction | with it | bar |
|---|---|---|---|
| 500 | +0.278 | +0.019 | 0.28 |
| 256 | +0.187 | +0.068 | 0.23 |
| 228 | +0.109 | +0.076 | 0.23 |
| 200 | −0.030 | +0.109 | 0.32 |
| 120 | −0.026 | −0.147 | 0.48 |
| 100 | +0.054 | −0.091 | 0.35 |

At 22 of 41 temperatures no part is above the limits, and the exact value is inside
the bar at all 22. The corrected rate is too high at all 17 from 500 to 200 K, and from 210 K
down it is further off than the recommended one. From 120 K down the recommended rate holds
\(s\), and the correction, which takes its place, makes it worse: the other first-order terms
are negative there. It is no test of a bend or a rotation, which a reaction on a
line does not have. From 198 to 125 K the correction or a part of it is above the limit: the
part of the mode that softens there is up to 1.3.

The change of the orbit with its energy is not looked at as a soft mode, and the
others are measured with it held. Next to \(T_c\) it is the softest mode, and the
integral above holds it and everything that couples to it. For the same reason
the push is taken there at a fixed energy: the push to another energy is
\(h'^2/2W''\), which the integral takes at every energy.
