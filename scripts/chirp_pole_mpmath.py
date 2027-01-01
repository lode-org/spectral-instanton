"""mpmath reference values for the rational fit behind ``chirp::pole_width``.

A cosine series is sampled through the chirp map at Chebyshev nodes and fitted
by the greedy barycentric quotient of Nakatsukasa, Sete and Trefethen
(SIAM J. Sci. Comput. 40 (2018) A1494, doi:10.1137/16M1106122). Its weights are
the right singular vector of the smallest singular value of the Loewner matrix
``L``. The script repeats the fits of two unit tests in
``crates/spectral-instanton/src/chirp.rs`` in 60 digits, from the binary64
inputs of the tests, and prints every quantity ``q`` with the first-order
effect of the rounding of a binary64 evaluation:

    bound = sum_i |dq/dg_i| dg + sum_i (|dq/dt_i| + |g'(t_i)| |dq/dg_i|) dt
            + ||dq/dL||_F ||L||_F dL + E de.

``g`` are the samples, ``t`` the nodes, and ``E`` is the sum of the moduli of
the terms of the quotient over its denominator. For a pole, ``E`` is that sum
of the denominator over its derivative. With the unit roundoff ``u`` and ``m``
support points the errors of the parts are

    dt = 10 u           four roundings in the angle, one in the cosine and one
                        in the map to [-1, 1];
    dg = u (200 sum k |c_k| + (K + 3) sum |c_k|)
                        the half-angle form of the phase subtracts endpoint
                        parameters of size 5 and is good to 200 u, and mode k
                        multiplies that by k. Then K products are summed;
    dL = 20 m m u       a Householder reduction of m columns (6 m m u), six
                        sweeps of one-sided Jacobi with two roots of two times
                        six roundings per rotation, and its stopping test;
    de = (m + 3) u      the terms and sums of the quotient, twice that for a
                        pole, whose iteration stops at 2 u.

The kinetic centre ``theta*`` is a quotient of sums over the grid. Its velocity
comes from a transform of length 4 K, good to 150 u sum k |c_k|, and the times
and rates of the map are good to 100 u of themselves.
"""

from __future__ import annotations

import math

from mpmath import acos, asinh, cos, cosh, findroot, hypot, mp, mpc, mpf, nstr, pi, sin, sinh, sqrt, svd_r

mp.dps = 60
STEP = mpf(10) ** -25
U = mpf(2) ** -53
CENTRE = mpf(math.pi) / 2
WIDTH = mpf(0.4)
ALLOWANCE = mpf(1.0e-2)


class ChirpMap:
    """``phi(u)`` with ``u = cos theta``, uniform in ``asinh((u - u*) / sigma)``."""

    def __init__(self, theta: mpf, sigma: mpf) -> None:
        self.centre, self.sigma = cos(theta), sigma
        self.top = asinh((1 - self.centre) / sigma)
        self.bottom = asinh((-1 - self.centre) / sigma)

    def phase(self, u: mpf) -> mpf:
        s = asinh((u - self.centre) / self.sigma)
        return acos((2 * s - self.top - self.bottom) / (self.top - self.bottom))

    def node(self, phi: mpf) -> tuple[mpf, mpf]:
        """``theta`` and ``d theta / d phi``."""
        span = self.top - self.bottom
        s = (span * cos(phi) + self.top + self.bottom) / 2
        if phi == 0:
            return mpf(0), sqrt(self.sigma * cosh(self.top) * span / 2)
        if abs(phi - pi) < STEP:
            return +pi, sqrt(self.sigma * cosh(self.bottom) * span / 2)
        theta = acos(self.centre + self.sigma * sinh(s))
        return theta, self.sigma * cosh(s) * span / 2 * sin(phi) / sin(theta)


def geometric(modes: int, ratio: float) -> list[mpf]:
    """``0, 1, r, r**2, ...``."""
    return [mpf(0)] + [mpf(ratio) ** k for k in range(modes - 1)]


def nodes(count: int) -> list[mpf]:
    return [cos((j + mpf(1) / 2) * pi / count) for j in range(count)]


def loewner(t, g, support):
    rest = [i for i in range(len(t)) if i not in support]
    return mp.matrix([[(g[i] - g[j]) / (t[i] - t[j]) for j in support] for i in rest])


def weights(matrix) -> tuple[list[mpf], list[mpf]]:
    _, sizes, right = svd_r(matrix)
    order = sorted(range(matrix.cols), key=lambda k: sizes[k])
    w = [right[order[0], j] for j in range(matrix.cols)]
    sign = 1 if max(w, key=abs) > 0 else -1
    return [sign * v for v in w], [sizes[k] for k in order]


def quotient(x, z, f, w) -> tuple[mpf, mpf]:
    """The barycentric value at ``x`` and the amplification ``E`` of its sums."""
    cauchy = [wj / (x - zj) for zj, wj in zip(z, w)]
    below = sum(cauchy)
    value = sum(c * fj for c, fj in zip(cauchy, f)) / below
    moduli = sum(abs(c * fj) for c, fj in zip(cauchy, f)) + abs(value) * sum(map(abs, cauchy))
    return value, moduli / abs(below)


class Fit:
    """Greedy fit of ``coeff`` at ``count`` nodes, checked at twice as many."""

    def __init__(self, coeff, chirp: ChirpMap, count: int) -> None:
        self.coeff, self.chirp = coeff, chirp
        self.t, self.fine = nodes(count), nodes(2 * count)
        self.g = [self.series(u) for u in self.t]
        self.support = [max(range(count), key=lambda i: abs(self.g[i]))]
        self.w, self.sizes = [mpf(1)], []
        target = ALLOWANCE * max(map(abs, self.g))
        # More support points than half of the samples leave the weights undetermined.
        while True:
            misses = sorted(((self.miss(i), i) for i in range(count) if i not in self.support), reverse=True)
            self.margin = misses[0][0] / misses[1][0]
            if misses[0][0] <= target or len(self.support) >= (count + 1) // 2:
                break
            self.support.append(misses[0][1])
            self.w, self.sizes = weights(loewner(self.t, self.g, self.support))
        self.node_fit, self.worst = misses[0]
        checks = [abs(self.series(u) - self.at(u)) for u in self.fine]
        self.gap = max([self.node_fit, *checks])
        self.active = checks.index(self.gap) if self.gap in checks else None

    def series(self, u) -> mpf:
        phi = self.chirp.phase(u)
        return sum(c * cos(k * phi) for k, c in enumerate(self.coeff))

    def at(self, x, t=None, g=None, w=None) -> mpf:
        t, g, w = t or self.t, g or self.g, w or self.w
        return quotient(x, [t[i] for i in self.support], [g[i] for i in self.support], w)[0]

    def miss(self, i, t=None, g=None, w=None) -> mpf:
        t, g = t or self.t, g or self.g
        return abs(g[i] - self.at(t[i], t, g, w))

    def poles(self) -> list[mpc]:
        """Zeros of ``sum w_j / (x - z_j)``."""
        z = [self.t[i] for i in self.support]
        total = [mpf(0)] * len(z)
        for j, wj in enumerate(self.w):
            row = [wj]
            for i, zi in enumerate(z):
                if i != j:
                    row = [a - zi * b for a, b in zip(row + [mpf(0)], [mpf(0)] + row)]
            total = [a + b for a, b in zip(total, row)]
        return [mpc(p) for p in mp.polyroots(total, maxsteps=500, extraprec=300)]

    def quantities(self, pole: mpc | None, centre: mpf):
        """``gap``, the node fit and the distance of ``pole`` for given data."""

        def values(t, g, w, fine, miss_at_fine):
            node_fit = self.miss(self.worst, t, g, w)
            gap = node_fit if self.active is None else abs(miss_at_fine - self.at(fine, t, g, w))
            out = [gap, node_fit]
            if pole is not None:
                z = [t[i] for i in self.support]
                root = findroot(lambda x: sum(wj / (x - zj) for zj, wj in zip(z, w)), pole)
                out.append(hypot(root.real - centre, root.imag))
            return out

        return values

    def bounds(self, pole: mpc | None = None, centre: mpf = mpf(0)):
        """Values and first-order bounds of :meth:`quantities`."""
        values = self.quantities(pole, centre)
        fine = self.fine[self.active] if self.active is not None else mpf(2)
        checked = self.series(fine) if self.active is not None else mpf(0)
        base = values(self.t, self.g, self.w, fine, checked)
        count = len(base)
        parts = [[mpf(0)] * count for _ in range(4)]
        slope = lambda u: abs(self.series(u + STEP) - self.series(u)) / STEP
        matrix = loewner(self.t, self.g, self.support)

        def moved(t, g, x, y, w=None):
            w = w or weights(loewner(t, g, self.support))[0]
            return [abs(a - b) / STEP for a, b in zip(values(t, g, w, x, y), base)]

        for i in range(len(self.t)):
            shifted = [v + STEP if k == i else v for k, v in enumerate(self.g)]
            by_sample = moved(self.t, shifted, fine, checked)
            shifted = [v + STEP if k == i else v for k, v in enumerate(self.t)]
            by_node = moved(shifted, self.g, fine, checked)
            for q in range(count):
                parts[0][q] += by_sample[q]
                parts[1][q] += by_node[q] + slope(self.t[i]) * by_sample[q]
        if self.active is not None:
            by_sample = moved(self.t, self.g, fine, checked + STEP, self.w)
            by_node = moved(self.t, self.g, fine + STEP, checked, self.w)
            for q in range(count):
                parts[0][q] += by_sample[q]
                parts[1][q] += by_node[q] + slope(fine) * by_sample[q]
        size = sqrt(sum(v * v for v in matrix))
        squares = [mpf(0)] * count
        for row in range(matrix.rows):
            for column in range(matrix.cols):
                changed = matrix.copy()
                changed[row, column] += STEP
                w = weights(changed)[0]
                for q, v in enumerate(moved(self.t, self.g, fine, checked, w)):
                    squares[q] += v * v
        for q in range(count):
            parts[2][q] = sqrt(squares[q]) * size
        z, f = [self.t[i] for i in self.support], [self.g[i] for i in self.support]
        at_node = quotient(self.t[self.worst], z, f, self.w)[1]
        at_fine = at_node if self.active is None else quotient(fine, z, f, self.w)[1]
        parts[3][:2] = [at_fine, at_node]
        if pole is not None:
            moduli = sum(abs(wj / (pole - zj)) for zj, wj in zip(z, self.w))
            parts[3][2] = 2 * moduli / abs(sum(wj / (pole - zj) ** 2 for zj, wj in zip(z, self.w)))
        modes, m = len(self.coeff), len(self.support)
        first = sum(k * abs(c) for k, c in enumerate(self.coeff))
        errors = [
            U * (200 * first + (modes + 3) * sum(map(abs, self.coeff))),
            10 * U,
            20 * m * m * U,
            (m + 3) * U,
        ]
        return [
            (value, sum(part[q] * error for part, error in zip(parts, errors)), [part[q] for part in parts])
            for q, value in enumerate(base)
        ]


def kinetic_centre(series, chirp: ChirpMap, panels: int):
    """``theta*`` of equal masses and its first-order bound."""
    grid = [chirp.node(pi * t / panels) for t in range(panels + 1)]
    speed = [[sum(-k * c * sin(k * pi * t / panels) for k, c in enumerate(one)) for one in series] for t in range(panels + 1)]

    def centre(speed, grid):
        above = below = mpf(0)
        for t, ((theta, slope), row) in enumerate(zip(grid, speed)):
            weight = sum(v * v for v in row) / slope * (mpf(1) / 2 if t in (0, panels) else 1)
            above += weight * theta
            below += weight
        return above / below

    base = centre(speed, grid)
    bound = 50 * U * base
    for t in range(panels + 1):
        for a, one in enumerate(series):
            changed = [list(row) for row in speed]
            changed[t][a] += STEP
            first = sum(k * abs(c) for k, c in enumerate(one))
            bound += abs(centre(changed, grid) - base) / STEP * 150 * U * first
        for part in range(2):
            changed = list(grid)
            changed[t] = tuple(v * (1 + STEP) if k == part else v for k, v in enumerate(grid[t]))
            bound += abs(centre(speed, changed) - base) / STEP * 100 * U
    return base, bound


def show(name: str, value, bound, parts=None) -> None:
    print(f"{name:<9} {nstr(value, 22):<26} bound {nstr(bound, 3)}")
    if parts is not None:
        print("          samples {}, nodes {}, matrix {}, quotient {}".format(*(nstr(p, 3) for p in parts)))


def main() -> None:
    chirp = ChirpMap(CENTRE, WIDTH)

    print("the_gap_reads_each_coordinate_at_its_own_index: 6 modes of ratio 0.88 at 6 nodes")
    fit = Fit(geometric(6, 0.88), chirp, 6)
    print(f"support {len(fit.support)}, singular values {nstr(fit.sizes[:2], 4)}, margin of the next node {nstr(fit.margin, 4)}")
    show("gap", *fit.bounds()[0])

    print("pole_width_returns_the_tighter_of_two_coordinates: 8 modes of ratio 0.9 and 0.7")
    series = [geometric(8, 0.9), geometric(8, 0.7)]
    theta, spread = kinetic_centre(series, chirp, 16)
    show("theta*", theta, spread)
    count = 8
    while True:
        fits = [Fit(one, chirp, count) for one in series]
        if max(fit.gap for fit in fits) <= ALLOWANCE:
            break
        count *= 2
    print(f"{count} nodes")
    results = []
    for ratio, fit in zip((0.9, 0.7), fits):
        poles = sorted(fit.poles(), key=lambda p: hypot(p.real - cos(theta), p.imag))
        # A pole on the segment of the samples is no width.
        pole = next(p for p in poles if abs(p.imag) > STEP or abs(p.real) > 1)
        print(f"ratio {ratio}: support {len(fit.support)}, singular values {nstr(fit.sizes[:2], 4)}")
        for p in poles:
            print(f"          pole {nstr(p, 8)} at {nstr(hypot(p.real - cos(theta), p.imag), 8)}")
        gap, node_fit, sigma = fit.bounds(pole, cos(theta))
        # The distance moves by no more than the centre does.
        sigma = (sigma[0], sigma[1] + spread, sigma[2])
        for name, row in zip(("gap", "node fit", "sigma"), (gap, node_fit, sigma)):
            show(name, *row)
        results.append((sigma, gap))
    print("the nearer pole and the larger gap")
    show("sigma", *min(sigma for sigma, _ in results)[:2])
    show("residual", *max(gap for _, gap in results)[:2])


if __name__ == "__main__":
    main()
