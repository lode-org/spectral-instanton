# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2", "scipy>=1.14"]
# ///
"""Reference tunnelling factor of two atoms in a rectangular periodic cell.

The atoms interact as ``strength * exp(-r^2 / (2 width^2))`` summed over the
images of the cell, the model of ``examples/pair_lattice_engine.rs``. Nothing
here is shared with the crate:

- the centre of mass is free, so only the separation of the atoms is left, one
  particle of the reduced mass in three dimensions. Along an axis on which the
  first atom is held (``--held``) it is one of the mass of the second;
- the image sum is taken in reciprocal space, where it is a product of one
  cosine series per axis (Poisson summation);
- the orbit hops along ``a`` on a symmetry line, so its period and action are
  integrals over the energy-conserving momentum;
- each motion across the line gives the Floquet exponent of a Hill equation;
- the rate is Miller's formula, ``sqrt(|dE/dbeta| / 2 pi) exp(-S)`` times
  ``1 / (2 sinh(u / 2))`` for each exponent ``u``.

``--pair`` holds two atoms of the first mass at that distance and puts one of
the second mass between them, with no cell: the hop is along the pair.

``--check`` puts an Eckart barrier through the same formula and compares it
with the closed form.

    uv run --script scripts/pair_lattice_rate.py --strength 5 --width 0.8 \\
        --cell 3 3 3 --masses 1.008 47.867 --temperatures 95 70 50
    uv run --script scripts/pair_lattice_rate.py --strength -1 --width 0.5 \\
        --pair 1.6 --masses 47.867 1.008 --temperatures 150
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# CODATA 2018.
HARTREE_EV = 27.211386245988
BOHR_ANGSTROM = 0.529177210903
AMU = 1822.888486209
KB = 3.1668115634556e-6


class Images:
    """``sum_n exp(-(s + n L)^2 / (2 w^2))`` and its derivatives."""

    def __init__(self, width: float, length: float):
        orders = np.arange(1, 80)
        self.k = 2 * math.pi * orders / length
        self.c = 2 * np.exp(-0.5 * (self.k * width) ** 2)
        self.scale = width * math.sqrt(2 * math.pi) / length

    def __call__(self, s: float) -> float:
        return self.scale * (1 + float(self.c @ np.cos(self.k * s)))

    def first(self, s: float) -> float:
        return -self.scale * float((self.c * self.k) @ np.sin(self.k * s))

    def second(self, s: float) -> float:
        return -self.scale * float((self.c * self.k**2) @ np.cos(self.k * s))


def orbit(potential, top: float, reach: float, mass: float, energy: float):
    """Period and abbreviated action of the orbit about ``x = 0`` at ``energy``."""
    turn = brentq(lambda x: potential(x) - energy, 0.0, reach, xtol=1e-15, rtol=1e-15)
    # x = turn sin(t) takes the square root out of both ends.
    t, weight = np.polynomial.legendre.leggauss(200)
    t, weight = 0.25 * math.pi * (t + 1), 0.25 * math.pi * weight
    x = turn * np.sin(t)
    momentum = np.array([math.sqrt(2 * mass * (potential(v) - energy)) for v in x])
    speed = turn * np.cos(t)
    return (
        turn,
        4 * float(weight @ (mass * speed / momentum)),
        4 * float(weight @ (momentum * speed)),
    )


def ln_kappa(potential, slope, across, reach: float, mass: float, beta: float) -> float:
    """``ln(k_instanton / k_harmonic)`` for a symmetric barrier with its top at 0."""
    top, bottom = potential(0.0), potential(reach)

    def period(energy):
        return orbit(potential, top, reach, mass, energy)[1]

    low, high = bottom + 1e-9 * (top - bottom), top - 1e-7 * (top - bottom)
    if not period(high) < beta < period(low):
        raise SystemExit(
            "no orbit of this period: the temperature is above the crossover or too low"
        )
    energy = brentq(lambda e: period(e) - beta, low, high, xtol=1e-18, rtol=1e-14)
    turn, _, area = orbit(potential, top, reach, mass, energy)
    step = 1e-3 * min(top - energy, energy - bottom)
    wide, narrow = (
        (period(energy + h) - period(energy - h)) / (2 * h) for h in (2 * step, step)
    )
    slope_beta = (4 * narrow - wide) / 3
    value = (
        math.log(beta)
        + 0.5 * math.log(2 * math.pi / abs(slope_beta))
        - (area + beta * (energy - top))
    )
    for spring in across:
        # One period from a turning point: x'' = V'(x) / m, y'' = k(x) y / m.
        def motion(_, y):
            curvature = spring(y[0]) / mass
            return [
                y[1],
                slope(y[0]) / mass,
                y[3],
                curvature * y[2],
                y[5],
                curvature * y[4],
            ]

        omega = math.sqrt(spring(0.0) / mass)
        half = solve_ivp(
            motion,
            (0.0, 0.5 * beta),
            [turn, 0.0, 1.0, 0.0, 0.0, omega],
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        ).y[:, -1]
        # The second half is the first one in reverse, so the trace of the full
        # period is 2 (2 a d - 1), with a and d the diagonal of the half one.
        cosh = 2 * half[2] * (half[5] / omega) - 1
        exponent = math.acosh(cosh)
        value += log_two_sinh(0.5 * beta * omega) - log_two_sinh(0.5 * exponent)
    return value


def log_two_sinh(x: float) -> float:
    return x + math.log1p(-math.exp(-2 * x))


def lattice(arguments, temperature: float) -> float:
    strength = arguments.strength / HARTREE_EV
    width = arguments.width / BOHR_ANGSTROM
    lengths = [value / BOHR_ANGSTROM for value in arguments.cell]
    first, second = (value * AMU for value in arguments.masses)
    free = first * second / (first + second)
    mass, *side = (second if axis in arguments.held else free for axis in "xyz")
    along, *others = (Images(width, length) for length in lengths)
    # Repulsion puts the wells in the middle of the cell and the barrier on its
    # face, attraction the other way round.
    origin = 0.0 if strength > 0 else 0.5 * lengths[0]
    centre = [0.5 * length if strength > 0 else 0.0 for length in lengths[1:]]
    level = [axis(at) for axis, at in zip(others, centre)]
    line = strength * level[0] * level[1]
    springs = [
        strength * others[0].second(centre[0]) * level[1],
        strength * others[1].second(centre[1]) * level[0],
    ]
    return ln_kappa(
        lambda x: line * along(origin + x),
        lambda x: line * along.first(origin + x),
        # The equation of each motion is written for the mass of the hop.
        [
            lambda x, k=k * mass / own: k * along(origin + x)
            for k, own in zip(springs, side)
        ],
        0.5 * lengths[0],
        mass,
        1 / (KB * temperature),
    )


def pair(arguments, temperature: float) -> float:
    strength = arguments.strength / HARTREE_EV
    width = arguments.width / BOHR_ANGSTROM
    half = 0.5 * arguments.pair / BOHR_ANGSTROM
    mass = arguments.masses[1] * AMU

    def near(x):
        return [math.exp(-0.5 * ((x + side) / width) ** 2) for side in (-half, half)]

    def potential(x):
        return strength * sum(near(x))

    def slope(x):
        left, right = near(x)
        return -strength * ((x - half) * left + (x + half) * right) / width**2

    def across(x):
        return -potential(x) / width**2

    # The well is close to the atom, on the inner side.
    reach = brentq(slope, 0.5 * half, half, xtol=1e-15, rtol=1e-15)
    beta = 1 / (KB * temperature)
    return ln_kappa(potential, slope, [across, across], reach, mass, beta)


def check() -> None:
    barrier, width, mass = 0.015, 1.2, 1837.0
    alpha = 2 * math.pi * width * math.sqrt(0.5 * mass * barrier)
    omega = math.sqrt(2 * barrier / mass) / width
    for ratio in (1.3, 2.0, 3.0):
        beta = ratio * 2 * math.pi / omega
        got = ln_kappa(
            lambda x: barrier / math.cosh(x / width) ** 2,
            lambda x: (
                -2 * barrier / width * math.tanh(x / width) / math.cosh(x / width) ** 2
            ),
            [],
            12 * width,
            mass,
            beta,
        )
        reduced = beta * barrier / alpha
        exact = (
            math.log(2 * math.sqrt(math.pi * alpha / reduced))
            + alpha * (reduced - 1) ** 2 / reduced
        )
        print(f"Eckart, beta = {ratio} beta_c: {got:.10f}, closed form {exact:.10f}")
        assert abs(got - exact) < 1e-7


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--strength", type=float, help="eV")
    parser.add_argument("--width", type=float, help="angstrom")
    parser.add_argument("--cell", type=float, nargs=3, help="angstrom")
    parser.add_argument("--pair", type=float, help="angstrom")
    parser.add_argument("--held", default="", help="axes of the first atom, as in xyz")
    parser.add_argument("--masses", type=float, nargs=2, help="atomic mass units")
    parser.add_argument("--temperatures", type=float, nargs="+", help="kelvin")
    arguments = parser.parse_args()
    if arguments.check:
        check()
        return
    rate = pair if arguments.pair else lattice
    for temperature in arguments.temperatures:
        print(f"{temperature} K: ln kappa = {rate(arguments, temperature):.8f}")


if __name__ == "__main__":
    main()
