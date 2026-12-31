#!/usr/bin/env python3
"""Independent golden-rule referees.

The spin-boson block is the stationary-phase flux integral and a Franck-Condon
line density. The anharmonic block is the energy-normalised Whittaker continuum
of Richardson and Thoss, J. Chem. Phys. 141, 074106 (2014), Appendix B, with a
Colbert-Miller DVR cross-check where that box has converged. Nothing here
imports the Rust crate.
"""

import json
import math
import sys

try:
    import mpmath as mp
    import numpy as np
    from scipy.special import eval_genlaguerre, eval_hermite
except ModuleNotFoundError as missing:
    sys.exit(
        f"python3 has no module {missing.name}. The golden-rule test needs mpmath, numpy "
        "and scipy, for example from `python3 -m pip install mpmath numpy scipy`."
    )

mp.mp.dps = 18


def stationary_phase(beta, epsilon, xi=1.0, omega=1.0, mass=1.0, delta=0.05, hbar=1.0):
    period = beta * hbar
    gamma = 2.0 * mass * omega * xi * xi
    u = 0.5 * period * omega
    target = epsilon / (gamma * omega)
    z = u if epsilon == 0.0 else u - epsilon / gamma
    for _ in range(60):
        residual = math.cosh(z) - math.sinh(z) / math.tanh(u) - target
        slope = math.sinh(z) - math.cosh(z) / math.tanh(u)
        if abs(slope) == 0.0:
            raise SystemExit("stationary-phase slope vanished")
        step = residual / slope
        z -= step
        if abs(step) <= 1e-12 * (1.0 + abs(z)) or abs(residual) <= 1e-12:
            break
    else:
        raise SystemExit("stationary phase did not converge")
    tau1 = z / omega
    action = -epsilon * tau1 + gamma * ((1.0 - math.cosh(z)) / math.tanh(u) + math.sinh(z))
    curvature = gamma * omega * omega * (math.sinh(z) - math.cosh(z) / math.tanh(u))
    if not curvature < 0.0:
        raise SystemExit(f"spin-boson curvature {curvature}")
    rate = (
        delta * delta
        / (hbar * hbar)
        * math.sqrt(2.0 * math.pi * hbar / -curvature)
        * math.exp(-action / hbar)
    )
    hop = -xi * math.sinh(0.5 * omega * (period - 2.0 * tau1)) / math.sinh(u)
    return {
        "beta": beta,
        "epsilon": epsilon,
        "hbar": hbar,
        "delta": delta,
        "tau_product": tau1,
        "tau_reactant": period - tau1,
        "hop": hop,
        "action": action,
        "curvature": curvature,
        "rate": rate,
        "bar": 32.0 * np.finfo(float).eps * abs(rate),
    }


def marcus(beta, epsilon, lam, delta, hbar=1.0):
    rate = (
        delta * delta
        / hbar
        * math.sqrt(math.pi * beta / lam)
        * math.exp(-beta * (lam - epsilon) ** 2 / (4.0 * lam))
    )
    return {"beta": beta, "epsilon": epsilon, "lambda": lam, "rate": rate, "bar": 0.0}


def franck_condon(n, m, huang):
    if m < n:
        return franck_condon(m, n, huang) * ((-1.0) ** (n - m))
    order = m - n
    lag = eval_genlaguerre(n, order, huang)
    return (
        math.exp(-0.5 * huang)
        * math.sqrt(math.factorial(n) / math.factorial(m))
        * huang ** (0.5 * order)
        * lag
    )


def smoothed_stick(beta, delta, huang, n_max, sigma):
    energies = np.arange(n_max) + 0.5
    weights = np.exp(-beta * energies)
    z0 = math.exp(-0.5 * beta) / (1.0 - math.exp(-beta))
    probs = weights / z0
    norm = 1.0 / math.sqrt(2.0 * math.pi * sigma * sigma)
    rate = 0.0
    for n in range(n_max):
        for m in range(n_max):
            gap = energies[n] - energies[m]
            if abs(gap) > 8.0 * sigma:
                continue
            overlap = franck_condon(n, m, huang)
            rate += probs[n] * overlap * overlap * math.exp(-0.5 * (gap / sigma) ** 2)
    return 2.0 * math.pi * delta * delta * norm * rate


def colbert_miller(x, mass=1.0):
    n = x.size
    dx = float(x[1] - x[0])
    coeff = 1.0 / (2.0 * mass * dx * dx)
    index = np.arange(n)
    gap = index[:, None] - index[None, :]
    kinetic = np.empty((n, n))
    diagonal = coeff * (math.pi ** 2 / 3.0)
    np.fill_diagonal(kinetic, diagonal)
    off = gap != 0
    kinetic[off] = coeff * ((-1.0) ** np.abs(gap[off])) * 2.0 / gap[off] ** 2
    return kinetic


def dvr_rate(potential, beta, delta, length, count, sigma, n_state):
    x = np.linspace(-length, length, count, endpoint=False)
    dx = float(x[1] - x[0])
    x += 0.5 * dx
    kinetic = colbert_miller(x)
    values = []
    vectors = []
    for surface in potential:
        ham = kinetic + np.diag(surface(x))
        energy, vector = np.linalg.eigh(ham)
        keep = energy < 40.0
        values.append(energy[keep])
        vectors.append(vector[:, keep])
    e0 = values[0]
    e1 = values[1]
    thermal = np.exp(-beta * e0)
    z0 = float(thermal.sum())
    prob = thermal / z0
    norm = 1.0 / math.sqrt(2.0 * math.pi * sigma * sigma)
    gap = e0[:, None] - e1[None, :]
    overlap = vectors[0].T @ vectors[1]
    weight = overlap * overlap * np.exp(-0.5 * (gap / sigma) ** 2)
    rate = 2.0 * math.pi * delta * delta * norm * float(prob @ weight.sum(axis=1))
    occupied = int(np.searchsorted(e0, e0[0] + n_state))
    return rate, z0, occupied


def harmonic_surfaces(xi):
    def v0(x):
        return 0.5 * (x + xi) ** 2

    def v1(x):
        return 0.5 * (x - xi) ** 2

    return (v0, v1)


def predissociation(epsilon):
    def v0(x):
        return 0.5 * x * x

    def v1(x):
        return 2.0 * np.exp(-0.4 * (x - 5.0)) - epsilon

    return (v0, v1)


def whittaker_rate(epsilon, beta, delta, n_max, count, x_min, x_max):
    """Energy-normalised repulsive-Morse continuum, Appendix B of arXiv:1406.3144."""
    alpha = mp.mpf("0.2")
    depth = mp.mpf(2)
    origin = mp.mpf(5)
    b = mp.sqrt(2 * depth) / alpha
    grid = np.linspace(x_min, x_max, count)
    z0 = math.exp(-0.5 * beta) / (1.0 - math.exp(-beta))
    accumulator = 0.0
    tail = 0.0
    for n in range(n_max):
        energy = n + 0.5
        momentum = mp.sqrt(2 * (energy + epsilon))
        zeta = 1j * momentum / alpha
        pref = (
            mp.sqrt(1 / (2 * mp.pi ** 2 * momentum))
            * (2 * b) ** (-zeta)
            * mp.gamma(mp.mpf("0.5") - zeta)
            / mp.gamma(-2 * zeta)
        )
        continuum = np.empty(count, dtype=complex)
        for index, point in enumerate(grid):
            argument = 2 * b * mp.e ** (-alpha * (mp.mpf(point) - origin))
            continuum[index] = complex(pref * mp.besselk(zeta, argument / 2))
        norm = math.pi ** -0.25 / math.sqrt(2 ** n * math.factorial(n))
        reactant = norm * np.exp(-0.5 * grid * grid) * eval_hermite(n, grid)
        integrate = getattr(np, "trapezoid", None)
        if integrate is None:
            integrate = np.trapz
        overlap = integrate(reactant * continuum, grid)
        weight = math.exp(-beta * energy) / z0
        piece = weight * abs(overlap) ** 2
        accumulator += piece
        tail = piece
    rate = 2.0 * math.pi * delta * delta * accumulator
    tail_rate = 2.0 * math.pi * delta * delta * tail
    return rate, tail_rate


def main():
    spin = [stationary_phase(beta, epsilon) for beta, epsilon in (
        (2.0, 0.0),
        (4.0, 0.0),
        (8.0, 0.0),
        (4.0, 0.5),
        (4.0, 4.0),
    )]
    spin.append(stationary_phase(4.0, 0.0, hbar=0.7))
    marcus_rows = [marcus(beta, 0.0, 2.0, 0.05) for beta in (0.2, 0.05)]
    stick_sigma = (0.15, 0.25, 0.4)
    sticks = [smoothed_stick(4.0, 0.05, 2.0, 24, sigma) for sigma in stick_sigma]
    dvr_check, _z, _occupied = dvr_rate(harmonic_surfaces(1.0), 4.0, 0.05, 24.0, 600, 0.25, 16.0)
    stick_centre = smoothed_stick(4.0, 0.05, 2.0, 24, 0.25)
    anharmonic = []
    for epsilon, window in ((0.0, (-2.0, 18.0)), (20.0, (-8.0, 14.0))):
        fine, tail = whittaker_rate(epsilon, 3.0, 0.01, 10, 900, window[0], window[1])
        coarse, _tail = whittaker_rate(epsilon, 3.0, 0.01, 8, 500, window[0], window[1])
        pieces = [abs(fine - coarse), tail]
        if epsilon == 0.0:
            dvr, _z, _occupied = dvr_rate(predissociation(0.0), 3.0, 0.01, 40.0, 900, 0.08, 20.0)
            pieces.append(abs(fine - dvr))
        anharmonic.append({
            "epsilon": epsilon,
            "beta": 3.0,
            "delta": 0.01,
            "rate": fine,
            "bar": float(sum(pieces)),
            "model": "Richardson and Thoss, J. Chem. Phys. 141, 074106 (2014), Eqs. 23-24",
        })
    payload = {
        "spin_boson": spin,
        "marcus": marcus_rows,
        "stick_density": {
            "beta": 4.0,
            "sigma": list(stick_sigma),
            "rates": sticks,
            "bar": float(max(sticks) - min(sticks)),
            "note": "smoothed Franck-Condon stick spectrum, not the instanton",
        },
        "dvr_self_check": {
            "franck_condon": stick_centre,
            "dvr": dvr_check,
            "difference": abs(dvr_check - stick_centre),
        },
        "anharmonic": anharmonic,
    }
    if abs(dvr_check - stick_centre) > 0.02 * abs(stick_centre):
        raise SystemExit(f"DVR self-check failed: {dvr_check} vs {stick_centre}")
    json.dump(payload, sys_stdout(), indent=2)
    sys_stdout().write("\n")
    for row in anharmonic:
        sys_stdout().write(
            "# anharmonic {epsilon} {rate:.16e} {bar:.16e}\n".format(**row)
        )


def sys_stdout():
    import sys
    return sys.stdout


if __name__ == "__main__":
    main()
