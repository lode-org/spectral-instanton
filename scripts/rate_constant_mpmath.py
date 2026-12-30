#!/usr/bin/env python3
"""High-precision harmonic rate constants of two model reactions.

H + H2 on a Sato (LEPS) surface: an atom, a linear reactant and a linear
saddle. The rearrangement of four Lennard-Jones atoms: a unimolecular reaction
with a nonlinear reactant and saddle. The values are the references of the
tests of `workflow::rate_constant`, with the quantum rotation and with the
classical one. The sums over the rotational levels of H2, D2 and HD are those of
`workflow::rotor`.
"""

from itertools import combinations, product

import mpmath as mp

mp.mp.dps = 40

BOHR_CM = mp.mpf("0.529177210903e-8")
TIME_S = mp.mpf("2.4188843265857e-17")
KB = mp.mpf("3.1668115634556e-6")
AMU = mp.mpf("1822.8885")


def leps(r):
    depth, steep, r0, sato = map(mp.mpf, ("0.1745", "1.03", "1.4", "0.14"))
    coulomb, exchange = [], []
    for distance in r:
        e = mp.exp(-steep * (distance - r0))
        singlet = depth * (e * e - 2 * e) * (1 + sato)
        triplet = depth * (e * e + 2 * e) * (1 - sato) / 2
        coulomb.append((singlet + triplet) / 2)
        exchange.append((singlet - triplet) / 2)
    a, b, c = exchange
    root = mp.sqrt(((a - b) ** 2 + (b - c) ** 2 + (a - c) ** 2) / 2)
    return (mp.fsum(coulomb) - root) / (1 + sato)


def lennard_jones(r):
    depth, size = mp.mpf("0.01"), mp.mpf(3)
    return mp.fsum(4 * depth * ((size / d) ** 12 - (size / d) ** 6) for d in r)


def distances(x):
    return [
        mp.sqrt(mp.fsum((x[3 * i + k] - x[3 * j + k]) ** 2 for k in range(3)))
        for i, j in combinations(range(len(x) // 3), 2)
    ]


def frequencies(potential, x, mass, zeros):
    """Vibrations of one species of equal masses, and its unstable modes."""
    n = len(x)
    hessian = mp.matrix(n)
    for i in range(n):
        for j in range(i, n):
            order = [0] * n
            order[i] += 1
            order[j] += 1
            value = mp.diff(lambda *y: potential(distances(y)), tuple(x), tuple(order))
            hessian[i, j] = hessian[j, i] = value / mass
    values = sorted(mp.eigsy(hessian, eigvals_only=True), key=abs)
    assert abs(values[zeros - 1]) < mp.mpf("1e-12") * abs(values[zeros])
    kept = values[zeros:]
    return [mp.sqrt(v) for v in kept if v > 0], [v for v in kept if v < 0]


def levels(y, first=0, step=1):
    """Sum over J = first, first + step, ... at beta B = y."""
    last = int(mp.sqrt(100 / y)) + 10
    return mp.fsum(
        (2 * j + 1) * mp.exp(-y * j * (j + 1)) for j in range(first, last, step)
    )


def mixed(y, even_share, gas):
    """Two equal nuclei, scaled to 1 / y in the heat. `even_share` is the part of the
    nuclear states with even J."""
    even, odd = levels(y, 0, 2), levels(y, 1, 2)
    return 2 * {
        "normal": 1 / (even_share / even + (1 - even_share) / odd),
        "equilibrium": even_share * even + (1 - even_share) * odd,
        "even": even,
        "odd": odd,
    }[gas]


def log_partition(freqs, x, mass, beta, linear, rotation="classical"):
    """Vibrations and rotation, without the symmetry number."""
    value = -mp.fsum(mp.log(2 * mp.sinh(beta * w / 2)) for w in freqs)
    atoms = len(x) // 3
    c = [mp.fsum(x[k::3]) / atoms for k in range(3)]
    inertia = mp.matrix(3)
    for atom in range(atoms):
        y = [x[3 * atom + k] - c[k] for k in range(3)]
        for a in range(3):
            for b in range(3):
                square = mp.fsum(v * v for v in y) if a == b else 0
                inertia[a, b] += mass * (square - y[a] * y[b])
    moments = sorted(mp.eigsy(inertia, eigvals_only=True))
    if linear:
        y = beta / (2 * moments[2])
        return value + mp.log({
            "classical": lambda: 1 / y,
            "quantum": lambda: levels(y),
            "normal H2": lambda: mixed(y, mp.mpf(1) / 4, "normal"),
        }[rotation]())
    value += (mp.log(mp.pi) + mp.fsum(mp.log(2 * m / beta) for m in moments)) / 2
    if rotation == "classical":
        return value
    a, b, c = (1 / (2 * m) for m in moments)
    return value + beta / 12 * (2 * (a + b + c) - b * c / a - c * a / b - a * b / c)


def report(name, x, barrier, rows):
    print(name)
    print("  saddle (bohr):", [mp.nstr(v, 20) for v in x])
    print("  barrier (hartree):", mp.nstr(barrier, 20))
    for temperature, rotation, value in rows:
        print(f"  {temperature} K, {rotation} rotation: ln k = {mp.nstr(value, 18)}")


def atom_and_diatomic():
    mass = mp.mpf("1.00782503") * AMU
    r_ts = mp.findroot(lambda r: mp.diff(lambda s: leps([s, 2 * s, s]), r), mp.mpf("1.8"))
    r_h2 = mp.mpf("1.4")
    far = mp.mpf(10) ** 6
    saddle = [0, 0, 0, 0, 0, r_ts, 0, 0, 2 * r_ts]
    h2 = [0, 0, 0, 0, 0, r_h2]
    freqs, unstable = frequencies(leps, saddle, mass, 5)
    assert len(unstable) == 1 and len(freqs) == 3
    freqs_h2, unstable = frequencies(lambda r: leps([r[0], far, far]), h2, mass, 5)
    assert not unstable
    barrier = leps([r_ts, 2 * r_ts, r_ts]) - leps([r_h2, far, far])
    rows = []
    for rotation, temperature in product(("quantum", "classical"), (300, 200)):
        beta = 1 / (KB * temperature)
        reduced = mass * 2 / 3
        of_h2 = "normal H2" if rotation == "quantum" else rotation
        rows.append((temperature, rotation, mp.fsum([
            # Two ends of H2, and the degeneracies 2 / (2 · 1).
            mp.log(2),
            -mp.log(2 * mp.pi * beta) - beta * barrier,
            log_partition(freqs, saddle, mass, beta, True, rotation),
            -log_partition(freqs_h2, h2, mass, beta, True, of_h2),
            mp.mpf(3) / 2 * mp.log(2 * mp.pi * beta / reduced),
            3 * mp.log(BOHR_CM) - mp.log(TIME_S),
        ])))
    report("H + H2, LEPS", saddle, barrier, rows)


def four_atoms():
    mass = 4 * AMU

    def rhombus(a, b):
        return [a, 0, 0, -a, 0, 0, 0, b, 0, 0, -b, 0]

    def energy(a, b):
        return lennard_jones(distances(rhombus(a, b)))

    a, b = mp.findroot(
        lambda a, b: [mp.diff(energy, (a, b), (1, 0)), mp.diff(energy, (a, b), (0, 1))],
        (mp.mpf("1.65"), mp.mpf("2.9")),
    )
    saddle = rhombus(a, b)
    s = 3 * mp.mpf(2) ** (mp.mpf(1) / 6) / mp.sqrt(8)
    well = [s, s, s, s, -s, -s, -s, s, -s, -s, -s, s]
    freqs, unstable = frequencies(lennard_jones, saddle, mass, 6)
    assert len(unstable) == 1
    freqs_well, unstable = frequencies(lennard_jones, well, mass, 6)
    assert not unstable
    barrier = energy(a, b) - lennard_jones(distances(well))
    rows = []
    for rotation, temperature in product(("quantum", "classical"), (300, 200)):
        beta = 1 / (KB * temperature)
        rows.append((temperature, rotation, mp.fsum([
            # Symmetry numbers 12 and 4.
            mp.log(3),
            -mp.log(2 * mp.pi * beta) - beta * barrier,
            log_partition(freqs, saddle, mass, beta, False, rotation),
            -log_partition(freqs_well, well, mass, beta, False, rotation),
            -mp.log(TIME_S),
        ])))
    report("Four Lennard-Jones atoms", saddle, barrier, rows)


def rotors():
    """`ln` of the rotational partition function over the classical one."""
    print("Rotors, at beta B:")
    for y in map(mp.mpf, ("0.01", "0.3", "1.5", "40")):
        parts = [("every J", levels(y))]
        for name, share in (("H2", mp.mpf(1) / 4), ("D2", mp.mpf(2) / 3)):
            para, ortho = ("even", "odd") if share < 0.5 else ("odd", "even")
            for gas in ("normal", "equilibrium", para, ortho):
                label = {para: "para", ortho: "ortho"}.get(gas, gas)
                parts.append((f"{name} {label}", mixed(y, share, gas)))
        for name, value in parts:
            print(f"  {mp.nstr(y, 4)} {name}: {mp.nstr(mp.log(value * y), 17)}")


if __name__ == "__main__":
    rotors()
    atom_and_diatomic()
    four_atoms()
