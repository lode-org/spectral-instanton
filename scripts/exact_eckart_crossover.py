"""Independent exact Eckart rates through the crossover.

The thermal reference is an mpmath quadrature of the exact Eckart
transmission. It does not call the Rust rate and it does not evaluate the
uniform connection. The comparison driver is `si-uniform-crossover`.

Normalization: `V‡ = 1`, `hbar = 1`, opacity `gamma = 12`. A row is one
`T/Tc` in `[0.7, 1.3]`. `b = Tc/T = beta/beta_c`. `--opacity` and `--ratios`
choose others.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mpmath import mp


mp.dps = 80
GAMMA = mp.mpf(12)
# Endpoints 0.7 and 1.3, the crossover, and the tenths between them.
RATIOS = tuple(mp.mpf(n) / 10 for n in range(7, 14))


def barrier_shape(asymptote):
    return 2 - asymptote + 2 * mp.sqrt(1 - asymptote)


def length_of(asymptote):
    return GAMMA / (mp.pi * mp.sqrt(barrier_shape(asymptote)))


def beta_c_of(asymptote):
    length = length_of(asymptote)
    return mp.pi * length * (1 + 1 / mp.sqrt(1 - asymptote))


def transmission(asymptote, energy):
    """Exact Eckart transmission, as in `certify/beyond_rpi_scoreboard.py`."""
    if energy <= asymptote:
        return mp.mpf(0)
    length = length_of(asymptote)
    delta = mp.sqrt((GAMMA / mp.pi) ** 2 - mp.mpf(1) / 4)
    left = length * mp.sqrt(energy)
    right = length * mp.sqrt(energy - asymptote)
    total = 2 * mp.pi * (left + right)
    difference = 2 * mp.pi * (left - right)
    langer = 2 * mp.pi * delta
    return (mp.cosh(total) - mp.cosh(difference)) / (mp.cosh(total) + mp.cosh(langer))


def thermal_exact(asymptote, beta):
    """`κ` such that classical TST tends to 1: `β ∫ e^{β(1-E)} P(E) dE`."""

    def integrand(energy):
        return beta * mp.exp(beta * (1 - energy)) * transmission(asymptote, energy)

    midpoint = (asymptote + 1) / 2
    return mp.quad(integrand, [asymptote, midpoint, 1, 2, mp.inf])


def emit_reference(path: Path):
    lines = ["barrier\tratio_T_over_Tc\tb\tbeta_c\texact_ln_kappa"]
    for name, asymptote in (("symmetric", mp.mpf(0)), ("asymmetric", mp.mpf("0.25"))):
        beta_c = beta_c_of(asymptote)
        for ratio in RATIOS:
            beta = beta_c / ratio
            exact = thermal_exact(asymptote, beta)
            exact_ln = mp.log(exact)
            lines.append(
                "\t".join(
                    [
                        name,
                        mp.nstr(ratio, 8),
                        mp.nstr(beta / beta_c, 16),
                        mp.nstr(beta_c, 16),
                        mp.nstr(exact_ln, 25),
                    ]
                )
            )
            print(f"{name}\tT/Tc={mp.nstr(ratio, 4)}\texact_ln={mp.nstr(exact_ln, 18)}")
    path.write_text("\n".join(lines) + "\n")


def compare(reference: Path, rust_log: Path):
    exact = {}
    for line in reference.read_text().splitlines()[1:]:
        parts = line.split("\t")
        exact[(parts[0], parts[1])] = parts
    print(
        "barrier\tratio\texact_ln\tuniform_ln\tuniform_minus_exact\t"
        "instanton_ln\tinstanton_minus_exact\trpi_pc_ln\trpi_pc_minus_exact"
    )
    for line in rust_log.read_text().splitlines():
        if not line.startswith("row\t"):
            continue
        parts = line.split("\t")
        key = (parts[1], parts[2])
        ref = exact[key]
        exact_ln = mp.mpf(ref[4])

        def gap(text):
            if text == "refused":
                return "refused", "refused"
            value = mp.mpf(text)
            return mp.nstr(value, 18), mp.nstr(value - exact_ln, 10)

        uniform, uniform_gap = gap(parts[3])
        instanton, instanton_gap = gap(parts[4])
        rpi, rpi_gap = gap(parts[5])
        print(
            "\t".join(
                [
                    parts[1],
                    parts[2],
                    mp.nstr(exact_ln, 18),
                    uniform,
                    uniform_gap,
                    instanton,
                    instanton_gap,
                    rpi,
                    rpi_gap,
                ]
            )
        )


def main():
    global GAMMA, RATIOS
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--rust-log", type=Path)
    parser.add_argument("--opacity", type=mp.mpf, default=GAMMA)
    parser.add_argument("--ratios", type=mp.mpf, nargs="+", default=RATIOS)
    args = parser.parse_args()
    GAMMA, RATIOS = args.opacity, args.ratios
    if args.rust_log is None:
        emit_reference(args.reference)
    else:
        compare(args.reference, args.rust_log)


if __name__ == "__main__":
    main()
