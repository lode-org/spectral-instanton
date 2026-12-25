"""Exact golden-rule rate of the Debye spin-boson bath in 30 digits.

Prints ln(k / k_cl) for the table in src/spin_boson.rs. The traces are written with
cosh and sinh instead of the exponentials of the Rust code, the contour runs through
the classical crossing time, which is not stationary, and the integral is the
trapezoidal rule, which converges exponentially for this integrand.
"""

from mpmath import cosh, exp, ln, mp, mpc, mpf, pi, sinh, sqrt, tan

mp.dps = 30


def log_ratio(modes, bias, cold, lam):
    """Bias is epsilon / lambda, cold is beta w_c and lam is beta lambda. beta = 1."""
    lam, epsilon = mpf(lam), mpf(bias) * mpf(lam)
    omega = [mpf(cold) * tan((j + mpf(1) / 2) * pi / (2 * modes)) for j in range(modes)]
    factor = [lam / modes / w for w in omega]

    def f(z):
        trace = sum(
            S * (cosh(w * (mpf(1) / 2 - z)) - cosh(w / 2)) / sinh(w / 2)
            for w, S in zip(omega, factor)
        )
        return epsilon * z + trace

    s = mpf(1) / 2 - mpf(bias) / 2
    # The width of the Gaussian that the classical bath gives.
    width = 1 / sqrt(2 * lam)
    step = width / 40
    classical = sqrt(pi / lam) * exp(-((lam - epsilon) ** 2) / (4 * lam))
    return ln(time_integral(f, s, step) / classical)


def time_integral(f, s, step):
    """Trapezoidal rule until the integrand has fallen by 28 digits."""
    first = exp(f(s))
    total, k = first, 0
    while True:
        k += 1
        value = exp(f(mpc(s, -k * step)))
        total += 2 * value.real
        if abs(value) < abs(first) * mpf(10) ** -28:
            return total * step


if __name__ == "__main__":
    # The bath of the paper at 300 K: 40 and 10 kcal/mol, 500 cm^-1.
    kt = mpf("3.1668115634556e-6") * 300
    kcal = 1 / mpf("627.5094740631")
    cm = mpf("4.556335252912e-6")
    paper = (12, mpf(1) / 4, 500 * cm / kt, 40 * kcal / kt)
    for case in (
        paper,
        (12, 0, paper[2], paper[3]),
        (12, mpf(1), paper[2], paper[3]),
        (12, mpf(5) / 4, paper[2], paper[3]),
        (24, mpf(1) / 4, paper[2], paper[3]),
        (12, mpf(1) / 4, 3 * paper[2], 3 * paper[3]),
        (12, mpf(1) / 4, mpf(1) / 100, mpf(20)),
    ):
        print(*(mp.nstr(mpf(x), 18) for x in (*case, log_ratio(*case))))
