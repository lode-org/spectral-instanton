"""mpmath reference values for the fluctuation determinant of the CoupledWell.

The periodic orbit of ``doublewell::CoupledWell`` with ``v0 = 1`` and its
linearized motion are integrated over half a period by a Taylor method in 60
digits. Newton's method on the turning point closes the orbit. With
``B = Y_D(T)`` and ``C = Y_N'(T)`` at ``T = beta / 2``, the script prints

    -1/2 (2 ln 4 + ln|d det B / d lambda| + ln|det C|) + ln beta

where ``lambda`` is the eigenvalue of ``-d^2/dtau^2 + W``, so the derivative
takes the zero mode of time translation out of the odd sector. This is
``ColdRate::log_det`` without its time steps, their extrapolation and the
finite cosine series of its orbit.

"""

from __future__ import annotations

from mpmath import mp, mpf

mp.dps = 60
ORDER = 50
STEPS = 64

# The binary64 constants of the crate.
KB = mpf(3.1668115634556e-6)
MASS = mpf(1822.8885 * 1.00782503)
X0 = mpf(5)
SPRING = 8 / X0**2


# Where Newton's method starts: the turning points of the crate's orbits.
START = {
    450.0: (1.19154157, 0.19366509),
    300.0: (3.47475881, 2.01880239),
}


def product(a: list, b: list, n: int):
    """Coefficient ``n`` of the product of two power series."""
    return mp.fdot(a[: n + 1], b[n::-1])


def step(state: list, h):
    """One Taylor step of the orbit and of its three variational blocks.

    ``state`` holds pairs (value, velocity): x, y, then the columns
    ``D1, D2, N1, N2, L1, L2`` with two coordinates each. ``L`` is the
    derivative of ``D`` with respect to the eigenvalue.
    """
    series = [([q], [v]) for q, v in state]
    x, y = series[0][0], series[1][0]
    square, stretch = [], []
    curvature = {"xx": [], "xy": [], "yy": []}
    for n in range(ORDER):
        square.append(product(x, x, n))
        stretch.append(y[n] - square[n] / X0)
        one = 1 if n == 0 else 0
        cubic = [4 * (3 * square[n] / X0**2 - one) / X0**2]
        cubic.append(SPRING * (4 * square[n] / X0**2 - 2 * stretch[n] / X0))
        curvature["xx"].append((cubic[0] + cubic[1]) / MASS)
        curvature["xy"].append(-2 * SPRING * x[n] / X0 / MASS)
        curvature["yy"].append(SPRING * one / MASS)
        well = [4 * (s / X0**2 - (1 if i == 0 else 0)) / X0**2 for i, s in enumerate(square)]
        pull = [-2 * SPRING * t / X0 for t in stretch]
        force = [
            product([a + b for a, b in zip(well, pull)], x, n) / MASS,
            SPRING * stretch[n] / MASS,
        ]
        for column in range(6):
            first = series[2 + 2 * column][0]
            second = series[3 + 2 * column][0]
            top = product(curvature["xx"], first, n) + product(curvature["xy"], second, n)
            low = product(curvature["xy"], first, n) + product(curvature["yy"], second, n)
            if column >= 4:
                top -= series[2 + 2 * (column - 4)][0][n]
                low -= series[3 + 2 * (column - 4)][0][n]
            force += [top, low]
        for (value, velocity), acceleration in zip(series, force):
            value.append(velocity[n] / (n + 1))
            velocity.append(acceleration / (n + 1))
    return [
        (mp.polyval(value[::-1], h), mp.polyval(velocity[::-1], h)) for value, velocity in series
    ]


def propagate(turning, half):
    zero, one = mpf(0), mpf(1)
    state = [(turning[0], zero), (turning[1], zero)]
    state += [(zero, one), (zero, zero), (zero, zero), (zero, one)]
    state += [(one, zero), (zero, zero), (zero, zero), (one, zero)]
    state += [(zero, zero)] * 4
    for _ in range(STEPS):
        state = step(state, half / STEPS)
    return state


def determinant(a, b, c, d):
    return a * d - b * c


def log_det(temperature: float):
    # The crate forms beta in binary64, so the reference uses the same number.
    beta = mpf(1.0 / (3.1668115634556e-6 * temperature))
    half = beta / 2
    turning = [mpf(q) for q in START[temperature]]
    for _ in range(20):
        state = propagate(turning, half)
        residual = [state[0][1], state[1][1]]
        n = [state[6 + i][1] for i in range(4)]
        jacobian = determinant(n[0], n[2], n[1], n[3])
        change = [
            determinant(residual[0], n[2], residual[1], n[3]) / jacobian,
            determinant(n[0], residual[0], n[1], residual[1]) / jacobian,
        ]
        turning = [t - c for t, c in zip(turning, change)]
        if max(abs(c) for c in change) < mpf(10) ** (-40):
            break
    else:
        raise ArithmeticError(f"no orbit at {temperature} K")
    if state[0][0] * turning[0] > 0:
        raise ArithmeticError(f"the orbit at {temperature} K does not cross the barrier")
    d = [state[2 + i][0] for i in range(4)]
    el = [state[10 + i][0] for i in range(4)]
    odd = determinant(el[0], d[2], el[1], d[3]) + determinant(d[0], el[2], d[1], el[3])
    return mp.log(beta) - (2 * mp.log(4) + mp.log(abs(odd)) + mp.log(abs(jacobian))) / 2


if __name__ == "__main__":
    for kelvin in START:
        print(kelvin, "K", mp.nstr(log_det(kelvin), 30))
