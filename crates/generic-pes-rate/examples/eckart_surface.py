"""0.0156 sech^2(x/0.9) + 0.02 y^2 in hartree and bohr for generic-pes-rate."""

import sys
from math import cosh, tanh

BARRIER, WIDTH, SPRING = 0.0156, 0.9, 0.04


def surface(x, y):
    """Energy, gradient and the rows of the Hessian."""
    t, s = tanh(x / WIDTH), cosh(x / WIDTH) ** -2
    return [
        BARRIER * s + 0.5 * SPRING * y**2,
        *(-2 * BARRIER / WIDTH * s * t, SPRING * y),
        *(2 * BARRIER / WIDTH**2 * s * (2 * t**2 - s), 0.0),
        *(0.0, SPRING),
    ]


for request in sys.stdin:
    geometries, coordinates = map(int, request.split())
    for _ in range(geometries):
        x, y = map(float, sys.stdin.readline().split())
        print(*surface(x, y))
    sys.stdout.flush()
