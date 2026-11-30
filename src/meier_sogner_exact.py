"""
Semi-analytic value of the Meier-Soegner rule in the Poisson embedding
(points on [0,1] x [0,inf), intensity dt dx).

Rule: for t <= alpha stop at the first atom (t, x) with x < min(b/(1-t), Y),
where Y is the lowest atom of [0, alpha] lying above b/(1-t) (equivalently: the
atom is a relative best and x < b/(1-t)); for t > alpha stop at the first atom
with x < c/(1-t).

Derivation (independent of the authors' Mathematica file):
  * Y has P(Y > y) = exp(-S1(y)),  S1(y) = int_0^alpha (y - b/(1-t))^+ dt, y > b.
  * Given Y = y, phase-1 stops happen at rate m(t) = min(b/(1-t), y); the loss
    of stopping at (t, x) is 1 + (1-t) x (relative rank 1).
  * Given Y = y and no stop before alpha, the phase-1 atoms are one atom at y
    plus a Poisson process with intensity dt dx on [0, alpha] x (y, inf).
  * From time alpha the memoryless rule with scaled threshold c has expected
    loss A(c) + sum_j kappa_c(z_j), z_j = (1 - alpha) x_j.
"""
import math

import numpy as np
from scipy.integrate import quad


def A_of(c):
    return 1.0 + 0.5 * c + 1.0 / (c * c - 1.0)


def kap(z, b):
    return 1.0 - z / (b + 1.0) if z <= b else (b / z) ** b / (b + 1.0)


def kint0(z, b):
    if z <= b:
        return z - z * z / (2.0 * (b + 1.0))
    base = b - b * b / (2.0 * (b + 1.0))
    return base + b ** b / (b + 1.0) * (z ** (1.0 - b) - b ** (1.0 - b)) / (1.0 - b)


def ktail(z, b):
    total = b - b * b / (2.0 * (b + 1.0)) + b / ((b + 1.0) * (b - 1.0))
    return total - kint0(z, b)


def ms_value(alpha, b, c, eps=1e-11):
    def sstar(y):
        return 1.0 - b / y

    def F1(t, y):
        s = sstar(y)
        if t <= s:
            return -b * math.log(1.0 - t)
        return b * math.log(y / b) + y * (t - s)

    def S1(y):
        a = min(alpha, sstar(y))
        return y * a + b * math.log(1.0 - a)

    def dens(y):
        return math.exp(-S1(y)) * min(alpha, sstar(y))

    def E1(y):  # E[loss; stop before alpha | Y = y]
        s = sstar(y)

        def f(t):
            m = min(b / (1.0 - t), y)
            return math.exp(-F1(t, y)) * (m + 0.5 * (1.0 - t) * m * m)
        pts = [s] if 0.0 < s < alpha else None
        return quad(f, 0.0, alpha, points=pts, epsabs=eps, epsrel=eps, limit=200)[0]

    def integrand(y):
        z = (1.0 - alpha) * y
        tail = A_of(c) + kap(z, c) + alpha / (1.0 - alpha) * ktail(z, c)
        return dens(y) * (E1(y) + math.exp(-F1(alpha, y)) * tail)

    ybreak = b / (1.0 - alpha)   # S1 changes form here
    v = quad(integrand, b, ybreak, epsabs=eps, epsrel=eps, limit=200)[0]
    # beyond ybreak the density decays like exp(-alpha*y); integrate piecewise up
    # to ybreak + 60/alpha (the remainder is below e^{-60})
    edges = np.linspace(ybreak, ybreak + 60.0 / alpha, 61)
    for lo, hi in zip(edges[:-1], edges[1:]):
        v += quad(integrand, lo, hi, epsabs=eps, epsrel=eps, limit=200)[0]
    return v


if __name__ == "__main__":
    print("Meier-Soegner parameters (0.34328, 1.82571, 2.0):",
          f"{ms_value(0.34328, 1.82571, 2.0):.7f}")
    # second parameter point, compared with Monte Carlo (poisson_core rule 1)
    print("alpha=0.2, b=1.5, c=2.2:", f"{ms_value(0.2, 1.5, 2.2):.7f}")
    # Tamaki-type b = c case reported as 2.33044 / 2.33045 for alpha = 0.42, b = c = 1.95
    print("alpha=0.42, b=c=1.95:", f"{ms_value(0.42, 1.95, 1.95):.7f}")
    from scipy.optimize import minimize
    res = minimize(lambda p: ms_value(p[0], p[1], p[2]), [0.34, 1.83, 2.0],
                   method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10})
    print("optimum over (alpha, b, c):", res.x, f"{res.fun:.7f}")
