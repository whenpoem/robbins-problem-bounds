"""
Unit test for the exact compensator used in dual_bound.py.

For random window configurations the piecewise closed form
    G = int_0^H min(1 + n(y) + y - Vhat, theta1 * kappa_b(y)) dy
(with n(y) the number of configuration points below y) is compared with
adaptive numerical quadrature (scipy.integrate.quad, breakpoints at the
configuration points).  A wrong compensator would make M fail to be a
martingale and invalidate the lower bound.
"""
import os
import sys
import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_bound import crossing, kint            # noqa: E402
from poisson_core import kap, ktail              # noqa: E402


def G_closed(z, b, theta0, theta1, H, eu):
    n = len(z)
    S = sum(kap(v, b) for v in z)
    Vk = theta0 + theta1 * (S + (eu - 1.0) * ktail(H, b))
    G, lo, l = 0.0, 0.0, 0
    while True:
        hi = z[l] if l < n else H
        a = 1.0 + l - Vk
        ys = crossing(a, b, theta1, H)
        if ys <= lo:
            G += theta1 * kint(lo, H, b)
            break
        if ys >= hi:
            G += a * (hi - lo) + 0.5 * (hi * hi - lo * lo)
        else:
            G += a * (ys - lo) + 0.5 * (ys * ys - lo * lo) + theta1 * kint(ys, hi, b)
        if l >= n:
            break
        lo, l = hi, l + 1
    return G, Vk


def G_quad(z, b, theta1, H, Vk):
    def g(y):
        ny = np.searchsorted(z, y)
        return min(1.0 + ny + y - Vk, theta1 * kap(y, b))
    # breakpoints: configuration points, b, and the kinks of the min on each piece
    kinks = [crossing(1.0 + l - Vk, b, theta1, H) for l in range(len(z) + 1)]
    pts = list(z) + [b] + kinks
    pts = sorted(p for p in pts if 0 < p < H)
    return quad(g, 0.0, H, points=pts, limit=2000, epsabs=1e-11, epsrel=1e-11)[0]


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    worst = 0.0
    for trial in range(400):
        b = rng.uniform(1.3, 3.0)
        theta1 = rng.uniform(0.5, 1.5)
        theta0 = rng.uniform(1.5, 3.0)
        H = rng.choice([4.0, 6.0, 8.0])
        eu = np.exp(rng.uniform(0, 3))
        n = rng.poisson(H * (eu - 1) + rng.uniform(0, 3))
        z = np.sort(rng.uniform(0, H, n))
        Gc, Vk = G_closed(z, b, theta0, theta1, H, eu)
        Gq = G_quad(z, b, theta1, H, Vk)
        worst = max(worst, abs(Gc - Gq) / (1 + abs(Gq)))
    print(f"max relative discrepancy over 400 random configurations: {worst:.2e}")
    assert worst < 1e-8
    print("compensator test passed")
