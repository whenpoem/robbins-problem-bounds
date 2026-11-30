"""
Check of the terminal value W used in the dual bound.

For a fixed configuration z (scaled positions), the relaxed problem has cost
1 + #{z_j e^{-s} < y} + y for stopping at an arrival (s, y).  relaxed_value()
solves w'(s) = int (w - cost)^+ dy backwards.  Here the threshold rule
"stop at the first arrival whose cost is below w(s)" is simulated directly; its
mean cost must reproduce w(0) (that rule is optimal for the relaxed problem, and
its value is what the ODE computes).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_bound import relaxed_value, relaxed_rate, terminal_lower_bound  # noqa: E402


def w_path(z, S=10.0, h=0.01):
    n = len(z)
    ss = np.arange(0.0, S + 1e-12, h)
    w = np.empty_like(ss)
    w[-1] = terminal_lower_bound(z, n, S)
    for i in range(len(ss) - 1, 0, -1):
        s, hh, wi = ss[i], h, w[i]
        k1 = relaxed_rate(wi, s, z, n)
        k2 = relaxed_rate(wi - 0.5 * hh * k1, s - 0.5 * hh, z, n)
        k3 = relaxed_rate(wi - 0.5 * hh * k2, s - 0.5 * hh, z, n)
        k4 = relaxed_rate(wi - hh * k3, s - hh, z, n)
        w[i - 1] = wi - hh * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return ss, w


def simulate(z, ss, w, n_paths, rng):
    S = ss[-1]
    ymax = w.max()                      # an arrival with y >= w(s) - 1 never stops
    costs = np.empty(n_paths)
    for p in range(n_paths):
        s = 0.0
        while True:
            s += rng.exponential(1.0 / ymax)
            if s >= S:
                costs[p] = np.interp(S, ss, w)       # terminal value used by the ODE
                break
            y = ymax * rng.random()
            c = 1.0 + np.searchsorted(z * math.exp(-s), y) + y
            if c < np.interp(s, ss, w):
                costs[p] = c
                break
    return costs


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    for rho in [0.5, 2.0, 6.0]:
        z = np.sort(rng.uniform(0, 6, rng.poisson(6 * rho)))
        ss, w = w_path(z)
        c = simulate(z, ss, w, 200000, rng)
        print(f"density {rho}: n={len(z)}  ODE w(0) = {w[0]:.5f}   relaxed_value = {relaxed_value(z, len(z), 10.0, 0.01):.5f}"
              f"   simulated threshold rule = {c.mean():.5f} +- {c.std() / math.sqrt(len(c)):.5f}")
