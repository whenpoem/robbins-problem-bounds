"""
Checks of relaxed_rigorous.py (research log round 12).

1. The closed-form step integral against direct numerical integration of
   exp(-h m(w)), with m(w) computed from its definition (sum over the gaps
   between decayed points), on random configurations, with and without a cap.
2. The step integral is at least b - h F(b) (F from dual_bound.relaxed_rate).
3. The rigorous value on uniform grids h = 0.01 ... 0.0005 stays below the RK4
   value (h = 0.001, no margin) and approaches it, on dense configurations of
   the size met at T = 3.5 and T = 4 (Poisson with intensity e^T - 1 on (0, Htop)).
Output: printed, and results/relaxed_rigorous_check.txt
"""
import math
import os
import sys
import time

import numpy as np
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from relaxed_rigorous import step_integral, relaxed_value_rig, uniform_grid  # noqa: E402
from dual_bound import relaxed_rate, relaxed_value  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "relaxed_rigorous_check.txt")


def m_direct(w, d, cap):
    """|{y >= 0 : 1 + min(C(y), cap) + y < w}| from the definition."""
    edges = np.concatenate([[0.0], d, [np.inf]])
    tot = 0.0
    for j in range(len(d) + 1):
        c = min(j, cap)
        lo, hi = edges[j], edges[j + 1]
        top = min(hi, w - 1.0 - c)
        if top > lo:
            tot += top - lo
    return tot


def step_direct(b, h, d, cap):
    ds = [0.0] + list(d)
    pts = [1.0]
    for j in range(len(d) + 1):
        c = min(j, cap)
        pts.append(1.0 + c + ds[j])
        if j < len(d):
            pts.append(1.0 + c + ds[j + 1])
    pts = sorted(set(p for p in pts if 0.0 < p < b))
    val, err = quad(lambda w: math.exp(-h * m_direct(w, d, cap)), 0.0, b, points=pts or None,
                    limit=4000, epsabs=1e-13, epsrel=1e-13)
    return val


def main():
    rng = np.random.default_rng(12)
    lines = []
    worst = 0.0
    worst_ineq = 0.0
    for trial in range(300):
        n = int(rng.integers(0, 25))
        z = np.sort(rng.uniform(0, 8, n))
        s = rng.uniform(0, 3)
        es = math.exp(-s)
        cap = int(rng.choice([1, 2, 3, 1 << 30]))
        h = float(rng.choice([0.5, 0.05, 0.005]))
        b = float(rng.uniform(0.5, 1.0 + min(n, cap) + 3.0))
        a = step_integral(b, h, z, es, n, cap)
        c = step_direct(b, h, z * es, cap)
        worst = max(worst, abs(a - c))
        lin = b - h * relaxed_rate(b, s, z, n, cap)
        worst_ineq = min(worst_ineq, a - lin)
    lines.append(f"closed-form step integral vs quad, 300 random cases: max |diff| = {worst:.2e}")
    lines.append(f"min of (step integral - (b - h F(b))) over the same cases: {worst_ineq:.3e} (must be >= 0)")
    print(lines[-2]); print(lines[-1])

    for T, Htop in ((3.5, 30.0), (4.0, 30.0), (4.0, 50.0)):
        lam = math.exp(T) - 1.0
        for rep in range(3):
            n = rng.poisson(lam * Htop)
            z = np.sort(rng.uniform(0, Htop, n))
            t = time.time()
            ref = relaxed_value(z, n, 10.0, 0.001, 1 << 30)
            tref = time.time() - t
            row = f"T={T} Htop={Htop} n={n}: RK4(h=0.001) w(0) = {ref:.5f} ({tref:.2f}s);"
            for h in (0.01, 0.002, 0.0005, 0.0001):
                t = time.time()
                r = relaxed_value_rig(z, n, uniform_grid(10.0, h), 1 << 30)
                row += f"  rig h={h}: {r - ref:+.4f} ({time.time() - t:.2f}s)"
            print(row)
            lines.append(row)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
