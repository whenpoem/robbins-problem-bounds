"""
Validation of the martingale dual on the truncated problem A_1 (research log,
round 6): with the exact value function V_1 the dual bound must converge to
a_1 = 1.4624877 as the freezing step dt -> 0, and the martingale must have mean 0.
Uses dual_bound.dual_path (mode 1) with continued tracking after T.
Usage:  python test_dual_A1.py   (about 1 minute)
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_bound import a1_tables, estimate_dual  # noqa: E402

if __name__ == "__main__":
    tab = a1_tables()
    V0 = tab[0][-1]
    print(f"a_1 from the ODE solver: {V0:.7f}")
    estimate_dual(mode=1, n_paths=1000, tables=tab)
    for (T, dt) in [(4.0, 0.01), (4.0, 0.0025), (2.0, 0.01)]:
        t = time.time()
        r = estimate_dual(mode=1, H=6.0, T=T, T2=12.0, dt=dt, n_paths=2 * 10**5, tables=tab)
        print(f"T={T} dt={dt}: bound - a_1 = {r['lb'] - V0:+.6f} +- {r['se']:.6f}   "
              f"E[M] = {r['MT']:+.4f} +- {r['MT_se']:.4f}   src {np.round(r['frac_src'], 4)}"
              f"   ({time.time() - t:.0f}s)")
