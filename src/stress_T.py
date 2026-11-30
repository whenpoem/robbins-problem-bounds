"""
Stress test of the final dual construction in the horizon T (pilot seed 2029):
the bound must stay below the upper bound 2.3076 for every T.
Output: results/dual_stress_T.txt
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_bound import estimate_dual_W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "dual_stress_T.txt")

if __name__ == "__main__":
    estimate_dual_W(n_paths=300, Htop=30.0)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("final parameters except T (theta0=2.30, theta1=0.95, Htop=30), 4e4 paths, seed 2029\n")
        for T in (3.5, 4.0, 4.5):
            t = time.time()
            r = estimate_dual_W(theta0=2.30, theta1=0.95, T=T, Htop=30.0, n_paths=4 * 10**4, seed=2029)
            s = (f"T={T}: LB {r['lb']:.4f} +- {r['se']:.4f}  M_T {r['MT']:.3f} +- {r['MT_se']:.3f}"
                 f"  src {np.round(r['frac_src'], 3)} bad {r['bad']}  ({time.time() - t:.0f}s)")
            print(s, flush=True)
            f.write(s + "\n")
            f.flush()
