"""
Pilot scan of the two-component value approximation (dual_bound2.py), seed 2028,
plus (part "ka") a known-answer check of the same code with capped counts.
Output: results/dual_scan6.txt
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_bound2 import estimate_dual_W2  # noqa: E402
from dual_bound import estimate_dual_W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "dual_scan6.txt")

if __name__ == "__main__":
    estimate_dual_W2(n_paths=300, theta2=0.05)
    with open(OUT, "w", encoding="utf-8") as f:
        def out(s):
            print(s, flush=True)
            f.write(s + "\n")
            f.flush()
        out("two-component V-hat, pilot seed 2028, 4e4 paths, T=3.5, theta0=2.30, Htop=30")
        # identity check: theta2 = 0 must reproduce dual_path_W on the same seed
        r0 = estimate_dual_W(theta0=2.30, theta1=0.95, T=3.5, Htop=30.0, n_paths=4 * 10**4, seed=2028)
        r1 = estimate_dual_W2(theta0=2.30, theta1=0.95, theta2=0.0, n_paths=4 * 10**4, seed=2028)
        out(f"identity check (theta2=0): W {r0['lb']:.6f}  W2 {r1['lb']:.6f}")
        for th1, b2, th2 in [(0.95, 1.5, 0.05), (0.95, 1.5, 0.1), (0.95, 3.0, 0.05), (0.95, 3.0, 0.1),
                             (0.9, 3.0, 0.08), (0.9, 1.5, 0.08), (0.85, 3.0, 0.15)]:
            t = time.time()
            r = estimate_dual_W2(theta0=2.30, theta1=th1, b2=b2, theta2=th2, n_paths=4 * 10**4, seed=2028)
            out(f"theta1={th1} b2={b2} theta2={th2}: LB {r['lb']:.4f} +- {r['se']:.4f}  src {np.round(r['frac_src'], 3)}"
                f" bad {r['bad']}  ({time.time() - t:.0f}s)")
        out("known-answer check of dual_bound2 with capped counts (must stay below a_1 = 1.462488, a_2 = 1.654341)")
        for cap, th0, th1, th2, T in [(1, 1.75, 0.0, 0.1, 3.0), (1, 1.6, 0.1, 0.1, 1.0), (2, 1.75, 0.15, 0.05, 1.0),
                                      (2, 1.85, 0.1, 0.1, 1.0)]:
            r = estimate_dual_W2(theta0=th0, theta1=th1, b2=3.0, theta2=th2, T=T, cap=cap, n_paths=2 * 10**5,
                                 seed=2028 + cap)
            out(f"cap={cap} theta0={th0} theta1={th1} theta2={th2} T={T}: {r['lb']:.5f} +- {r['se']:.5f}")
