"""
Known-answer test of the W-terminal dual construction (dual_path_W).

With cap = m every count is replaced by min(count, m), so the construction
bounds the truncated problem A_m from below, whose exact limit values are
a_1 = 1.462488 and a_2 = 1.654341 (Gnedin-Carreira; a_1 reproduced by
a1_solver.py).  NO choice of parameters may give a bound above a_m beyond
Monte Carlo error.  The script searches over (theta0, theta1, T) for the largest
bound.  Output: results/dual_known_answer.txt
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_bound import estimate_dual_W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "dual_known_answer.txt")
EXACT = {1: 1.462488, 2: 1.654341}

if __name__ == "__main__":
    estimate_dual_W(n_paths=300, cap=1)
    grid = [(th0, th1, T) for T in (1.0, 3.0) for th0 in (1.4, 1.55, 1.75) for th1 in (0.0, 0.15, 0.4)]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("cap | theta0 | theta1 | T | bound | se | exact a_m | (bound - a_m)/se | bad\n")
        for m in (1, 2):
            best = (-1e9, None)
            for th0, th1, T in grid:
                t = time.time()
                r = estimate_dual_W(theta0=th0, theta1=th1, T=T, cap=m, n_paths=2 * 10**4,
                                    seed=3100 + 17 * m, Htop=30.0)
                z = (r["lb"] - EXACT[m]) / r["se"] if r["se"] > 0 else float("nan")
                s = (f"{m} | {th0} | {th1} | {T} | {r['lb']:.5f} | {r['se']:.5f} | {EXACT[m]} | {z:+.2f} | {r['bad']}"
                     f"   ({time.time() - t:.0f}s)")
                print(s, flush=True)
                f.write(s + "\n")
                f.flush()
                if r["lb"] > best[0]:
                    best = (r["lb"], s)
            f.write(f"largest bound for cap={m}: {best[1]}\n")
            print("largest:", best[1], flush=True)
