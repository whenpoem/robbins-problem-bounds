"""
Third pilot scan for the dual lower bound: horizon T, theta1, sampling of the
points above the window at T (Htop).  Pilot seed 2025; output results/dual_scan3.txt
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_bound import estimate_dual_W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "dual_scan3.txt")

if __name__ == "__main__":
    estimate_dual_W(n_paths=300, Htop=30.0)
    base = dict(b=1.9469, theta0=2.28, theta1=0.75, H=6.0, T=3.0, dt=0.01, Htop=0.0)
    variants = [dict(), dict(Htop=30.0), dict(theta1=0.7), dict(theta1=0.8, Htop=30.0),
                dict(theta1=0.7, Htop=30.0), dict(T=3.5, Htop=30.0), dict(T=3.5, theta1=0.7, Htop=30.0),
                dict(dt=0.02, Htop=30.0)]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("pilot scan 3, 4e4 paths each, seed 2025; base " + str(base) + "\n")
        for v in variants:
            kw = dict(base)
            kw.update(v)
            t = time.time()
            r = estimate_dual_W(n_paths=4 * 10**4, seed=2025, **kw)
            s = (f"{v if v else 'base'} : LB {r['lb']:.4f} +- {r['se']:.4f}  M_T {r['MT']:.3f} +- {r['MT_se']:.3f}"
                 f"  src {np.round(r['frac_src'], 3)} bad {r['bad']}  ({time.time() - t:.0f}s)")
            print(s, flush=True)
            f.write(s + "\n")
            f.flush()
