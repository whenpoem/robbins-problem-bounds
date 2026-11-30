"""
Fifth pilot scan for the dual lower bound: theta1 close to 1 with the points
above the window sampled at T, several horizons.  Pilot seed 2027;
output results/dual_scan5.txt
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_bound import estimate_dual_W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "dual_scan5.txt")


def A_of(b):
    return 1.0 + 0.5 * b + 1.0 / (b * b - 1.0)


if __name__ == "__main__":
    estimate_dual_W(n_paths=300, Htop=30.0)
    base = dict(b=1.9469, theta0=2.28, theta1=0.95, H=6.0, T=3.0, dt=0.01, Htop=30.0, slope=0.0)
    variants = [dict(), dict(theta1=1.0), dict(theta1=0.95, T=3.5), dict(theta1=1.0, T=3.5),
                dict(theta1=0.95, theta0=2.31), dict(theta1=1.0, theta0=A_of(1.9469)),
                dict(theta1=0.95, T=2.5)]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("pilot scan 5, 4e4 paths each, seed 2027; base " + str(base) + "\n")
        for v in variants:
            kw = dict(base)
            kw.update(v)
            t = time.time()
            r = estimate_dual_W(n_paths=4 * 10**4, seed=2027, **kw)
            s = (f"{v if v else 'base'} : LB {r['lb']:.4f} +- {r['se']:.4f}  M_T {r['MT']:.3f} +- {r['MT_se']:.3f}"
                 f"  src {np.round(r['frac_src'], 3)} bad {r['bad']}  ({time.time() - t:.0f}s)")
            print(s, flush=True)
            f.write(s + "\n")
            f.flush()
