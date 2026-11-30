"""
Pilot parameter scan for the dual lower bound (attempt 3, terminal W).
Pilot seed only; the final bound is computed on fresh seeds in run_lower_final.py.
Output: results/dual_scan.txt
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_bound import estimate_dual_W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                   sys.argv[1] if len(sys.argv) > 1 else "dual_scan.txt")


def A_of(b):
    return 1.0 + 0.5 * b + 1.0 / (b * b - 1.0)


if __name__ == "__main__":
    estimate_dual_W(n_paths=300)
    base = dict(b=1.9469, theta0=A_of(1.9469), theta1=1.0, H=6.0, T=2.0, dt=0.01)
    if len(sys.argv) > 1 and sys.argv[1] == "dual_scan2.txt":
        # second scan: smaller theta1, lower theta0, a few horizons
        variants = [dict(theta1=x, theta0=2.28) for x in (0.85, 0.8, 0.75, 0.7, 0.6)]
        variants += [dict(theta1=0.8, theta0=x) for x in (2.25, 2.31)]
        variants += [dict(theta1=0.8, theta0=2.28, T=t) for t in (1.5, 2.5, 3.0)]
    else:
        variants = [dict()]
        variants += [dict(T=t) for t in (1.75, 2.25, 2.5)]
        variants += [dict(dt=0.005)]
        variants += [dict(theta0=x) for x in (2.30, 2.28, 2.36)]
        variants += [dict(theta1=x) for x in (0.9, 0.95, 1.05)]
        variants += [dict(b=x, theta0=A_of(x)) for x in (1.8, 2.1)]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("pilot scan, 6e4 paths each, seed 2024; base " + str(base) + "\n")
        for v in variants:
            kw = dict(base)
            kw.update(v)
            t = time.time()
            r = estimate_dual_W(n_paths=6 * 10**4, seed=2024, **kw)
            s = (f"{v if v else 'base'} : LB {r['lb']:.4f} +- {r['se']:.4f}  M_T {r['MT']:.3f} +- {r['MT_se']:.3f}"
                 f"  src {np.round(r['frac_src'], 3)}  ({time.time() - t:.0f}s)")
            print(s, flush=True)
            f.write(s + "\n")
            f.flush()
