"""
Dual bound with time-dependent coefficient tables taken from the regression of
a rule's continuation value (research log round 14, hypothesis L3).

Vhat_k = theta0(u_k) + offset + theta1(u_k) * S_b(c_k), with (theta0, theta1)
the per-bin [1, S_b] fit of a coefficient file from policy_iteration.py
(interpolated between bin midpoints, constant outside).  The tables are fixed
before the dual paths are simulated, so the martingale is valid for any choice.
Combined settings of round 14 (H = 8, dt = 0.005, lam = 0.5, T = 4, Htop = 30),
pilot seed 5402, 204,800 paths per setting; compare with C_2.34_0.95 etc. in
results/dual_scan_v2.txt (same seed and H, hence paired).

Usage:  python scan_dual_tables.py COEF_JSON OFFSET [THETA1_SCALE]
Output: one line appended to results/dual_scan_tables.txt; per-path values to SCAN_DIR.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fast_process import disable_power_throttling  # noqa: E402

assert disable_power_throttling()
from dual_bound_v2 import run_dual_Rt_paths, default_grids  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "dual_scan_tables.txt")
SEED = 5402

if __name__ == "__main__":
    cf, offset = sys.argv[1], float(sys.argv[2])
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    with open(cf, encoding="utf-8") as f:
        C = json.load(f)
    ut = np.array([(q["lo"] + q["hi"]) / 2 for q in C["bins"]])
    th0 = np.array([q["beta2"][0] for q in C["bins"]]) + offset
    th1 = np.array([q["beta2"][1] for q in C["bins"]]) * scale
    t = time.time()
    best, mt, src, lev = run_dual_Rt_paths(1.9469, ut, th0, th1, 8.0, 4.0, 0.005, 0.5, 256, 800, SEED, 30.0,
                                           1 << 30, *default_grids())
    good = src >= 0
    x = best[good]
    row = (f"{os.path.basename(cf)} offset {offset:+.3f} theta1 scale {scale}: {x.mean():.5f} +- "
           f"{x.std(ddof=1) / math.sqrt(x.size):.5f}  M_T {mt[good].mean():+.3f}  terminal {np.mean(src[good] == 2):.4f}"
           f"  bad {int((~good).sum())}  ({time.time() - t:.0f}s)  tables: u {np.round(ut, 3).tolist()}, "
           f"theta0 {np.round(th0, 3).tolist()}, theta1 {np.round(th1, 3).tolist()}")
    print(row, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(row + "\n")
    d = os.environ.get("SCAN_DIR")
    if d:
        np.save(os.path.join(d, f"tables_{os.path.basename(cf)}_{offset:+.3f}_{scale}_{SEED}.npy"),
                np.where(good, best, np.nan))
