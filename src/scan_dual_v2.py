"""
Pilot scan for dual_bound_v2 (research log round 13): one configuration per
call, 204,800 paths on the pilot seed 5401 (the same seed for every
configuration, so configurations that share the window height H share the point
process and their per-path differences are paired).

Usage:  python scan_dual_v2.py NAME [SEED]     (NAME from CONFIGS below; SEED default 5401)
Round 14 added the reference-time parameter lam (dual_bound_v2) and the
combined configurations "C*", run on the pilot seed 5402.
Output: one line appended to results/dual_scan_v2.txt; per-path values saved to
        the scratch directory given by the environment variable SCAN_DIR (if set).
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
from dual_bound_v2 import run_dual_R_paths, default_grids  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "dual_scan_v2.txt")
BASE = dict(b=1.9469, theta0=2.30, theta1=0.95, H=6.0, T=4.0, dt=0.01, Htop=30.0, lam=0.0)
COMB = dict(H=8.0, dt=0.005, lam=0.5)
CONFIGS = {
    "base": {},
    "T3.5": dict(T=3.5), "T4.5": dict(T=4.5),
    "dt0.005": dict(dt=0.005),
    "H8": dict(H=8.0),
    "Htop50": dict(Htop=50.0),
    "th1_0.93": dict(theta1=0.93), "th1_0.97": dict(theta1=0.97),
    "th0_2.28": dict(theta0=2.28), "th0_2.32": dict(theta0=2.32),
    "lam0.5": dict(lam=0.5), "dt0.005_lam0.5": dict(dt=0.005, lam=0.5),
    "C_2.30_0.95": dict(COMB, theta0=2.30, theta1=0.95), "C_2.32_0.95": dict(COMB, theta0=2.32, theta1=0.95),
    "C_2.34_0.95": dict(COMB, theta0=2.34, theta1=0.95), "C_2.32_0.97": dict(COMB, theta0=2.32, theta1=0.97),
    "C_2.37_0.95": dict(COMB, theta0=2.37, theta1=0.95), "C_2.40_0.95": dict(COMB, theta0=2.40, theta1=0.95),
    "C_2.37_0.94": dict(COMB, theta0=2.37, theta1=0.94), "C_2.44_0.95": dict(COMB, theta0=2.44, theta1=0.95),
}
SEED = 5401
N_CHUNKS, PER = 256, 800

if __name__ == "__main__":
    name = sys.argv[1]
    if len(sys.argv) > 2:
        SEED = int(sys.argv[2])
    P = dict(BASE, **CONFIGS[name])
    t = time.time()
    best, mt, src, lev = run_dual_R_paths(P["b"], P["theta0"], P["theta1"], P["H"], P["T"], P["dt"],
                                          N_CHUNKS, PER, SEED, P["Htop"], 1 << 30, *default_grids(), lam=P["lam"])
    good = src >= 0
    x = best[good]
    se = x.std(ddof=1) / math.sqrt(x.size)
    row = (f"{name:10s} seed {SEED} {json.dumps(P)}: {x.mean():.5f} +- {se:.5f}  M_T {mt[good].mean():+.3f} +- "
           f"{mt[good].std(ddof=1) / math.sqrt(x.size):.3f}  terminal {np.mean(src[good] == 2):.4f}  "
           f"bad {int((~good).sum())}  ({time.time() - t:.0f}s)")
    print(row, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(row + "\n")
    d = os.environ.get("SCAN_DIR")
    if d:
        np.save(os.path.join(d, f"scan_{name}_{SEED}.npy"), np.where(good, best, np.nan))
