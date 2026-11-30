"""
Known-answer test of the midpoint reference time (lam = 0.5, research log
round 14).  With cap = m the construction is a lower bound for the truncated
problem A_m, so it must stay below a_1 = 1.462488 (m = 1) and a_2 = 1.654341
(m = 2), for every dt and window height H.  1,024,000 paths per setting (four
sub-batches with distinct pilot seeds; between-sub-batch and pooled standard
errors, the larger is reported).
Output: results/dual_v2_lam_known_answer.txt
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fast_process import disable_power_throttling  # noqa: E402

assert disable_power_throttling()
from dual_bound_v2 import run_dual_R_paths, default_grids  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "dual_v2_lam_known_answer.txt")
A_EXACT = {1: 1.462488, 2: 1.654341}
B = 1.9469
# (cap, theta0, theta1, T, H, dt, lam)
SETTINGS = [(1, 1.75, 0.0, 2.0, 6.0, 0.01, 0.5), (1, 1.75, 0.0, 2.0, 8.0, 0.005, 0.5),
            (1, 1.70, 0.0, 3.0, 6.0, 0.005, 0.5), (1, 1.75, 0.0, 2.0, 6.0, 0.01, 1.0),
            (2, 1.75, 0.15, 1.0, 6.0, 0.01, 0.5), (2, 1.75, 0.15, 1.0, 8.0, 0.005, 0.5),
            (2, 1.85, 0.2, 1.0, 6.0, 0.005, 0.5)]

if __name__ == "__main__":
    g = default_grids()
    lines = []
    for k, (cap, th0, th1, T, H, dt, lam) in enumerate(SETTINGS):
        t = time.time()
        means, sds, ns = [], [], []
        for sub in range(4):
            best, mt, src, lev = run_dual_R_paths(B, th0, th1, H, T, dt, 256, 1000, 5601 + 10 * k + sub, 30.0, cap,
                                                  *g, lam=lam)
            x = best[src >= 0]
            means.append(x.mean()); sds.append(x.std(ddof=1)); ns.append(x.size)
        means, sds, ns = np.array(means), np.array(sds), np.array(ns)
        m = float((means * ns).sum() / ns.sum())
        se = max(float(np.sqrt(((ns - 1) * sds ** 2).sum() / (ns.sum() - 1) / ns.sum())),
                 float(means.std(ddof=1) / np.sqrt(len(means))))
        row = (f"cap={cap} theta0={th0} theta1={th1} T={T} H={H} dt={dt} lam={lam}: {m:.6f} +- {se:.6f} "
               f"(n = {ns.sum()}); exact - bound = {A_EXACT[cap] - m:+.6f} = {(A_EXACT[cap] - m) / se:+.1f} se"
               f"  ({time.time() - t:.0f}s)")
        print(row, flush=True)
        lines.append(row)
        assert m < A_EXACT[cap], row
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
