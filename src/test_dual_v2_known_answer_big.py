"""
Large runs of the known-answer test for dual_bound_v2 at the two settings where
the new bound came closest to a_1 in test_dual_v2_known_answer.py
(cap = 1, theta0 = 1.75, theta1 = 0, Htop = 30, T = 2 and T = 3), plus a theta0
scan at T = 2.  4,096,000 paths per setting (16 sub-batches with distinct
seeds; the standard error is taken between sub-batches and from the pooled
variance, the larger is reported).  The bound must stay below a_1 = 1.462488.
Output: results/dual_v2_known_answer_big.txt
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

OUT = os.path.join(HERE, "..", "results", "dual_v2_known_answer_big.txt")
A1 = 1.462488
B = 1.9469

if __name__ == "__main__":
    g = default_grids()
    lines = []
    for k, (th0, T) in enumerate([(1.75, 2.0), (1.75, 3.0), (1.70, 2.0), (1.80, 2.0)]):
        t = time.time()
        means, sds, ns = [], [], []
        for sub in range(16):
            seed = 5301 + 100 * k + sub
            best, mt, src, lev = run_dual_R_paths(B, th0, 0.0, 6.0, T, 0.01, 256, 1000, seed, 30.0, 1, *g)
            x = best[src >= 0]
            means.append(x.mean()); sds.append(x.std(ddof=1)); ns.append(x.size)
        means, sds, ns = np.array(means), np.array(sds), np.array(ns)
        m = float((means * ns).sum() / ns.sum())
        se = max(float(np.sqrt(((ns - 1) * sds ** 2).sum() / (ns.sum() - 1) / ns.sum())),
                 float(means.std(ddof=1) / np.sqrt(len(means))))
        row = (f"cap=1 theta0={th0} theta1=0 T={T} Htop=30: {m:.6f} +- {se:.6f}  (n = {ns.sum()}); "
               f"a_1 - bound = {A1 - m:+.6f} = {(A1 - m) / se:+.1f} se  ({time.time() - t:.0f}s)")
        print(row, flush=True)
        lines.append(row)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
