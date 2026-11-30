"""
Checks of dual_bound_v2 (rigorous W) at settings where the terminal term W
decides many paths (research log round 12).

For each setting the old code (dual_bound.run_dual_W_paths, RK4 W minus 1e-4)
and the new code (dual_bound_v2.run_dual_R_paths) are run on the same seed, so
the point process and the martingale are identical.
  * cap = inf: the new code is also run with all three W grids ending at S = 10,
    the horizon of the old code; then the two terminal problems are the same and
    the new path value must be <= the old one on every path (asserted).
  * cap = m (truncated problem A_m): the construction bounds A_m from below, so
    the new bound (default grids, S up to 14, terminal prophet bound with the
    m-th lowest point) must stay below a_1 = 1.462488 (m = 1), a_2 = 1.654341
    (m = 2).  Here the new W can exceed the old one legitimately (longer horizon,
    tighter terminal bound).
Output: results/dual_v2_known_answer.txt
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fast_process import disable_power_throttling  # noqa: E402

assert disable_power_throttling()
from dual_bound import run_dual_W_paths  # noqa: E402
from dual_bound_v2 import run_dual_R_paths, default_grids  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "dual_v2_known_answer.txt")
A_EXACT = {1: 1.462488, 2: 1.654341}
INF = 1 << 30
B = 1.9469
A_B = 1.0 + 0.5 * B + 1.0 / (B * B - 1.0)
# (cap, theta0, theta1, T, Htop)
SETTINGS = [(1, 1.75, 0.0, 3.0, 30.0), (1, 1.75, 0.0, 1.0, 0.0), (1, 1.75, 0.0, 2.0, 30.0), (1, 1.6, 0.3, 1.0, 0.0),
            (2, 1.75, 0.15, 1.0, 30.0), (2, 1.75, 0.15, 1.0, 0.0), (2, 1.9, 0.3, 2.0, 30.0),
            (INF, A_B, 1.0, 2.0, 0.0), (INF, 2.28, 0.8, 2.0, 0.0), (INF, 2.28, 0.9, 2.0, 30.0)]

if __name__ == "__main__":
    g_default = default_grids()
    g_s10 = default_grids(S1=10.0, S3=10.0)
    lines = []
    n_chunks, per = 256, 400
    for k, (cap, th0, th1, T, Htop) in enumerate(SETTINGS):
        seed = 5201 + k
        t = time.time()
        g = g_s10 if cap == INF else g_default
        b1, m1, s1 = run_dual_W_paths(B, th0, th1, 6.0, T, 0.01, 10.0, 0.01, 1e-4, n_chunks, per, seed, Htop, cap, 0.0)
        b2, m2, s2, lv = run_dual_R_paths(B, th0, th1, 6.0, T, 0.01, n_chunks, per, seed, Htop, cap, *g)
        good = (s1 >= 0) & (s2 >= 0)
        d = (b2 - b1)[good]
        x = b2[good]
        se = x.std(ddof=1) / np.sqrt(x.size)
        capname = "inf" if cap == INF else str(cap)
        row = (f"cap={capname} theta0={th0:.4f} theta1={th1} T={T} Htop={Htop}: new {x.mean():.5f} +- {se:.5f}"
               f"  old {b1[good].mean():.5f}  max(new-old) {d.max():+.2e}  min(new-old) {d.min():+.4f}"
               f"  terminal fraction {np.mean(s2[good] == 2):.4f}  levels {[int((lv == q).sum()) for q in (1, 2, 3)]}")
        if cap in A_EXACT:
            row += f"  exact a_{cap} = {A_EXACT[cap]}  (new - exact)/se = {(x.mean() - A_EXACT[cap]) / se:+.1f}"
        row += f"  ({time.time() - t:.0f}s)"
        if cap == INF:
            assert d.max() <= 1e-12, row
        else:
            assert x.mean() < A_EXACT[cap], row
        print(row, flush=True)
        lines.append(row)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("old = RK4 W minus 1e-4 (dual_bound), new = rigorous W (dual_bound_v2); same seeds, 102400 paths each\n")
        f.write("\n".join(lines) + "\n")
