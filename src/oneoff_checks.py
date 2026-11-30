"""
One-off computations quoted in the internal research log that were first run from
scratch scripts.  Seeds and path counts are those used for the logged numbers.

  python oneoff_checks.py            full runs (about 25 minutes on 16 cores)
  python oneoff_checks.py --quick    1% of the paths, only to check that it runs

Sections
  A  pi_1: shift delta and base threshold b                  (log round 4/5, seed 77, 4e6 paths)
  B  greedy rules w.r.t. theta0 + theta1 * (configuration part) (log round 8, seed 5151, 1e7 paths)
  C  rollout improvement of pi_1                              (log round 9, seed 6161, 3e6 paths)
  D  dual, attempt 1: K lowest points after T                 (log round 6, seed 17, 1e5 paths)
  E  dual, attempt 2: martingale frozen at T                  (log round 6, seed 3, 2e4 paths)
  F  dual, attempt 3: where the infimum is attained (T = 2, theta1 = 1, no sampling above H)
                                                              (log round 7, seed 11, 2e4 paths)
"""
import math
import os
import sys
import time

import numpy as np
import numba as nb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poisson_core import estimate_paired, A_of  # noqa: E402
from rollout import estimate_rollout  # noqa: E402
from dual_bound import estimate_dual, dual_path, dual_path_W, CAPD  # noqa: E402

QUICK = "--quick" in sys.argv
F = 0.01 if QUICK else 1.0


def n(x):
    return max(2000, int(x * F))


@nb.njit
def frozen_dual_many(npaths, b, th0, H, T, dt, seed):
    """attempt 2: full window up to T, martingale frozen at T, exact simulation of later
    arrivals that could beat the current infimum."""
    np.random.seed(seed)
    Xs = np.empty(CAPD + 1)
    ins = np.empty(4096)
    low = np.empty(1 << 15)
    snap = np.empty(1 << 15)
    V1 = np.zeros(2)
    out = np.empty((npaths, 3))
    for i in range(npaths):
        bb, MT, src = dual_path(0, b, th0, 1.0, H, T, dt, V1, V1, 1.0, Xs, ins, low, snap, T, 1 << 15, 1e-7)
        out[i, 0] = bb
        out[i, 1] = MT
        out[i, 2] = src
    return out


@nb.njit
def terminal_dual_many(npaths, b, th0, th1, H, T, dt, seed):
    """attempt 3 without sampling above the window: per-path values and the place
    where the infimum is attained (0 window arrival, 1 bound for y >= H, 2 terminal term)."""
    np.random.seed(seed)
    Xs = np.empty(CAPD + 1)
    ins = np.empty(4096)
    zb = np.empty(CAPD + 1)
    out = np.empty((npaths, 3))
    for i in range(npaths):
        bb, MT, src = dual_path_W(b, th0, th1, H, T, dt, 10.0, 0.01, 1e-4, Xs, ins, zb, 0.0, 1 << 30, 0.0)
        out[i, 0] = bb
        out[i, 1] = MT
        out[i, 2] = src
    return out


if __name__ == "__main__":
    t0 = time.time()
    b = 1.9469
    A = A_of(b)
    print("A. pi_1 variants (control-variate estimates, T = 3)")
    for delta in [-0.05, 0.0, 0.05, 0.1]:
        r = estimate_paired(delta=delta, T=3.0, n_paths=n(4 * 10**6), seed=77)
        print(f"   delta = {delta:+.2f}: {r[0]:.5f} +- {r[1]:.5f}")
    for bq in [1.8, 1.9469, 2.1, 2.3]:
        r = estimate_paired(bq=bq, b_tail=b, T=3.0, n_paths=n(4 * 10**6), seed=77)
        print(f"   base threshold b = {bq}: {r[0]:.5f} +- {r[1]:.5f}")
    print("B. greedy rules with respect to theta0 + theta1 * (configuration part)")
    for th0, th1 in [(A, 1.0), (2.28, 0.8), (2.30, 0.9), (2.25, 0.8), (2.30, 0.95), (2.32, 0.9)]:
        r = estimate_paired(theta0=th0, theta1=th1, T=3.0, n_paths=n(10**7), seed=5151)
        print(f"   theta0 = {th0:.4f}, theta1 = {th1}: {r[0]:.5f} +- {r[1]:.5f}")
    print("C. rollout improvement of pi_1: E[L_rho - L_pi1]")
    for eps, K in [(0.3, 100), (0.3, 400), (0.6, 100)]:
        r = estimate_rollout(eps=eps, K=K, n_paths=n(3 * 10**6), seed=6161)
        print(f"   eps = {eps}, K = {K}: {r['diff']:+.5f} +- {r['se']:.5f}")
    print("D. dual, attempt 1 (only the 40 lowest points tracked after T)")
    for T in [2.0, 3.0]:
        r = estimate_dual(mode=0, b=b, H=6.0, T=T, T2=T + 8, dt=0.01, n_paths=n(10**5), seed=17)
        print(f"   T = {T}: {r['lb']:.3f} +- {r['se']:.3f}")
    print("E. dual, attempt 2 (martingale frozen at T)")
    for T in [0.5, 1.0, 1.5, 2.0, 2.5]:
        o = frozen_dual_many(n(20000), b, A, 6.0, T, 0.01, 3)
        print(f"   T = {T}: {o[:, 0].mean():.4f} +- {o[:, 0].std() / math.sqrt(len(o)):.4f}")
    print("F. dual, attempt 3, T = 2, theta1 = 1: where the infimum is attained")
    o = terminal_dual_many(n(20000), b, A, 1.0, 6.0, 2.0, 0.01, 11)
    d = o[:, 0]
    print(f"   mean {d.mean():.4f}")
    for s in range(3):
        m = o[:, 2] == s
        if m.sum():
            print(f"   place {s}: fraction {m.mean():.3f}, mean {d[m].mean():.3f}, "
                  f"contribution to the deficit below A(b) {(m * (A - d)).mean():.3f}")
    print(f"total time {time.time() - t0:.0f}s")
