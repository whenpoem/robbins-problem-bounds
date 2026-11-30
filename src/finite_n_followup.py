"""
Follow-up of the finite-n check (research log round 16).

1. The value of pi_1 at n = 3000 (finite_n_check.estimate, 4,000,000 samples),
   which is the comparator for the finite-n dual bound at n = 3000.
2. The finite-n dual bound (finite_n_dual.py) at n = 3000 with 20,000 paths on a
   new seed, to reduce its standard error.
Output: results/finite_n_followup.txt
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fast_process import disable_power_throttling  # noqa: E402

assert disable_power_throttling()
import numba  # noqa: E402
import finite_n_dual  # noqa: E402
from finite_n_check import estimate  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "finite_n_followup.txt")

if __name__ == "__main__":
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    lines = []
    t = time.time()
    mm, sm, mp, sp, dd, sd = estimate(3000, n_paths=4 * 10**6, seed=77003)
    lines.append(f"n=3000, 4e6 samples (seed 77003): memoryless {mm:.4f} +- {sm:.4f}, pi_1 {mp:.4f} +- {sp:.4f}, "
                 f"difference {dd:+.4f} +- {sd:.4f}  ({time.time() - t:.0f}s)")
    print(lines[-1], flush=True)
    r = finite_n_dual.run_setting(3000, 20000, 2.30, 0.95, seed=23456)
    lines.append(f"finite-n dual, n=3000 m={r['m']} paths={r['npaths']} theta0=2.30 theta1=0.95 (seed 23456): "
                 f"bound {r['bound']:.5f} +- {r['se']:.5f}, mean M_m {r['Mm']:+.3f} +- {r['Mse']:.3f}, "
                 f"terminal fraction {r['fterm']:.4f}  ({r['time']:.0f}s)")
    print(lines[-1], flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
