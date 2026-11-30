"""
Larger finite-n paired check of the pi_1 rule (true ranks, no Poisson window).
Output: results/finite_n_final.txt
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finite_n_check import estimate  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "finite_n_final.txt")

if __name__ == "__main__":
    estimate(50, n_paths=1000)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("n | memoryless(b=1.9469) | pi_1 | paired difference | paths\n")
        for n, paths, seed in [(1000, 10**7, 77001), (5000, 2 * 10**6, 77002)]:
            t = time.time()
            mm, sm, mp, sp, dd, sd = estimate(n, n_paths=paths, seed=seed)
            s = (f"{n} | {mm:.4f} +- {sm:.4f} | {mp:.4f} +- {sp:.4f} | {dd:.4f} +- {sd:.4f} | {paths:.0e}"
                 f"   ({time.time() - t:.0f}s)")
            print(s, flush=True)
            f.write(s + "\n")
            f.flush()
