"""
Final Monte Carlo runs for the one-step-improvement rule pi_1 (upper bound).

Rule pi_1 (scaled coordinates u = -ln(1-t), y = (1-t)x):
  at a new point y < H, stop iff
     1 + N(<y) + y  <  A(b) + kappa_b(y) + sum_{window} kappa_b(z_j) + (e^u - 1) * int_H^inf kappa_b
  if not stopped by time T, continue with the memoryless rule y < b.
Main setting: b = 1.9469, H = 6, T = 3.
Output: results/upper_final.txt
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poisson_core import estimate_paired  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "upper_final.txt")


def line(f, s):
    print(s, flush=True)
    f.write(s + "\n")
    f.flush()


if __name__ == "__main__":
    estimate_paired(n_paths=1000)
    with open(OUT, "w", encoding="utf-8") as f:
        line(f, "pi_1 rule, control-variate estimate A(b) + E[L_rule - L_memoryless]")
        line(f, "columns: setting | cv_estimate | cv_se | raw_estimate | raw_se | tail_fraction | overflow_paths")
        runs = [
            ("b=1.9469 H=6 T=3 (main, fresh seed)", dict(H=6.0, T=3.0, n_paths=10**9, seed=900001)),
            ("b=1.9469 H=8 T=3", dict(H=8.0, T=3.0, n_paths=2 * 10**8, seed=900002)),
            ("b=1.9469 H=10 T=3", dict(H=10.0, T=3.0, n_paths=2 * 10**8, seed=900003)),
            ("b=1.9469 H=6 T=4", dict(H=6.0, T=4.0, n_paths=3 * 10**8, seed=900004)),
        ]
        for name, kw in runs:
            t = time.time()
            r = estimate_paired(bq=1.9469, n_chunks=1024, **kw)
            line(f, f"{name} | {r[0]:.6f} | {r[1]:.6f} | {r[2]:.6f} | {r[3]:.6f} | {r[4]:.3e} | {int(r[5])}"
                    f"   ({time.time() - t:.0f}s, {kw['n_paths']:.1e} paths)")
