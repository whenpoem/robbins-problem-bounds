"""
Follow-up of test_dual_known_answer.py: near-tight parameters for A_1 with many
more paths, to check that the bound does not exceed a_1 = 1.462488 statistically.
Also a finer search for A_2 near its best parameters.
Output: results/dual_known_answer_fine.txt
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_bound import estimate_dual_W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "dual_known_answer_fine.txt")
EXACT = {1: 1.462488, 2: 1.654341}

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "1"
    if part == "1":
        # (this part was interrupted by a time limit after the first seven runs; see the log)
        runs = [(1, th0, 0.0, T, 4 * 10**5) for th0 in (1.6, 1.7, 1.75, 1.8, 1.9) for T in (3.0, 5.0)]
    else:
        runs = [(1, 1.9, 0.0, 3.0, 4 * 10**5)]
        runs += [(2, th0, th1, 1.0, 2 * 10**5) for th0 in (1.7, 1.75, 1.85, 2.0) for th1 in (0.1, 0.15, 0.2)]
        runs += [(2, th0, 0.0, T, 2 * 10**5) for th0 in (1.8, 2.0, 2.2) for T in (3.0, 5.0)]
        OUT2 = OUT.replace(".txt", "_part2.txt")
    with open(OUT if part == "1" else OUT2, "w", encoding="utf-8") as f:
        f.write("cap | theta0 | theta1 | T | bound | se | exact | (bound - exact)/se | bad | paths\n")
        for m, th0, th1, T, npaths in runs:
            t = time.time()
            r = estimate_dual_W(theta0=th0, theta1=th1, T=T, cap=m, n_paths=npaths,
                                seed=4400 + 31 * m + int(100 * th0) + int(10 * T), Htop=30.0)
            z = (r["lb"] - EXACT[m]) / r["se"]
            s = (f"{m} | {th0} | {th1} | {T} | {r['lb']:.5f} | {r['se']:.5f} | {EXACT[m]} | {z:+.2f} | {r['bad']} | {npaths}"
                 f"   ({time.time() - t:.0f}s)")
            print(s, flush=True)
            f.write(s + "\n")
            f.flush()
