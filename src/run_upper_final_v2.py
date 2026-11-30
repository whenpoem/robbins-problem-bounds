"""
Final Monte Carlo evaluation of the rule pi_4 from approximate policy iteration
(research log round 14), one batch per call.

The rule is fixed by results/policy_iteration_coef_2.json (per-bin [1, S_b] fit
of the continuation value of pi_3, pilot seeds 5502-5504), written before any
final batch: stop at y iff  L < beta_0(u) + beta_1(u) S_b(c + y),  b = 1.9469,
window H = 6, switch to the memoryless rule b at T = 5 with the exact tail.
Each batch: 102,400,000 paths (1024 chunks), seed 31000003 + 104729 k (batches
0-9 first, 10-39 added later so that the batch-t bound has 39 degrees of freedom), chunk c
of seed s uses the stream s + 7919 c; the script checks that no chunk stream
coincides with one of the earlier upper-bound or pilot seeds.  Estimates: the
value of pi_4 by the memoryless control variate, the value of pi_1 (same switch
time) on the same paths, and the paired difference pi_4 - pi_1.

Usage:  python run_upper_final_v2.py k        -> results/upper_final_v2/batch_k.json
        python run_upper_final_v2.py combine  -> results/upper_final_v2/summary.txt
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
from regress_pi1 import coef_table  # noqa: E402
from pi2_rule import estimate_pi2  # noqa: E402

RES = os.path.join(HERE, "..", "results")
OUTDIR = os.path.join(RES, "upper_final_v2")
COEF = os.path.join(RES, "policy_iteration_coef_2.json")
BS = [1.9469, 1.25, 1.5, 2.5, 3.5]
N_CHUNKS = 1024
PATHS = 1024 * 100000
USED = [900001, 900002, 900003, 900004] + list(range(6101, 6400))


def seed_of(k):
    return 31000003 + 104729 * k


def overlap(s1, s2, window=N_CHUNKS):
    d = s1 - s2
    return d % 7919 == 0 and abs(d) // 7919 < window


def run_batch(k):
    seed = seed_of(k)
    for s in USED + [seed_of(j) for j in range(100) if j != k]:
        assert not overlap(seed, s), (seed, s)
    with open(COEF, encoding="utf-8") as f:
        C = json.load(f)
    ut, beta = coef_table(C, "beta2")
    t = time.time()
    r = estimate_pi2(BS, ut, beta, T_switch=5.0, n_paths=PATHS, seed=seed, n_chunks=N_CHUNKS)
    out = dict(batch=k, seed=seed, seconds=time.time() - t, **{a: float(v) for a, v in r.items()})
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, f"batch_{k}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out), flush=True)


def combine():
    rows = []
    for fn in sorted(os.listdir(OUTDIR)):
        if fn.startswith("batch_") and fn.endswith(".json"):
            with open(os.path.join(OUTDIR, fn), encoding="utf-8") as f:
                rows.append(json.load(f))
    k = len(rows)
    lines = [f"batches: {k}, paths: {sum(r['n'] for r in rows):.0f}, bad: {sum(r['bad'] for r in rows):.0f}",
             f"rule: {COEF} (pi_4), switch time T = 5"]
    for key, sek, name in (("cv", "cv_se", "pi_4 (memoryless control variate)"),
                           ("pi1_cv", "pi1_cv_se", "pi_1 with T = 5, same paths"),
                           ("diff_pi1", "diff_pi1_se", "pi_4 - pi_1 (paired)")):
        v = np.array([r[key] for r in rows])
        se_w = math.sqrt(sum(r[sek] ** 2 for r in rows)) / k
        se_b = float(v.std(ddof=1) / math.sqrt(k)) if k > 1 else float("nan")
        lines.append(f"{name}: {v.mean():.6f}, se within {se_w:.6f}, between batches {se_b:.6f}")
    lines.append(f"fraction of paths where pi_4 and pi_1 stop differently: "
                 f"{np.mean([r['frac_differ'] for r in rows]):.4f}")
    if k > 1:
        # one-sided upper confidence bounds for the value of pi_4 from the batch means
        from scipy import stats
        v = np.array([r["cv"] for r in rows])
        se_b = float(v.std(ddof=1) / math.sqrt(k))
        se_w = math.sqrt(sum(r["cv_se"] ** 2 for r in rows)) / k
        se = max(se_b, se_w)
        lines.append(f"pi_4 upper bounds: mean + 4 SE (larger of within/between) = {v.mean() + 4 * se:.6f}; batch-t (df {k - 1}) "
                     + ", ".join(f"{100 * q:g}%: {v.mean() + stats.t.ppf(q, k - 1) * se_b:.6f}"
                                 for q in (0.99, 0.999, 0.9999)))
        w_in = np.mean([r["cv_se"] ** 2 * r["n"] for r in rows])
        chi2 = (k - 1) * float(v.var(ddof=1)) / (w_in / np.mean([r["n"] for r in rows]))
        lines.append(f"dispersion check: chi2 = {chi2:.2f} on {k - 1} df, p = {float(stats.chi2.sf(chi2, k - 1)):.3f}")
    for r in rows:
        lines.append(f"  batch {r['batch']} seed {r['seed']}: pi_4 {r['cv']:.6f} +- {r['cv_se']:.6f}, "
                     f"pi_4 - pi_1 {r['diff_pi1']:+.6f} +- {r['diff_pi1_se']:.6f}, {r['seconds']:.0f}s")
    txt = "\n".join(lines)
    with open(os.path.join(OUTDIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    if sys.argv[1] == "combine":
        combine()
    else:
        run_batch(int(sys.argv[1]))
