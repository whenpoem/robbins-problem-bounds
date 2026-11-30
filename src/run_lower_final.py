"""
Final Monte Carlo runs of the dual lower bound (one batch per call).

Parameters are read from results/lower_final_params.json, which is written
BEFORE any final batch is run (chosen on pilot seeds only).  Batch k uses the
seed 7000003 + 1009 k; the script checks that its chunk random streams
(seed + 6007 c, c < 256) never coincide with those of the pilot seeds.
Usage:  python run_lower_final.py k        -> results/lower_final/batch_k.json
        python run_lower_final.py combine  -> results/lower_final/summary.txt
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
OUTDIR = os.path.join(RES, "lower_final")
PILOT_SEEDS = [2024, 2025, 2026, 2027, 2028, 2029, 2030, 31337, 4711, 99, 17, 3, 5, 11, 8080, 555, 3117, 3134] + \
              list(range(4400, 4800))
N_CHUNKS = 256
PATHS_PER_BATCH = 10**5


def seed_of(k):
    return 7000003 + 1009 * k


def streams_overlap(s1, s2, n_chunks=N_CHUNKS):
    d = s1 - s2
    return d % 6007 == 0 and abs(d) // 6007 < n_chunks


def run_batch(k):
    from dual_bound import run_dual_W_paths
    with open(os.path.join(RES, "lower_final_params.json"), encoding="utf-8") as f:
        P = json.load(f)
    seed = seed_of(k)
    for ps in PILOT_SEEDS:
        assert not streams_overlap(seed, ps), (seed, ps)
    per = PATHS_PER_BATCH // N_CHUNKS
    t = time.time()
    best, mt, src = run_dual_W_paths(P["b"], P["theta0"], P["theta1"], P["H"], P["T"], P["dt"],
                                     P["S"], P["hW"], P["margin"], N_CHUNKS, per, seed,
                                     P["Htop"], 1 << 30, P["slope"])
    good = src >= 0
    out = dict(batch=k, seed=seed, n=int(good.sum()), bad=int((~good).sum()),
               mean=float(best[good].mean()), sd=float(best[good].std(ddof=1)),
               min=float(best[good].min()), q001=float(np.quantile(best[good], 0.001)),
               MT_mean=float(mt[good].mean()), MT_sd=float(mt[good].std(ddof=1)),
               frac_src=[float(np.mean(src == s)) for s in range(3)], seconds=time.time() - t, params=P)
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, f"batch_{k}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


def combine():
    rows = []
    for fn in sorted(os.listdir(OUTDIR)):
        if fn.startswith("batch_") and fn.endswith(".json"):
            with open(os.path.join(OUTDIR, fn), encoding="utf-8") as f:
                rows.append(json.load(f))
    means = np.array([r["mean"] for r in rows])
    ns = np.array([r["n"] for r in rows])
    sds = np.array([r["sd"] for r in rows])
    N = ns.sum()
    mean = float((means * ns).sum() / N)
    pooled_var = float(((ns - 1) * sds ** 2 + ns * (means - mean) ** 2).sum() / (N - 1))
    se_pooled = math.sqrt(pooled_var / N)
    se_batch = float(means.std(ddof=1) / math.sqrt(len(means))) if len(means) > 1 else float("nan")
    se = max(se_pooled, se_batch)
    mt = np.array([r["MT_mean"] for r in rows])
    lines = [f"batches: {len(rows)}, paths: {N}, bad paths: {sum(r['bad'] for r in rows)}",
             f"parameters: {rows[0]['params']}",
             f"mean of path infima: {mean:.5f}",
             f"standard error: pooled {se_pooled:.5f}, between batches {se_batch:.5f}; used {se:.5f}",
             f"one-sided Monte Carlo lower confidence bounds: mean - 3 se = {mean - 3 * se:.5f}, "
             f"mean - 4 se = {mean - 4 * se:.5f}",
             f"smallest path value: {min(r['min'] for r in rows):.4f}; "
             f"0.1% quantile range over batches: {min(r['q001'] for r in rows):.4f} .. {max(r['q001'] for r in rows):.4f}",
             f"martingale check, mean of M_T: {float((mt * ns).sum() / N):+.4f} "
             f"(se {math.sqrt(float(((ns - 1) * np.array([r['MT_sd'] for r in rows]) ** 2).sum()) / (N - 1) / N):.4f})",
             f"fraction of infima at the terminal term: {float(np.mean([r['frac_src'][2] for r in rows])):.4f}"]
    for r in rows:
        lines.append(f"  batch {r['batch']:2d} seed {r['seed']}: {r['mean']:.5f} (sd {r['sd']:.3f}, n {r['n']}, "
                     f"min {r['min']:.3f}, {r['seconds']:.0f}s)")
    txt = "\n".join(lines)
    with open(os.path.join(OUTDIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    if sys.argv[1] == "combine":
        combine()
    else:
        run_batch(int(sys.argv[1]))
