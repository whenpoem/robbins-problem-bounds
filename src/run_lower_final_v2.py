"""
Final Monte Carlo runs of the dual lower bound built on dual_bound_v2 (one batch
per call).

Parameters are read from results/lower_final_v2_params.json (keys b, theta0,
theta1, H, T, dt, Htop, lam (reference time of the frozen jump function, default
0), optional grids = {"S1": ..., "S3": ...}, and a free-text "chosen_on").  This file must be written BEFORE any batch is run, with the
parameters chosen on pilot seeds only.

Seed scheme: batch k uses seed 9000011 + 1009 k, with 256 chunks of 400 paths
(102,400 paths per batch).  Chunk c of seed s uses the random stream s + 6007 c.
Before running, the script asserts that none of these chunk streams coincides
with a stream of any pilot seed, of the old final seeds (7000003 + 1009 j), or of
any other final batch seed.

Usage:  python run_lower_final_v2.py k        -> results/lower_final_v2/batch_k.json
        python run_lower_final_v2.py combine  -> results/lower_final_v2/summary.txt

Optional environment variables (used for smoke tests):
  LFV2_PARAMS  path of the parameter json (default results/lower_final_v2_params.json)
  LFV2_OUTDIR  output folder              (default results/lower_final_v2)
  LFV2_PER     paths per chunk            (default 400)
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
import dual_bound_v2  # noqa: E402

RES = os.path.join(HERE, "..", "results")
PARAMS_PATH = os.environ.get("LFV2_PARAMS", os.path.join(RES, "lower_final_v2_params.json"))
OUTDIR = os.environ.get("LFV2_OUTDIR", os.path.join(RES, "lower_final_v2"))
N_CHUNKS = 256
PER = int(os.environ.get("LFV2_PER", "400"))
QUANTILE_LEVELS = [1e-4, 1e-3, 0.01, 0.5, 0.99, 0.999, 0.9999]

PILOT_SEEDS = [2024, 2025, 2026, 2027, 2028, 2029, 2030, 31337, 4711, 99, 17, 3, 5, 11, 8080, 555, 3117, 3134] + \
              list(range(4400, 4800))
USED_SEEDS = (PILOT_SEEDS + list(range(5101, 5120)) + list(range(5201, 5220)) + list(range(5301, 5800))
              + list(range(5401, 5420)) + list(range(5501, 5600))
              + [7000003 + 1009 * j for j in range(40)])


def seed_of(k):
    return 9000011 + 1009 * k


def streams_overlap(s1, s2, window=1024):
    d = s1 - s2
    return d % 6007 == 0 and abs(d) // 6007 < window


def run_batch(k):
    with open(PARAMS_PATH, encoding="utf-8") as f:
        P = json.load(f)
    seed = seed_of(k)
    for us in USED_SEEDS:
        assert not streams_overlap(seed, us), (seed, us)
    for j in range(200):
        if j != k:
            assert not streams_overlap(seed, seed_of(j)), (seed, seed_of(j))
    grids = P.get("grids", {})
    g1, g2, g3 = dual_bound_v2.default_grids(grids.get("S1", 10.0), grids.get("S3", 14.0))
    t = time.time()
    best, mt, src, lev = dual_bound_v2.run_dual_R_paths(P["b"], P["theta0"], P["theta1"], P["H"], P["T"],
                                                        P["dt"], N_CHUNKS, PER, seed, P["Htop"], 1 << 30,
                                                        g1, g2, g3, lam=P.get("lam", 0.0))
    good = src >= 0
    x = best[good]
    sg = src[good]
    lv = lev[good]
    from scipy import stats
    qs = np.quantile(x, QUANTILE_LEVELS)
    out = dict(batch=k, seed=seed, n=int(good.sum()), bad=int((~good).sum()),
               mean=float(x.mean()), sd=float(x.std(ddof=1)),
               min=float(x.min()), max=float(x.max()),
               quantiles={str(q): float(v) for q, v in zip(QUANTILE_LEVELS, qs)},
               skew=float(stats.skew(x)), excess_kurtosis=float(stats.kurtosis(x)),
               MT_mean=float(mt[good].mean()), MT_sd=float(mt[good].std(ddof=1)),
               frac_src=[float(np.mean(sg == s)) for s in range(3)],
               frac_level=[float(np.mean(lv == s)) for s in range(1, 4)],
               seconds=time.time() - t, params=P)
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, f"batch_{k}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


def combine():
    from scipy import stats
    rows = []
    for fn in os.listdir(OUTDIR):
        if fn.startswith("batch_") and fn.endswith(".json"):
            with open(os.path.join(OUTDIR, fn), encoding="utf-8") as f:
                rows.append(json.load(f))
    rows.sort(key=lambda r: r["batch"])
    nb_ = len(rows)
    means = np.array([r["mean"] for r in rows])
    ns = np.array([r["n"] for r in rows], dtype=float)
    sds = np.array([r["sd"] for r in rows])
    N = ns.sum()
    grand = float((means * ns).sum() / N)
    pooled_var = float(((ns - 1) * sds ** 2 + ns * (means - grand) ** 2).sum() / (N - 1))
    se_pooled = math.sqrt(pooled_var / N)
    se_between = float(means.std(ddof=1) / math.sqrt(nb_)) if nb_ > 1 else float("nan")
    se = max(se_pooled, se_between) if nb_ > 1 else se_pooled
    mt = np.array([r["MT_mean"] for r in rows])
    mt_sd = np.array([r["MT_sd"] for r in rows])
    mt_mean = float((mt * ns).sum() / N)
    mt_var = float(((ns - 1) * mt_sd ** 2 + ns * (mt - mt_mean) ** 2).sum() / (N - 1))
    mt_se = math.sqrt(mt_var / N)
    levels = [0.99, 0.999, 0.9999]
    lines = [f"batches: {nb_}, paths: {int(N)}, bad paths: {sum(r['bad'] for r in rows)}",
             f"parameters: {rows[0]['params']}",
             f"grand mean of path values: {grand:.5f}",
             f"standard error: pooled {se_pooled:.5f}, between batches {se_between:.5f}; used {se:.5f}",
             f"mean - 3 SE = {grand - 3 * se:.5f}, mean - 4 SE = {grand - 4 * se:.5f}"]
    if nb_ > 1:
        tb = ", ".join(f"{100 * lv:g}%: {grand - stats.t.ppf(lv, nb_ - 1) * se_between:.5f}" for lv in levels)
        lines.append(f"batch-t one-sided lower bounds (df {nb_ - 1}): {tb}")
        rng = np.random.default_rng(12345)
        boot = means[rng.integers(0, nb_, size=(200000, nb_))].mean(axis=1)
        bb = ", ".join(f"{100 * lv:g}%: {np.quantile(boot, 1 - lv):.5f}" for lv in levels)
        lines.append(f"batch bootstrap percentile lower bounds (200000 resamples): {bb}")
        within_var = float(((ns - 1) * sds ** 2).sum() / (N - nb_))
        chi2 = (nb_ - 1) * float(means.var(ddof=1)) / (within_var / float(ns.mean()))
        pval = float(stats.chi2.sf(chi2, nb_ - 1))
        lines.append(f"dispersion check: chi2 = {chi2:.3f} on {nb_ - 1} df, p = {pval:.4f} "
                     f"(within-batch variance {within_var:.5f})")
    lines += [f"martingale check, mean of M_T: {mt_mean:+.5f} (se {mt_se:.5f})",
              f"mean fraction of paths with infimum at the terminal term: "
              f"{float(np.mean([r['frac_src'][2] for r in rows])):.4f}",
              "mean frac_level (levels 1, 2, 3): "
              + ", ".join(f"{float(np.mean([r['frac_level'][i] for r in rows])):.4f}" for i in range(3)),
              f"overall min path value: {min(r['min'] for r in rows):.4f}, "
              f"overall max: {max(r['max'] for r in rows):.4f}",
              f"mean per-batch skewness: {float(np.mean([r['skew'] for r in rows])):.4f}"]
    for r in rows:
        lines.append(f"  batch {r['batch']:3d} seed {r['seed']}: mean {r['mean']:.5f}, sd {r['sd']:.4f}, "
                     f"n {r['n']}, min {r['min']:.4f}, max {r['max']:.4f}, {r['seconds']:.0f}s")
    txt = "\n".join(lines)
    with open(os.path.join(OUTDIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    if sys.argv[1] == "combine":
        combine()
    else:
        run_batch(int(sys.argv[1]))
