"""
Regression of the continuation value of the rule pi_1 on additive features of
the configuration (research log round 14).

pi_1 is the one-step improvement of the constant-threshold memoryless rule b
(window H, switch to the memoryless rule at T_switch with the exact conditional
tail).  Along simulated paths, at every arrival REJECTED by pi_1 at a time
u < U_MAX, the configuration c after the rejection is recorded through
    S_i(c) = sum_window kappa_{b_i}(z_j) + (e^u - 1) int_H^inf kappa_{b_i},   b_0 = b.

Response with a control variate.  On the same path, the memoryless rule b
started from c stops at the first later arrival with y < b (or reaches the
tail at T_switch); its realized loss L_mem(c) has the known expectation
V_mem(c) = A(b) + S_0(c).  The response
    R = L_pi1 - L_mem(c) + A(b) + S_0(c)
is therefore an unbiased sample of V_pi1(c), with much smaller variance than
L_pi1 alone, because the two rules often stop at the same point.  The path is
simulated (uncontrolled configuration) until pi_1 has stopped and every
recorded row has its memoryless stop.

Normal equations for the features [1, S_0, ..., S_{p-1}] are accumulated per
time bin, so the coefficients may depend on u.

Usage:  python regress_pi1.py   -> results/regress_pi1.txt and results/regress_pi1_coef.json
"""
import json
import math
import os
import sys
import time

import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fast_process import disable_power_throttling  # noqa: E402

assert disable_power_throttling()
from poisson_core import (A_of, kap, ktail, next_entry_time, count_below, insert_sorted,  # noqa: E402
                          window_kappa_sum, CAP)
from pi2_rule import coef_at  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "regress_pi1.txt")
OUT_COEF = os.path.join(HERE, "..", "results", "regress_pi1_coef.json")


@nb.njit(cache=True)
def pi1_path_rows(b, H, T_switch, u_max, bs, Xs, rows, rtime, Lm, resp, rule_ut, rule_beta):
    """One path.  Returns (L_rule, number of rows r); rows[q] = features of the
    q-th recorded state, resp[q] = control-variate response.  r = -1 on overflow.
    The rule is pi_1 if rule_beta has no rows; otherwise it is the table rule of
    pi2_rule.py (stop iff L < beta_0(u) + sum_i beta_i(u) S_i(c + y)), which
    allows policy iteration (round 14)."""
    nb_ = bs.shape[0]
    Ab = A_of(b)
    n = 0
    r = 0
    pend = 0          # rows pend..r-1 still wait for the memoryless stop
    L1 = -1.0
    t_arr = -math.log(1.0 - np.random.random()) / H
    t_ent = next_entry_time(0.0, H)
    reached_tail = True
    while True:
        if t_arr >= T_switch and t_ent >= T_switch:
            break
        if t_ent < t_arr:
            u = t_ent
            if n >= CAP:
                return -1.0, -1
            Xs[n] = H * math.exp(u)
            n += 1
            t_ent = next_entry_time(u, H)
            continue
        u = t_arr
        t_arr = u - math.log(1.0 - np.random.random()) / H
        y = H * np.random.random()
        X = y * math.exp(u)
        N = count_below(Xs, n, X)
        L = 1.0 + N + y
        if y < b:
            for q in range(pend, r):
                Lm[q] = L
            pend = r
        stopped_now = False
        if L1 < 0.0:
            eu = math.exp(u)
            if rule_beta.shape[0] == 0:
                S = window_kappa_sum(Xs, n, u, b)
                cont = Ab + kap(y, b) + S + (eu - 1.0) * ktail(H, b)
            else:
                cont = coef_at(rule_ut, rule_beta, u, 0)
                for i in range(rule_beta.shape[1] - 1):
                    cf = coef_at(rule_ut, rule_beta, u, i + 1)
                    if cf != 0.0:
                        cont += cf * (window_kappa_sum(Xs, n, u, bs[i]) + (eu - 1.0) * ktail(H, bs[i])
                                      + kap(y, bs[i]))
            if L < cont:
                L1 = L
                stopped_now = True
        if L1 >= 0.0 and pend == r:
            reached_tail = False
            break
        if n >= CAP:
            return -1.0, -1
        insert_sorted(Xs, n, X, N)
        n += 1
        if (not stopped_now) and L1 < 0.0 and u < u_max and r < rows.shape[0]:
            eu = math.exp(u)
            for i in range(nb_):
                rows[r, i] = window_kappa_sum(Xs, n, u, bs[i]) + (eu - 1.0) * ktail(H, bs[i])
            rtime[r] = u
            r += 1
    if reached_tail:
        tail = Ab + window_kappa_sum(Xs, n, T_switch, b) + (math.exp(T_switch) - 1.0) * ktail(H, b)
        for q in range(pend, r):
            Lm[q] = tail
        if L1 < 0.0:
            L1 = tail
    for q in range(r):
        resp[q] = L1 - Lm[q] + Ab + rows[q, 0]
    return L1, r


@nb.njit(parallel=True, cache=True)
def accumulate(b, H, T_switch, u_max, bs, bin_edges, n_chunks, per, seed, rule_ut, rule_beta):
    p = bs.shape[0] + 1
    nbin = bin_edges.shape[0] - 1
    XtX = np.zeros((n_chunks, nbin, p, p))
    Xty = np.zeros((n_chunks, nbin, p))
    yy = np.zeros((n_chunks, nbin))
    cnt = np.zeros((n_chunks, nbin))
    loss_sum = np.zeros(n_chunks)
    loss_sq = np.zeros(n_chunks)
    bad = np.zeros(n_chunks)
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 6007 * c)
        Xs = np.empty(CAP + 1)
        rows = np.empty((512, p - 1))
        rtime = np.empty(512)
        Lm = np.empty(512)
        resp = np.empty(512)
        x = np.empty(p)
        for _ in range(per):
            loss, r = pi1_path_rows(b, H, T_switch, u_max, bs, Xs, rows, rtime, Lm, resp, rule_ut, rule_beta)
            if r < 0:
                bad[c] += 1
                continue
            loss_sum[c] += loss
            loss_sq[c] += loss * loss
            for q in range(r):
                k = 0
                while k < nbin - 1 and rtime[q] >= bin_edges[k + 1]:
                    k += 1
                x[0] = 1.0
                for i in range(p - 1):
                    x[i + 1] = rows[q, i]
                yq = resp[q]
                for i in range(p):
                    Xty[c, k, i] += x[i] * yq
                    for j in range(p):
                        XtX[c, k, i, j] += x[i] * x[j]
                yy[c, k] += yq * yq
                cnt[c, k] += 1.0
    return (XtX.sum(axis=0), Xty.sum(axis=0), yy.sum(axis=0), cnt.sum(axis=0), loss_sum.sum(),
            loss_sq.sum(), bad.sum())


def fit(XtX, Xty, yy, cnt, cols):
    """Least squares on the selected columns; returns coefficients and residual sd."""
    A = XtX[np.ix_(cols, cols)]
    v = Xty[cols]
    beta = np.linalg.solve(A, v)
    rss = yy - 2 * beta @ v + beta @ A @ beta
    return beta, math.sqrt(max(rss, 0.0) / cnt)


def run_regression(n_chunks, per, seed, T_switch=5.0, u_max=4.5, rule_ut=None, rule_beta=None,
                   edges=None, label="pi_1"):
    """Accumulates and fits; returns (text lines, coefficient dict)."""
    b = 1.9469
    bs = np.array([1.9469, 1.25, 1.5, 2.5, 3.5])
    if edges is None:
        edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 4.5])
    if rule_beta is None:
        rule_ut, rule_beta = np.zeros(1), np.zeros((0, 6))
    t = time.time()
    XtX, Xty, yy, cnt, ls, lsq, bad = accumulate(b, 6.0, T_switch, u_max, bs, edges, n_chunks, per, seed,
                                                 np.asarray(rule_ut, float), np.asarray(rule_beta, float))
    N = n_chunks * per - bad
    m = ls / N
    lines = [f"rule {label} (b = {b}, H = 6, switch at T = {T_switch}), {N:.0f} paths (seed {seed}), "
             f"mean loss {m:.5f} +- {math.sqrt((lsq / N - m * m) / N):.5f}, bad {bad:.0f}, {time.time() - t:.0f}s",
             f"features: 1, S_b for b in {bs.tolist()}; response = L_rule - L_mem + A(b) + S_b (control variate); "
             f"rows = arrivals rejected by the rule at u < {u_max}"]
    tot = (XtX.sum(0), Xty.sum(0), yy.sum(), cnt.sum())
    for name, cols in (("[1, S_1.9469]", [0, 1]), ("all", [0, 1, 2, 3, 4, 5])):
        beta, rsd = fit(*tot, cols)
        lines.append(f"pooled over u, {name}: beta = {np.round(beta, 4).tolist()}, residual sd {rsd:.4f}")
    coef = dict(b=b, bs=bs.tolist(), edges=edges.tolist(), T_switch=T_switch, seed=seed, paths=float(N),
                rule=label, bins=[])
    for k in range(len(edges) - 1):
        if cnt[k] < 1000:
            continue
        beta, rsd = fit(XtX[k], Xty[k], yy[k], cnt[k], [0, 1])
        beta2, rsd2 = fit(XtX[k], Xty[k], yy[k], cnt[k], [0, 1, 2, 3, 4, 5])
        cov = np.linalg.inv(XtX[k][np.ix_([0, 1], [0, 1])]) * rsd ** 2
        mS = XtX[k][0, 1] / cnt[k]
        lines.append(f"u in [{edges[k]}, {edges[k + 1]}): rows {cnt[k]:.0f}, mean S_b {mS:.2f}, "
                     f"[1, S_b] beta = {np.round(beta, 4).tolist()} (se {np.round(np.sqrt(np.diag(cov)), 4).tolist()}, "
                     f"rsd {rsd:.4f}); all beta = {np.round(beta2, 3).tolist()} (rsd {rsd2:.4f})")
        coef["bins"].append(dict(lo=float(edges[k]), hi=float(edges[k + 1]), rows=float(cnt[k]),
                                 beta2=beta.tolist(), beta_all=beta2.tolist()))
    return lines, coef


def coef_table(coef, which="beta2"):
    """(knots, beta table with 6 columns) for pi2_rule / rule_beta, knots at bin midpoints."""
    mid = np.array([(q["lo"] + q["hi"]) / 2 for q in coef["bins"]])
    if which == "beta2":
        beta = np.array([q["beta2"] + [0.0, 0.0, 0.0, 0.0] for q in coef["bins"]])
    else:
        beta = np.array([q["beta_all"] for q in coef["bins"]])
    return mid, beta


if __name__ == "__main__":
    # round 14: pi_1 continuation value (the first fit, 4,096,000 paths, seed 5501, coarser bins)
    lines, coef = run_regression(1024, 4000, 5501,
                                 edges=np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]))
    txt = chr(10).join(lines)
    print(txt)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + chr(10))
    with open(OUT_COEF, "w", encoding="utf-8") as f:
        json.dump(coef, f, indent=1)
