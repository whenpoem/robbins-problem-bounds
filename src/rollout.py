"""
Rollout improvement of pi_1 (a second policy-improvement step, implemented by
nested simulation).  Upper-bound side.

Rule rho.  At a new point y in the window, let
    D = L - (A(b) + kappa_b(y) + sum_window kappa_b + (e^u - 1) ktail_b(H))
(pi_1 stops iff D < 0).  If D < -eps, rho stops; if D > eps, rho continues;
otherwise rho estimates the expected loss C of rejecting y and continuing with
pi_1 (K independent inner simulations from the current configuration with y
added, each with the same tail switch at T) and stops iff L < C_hat.
rho is a legitimate (randomised, non-anticipating) stopping rule, so its value
is an upper bound for v whatever the accuracy of C_hat.

Estimator: on each outer path both pi_1 and rho are run; the output is the
paired difference L_rho - L_pi1, whose mean is added to the pi_1 value.
"""
import math
import os
import sys

import numpy as np
import numba as nb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poisson_core import (A_of, kap, ktail, next_entry_time, count_below, insert_sorted,  # noqa: E402
                          window_kappa_sum, CAP)


@nb.njit(cache=True)
def pi1_continue(Xsrc, n0, u0, H, T, b, Xs):
    """Loss of pi_1 continued from window configuration Xsrc[:n0] at time u0."""
    for j in range(n0):
        Xs[j] = Xsrc[j]
    n = n0
    u = u0
    A = A_of(b)
    kt = ktail(H, b)
    t_arr = u - math.log(1.0 - np.random.random()) / H
    t_ent = next_entry_time(u, H)
    while True:
        if t_arr >= T and t_ent >= T:
            break
        if t_ent < t_arr:
            u = t_ent
            if n >= CAP:
                return -1.0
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
        cont = A + kap(y, b) + window_kappa_sum(Xs, n, u, b) + (math.exp(u) - 1.0) * kt
        if L < cont:
            return L
        if n >= CAP:
            return -1.0
        insert_sorted(Xs, n, X, N)
        n += 1
    return A + window_kappa_sum(Xs, n, T, b) + (math.exp(T) - 1.0) * kt


@nb.njit(cache=True)
def paired_rollout_path(b, H, T, eps, K, Xs, Xtmp, Xin):
    """Returns (L_rho - L_pi1, number of inner estimates, flag)."""
    u = 0.0
    n = 0
    A = A_of(b)
    kt = ktail(H, b)
    t_arr = -math.log(1.0 - np.random.random()) / H
    t_ent = next_entry_time(0.0, H)
    Lp = -1.0
    Lr = -1.0
    n_inner = 0
    while True:
        if t_arr >= T and t_ent >= T:
            break
        if t_ent < t_arr:
            u = t_ent
            if n >= CAP:
                return 0.0, n_inner, 2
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
        D = L - (A + kap(y, b) + window_kappa_sum(Xs, n, u, b) + (math.exp(u) - 1.0) * kt)
        if Lp < 0.0 and D < 0.0:
            Lp = L
        if Lr < 0.0:
            if D < -eps:
                Lr = L
            elif D <= eps:
                # inner estimate of rejecting y and continuing with pi_1
                for j in range(n):
                    Xtmp[j] = Xs[j]
                insert_sorted(Xtmp, n, X, N)
                s = 0.0
                cnt = 0
                for _ in range(K):
                    c = pi1_continue(Xtmp, n + 1, u, H, T, b, Xin)
                    if c >= 0.0:
                        s += c
                        cnt += 1
                n_inner += 1
                if cnt > 0 and L < s / cnt:
                    Lr = L
        if Lp >= 0.0 and Lr >= 0.0:
            return Lr - Lp, n_inner, 0
        if n >= CAP:
            return 0.0, n_inner, 2
        insert_sorted(Xs, n, X, N)
        n += 1
    tail = A + window_kappa_sum(Xs, n, T, b) + (math.exp(T) - 1.0) * kt
    if Lp < 0.0:
        Lp = tail
    if Lr < 0.0:
        Lr = tail
    return Lr - Lp, n_inner, 1


@nb.njit(parallel=True, cache=True)
def run_rollout(b, H, T, eps, K, n_chunks, per, seed):
    out = np.zeros((n_chunks, 5))
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 7919 * c)
        Xs = np.empty(CAP + 1)
        Xtmp = np.empty(CAP + 2)
        Xin = np.empty(CAP + 2)
        for _ in range(per):
            d, ni, flag = paired_rollout_path(b, H, T, eps, K, Xs, Xtmp, Xin)
            if flag == 2:
                out[c, 4] += 1.0
                continue
            out[c, 0] += d
            out[c, 1] += d * d
            out[c, 2] += ni
            if d != 0.0:
                out[c, 3] += 1.0
    return out


def estimate_rollout(b=1.9469, H=6.0, T=3.0, eps=0.3, K=100, n_paths=10**5, seed=6060, n_chunks=256):
    per = max(1, n_paths // n_chunks)
    o = run_rollout(b, H, T, eps, K, n_chunks, per, seed).sum(axis=0)
    N = per * n_chunks - o[4]
    d = o[0] / N
    se = math.sqrt(max(o[1] / N - d * d, 0.0) / N)
    return dict(diff=d, se=se, inner_per_path=o[2] / N, frac_differ=o[3] / N, bad=o[4])


if __name__ == "__main__":
    import time
    estimate_rollout(n_paths=500, K=10)
    for eps, K in [(0.3, 100)]:
        t = time.time()
        r = estimate_rollout(eps=eps, K=K, n_paths=2 * 10**5)
        print(f"eps={eps} K={K}: E[L_rho - L_pi1] = {r['diff']:+.5f} +- {r['se']:.5f}   inner estimates per path "
              f"{r['inner_per_path']:.3f}, paths with different loss {r['frac_differ']:.4f}, bad {r['bad']}"
              f"   ({time.time() - t:.0f}s)")
