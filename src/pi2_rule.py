"""
Second policy-improvement step for the upper bound (research log round 14).

pi_2 stops at a new point y at time u when
    L = 1 + N(<y) + y  <  Vhat(c + y) - delta,
    Vhat(c) = beta_0(u) + sum_i beta_i(u) S_i(c),
    S_i(c)  = sum_window kappa_{b_i}(z_j) + (e^u - 1) int_H^inf kappa_{b_i},
where Vhat is the least-squares fit of the continuation value of pi_1
(regress_pi1.py) and the coefficients are interpolated linearly in u between
the midpoints of the regression time bins.  Arrivals with y >= H are never
accepted; after T_switch the rule switches to the constant-threshold memoryless
rule b with the exact conditional tail (as pi_1 does).  Every ingredient is
known at the decision time, so pi_2 is a stopping rule and its expected loss
is an upper bound on v.

Estimators.  On every path the three rules pi_2, pi_1 and the memoryless rule b
are run on the same point process (all with the same switch time).
  * A(b) + E[L_pi2 - L_mem]: control variate with the memoryless rule, whose
    value A(b) is known exactly (as for pi_1 in round 5);
  * E[L_pi2 - L_pi1]: the paired difference to pi_1, whose variance is much
    smaller because the two rules usually stop at the same point; added to the
    value of pi_1 from round 5 (2.307608 +- 0.000042 for H = 6, T = 3) it gives
    the value of pi_2 with that switch time.
"""
import math
import os
import sys

import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from poisson_core import (A_of, kap, ktail, next_entry_time, count_below, insert_sorted,  # noqa: E402
                          window_kappa_sum, CAP)


@nb.njit(cache=True)
def coef_at(ut, beta, u, i):
    m = ut.shape[0]
    if m == 1 or u <= ut[0]:
        return beta[0, i]
    if u >= ut[m - 1]:
        return beta[m - 1, i]
    k = 0
    while ut[k + 1] < u:
        k += 1
    w = (u - ut[k]) / (ut[k + 1] - ut[k])
    return beta[k, i] + w * (beta[k + 1, i] - beta[k, i])


@nb.njit(cache=True)
def pi2_paired_path(b, bs, ut, beta, delta, H, T_switch, Xs):
    """Returns (L_pi2, L_pi1, L_mem, flag); flag = 1 if some rule reached the
    tail, 0 otherwise, -1 on overflow."""
    nb_ = bs.shape[0]
    Ab = A_of(b)
    n = 0
    t_arr = -math.log(1.0 - np.random.random()) / H
    t_ent = next_entry_time(0.0, H)
    L2 = -1.0
    L1 = -1.0
    Lm = -1.0
    while True:
        if t_arr >= T_switch and t_ent >= T_switch:
            break
        if t_ent < t_arr:
            u = t_ent
            if n >= CAP:
                return -1.0, -1.0, -1.0, -1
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
        if Lm < 0.0 and y < b:
            Lm = L
        if L1 < 0.0 or L2 < 0.0:
            eu = math.exp(u)
            if L1 < 0.0:
                S = window_kappa_sum(Xs, n, u, b)
                if L < Ab + kap(y, b) + S + (eu - 1.0) * ktail(H, b):
                    L1 = L
            if L2 < 0.0:
                V = coef_at(ut, beta, u, 0)
                for i in range(nb_):
                    Si = window_kappa_sum(Xs, n, u, bs[i]) + (eu - 1.0) * ktail(H, bs[i]) + kap(y, bs[i])
                    V += coef_at(ut, beta, u, i + 1) * Si
                if L < V - delta:
                    L2 = L
        if L2 >= 0.0 and L1 >= 0.0 and Lm >= 0.0:
            return L2, L1, Lm, 0
        if n >= CAP:
            return -1.0, -1.0, -1.0, -1
        insert_sorted(Xs, n, X, N)
        n += 1
    tail = Ab + window_kappa_sum(Xs, n, T_switch, b) + (math.exp(T_switch) - 1.0) * ktail(H, b)
    if L2 < 0.0:
        L2 = tail
    if L1 < 0.0:
        L1 = tail
    if Lm < 0.0:
        Lm = tail
    return L2, L1, Lm, 1


@nb.njit(parallel=True, cache=True)
def run_pi2(b, bs, ut, beta, delta, H, T_switch, n_chunks, per, seed):
    out = np.zeros((n_chunks, 8))
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 7919 * c)
        Xs = np.empty(CAP + 1)
        for _ in range(per):
            L2, L1, Lm, f = pi2_paired_path(b, bs, ut, beta, delta, H, T_switch, Xs)
            if f < 0:
                out[c, 7] += 1.0
                continue
            d = L2 - Lm
            out[c, 0] += d
            out[c, 1] += d * d
            e = L2 - L1
            out[c, 2] += e
            out[c, 3] += e * e
            out[c, 4] += L1 - Lm
            out[c, 5] += (L1 - Lm) ** 2
            out[c, 6] += 1.0 if L2 != L1 else 0.0
    return out


def estimate_pi2(bs, ut, beta, b=1.9469, delta=0.0, H=6.0, T_switch=3.0, n_paths=10**6, seed=6101, n_chunks=512):
    per = max(1, n_paths // n_chunks)
    o = run_pi2(b, np.asarray(bs, float), np.asarray(ut, float), np.asarray(beta, float), delta, H, T_switch,
                n_chunks, per, seed).sum(axis=0)
    N = n_chunks * per - o[7]

    def ms(s1, s2):
        m = s1 / N
        return m, math.sqrt(max(s2 / N - m * m, 0.0) / N)
    d2m, d2m_se = ms(o[0], o[1])
    d21, d21_se = ms(o[2], o[3])
    d1m, d1m_se = ms(o[4], o[5])
    return dict(cv=A_of(b) + d2m, cv_se=d2m_se, diff_pi1=d21, diff_pi1_se=d21_se,
                pi1_cv=A_of(b) + d1m, pi1_cv_se=d1m_se, frac_differ=o[6] / N, bad=o[7], n=N)
