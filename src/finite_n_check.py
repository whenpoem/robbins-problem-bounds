"""
Independent check of the rule values with n i.i.d. U(0,1) observations and
TRUE final ranks (no Poisson window, no conditional expectations, no tail
formula).  Both rules are applied to the same sample (paired comparison).

At step i (1-based) the observation is x_i = n U_i, the remaining fraction is
s_i = (n - i)/n, the scaled value is y = s_i x_i and past points have scaled
values z_j = s_i x_j.  The last observation is accepted if nothing was chosen.

Rules
  memoryless(b):  stop iff y < b
  pi1(b, delta):  stop iff 1 + N + y < A(b) + kappa_b(y) + sum_j kappa_b(z_j) - delta
                  N = number of past observations below x_i.

sum_j kappa_b(z_j) is computed exactly with two Fenwick trees over the ranks of
the n values: for z_j <= b, kappa = 1 - s n U_j/(b+1) (needs count and sum of
U_j); for z_j > b, kappa = b^b/(b+1) * (s n U_j)^(-b) (needs sum of U_j^(-b)).
"""
import math
import sys
import numpy as np
import numba as nb


@nb.njit(cache=True)
def fen_add(tree, i, v):
    n = tree.shape[0] - 1
    i += 1
    while i <= n:
        tree[i] += v
        i += i & (-i)


@nb.njit(cache=True)
def fen_sum(tree, i):
    """sum of entries with index < i."""
    s = 0.0
    while i > 0:
        s += tree[i]
        i -= i & (-i)
    return s


@nb.njit(cache=True)
def lower_index(sortedU, v):
    lo = 0
    hi = sortedU.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if sortedU[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo


@nb.njit(cache=True)
def one_path(n, b, delta, U, order, rank_of, cnt, sumU, sumP):
    A = 1.0 + 0.5 * b + 1.0 / (b * b - 1.0)
    cb = b ** b / (b + 1.0)
    sortedU = U[order]
    for k in range(n + 1):
        cnt[k] = 0.0
        sumU[k] = 0.0
        sumP[k] = 0.0
    r_mem = -1
    r_pi = -1
    for i in range(1, n + 1):
        Ui = U[i - 1]
        ri = rank_of[i - 1]          # 0-based rank among all n values
        s = (n - i) / n
        x = n * Ui
        y = s * x
        N = fen_sum(cnt, ri)          # past values below U_i
        if r_mem < 0 and (y < b or i == n):
            r_mem = ri + 1
        if r_pi < 0:
            if i == n:
                r_pi = ri + 1
            else:
                # split point: z_j <= b  <=>  U_j <= b/(s n)
                if s > 0.0:
                    k = lower_index(sortedU, b / (s * n) * (1.0 + 1e-15))
                else:
                    k = n
                c_lo = fen_sum(cnt, k)
                u_lo = fen_sum(sumU, k)
                p_all = fen_sum(sumP, n)
                p_lo = fen_sum(sumP, k)
                S = c_lo - s * n * u_lo / (b + 1.0)
                if s > 0.0:
                    S += cb * (s * n) ** (-b) * (p_all - p_lo)
                ky = 1.0 - y / (b + 1.0) if y <= b else (b / y) ** b / (b + 1.0)
                L = 1.0 + N + y
                if L < A + ky + S - delta:
                    r_pi = ri + 1
        if r_mem > 0 and r_pi > 0:
            break
        fen_add(cnt, ri, 1.0)
        fen_add(sumU, ri, Ui)
        fen_add(sumP, ri, Ui ** (-b))
    return r_mem, r_pi


@nb.njit(parallel=True, cache=True)
def run(n, b, delta, n_chunks, per, seed):
    out = np.zeros((n_chunks, 5))
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 104729 * c)
        cnt = np.zeros(n + 1)
        sumU = np.zeros(n + 1)
        sumP = np.zeros(n + 1)
        rank_of = np.empty(n, dtype=np.int64)
        a = 0.0
        a2 = 0.0
        p = 0.0
        p2 = 0.0
        d2 = 0.0
        for _ in range(per):
            U = np.random.random(n)
            order = np.argsort(U)
            for k in range(n):
                rank_of[order[k]] = k
            rm, rp = one_path(n, b, delta, U, order, rank_of, cnt, sumU, sumP)
            a += rm
            a2 += rm * rm
            p += rp
            p2 += rp * rp
            d2 += (rp - rm) * (rp - rm)
        out[c, 0] = a
        out[c, 1] = a2
        out[c, 2] = p
        out[c, 3] = p2
        out[c, 4] = d2
    return out


def estimate(n, b=1.9469, delta=0.0, n_paths=10**6, seed=2026, n_chunks=320):
    per = max(1, n_paths // n_chunks)
    o = run(n, b, delta, n_chunks, per, seed).sum(axis=0)
    N = per * n_chunks
    mm, mp = o[0] / N, o[2] / N
    sm = math.sqrt((o[1] / N - mm ** 2) / N)
    sp = math.sqrt((o[3] / N - mp ** 2) / N)
    dd = mp - mm
    sd = math.sqrt((o[4] / N - dd ** 2) / N)
    return mm, sm, mp, sp, dd, sd


if __name__ == "__main__":
    import time
    estimate(50, n_paths=1000)
    for n, paths in [(50, 4 * 10**6), (200, 2 * 10**6), (1000, 10**6), (5000, 2 * 10**5)]:
        t = time.time()
        mm, sm, mp, sp, dd, sd = estimate(n, n_paths=paths)
        print(f"n={n:5d}: memoryless {mm:.4f}+-{sm:.4f}  pi1 {mp:.4f}+-{sp:.4f}  "
              f"diff {dd:.4f}+-{sd:.4f}  ({time.time()-t:.0f}s)", flush=True)
