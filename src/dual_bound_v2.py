"""
Dual (martingale) lower bound for Robbins' problem, version 2 (research log
round 12 onward).

The martingale, the window simulation before the truncation time T and the
treatment of arrivals above the window are exactly those of
dual_bound.dual_path_W (round 6-10; see the docstring of dual_bound.py and the
appendix of the research log).  Two things change.

1. The terminal value W(c_T) is the RIGOROUS lower bound of relaxed_rigorous.py
   (one-step "prophet within the step" inequality, valid for any grid), with no
   error margin.  It replaces RK4 minus 1e-4.

2. W is evaluated on three grids of increasing accuracy, and a finer grid is used
   only when it can matter.  Every grid gives a valid lower bound W_i <= V(c_T),
   so the path value  min(I_T, max_i W_i - M_T)  is valid whatever the stopping
   point of the refinement is.  A finer grid is computed only when the current
   max_i W_i - M_T is below the running infimum I_T (otherwise the minimum is
   I_T anyway).
       grid 1: steps 5e-3 / 1e-2 / 2e-2 / 5e-2 / 0.1 on [0,.5,1.5,3,6,S1]   (error ~0.5-1)
       grid 2: steps 1e-3 / 2e-3 / 5e-3 / 2e-2   on [0,1,3,6,S1]           (error ~0.06-0.14)
       grid 3: steps 2e-4 / 5e-4 / 2e-3 / 1e-2   on [0,1,3,6,S3]           (error ~0.015-0.03)
   with S1 = 10 and S3 = 14 by default (errors measured against RK4 with
   h = 0.001 on configurations of the size met at T = 3.5 and 4).
"""
import math
import os
import sys

import numba as nb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poisson_core import kap, ktail, next_entry_time, count_below, insert_sorted  # noqa: E402
from dual_bound import kint, crossing, CAPD  # noqa: E402
from relaxed_rigorous import relaxed_value_rig  # noqa: E402


def piecewise_grid(edges, steps):
    pts = [0.0]
    for a, b, h in zip(edges[:-1], edges[1:], steps):
        m = max(1, int(round((b - a) / h)))
        pts += list(np.linspace(a, b, m + 1)[1:])
    return np.array(pts)


def default_grids(S1=10.0, S3=14.0):
    g1 = piecewise_grid([0, 0.5, 1.5, 3, 6, S1], [5e-3, 1e-2, 2e-2, 5e-2, 1e-1])
    g2 = piecewise_grid([0, 1, 3, 6, S1], [1e-3, 2e-3, 5e-3, 2e-2])
    g3 = piecewise_grid([0, 1, 3, 6, S3], [2e-4, 5e-4, 2e-3, 1e-2])
    return g1, g2, g3


@nb.njit(cache=True)
def interp_tab(ut, tab, u):
    """Piecewise-linear interpolation of tab on the knots ut, constant outside."""
    m = ut.shape[0]
    if m == 1 or u <= ut[0]:
        return tab[0]
    if u >= ut[m - 1]:
        return tab[m - 1]
    k = 0
    while ut[k + 1] < u:
        k += 1
    w = (u - ut[k]) / (ut[k + 1] - ut[k])
    return tab[k] + w * (tab[k + 1] - tab[k])


@nb.njit(cache=True)
def dual_path_R(b, ut, th0t, th1t, H, T, dt, lam, Xs, ins, zbuf, Htop, cap, g1, g2, g3):
    """One path.  Returns (path value, M_T, src, level, W) where src = 0 (infimum at
    an arrival before T), 1 (bound for arrivals above the window), 2 (terminal
    term), negative on buffer overflow; level = number of W grids evaluated.
    The coefficients theta0, theta1 of Vhat on the interval starting at u_k are
    interp_tab(ut, th0t, u_k), interp_tab(ut, th1t, u_k): known at u_k, hence
    predictable, so M is a martingale for any tables (round 13).
    Reference time (round 13): the jump function of the interval [u_k, u_k + dt)
    uses the configuration of the interval start decayed deterministically to
    um = u_k + lam * dt (points that arrive or enter during the interval are
    excluded), which is again known at u_k.  lam = 0 is the construction of
    rounds 6-12; lam = 1/2 removes the first-order lag."""
    n = 0
    M = 0.0
    best = 1e300
    src = 0
    t_arr = -math.log(1.0 - np.random.random()) / H
    t_ent = next_entry_time(0.0, H)
    ks = 0.0
    while ks < T - 1e-12:
        ke = min(ks + dt, T)
        eum = math.exp(ks + lam * (ke - ks))
        theta0 = interp_tab(ut, th0t, ks)
        theta1 = interp_tab(ut, th1t, ks)
        S1 = 0.0
        for j in range(n):
            S1 += kap(Xs[j] / eum, b)
        Vk = theta0 + theta1 * (S1 + (eum - 1.0) * ktail(H, b))
        # compensator rate G = int_0^H g_k(y) dy (piecewise closed form)
        G = 0.0
        lo = 0.0
        l = 0
        while True:
            hi = Xs[l] / eum if l < n else H
            a = 1.0 + (l if l < cap else cap) - Vk
            ys = crossing(a, b, theta1, H)
            if ys <= lo:
                G += theta1 * kint(lo, H, b)
                break
            if ys >= hi:
                G += a * (hi - lo) + 0.5 * (hi * hi - lo * lo)
            else:
                G += a * (ys - lo) + 0.5 * (ys * ys - lo * lo) + theta1 * kint(ys, hi, b)
            if l >= n:
                break
            lo = hi
            l += 1
        n_start = n
        nins = 0
        Mmax = M
        cur = ks
        while True:
            nxt = t_arr if t_arr < t_ent else t_ent
            if nxt >= ke:
                break
            M -= G * (nxt - cur)
            if M > Mmax:
                Mmax = M
            cur = nxt
            if t_ent < t_arr:
                # an old point enters the window from above: no jump of M
                if n >= CAPD:
                    return best, M, -1, 0, 0.0
                Xs[n] = H * math.exp(cur)
                n += 1
                t_ent = next_entry_time(cur, H)
                # entered points are excluded from the frozen configuration
                if nins < ins.shape[0]:
                    ins[nins] = Xs[n - 1]
                    nins += 1
                else:
                    return best, M, -2, 0, 0.0
                continue
            t_arr = cur - math.log(1.0 - np.random.random()) / H
            y = H * np.random.random()
            X = y * math.exp(cur)
            N = count_below(Xs, n, X)
            L = 1.0 + (N if N < cap else cap) + y
            # jump g_k(y), with the configuration frozen at the interval start
            Xk = y * eum
            nk = count_below(Xs, n, Xk)
            for q in range(nins):
                if ins[q] < Xk:
                    nk -= 1
            a = 1.0 + (nk if nk < cap else cap) - Vk
            gl = a + y
            gr = theta1 * kap(y, b)
            g = gl if gl < gr else gr
            M += g
            if M > Mmax:
                Mmax = M
            if L - M < best:
                best = L - M
                src = 0
            if n >= CAPD:
                return best, M, -1, 0, 0.0
            insert_sorted(Xs, n, X, N)
            n += 1
            if nins < ins.shape[0]:
                ins[nins] = X
                nins += 1
            else:
                return best, M, -2, 0, 0.0
        M -= G * (ke - cur)
        if M > Mmax:
            Mmax = M
        # arrivals with y >= H in this interval: L >= 1 + n_start + H, M <= Mmax
        bnd = 1.0 + (n_start if n_start < cap else cap) + H - Mmax
        if bnd < best:
            best = bnd
            src = 1
        ks = ke
    # ---- terminal term ----
    eT = math.exp(T)
    for j in range(n):
        zbuf[j] = Xs[j] / eT
    m = n
    if Htop > H:
        lam = (eT - 1.0) * (Htop - H)
        k = np.random.poisson(lam)
        if n + k > zbuf.shape[0]:
            return best, M, -3, 0, 0.0
        for j in range(k):
            zbuf[n + j] = H + (Htop - H) * np.random.random()
        zbuf[n:n + k] = np.sort(zbuf[n:n + k])
        m = n + k
    W = relaxed_value_rig(zbuf, m, g1, cap)
    level = 1
    if W - M < best:
        W2 = relaxed_value_rig(zbuf, m, g2, cap)
        if W2 > W:
            W = W2
        level = 2
        if W - M < best:
            W3 = relaxed_value_rig(zbuf, m, g3, cap)
            if W3 > W:
                W = W3
            level = 3
    if W - M < best:
        best = W - M
        src = 2
    return best, M, src, level, W


@nb.njit(parallel=True, cache=True)
def run_dual_Rt_paths(b, ut, th0t, th1t, H, T, dt, lam, n_chunks, per, seed, Htop, cap, g1, g2, g3):
    """Per-path values with time-dependent coefficient tables; chunk c uses
    np.random.seed(seed + 6007 c)."""
    best_all = np.empty(n_chunks * per)
    mt_all = np.empty(n_chunks * per)
    src_all = np.empty(n_chunks * per, dtype=np.int64)
    lev_all = np.empty(n_chunks * per, dtype=np.int64)
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 6007 * c)
        Xs = np.empty(CAPD + 1)
        ins = np.empty(4096)
        zbuf = np.empty(CAPD + 1)
        for i in range(per):
            best, MT, src, lev, W = dual_path_R(b, ut, th0t, th1t, H, T, dt, lam, Xs, ins, zbuf, Htop, cap, g1, g2, g3)
            best_all[c * per + i] = best
            mt_all[c * per + i] = MT
            src_all[c * per + i] = src
            lev_all[c * per + i] = lev
    return best_all, mt_all, src_all, lev_all


def run_dual_R_paths(b, theta0, theta1, H, T, dt, n_chunks, per, seed, Htop, cap, g1, g2, g3, lam=0.0):
    """Constant coefficients theta0, theta1 (the setting of rounds 10-13)."""
    one = np.zeros(1)
    return run_dual_Rt_paths(b, one, one + theta0, one + theta1, H, T, dt, lam, n_chunks, per, seed, Htop, cap,
                             g1, g2, g3)


def estimate_dual_R(b=1.9469, theta0=2.30, theta1=0.95, H=6.0, T=3.5, dt=0.01, Htop=30.0,
                    n_paths=10**5, seed=5001, n_chunks=256, cap=1 << 30, grids=None):
    if grids is None:
        grids = default_grids()
    per = max(1, n_paths // n_chunks)
    best, mt, src, lev = run_dual_R_paths(b, theta0, theta1, H, T, dt, n_chunks, per, seed, Htop, cap, *grids)
    good = src >= 0
    x = best[good]
    N = x.size
    return dict(lb=float(x.mean()), se=float(x.std(ddof=1) / math.sqrt(N)), n=N, bad=int((~good).sum()),
                MT=float(mt[good].mean()), MT_se=float(mt[good].std(ddof=1) / math.sqrt(N)),
                frac_src=[float(np.mean(src[good] == s)) for s in range(3)],
                frac_level=[float(np.mean(lev[good] == k)) for k in (1, 2, 3)], values=x)
