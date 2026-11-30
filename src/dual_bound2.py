"""
Variant of dual_bound.dual_path_W with a two-component approximate value
function (exploratory; the validated code in dual_bound.py is unchanged):

  Vhat(c) = theta0 + sum_window phi(z_j) + (e^u - 1) * int_H^inf phi,
  phi(z)  = theta1 * kappa_b(z) + theta2 * kappa_b2(z),   theta1, theta2 >= 0,

so the jump of the martingale at a new point y is
  g = min(1 + min(n_k(y), cap) + y - Vhat_k, phi(y)).
phi is decreasing, so on each piece between configuration points the min
switches branch at most once; the crossing is found by bisection.
Everything else (window simulation, bounds for unsimulated arrivals, terminal
value W with sampled points above the window) is identical to dual_path_W.
"""
import math
import os
import sys

import numpy as np
import numba as nb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poisson_core import kap, ktail, next_entry_time, count_below, insert_sorted  # noqa: E402
from dual_bound import kint, relaxed_value, CAPD  # noqa: E402


@nb.njit(cache=True)
def phi(y, b, th1, b2, th2):
    return th1 * kap(y, b) + th2 * kap(y, b2)


@nb.njit(cache=True)
def phi_int(lo, hi, b, th1, b2, th2):
    return th1 * kint(lo, hi, b) + th2 * kint(lo, hi, b2)


@nb.njit(cache=True)
def crossing2(a, b, th1, b2, th2, H):
    """root of a + y = phi(y) on [0, H] (left side minus right side is increasing)."""
    if a - phi(0.0, b, th1, b2, th2) >= 0.0:
        return 0.0
    if a + H - phi(H, b, th1, b2, th2) <= 0.0:
        return H
    lo = 0.0
    hi = H
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if a + mid - phi(mid, b, th1, b2, th2) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@nb.njit(cache=True)
def compensator2(Xs, n, eks, Vk, b, th1, b2, th2, H, cap):
    G = 0.0
    lo = 0.0
    l = 0
    while True:
        hi = Xs[l] / eks if l < n else H
        a = 1.0 + (l if l < cap else cap) - Vk
        ys = crossing2(a, b, th1, b2, th2, H)
        if ys <= lo:
            G += phi_int(lo, H, b, th1, b2, th2)
            break
        if ys >= hi:
            G += a * (hi - lo) + 0.5 * (hi * hi - lo * lo)
        else:
            G += a * (ys - lo) + 0.5 * (ys * ys - lo * lo) + phi_int(ys, hi, b, th1, b2, th2)
        if l >= n:
            break
        lo = hi
        l += 1
    return G


@nb.njit(cache=True)
def dual_path_W2(b, theta0, th1, b2, th2, H, T, dt, S, hW, margin, Xs, ins, zbuf, Htop, cap):
    u = 0.0
    n = 0
    M = 0.0
    best = 1e300
    src = 0
    t_arr = -math.log(1.0 - np.random.random()) / H
    t_ent = next_entry_time(0.0, H)
    tailH = th1 * ktail(H, b) + th2 * ktail(H, b2)
    ks = 0.0
    while ks < T - 1e-12:
        ke = min(ks + dt, T)
        eks = math.exp(ks)
        S1 = 0.0
        for j in range(n):
            S1 += phi(Xs[j] / eks, b, th1, b2, th2)
        Vk = theta0 + S1 + (eks - 1.0) * tailH
        G = compensator2(Xs, n, eks, Vk, b, th1, b2, th2, H, cap)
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
                if n >= CAPD:
                    return best, M, -1
                Xs[n] = H * math.exp(cur)
                n += 1
                t_ent = next_entry_time(cur, H)
                continue
            t_arr = cur - math.log(1.0 - np.random.random()) / H
            y = H * np.random.random()
            X = y * math.exp(cur)
            N = count_below(Xs, n, X)
            L = 1.0 + (N if N < cap else cap) + y
            Xk = y * eks
            nk = count_below(Xs, n, Xk)
            for q in range(nins):
                if ins[q] < Xk:
                    nk -= 1
            a = 1.0 + (nk if nk < cap else cap) - Vk
            gl = a + y
            gr = phi(y, b, th1, b2, th2)
            g = gl if gl < gr else gr
            M += g
            if M > Mmax:
                Mmax = M
            if L - M < best:
                best = L - M
                src = 0
            if n >= CAPD:
                return best, M, -1
            insert_sorted(Xs, n, X, N)
            n += 1
            if nins < ins.shape[0]:
                ins[nins] = X
                nins += 1
            else:
                return best, M, -2
        M -= G * (ke - cur)
        if M > Mmax:
            Mmax = M
        bnd = 1.0 + (n_start if n_start < cap else cap) + H - Mmax
        if bnd < best:
            best = bnd
            src = 1
        ks = ke
    eT = math.exp(T)
    for j in range(n):
        zbuf[j] = Xs[j] / eT
    m = n
    if Htop > H:
        lam = (eT - 1.0) * (Htop - H)
        k = np.random.poisson(lam)
        if n + k > zbuf.shape[0]:
            return best, M, -3
        for j in range(k):
            zbuf[n + j] = H + (Htop - H) * np.random.random()
        zbuf[n:n + k] = np.sort(zbuf[n:n + k])
        m = n + k
    W = relaxed_value(zbuf, m, S, hW, cap) - margin
    if W - M < best:
        best = W - M
        src = 2
    return best, M, src


@nb.njit(parallel=True, cache=True)
def run_dual_W2(b, theta0, th1, b2, th2, H, T, dt, S, hW, margin, n_chunks, per, seed, Htop, cap):
    out = np.zeros((n_chunks, 8))
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 6007 * c)
        Xs = np.empty(CAPD + 1)
        ins = np.empty(4096)
        zbuf = np.empty(CAPD + 1)
        for _ in range(per):
            best, MT, src = dual_path_W2(b, theta0, th1, b2, th2, H, T, dt, S, hW, margin, Xs, ins, zbuf,
                                         Htop, cap)
            if src < 0:
                out[c, 7] += 1.0
                continue
            out[c, 0] += best
            out[c, 1] += best * best
            out[c, 2] += MT
            out[c, 3] += MT * MT
            out[c, 4 + src] += 1.0
    return out


def estimate_dual_W2(b=1.9469, theta0=2.30, theta1=0.95, b2=1.5, theta2=0.0, H=6.0, T=3.5, dt=0.01,
                     S=10.0, hW=0.01, margin=1e-4, n_paths=10**5, seed=4711, n_chunks=256, Htop=30.0,
                     cap=1 << 30):
    per = max(1, n_paths // n_chunks)
    o = run_dual_W2(b, theta0, theta1, b2, theta2, H, T, dt, S, hW, margin, n_chunks, per, seed,
                    Htop, cap).sum(axis=0)
    N = per * n_chunks - o[7]
    mval = o[0] / N
    se = math.sqrt(max(o[1] / N - mval * mval, 0.0) / N)
    mt = o[2] / N
    mtse = math.sqrt(max(o[3] / N - mt * mt, 0.0) / N)
    return dict(lb=mval, se=se, MT=mt, MT_se=mtse, frac_src=o[4:7] / N, bad=o[7])


def test_compensator2(n_trials=300, seed=11):
    """closed-form compensator of the two-component version against quadrature."""
    from scipy.integrate import quad
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_trials):
        b, b2 = rng.uniform(1.3, 3.0), rng.uniform(1.2, 3.0)
        th1, th2 = rng.uniform(0.3, 1.2), rng.uniform(0.0, 0.6)
        H = 6.0
        eu = math.exp(rng.uniform(0, 3))
        z = np.sort(rng.uniform(0, H, rng.poisson(H * (eu - 1) + 1)))
        Vk = rng.uniform(1.5, 3.0) + sum(phi(v, b, th1, b2, th2) for v in z)
        cap = int(rng.choice([1, 2, 1 << 30]))
        Xs = z * eu
        Gc = compensator2(Xs, len(z), eu, Vk, b, th1, b2, th2, H, cap)

        def g(y):
            ny = np.searchsorted(z, y)
            return min(1.0 + min(ny, cap) + y - Vk, phi(y, b, th1, b2, th2))
        kinks = [crossing2(1.0 + min(l, cap) - Vk, b, th1, b2, th2, H) for l in range(len(z) + 1)]
        pts = sorted(p for p in list(z) + [b, b2] + kinks if 0 < p < H)
        Gq = quad(g, 0.0, H, points=pts, limit=4000, epsabs=1e-11, epsrel=1e-11)[0]
        worst = max(worst, abs(Gc - Gq) / (1 + abs(Gq)))
    return worst


if __name__ == "__main__":
    print("max relative compensator discrepancy:", test_compensator2())
