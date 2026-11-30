"""
Independent (slow, pure Python) re-implementation of the attempt-3 dual lower
bound, used only to cross-check dual_bound.dual_path_W.

Differences from the numba code: points are generated once in ORIGINAL
coordinates (t, x) on the rectangle [0, t_T] x [0, H/(1 - t_T)]; ranks are
counted directly; kappa_b, its tail integral and the compensator are computed by
numerical quadrature (scipy.quad) instead of closed forms; the terminal value W
is obtained with scipy's solve_ivp (RK45, tight tolerances) instead of fixed-step
RK4.  Same mathematical definitions:
  Vhat(c) = A(b) + sum_window kappa_b(z) + (e^u - 1) int_H^inf kappa_b
  g_k(y)  = min(1 + n_k(y) + y - Vhat_k, kappa_b(y))  for y < H, 0 otherwise
  bound   = E[ min( window arrivals L - M, above-H bound, W(c_T) - M_T ) ].
"""
import math
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

B = 1.9469


def kappa_quad(z, b=B):
    """P(z e^{-S} < Y), S ~ Exp(b), Y ~ U(0, b):  (1/b) int_0^b min(1, (y/z)^b) dy, by quadrature."""
    if z <= 0:
        return 1.0
    f = lambda y: min(1.0, (y / z) ** b)
    pts = [z] if z < b else None
    return quad(f, 0.0, b, points=pts, epsabs=1e-13, epsrel=1e-13)[0] / b


# kappa tabulated by quadrature on a fine grid (independent of the closed form)
ZG = np.concatenate([np.linspace(0.0, 12.0, 24001), np.linspace(12.0, 400.0, 20001)[1:]])
KG = np.array([kappa_quad(z) for z in ZG])
GL_X, GL_W = np.polynomial.legendre.leggauss(24)


def kappa_num(z):
    return np.interp(z, ZG, KG)


KT_CACHE = {}


def ktail_num(H, b=B):
    if H not in KT_CACHE:
        # tabulated part up to 400 plus quadrature beyond
        m = ZG >= H
        zz, kk = ZG[m], KG[m]
        part = np.trapezoid(kk, zz) if hasattr(np, "trapezoid") else np.trapz(kk, zz)
        rest = quad(lambda z: kappa_quad(z, b), 400.0, math.inf, epsabs=1e-13, limit=200)[0]
        KT_CACHE[H] = part + rest
    return KT_CACHE[H]


def A_of(b=B):
    return 1.0 + 0.5 * b + 1.0 / (b * b - 1.0)


def gl_int(f, lo, hi):
    xm, xr = 0.5 * (hi + lo), 0.5 * (hi - lo)
    return xr * np.dot(GL_W, f(xm + xr * GL_X))


def compensator(zs, Vk, H, theta1=1.0, b=B):
    edges = [0.0] + [z for z in zs if z < H] + [H]
    tot = 0.0
    for idx, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if hi <= lo:
            continue
        a = 1.0 + idx - Vk
        f = lambda y: np.minimum(a + y, theta1 * kappa_num(y))
        h = lambda y: a + y - theta1 * float(kappa_num(y))
        cuts = [lo]
        if h(lo) < 0.0 < h(hi):
            cuts.append(brentq(h, lo, hi, xtol=1e-14))
        cuts.append(hi)
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            sub = [c0] + ([b] if c0 < b < c1 else []) + [c1]
            for d0, d1 in zip(sub[:-1], sub[1:]):
                tot += gl_int(f, d0, d1)
    return tot


def relaxed_W(zs, S=10.0):
    n = len(zs)
    if n == 0:
        return 1.0

    def F(s, w):
        es = math.exp(-s)
        tot, lo = 0.0, 0.0
        for k in range(n + 1):
            c = w[0] - 1.0 - k
            if c <= lo:
                break
            hi = zs[k] * es if k < n else math.inf
            top = min(c, hi)
            tot += c * (top - lo) - 0.5 * (top * top - lo * lo)
            lo = hi
        return [tot]
    wS = (1.0 + n) * (1.0 - zs[-1] * math.exp(-S))
    sol = solve_ivp(F, (S, 0.0), [wS], rtol=1e-10, atol=1e-10, method="RK45")
    return sol.y[0, -1]


def one_path(rng, H, T, dt, theta0, theta1_0, slope=0.0, Htop=0.0):
    tT = 1.0 - math.exp(-T)
    xmax = H / (1.0 - tT)
    npts = rng.poisson(tT * xmax)
    t = np.sort(rng.uniform(0.0, tT, npts))
    x = rng.uniform(0.0, xmax, npts)
    KH = ktail_num(H)
    A = A_of()
    M = 0.0
    best = math.inf
    nk_steps = int(round(T / dt))
    i = 0
    for k in range(nk_steps):
        uk, ue = k * dt, (k + 1) * dt
        tk, te = 1.0 - math.exp(-uk), 1.0 - math.exp(-ue)
        theta1 = theta1_0 + slope * uk
        past = t < tk
        zk = np.sort((1.0 - tk) * x[past])
        zk = zk[zk < H]
        Vk = theta0 + theta1 * (float(np.sum(kappa_num(zk))) + (math.exp(uk) - 1.0) * KH)
        G = compensator(zk, Vk, H, theta1)
        Mmax = M
        ucur = uk
        while i < npts and t[i] < te:
            ui = -math.log(1.0 - t[i])
            M -= G * (ui - ucur)
            Mmax = max(Mmax, M)
            ucur = ui
            y = (1.0 - t[i]) * x[i]
            if y < H:
                ny = np.searchsorted(zk, y)
                g = min(1.0 + ny + y - Vk, theta1 * float(kappa_num(y)))
                M += g
                Mmax = max(Mmax, M)
                L = 1.0 + np.count_nonzero((t[:i] < t[i]) & (x[:i] < x[i])) + y
                best = min(best, L - M)
            i += 1
        M -= G * (ue - ucur)
        Mmax = max(Mmax, M)
        best = min(best, 1.0 + len(zk) + H - Mmax)
    zT = np.sort((1.0 - tT) * x)
    zT = zT[zT < H]
    if Htop > H:
        # points above the window at T: Poisson with intensity e^T - 1 on (H, Htop)
        extra = rng.uniform(H, Htop, rng.poisson((math.exp(T) - 1.0) * (Htop - H)))
        zT = np.sort(np.concatenate([zT, extra]))
    W = relaxed_W(zT) - 1e-4
    best = min(best, W - M)
    return best, M


def worker(args):
    n_paths, T, dt, theta0, theta1, slope, Htop, seed = args
    rng = np.random.default_rng(seed)
    out = [one_path(rng, 6.0, T, dt, theta0, theta1, slope, Htop) for _ in range(n_paths)]
    return np.array(out)


if __name__ == "__main__":
    # usage: python dual_check_python.py n_paths T dt theta0 theta1 seed slope Htop [n_proc]
    n_paths = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    T = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    dt = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
    theta0 = float(sys.argv[4]) if len(sys.argv) > 4 else A_of()
    theta1 = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 20261129
    slope = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
    Htop = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
    n_proc = int(sys.argv[9]) if len(sys.argv) > 9 else 1
    if n_proc == 1:
        res = worker((n_paths, T, dt, theta0, theta1, slope, Htop, seed))
    else:
        from concurrent.futures import ProcessPoolExecutor
        per = n_paths // n_proc
        jobs = [(per, T, dt, theta0, theta1, slope, Htop, seed + 7 * k) for k in range(n_proc)]
        with ProcessPoolExecutor(n_proc) as ex:
            res = np.concatenate(list(ex.map(worker, jobs)))
        n_paths = per * n_proc
    vals, ms = res[:, 0], res[:, 1]
    print(f"python check: T={T} dt={dt} theta0={theta0} theta1={theta1} slope={slope} Htop={Htop} paths={n_paths}: "
          f"LB {vals.mean():.4f} +- {vals.std(ddof=1)/math.sqrt(n_paths):.4f}"
          f"   M_T {ms.mean():.3f} +- {ms.std(ddof=1)/math.sqrt(n_paths):.3f}")
