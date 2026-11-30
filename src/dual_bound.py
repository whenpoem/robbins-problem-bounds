"""
Martingale-dual (information-relaxation) lower bound for the limit value v of
Robbins' problem, and a validation of the method on the truncated problem A_1.

THE FINAL RESULT (v >= 2.2976, research log round 10) COMES FROM dual_path_W /
run_dual_W_paths further below: full window up to time T, then the terminal term
W(c_T) - M_T, where W is the value of a relaxed problem (relaxed_value) and the
points above the window at T are sampled from their conditional Poisson law.
The functions dual_path / run_dual / estimate_dual implement the first two
attempts (K lowest points tracked after T; martingale frozen at T), which fail
for Robbins' problem but, in mode 1 with continued tracking, validate the
construction on A_1.  Their description follows.

Duality.  Let L_i be the conditional expected loss of stopping at arrival i and
let M be any martingale with M_0 = 0 that is stopped at a fixed time T.  For
every stopping rule tau,  E[L_tau] = E[L_tau - M_tau] >= E[ inf_i (L_i - M_{u_i}) ].
Hence  v >= E[ inf_i (L_i - M_{u_i}) ]  (inf over ALL arrivals, at all times).

Martingale.  On time intervals [u_k, u_k + dt) we freeze a function g_k(y)
(computed from the configuration at u_k, hence predictable) and set
    M_u = sum_{arrivals i <= u, y_i < H} g_{k(i)}(y_i) - sum_k int g_k(y) dy * (length).
Arrivals with y >= H get g = 0.  The compensator is computed exactly.

  mode 0 (Robbins):  Vhat(c) = theta0 + theta1 * (sum_window kappa_b(z_j) + (e^u-1) ktail_b(H)),
                     g_k(y) = min(1 + n_k(y) + y - Vhat_k, theta1 * kappa_b(y)),
                     n_k(y) = number of window points at time u_k below y.
  mode 1 (A_1 test): loss 1 + min(N,1) + y, Vhat(c) = V_1(z_1) (exact value function
                     on the current minimum, tabulated), g_k(y) = min(1 + y, V_1(y)) - V_1(z_1)
                     for y < z_1 and 0 otherwise.

Terms of the infimum that are not simulated exactly are replaced by LOWER bounds:
  * arrivals with y >= H before T:  L >= 1 + n(u) + H  (mode 0), L >= 2 + H (mode 1);
    combined with the maximum of M over the interval;
  * arrivals after T (M frozen at M_T): arrivals that could beat the current best
    must have fewer than K' points below them, K' = ceil(best + M_T - 1); these are
    simulated exactly (arrivals below the moving K'-th lowest point), all others
    are bounded by 1 + K' - M_T.
"""
import math
import os
import sys
import numpy as np
import numba as nb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poisson_core import kap, kint0, ktail, next_entry_time, count_below, insert_sorted, A_of  # noqa: E402

CAPD = 1 << 15


@nb.njit(cache=True)
def kint(lo, hi, b):
    return kint0(hi, b) - kint0(lo, b)


@nb.njit(cache=True)
def crossing(a, b, theta1, H):
    """Root y* of  a + y = theta1 * kappa_b(y)  (LHS - RHS increasing in y).
    Returns 0 if a >= theta1 (root <= 0), H if no root below H."""
    if a >= theta1:
        return 0.0
    ys = (theta1 - a) / (1.0 + theta1 / (b + 1.0))
    if ys <= b:
        return min(ys, H)
    if a + H - theta1 * kap(H, b) <= 0.0:
        return H
    lo = b
    hi = H
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if a + mid - theta1 * kap(mid, b) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@nb.njit(cache=True)
def interp(tab, h, y):
    x = y / h
    i = int(x)
    if i >= tab.shape[0] - 1:
        return tab[tab.shape[0] - 1]
    w = x - i
    return tab[i] * (1.0 - w) + tab[i + 1] * w


@nb.njit(cache=True)
def dual_path(mode, b, theta0, theta1, H, T, dt, V1, I1, htab, Xs, ins, low, snap, T2, Kmax, zeta_stop):
    u = 0.0
    n = 0
    M = 0.0
    best = 1e300
    src = 0  # where the infimum was attained: 0 window arrival (u<T), 1 bound for y>=H (u<T),
             # 2 tracked arrival (T<=u<T2), 3 bound (T<=u<T2), 4 after freezing at T2
    t_arr = -math.log(1.0 - np.random.random()) / H
    t_ent = next_entry_time(0.0, H)
    ks = 0.0
    while ks < T - 1e-12:
        ke = min(ks + dt, T)
        eks = math.exp(ks)
        # ---- freeze g_k at time ks -------------------------------------------
        if mode == 0:
            S = 0.0
            for j in range(n):
                S += kap(Xs[j] / eks, b)
            Vk = theta0 + theta1 * (S + (eks - 1.0) * ktail(H, b))
            G = 0.0
            lo = 0.0
            l = 0
            while True:
                hi = Xs[l] / eks if l < n else H
                a = 1.0 + l - Vk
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
            z1k = 0.0
        else:
            z1k = Xs[0] / eks if n > 0 else H
            Vk = interp(V1, htab, z1k)
            G = interp(I1, htab, z1k) - z1k * Vk
        n_start = n
        nins = 0
        Mmax = M
        cur = ks
        # ---- events inside the interval ---------------------------------------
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
            if mode == 0:
                L = 1.0 + N + y
                Xk = y * eks
                nk = count_below(Xs, n, Xk)
                for q in range(nins):
                    if ins[q] < Xk:
                        nk -= 1
                a = 1.0 + nk - Vk
                gl = a + y
                gr = theta1 * kap(y, b)
                g = gl if gl < gr else gr
            else:
                L = 1.0 + (1.0 if N > 0 else 0.0) + y
                if y < z1k:
                    g = min(1.0 + y, interp(V1, htab, y)) - Vk
                else:
                    g = 0.0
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
        # arrivals with y >= H during the interval
        if mode == 0:
            bnd = 1.0 + n_start + H - Mmax
        else:
            bnd = 1.0 + min(n_start, 1) + H - Mmax
        if bnd < best:
            best = bnd
            src = 1
        ks = ke
    # ---- phase 2 (T <= u < T2): track only the K lowest points ----------------
    # Points are kept in invariant coordinates X = z e^u, sorted.  On each
    # interval g_k is frozen and arrivals below zeta_k = z_K(u_k) are simulated
    # at the constant rate zeta_k; arrivals above zeta_k get g = 0.
    if mode == 0:
        K = n if n < Kmax else Kmax
    else:
        K = 1 if n >= 1 else 0
    if K == 0:
        # no tracked point: every later arrival has L >= 1, and M is frozen
        if 1.0 - M < best:
            best = 1.0 - M
            src = 3
        return best, M, src
    for j in range(K):
        low[j] = Xs[j]
    ks = T
    while ks < T2 - 1e-12:
        ke = min(ks + dt, T2)
        eks = math.exp(ks)
        zeta = low[K - 1] / eks
        if zeta < zeta_stop:
            break
        if mode == 0:
            S = 0.0
            for j in range(K):
                S += kap(low[j] / eks, b)
            Vk = theta0 + theta1 * (S + (eks - 1.0) * ktail(zeta, b))
            G = 0.0
            lo = 0.0
            l = 0
            while True:
                hi = low[l] / eks if l < K - 1 else zeta
                a = 1.0 + l - Vk
                ys = crossing(a, b, theta1, zeta)
                if ys <= lo:
                    G += theta1 * kint(lo, zeta, b)
                    break
                if ys >= hi:
                    G += a * (hi - lo) + 0.5 * (hi * hi - lo * lo)
                else:
                    G += a * (ys - lo) + 0.5 * (ys * ys - lo * lo) + theta1 * kint(ys, hi, b)
                if l >= K - 1:
                    break
                lo = hi
                l += 1
        else:
            z1k = zeta
            Vk = interp(V1, htab, z1k)
            G = interp(I1, htab, z1k) - z1k * Vk
        for j in range(K):
            snap[j] = low[j]
        Mmax = M
        cur = ks
        while True:
            nxt = cur - math.log(1.0 - np.random.random()) / zeta
            if nxt >= ke:
                break
            M -= G * (nxt - cur)
            if M > Mmax:
                Mmax = M
            cur = nxt
            y = zeta * np.random.random()
            X = y * math.exp(cur)
            N = count_below(low, K, X)
            if mode == 0:
                nk = count_below(snap, K, y * eks)   # frozen configuration at u_k
                a = 1.0 + nk - Vk
                gl = a + y
                gr = theta1 * kap(y, b)
                g = gl if gl < gr else gr
            else:
                g = min(1.0 + y, interp(V1, htab, y)) - Vk
            M += g
            if M > Mmax:
                Mmax = M
            if N < K:
                if mode == 0:
                    L = 1.0 + N + y
                else:
                    L = 1.0 + (1.0 if N > 0 else 0.0) + y
                # insert, drop the largest tracked point
                for j in range(K - 1, N, -1):
                    low[j] = low[j - 1]
                low[N] = X
            else:
                L = (1.0 + K + y) if mode == 0 else (2.0 + y)
            if L - M < best:
                best = L - M
                src = 2
        M -= G * (ke - cur)
        if M > Mmax:
            Mmax = M
        bnd = (1.0 + K + zeta - Mmax) if mode == 0 else (2.0 + zeta - Mmax)
        if bnd < best:
            best = bnd
            src = 3
        ks = ke
    # ---- phase 3: M frozen; exact simulation of arrivals that could still win --
    MT = M
    uu = ks
    euu = math.exp(uu)
    for j in range(K):
        low[j] = low[j] / euu      # scaled positions at time uu
    Kp = int(math.ceil(best + MT - 1.0)) if mode == 0 else 1
    if Kp <= 0:
        return best, MT, src
    if Kp > K:
        Kp = K
    bnd = (1.0 + Kp - MT) if mode == 0 else (2.0 - MT)
    if bnd < best:
        best = bnd
        src = 4
    while True:
        zK = low[Kp - 1]
        E = -math.log(1.0 - np.random.random())
        if E >= zK:
            break
        s = -math.log(1.0 - E / zK)
        f = math.exp(-s)
        for j in range(Kp):
            low[j] *= f
        y = low[Kp - 1] * np.random.random()
        N = 0
        while N < Kp and low[N] < y:
            N += 1
        L = (1.0 + N + y) if mode == 0 else (1.0 + (1.0 if N > 0 else 0.0) + y)
        if L - MT < best:
            best = L - MT
            src = 4
        for j in range(Kp - 1, N, -1):
            low[j] = low[j - 1]
        low[N] = y
    return best, MT, src


# ---------------------------------------------------------------------------
# attempt 3: terminal lower bound W(c_T) instead of simulating beyond T
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def relaxed_rate(w, s, z, n, cap=1 << 30):
    """F(w, s) = int_0^inf (w - 1 - min(C(s,y), cap) - y)^+ dy,  C(s,y) = #{j: z_j e^{-s} < y}."""
    es = math.exp(-s)
    tot = 0.0
    lo = 0.0
    for k in range(n + 1):
        c = w - 1.0 - (k if k < cap else cap)
        if c <= lo:
            break
        hi = z[k] * es if k < n else 1e300
        top = c if c < hi else hi
        tot += c * (top - lo) - 0.5 * (top * top - lo * lo)
        lo = hi
    return tot


@nb.njit(cache=True)
def terminal_lower_bound(z, n, S, cap=1 << 30):
    """Lower bound on the value of the relaxed problem (cost 1 + C(s,y) + y, the
    configuration z fixed and decaying) for a decision maker who has not stopped
    by relative time S: the prophet's expected minimum future cost is at least
    (1 + n) * (1 - z_n e^{-S})  (see derivation in the research log)."""
    if n == 0:
        return 1.0
    return (1.0 + min(n, cap)) * max(0.0, 1.0 - z[n - 1] * math.exp(-S))


@nb.njit(cache=True)
def relaxed_value(z, n, S, h, cap=1 << 30):
    """w(0) for the relaxed problem started from configuration z (sorted scaled
    positions, n points): backward RK4 for w'(s) = F(w, s) from s = S."""
    w = terminal_lower_bound(z, n, S, cap)
    s = S
    while s > 1e-12:
        hh = h if s > h else s
        k1 = relaxed_rate(w, s, z, n, cap)
        k2 = relaxed_rate(w - 0.5 * hh * k1, s - 0.5 * hh, z, n, cap)
        k3 = relaxed_rate(w - 0.5 * hh * k2, s - 0.5 * hh, z, n, cap)
        k4 = relaxed_rate(w - hh * k3, s - hh, z, n, cap)
        w -= hh * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        s -= hh
    return w


@nb.njit(cache=True)
def dual_path_W(b, theta0, theta1_0, H, T, dt, S, hW, margin, Xs, ins, zbuf, Htop, cap, slope):
    """Phase 1 of dual_path (full window up to T), then the terminal term
    W(c_T) - M_T with W the relaxed value of the window configuration at T.
    cap < infinity gives the truncated problem A_cap (loss 1 + min(N, cap) + y),
    used to test the construction against the known values a_1, a_2.
    The coefficient of the configuration part is theta1(u) = theta1_0 + slope * u,
    evaluated at the start of each interval (hence predictable)."""
    u = 0.0
    n = 0
    M = 0.0
    best = 1e300
    src = 0
    t_arr = -math.log(1.0 - np.random.random()) / H
    t_ent = next_entry_time(0.0, H)
    ks = 0.0
    while ks < T - 1e-12:
        ke = min(ks + dt, T)
        eks = math.exp(ks)
        theta1 = theta1_0 + slope * ks
        S1 = 0.0
        for j in range(n):
            S1 += kap(Xs[j] / eks, b)
        Vk = theta0 + theta1 * (S1 + (eks - 1.0) * ktail(H, b))
        G = 0.0
        lo = 0.0
        l = 0
        while True:
            hi = Xs[l] / eks if l < n else H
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
            gr = theta1 * kap(y, b)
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
        # points above the window at time T: given the window history they form a
        # Poisson process with intensity (e^T - 1) on (H, inf); sample them on
        # (H, Htop) (points above Htop are dropped, which only lowers W)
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
def run_dual_W(b, theta0, theta1, H, T, dt, S, hW, margin, n_chunks, per, seed, Htop, cap, slope):
    out = np.zeros((n_chunks, 8))
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 6007 * c)
        Xs = np.empty(CAPD + 1)
        ins = np.empty(4096)
        zbuf = np.empty(CAPD + 1)
        for _ in range(per):
            best, MT, src = dual_path_W(b, theta0, theta1, H, T, dt, S, hW, margin, Xs, ins, zbuf, Htop, cap, slope)
            if src < 0:
                out[c, 7] += 1.0
                continue
            out[c, 0] += best
            out[c, 1] += best * best
            out[c, 2] += MT
            out[c, 3] += MT * MT
            out[c, 4 + src] += 1.0
    return out


def estimate_dual_W(b=1.9469, theta0=None, theta1=1.0, H=6.0, T=2.0, dt=0.01, S=10.0,
                    hW=0.01, margin=1e-4, n_paths=10**5, seed=4711, n_chunks=256, Htop=0.0,
                    cap=1 << 30, slope=0.0):
    if theta0 is None:
        theta0 = 1.0 + 0.5 * b + 1.0 / (b * b - 1.0)
    per = max(1, n_paths // n_chunks)
    o = run_dual_W(b, theta0, theta1, H, T, dt, S, hW, margin, n_chunks, per, seed, Htop, cap, slope).sum(axis=0)
    N = per * n_chunks - o[7]
    m = o[0] / N
    se = math.sqrt(max(o[1] / N - m * m, 0.0) / N)
    mt = o[2] / N
    mtse = math.sqrt(max(o[3] / N - mt * mt, 0.0) / N)
    return dict(lb=m, se=se, MT=mt, MT_se=mtse, frac_src=o[4:7] / N, bad=o[7])


@nb.njit(parallel=True, cache=True)
def run_dual(mode, b, theta0, theta1, H, T, dt, V1, I1, htab, n_chunks, per, seed, T2, Kmax, zeta_stop):
    out = np.zeros((n_chunks, 11))
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 6007 * c)
        Xs = np.empty(CAPD + 1)
        ins = np.empty(4096)
        low = np.empty(4096)
        snap = np.empty(4096)
        for _ in range(per):
            best, MT, src = dual_path(mode, b, theta0, theta1, H, T, dt, V1, I1, htab, Xs, ins, low, snap, T2, Kmax, zeta_stop)
            if src < 0:
                out[c, 10] += 1.0
                continue
            out[c, 0] += best
            out[c, 1] += best * best
            out[c, 2] += MT
            out[c, 3] += MT * MT
            out[c, 4 + src] += 1.0
    return out


def estimate_dual(mode=0, b=1.9469, theta0=None, theta1=1.0, H=6.0, T=3.0, dt=0.01,
                  n_paths=10**5, seed=31337, n_chunks=256, tables=None,
                  T2=None, Kmax=40, zeta_stop=1e-7):
    if theta0 is None:
        theta0 = 1.0 + 0.5 * b + 1.0 / (b * b - 1.0)
    if tables is None:
        V1 = np.zeros(2)
        I1 = np.zeros(2)
        htab = 1.0
    else:
        V1, I1, htab = tables
    if T2 is None:
        T2 = T + 8.0
    per = max(1, n_paths // n_chunks)
    o = run_dual(mode, b, theta0, theta1, H, T, dt, V1, I1, htab, n_chunks, per, seed,
                 T2, Kmax, zeta_stop).sum(axis=0)
    N = per * n_chunks - o[10]
    m = o[0] / N
    se = math.sqrt(max(o[1] / N - m * m, 0.0) / N)
    mt = o[2] / N
    mtse = math.sqrt(max(o[3] / N - mt * mt, 0.0) / N)
    return dict(lb=m, se=se, MT=mt, MT_se=mtse, frac_src=o[4:9] / N, bad=o[10])


def a1_tables():
    from a1_solver import solve_A1
    y, V, I = solve_A1(L=40.0, N=400001)
    return V.copy(), I.copy(), y[1] - y[0]


@nb.njit(parallel=True, cache=True)
def run_dual_W_paths(b, theta0, theta1, H, T, dt, S, hW, margin, n_chunks, per, seed, Htop, cap, slope):
    """Same as run_dual_W but returns the per-path values (best, M_T, src)."""
    best_all = np.empty(n_chunks * per)
    mt_all = np.empty(n_chunks * per)
    src_all = np.empty(n_chunks * per, dtype=np.int64)
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 6007 * c)
        Xs = np.empty(CAPD + 1)
        ins = np.empty(4096)
        zbuf = np.empty(CAPD + 1)
        for i in range(per):
            best, MT, src = dual_path_W(b, theta0, theta1, H, T, dt, S, hW, margin, Xs, ins, zbuf,
                                        Htop, cap, slope)
            best_all[c * per + i] = best
            mt_all[c * per + i] = MT
            src_all[c * per + i] = src
    return best_all, mt_all, src_all
