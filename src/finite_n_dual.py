import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_process import disable_power_throttling
assert disable_power_throttling()

"""
Martingale-dual lower bound for the finite-n Robbins problem (independent implementation).

Problem: U_1..U_n iid U(0,1), observed sequentially; stop at tau <= n; loss = absolute rank
of U_tau among all n values.  Conditional expected rank when stopping at step i with value x:
    L_i(x) = 1 + N_i(x) + (n - i) x,   N_i(x) = #{j < i : U_j < x}.

Dual bound: for any martingale M (M_0 = 0),
    v_n >= E[ min( min_{i<=m} (L_i(U_i) - M_i),  W_m - M_m ) ],
where W_m <= optimal expected loss of any rule that has not stopped by step m.

Martingale.  With b = 1.9469, kappa(z) = 1 - z/(b+1) (z<=b), (b/z)^b/(b+1) (z>b), set
    Vhat_{k-1} = theta0 + theta1 * sum_{j<k} kappa((n-k+1) U_j)
    g_k(x)     = min( L_k(x) - Vhat_{k-1},  theta1 * kappa((n-k) x) ),
    M_k        = M_{k-1} + g_k(U_k) - G_k,  G_k = int_0^1 g_k(x) dx.
G_k is computed exactly: f(x) = (L_k(x) - Vhat) - theta1*kappa((n-k)x) is nondecreasing in x
(N_k(x) and (n-k)x increase, kappa decreases; N_k jumps up at past values), so the minimum
equals L_k - Vhat on (0, x*) (where f < 0) and theta1*kappa on (x*, 1) for a single switch point x*.
x* is located by binary search over the sorted past values (right-end values of f on each
inter-value interval), then either it sits at a jump (left end of the interval) or it is
the root of the increasing function f inside the interval, found by bisection.  Both
branches are then integrated in closed form (power antiderivative for kappa beyond b;
int_0^x* N(x)dx = sum_j max(0, x* - U_j)).

Terminal value W_m.  Freeze past values P = {U_1..U_m}; values arriving after m and rejected
are ignored (this can only lower ranks, so the relaxed problem has value <= the true
continuation value).  Then stopping at k>m with value x costs L'_k(x) = 1 + #{p<x} + (n-k)x,
deterministic in x, and the exact discrete DP is
    w_n = E[L'_n(U)] = 1 + sum_p (1 - p),   w_k = E[min(L'_k(U), w_{k+1})],
each expectation being an exact piecewise-linear integral.  W_m = w_{m+1}.

Usage: python finite_n_dual.py   (runs tests, then runs (a), (b), (c), and (b2);
writes ../results/finite_n_dual.txt)
"""
import time, math, warnings
import numpy as np
import numba
from numba import njit, prange
numba.set_num_threads(4)
warnings.filterwarnings('ignore')

B = 1.9469
A_CONST = 1.0 + B / 2.0 + 1.0 / (B * B - 1.0)


# ----------------------------------------------------------------------------
# building blocks
# ----------------------------------------------------------------------------
@njit
def kappa(z):
    if z <= B:
        return 1.0 - z / (B + 1.0)
    return (B / z) ** B / (B + 1.0)


@njit
def kint(s, x):
    """int_0^x kappa(s t) dt for s > 0."""
    if s * x <= B:
        return x - s * x * x / (2.0 * (B + 1.0))
    x0 = B / s
    k0 = x0 * (1.0 - B / (2.0 * (B + 1.0)))
    tail = (B / s) / ((B + 1.0) * (B - 1.0)) * (1.0 - (B / (s * x)) ** (B - 1.0))
    return k0 + tail


@njit
def vhat(S, c, n, k, th0, th1):
    z = float(n - k + 1)
    t = 0.0
    for j in range(c):
        t += kappa(z * S[j])
    return th0 + th1 * t


@njit
def compute_G(S, c, n, k, V, th1):
    """Exact integral of g_k over (0,1); S[0:c] sorted past values.  Returns (G, x*)."""
    s = float(n - k)
    lo = 0
    hi = c + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if mid < c:
            R = S[mid]
        else:
            R = 1.0
        fr = 1.0 + mid + s * R - V - th1 * kappa(s * R)
        if fr >= 0.0:
            hi = mid
        else:
            lo = mid + 1
    i = lo
    if i > c:
        xs = 1.0
        i = c
    else:
        if i > 0:
            Lft = S[i - 1]
        else:
            Lft = 0.0
        if i < c:
            R = S[i]
        else:
            R = 1.0
        fl = 1.0 + i + s * Lft - V - th1 * kappa(s * Lft)
        if fl >= 0.0:
            xs = Lft
        else:
            a = Lft
            bb = R
            for _ in range(70):
                md = 0.5 * (a + bb)
                f = 1.0 + i + s * md - V - th1 * kappa(s * md)
                if f < 0.0:
                    a = md
                else:
                    bb = md
            xs = 0.5 * (a + bb)
    # branch 1 (L - V) on (0, x*), branch 2 (theta1*kappa) on (x*, 1)
    G = th1 * (kint(s, 1.0) - kint(s, xs)) + (1.0 - V) * xs + s * xs * xs / 2.0
    for j in range(i):
        G += xs - S[j]
    return G, xs


@njit
def terminal_w(S, m, n):
    """Exact DP of the relaxed problem; returns array w[k], k = m+1..n (others unused)."""
    w = np.zeros(n + 2)
    tot = 0.0
    for j in range(m):
        tot += 1.0 - S[j]
    w[n] = 1.0 + tot
    for k in range(n - 1, m, -1):
        s = float(n - k)
        c = w[k + 1]
        lo = 0
        hi = m + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if mid < m:
                R = S[mid]
            else:
                R = 1.0
            if 1.0 + mid + s * R > c:
                hi = mid
            else:
                lo = mid + 1
        i = lo
        if i > m:
            xc = 1.0
            i = m
        else:
            if i > 0:
                Lft = S[i - 1]
            else:
                Lft = 0.0
            if i < m:
                R = S[i]
            else:
                R = 1.0
            if 1.0 + i + s * Lft > c:
                xc = Lft
            else:
                xc = (c - 1.0 - i) / s
                if xc > R:
                    xc = R
                if xc < Lft:
                    xc = Lft
        val = xc + s * xc * xc / 2.0
        for j in range(i):
            val += xc - S[j]
        w[k] = val + c * (1.0 - xc)
    return w


@njit
def mc_relaxed(S, m, n, w, nsim, seed):
    """Monte Carlo of the relaxed problem under the DP-optimal threshold rule."""
    np.random.seed(seed)
    tot = 0.0
    tot2 = 0.0
    for _ in range(nsim):
        loss = 0.0
        for k in range(m + 1, n + 1):
            u = np.random.random()
            cnt = 0
            for j in range(m):
                if S[j] < u:
                    cnt += 1
            L = 1.0 + cnt + (n - k) * u
            if k == n or L <= w[k + 1]:
                loss = L
                break
        tot += loss
        tot2 += loss * loss
    mean = tot / nsim
    var = tot2 / nsim - mean * mean
    return mean, math.sqrt(var / nsim)


@njit
def one_path(n, m, th0, th1, S):
    M = 0.0
    runmin = 1e300
    for k in range(1, m + 1):
        c = k - 1
        V = vhat(S, c, n, k, th0, th1)
        G, xs = compute_G(S, c, n, k, V, th1)
        u = np.random.random()
        # insertion index = N_k(u) = number of past values below u
        lo = 0
        hi = c
        while lo < hi:
            mid = (lo + hi) // 2
            if S[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        pos = lo
        s = float(n - k)
        L = 1.0 + pos + s * u
        g = min(L - V, th1 * kappa(s * u))
        M += g - G
        val = L - M
        if val < runmin:
            runmin = val
        for j in range(c, pos, -1):
            S[j] = S[j - 1]
        S[pos] = u
    w = terminal_w(S, m, n)
    tv = w[m + 1] - M
    term = 0
    if tv < runmin:
        runmin = tv
        term = 1
    return runmin, M, term


@njit(parallel=True)
def run_all(n, m, th0, th1, npaths, chunk, seed, vals, Ms, terms):
    nch = (npaths + chunk - 1) // chunk
    for c in prange(nch):
        np.random.seed(seed + 7001 * c)
        S = np.empty(m)
        lo = c * chunk
        hi = min(npaths, lo + chunk)
        for p in range(lo, hi):
            v, M, t = one_path(n, m, th0, th1, S)
            vals[p] = v
            Ms[p] = M
            terms[p] = t


# ----------------------------------------------------------------------------
# tests
# ----------------------------------------------------------------------------
def py_kappa(z):
    return 1.0 - z / (B + 1.0) if z <= B else (B / z) ** B / (B + 1.0)


def test_G(ntest=400, seed=1):
    from scipy.integrate import quad
    rng = np.random.default_rng(seed)
    worst = 0.0
    worst_info = None
    for t in range(ntest):
        n = int(rng.choice([30, 200, 1000]))
        k = int(rng.integers(1, n))               # 1 <= k <= n-1
        if rng.random() < 0.3:
            k = int(rng.integers(max(1, n - 25), n))   # late steps
        c = k - 1
        scale = rng.choice([1.0, 0.3, 0.05])
        S = np.sort(rng.random(c) * scale)
        th0, th1 = (2.30, 0.95) if rng.random() < 0.5 else (A_CONST, 1.0)
        V = vhat(S, c, n, k, th0, th1)
        G, xs = compute_G(S, c, n, k, V, th1)
        s = n - k
        edges = np.concatenate(([0.0], S, [1.0]))
        tot = 0.0
        for i in range(c + 1):
            a, bq = edges[i], edges[i + 1]
            if bq <= a:
                continue
            fun = lambda x, i=i: min(1.0 + i + s * x - V, th1 * py_kappa(s * x))
            # the integrand is min(...) of two branches, so quad sees the exact function;
            # x* is used only as a split-point hint for quad (a kink inside one quad
            # interval limits quad itself to ~1e-9, without the hint).
            pts = [a] + ([xs] if a < xs < bq else []) + [bq]
            for u, v in zip(pts[:-1], pts[1:]):
                r, _ = quad(fun, u, v, epsabs=1e-14, epsrel=1e-14, limit=400)
                tot += r
        err = abs(tot - G)
        if err > worst:
            worst = err
            worst_info = (n, k, c, th0, th1, xs, G, tot)
    return worst, worst_info


def test_W(seed=5):
    rng = np.random.default_rng(seed)
    out = []
    for (n, m) in [(40, 30), (60, 55), (200, 190)]:
        S = np.sort(rng.random(m))
        w = terminal_w(S, m, n)
        mean, se = mc_relaxed(S, m, n, w, 200000, 77 + n)
        out.append((n, m, w[m + 1], mean, se, (mean - w[m + 1]) / se))
    return out


def test_W_quad(seed=9):
    """Independent check of the DP recursion by numerical integration."""
    from scipy.integrate import quad
    rng = np.random.default_rng(seed)
    n, m = 25, 18
    S = np.sort(rng.random(m))
    w = terminal_w(S, m, n)
    wq = np.zeros(n + 2)
    wq[n] = quad(lambda x: 1.0 + np.searchsorted(S, x), 0, 1, points=list(S), limit=400)[0]
    edges = np.concatenate(([0.0], S, [1.0]))
    for k in range(n - 1, m, -1):
        s = n - k
        c = wq[k + 1]
        tot = 0.0
        for i in range(m + 1):
            tot += quad(lambda x, i=i: min(1.0 + i + s * x, c), edges[i], edges[i + 1],
                        epsabs=1e-14, epsrel=1e-14, limit=200)[0]
        wq[k] = tot
    return float(np.max(np.abs(w[m + 1:n + 1] - wq[m + 1:n + 1])))


# ----------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------
def run_setting(n, npaths, th0, th1, T=4.0, seed=12345):
    m = int(round(n * (1.0 - math.exp(-T))))
    chunk = max(1, -(-npaths // 80))
    vals = np.zeros(npaths)
    Ms = np.zeros(npaths)
    terms = np.zeros(npaths, dtype=np.int64)
    t0 = time.time()
    run_all(n, m, th0, th1, npaths, chunk, seed, vals, Ms, terms)
    dt = time.time() - t0
    return dict(n=n, m=m, npaths=npaths, th0=th0, th1=th1,
                bound=vals.mean(), se=vals.std(ddof=1) / math.sqrt(npaths),
                Mm=Ms.mean(), Mse=Ms.std(ddof=1) / math.sqrt(npaths),
                fterm=terms.mean(), time=dt)


def fmt(r, upper):
    return ("n=%d m=%d paths=%d theta0=%.5f theta1=%.3f | bound=%.5f +- %.5f | mean M_m=%.5f +- %.5f"
            " | frac terminal=%.4f | time=%.1fs | upper=%.4f" %
            (r['n'], r['m'], r['npaths'], r['th0'], r['th1'], r['bound'], r['se'],
             r['Mm'], r['Mse'], r['fterm'], r['time'], upper))


def main():
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results',
                            'finite_n_dual.txt')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")

    log("Finite-n martingale-dual lower bound (independent implementation)")
    log("b=%.4f  A=%.6f  numba threads=%d" % (B, A_CONST, numba.get_num_threads()))
    # warm-up compile
    run_setting(30, 40, 2.30, 0.95)

    worst, info = test_G()
    log("TEST G_k vs scipy.quad (400 random configs): worst abs error = %.3e  [info n,k,c,th0,th1,x*,G,quad: %s]"
        % (worst, str(info)))
    assert worst < 1e-10
    for (n, m, wv, mean, se, z) in test_W():
        log("TEST W (relaxed DP vs MC): n=%d m=%d  w_{m+1}=%.6f  MC=%.6f +- %.6f  z=%.2f" %
            (n, m, wv, mean, se, z))
    log("TEST W DP vs quad recursion: max abs diff = %.3e" % test_W_quad())

    upper1000 = 2.2949
    plan = [("(a)", 200, 20000, 2.30, 0.95, 2.2949),
            ("(b)", 1000, 10000, 2.30, 0.95, 2.2949)]
    results = {}
    failed = False
    for tag, n, npaths, th0, th1, up in plan:
        r = run_setting(n, npaths, th0, th1)
        results[tag] = r
        log(tag + " " + fmt(r, up))
        if r['bound'] > up + 3 * r['se']:
            log("FAILURE: bound exceeds upper value by more than 3 se for %s" % tag)
            failed = True
            break
    if not failed and results["(b)"]['time'] < 300:
        r = run_setting(3000, 2000, 2.30, 0.95)
        log("(c) " + fmt(r, 2.3051) + "   (upper value for n=3000 taken as the n=5000 value 2.3051, by monotonicity)")
        if r['bound'] > 2.3051 + 3 * r['se']:
            log("FAILURE: bound exceeds upper value by more than 3 se for (c)")
            failed = True
    elif not failed:
        log("(c) skipped: (b) took >= 300 s")
    if not failed:
        r = run_setting(1000, 10000, A_CONST, 1.0)
        log("(b2) " + fmt(r, upper1000))
        if r['bound'] > upper1000 + 3 * r['se']:
            log("FAILURE: bound exceeds upper value by more than 3 se for (b2)")
    log("done")


if __name__ == "__main__":
    main()
