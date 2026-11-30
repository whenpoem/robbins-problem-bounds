"""
Poisson-embedding simulator for Robbins' problem (limit n -> infinity).

Coordinates.  Original embedding: points on [0,1] x [0,inf) with intensity dt dx;
stopping at (t, x) has conditional expected rank 1 + N_t(<x) + (1-t) x.
Scaled coordinates u = -ln(1-t), y = (1-t) x: arrivals have intensity du dy,
past points decay as dy/du = -y, and the loss of stopping at a new point with
scaled value y is  L = 1 + #{past points with scaled value < y} + y.

Before a rule stops it has rejected every point, so up to the stopping time the
configuration is the *uncontrolled* one: at time u the past points form a
homogeneous Poisson process of intensity (e^u - 1) on (0, inf).

Window.  We track exactly the past points whose scaled value is below H.  Each
point is stored by its invariant X = z * e^u (z = current scaled value), so the
window is {X < H e^u}.  Events: arrivals inside the window (rate H, value
uniform on (0,H)) and entries of old points at the top of the window
(rate H (e^u - 1)).  Given the window history, the points above H at time u are
Poisson with intensity (e^u - 1) on (H, inf), independent of the window.

Memoryless continuation.  For the constant scaled threshold b (= threshold
b/(1-t) in original coordinates) the expected loss of continuing from a
configuration c is  A(b) + sum_j kappa_b(z_j),  with
  A(b) = 1 + b/2 + 1/(b^2 - 1),
  kappa_b(z) = 1 - z/(b+1)              (z <= b)
             = (b/z)^b / (b+1)          (z >  b).
"""
import math
import numpy as np
import numba as nb


# ---------------------------------------------------------------------------
# memoryless-rule quantities
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def A_of(b):
    return 1.0 + 0.5 * b + 1.0 / (b * b - 1.0)


@nb.njit(cache=True)
def kap(z, b):
    if z <= b:
        return 1.0 - z / (b + 1.0)
    return (b / z) ** b / (b + 1.0)


@nb.njit(cache=True)
def kint0(z, b):
    """integral of kappa_b over (0, z)."""
    if z <= b:
        return z - z * z / (2.0 * (b + 1.0))
    base = b - b * b / (2.0 * (b + 1.0))
    return base + b ** b / (b + 1.0) * (z ** (1.0 - b) - b ** (1.0 - b)) / (1.0 - b)


@nb.njit(cache=True)
def ktail(z, b):
    """integral of kappa_b over (z, inf)  (needs b > 1)."""
    total = b - b * b / (2.0 * (b + 1.0)) + b / ((b + 1.0) * (b - 1.0))
    return total - kint0(z, b)


# ---------------------------------------------------------------------------
# event generation
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def next_entry_time(u, H):
    """Next entry time of the inhomogeneous Poisson process with rate H(e^s - 1)
    after time u: solve e^w - w = e^u - u + E/H (E ~ Exp(1)) for w > u.
    Newton from the right on a convex increasing function (monotone)."""
    E = -math.log(1.0 - np.random.random())
    C = math.exp(u) - u + E / H
    w = min(math.sqrt(2.0 * max(C - 1.0, 0.0)), math.log(C) + 1.0)
    for _ in range(100):
        f = math.exp(w) - w - C
        fp = math.exp(w) - 1.0
        if fp <= 0.0:
            break
        dw = f / fp
        w -= dw
        if abs(dw) < 1e-13 * (1.0 + w):
            break
    if w < u:
        w = u
    return w


@nb.njit(cache=True)
def count_below(Xs, n, X):
    """number of entries of sorted Xs[:n] strictly below X (binary search)."""
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if Xs[mid] < X:
            lo = mid + 1
        else:
            hi = mid
    return lo


@nb.njit(cache=True)
def insert_sorted(Xs, n, X, pos):
    for k in range(n, pos, -1):
        Xs[k] = Xs[k - 1]
    Xs[pos] = X


@nb.njit(cache=True)
def window_kappa_sum(Xs, n, u, b):
    s = 0.0
    eu = math.exp(-u)
    for k in range(n):
        s += kap(Xs[k] * eu, b)
    return s


# ---------------------------------------------------------------------------
# rule evaluation
# ---------------------------------------------------------------------------
# rule codes
#   0 : memoryless constant threshold y < p0                      (tail at T)
#   1 : Meier-Soegner: u < u_alpha: stop iff relative best and y < p1;
#       u >= u_alpha memoryless y < p2 (exact tail at u_alpha); p0 = u_alpha
#   2 : one-step improvement of memoryless(b=p0): stop iff
#       1 + N + y < A(b) + kappa(y) + S_window + (e^u - 1) ktail(H) - p1
#       (tail at T: memoryless b)
#   3 : like 2 but the comparison uses a different base threshold p2 for the
#       tail switch at T (p0 used inside the rule)
CAP = 1 << 16


@nb.njit(cache=True)
def simulate_rule_path(code, p0, p1, p2, H, T, Xs):
    """Returns the conditional expected loss of one path (exact given the
    window history), and a flag 1 if the path reached the tail."""
    u = 0.0
    n = 0
    t_arr = -math.log(1.0 - np.random.random()) / H
    t_ent = next_entry_time(0.0, H)
    if code == 1:
        T_end = p0
        b_tail = p2
    elif code == 3:
        T_end = T
        b_tail = p2
    else:
        T_end = T
        b_tail = p0
    while True:
        if t_arr >= T_end and t_ent >= T_end:
            break
        if t_ent < t_arr:
            u = t_ent
            if n >= CAP:
                return -1.0, 2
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
        stop = False
        if code == 0:
            stop = y < p0
        elif code == 1:
            stop = (N == 0) and (y < p1)
        else:
            b = p0
            S = window_kappa_sum(Xs, n, u, b)
            cont = A_of(b) + kap(y, b) + S + (math.exp(u) - 1.0) * ktail(H, b)
            stop = L < cont - p1
        if stop:
            return L, 0
        if n >= CAP:
            return -1.0, 2
        insert_sorted(Xs, n, X, N)
        n += 1
    # tail: memoryless rule with threshold b_tail from time T_end
    S = window_kappa_sum(Xs, n, T_end, b_tail)
    return A_of(b_tail) + S + (math.exp(T_end) - 1.0) * ktail(H, b_tail), 1


@nb.njit(parallel=True, cache=True)
def run_rule(code, p0, p1, p2, H, T, n_chunks, per_chunk, seed):
    sums = np.zeros(n_chunks)
    sqs = np.zeros(n_chunks)
    tails = np.zeros(n_chunks)
    bad = np.zeros(n_chunks)
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 7919 * c)
        Xs = np.empty(CAP + 1)
        s = 0.0
        q = 0.0
        tl = 0.0
        bd = 0.0
        for _ in range(per_chunk):
            L, flag = simulate_rule_path(code, p0, p1, p2, H, T, Xs)
            if flag == 2:
                bd += 1.0
                continue
            s += L
            q += L * L
            if flag == 1:
                tl += 1.0
        sums[c] = s
        sqs[c] = q
        tails[c] = tl
        bad[c] = bd
    return sums, sqs, tails, bad


@nb.njit(cache=True)
def improved_rule_stops(L, y, Xs, n, u, H, bq, theta0, theta1, delta):
    """Generalised one-step-improvement rule: stop iff
    L < theta0 + theta1 * (kappa(y) + S + (e^u - 1) ktail(H)) - delta,
    with kappa, S computed for base threshold bq.  theta0 = A(bq), theta1 = 1,
    delta = 0 gives pi_1."""
    S = window_kappa_sum(Xs, n, u, bq)
    cont = theta0 + theta1 * (kap(y, bq) + S + (math.exp(u) - 1.0) * ktail(H, bq))
    return L < cont - delta


@nb.njit(cache=True)
def paired_path(bq, theta0, theta1, delta, b_tail, H, T, Xs):
    """Runs the generalised improved rule and the memoryless rule y < b_tail on
    the same path (both switch to the exact memoryless(b_tail) tail at T).
    Returns (loss_rule, loss_memoryless, flag)."""
    u = 0.0
    n = 0
    t_arr = -math.log(1.0 - np.random.random()) / H
    t_ent = next_entry_time(0.0, H)
    Lr = -1.0
    Lm = -1.0
    while True:
        if t_arr >= T and t_ent >= T:
            break
        if t_ent < t_arr:
            u = t_ent
            if n >= CAP:
                return -1.0, -1.0, 2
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
        if Lm < 0.0 and y < b_tail:
            Lm = L
        if Lr < 0.0:
            if improved_rule_stops(L, y, Xs, n, u, H, bq, theta0, theta1, delta):
                Lr = L
        if Lr >= 0.0 and Lm >= 0.0:
            return Lr, Lm, 0
        if n >= CAP:
            return -1.0, -1.0, 2
        insert_sorted(Xs, n, X, N)
        n += 1
    tail = A_of(b_tail) + window_kappa_sum(Xs, n, T, b_tail) + (math.exp(T) - 1.0) * ktail(H, b_tail)
    if Lr < 0.0:
        Lr = tail
    if Lm < 0.0:
        Lm = tail
    return Lr, Lm, 1


@nb.njit(parallel=True, cache=True)
def run_paired(bq, theta0, theta1, delta, b_tail, H, T, n_chunks, per_chunk, seed):
    out = np.zeros((n_chunks, 6))
    for c in nb.prange(n_chunks):
        np.random.seed(seed + 7919 * c)
        Xs = np.empty(CAP + 1)
        for _ in range(per_chunk):
            Lr, Lm, flag = paired_path(bq, theta0, theta1, delta, b_tail, H, T, Xs)
            if flag == 2:
                out[c, 5] += 1.0
                continue
            d = Lr - Lm
            out[c, 0] += Lr
            out[c, 1] += Lr * Lr
            out[c, 2] += d
            out[c, 3] += d * d
            if flag == 1:
                out[c, 4] += 1.0
    return out


def estimate_paired(bq=1.9469, theta0=None, theta1=1.0, delta=0.0, b_tail=None,
                    H=6.0, T=3.0, n_paths=10**6, seed=4242, n_chunks=256):
    """Control-variate estimate of the improved rule's value:
    value = A(b_tail) + E[L_rule - L_memoryless].  Returns
    (cv_estimate, cv_se, raw_estimate, raw_se, tail_fraction, bad)."""
    if theta0 is None:
        theta0 = 1.0 + 0.5 * bq + 1.0 / (bq * bq - 1.0)
    if b_tail is None:
        b_tail = bq
    per = max(1, n_paths // n_chunks)
    o = run_paired(bq, theta0, theta1, delta, b_tail, H, T, n_chunks, per, seed).sum(axis=0)
    N = per * n_chunks - o[5]
    raw = o[0] / N
    raw_se = math.sqrt((o[1] / N - raw ** 2) / N)
    d = o[2] / N
    d_se = math.sqrt((o[3] / N - d ** 2) / N)
    A = 1.0 + 0.5 * b_tail + 1.0 / (b_tail * b_tail - 1.0)
    return A + d, d_se, raw, raw_se, o[4] / N, o[5]


def estimate_rule(code, p0, p1=0.0, p2=0.0, H=6.0, T=6.0, n_paths=10**6,
                  seed=12345, n_chunks=256):
    per = max(1, n_paths // n_chunks)
    sums, sqs, tails, bad = run_rule(code, p0, p1, p2, H, T, n_chunks, per, seed)
    N = per * n_chunks - bad.sum()
    mean = sums.sum() / N
    var = sqs.sum() / N - mean ** 2
    return mean, math.sqrt(var / N), tails.sum() / N, bad.sum()
