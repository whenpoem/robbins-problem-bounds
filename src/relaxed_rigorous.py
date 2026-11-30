"""
Rigorous lower bound on the value w(0) of the relaxed terminal problem
(research log round 12).  It replaces the RK4 integration with a 1e-4 margin
used in dual_bound.relaxed_value.

Relaxed problem.  A fixed configuration z_1 < ... < z_n (scaled positions at the
truncation time T) decays as z_j e^{-s}; new points arrive with intensity ds dy
and are NOT added to the configuration; stopping at an arrival (s, y) costs
    L(s, y) = 1 + min(C(s, y), cap) + y,    C(s, y) = #{j : z_j e^{-s} < y}.
The state is the relative time s only, so the value is a deterministic
function w(s).

One-step inequality (exact, for every grid point s_k < s_{k+1} = s_k + h).
Let b <= w(s_{k+1}).  Any stopping rule either stops at an arrival in
[s_k, s_{k+1}), with cost L(s, y) >= L(s_k, y) because C is nondecreasing in s,
or continues past s_{k+1}, where its conditional expected cost is at least
w(s_{k+1}) >= b (future arrivals are independent of the past).  Hence
    w(s_k) >= E[min(b, min_{arrivals in the step} L(s_k, y))]
            = int_0^b exp(-h m_k(w)) dw,
    m_k(w) = |{y >= 0 : 1 + min(C(s_k, y), cap) + y < w}|,
because the number of arrivals in the step with L(s_k, y) < w is Poisson with
mean h m_k(w).  The right side is increasing in b, so iterating backward from a
lower bound at s = S gives a lower bound at s = 0 for ANY grid; no ODE theory
and no error margin are needed.  At s = S we use the prophet bound
(1 + min(n, cap)) (1 - z_n e^{-S}) (derivation in the research log appendix).

Closed form of the step integral.  With d_j = z_j e^{-s_k} (d_0 = 0,
d_{n+1} = inf) and c_j = min(j, cap), m_k(w) = w - 1 - c_j on
[1 + c_j + d_j, 1 + c_j + d_{j+1}] and m_k(w) = d_{j+1} on
[1 + c_j + d_{j+1}, 1 + c_{j+1} + d_{j+1}]; m_k = 0 on [0, 1].  Each piece is
integrated exactly.

Compared with the forward-difference scheme w_k = w_{k+1} - h F(w_{k+1}, s_k)
(F(w, s) = int_0^w m(w', s) dw'), the step integral is larger, since
exp(-x) >= 1 - x, and it is monotone in w_{k+1} for every h.
"""
import math

import numba as nb
import numpy as np


@nb.njit(cache=True)
def step_integral(b, h, z, es, n, cap):
    """int_0^b exp(-h m(w)) dw for the configuration d_j = z[j] * es (z sorted)."""
    if b <= 1.0:
        return b if b > 0.0 else 0.0
    tot = 1.0
    dj = 0.0
    for j in range(n + 1):
        cj = j if j < cap else cap
        alpha = 1.0 + cj + dj
        if alpha >= b:
            break
        dn = z[j] * es if j < n else 1e300
        beta = 1.0 + cj + dn
        top = beta if beta < b else b
        # slope-one piece: m runs from dj to dj + (top - alpha)
        tot += math.exp(-h * dj) * (-math.expm1(-h * (top - alpha))) / h
        if top >= b:
            break
        cn = (j + 1) if (j + 1) < cap else cap
        alpha2 = 1.0 + cn + dn
        top2 = alpha2 if alpha2 < b else b
        # flat piece at m = dn
        tot += (top2 - beta) * math.exp(-h * dn)
        if top2 >= b:
            break
        dj = dn
    return tot


@nb.njit(cache=True)
def prophet_terminal(z, n, S, cap):
    """Lower bound on w(S): (1 + k) * max(0, 1 - z_k e^{-S}) with k = min(n, cap).
    A cost below w <= 1 + k needs min(C, cap) < k, i.e. fewer than k decayed
    points below y, i.e. y < z_k e^{-s} (z_k = k-th lowest point); the region
    {s > S, y < z_k e^{-s}} has measure z_k e^{-S}.  The cost is always >= 1."""
    if n == 0:
        return 1.0
    k = n if n < cap else cap
    v = (1.0 + k) * max(0.0, 1.0 - z[k - 1] * math.exp(-S))
    return v if v > 1.0 else 1.0


@nb.njit(cache=True)
def relaxed_value_rig(z, n, grid, cap):
    """Rigorous lower bound on w(0); grid = increasing array from 0 to S."""
    K = grid.shape[0]
    w = prophet_terminal(z, n, grid[K - 1], cap)
    for k in range(K - 2, -1, -1):
        s = grid[k]
        h = grid[k + 1] - s
        w = step_integral(w, h, z, math.exp(-s), n, cap)
    return w


def uniform_grid(S, h):
    m = int(round(S / h))
    return np.linspace(0.0, S, m + 1)
