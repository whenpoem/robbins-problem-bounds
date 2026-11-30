"""
One-dimensional truncated problems in the Poisson limit (state = current scaled
minimum y1).  Optimality equation (u-homogeneous, past points decay as dy/du = -y):

    y1 V'(y1) = int_0^{y1} min(stop(y), V(y)) dy - y1 V(y1),     V(0+) = cap.

  A_1 (Gnedin-Carreira, initial rank truncated at 2):  stop(y) = 1 + y,       cap = 2
  B   (full truncation min(R, 2), i.e. full-information best choice):
                                                       stop(y) = 2 - e^{-y}, cap = 2
The limit value is V(+inf).  Solved by an implicit trapezoid march in y1.
"""
import numpy as np
import numba as nb


@nb.njit(cache=True)
def march(kind, L, N):
    y = np.linspace(0.0, L, N)
    h = y[1] - y[0]
    V = np.empty(N)
    I = np.empty(N)        # I[k] = int_0^{y_k} min(stop, V)
    V[0] = 2.0
    I[0] = 0.0
    for k in range(1, N):
        yk = y[k]
        sp = 1.0 + y[k - 1] if kind == 0 else 2.0 - np.exp(-y[k - 1])
        sk = 1.0 + yk if kind == 0 else 2.0 - np.exp(-yk)
        f_prev = min(sp, V[k - 1])
        Vk = V[k - 1]
        for _ in range(60):
            Ik = I[k - 1] + 0.5 * h * (f_prev + min(sk, Vk))
            # trapezoid in y1 for  V' = I/y1 - V
            gp = (I[k - 1] / y[k - 1] - V[k - 1]) if k > 1 else (sp - V[0])
            Vnew = (V[k - 1] + 0.5 * h * (gp + Ik / yk)) / (1.0 + 0.5 * h)
            if abs(Vnew - Vk) < 1e-15:
                Vk = Vnew
                break
            Vk = Vnew
        V[k] = Vk
        I[k] = I[k - 1] + 0.5 * h * (f_prev + min(sk, Vk))
    return y, V, I


def solve_A1(L=40.0, N=400001):
    """Returns grid y, V_1(y) and I(y) = int_0^y min(1+s, V_1(s)) ds."""
    return march(0, L, N)


if __name__ == "__main__":
    for N in [100001, 400001, 1600001]:
        yA, VA, _ = march(0, 40.0, N)
        yB, VB, _ = march(1, 40.0, N)
        print(f"h={40.0/(N-1):.1e}:  a_1 = V_A(40) = {VA[-1]:.9f}   "
              f"B (min(R,2)) = {VB[-1]:.9f}  -> best-choice prob {2-VB[-1]:.9f}")
