"""
Validation of the Poisson-window rule simulator (research log, rounds 3-5).

1. memoryless constant threshold b: Monte Carlo with the exact tail switch at
   several times T must reproduce A(b) = 1 + b/2 + 1/(b^2 - 1);
2. Meier-Soegner rule (alpha, b, c) = (0.34328, 1.82571, 2): compare with the
   semi-analytic value in meier_sogner_exact.py (2.3273401);
3. pi_1 for several tail-switch times T, plain and control-variate estimators.
Usage:  python validate_rules.py   (about 2 minutes on 16 cores)
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poisson_core import A_of, estimate_rule, estimate_paired  # noqa: E402

if __name__ == "__main__":
    estimate_rule(0, 1.9469, T=1.0, n_paths=10**4)
    print("1. memoryless rule, MC vs exact A(b)")
    for b in [1.5, 1.9469, 2.5]:
        for T in [0.5, 2.0, 5.0]:
            m, se, tl, bad = estimate_rule(0, b, T=T, n_paths=2 * 10**6, seed=101)
            print(f"   b={b} T={T}: {m:.5f} +- {se:.5f}   exact {A_of(b):.5f}   tail fraction {tl:.3f}")
    print("2. Meier-Soegner rule")
    uA = -math.log(1 - 0.34328)
    m, se, tl, bad = estimate_rule(1, uA, 1.82571, 2.0, n_paths=4 * 10**6, seed=102)
    print(f"   MC {m:.5f} +- {se:.5f}   (semi-analytic 2.3273401, published 2.32614)")
    print("3. pi_1 (b = 1.9469, H = 6)")
    for T in [0.5, 1.0, 1.5, 2.0, 3.0]:
        t = time.time()
        r = estimate_paired(T=T, n_paths=10**7, seed=103 + int(10 * T))
        print(f"   T={T}: control variate {r[0]:.5f} +- {r[1]:.5f}   plain {r[2]:.5f} +- {r[3]:.5f}"
              f"   ({time.time() - t:.0f}s)")
