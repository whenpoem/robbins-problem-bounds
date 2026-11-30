"""
Approximate policy iteration for the upper bound (research log round 14).

Step k: regress the continuation value of the current rule on [1, S_b(c)] per
time bin (regress_pi1.run_regression, control-variate response), and define the
next rule as the table rule "stop iff L < beta_0(u) + beta_1(u) S_b(c + y)"
(pi2_rule.py; coefficients interpolated between bin midpoints).  Each new rule
is evaluated on fresh pilot seeds, paired with pi_1 on the same paths (same
switch time), and by the memoryless control variate.

Usage:  python policy_iteration.py   -> results/policy_iteration.txt,
                                         results/policy_iteration_coef_k.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fast_process import disable_power_throttling  # noqa: E402

assert disable_power_throttling()
from regress_pi1 import run_regression, coef_table  # noqa: E402
from pi2_rule import estimate_pi2  # noqa: E402

RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "policy_iteration.txt")
BS = [1.9469, 1.25, 1.5, 2.5, 3.5]
T_SWITCH = 5.0


def log(f, s):
    print(s, flush=True)
    f.write(s + "\n")
    f.flush()


if __name__ == "__main__":
    with open(OUT, "w", encoding="utf-8") as f:
        rule_ut, rule_beta, label = None, None, "pi_1"
        for k in range(3):
            t = time.time()
            lines, coef = run_regression(1024, 50000, 5502 + k, T_switch=T_SWITCH, rule_ut=rule_ut,
                                         rule_beta=rule_beta, label=label)
            for s in lines:
                log(f, s)
            with open(os.path.join(RES, f"policy_iteration_coef_{k}.json"), "w", encoding="utf-8") as g:
                json.dump(coef, g, indent=1)
            rule_ut, rule_beta = coef_table(coef, "beta2")
            label = f"pi_{k + 2}"
            r = estimate_pi2(BS, rule_ut, rule_beta, n_paths=4 * 10**7, seed=6301 + k, T_switch=T_SWITCH,
                             n_chunks=1024)
            log(f, f"==> {label} (T_switch = {T_SWITCH}): {label} - pi_1 = {r['diff_pi1']:+.5f} +- "
                   f"{r['diff_pi1_se']:.5f}; {label} by memoryless CV {r['cv']:.5f} +- {r['cv_se']:.5f}; "
                   f"pi_1 by memoryless CV {r['pi1_cv']:.5f} +- {r['pi1_cv_se']:.5f}; "
                   f"paths where the rules differ {r['frac_differ']:.4f}; bad {r['bad']:.0f} "
                   f"({time.time() - t:.0f}s for regression and evaluation)")
