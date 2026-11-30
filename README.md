# Numerical bounds for the limiting value of Robbins' problem

Code and numerical output accompanying the paper *Numerical Bounds for the Limiting Value of Robbins' Problem: Truncated Dual Martingales and Control-Variate Policy Iteration* (Wentao Meng, 2026, Hexagon).

The paper brackets the limiting optimal expected rank $v$ of Robbins' problem by two Monte Carlo confidence bounds computed on the Poisson limit model: a truncated dual-martingale lower bound $2.3008$ (40 batches, $4.096\times10^6$ paths) and an upper bound $2.3071$ attained by the rule $\pi_4$ from control-variate approximate policy iteration (40 batches, $4.096\times10^9$ paths).

## Layout

- `src/` — all scripts (Python 3.11 with NumPy, SciPy and Numba). A file-by-file description is in `src/README_zh.md` (Chinese).
- `results/` — numerical output: per-batch JSON files and summaries of the final runs (`lower_final_v2/`, `upper_final_v2/`), the parameter files the final runs read (`*_params.json`, `policy_iteration_coef_*.json`), and logs of the validation, scanning and cross-check runs.

Main files:

| File | Role |
|---|---|
| `src/poisson_core.py` | window simulator of the scaled Poisson model; memoryless rules, $\pi_1$, Meier–Sögner rule |
| `src/relaxed_rigorous.py` | grid-independent lower bound for the relaxed terminal problem (single-step exponential-integral inequality) |
| `src/dual_bound_v2.py` | truncated dual-martingale lower bound with midpoint configuration |
| `src/run_lower_final_v2.py` | final lower-bound run, one batch per call; `combine` aggregates |
| `src/regress_pi1.py`, `src/pi2_rule.py`, `src/policy_iteration.py` | control-variate regression and approximate policy iteration $\pi_1\to\pi_4$ |
| `src/run_upper_final_v2.py` | final evaluation of $\pi_4$, one batch per call; `combine` aggregates |
| `src/meier_sogner_exact.py` | semi-analytic re-evaluation of the Meier–Sögner rule |
| `src/dual_check_python.py`, `src/finite_n_dual.py`, `src/finite_n_check.py` | independent implementations used as cross-checks |
| `src/test_*.py` | known-answer and consistency tests |

## Reproducing the main results

Run from `src/`. Times refer to a 16-core laptop.

```
python test_relaxed_rigorous.py
python test_dual_v2_known_answer.py
python test_dual_v2_known_answer_big.py
python test_dual_v2_lam.py
python policy_iteration.py                       # about 3 minutes
for k in $(seq 0 39); do python run_upper_final_v2.py $k; done
python run_upper_final_v2.py combine             # upper bound, about 1 hour in total
bash run_lower_final_v2_all.sh                   # lower bound, about 2.5 hours
python finite_n_dual.py
python meier_sogner_exact.py
```

Numba caches compiled functions on disk without tracking cross-file dependencies; after editing a module that other scripts import (for example `poisson_core.py` or `relaxed_rigorous.py`), delete `src/__pycache__` before rerunning. `fast_process.py` lifts Windows power throttling for the current process. The final-run scripts begin with `assert disable_power_throttling()`, which fails on other systems; there, delete that line before running.

## AI use

The research, including problem selection, derivations, code and numerical experiments, was carried out by Claude Opus 5.5 (Anthropic); the manuscript was written by Gemini 4 Neon (Google). The human author has checked and understood parts of the work.
