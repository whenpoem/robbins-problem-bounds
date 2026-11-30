"""
Paired comparison of pilot-scan configurations (scan_dual_v2.py) with a
reference configuration.  Configurations with the same window height H use the
same point process on the same seed, so the per-path differences are paired.

Usage:  python scan_paired.py SCAN_DIR REF NAME1 NAME2 ...
Prints mean difference NAME - REF and its standard error.
"""
import math
import os
import sys

import numpy as np

if __name__ == "__main__":
    d, ref = sys.argv[1], sys.argv[2]
    x0 = np.load(os.path.join(d, f"scan_{ref}.npy"))
    for name in sys.argv[3:]:
        x = np.load(os.path.join(d, f"scan_{name}.npy"))
        ok = np.isfinite(x) & np.isfinite(x0)
        dd = x[ok] - x0[ok]
        print(f"{name:10s} - {ref}: {dd.mean():+.5f} +- {dd.std(ddof=1) / math.sqrt(dd.size):.5f}   "
              f"(levels: {np.nanmean(x):.5f} vs {np.nanmean(x0):.5f})")
