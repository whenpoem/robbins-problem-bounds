#!/bin/bash
# Runs the 40 final batches of the second-version dual lower bound one after
# another, then combines them (results/lower_final_v2/summary.txt).
cd "$(dirname "$0")"
for k in $(seq 0 39); do
  timeout 880 ${PYTHON:-python} run_lower_final_v2.py $k > /dev/null || echo "batch $k failed"
done
${PYTHON:-python} run_lower_final_v2.py combine
