#!/bin/bash
# Runs the 20 final batches of the dual lower bound one after another, then combines.
# Each batch is a separate process (about 3-4 minutes each on 16 cores).
cd "$(dirname "$0")"
PY=${PYTHON:-python}
for k in $(seq 0 19); do
  timeout 890 $PY run_lower_final.py $k >> ../results/lower_final_runs.log 2>&1 || echo "batch $k failed" >> ../results/lower_final_runs.log
done
$PY run_lower_final.py combine >> ../results/lower_final_runs.log 2>&1
echo "all batches done" >> ../results/lower_final_runs.log
