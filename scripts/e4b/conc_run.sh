#!/bin/bash
cd /content/e4b/code
for K in 8 4 1; do
  /content/e4b/venv/bin/python scripts/e4b/run_arms.py --data /content/e4b/data --model /content/e4b/model \
    --out /content/e4b/out/conc_k$K --arms base=agents/budget_fit_e4b --tasks /content/e4b/code/conc12.json \
    --concurrency $K > /content/e4b/out/conc_k$K.log 2>&1
done
echo ALLDONE > /content/e4b/out/conc_done
