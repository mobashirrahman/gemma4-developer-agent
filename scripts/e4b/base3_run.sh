#!/bin/bash
# WP1: base for 3 draws on the 109 gold-valid tasks at K=4 (concurrency test: K=8 pushes tasks into the 5-min cap).
cd /content/e4b/code
/content/e4b/venv/bin/python scripts/e4b/run_arms.py --data /content/e4b/data --model /content/e4b/model \
  --out /content/e4b/out/base3 --arms base=agents/budget_fit_e4b --tasks scripts/e4b/valid_tasks.json \
  --draws 3 --concurrency 4 > /content/e4b/out/base3.log 2>&1
echo ALLDONE > /content/e4b/out/base3_done
