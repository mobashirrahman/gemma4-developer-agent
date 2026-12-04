#!/bin/bash
# WP3 round 1: every new arm, 1 draw, on the 109 gold-valid tasks at K=4. Base comes from base3.
cd /content/e4b/code
/content/e4b/venv/bin/python scripts/e4b/run_arms.py --data /content/e4b/data --model /content/e4b/model \
  --out /content/e4b/out/wp3r1 --tasks scripts/e4b/valid_tasks.json --draws 1 --concurrency 4 \
  --arms repro_first=agents/e4b_repro_first shell_edit=agents/e4b_shell_edit review_pass=agents/e4b_review_pass \
         cf_think2k=agents/e4b_cf_think2k cf_testloop=agents/e4b_cf_testloop compact4096=agents/e4b_compact4096 \
         compact1024=agents/e4b_compact1024 compact0=agents/e4b_compact0 \
  > /content/e4b/out/wp3r1.log 2>&1
echo ALLDONE > /content/e4b/out/wp3r1_done
