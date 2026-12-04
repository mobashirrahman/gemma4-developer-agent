#!/bin/bash
# WP3 round 2b (after the first box hit Colab's 24 h lifetime at about 15:35 UTC 28 Nov): resumes wp3r1 with
# --draws 3 for the two contenders only. cf_think2k and shell_edit are dropped (draw-1 partials at or below base).
cd /content/e4b/code
/content/e4b/venv/bin/python scripts/e4b/run_arms.py --data /content/e4b/data --model /content/e4b/model \
  --out /content/e4b/out/wp3r1 --tasks scripts/e4b/valid_tasks.json --draws 3 --concurrency 4 \
  --arms cf_testloop=agents/e4b_cf_testloop testloop_shell=agents/e4b_testloop_shell \
  > /content/e4b/out/wp3r2b.log 2>&1
echo ALLDONE > /content/e4b/out/wp3r2b_done
