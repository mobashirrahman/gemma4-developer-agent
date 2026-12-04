#!/bin/bash
# WP3 round 2: resumes wp3r1 with --draws 3, so the round-1 top three get draws 1-2 and testloop_shell (combo of
# cf_testloop + shell_edit) gets draws 0-2. Base keeps its 3 draws from base3 (same box, same K=4).
cd /content/e4b/code
/content/e4b/venv/bin/python scripts/e4b/run_arms.py --data /content/e4b/data --model /content/e4b/model \
  --out /content/e4b/out/wp3r1 --tasks scripts/e4b/valid_tasks.json --draws 3 --concurrency 4 \
  --arms cf_testloop=agents/e4b_cf_testloop cf_think2k=agents/e4b_cf_think2k shell_edit=agents/e4b_shell_edit \
         testloop_shell=agents/e4b_testloop_shell \
  > /content/e4b/out/wp3r2.log 2>&1
echo ALLDONE > /content/e4b/out/wp3r2_done
