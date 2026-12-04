#!/bin/bash
# WP3 round 3: empty-patch fixes on top of testloop_shell (scripts/e4b/make_arms_v2.py), 3 draws each, resuming
# the wp3r1 output dir so the base/arm comparison uses the same tasks and K=4.
cd /content/e4b/code
/content/e4b/venv/bin/python scripts/e4b/run_arms.py --data /content/e4b/data --model /content/e4b/model \
  --out /content/e4b/out/wp3r1 --tasks scripts/e4b/valid_tasks.json --draws 3 --concurrency 4 \
  --arms tls_lines=agents/e4b_tls_lines tls_diag=agents/e4b_tls_diag \
  > /content/e4b/out/wp3r3.log 2>&1
echo ALLDONE > /content/e4b/out/wp3r3_done
