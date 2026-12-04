#!/bin/bash
# GPU filler while the LoRA adapters are not ready: a 4th draw (d3) of the two leading prompt arms in wp3r1.
# Resumable and killable (the chain kills it as soon as the adapters arrive).
cd /content/e4b/code
/content/e4b/venv/bin/python scripts/e4b/run_arms.py --data /content/e4b/data --model /content/e4b/model \
  --out /content/e4b/out/wp3r1 --tasks scripts/e4b/valid_tasks.json --draws 4 --concurrency 4 \
  --arms testloop_shell=agents/e4b_testloop_shell tls_lines=agents/e4b_tls_lines \
  > /content/e4b/out/filler.log 2>&1
echo ALLDONE > /content/e4b/out/filler_done
