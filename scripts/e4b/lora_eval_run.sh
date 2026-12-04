#!/bin/bash
# LoRA E1/E2 (docs/e4b_lora_plan_20261128.md s5): ctl = <arm>; lora_fA = <arm> + fA on fastapi/httpx (held out of fA);
# lora_fB = <arm> + fB on rich (held out of fB). Same LoRA-enabled server for all arms, 3 draws, K=4; draw 0 first.
ARM=${1:?arm}
cd /content/e4b/code
/content/e4b/venv/bin/python scripts/e4b/run_arms.py --data /content/e4b/data --model /content/e4b/model \
  --out /content/e4b/out/lora1 --tasks scripts/e4b/tasks_lora_eval.json --draws 3 --concurrency 4 \
  --adapter /content/e4b/adapters/fA /content/e4b/adapters/fB \
  --arms ctl=agents/e4b_$ARM lora_fA=agents/e4b_${ARM}_lora_fA lora_fB=agents/e4b_${ARM}_lora_fB \
  --arm-tasks lora_fA=scripts/e4b/tasks_fastapi.json lora_fB=scripts/e4b/tasks_rich.json \
  > /content/e4b/out/lora1.log 2>&1; cp /content/e4b/out/lora1.log /content/e4b/out/lora1/run.log
echo ALLDONE > /content/e4b/out/lora1_done
