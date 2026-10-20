# Development runbook

The remote paired screen ended on 11 October 22:29 UTC (kernel COMPLETE, artifacts collected); nothing is running remotely. GPU work is released for one planned job only: the prepared 12B screen, pushed at or after the 17 October 02:00 Berlin quota reset, after fresh quota and wheel checks. No other GPU jobs without a new instruction; see [saved state](../research/analysis/operator_hold.json). Source notebooks and completed CPU results are preserved.

## Status and reference

```bash
source .venv/bin/activate
python scripts/check_status.py
kaggle competitions submissions gemma-4-developer-agent --format json
```

Submission 57085975 (exact baseline) is scored at 0.18 public. Do not resubmit it unchanged; the daily slot is open again. Pending submissions can block later slots, and recent scoring runs have taken many hours to over a day. The [private packaging notebook](https://www.kaggle.com/code/mdmobashirrahman/gemma-4-budget-fit-baseline) completed on CPU; its output matches our local archive SHA.

## Recreate the CPU environment and assets

```bash
uv venv --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/fetch_research.py
.venv/bin/python scripts/fetch_assets.py
uv pip install --python .venv/bin/python -r requirements-validation.txt
.venv/bin/python scripts/analyze_data.py
.venv/bin/python scripts/build_submission.py
.venv/bin/python scripts/make_eval_notebook.py
```

Credentials come from the existing Kaggle login. No credentials are copied into this repository. Native authenticated APIs collect competition pages, manifests, notebook rankings and account status. Public discussion APIs archive complete comment pagination with rate-limited requests. To resume just discussions, use `scripts/fetch_research.py --discussions-only`.

The whole-wheelhouse archive endpoint returned 404 in this session. `fetch_assets.py --wheelhouse-only` downloads each listed wheel through the official API instead, verifies byte counts and records SHA-256 hashes. The current build includes `swegemma 0.2.11`, `adk-submission 0.2.13`, `google-adk 1.36.1` and patched `vllm 0.19.1`; `swegemma` and `vllm` were rebuilt in place on 12 October (the vLLM change skips `vision_embedder` weights) and re-downloaded on 15 October. Keep Kaggle wheelhouse files separate from local training dependencies.

## GPU evaluation

`notebooks/evaluation/evaluate.ipynb` is adapted from the official starter. It embeds the exact baseline configuration, fixes the removed discovery import and includes the organizer's 12B launch override. Default inputs are 31B QAT CT version 2, the competition and the official wheelhouse. It is prepared locally and has not been launched on GPU.

Open/upload this notebook in Kaggle, select L4×4 and keep Internet disabled. Start with its two diagnostic tasks, then expand to IDs in `research/analysis/pilot_task_ids.json`. Changing model variant also requires changing `agent.yaml`, the selected model path, registry alias and attached model source together. Test 12B with the included architecture override.

Local 8 GB hardware cannot reproduce the complete 31B scoring runtime. Use CPU for task statistics, packaging, graph probes and gold/empty verification controls; use Kaggle for model inference. Check gold patches pass and empty patches fail before treating a task as a valid quality measurement. The published 114-task mask is another participant's result and is not substituted for our own controls.

The paired screen (`notebooks/paired_edit_recovery/experiment.ipynb`, version 2) completed on 11 October 22:29 UTC under a three-hour limit. It pinned the official starter Docker image to Python 3.12; the default Python 3.13 image cannot install the official binary wheels. Results: only 2 of 6 screened tasks passed controls; both arms resolved both tasks, with `edit_recovery` faster on both (mean 286.5 s vs 338.6 s) — a speed hint only, no resolution gain, not promoted. `make experiments-status` collects completed task records and traces; artifacts are in `outputs/experiments/gemma-4-paired-edit-recovery/`.

The CPU notebooks `notebooks/control_screen/controls.ipynb` and `notebooks/src_controls/controls.ipynb` have completed. Five of ten candidates passed controls unchanged; adding repository `src/` to `PYTHONPATH` recovered four more. The remaining FastAPI case lacks `inline_snapshot`. [Evidence](../research/analysis/environment_controls.json). Local environment repairs are recorded separately from the unchanged scorer. Never change a test or source patch to make a control pass.

The 12B experiment is prepared with this repair, the organizer's architecture override, a two-hour cap and Phase 1 timing; its candidate panel now carries the six CPU-validated panel tasks plus two previously valid Rich tasks. The first screen's results are in (tie, no promotion), so this is the approved next GPU job: launch at or after the 17 October 02:00 Berlin reset, after a fresh status check. Keep 12B experimental — hosted 12B scoring currently fails for several teams (discussion 749259).

After it: the paired **shortlist screen** (`notebooks/paired_shortlist`, 31B, same panel; reference versus the shortlist bundle — development prompt + skill setup + helper). The bundle conflates several changes; attribute only with follow-up ablations.

```bash
.venv/bin/python scripts/check_status.py
.venv/bin/kaggle kernels push -p notebooks/paired_shortlist --accelerator NvidiaL4 --timeout 7200   # first: submission-relevant; de-risked by the SWE-bench probe
.venv/bin/kaggle kernels push -p notebooks/paired_verification --accelerator NvidiaL4 --timeout 7200   # second: targets the right-file-wrong-fix bucket
.venv/bin/kaggle kernels push -p notebooks/paired_edit_recovery_12b --accelerator NvidiaL4 --timeout 7200   # third: model-size comparison (12B scoring still broken)
.venv/bin/kaggle kernels push -p notebooks/paired_shortlist_prompt --accelerator NvidiaL4 --timeout 7200   # prompt-only ablation if the bundle wins
.venv/bin/kaggle kernels push -p notebooks/paired_optimized_prompt_v2 --accelerator NvidiaL4 --timeout 7200   # as quota allows (v1 draft superseded; run v1 only with spare quota)
.venv/bin/kaggle kernels push -p notebooks/paired_edit_mechanics --accelerator NvidiaL4 --timeout 7200   # as quota allows
.venv/bin/kaggle kernels push -p notebooks/paired_budget --accelerator NvidiaL4 --timeout 7200   # as quota allows
```

Active sessions can reserve more quota than their expected consumption; zero unreserved time does not mean all 30 hours have already been used. `check_status.py` reports used, reserved and unconsumed time separately. Do not launch extra GPU runs while the intended budget is reserved by existing work.

When comparing variants, record task IDs, archive and wheel hashes, model version, sampling, parallelism and serving load. Preserve raw denominators and report infrastructure failures separately. Compare paired wins/losses, mean agent-plus-setup seconds, tail time, tool parsing failures, empty patches and resolution rate.

An 8-minute task cap does not guarantee a 12-hour run: 120 × 8 minutes is 16 hours before setup. The reproduced baseline relies on early stops. A conservative 5-minute alternative allows at most 10 hours of agent time for 120 tasks, leaving two hours for other Phase-1 work. That remains a planning assumption, not a measured guarantee. Community accounting in October read the limit as roughly 10 h tasks plus 2 h validation (about 5 min/task effective) and found 8-minute plus 28-call budgets hitting the wall; prefer `max_time_minutes` over call caps when tuning.

## E2B training preparation

The local training environment is isolated in `.venv-train/`. Official reference notebooks are in `research/notebooks/unsloth_official/`. Our starting settings are in `configs/e2b_pilot.yaml`. No model has been fine-tuned, and no actual E2B fit or throughput has been measured.

```bash
uv venv --python /usr/bin/python3 .venv-train
uv pip install --python .venv-train/bin/python \
  --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchvision==0.21.0 xformers==0.0.29.post3
uv pip install --python .venv-train/bin/python -c configs/train_constraints.txt \
  unsloth==2026.10.3 unsloth_zoo==2026.10.3 transformers==5.17.0 \
  trl==1.13.0 torchao==0.13.0 pyyaml
.venv-train/bin/python scripts/check_training_env.py
```

Pin `torchao` to 0.13.0 with this Torch build: automatic installation initially selected 0.18.0, whose import required a newer Torch API. The isolated environment was repaired without changing the system driver or another project's packages. Package imports and a small FP16 CUDA matrix operation are checked separately from model training.

Before training, construct a small repository-separated dataset of verified successful trajectories. Keep tool schemas, exact calls and observation formatting compatible with the scorer. Mask input/observation tokens appropriately; do not simply concatenate task descriptions with reference diffs and assume it teaches an agent to operate tools. Keep the matching tokenizer/chat template and held-out examples fixed.

Start with one short forward/backward step and measure peak allocated/reserved VRAM, loss finiteness and seconds/step. If it fits, run the 20-step pilot. On this card, use `scripts/e2b_fit_test.py --text-only --fp32-mix`: Unsloth rejects fp16 for Gemma 4 under Turing, and only the float32-mixed path dispatches in 4-bit; embeddings offload to RAM. If it does not, reduce sequence length or rank and use Kaggle rather than spending time on extensive CPU offloading. Desktop and another project already occupy some VRAM.

Before a competition submission, reload the PEFT adapter, verify its intended modules and effect, and compile it with `adapter_config.json` and `adapter_model.safetensors` inside `adapters/<name>/`. Compare against unadapted E2B on held-out repositories under the same inference budget. Adapter rank must not exceed 128; total unpacked archive must stay below 3 GiB.

## Rebuilding and submitting future candidates

```bash
.venv/bin/python scripts/build_submission.py
.venv/bin/kaggle kernels push -p notebooks/budget_fit
# Submit a selected, validated candidate only after checking the account status:
.venv/bin/kaggle competitions submit -c gemma-4-developer-agent \
  -f submissions/development/submission.zip \
  -m 'Describe the tested change and its archive identity'
```

Submissions 57085975 (baseline, scored 0.18) and 57220391 (SuperAgent probe, pending) were made with this CLI; the optimized-prompt v2 archive is queued via `scripts/queue_submission.py`, which submits a hash-verified file at the first allowed moment. The development archive remains an unscored hypothesis. Our builder uses literal extraction from the credited notebook, rather than executing third-party notebook cells, and checks archive integrity plus the current official compiler. Compiler validation uses placeholder host tools and performs no model call; it cannot establish inference quality or a leaderboard score.
