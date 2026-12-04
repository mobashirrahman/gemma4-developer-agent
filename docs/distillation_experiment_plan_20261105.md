# DeepSeek-teacher distillation experiments for Gemma 4 SWE

**Date:** 5 November 2026  
**Status:** proposed; no new training launched  
**Scope:** trajectory SFT / behavior cloning, not logit-level distillation

## 1. The question

Can replacing part of Gemma 31B's own successful trajectories with DeepSeek V4.1 Flash teacher trajectories improve SWE task resolution at a fixed training and inference budget?

Secondary questions:

- Is there a dose-response relationship between teacher-token share and resolution?
- Does the adapter collapse tool behavior at full strength, as the E4B run did?
- Does any gain survive a larger, training-disjoint evaluation panel?

This plan exists because the previous work answered only part of the question:

- The 31B run that actually launched (`gemma-4-qlora-v1a-train`) loaded **143 windows / 1.03M tokens**, the own-rollout subset. It was not the 299-window DeepSeek mixture.
- That run OOM'd at optimizer step 8/36 and is in `ERROR`.
- The mixed `v1_A` data (299 windows, 50.2% DeepSeek teacher) was built afterwards and never trained.
- The E4B adapter trained successfully but regressed resolution (0/23 vs 1/23 for base), despite a 23% validation-NLL improvement.

So the causal question "does DeepSeek teacher data help Gemma on SWE?" is still open.

## 2. Hypotheses

| ID | Hypothesis | Primary test |
|---|---|---|
| H1 | At fixed token budget, 50% DeepSeek teacher data beats 0% teacher data. | D50 vs D0 on the 20-task held-out panel |
| H2 | Teacher benefit increases with dose, at least from 0% to 50%. | D100 >= D50 > D0 |
| H3 | Full-strength SFT over-corrects tool behavior; a lower adapter scale recovers resolution. | 1.0 vs 0.5 vs 0.25 adapter scale |
| H4 | Any observed win is not a one-task artifact or a noisy 20-task result. | Confirmation on 45 training-disjoint tasks |

H1 is the main experiment. H2-H4 only run if H1 shows a signal.

## 3. Design

### 3.1 Fixed training budget

Every trained arm gets the same budget, so data composition is the only intended difference:

- **1.0M training tokens per adapter**
- 8,192-token windows
- rank 16, alpha 16, dropout 0.05
- lr 1e-4, cosine schedule over the same number of optimizer steps
- 1 epoch over the sampled windows
- grad accumulation 4
- seed `20261105`
- same chat template, tool declarations and assistant-only loss mask

The 1.0M-token budget is a pilot budget, not a final recipe. It fits roughly 3.5 GPU-hours per adapter at the measured ~85 tok/s. If a dose shows a real effect, replicate at 2.0M tokens before promotion.

### 3.2 Data arms

| Arm | Own-rollout tokens | DeepSeek-teacher tokens | Total | Purpose |
|---|---:|---:|---:|---|
| `D0` | 1.0M | 0 | 1.0M | self-RFT control; isolates the value of teacher data |
| `D50` | 0.5M | 0.5M | 1.0M | main hypothesis |
| `D100` | 0 | 1.0M | 1.0M | teacher-only upper bound |
| `D25` | 0.75M | 0.25M | 1.0M | optional refinement, only after E1 |

Source pools:

- Own: 143 windows / 1.03M tokens from 42 resolved trajectories on 28 dev tasks.
- Teacher: 156 windows / 1.04M tokens from 81 DeepSeek trajectories.
- No held-out task may appear in any arm.
- Sample at the window level with a deterministic seed; keep source labels and token counts in a manifest.
- Match token counts to within 5% across arms.

`D100` is feasible because the teacher pool is 1.04M tokens. `D0` is feasible because the own pool is 1.03M tokens.

### 3.2a Preflight result (5 November)

The existing `round1_teacher_*.jsonl` export cannot be used as-is. Audit found host-path artifacts in **93 of 156** teacher windows in `v1_A`, affecting 78 of 81 tasks:

```text
/workspace.tmp/gemma4_teacher_work/...
/tmp/gemma4_teacher_work/...
No such file or directory
```

Those strings occur in assistant thinking and tool arguments, so they are learned tokens. The old export is therefore a contaminated teacher pool.

A clean pool was rebuilt from the raw results:

```text
scripts/build_teacher_pool.py
-> data/sft/teacher_pool/{train.jsonl,manifest.json}
```

Result:

| Metric | Value |
|---|---:|
| Raw DeepSeek results scanned | 394 |
| Raw results with learned path artifacts | 172 |
| Clean trajectories after sanitization/dedup | 221 |
| Clean unique tasks | 183 |
| Windows | 641 |
| Tokens | 4.32M |
| Learned path artifacts after sanitization | 0 |
| Held-out overlap | 0 |

The sanitizer removes teacher host paths, scrubs the existing memorization patterns, rejects trajectories that still contain learned host paths, and deduplicates by `(task, sample)`.

Dose arms were then built with `scripts/sample_sft_dose.py`:

| Arm | Tokens | Windows | Tasks | Composition |
|---|---:|---:|---:|---|
| `D0` | 1,005,690 | 140 | 28 | all own |
| `D50` | 1,046,969 | 151 | 82 | 0.52M own + 0.53M teacher |
| `D100` | 1,020,839 | 152 | 121 | 0.50M real teacher + 0.52M synthetic teacher |

All arms are within 5% of the 1.0M target. `D50` own is a subset of `D0`; `D50` teacher is a subset of `D100`. Held-out task overlap is zero in all three.

### 3.3 Evaluation arms

| Arm | Model | Purpose |
|---|---|---|
| `base` | Gemma 31B QAT w4a16, no adapter | control |
| `D0` | base + D0 adapter | self-RFT effect |
| `D50` | base + D50 adapter | main test |
| `D100` | base + D100 adapter | dose upper bound |
| `zero` | base + zero-initialized adapter | serving control, not a science arm |

All arms use the same:

- `budget_fit` agent files except the adapter line
- sampling: temperature 0.2, top_p 0.95, thinking budget 4096, max output 8192
- budgets: 28 tool calls, 8 minutes, 80 turns
- `src/` PYTHONPATH repair
- one vLLM server with LoRA enabled, TP4
- task order and attempt count

### 3.4 Evaluation panels

**Screen panel:** the 20 held-out tasks in `research/analysis/validated_panel.json`.

This panel is underpowered: one task is 5 percentage points. It is a directional screen, not a promotion decision.

**Confirmation panel:** 45 tasks:

- the 20 held-out tasks, plus
- 25 of the 53 dev tasks that were not used in the own-rollout training set.

Confirm the 25 are disjoint from all training tasks before running. If fewer than 25 are clean, use the largest clean subset and report the actual denominator.

**Attempts:**

- Screen: 1 attempt per task per arm.
- Confirmation: 1 attempt on 45 tasks, plus a second attempt on the 20 held-out tasks if budget allows.

**Controls per task:**

- gold patch must pass
- empty patch must fail
- exclude tasks where the control fails from both arms
- record infrastructure errors separately; never count them as model failures

## 4. Experiment sequence

### E0. Repair and calibrate the 31B training path

**Why:** the last 31B run died from GPU-0 memory pressure, not from a data problem.

**Changes:**

- lower the GPU-0 weight cap from `5GiB` to `2.5GiB`
- keep the other caps at approximately `10GiB,10GiB,8GiB`
- keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- keep per-microstep `torch.cuda.empty_cache()`
- save checkpoints every 15 minutes, not 30
- reduce the probe to 20 microsteps

**Run:** one 20-step probe on the 31B NF4 model with an 8K window.

**Pass gate:**

- 20 steps complete with no OOM
- at least 70 tok/s
- adapter exports and loads in vLLM
- zero adapter produces a measurable output difference from base

**Cost:** about 1 GPU-hour.  
**If it fails:** fix infrastructure and do not spend quota on E1.

### E1. Teacher-dose screen

Train `D0`, `D50`, `D100` at 1.0M tokens each.

**Order:**

1. `D0` and `D50` first; this is the main contrast and fits one week.
2. `D100` only after both finish cleanly.

**Evaluate:** base, D0, D50 on the 20-task held-out panel, 1 attempt each.

**Primary comparison:** D50 vs D0, paired by task.

**Secondary:** D50 vs base; D0 vs base; D100 vs D0.

**Promotion gate:**

- D50 or D100 has at least **2 net wins** over D0, and
- no increase in rejected tool calls, empty patches, or edit-blocked outcomes, and
- the win is not concentrated in one repository.

If D0 beats base but D50 does not beat D0, the result is "self-RFT helps, DeepSeek teacher data does not." Stop the teacher line and keep the own-data adapter.

If nothing beats base, report a negative result and stop before the strength sweep.

**Cost:** 2 adapters x 3.5h + 3-arm eval x 2h = about 13 GPU-hours for D0/D50. Add D100 later for about 7.5 more.

### E2. Dose refinement or replication

Only if E1 shows a signal.

Choose one:

- **Refine dose:** train `D25` and `D75` and compare against D50. Cost about 7 GPU-hours + eval.
- **Replicate:** retrain D0 and the winning dose at 2.0M tokens and compare at the larger budget. Cost about 7 GPU-hours + eval.

Do not do both in the same week.

### E3. Adapter-strength sweep

Use the winning data arm. No retraining.

Evaluate the same adapter at three inference scales:

- 1.0 (full)
- 0.5 (`B *= 0.5`)
- 0.25 (`B *= 0.25`)

The E4B result showed that full-strength SFT can increase tool errors and empty patches even when validation loss improves. This experiment tests whether the same failure mode appears on 31B and whether scaling recovers it.

**Evaluate:** base + three scales on the 20-task held-out panel, 1 attempt each.

**Promotion gate:**

- best scale has at least 2 net wins over base
- no increase in tool-error rate or empty patches
- no repository is responsible for the entire gain

**Cost:** about 6 GPU-hours.

### E4. Confirmation

Run the best `(data arm, scale)` against base on the 45-task confirmation panel.

**Pass gate:**

- at least 4 net wins over base
- exact McNemar p < 0.10, or a bootstrap 95% CI for the difference that excludes zero
- no increase in infrastructure-error rate
- adapter archive loads and compiles on the official route

If this fails, do not submit. A 20-task screen is not enough to spend a public slot.

**Cost:** about 9 GPU-hours for 2 arms x 45 tasks, plus a second held-out attempt if budget allows.

### E5. Hosted submission

Only after E4 passes.

- build the archive with the selected adapter and frozen agent files
- validate with the official compiler
- submit one slot
- compare against the 0.18 baseline, not against a single noisy run
- keep the prior base submission as the fallback

## 5. Analysis plan

Report per arm:

- resolved / valid tasks, with raw denominator
- paired wins, losses, ties against base and D0
- exact McNemar test for paired binary outcomes
- bootstrap 95% CI for the resolution difference
- per-repository breakdown
- rejected tool calls per task
- empty patches
- mean and tail wall time
- infrastructure errors, excluded from the main denominator but reported

Pre-register the primary endpoint as **resolved rate on the 20 held-out tasks**, and the confirmation endpoint as **resolved rate on the 45-task panel**. Do not promote on validation loss, token accuracy, or a single public score.

## 6. Compute budget

Assumes about 15 wall-hours per week on 4xL4.

| Week | Work | Hours |
|---|---|---:|
| 1 | E0 probe, D0 training, D50 training, 3-arm screen | ~14 |
| 2 | D100 training, D100 eval, strength sweep | ~13.5 |
| 3 | E2 refinement or replication | ~10-14 |
| 4 | E4 confirmation, archive validation, one submission | ~9 + slot |

If week 1 overruns, drop D100 and keep only D0 vs D50. Do not compress the evaluation panel to save time.

## 7. Artifacts

Expected paths:

```text
data/sft/dose/D0/{train.jsonl,manifest.json}
data/sft/dose/D50/{train.jsonl,manifest.json}
data/sft/dose/D100/{train.jsonl,manifest.json}

notebooks/distill_dose/D0/train.ipynb
notebooks/distill_dose/D50/train.ipynb
notebooks/distill_dose/D100/train.ipynb
notebooks/distill_eval/experiment.ipynb

outputs/experiments/distill_dose/D0/{adapter,training.log,train_report.json}
outputs/experiments/distill_dose/D50/...
outputs/experiments/distill_dose/D100/...
outputs/experiments/distill_dose/eval/{summary.json,records.json,manifest.json}

research/analysis/distill_dose_results.json
```

Each adapter record must include:

- data SHA-256
- token counts by source
- rank, alpha, scale
- training steps and seed
- peak GPU memory
- adapter SHA-256
- vLLM load result

## 8. Immediate next actions

1. Add a deterministic `scripts/sample_sft_dose.py` that samples fixed-token subsets from `data/sft/v1_A/train.jsonl` and writes D0/D50/D100 plus manifests.
2. Parameterize the training notebook for `--data`, `--run-name` and `--gpu-weight-cap`; apply the 2.5GiB GPU-0 fix.
3. Run E0, the 20-step probe, and record peak memory / tok/s.
4. Build D0 and D50; verify held-out leakage is zero.
5. Launch D0, then D50.
6. Adapt `scripts/make_distill_ab_notebook.py` into a multi-arm evaluator that accepts an adapter directory and a task list.
7. Run the 20-task screen and write `research/analysis/distill_dose_results.json`.

## 9. Kill criteria

- E0 cannot complete 20 steps without OOM -> stop; no adapter training.
- D50 does not beat D0 by at least 2 net wins -> report negative; stop teacher-data work.
- The adapter wins on resolution but raises tool errors or empty patches -> try strength scaling; if that fails, stop.
- The 45-task confirmation does not reproduce the screen -> do not submit.
- Any arm loses to base by more than the screen noise -> drop it immediately.

## 10. What this plan deliberately does not do

- No logit-level distillation from DeepSeek.
- No RL / GRPO / expert iteration in this round.
- No base-weight editing.
- No training on held-out tasks.
- No public-leaderboard iteration.
- No promotion from validation loss alone.
