# Distillation experiment results — 5 November 2026

## Bottom line

The full planned D0/D50/D100 experiment could **not** be completed before the GPU quota reset. A quota-limited 31B D50 pilot was trained and evaluated. It produced **no demonstrated improvement** over base:

- **Base:** 1/4 held-out tasks resolved
- **D50 adapter:** 1/4 held-out tasks resolved
- **2 of 4 adapter attempts** hit the 8-minute session timeout
- On the two valid pairs the outcomes were identical:
  - `requests_7309`: both resolved, identical patch size (692 chars), 13 tool calls
  - `rich_3105`: both failed with empty patches

This is a negative/inconclusive pilot, not a promotion result.

## What was actually run

### Data

The old `round1_teacher_*.jsonl` export was contaminated with teacher host paths. A clean pool was rebuilt from raw results:

```text
scripts/build_teacher_pool.py
-> data/sft/teacher_pool/
```

| Metric | Value |
|---|---:|
| Raw DeepSeek results scanned | 394 |
| Raw results with learned path artifacts | 172 |
| Clean trajectories after sanitization/dedup | 221 |
| Clean unique tasks | 183 |
| Windows | 641 |
| Tokens | 4.32M |
| Learned path artifacts after cleaning | 0 |
| Held-out overlap | 0 |

Dose arms were built with `scripts/sample_sft_dose.py`:

| Arm | Tokens | Windows | Tasks |
|---|---:|---:|---:|
| D0 | 1,005,690 | 140 | 28 |
| D50 | 1,046,969 | 151 | 82 |
| D100 | 1,020,839 | 152 | 121 |

### Training

Only the D50 pilot was trained:

- Kaggle kernel: `mdmobashirrahman/gemma-4-qlora-d50-pilot`
- Base: `gemma-4-31b-it-qat-w4a16-ct`, NF4, 4×L4
- LoRA rank 16, alpha 16, 122.4M trainable parameters
- 6,144-token windows (pilot compromise; 117 of 151 windows truncated)
- 100 microsteps, 25 optimizer steps
- 580,382 tokens processed
- 1 hour 47 minutes wall time
- Final status: `COMPLETE`
- Adapter SHA available in `outputs/experiments/gemma-4-qlora-d50-pilot/adapter/`

Training loss:

- Own-rollout windows: mean 0.400
- DeepSeek-teacher windows: mean 1.784

The teacher windows were much harder for the model, as expected from the different trajectory style.

### Evaluation

- Kaggle kernel: `mdmobashirrahman/gemma-4-d50-pilot-eval`
- 4 held-out tasks × 2 arms = 8 attempts
- Same `budget_fit` agent, sampling and budgets
- Base vs base + `d50_pilot` LoRA

| Task | Base | D50 adapter | Notes |
|---|---|---|---|
| `fastapi_11194` | fail | fail | adapter timed out; base had a patch but failed tests |
| `fastapi_14306` | fail | fail | adapter timed out; base had a patch but failed tests |
| `requests_7309` | **resolved** | **resolved** | identical 692-char patch, 13 calls |
| `rich_3105` | fail | fail | both empty patches |

Summary from the run:

```json
{
  "attempt_records": 8,
  "resolved": {"base": 1, "adapter": 1},
  "infrastructure_errors": 2
}
```

## Related results already collected

### E4B full-strength SFT

- Base: **1/23**
- Full-strength adapter: **0/23**
- Validation NLL improved 23.1%, but task behavior regressed.

### E4B quarter-strength adapter

- Base: **0/21**
- Quarter-strength adapter: **1/21**
- Difference is one task, within noise; no meaningful recovery.

### TeichAI Claude-Opus distill adapter (31B)

- Base: **9/20**
- Adapter: **8/20**
- Negative; not promoted.

## Why the full experiment stopped

Kaggle GPU quota at the end of the pilot:

```text
GPU remaining: 1.24h (of 30.00h)
Refresh: 2026-11-07T00:00:00Z
```

The full experiment needs approximately:

| Work | GPU-hours |
|---|---:|
| D0, D50, D100 training at 1.0M tokens | ~18-20 |
| 20-task base + 3-arm eval | ~10-12 |
| **Total** | **~28-32** |

That does not fit before the reset. The pilot consumed the remaining quota.

## Verdict

- **DeepSeek teacher data was successfully cleaned and prepared.**
- **A 31B D50 adapter trained successfully.**
- **The pilot found no improvement over base.**
- **The full dose-response experiment (D0 vs D50 vs D100) remains unrun.**
- **Do not promote any adapter from these results.**

The next valid step is to rerun the full D0/D50/D100 experiment after the 7 November quota reset, using the existing clean dose arms and the 20-task held-out panel.
