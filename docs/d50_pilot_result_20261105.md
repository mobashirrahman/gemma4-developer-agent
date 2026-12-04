# D50 distillation pilot: result (5 November 2026)

## Training: completed

`gemma-4-qlora-d50-pilot`, NF4 QLoRA on the unquantized 31B.

| | |
|---|---|
| Data | D50, 151 windows, 885,683 tokens (0.52M own + 0.53M DeepSeek V4.1 Flash teacher) |
| LoRA | rank 16, alpha 16, 410 modules, 122.4M trainable params |
| Run | 100 microsteps, 25 optimizer steps, 1.79 h wall, 92.7 tok/s |
| Loss | 0.605 first window -> 0.361 last |
| Peak memory | 16.0 / 10.2 / 10.3 / 13.1 GiB across four L40S-class GPUs |

Two red flags in the training report:

1. **Teacher windows carry far higher loss than own rollouts.** Own-rollout
   microsteps land at 0.15-0.75; DeepSeek-teacher microsteps sit at 1.1-3.1
   throughout, with no downward trend across the 100 microsteps. At this budget
   the adapter is fitting its own on-policy data and barely moving on the teacher
   data, which is the half of D50 the hypothesis is about.
2. **117 of 151 windows were truncated** at the 6144-token window, and three
   microsteps had `target_tokens: 0` (loss 0.0, no gradient). Most trajectories
   are longer than the window, so the loss mask covers a fraction of each one.

Neither is fatal, but together they mean "D50 trained" is weaker than it sounds:
less than half of the intended teacher signal was seen, and much of it at high
loss.

## Evaluation: partial and inconclusive

`gemma-4-d50-pilot-eval`, 10-task held-out panel, base vs adapter, 1 attempt each,
4 concurrent. Session ran 1,424 s and wrote 8 attempt records instead of the 20
planned (10 tasks x 2 arms); it stopped with `remaining_in_queue: 0` and
`stopped_on_errors: false`, so the early stop is not yet explained.

| arm | attempts | resolved | infra errors |
|---|---:|---:|---:|
| base | 4 | 1 | 0 |
| adapter | 4 | 1 | 3 |

- `requests_7309` resolved in both arms with an identical 692-char patch.
- On `fastapi_11194` and `fastapi_14306` the adapter arm hit the 8-minute cap with
  **0 patch** while base produced 1,215-1,482 char patches.
- `rich_3105` produced no patch in either arm.

The adapter arm is slower and more often produces nothing within the same
28-call / 8-minute budget. That is the same shape as the E4B adapter result —
better training loss, no resolution gain — and it is a behavioural effect worth
recording even at n=4.

**Verdict: no evidence of improvement, weak evidence of harm.** Not enough
attempts to claim either.

## What this does *not* show

This is not evidence that distillation cannot work, and the earlier framing of
0.17-0.22 as a ceiling was wrong: the leader is at 0.29 on the same base model and
the same harness. Compare the scale before drawing any conclusion.

| | this pilot | a serious LoRA SFT |
|---|---|---|
| tokens processed | 0.61M (100 microsteps x 6,144) | 10-50M |
| optimizer steps | 25 | 500-2,000 |
| effective batch | 4 x 6,144 = 24.6K tokens | 128K-1M tokens |
| windows usable | 151, of which 117 truncated | full-length, packed |
| evaluation | 8 attempts, 4 per arm | 20+ paired attempts |

We are roughly 20-80x short on compute and 2.5x short on evaluation power, and
most of the teacher tokens were truncated away. The hypothesis was not tested;
the pipeline was.

## Consequences

- The `D50` hypothesis stays open; a fair test needs the full 20-attempt panel and
  an explanation for the early stop.
- The window size, not the data mix, may be the binding constraint: 117/151
  truncated windows is a design fault in the pilot, not in the hypothesis.
- GPU quota is exhausted until 7 November, so neither a re-run nor the 31B prompt
  panel can happen before then.
