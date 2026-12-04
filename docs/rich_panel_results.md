# Rich-panel results so far (13 Nov 2026)

## Completed panels

All three ran the same 24-task mixed panel. Only 12 tasks are live-solvable rich tasks
(`E_ship` discriminating); `rich_3782` was excluded by the gold control.

| panel | overall | rich-12 | rich resolved |
|---|---:|---:|---|
| baseline (scored 0.20 prompt) | 8/23 | **4/12** | 3043, 3067, 4075, 4077 |
| v5 prompt (12-min prompt, 8-min panel) | 8/24 | **4/12** | 3043, 3067, 3521, 4077 |
| v4 prompt (v5 + repro + mirror) | 7/23 | **3/12** | 3043, 3067, 4077 |

The raw 8/24 scores were inflated by FastAPI wins that are not reliable in the official
Docker sandbox. On live-solvable rich tasks, **baseline and v5 are tied at 4/12**; v4 is one
worse. The v4 regression is explained by its `/tmp/repro.py` instruction: 19 `FileWriteError`
events and 8 zero-patch tasks, versus 0 such errors in baseline.

## The hard-task union

Across baseline + v4 + v5, only five of the twelve rich tasks are ever solved:

```
solved by at least one:  3043, 3067, 3521, 4075, 4077
never solved:            3052, 3061, 3470, 3535, 3675, 3935, 3942
```

Of the never-solved set, three are plausibly prompt-fixable:

| task | evidence | prompt target |
|---|---|---|
| `rich_3052` | baseline/v4/v5 all edit `prompt.py` correctly but miss `process_response`; hidden test asserts `name == "foo"` | run the issue example and compare the **returned value** |
| `rich_3521` | baseline/v4 never edit (22-call read loop); v5 edits at call 9 and resolves | force an edit by call 10; no pre-edit pytest |
| `rich_3935` | all three edit `padding.py`; gold is `table.py` | producer rule: edit where the value is produced, not the symptom file |

The other four (`3061`, `3535`, `3675`, `3942`) are deep or under-specified and are unlikely
to fall to prompting alone.

## Trace evidence used to design the new arms

- 20 `FileWriteError` events in 18/24 v5 tasks, all from `write_file` to `/tmp/repro.py`.
  The harness blocks path traversal. The baseline prompt has no repro section and has zero.
- Median first edit is 17–19 calls, not the promised 12. `rich_3521` spent 22 calls reading
  `segment.py` and `tests/test_segment.py`, ran pytest, and never edited.
- 0 graph-tool calls in 24 tasks. Declaring them changes nothing.
- 11 `BudgetExceeded` edits; the model reaches the edit at the wall.
- 1 duplicate-anchor `FileEditError` (`rich_4075`) followed by a re-read and a budget-exhausted
  retry.

## Arms ready to run

`notebooks/opus_ws_rich-a` (baseline, hanh024, mirror28) and
`notebooks/opus_ws_rich-b` (davis_v19, patchsmith240, mirror_early) are built and validated.

- `mirror_early` is the evidence-based candidate: baseline + hard edit-by-call-10 plan +
  no pre-edit pytest + no whole-file reads + second-file/producer checklist +
  return-value verification + duplicate-anchor recovery.
- Both kernels must be pushed with `acc='NvidiaL4'` (new kernels otherwise get 2×T4, and
  `torch.cuda.device_count()` is 2, not 4).

## 14 November update: quota reset and Stage 1 launched

The weekly quota reset. Rather than the two 3-arm kernels, one five-arm kernel
(`notebooks/opus_ws_rich-c`) was pushed with `NvidiaL4` on the same 12 tasks:

| Arm | Change |
|---|---|
| `baseline` | exact 0.20 incumbent |
| `mirror_early` | edit by call 10, producer rule, return-value check, no `/tmp` write, 60-line reads |
| `hanh024` | public 0.24 contract-first prompt |
| `davis_v19` | verified 0.22 six-tool prompt, 300 s |
| `headroom16k` | baseline + `max_output_tokens: 16384` only (harness default) |

The five-arm run is the Stage 1 eliminator. `patchsmith240` and `mirror28` were
dropped as redundant with `mirror_early` and the Patchsmith archive.
The exact Patchsmith 0.22 parent (60 s command timeout, 8k output) was packaged
and submitted separately as a banker (58343398), so the panel is free to test
the 16k and prompt mechanisms without risking the only live slot.

A second three-arm kernel, `notebooks/opus_ws_rich-d`, was pushed on the same
12 tasks: `baseline`, `patchsmith60_8k` (the exact banker runtime) and
`patchsmith60_16k` (the same runtime with output headroom). This isolates
whether the 0.22 recipe is genuinely better than our baseline on live-solvable
rich tasks, and whether 16k adds anything. Both kernels reserve GPU quota for
their full timeout; do not launch a third job until they settle.

A Stage 2 notebook is rebuilt but not pushed: `notebooks/opus_ws_rich-e`
(baseline, `hanh024`, `mirror_early`, `patchsmith60_8k`) on the 23-task
rich-only `data/competition/panel_rich23.json` (the 24-task panel minus the
non-live `fastapi_15661`). Push it only after the weekly quota is fresh; it is
the confirmation run, not another screen. The earlier 16k arm was removed after
Stage 1.

Decision rule: promote only an arm at **≥7/12** that beats baseline by **≥3
tasks**. If `headroom16k` is neutral or better, it becomes the default safe
tweak. If no arm clears the bar, keep the banker and run Stage 2 on the 24-task
rich panel before the next live submission.

Collect and analyze when the kernel is terminal:

```bash
kaggle kernels output mdmobashirrahman/gemma-4-opus-ws-rich-c \
  -p outputs/opus_ws/kaggle_31b_rich_c_run
.venv/bin/python scripts/opus_ws/analyze_multiarm.py \
  outputs/opus_ws/kaggle_31b_rich_c_run/opus_ws
```

## Decision

Do not submit an unconfirmed prompt arm. The safest live submission is the exact
0.20 baseline or the exact Patchsmith 0.22 parent. If `mirror_early` reaches
≥7/12 and beats baseline by ≥3 tasks, it is the next prompt candidate; otherwise
keep the banker and spend the next slot on the 16k one-variable test.

## 14 November Stage 1 results (completed)

Both kernels completed. The 12-task `E_ship`-rich panel was run with rotating
arm order and gold/empty controls.

### rich-c (five arms)

| Arm | Resolved | Zero patch | Median | Max | >450 s | Resolved tasks |
|---|---:|---:|---:|---:|---:|---|
| baseline | 3/12 | 0 | 287 s | 438 s | 0 | 3043, 4077, 3067 |
| hanh024 | **4/12** | 1 | 338 s | 484 s | 3 | 3470, 3043, 4077, 3067 |
| mirror_early | 3/12 | 1 | 259 s | 464 s | 1 | 4077, 3067, 3521 |
| davis_v19 | 3/12 | 2 | 285 s | 483 s | 2 | 3043, 4077, 3067 |
| headroom16k | 3/12 | 2 | 271 s | 481 s | 2 | 3043, 4077, 3067 |

### rich-d (three arms)

| Arm | Resolved | Zero patch | Median | Max | >450 s | Resolved tasks |
|---|---:|---:|---:|---:|---:|---|
| baseline | **4/12** | 2 | 194 s | 481 s | 2 | 4075, 3043, 4077, 3067 |
| patchsmith60_8k | **4/12** | 1 | 304 s | 481 s | 3 | 3043, 4077, 3067, 3521 |
| patchsmith60_16k | 3/12 | 2 | 232 s | 484 s | 2 | 3043, 4077, 3067 |

### What the panel establishes

- **No arm clears the promotion bar** (≥7/12 and ≥3 tasks over baseline). The
  best is hanh024 at +1; the exact Patchsmith parent ties the baseline at 4/12;
  the 16k variant is **one task worse** (3 vs 4).
- **The baseline is noisy**: 3/12 in rich-c and 4/12 in rich-d on the same
  tasks, same prompt and caps. This is another ±1-task run-to-run swing.
- **The targeted rules partially worked**: `rich_3521` fell to mirror_early and
  Patchsmith (early edit), and `rich_3470` fell to hanh024 (zero-patch recovery).
  `rich_3052`, `rich_3061`, `rich_3535`, `rich_3675`, `rich_3935` and
  `rich_3942` were never solved by any arm.
- **The arm union is 6/12**: 3043, 3067, 4077, 4075, 3470, 3521. No single arm
  captures the union; a hybrid prompt would be a new hypothesis, not a
  confirmed winner.
- **16k output is not a free win on this panel**. The harness default remains a
  reasonable mechanical choice, but it did not improve these 12 tasks and the
  16k Patchsmith candidate is disabled in the live queue.

### Decision

- Do **not** promote a prompt arm to a live submission on this evidence.
- Keep the exact Patchsmith 0.22 parent (banker 58343398) as the lead.
- Disable `patchsmith16k_7min`, `patchsmith16k_8min` and `rich_headroom16k` in
  the automatic queue; keep the exact Patchsmith parent with a 7-minute cap as
  the only safe follow-up.
- Stage 2 should use the 23 rich-only tasks with **baseline, hanh024,
  mirror_early and patchsmith60_8k**. `notebooks/opus_ws_rich-e` has been
  rebuilt with those four arms and is ready to push after the next quota reset;
  16k is no longer a priority.
