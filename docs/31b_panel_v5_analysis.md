# 31B v5 panel: failure taxonomy and next arms

11 November 2026. Source: `outputs/opus_ws/kaggle_31b_v5/all/opus_ws/`.

## Result

- Fixed 24-task practice panel, gold controls 24/24 pass, empty controls 24/24 fail.
- v5 prompt, baseline-only (no adapter): **8/24 resolved**.
- The panel enforced **8 minutes / 28 tool calls** per task (`remote_paired.py`),
  even though the v5 prompt and `eval_config.yaml` said 12 minutes.
- Mean inference wall time **292 s/task**; projected **10.5 h** for 129 tasks,
  before sandbox setup. The live v5 submission declared a 12-minute cap and
  exceeded the competition's 12-hour window without scoring.

## Failure taxonomy

| Bucket | n | Tasks |
|---|---:|---|
| Resolved | 8 | fastapi_14794, fastapi_14873, fastapi_9753, rich_3043, rich_3067, rich_3521, rich_3782, rich_4077 |
| Zero patch | 6 | fastapi_14306, fastapi_14487, fastapi_9425, rich_3470, rich_3942, rich_4075 |
| Non-empty wrong patch | 10 | fastapi_14258, fastapi_14448, fastapi_14616, fastapi_15800, rich_3052, rich_3061, rich_3535, rich_3675, rich_3935, rich_4070 |

### Zero patch: mostly the 28-call wall, not a refusal to edit

Five of the six had a concrete edit planned and were cut off at the call cap:

- `fastapi_14487`: edit call rejected with `BudgetExceeded` at 28/28.
- `fastapi_9425`: edit call rejected with `BudgetExceeded` at 28/28.
- `rich_3470`: edit call rejected with `BudgetExceeded` at 28/28.
- `rich_3942`: two edits rejected with `BudgetExceeded` at 28/28.
- `rich_4075`: first edit failed because the target occurs twice; the retry was
  rejected with `BudgetExceeded` at 28/28.

`fastapi_14306` is the exception: 28 calls, 19 of them `read_file`, no edit attempt.

The prompt already says "edit by call 12". The model ignored it and only reacted
to the warning at four calls remaining. A **32-call** budget moves that warning
to 28/32 and gives the late edits room; the v6 arm tests exactly that.

### Wrong patch: under-implementation, not mislocalization

The model usually found the right file but implemented only part of the change:

- `fastapi_14258`: right file; used `FastAPIError` and a different message where
  the gold uses a specific `assert` message. The issue text does not state either.
- `fastapi_14448`: +35/−22 in `dependencies/models.py`; gold changes two files,
  +82/−24.
- `fastapi_14616`: +2/−0; gold +10/−2.
- `fastapi_15800`: +16 across two files; gold adds six `docs_src` examples and
  +649 lines total.
- `rich_3052`: +10/−1; gold +29/−5.
- `rich_3061`: +6/−1; gold +67/−24.
- `rich_3535`: fixed one regex range, missed the `\u2500-\u25FF` box-drawing range.
- `rich_3675`: treated `TTY_COMPATIBLE` as "any value means terminal"; the gold
  implements `0`/`1` semantics and also changes `NO_COLOR`/`FORCE_COLOR`.
- `rich_3935`: edited `rich/padding.py`; the gold edits `rich/table.py`.
- `rich_4070`: +13/−7 in `logging.py`; gold refactors nine files, +71/−57.

Several issues are one-line links to a PR or discussion (`rich_3675`,
`rich_3935`). Without the hidden test or the PR, the exact semantics are not
inferable from the issue text. This is a capability/specification ceiling, not a
prompt bug.

## What this means for weight space

The 183-trace target screen and the new panel point the same way: there is no
concentrated token-level failure to edit. The observable failures are budget
exhaustion, incomplete feature implementation and under-specified issues. A
rank-1 weight edit would not fix any of those. The 31B adapters already on disk
(D50 pilot, TeichAI distill) were negative in prior held-out evaluations.

**Decision:** keep 31B work on scaffold, budget and tool protocol. Do not build a
new weight edit from this panel.

## Noise floor

The panel is 24 tasks. At 8/24, the binomial standard error is about 0.10, i.e.
roughly ±2 tasks. A two-task panel difference between arms is therefore not
evidence. The live public split is about 60 tasks; at 0.20 the standard error is
about ±3 tasks, so the historical 0.18/0.20 swing on the same archive is noise.
Treat only a panel gap of three or more tasks as a signal worth a submission.

## Next arms

1. **Base panel** (`notebooks/opus_ws_31b-base`): the exact scored 0.20 prompt,
   same 24 tasks, 28 calls, 8 minutes. Re-run after the mount-race fix.
2. **v4 panel** (`notebooks/opus_ws_31b-v4`): merged prompt + reproduction and
   mirror checks, same harness. Tests whether the unsubmitted v4 prompt beats
   the scored baseline.
3. **v6/v6a** (`notebooks/opus_ws_31b-v6`, `-v6a`): 32 calls plus a hard
   budget-warning rule and an `edit_file` collision rule. v6 is v5-based; v6a is
   baseline-based. Run only after the base/v4 panels free a GPU slot.

The submission decision waits on the base/v4 panels. If the base panel is at
least as good as v5, the safest submission remains the 0.20 baseline prompt; if
v4 is clearly better, v4 is the next candidate. The 12-minute cap is retired.
