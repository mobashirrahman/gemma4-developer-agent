# Public notebook review — Gemma 4 Developer Agent (11 Nov 2026)

Scope: top public notebooks by LB/votes, plus the two Paper-Track companions. Goal: find any
prompt/scaffold change that plausibly beats our scored **0.20** baseline, and check whether our
practice panel measures anything that can score live.

## 1. What the public bundles actually are

| Notebook | Claimed LB | Tools | Budget | Prompt | Notes |
|---|---|---:|---|---:|---|
| `flexonafft/gemma-4-budget-aware-coding-agent-v2` | 0.22 (585 votes) | 9 | 28 calls / 8 min / 240 s | 4,677 | Byte-identical prompt to our scored 0.20 baseline |
| `bliverrigpdoge/lb-0-22-4-config-files-no-training` | 0.22 | 9 | 28 / 8 / 240 | 4,677 | Same prompt again, repackaged |
| `verracodeguacas/gemma-4-agent-budget-fit-single-agent` | 0.18 (239 votes) | 9 | 28 / 8 / 240 | 4,677 | Same prompt again; author reports 0.18 |
| `honghanhhh/gemma-4-baseline-lb-0-24` | **0.24 claimed** | 9 | 28 / 8 / 240 | 6,985 | Contract-first rewrite of our v5 prompt; claim unverified (search badge 0.18 V3) |
| `victorzhong0110/gemma4-submission-pack-upstream-v8` | — | 9 | 28 / 8 / 240 | 6,985 | Repack of the same 0.24 prompt |
| `davis0178/gemma-4-agent-baseline` | 0.22 author-reported | 6 | 28 / 8 / **300** | 3,993 | Scored archive hash preserved; contract-first + `Done.` termination |
| `navyadevadiga/gemma4-swe-agent-t8-static` | 0.20 then 0.15 | 3 | 25 / 8 / 240, 40 turns | 7,263 | Shell-only edits, thinking budget **256**, temp 0.3 |
| `jvnhonglei/gemma-4-superagent-reproduction` | — | 9 | 28 / 8 / 240 | ~5.0k | Same prompt as bounded-rescue, repackaged |
| `lynnsakurai/gemma-4-budget-fit-agent-w-bounded-rescue` | — | 6 | 28 / 8 / 240 | 5,016 | Draft of the 0.24 prompt, no graph-tool warning |
| `leoprovorov/single-agent-anytime-patch` | — | 6 | 28 / 8 / 240 | 2,994 | temp 1.0, top_k 64; clean generic prompt |
| `hitarthjain0/gemma-4-patch-berserker-evaluate-then-submit` | — | 6 | 28 / 8 / 240 | 3,240 | Local 10-task run: **1/10 resolved, 8/10 patched**, 18.1 calls avg |
| `hitarthjain0/gemma-4-agent-what-took-lb-0-12-0-24` | guide | 6 | 28 / 8 / 240 | 1,006 | Minimal contract-first prompt; no score claim |
| `patchsmith-gemma-4-developer-agent` | — | 6 | 28 / 8 / **60** | 4,890 | Explicit call/time reserves; free `get_status`/`submit_patch` |
| `gemma4-s02-anytime-patch-31b` | — | 6 | 26 / 7 / 240, 70 turns | 5,259 | Baseline prompt + "anytime patch" rules |
| `shimauchu/gemma-davis-v19-temp04` | ε probe | 6 | 28 / 8 / 300 | 3,993 | Davis v19 with temp 0.2 → 0.4 |

**Common recipe (12 of 14 notebooks):** one agent, no analyzer, six tools
(`run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`), 8 min /
28 calls / 240 s, 8,192 output tokens, thinking 4,096 + `include_thoughts: true`, temp 0.2.
The graph tools are either absent or explicitly declared useless. The prompt is contract-first,
forces an edit by call 12, runs one focused check, protects the diff, and submits even if the
local check is red.

**What is genuinely different:**
- Davis v19: 6 tools, `timeout_seconds: 300`, contract-first, and a hard termination sequence
  (`submit_patch` → plain `Done.` → no more tools). Author-reported 0.22 with a preserved archive.
- T8: only 3 tools, **no `edit_file`** (shell heredoc edits), thinking budget 256, 25 calls,
  40 turns. Reports 0.20 then 0.15 for the same version — a clean demonstration of run-to-run noise.
- Hanh 0.24: same budget as our baseline but a longer contract-first prompt; claim not verified.
- Patchsmith: 60 s command timeout and explicit reserve policy (keep 4 calls / 75 s).

## 2. Controlled evidence from the calibration notebook

`davorjerkovic/gemma-4-agent-harness-calibration` is a Paper-Track companion with per-task
measurements for 54 runs. The parts that matter to us:

**Prompt arms, 31B, repaired sandbox, 40 tasks × 3 repeats:**

| Arm | Solved | Notes |
|---|---:|---|
| v3 (baseline) | **56/120 (46.7%)** | 296 malformed edit calls (56.5% of edit calls) |
| v3ed (editor, malformed eliminated) | 53/120 | 0 malformed; **fixing malformed edits did not improve solves** |
| v3rn (renamed args) | 53/120 | 136 malformed |
| v4 (reproduce-first) | 47/120 | worse |
| v4b | 52/120 | — |
| v5 | 48/120 | 0 malformed, still worse than v3 |
| v5s | 42/120 | — |

**Time-rule arms (the idea behind our v6):**

| Arm | Solved /120 | Timeouts | Wrong fixes |
|---|---:|---:|---:|
| control (v4b, no time rules) | **52** | 54 | 11 |
| time rules (v5ta) | 36 | 41 | **35** |
| time rules + thinking 1,024 (v5tb) | 38 | 37 | 45 |
| time rules + 30 calls (v5tc, one run) | 11/40 | 7 | — |

Telling the model to watch the clock / submit early **converts timeouts into wrong patches and
loses ~16 tasks per 120**. The 30-call arm is also worse. This directly undercuts the
"budget-warning" rule in our v6/v6a.

**Malformed edits:** 296 of 3,756 tool calls (7.9%), but 56.5% of edit calls, and 6% of model
time. Eliminating them changes solves by −3/120, i.e. nothing. The chat template's `dictsort`
argument ordering is a real mechanism, but it is not the bottleneck.

## 3. The shipped scoring sandbox is a `rich` benchmark

Paper B calibrates the harness with gold and empty patches in seven sandbox builds. The
**as-shipped** build (`E_ship`, the competition's own wheels) has:

- 43/129 gold passes, 4/129 empty passes, **39/129 discriminating tasks**.
- By repository: **rich 38/48 discriminating; fastapi 1/67; requests 0/13; httpx 0/1.**
- 61 FastAPI tasks fail because `typing_inspection` is missing from the shipped wheelhouse
  (our local `data/competition/wheels` confirms: `typing_extensions` is there,
  `typing_inspection` is not).
- 8 tasks fail on missing `pytest_httpbin`; 7 rich tasks fail on ANSI/Pygments rendering drift;
  4 on missing `dirty_equals`; a few are task defects.

The repaired sandbox (`E_fix4`) unlocks 105/129, but a submission cannot add wheels, so the
scoring ceiling is the shipped build. This matches the leaderboard: top **0.29**, a large
cluster at **0.24**, i.e. ~17–18 and ~14–15 of the ~20 public rich tasks. The public prompt
variants (0.18/0.20/0.22) are all solving the same ~11–13 rich tasks.

**Consequence for our panel:** of our 24 fixed practice tasks, **12 are gold-fail in the
shipped sandbox** (10 FastAPI `typing_inspection`, `rich_3782` and `rich_4070` rendering drift).
Only 12 can ever score live. v5's "8/24" was **4/12 live-relevant plus 4 dead-task wins**
(`fastapi_14794`, `fastapi_14873`, `fastapi_9753`, `rich_3782`). Its live-relevant rate is
4/12 = 33%, not 33% overall by coincidence, and it is likely worse than the 0.20 baseline
(which is ~12/19 public solvable tasks ≈ 63% if only rich counts).

This also explains the five FastAPI "zero-patch" failures in v5: they were unsolvable tasks,
not a budget pathology. The 28-call wall only matters for the three rich zero-patch tasks
(`rich_3470`, `rich_3942`, `rich_4075`).

## 4. What to do next

1. **Retire the 24-task mixed panel.** Use the 38 `E_ship`-discriminating rich tasks, or the
   prepared 24-task rich panel (`data/competition/panel_rich24.json`, 12 existing + 12 new).
   This is the only panel that predicts live score.
2. **Do not ship v6/v6a as built.** The budget-warning/time-rule treatment is measured harmful.
   If we test +4 calls, use 32 calls with **no** time-pressure rule (clean +4-call arm).
3. **The prompt-only ceiling is near.** The same 4,677-char prompt has scored 0.18, 0.20 and
   0.22 on different draws. A 0.24 title is inside that spread. Only a change that solves a
   **category** of rich tasks is likely to move the mean.
4. **Best prompt candidates to test on the rich panel**, in order:
   - our exact 0.20 baseline (control);
   - Davis v19 (verified 0.22 archive, 6 tools, 300 s, contract-first + `Done.`);
   - Hanh 0.24 / upstream v8 prompt (9 tools, 240 s, contract-first + parallel-impl rule);
   - 32-call clean arm based on whichever wins.
5. **Rich failure targets** (v5, live-relevant): `rich_3052` (Prompt.ask case flag),
   `rich_3061` (extend_tabs spans), `rich_3470` (record/capture one-liner, zero patch),
   `rich_3535` (regex fast path), `rich_3675` (TTY_COMPATIBLE semantics),
   `rich_3935` (padding vs table.py), `rich_3942` (markdown styles, zero patch),
   `rich_4075` (print end, zero patch). Three are budget-bound; five are quality-bound.
6. **One live submission/day.** Hold today's until the base/v4 rich-subset results land. If
   baseline ≥ v4 on the 12 rich tasks, keep the 0.20 baseline or try Davis v19 once; do not
   spend the day on a v5-derived arm that is behind on live-relevant tasks.
