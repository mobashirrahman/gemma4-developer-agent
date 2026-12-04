# Rich-panel prompt experiment (11 Nov 2026)

Goal: test the public prompt strategies on tasks that can actually score, and isolate the two
failure mechanisms visible in the v5 traces.

## Why this panel

The shipped-sandbox calibration (`E_ship`) says only **rich** is broadly discriminating:
38/48 rich tasks, 1/67 FastAPI, 0/13 requests, 0/1 httpx. The official grader also runs
Docker containers with a wheel cache that lacks `typing_inspection`; the FastAPI tasks we
resolved in the Kaggle subprocess panel may be false positives. Rich is the reliable target.

`data/competition/panel_rich12.json` is the 12 `E_ship`-discriminating rich tasks already in
the v5 practice panel, so the v5 result (4/12) and the base/v4 panel results are directly
comparable.

| task | issue | gold files | v5 patch |
|---|---|---|---:|
| `rich_4075` | empty print with `end` | console.py | 0 |
| `rich_3470` | record and capture | console.py | 0 |
| `rich_3043` | (resolved) | _export_format.py | 449 |
| `rich_4077` | (resolved) | file_proxy.py | 396 |
| `rich_3052` | `Prompt.ask(case_sensitive=)` | prompt.py | 2,833 |
| `rich_3675` | `TTY_COMPATIBLE` env var | console.py + diagnose.py | 723 |
| `rich_3535` | regex fast path | cells.py + segment.py | 465 |
| `rich_3935` | padding width | **table.py** | 1,355 (padding.py) |
| `rich_3067` | (resolved) | highlighter.py | 655 |
| `rich_3061` | extend tabs with styles | text.py | 992 (gold 8,089) |
| `rich_3942` | markdown styles | default_styles.py + markdown.py | 0 |
| `rich_3521` | (resolved) | segment.py | 441 |

The eight non-resolved tasks split into:
- **3 budget-bound**: `3470`, `3942`, `4075` — first edit at call 26–30 or never.
- **2 second-file omissions**: `3535` (missed `segment.py`), `3675` (missed `diagnose.py`).
- **1 wrong file**: `3935` (edited `padding.py`, gold is `table.py`).
- **1 incomplete flag**: `3052` (only part of `prompt.py`).
- **1 deep implementation**: `3061` (gold 8 KB of span/style logic).

## Trace evidence

Across the 24 v5 traces:

- **20 `FileWriteError` events in 18 of 24 tasks**, almost all from trying to write
  `/tmp/repro.py` with `write_file`. The harness blocks path traversal. The v5 prompt's
  "write a minimal script to `/tmp/repro.py`" is a direct bug. The public 0.24 and Davis
  prompts removed it.
- **Median first edit = call 17**, not the promised 12. 8 tasks first edited at call 20+;
  the 3 rich zero-patch tasks at 29–30.
- **0 graph-tool calls**. Declaring `search_similar_code`, `get_code_neighbors` or
  `get_code_subgraph` makes no difference; the model already ignores them.
- **11 `BudgetExceeded`** edits: the model reached the edit at the wall.
- **1 duplicate-anchor `FileEditError`** (`rich_4075`) followed by a re-read and a
  budget-exhausted retry.

## Arms

All are 31B, no adapter, 8,192 output, thinking 4,096 + summaries, temp 0.2, 8 min.

| arm | tools | calls | timeout | prompt | hypothesis |
|---|---:|---:|---:|---:|---|
| `baseline` | 9 | 28 | 240 | 4,677 | scored 0.20 incumbent; exact archive SHA `eb3d5e…` |
| `hanh024` | 9 | 28 | 240 | 6,985 | public 0.24 claim: contract-first, edit by 12, parallel-impl rule, no repro file |
| `mirror28` | 9 | 28 | 240 | 5,679 | baseline + second-file/producer checklist |
| `davis_v19` | 6 | 28 | 300 | 3,993 | verified 0.22 archive: contract-first + `Done.` termination |
| `patchsmith240` | 6 | 28 | 240 | 4,890 | reserve policy, no `/tmp` writes, edit recovery |
| `mirror_early` | 9 | 28 | 240 | 6,573 | mirror28 + hard edit-by-call-10 plan + duplicate-anchor rule |

`baseline32` (32 calls) was built but dropped after the calibration evidence that a 30-call
arm was worse and time-pressure rules increased wrong fixes.

## Runs

- `notebooks/opus_ws_rich-a`: baseline, hanh024, mirror28.
- `notebooks/opus_ws_rich-b`: davis_v19, patchsmith240, mirror_early.
- Same 12 tasks, 3 arms per notebook, rotating arm order per task, shared vLLM server,
  gold/empty controls re-run before inference.

Analysis: `scripts/opus_ws/analyze_multiarm.py <output>/opus_ws` reports resolves, zero-patch
count, median first-edit call, patch size, gold-file coverage, `/tmp` write errors, and a
per-task × arm matrix.

## Decision rule

Stage 1 (12 tasks) eliminates arms at ≤4/12 and flags any arm at ≥8/12. Stage 2 confirms the
top two plus baseline on the remaining 26 rich tasks (or a 24-task extension) before a live
submission. Treat a 2-task gap at 12 tasks as noise; a consistent gap over 24–38 tasks is
the signal.
