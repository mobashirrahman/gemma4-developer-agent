# Next submissions and the path from 0.20 to 0.24+ (14 November 2026)

## Agenda for the next GMFR review

1. **Ratify the banker.** Exact Patchsmith 0.22 parent submitted as 58343398;
   keep it as one of the two finals unless it scores below 0.15.
2. **Read Stage 1.** Promote only an arm at ≥7/12 and ≥3 tasks over baseline.
3. **Pick the next live slot.** Winner with a 7-minute cap; if no winner,
   `rich_patchsmith16k` (one variable) or a re-roll of the banker.
4. **Approve Stage 2.** Top two arms + baseline on the 24-task rich panel; only
   a consistent ≥3-task gain gets a live slot.
5. **Decide the small-model hedge by 24 November.** E4B feedback-loop only if
   the main track has no promoted arm; the bonus is separate ($10,000).
6. **Decide on a team merger by 25 November.** Only if the merged-score rule is
   confirmed and the partner adds a verified mechanism; do not merge for a
   single lucky draw.
7. **Reserve two finals.** One stable high-mean agent and one experimental arm;
   the better private score counts.

## State of play

The live leaderboard snapshot has **5,703 teams**:

| Public score | Teams | Tasks (of 58) |
|---|---:|---:|
| 0.29 | 1 | 17 |
| 0.24 | 13 | 14 |
| 0.22 | 91 | 13 |
| 0.20 | 488 | 12 |
| 0.18 | 1,037 | 10 |
| 0.17 | 1,041 | 10 |
| 0.15 | 831 | 9 |

Our team is at **0.20, rank 241**. The first 0.20 row is rank 106 and the last is
rank 593, so the displayed rank inside a score band is submission-time ordering,
not a finer score. One task is `1/58 = 0.017`; moving from 0.20 to 0.24 is two
tasks, and 0.29 is five more.

The score is not a stable property of the archive. Our exact 0.20 baseline
(`eb3d5ebf…`) scored **0.20 on 20 October and 0.15 on 13 November**. The public
0.24 bundle, rerun byte-for-byte by another team, scored **0.17**; the same file
has also drawn **0.24, 0.17 and no score** in three different runs. The measured
run-to-run standard deviation is about **1.5 tasks per 58-task draw**. Treat any
single-run difference below about 0.05 as noise.

Our own recent draws: Davis v19 0.17, time6 0.15, submit_guard 0.15, public
budget-aware prompt 0.12, baseline 0.15. None of those experiments produced a
three-task panel gain, so they were not better than the incumbent on average.

## What the higher-scoring public code actually does

### The 0.29 team

`Yurnero` has no public notebook or code. Their forum comments are the only
evidence: 17 public tasks solved; they say a LoRA can score above zero, that
stability is part of the intended challenge, and that 0.31 is reachable. This is
consistent with a trained adapter or a more stable scaffold, but **there is no
verified public artifact**. Do not copy a guess.

### The 0.24 band (13 teams)

The only public 0.24 claim is `honghanhhh/gemma-4-baseline-lb-0-24`: a
6,985-character contract-first prompt, 9 tools, 28 calls / 8 minutes / 240 s.
Two independent reruns of that exact bundle produced **0.17** and **0.15**; one
produced no score because the 8-minute cap sat at the 12-hour edge. The band is
therefore a mix of (a) a slightly better contract-first prompt and (b) repeated
draws of the same 0.22–0.24 family. Teams in the 0.22+ band have made a median
of **21 submissions**, versus 5 for the field.

### The author-reported 0.22 recipe (file hashes verified)

The strongest artifact we found is `denpugovkin/gemma-4-repair-lab-compare-before-you-submit`.
Its `exp021` parent is the exact archive its author reports as **0.22**, built on
`hanifnoerrofiq/patchsmith`; we matched all six published file hashes before
packaging. The score itself is author-reported, not independently reproduced:

- one agent, six tools (`run_command`, `read_file`, `edit_file`, `write_file`,
  `get_status`, `submit_patch`);
- 28 paid calls, 8 minutes, 80 turns, **60-second command timeout**;
- `max_output_tokens: 8192`, thinking budget 4,096;
- a 4,892-character prompt: extract the behavior contract, read 80–120 lines,
  edit within 6–8 paid calls, keep 4 calls / 75 seconds for finishing, compile
  after the last edit, run one focused check, submit even if the check is red;
- no graph tools, no `/tmp` write via `write_file`, no test edits.

The same author's next candidate changes **only** `max_output_tokens` from
8,192 to **16,384**, which is the harness default and the value the official
HARNESS_README recommends with thinking 4,096 to avoid an unclosed
`<|tool_call>` tag. That candidate is unscored, but the parent is verified.

### What is not working in public

- **LoRA/SFT/DPO:** loss falls, solve rate does not move. Adapters silence the
  thinking channel and add 15–30% decode time. A rank-32 adapter that was
  reported to score 0.17 needed a 6-minute cap and thinking 2,048; the same
  adapter at 8 minutes / thinking 4,096 timed out and scored nothing. A rank-8
  "edit now" habit adapter raised edit rate from 0–2% to 67% offline and still
  scored 0.12 live. No public adapter has a repeated paired gain over its base.
- **More calls:** 40 calls / 8 minutes timed out; 40 calls / 6 minutes /
  thinking 1,024 scored 0.12 and 0.10. A 30-call calibration arm was worse
  (11/40). The 28-call cap is not the binding constraint for most tasks.
- **Longer caps:** the 12-minute v5 arm exceeded the 12-hour total and scored
  nothing. The 8-minute 0.24 bundle sits at the 12-hour edge; 7 minutes is cheap
  insurance and costs at most one task in 30.
- **Graph tools, analyzer sub-agents, skill-only bundles:** graph calls are
  near-zero and the async graph is incomplete; the analyzer split was +1 task in
  129, inside noise; skill-only bundles score 0.00 live even when they work in
  local Docker. None belong in the next submission.
- **Public-task overfitting:** a 50% local agent scored 0.05 hidden when it hit
  a 15-minute cap; public FastAPI wins are often not live-scorable. Rich is the
  only broadly discriminating public repository.

## What is genuinely different and worth shipping

1. **Contract-first, edit early, finish with reserves.** Patchsmith and
   mirror_early both encode this. Our baseline's median first edit is call 17;
   the winning recipes edit at call 6–10. This directly addresses the three
   rich tasks we have never solved: `rich_3521` (22-call read loop),
   `rich_3935` (edited the symptom file, gold is `table.py`), and `rich_3052`
   (edited but did not return the required value).
2. **Output headroom.** 8,192 → 16,384 is a one-variable change recommended by
   the harness. It can only help when a long thought plus native edit is
   truncated; it does not force longer generation. This is the lowest-risk
   candidate in the queue.
3. **Time margin.** Use 7 minutes, not 8, for the live bundle. The expected
   loss is 0–1 task; the expected gain is avoiding a zero-score timeout.
4. **Context hygiene.** About 80% of runs exceed the 14,336-token compaction
   threshold, and solve odds roughly halve after one compaction. Our prompt
   should read at most 60–120 lines per call, never re-read a region, never
   restate a file, and avoid whole-file dumps. This is already in mirror_early;
   it is not in the baseline.
5. **Submission count and two finals.** The final private score is the better of
   the two selected submissions. Use one slot for a **6-minute low-risk agent**
   (protects against a timeout zero) and one for the best **7–8-minute
   high-upside arm**. Re-roll the stable agent on days when no new mechanism is
   ready; do not spend both slots on the same archive at the same cap.

## The agenda

### A. Stage 1 rich panel — running now

`notebooks/opus_ws_rich-c` was pushed to Kaggle on 14 November with five arms on
the 12 `E_ship`-discriminating rich tasks:

| Arm | Change | Why |
|---|---|---|
| `baseline` | exact 0.20 incumbent | control |
| `mirror_early` | edit by call 10, producer rule, return-value check, duplicate-anchor recovery, no `/tmp` write, 60-line reads | targets 3052 / 3521 / 3935 |
| `hanh024` | public 0.24 contract-first prompt | direct public comparison |
| `davis_v19` | author-reported 0.22 six-tool prompt, 300 s | independent public comparison |
| `headroom16k` | baseline + `max_output_tokens: 16384` only | mechanical truncation fix |

Decision rule: promote only an arm at **≥7/12** that beats baseline by **≥3
tasks**; a 2-task gap at 12 tasks is noise. If `headroom16k` is neutral or
better, it becomes the default safe tweak regardless of the prompt winner.

### B. Banker submission — done today

The exact Patchsmith `exp021` parent was packaged from its author's published
files and submitted on 14 November as **58343398** (SHA `369bcce2…`; pending scoring
at the time of writing). It is the only archive in the public record with an exact-scored 0.22 claim. Expected
outcome is 0.17–0.22; it is a banker, not a final.

### C. Next live candidate

If Stage 1 produces a winner, package it with a **7-minute cap** and submit it
on the next allowed day. If no arm beats baseline, submit
`rich_patchsmith16k` (the author-reported 0.22 parent plus 16k output) as the
one-variable test; do not submit another prompt rewrite without panel evidence.

For the final two slots, two safety variants of the exact banker are packaged:
`submissions/rich_patchsmith60_7min` and `rich_patchsmith60_6min` (only
`max_time_minutes` changes). A combined `rich_patchsmith16k_7min` is also ready.
Use the 7-minute one as the low-risk final if the 8-minute banker shows timeout
risk; keep the 16k or panel winner as the high-upside final.

All packaged candidates were audited on 14 November: one declared model per
archive, six or nine tools, no test-file edits, official `adk-submission 0.2.13`
compile pass. Report: `research/analysis/submission_audit_20261114.json`.

### D. Stage 2 confirmation

Run the Stage 1 winner, `rich_patchsmith16k`, and baseline on the 24-task rich
panel (`data/competition/panel_rich24.json`), then on the 38 `E_ship`-rich
tasks if quota allows. Promote only a consistent **≥3-task** gain over baseline.
This is the step that distinguishes a real 0.24 mechanism from a lucky draw.

### E. Small-model bonus (parallel, only after the main track)

The E4B job 01 completed: baseline **2/6**, compact 4,096 **1/6**. The best
public small-model lead is the E4B "run the related test, read the error, fix
again" feedback loop (0.08 then 0.05, versus 0.05 base). The small-model
leaderboard top is 0.12. If the main track has no promoted arm by 24 November,
spend the remaining quota on two E4B feedback-loop draws; otherwise keep the
quota for Stage 2.

### F. If Stage 2 stalls: context-isolating search sub-agent

The paper-track compaction data says ~80% of runs exceed the 14,336-token
threshold and solve odds roughly halve after one compaction. A read-only
`AgentTool` search sub-agent (`experiments/rich_arms/search_agent.json`,
packaged as `submissions/rich_search_agent`) keeps grep/read output out of the
root coder context and returns a 600-word file/symbol/contract report. It
compiles with `adk-submission 0.2.13` but is unscored. Test it only against
`patchsmith60_8k` on the same rich tasks; the public analyzer split was +1 task
in 129, so the prior is weak.

### G. Do not spend the remaining days on

- another LoRA/SFT/DPO run without a paired local gain;
- 12-minute caps, 40-call caps, or an 8-minute cap on a slow prompt;
- graph tools, analyzer sub-agents, or skill-only bundles;
- repackaging a public 0.24 claim and expecting 0.24;
- a second identical archive at the same cap on consecutive days.

## Automatic queue installed

The daily submissions are driven by the systemd user service
`gemma-submission-queue.service` (five-minute poll). It waits for the seeded
banker (58343398), then submits the next enabled candidate as soon as Kaggle
reports an allowed slot and no pending submission. After the 14 November
panel, the live queue is deliberately small:

1. `patchsmith022_notebook` — exact banker archive re-submitted as a private
   **notebook version** (kernel output `submission.zip`, SHA `369bcce2…`) on a
   later day; this is the first notebook submission.
2. `patchsmith60_7min` — exact Patchsmith parent, 7-minute safety cap, delayed
   to 23 November so Stage 2 can replace it.
2. `mirror_early_7min` — disabled until Stage 2.
3. `search_agent_7min` — disabled until a panel supports it.
4. `patchsmith60_6min` — disabled low-risk final option.

`patchsmith16k_7min`, `patchsmith16k_8min` and `rich_headroom16k` are disabled:
the 16k arms scored 3/12 vs 4/12 for the 8k parent in Stage 1. The queue pauses
at a public score of 0.24, stops at 10 total submissions or
`2026-12-02T12:00:00Z`, and never retries an ambiguous submission. Details:
`docs/submission_queue.md`.

## Calendar

| Date | Action |
|---|---|
| 14 Nov | Stage 1 complete: no prompt arm clears +3; 16k is worse. Banker 58343398 pending; 16k variants disabled; exact-banker re-roll queued. |
| 15–20 Nov | Wait for banker/re-roll; no new GPU jobs until the 21 Nov quota reset. |
| 21–22 Nov | Stage 2 `rich-e` on 23 rich tasks: baseline, hanh024, mirror_early, patchsmith60_8k. |
| 23 Nov | If Stage 2 has no winner, the 7-minute fallback submits automatically. |
| 24–25 Nov | Confirm winner; final small-model decision; team merger deadline 25 Nov. |
| 26 Nov–1 Dec | Re-roll the stable best agent; reserve the second final slot. |
| 2 Dec 23:59 UTC | Select two final submissions (better private score counts). |

## Sources

- Live leaderboard: `research/raw/leaderboard_20261114.json`.
- Refreshed forum: `research/DISCUSSIONS.md`, 342 threads; raw copy in
  `research/raw/discussions_20261114/`.
- Rich panel results: `docs/rich_panel_results.md`.
- Verified 0.22 parent and 16k candidate:
  `research/public_notebooks_20261114/denpugovkin_gemma-4-repair-lab-compare-before-you-submit/`.
- Noise and context-compaction analysis:
  `mobassir/why-your-leaderboard-can-t-see-a-3-point-gain`.
- Public 0.24 reruns: discussions 757588 and 758969; notebook
  `alexust/one-bundle-three-outcomes-0-24-0-17-no-score`.
- Time-cap projection: `alexust/one-bundle-three-outcomes-0-24-0-17-no-score`.
- Output-headroom guidance: `data/competition/HARNESS_README.md` §10.1 and
  `denpugovkin` exp023.
