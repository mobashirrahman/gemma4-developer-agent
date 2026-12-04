# GMFR brief — 14 November 2026

## Position

- Public score **0.20**, rank **241 / 5,703**. Above us: 1 at 0.29, 13 at
  0.24, 91 at 0.22.
- 58 public tasks: 0.20 = 12 solves, 0.22 = 13, 0.24 = 14, 0.29 = 17.
  **0.24 is two tasks away.**
- The score is noisy: the exact 0.20 archive drew 0.20 and 0.15; a public 0.24
  bundle drew 0.24, 0.17 and no score. Treat <3-task gaps as noise.

## Three findings

1. **The 0.24 title is not a different capability.** The only public 0.24
   prompt reruns at 0.17/0.15; its V3 badge was 0.18. The 0.22+ band is a mix
   of a better contract-first prompt and many draws (median 21 submissions).
2. **The strongest public artifact is the Patchsmith 0.22 runtime.** Six
   tools, 60 s command timeout, 28 calls / 8 min, edit in 6–8 paid calls, keep
   4 calls / 75 s, read 80–120 lines, submit even if the local check is red.
   File hashes match the author's exact archive; score is author-reported.
3. **The remaining levers are mechanical, not more orchestration.** 16k output
   headroom (harness default; ours is 8k), a 7-minute cap (8 min sits at the
   12-hour edge), and context hygiene (80% of runs compact; solve odds halve).
   LoRA/SFT, 40 calls, 12-minute caps, graph tools and skills are all negative.

## Decisions requested

1. **Ratify the banker.** Exact Patchsmith 0.22 parent submitted as
   **58343398**; keep as a final unless it scores below 0.15.
2. **Approve the rich-panel rule.** Promote only an arm at ≥7/12 and ≥3 tasks
   over baseline. `rich-c` (5 arms) and `rich-d` (baseline vs Patchsmith 8k vs
   16k) are running.
3. **Approve the final-slot policy.** One 6–7-minute low-risk agent + one
   7–8-minute high-upside arm; the better private score counts.
4. **Small-model bonus:** low-priority hedge. Public E4B runs are 0.05–0.08;
   the small-model top is 0.12. Only spend quota if the main track has no
   promoted arm by 24 November.
5. **Team merger:** decide by 25 November only if the merged-score rule is
   confirmed and the partner adds a verified mechanism.

## Next actions

| Date | Action |
|---|---|
| 14 Nov | Stage 1 complete: no prompt arm clears +3; 16k is worse; 16k variants disabled. Banker 58343398 pending. Automatic systemd queue: exact-banker re-roll + 7-min fallback. |
| 15–20 Nov | Wait for banker/re-roll; no new GPU jobs until quota reset. |
| 21–22 Nov | Stage 2 `rich-e` on 23 rich tasks (baseline, hanh024, mirror_early, patchsmith60_8k). |
| 23 Nov | If Stage 2 has no winner, the 7-minute fallback submits automatically. |
| 24–25 Nov | Final small-model decision; team merger deadline 25 Nov. |
| 26 Nov–1 Dec | Re-roll the stable agent; reserve the second final. |
| 2 Dec | Select two finals (better private score counts). |

## Stage 1 result

The 12-task rich panel completed: baseline 3/12 in rich-c and 4/12 in rich-d;
hanh024 4/12; mirror_early 3/12 (unique `rich_3521`); patchsmith60_8k 4/12;
**patchsmith60_16k 3/12**. No arm clears the ≥7/12 and +3 bar. The 16k variants
are disabled in the live queue. The enabled follow-ups are a re-roll of the
exact banker on a later day and a 7-minute timeout-safe parent delayed to
23 November. Stage 2 is the next decision.

## Automatic queue

`scripts/submission_queue.py` runs as a systemd user service every five minutes. It waits for
the banker, then submits the next enabled candidate as soon as Kaggle allows it,
never while a submission is pending. The queue pauses at 0.24 or at 10 total
submissions and stops on 2 December. See `docs/submission_queue.md`.

## One-line answer

We are two rich-task fixes from 0.24. The public evidence says the fix is a
six-tool, early-edit, contract-first runtime with output headroom and a
7-minute cap — not another LoRA or a longer budget. The banker protects the
downside; the rich panel decides the next real submission.
