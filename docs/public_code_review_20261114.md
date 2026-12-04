# Public code review — 14 November 2026

Scope: live leaderboard, every public notebook we could pull (244 unique kernels
across three API sort orders), and the refreshed forum. Goal: identify any public
artifact that verifiably beats our 0.20 and extract the mechanism, not the title.

For the 16-notebook deep profile and credibility ledger, see
[`docs/top_notebooks_deep_analysis_20261114.md`](top_notebooks_deep_analysis_20261114.md).

## Leaderboard context

5,703 teams: **0.29 ×1, 0.24 ×13, 0.22 ×91, 0.20 ×488, 0.18 ×1,037, 0.17 ×1,041,
0.15 ×831**. Our 0.20 is rank 241. The public set is 58 tasks, so 0.20 = 12
tasks, 0.22 = 13, 0.24 = 14, 0.29 = 17.

The top 0.29 team (`Yurnero`) has no public notebook. Their forum comments say a
LoRA can score above zero, that stability is part of the intended challenge, and
that 0.31 is reachable. That is a hypothesis, not a reproducible artifact.

## Public artifacts and what they actually establish

| Public artifact | Claim | Verification | Mechanism | Verdict |
|---|---:|---|---|---|
| `denpugovkin/gemma-4-repair-lab-compare-before-you-submit` (exp021) | **0.22** | Author preserves the exact scored ZIP; we matched every file hash from the published notebook and rebuilt it | Patchsmith: 6 tools, 60 s command timeout, 28 calls / 8 min, 8k output, contract-first, edit in 6–8 paid calls, keep 4 calls / 75 s | **Strongest banker.** Submitted 14 Nov as 58343398 |
| same, exp023 | unscored | One-variable candidate; official schema audit passed | Only `max_output_tokens` 8,192 → 16,384 | Next cheap test (`rich_patchsmith16k`) |
| `honghanhhh/gemma-4-baseline-lb-0-24` | 0.24 | Independent reruns: **0.17**, **0.15**, and one timeout; a byte-for-byte scorecard of Version 3 reports the Kaggle page badge was **0.18** | 6,985-char contract-first prompt, 9 tools, 28 / 8 / 240 s | Best public prompt, but the 0.24 title is a best draw, not a stable score |
| `kevlarzanderchi/0-22-mega-ensembl` | 0.22 | Unverified; author asks for reports | Public 0.22 bundle + a `code-tools` skill (`locate.py` ensemble localizer, `check.py` post-edit checker) via `run_skill_script` | Skill-only bundles score 0.00 live; do not ship without a live skill test |
| `flexonafft/gemma-4-budget-aware-coding-agent-v2` | 0.22 | 666 votes; widely reproduced | One agent, 9 tools, 28 / 8 / 240 s, contract-first prompt | Our baseline family; same ceiling |
| `davis0178/gemma-4-agent-baseline` | 0.22 | Author reports 0.22; we submitted the verified archive and got **0.17** | 6 tools, 300 s, contract-first + `Done.` termination | Independent draw; no stable gain |
| `alexust/one-bundle-three-outcomes-0-24-0-17-no-score` | 0.24 / 0.17 / no score | Direct measurement of the same bytes | 8-minute cap sits at the 12-hour edge; 7 min is cheap insurance | Strong evidence for 7 min and for not trusting single draws |
| `navyadevadiga/gemma4-swe-agent-t8-static` | 0.20 then 0.15 | Author reports both | 3 tools, shell-only edits, thinking 256, 25 calls, 40 turns | Run-to-run noise demonstration, not a winner |
| `hitarthjain0/gemma-4-agent-what-took-lb-0-12-0-24` | guide | No score | One agent, no graph tools, hard call budget, force an early edit | Consistent with our mirror_early direction |
| `averywright/gemma-4-caveman-thinking-0-20` | 0.20 | Author reports | Baseline prompt + "think like a caveman" | Same score; no mechanism |
| `zhukovoleksiy/gemma-4-walkthrough-findings-submission` | guide | No score | Thinking on doubles solve rate; caps 5–9 min flat; LB noisy | Supports keeping thinking 4,096 and not over-sizing caps |
| `mobassir/why-your-leaderboard-can-t-see-a-3-point-gain` | analysis | 4,207 mined tasks; paired runs | σ≈1.5 tasks; 18–37 draws needed; compaction correlates with failure | Explains why local 2–3 point gains never appeared live |
| `harshitsama/...noise-check` | analysis | Simulation + LB stats | 58 tasks; 1 task = 0.017; 3-task gap can be noise | Same conclusion |
| `rodrigospalma/same-file-up-to-4-tasks-apart-read-the-lb` | analysis | Own submission history | 60-task grid; typical spread 2 tasks | Same conclusion |
| `boristown/gemma-4-e2b-lora-fine-tuning-swe-agent-baseline` | 0.15 | Detailed 60-task live evaluation | V17 18/60 local, 0.15 LB; heavy engineering, still 0.15 | A well-engineered scaffold does not automatically transfer hidden |
| `dheerajpiduru/gemma-4-e4b-what-moved-the-score-and-what-didn-t` | 0.05–0.08 | Six E4B runs; v7 0.08 then 0.06 unchanged; adapter 7/36 vs 8/36 and 48% slower | E4B submits wrong fixes early, usually under 3 min and 7–20 calls; not time-bound | Small-model ceiling is low without a different mechanism |
| Pilkwang Kim, *Measuring an Agent While Its Evaluator Moved* (blog) | no score | Month of paired local runs + hosted records | Same ZIP 0.10 and 0.15; 58-task grid; 36 calls 14/44 vs 28 calls 17/44; temp 0 16/44 vs 14/44; 12B 11/44 vs 31B 17/44; completion risk dominates small gains | Independent confirmation of the noise and cap conclusions |
| `kevlarzanderchi/0-22-mega-ensembl` | 0.22 | Unverified; skill-based localizer/checker | Adds `locate.py` and `check.py` through `run_skill_script` | Skill execution risk; not a proven mechanism |

## What the public winners do differently

1. **They edit earlier and finish with a reserve.** Patchsmith edits within 6–8
   paid calls and keeps 4 calls / 75 s; Hanh forces an edit by call 12; our
   baseline's median first edit is call 17. This is the most consistent
   difference between the 0.20 and 0.22+ bundles.
2. **They keep the tool surface small.** Six tools, no graph tools. The graph is
   incomplete (no async functions) and graph calls are near-zero in traces.
3. **They use a 60–120 line read discipline.** `read_file` caps at 150 lines;
   whole-file dumps and repeated pages waste the 8-minute budget and push the
   run into context compaction. The 0.22 Patchsmith prompt explicitly reads
   80–120 lines and batches independent searches.
4. **They give the model a finishing contract.** Compile after the last edit,
   run one focused check, correct once, submit even if the local check is red.
   The hidden grader only sees the diff.
5. **They submit often.** The 0.22+ band has a median of 21 submissions; the
   field has 5. Two final submissions are scored by the better private result,
   so there is no downside to selecting a second candidate.

## What is not supported by public evidence

- **LoRA/SFT/DPO:** loss falls, solve rate does not move; adapters silence
  thinking and add 15–30% decode time; a rank-32 adapter at 8 min / 4,096
  thinking timed out, while 6 min / 2,048 scored 0.17. No repeated paired gain.
- **More calls:** 40 calls / 8 min timed out; 40 / 6 / thinking 1,024 scored
  0.12 and 0.10; a 30-call arm was worse.
- **Longer caps:** the 12-minute v5 arm exceeded 12 h and scored nothing.
- **Graph tools / analyzer / skills:** graph tools useless on async code; the
  analyzer split was +1 task in 129 (noise); skill-only bundles score 0.00.
- **Copying a 0.24 title:** exact reruns land at 0.15–0.17.

## Consequence for us

Our path from 0.20 to 0.24 is two tasks. The three rich tasks we have never
solved (`rich_3052`, `rich_3521`, `rich_3935`) are exactly the ones the
contract-first + early-edit + producer-rule prompt targets. If two of them fall,
we are at 0.24. The 0.29 gap needs a capability change (adapter or a better
multi-file agent), not another prompt rewrite; do not spend the remaining days
chasing it without paired evidence.
