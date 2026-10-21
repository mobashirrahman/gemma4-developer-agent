# Discussion scan, 20 October 2026

Scope: refreshed the competition forum from the API with `scripts/refresh_discussions.py`.
The archive now holds **236 topics** (29 more than the 207 in the 15 October snapshot);
all new threads and every thread whose comment count changed were re-fetched. Raw data:
`research/raw/topics.json`, `research/raw/discussions/`, `research/raw/discussions_refresh.json`.

This note supersedes the "pending" status for submission 57253584 in earlier documents:
a live API check on 20 October shows it **COMPLETE with public 0.15**. No submission is
currently pending.

## Bottom line

The forum has shifted from "find the trick" to "the leaderboard is compressed and noisy,
and the evaluation environment was lying to us." The most useful new material is about
measurement fidelity, not a new architecture. The strongest concrete opportunities are:

1. Fix the local evaluation environment (CPU-only, immediately).
2. Re-enable the now-working code-graph tools, which our prompt still bans based on a
   pre-October build.
3. Attack the "right file, wrong fix" bucket with small, isolated prompt/verification
   changes.
4. Protect against context overflow, which silently discards otherwise-good patches.
5. Re-test the 5-minute vs 8-minute budget on a larger panel.

LoRA, 12B/E4B, skills and extra agents are not good next moves on current evidence.

## The leaderboard is 11–14 solves out of 58

Public scores are floored to two decimals over exactly 58 public tasks (derived in
[743506](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743506)).
That makes the recent board:

| Displayed score | Tasks solved |
|---:|---:|
| 0.24 | 14 / 58 |
| 0.22 | 13 / 58 |
| 0.20 | 12 / 58 |
| 0.18 (our baseline) | 11 / 58 |
| 0.15 (our optimized prompt v2) | 9 / 58 |
| 0.10 (our SuperAgent probe) | 6 / 58 |

Two consequences:

- The whole top of the leaderboard is separated by **three tasks**. A two-task gain moves
  us from 0.18 to 0.22.
- The binomial standard deviation at 11/58 is about **3 tasks**. Our v2 "loss" of two tasks
  is inside noise; the top 0.24 is only ~1 sd above us. A community analysis in
  [748051](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748051)
  argues the observed score distribution is consistent with chance, and
  [750521](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750521)
  reports different public scores from a byte-identical ZIP.

This does not mean the top teams are lucky, but it does mean **single-submission deltas of
one or two tasks cannot guide us**. Every experiment needs paired, same-task comparisons
and enough tasks to see a three-task effect. Our current two-task screens cannot do that.

## What changed in the forum

### Evaluation fidelity was the biggest systemic problem

- [747248](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747248),
  [750509](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750509),
  [750345](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750345):
  the public notebook environment resolves only about half the gold patches — 61/104 in one
  report, 0/64 FastAPI tasks in another — because `typing_inspection`, `dirty-equals`,
  `inline-snapshot` and `pytest-httpbin` are missing, and because bundled repository wheels
  shadow the patched workspace. A fully pinned environment resolves 107/129. These are
  **false negatives in our local screens**, not scorer behavior; the organizer confirms
  every hidden task validates with its gold patch.
- [750573](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750573):
  a new **OOD-45** held-out set (45 post-release bug fixes from 17 projects) with a runner;
  gold resolves 44/45. This is the best available check that a local gain transfers.
- [750175](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750175):
  a patch can pass all designated verification tests while regressing two existing tests;
  the organizer has not said whether hidden scoring runs regression tests outside
  `test_patch`. Do not spend agent time on full-suite regression runs until this is answered.
- [750253](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750253):
  legacy `psf/requests` tasks fail at collection under Pytest 8 because of the old
  `httpbin` fixture. Test files cannot be edited (anti-tampering reset), so these are
  unavoidable false negatives; exclude or downweight those tasks locally.

### The code-graph tools were fixed, and our prompt did not notice

[748323](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748323)
replayed 314 recorded graph-tool calls through four wheelhouse builds. The same calls
returned at least one result **11 times on 30 September, 270 times on the 8–9 October
builds**, and 122 of those answers contained a function or class from a reference-patch
file in the top three. Our wheelhouse is `swegemma 0.2.11`, i.e. the fixed build, but
`agents/budget_fit/prompts/system.md` still says:

> Do not use `search_similar_code`, `get_code_neighbors` or `get_code_subgraph`: they only
> accept exact fully-qualified ids and usually return nothing.

That instruction is stale. It is a prime candidate for a controlled re-test, especially
on terse issue statements where our lexical ranker falls to ~69% top-5.

### Failure modes are now well measured

- [749198](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749198):
  with the default prompt, **38% of tasks never edit a source file**; forcing an edit by a
  deadline converts many of those into wrong-file edits (solved 26 → 30 of 69). Edits are
  necessary but not sufficient.
- [750907](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750907)
  and [750933](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750933):
  the right file is found in roughly 90% of tasks; most remaining losses are wrong or
  incomplete fixes, not failed search.
- [748482](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748482):
  12 of 43 failures required an exact name or wording that the issue text never mentions.
  The agent can only recover this by reading neighboring code/tests and matching existing
  conventions.

### Model choice is settled for now

- [750974](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750974):
  same agent files, 31 tasks. 31B solved 9–11; 12B solved 4 in every setting; E4B solved 0.
  The 12B writes faster but much more, so tasks take longer, not shorter.
- [749259](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749259):
  12B scoring failures continue through 19 October; identical 31B bundles score while 12B
  bundles throw. Stay on 31B.

### LoRA is not a quick win

- The serving problems are largely understood:
  [749528](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749528)
  shows adapters are applied (organizer confirms, with a logit-margin explanation), and
  [749191](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749191)
  identifies the startup OOM as LoRA CUDA-graph memory not being budgeted. Setting
  `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1` (as the current Getting Started notebook
  does) fixes it; rank ≤64 has scored.
- The training evidence is weak:
  [750713](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750713)
  trained 31B on 1,500 trajectories and scored 0.0 because of an adapter scaling factor;
  [750961](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750961)
  reports no autonomous gain over base on a small panel and notes that the SWE-Gym /
  SWE-smith / SWE-Lego recipes use full fine-tuning, not LoRA.
- The claim that the top of the board is LoRA-driven
  ([748051](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748051))
  is disputed in the same thread.

With 30 GPU hours and no verified trajectory dataset, a 31B LoRA SFT run is a poor bet
right now. The local E2B pilot is technically viable but E4B/E2B solve none of the 31-task
comparison, so it cannot move the leaderboard.

### Harness mechanics worth exploiting

- [750490](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750490):
  the automatic budget warning fires at 80% of **tool calls**, not time, and `get_status`
  is usually ignored. `get_status` is free (`count_tool_call=False`), as is `submit_patch`.
- [744692](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744692):
  compaction cannot fire at a 32,768 threshold, and context overflow is caught by a generic
  handler that skips the fallback patch capture. Reported overflow rates are ~12% at
  14,336 and 17–33% at 32,768, with empty patches even after successful edits.
- Our own read of `swegemma/harness/agent_runner.py` in the v31 wheelhouse: **calling
  `submit_patch` breaks the agent loop on that turn** (`if context.patch_submitted: break`).
  It cannot be used as a periodic checkpoint. The only defence against overflow is keeping
  the context lean and submitting before it fills.
- [744272](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744272):
  the double-JSON tool-result bug was fixed in the 30 September wheelhouse. No action.

### Submission operations

[747519](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747519)
documents the queue crisis: >15 h waits, a one-pending-submission limit, and recovery of
older affected runs. Queue delay fell to ~14 h by 9 October, but
[750905](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750905)
still reports an 18-hour run on 20 October. Plan a 24-hour submission latency and never
submit an unmeasured candidate.

## Candidate next moves, ranked

### A. Build a scorer-faithful local evaluation suite (CPU, do first)

This is the highest-leverage action and costs no GPU. Our last control screens validated
only 6/12 and 8/12 tasks because of environment failures; the forum now explains exactly
why and how to fix it.

- Add `typing_inspection`, `dirty-equals`, `inline-snapshot` and `pytest-httpbin` wheels to
  the sandbox base (or install them before verification).
- Ensure `/workspace` precedes `site-packages`, or remove bundled `fastapi`/`requests`/
  `httpx`/`rich` wheels from the verification path so the patch is actually imported.
- Keep Pytest 8.4.2 (the scorer's version); do not "fix" the legacy `httpbin` tasks.
- Use OOD-45 as the held-out set, and our 129-task public suite for development.
- Acceptance gate: gold resolves ≥100/129 and ≥40/45; empty fails on every retained task.
  Freeze that panel before spending GPU hours.

The three panel-expansion kernels already running cover the remaining 129 tasks; adding
the missing dependencies afterwards should turn many current exclusions into valid tasks.
Until this exists, every GPU screen is underpowered and every 1–2 task result is noise.

### B. Re-enable the fixed code-graph tools as one small prompt delta

Remove the stale ban and allow **one or two** graph calls when the target file is not
obvious from the issue text: `search_similar_code` for a distinctive error string or
symbol, then `get_code_neighbors` on the best candidate. Cap the output and stop after
two calls. Test against the unchanged baseline on 24–30 repository-stratified tasks,
alternating arm order and running two seeds.

Why: the 8–9 October build returns useful results on 270/314 calls and puts a
reference-patch node in the top three on 122; our prompt still bans the tools based on the
30 September build (11/314). This is the cheapest way to attack the terse-query weakness.

### C. Attack "right file, wrong fix" with micro-deltas

Do not rewrite the prompt again. Test one small change at a time on the expanded panel:

1. **Specification extraction**: before editing, list the exact symbol names, error strings,
   types and edge cases named in the issue; mirror the naming of neighboring code and
   tests when the issue is silent.
2. **One targeted verification + one repair**: run the single most relevant test file, read
   the failure, make one correction, submit. No full-suite runs (see 750175).
3. **Convention search**: when the issue names a feature but not a symbol, search tests and
   call sites for the closest existing name before inventing a new one. This targets the
   12/43 "unknowable name/wording" failures.

The `notebooks/paired_verification` screen was built for this but never run. Run it on the
expanded panel; report resolved rate, wrong-fix rate and zero-patch rate, not just mean
score.

### D. Context discipline to stop zero-patch overflows

Add explicit output caps to the baseline prompt: read at most ~150 lines, pipe shell output
through `head`/`tail`, never `cat` a whole file, never print a whole diff, and keep a short
state summary. Measure context-overflow and empty-patch counts in the traces.

Why: 12–33% of sessions reportedly overflow, and overflow discards the patch. Our prompt
has no output caps. Note that `submit_patch` is terminal, so an early submit protects the
patch but ends the run; the aim is to avoid overflow before the final edit.

### E. Re-test the budget: 5 minutes / 40 calls vs 8 minutes / 28 calls

The scored run covers both public and private splits (~120 tasks) inside 12 hours, with
about 2 hours reserved for patch validation. At 8 minutes per task, 120 tasks would be
16 hours; the baseline's 11/58 result shows many tasks finish early, but the margin is
thin. Community measurements put the median at ~4.4 minutes and p95 at 10–13 minutes.

`notebooks/paired_budget` is ready and was never run. Score arms by **tasks solved per
12-hour run**, not by per-task speed, and include the fraction of tasks that submit a
non-empty patch. A 5-minute cap may lose a few deep tasks but could gain overall coverage;
that trade-off is measurable.

### F. Paper track (no GPU, deadline 12 November)

The paper deadline is three weeks before the competition deadline (2 December). Our
measurement pipeline — validated controls, paired screens, external SWE-bench probes,
negative replications, and now a precise account of leaderboard noise — is a better fit for
the paper than another speculative prompt rewrite. Start filling the skeleton with the
existing screen reports while the CPU evaluation work runs.

## Do not spend time on

- **31B LoRA SFT now.** 30 GPU hours is not enough to generate, filter and train a
  competitive adapter; the community's strongest attempted run scored 0 due to scaling,
  and the small controlled comparisons show no autonomous gain. Revisit only after a
  verified trajectory set and a cheap adapter-effect test.
- **12B / E4B / E2B.** 12B is weaker per task and still fails on the scorer; E4B solved 0/31.
- **Skills, subagents, ParallelAgent.** Multiple 0.00-with-skill reports, ADK 1.36's
  `ParallelAgent` bug, and the general finding that simpler constrained agents outperform
  orchestration.
- **Wholesale prompt rewrites.** Our v2 lost two tasks (inside noise), but large rewrites
  add variance and are hard to attribute. Use one-variable micro-deltas.
- **Exploiting harness bugs** (e.g. the JUnit matching issue in 750753). It is being
  investigated, may be fixed, and is not a durable strategy.

## Proposed sequence

| Step | Compute | Work | Gate |
|---|---|---|---|
| 0 | CPU | Finish panel expansion; add missing deps; validate gold/empty on 129 + OOD-45 | ≥100/129 and ≥40/45 gold; empty fails |
| 1 | ~5 GPU h | Graph-tool micro-delta vs baseline, 24–30 tasks, 2 seeds | +3 tasks or clear paired win |
| 2 | ~5 GPU h | Verification/spec micro-delta, same panel | +3 tasks, no zero-patch regression |
| 3 | ~5 GPU h | Budget 5 min/40 calls vs 8 min/28 calls | more solves per 12 h |
| 4 | — | Choose at most one candidate for a submission; keep 0.18 baseline otherwise | paired evidence, not LB noise |
| 5 | CPU | Paper draft and figures | 12 November |

Thirty GPU hours are currently available (quota reset 24 October), and the screen watcher
from 16 October is dead — the queued shortlist/verification/12B screens never ran. Any new
GPU work should be launched manually, one screen at a time, with the output collector
verified.

## Open questions to watch

- Which compaction threshold does the scorer use, and is the lost-patch overflow path fixed?
- Is `timeout_seconds` a hard per-task cut or advisory?
- Does hidden scoring run regression tests outside `test_patch`?
- Is 12B scoring fixed? (Multiple failures through 19 October.)
- Are skills still scoring 0.00 in some bundles?
- Will unfinished tasks at the 12-hour wall be scored as 0, or keep erroring the run?

## Key sources

- Leaderboard size and score granularity: 743506
- Evaluation environment: 747248, 750345, 750509, 750573, 750175, 750253
- Graph tools fixed: 748323
- Failure modes: 749198, 750907, 750933, 748482
- Model comparison: 750974; 12B scoring: 749259
- LoRA serving: 749528, 749191; LoRA training: 750713, 750961, 748051
- Harness: 750490 (budget warning), 744692 (compaction), 744272 (tool-result encoding)
- Noise and reproducibility: 750521, 748051
- Submission operations: 747519, 750905
- Architecture discussion: 750496
