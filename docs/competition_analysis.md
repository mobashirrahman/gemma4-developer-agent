# Competition assessment — October 11, 2026

## Objective and deliverable

Build an offline Python software-engineering agent that changes a repository to satisfy a real issue. Submit `submission.zip` with `agent.yaml` at its root. The scorer runs the declarative ADK agent, extracts its source diff and applies it to a fresh repository with hidden verification tests. Resolution rate is the fraction of tasks that pass verification; individual tasks receive no partial credit. Optional PEFT adapters fit inside the archive. [Official evaluation](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/evaluation)

The first submission uses prompts and tool configuration, without training. Submission **57085975** scored **0.18 public** (checked 15 October 2026), matching the independently reported result for the same archive.

Final submission is December 2, entry/team merger November 25, and the optional paper deadline November 12, all at 23:59 UTC. The main competition awards $65,000 and the separate paper track $35,000. [Timeline](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/timeline)

## Current model and execution rules

The October 11 organizer announcement allows these four models:

- `gemma-4-31b-it-qat-w4a16-ct`
- `gemma-4-12b-it-qat-w4a16-ct`
- `gemma-4-e4b-it-qat-w4a16-ct`
- `gemma-4-e2b-it-qat-w4a16-ct`

Every agent within a submission must use the same variant, with optional different adapters. The organizer confirms the same evaluation hardware and time conditions for the smaller variants. A 12B local vLLM launch needs the architecture override included in our evaluation notebook; the scorer already has that change. The September README and overview have stale model restrictions. [Organizer announcement and replies](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287)

The documented environment has four L4 GPUs, a 32,768-token context ceiling and 12 hours for the full hidden task workload, including sandbox setup but excluding verification. The unpacked archive limit is 3 GiB, with LoRA rank at most 128. These are distinct from weekly notebook GPU quota. [Harness README](../data/competition/HARNESS_README.md)

## What we downloaded and measured locally

The API manifest lists **524 files**. There are 129 tasks and snapshots, 127 distinct repository/commit graph files, 127 embedding archives, 124 repository dependency wheels, and the harness/sample/Docker assets. The data-page description also counts task aliases; the downloadable manifest exposes the distinct commit files. We use the manifest when checking completeness.

| Repository | Tasks | Share |
|---|---:|---:|
| FastAPI | 67 | 51.9% |
| Rich | 48 | 37.2% |
| Requests | 13 | 10.1% |
| HTTPX | 1 | 0.8% |

Our JSONL analysis found **127 unique repository/commit pairs**, **35 problem statements shorter than 160 characters**, **82 statements containing a URL**, **zero nonempty hints**, and **38 reference patches touching multiple files**. These are direct local measurements; [the script](../scripts/analyze_data.py) and [per-task table](../research/analysis/tasks.csv) make them reproducible.

This is a small, strongly imbalanced development set. Sparse descriptions and inaccessible links can make localization ambiguous. An improvement concentrated on FastAPI may not transfer: the approximately 120 hidden tasks are from private repositories. Repository-separated folds are saved in [repository_folds.json](../research/analysis/repository_folds.json); all tasks from the same repository stay together. [Official data description](https://www.kaggle.com/competitions/gemma-4-developer-agent/data)

Reference patches and verification tests belong in training analysis and the evaluator. Agent-facing inputs exclude both fields. Near-identical commit pairs must not be randomly split across training and validation.

## Public notebook evidence

The API leaderboard snapshot has two teams at **0.24**, three following teams at **0.22**, and several at **0.20**. It does not disclose their code or prove which teams trained adapters. [Leaderboard](https://www.kaggle.com/competitions/gemma-4-developer-agent/leaderboard)

| Public resource | Evidence we found | Decision |
|---|---|---|
| [Budget-Fit Single Agent](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent) | Public 0.18 configuration, four files, no adapter | First submission |
| [Measure Before You Tune](https://www.kaggle.com/code/dmitriigluzdov/gemma-4-measure-before-you-tune) | Independently reports 0.18 for the same archive and publishes its SHA; broader local comparisons | Reproduction and experiment design reference |
| [Gemma 4 Baseline — LB 0.24](https://www.kaggle.com/code/honghanhhh/gemma-4-baseline-lb-0-24) | Body explicitly says its proposed path toward 0.24 is unmeasured | Do not infer a result from the title |
| [SuperAgent](https://www.kaggle.com/code/matterhorn3838/gemma-4-superagent) | Community comparison reports 0.17 for version 5 | Alternate prompt candidate |
| [Original v19 source](https://www.kaggle.com/code/yiyu0716/g4-pack-yiyu-v19-fixed-trace-t7p5) | Linked experiment report distinguishes original 0.17 archive from local variants | More complex architecture reference |
| [Official starter](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent) | Demonstrates inference and verification; current wheelhouse removed one imported module | Patched evaluation notebook prepared |

The chosen reference uses one agent, temperature 0.2, top-p 0.95, 8,192 output tokens, thinking budget 4,096, and caps of 28 tool calls, 80 turns and 8 minutes. The command/verification timeout is 240 seconds. Its archive SHA is `eb3d5ebf21ce39b186d42937de593e3be62bc329024d59e8693e6c5ce1b20c63`. We reproduced that hash locally and from the completed private Kaggle notebook. Current `adk-submission 0.2.13` compiled it successfully. This establishes archive identity and schema validity, not an expected score.

## Findings from the 181 discussion threads

All threads and **592 comments/replies** are archived with original author/date/link metadata. A keyword index finds 94 threads about harness/tools, 44 about training/adapters, 43 about budgets/sampling, 40 about evaluation integrity and 28 about queues/infrastructure. Categories overlap and are a navigation aid, not a scientific topic model.

**Harness version can change the meaning of an experiment.** A participant replayed 314 graph calls through four builds: nonempty responses changed from 82 to 11 to 270 to 270. The older blanket instruction to avoid graph tools is therefore stale. Their October 9 build also removed `swegemma.models.discovery`, breaking an import in the official starter. Our evaluation notebook uses `adk_submission.discover_declared_models`. Archive wheel checksums and rerun small compatibility probes after updates. [Replay study](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748323)

**Use lexical localization as the baseline, then evaluate graph assistance.** A CPU study reports identifier grep at 30% top-1 patch-file coverage, and grep plus BM25 at 61% top-5 and 74% top-10. These are localization measurements, not agent resolution gains. Listing candidates before opening the first hit is worth testing. Keep symbol-based graph queries small; the released graph is incomplete, and natural-language similarity search is not a dependable general embedding retriever. [Localization study](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747980)

**Async graph omissions should not dominate our hidden-set strategy.** The organizer confirms async functions are absent in the graphs, but no private task touches an async function and async definitions are rare in those repositories. Local FastAPI/HTTPX difficulties can exaggerate this limitation. [Organizer clarification](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745998)

**Editing failures waste expensive reasoning time.** Community traces show malformed multi-argument edits, especially around docstrings, and identical rejected calls repeated many times. A public robust-edit skill reduced editing failures but did not increase resolved tasks in its small three-run, 16-task comparison. First try shorter edit anchors, explicit recovery and shell heredocs; evaluate the skill as a separate variable rather than assuming a leaderboard gain. [Robust-edit report](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747923)

**Thinking behavior changed in the bridge.** With the current bridge, `include_thoughts: false` can still leave thinking enabled when a positive/default thinking budget is present. Use `thinking_budget: 0` for an explicit no-thinking ablation. Older timing comparisons based only on `include_thoughts` may be invalid. [Version comparison](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747914)

**Some reported bugs have already been fixed.** The organizer says the earlier LoRA zeroing problem was fixed in wheelhouse v23, and the reasoning-content compatibility fix is in the newer wheelhouse. They also acknowledged LoRA KV-cache concerns. These reports justify checking adapter effect and serving stability, rather than assuming current LoRA is broken. Compare deterministic outputs/logits with and without an intentionally nonzero adapter before spending a training budget. [LoRA reply](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743508), [reasoning fix](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744354), [KV-cache report](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744331)

**Local verification needs positive and negative controls.** Several threads report gold-patch failures from dependencies and mismatched environments. A participant's soundness study retains 114 of 129 tasks after paired checks. That is their environment-specific mask, not a mask we have verified. Run gold and empty-patch controls locally and report infrastructure exclusions explicitly; keep raw counts too. [Soundness and paired comparisons](https://www.kaggle.com/code/dmitriigluzdov/gemma-4-measure-before-you-tune)

**More orchestration is not established as better.** Public ablations find small or inconsistent gains from an analyzer, while reducing tool budgets can reduce resolution. Temperature and time-cap results vary across independent stochastic runs. Use matched task IDs, the same harness build and serving load, then inspect paired wins/losses and runtime. A single favorable score is weak evidence. [Ablation study](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250), [runtime follow-up](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747857)

**Stronger teachers are not automatically more useful.** One participant found 58–59 resolutions from teachers against 53–54 from Gemma on roughly 124 local tasks, with substantial run-to-run variation and teacher regressions. Use verified complementary successes and concise valid tool interactions, not unfiltered teacher volume. [Teacher comparison](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747168)

**Claims that only LoRA can exceed 0.18 are unproven.** The thread making that claim provides no leading-team artifact audit. Adapter training is a reasonable next research direction, but we cannot conclude it is necessary or sufficient from leaderboard names. [Claim thread](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748051)

**Submission latency is an external bottleneck.** Staff reported about 33 hours of queue waiting on October 10, before execution. A pending submission blocks another even after the daily counter resets. One submission/day is allowed; use local evidence to select meaningful changes. Scoring the full hidden workload within 12 hours still matters, and unfinished-task partial scoring is not assured. [Staff update](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747519)

## Recommended order of experiments

1. **Establish the reproduced reference.** Already submitted. Preserve its SHA, sampling and caps; compare future changes against it.
2. **Check the current harness on CPU.** Validate dataset completeness, compile agents, inspect graph behavior and verify gold/empty controls. This saves GPU quota.
3. **Run a small L4 pilot.** Start with the two-task evaluation notebook. Expand to the saved diagnostic panel after it works. Measure initialization, sandbox setup, agent time, output-token rate, edit rejection, empty patches and test failures separately.
4. **Improve localization and edit recovery independently.** Compare the development prompt with the reference. The development archive changes multiple behaviors and is an exploratory bundle; follow with one-factor ablations if it helps.
5. **Compare model size at fixed total compute.** Evaluate E2B, E4B, 12B and 31B on the same held-out tasks with model-compatible serving settings. Smaller models need to compensate for weaker reasoning with more useful attempts, not simply more tokens.
6. **Train an E2B supervised adapter pilot.** Use verified, concise, license-compatible trajectories; exclude held-out repositories. Start at rank 8 and 512 tokens to establish fit, then increase context if memory permits. Measure action validity and held-out resolution against the unadapted E2B model.
7. **Escalate only on evidence.** A promising recipe can move to E4B/12B/31B on Kaggle or rented hardware. Reinforcement learning comes after reliable scoring, adapter compatibility and supervised gains.

Open-model-generated trajectories and public trajectory datasets are explicitly permitted by an organizer reply. Paid-teacher transmission of competition data is a separate unanswered forum question in our snapshot; self-generated Gemma traces provide a practical starting point. [Training-data clarification](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746046)

No experiment above guarantees a top rank. Larger GPUs offer a real advantage for training and search. Equal scoring hardware limits the final inference budget but does not equalize development resources. Our best use of limited compute is to eliminate avoidable failures, compare fairly and train on high-quality actions that generalize beyond the four practice repositories.
