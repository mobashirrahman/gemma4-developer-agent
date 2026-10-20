# Research and experiment sprint, 12 October 2026

Our best next investment is a reliable 31B agent with better file selection and editing recovery, followed by a measured 12B comparison. Fine-tuning is a conditional third step. The evidence does not establish that an available public notebook or an arbitrary LoRA will reach the top of the leaderboard.

This sprint downloaded and inspected additional public notebooks, refreshed current discussions and the leaderboard, audited public training data, reanalysed 692 published agent outcomes, ran our own localization benchmark, packaged two agent candidates, and launched GPU and CPU experiments. The research archive currently contains 18 notebooks and 181 discussion threads. Public claims, our CPU measurements, and our GPU measurements are distinguished below.

**Current competitive target.** The refreshed leaderboard has two leaders at 0.24. The exact Budget-Fit archive has an independently reported 0.18 result, with published submission ID and archive hash. Our own identical submission, 57085975, remains pending at the latest check. With roughly 60 public tasks, one additional solved task is about 1.7 percentage points; the observed gap represents only a few additional fixes. The precise public task count and rounding prevent an exact conversion. Sources: [leaderboard](https://www.kaggle.com/competitions/gemma-4-developer-agent/leaderboard), [reproduction and submission history](https://www.kaggle.com/code/dmitriigluzdov/gemma-4-measure-before-you-tune).

**Which public work deserves our attention.**

| Source | What the evidence supports | Our use |
|---|---|---|
| [Budget-Fit Single Agent](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent) | Exact four-file archive independently reported at 0.18. No adapter required. | Frozen baseline; same archive already submitted. |
| [Measure Before You Tune](https://www.kaggle.com/code/dmitriigluzdov/gemma-4-measure-before-you-tune) | Published controls, 692 outcome rows, artifact identities, and negative LoRA results. | Task validity, paired comparisons, serving checks, runtime discipline. |
| [robust-edit](https://www.kaggle.com/code/magicsword001/robust-edit-reliable-edits-for-gemma-4-agents) | Author reports fewer failed edits, but both arms resolved 6/16 in each of three runs. Our downloaded editor tests pass 20/20 on CPU. | Test recovery instructions first; consider the editor if our traces show persistent failures. |
| [Patch Berserker](https://www.kaggle.com/code/hitarthjain0/gemma-4-patch-berserker-evaluate-then-submit) | Useful evaluator and telemetry plumbing; inherited prompt is not evidence of a 0.24 score. | Measurement ideas, with current-harness fixes. |
| [SuperAgent](https://www.kaggle.com/code/matterhorn3838/gemma-4-superagent) | Contract extraction and following sibling implementations are plausible; score improvement is unestablished. | Cheap prompt hypothesis after the first measured comparison. |
| [Current graph replay](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748323) | Same 314 calls returned results 270 times on newer builds versus 11 on the broken September build. Nonempty responses do not establish task-resolution gains. | Revisit small graph queries after lexical search; avoid a wholesale graph expansion. |

The notebook titled [“LB 0.24”](https://www.kaggle.com/code/honghanhhh/gemma-4-baseline-lb-0-24) explicitly describes an unmeasured configuration in its body. API notebook sort order and titles do not authenticate competition scores. The [identifier-search notebook](https://www.kaggle.com/code/hitarthjain0/gemma-4-agent-can-grep-find-the-bug) returned HTTP 404 when pulled; we retained its public discussion and implemented an independent benchmark rather than claiming to have run its code.

**Our completed CPU experiment: file localization.**

We read the pre-fix Python source from all 129 snapshots without executing repository code. Tests, virtual environments and Git metadata were excluded. Query terms come from the issue text. Reference-patch paths are inspected only after rankings are computed. One task has no existing eligible source file, leaving 128 for file-recall metrics.

| Ranking method | Hit at 1 | Hit at 5 | Hit at 10 |
|---|---:|---:|---:|
| Identifier occurrence counts | 28.1% | 42.2% | 46.9% |
| BM25 over issue and source | 38.3% | 65.6% | 75.8% |
| Reciprocal rank fusion of both | 38.3% | **68.8%** | **82.0%** |

Fusion top-five recall by repository is 68.8% for Rich, 63.6% for FastAPI, and 92.3% for Requests. HTTPX has only one task and cannot support a general conclusion. The implementation has no learned parameters or gold-path inputs. It removes merged-PR checklist tails from queries and excludes numeric-only tokens; those limitations deserve a separate ablation. Its identifier extraction differs from the community study, so these numbers should not be compared as a reproduction of that study.

Practical implication: reading a shortlist of plausible files is worth testing against blindly following one search hit. An 82% file hit rate is not an 82% task-resolution rate. Some valid solutions can touch files absent from the reference patch. Hidden repositories may differ substantially.

Artifacts: [summary](../research/analysis/localization_summary.json), [per-task rankings](../research/analysis/localization_results.json), [benchmark](../scripts/benchmark_localization.py), [deployable read-only helper](../agent_tools/localize.py). The live helper reproduced cached top-ten rankings exactly on one example from each of Rich, FastAPI and Requests; [parity evidence](../research/analysis/localization_live_parity.json). The candidate is [packaged and compiled](../submissions/candidate_shortlist/validation.json), but model adoption and task outcomes are unmeasured.

**What the published outcome data changes.**

Our reanalysis verifies 692 unique config/task outcome rows and that they belong to the publisher's 114-task soundness mask. These are another participant's runs, not ours. The mask must be checked again under our installed dependencies and wheels.

- V4 solved 27/70 development tasks versus Rozen's 16/70, but both solved 12/44 held-out Rich tasks. The paired development difference has exact sign-test p=0.0127; the held-out comparison has five wins each and p=1.0. This is a concrete example of development gains failing to transfer.
- A development-selected budget variant solved 18/70 versus 16/70, then only 7/44 held-out versus 12/44. We should reserve fresh tasks for confirmation instead of repeatedly selecting prompts on the same cases.
- A trained adapter reduced token loss while resolving 2/32 runs versus the base model's 4/32 in a small regression check. Lower loss alone is insufficient for promotion.
- A byte-identical Rozen archive has reported public scores of both 0.10 and 0.06 in the publisher's submission history. Sampling, runtime and historical harness changes make isolated public-score differences difficult to interpret.

Sources and calculations: [published dataset](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-task-soundness-and-local-results), [our reanalysis](../research/analysis/public_results_reanalysis.json), [analysis script](../scripts/analyze_public_results.py). These comparisons were exploratory, include differing agent designs and budgets, and are not corrected for multiple comparisons.

**A public training dataset we excluded.**

The advertised [TFD trajectory resource](https://www.kaggle.com/datasets/rajrajak99/gemma-4-tfd-agentic-trajectories) contains placeholder patch additions such as `# surgical guard 1`, incomplete diff examples, pass-only reproduction functions followed by claimed failing observations, and calls to `search_code`, `view_file`, `create_reproducer`, `edit_file_replace` and `verify_fix`. Those tools are absent from the competition harness. The supplied artifacts do not establish executable, verified trajectories. Its usability rating measures dataset presentation, not training-label validity. We are excluding it from SFT; [file hashes and evidence](../research/analysis/tfd_dataset_audit.json).

**Experiments launched and prepared.**

| Experiment | State at report preparation | Design and limit |
|---|---|---|
| [31B edit recovery](https://www.kaggle.com/code/mdmobashirrahman/gemma-4-paired-edit-recovery) | Running, version 2 | Exact baseline versus one system-prompt revision; six candidate tasks; alternating arm order; unchanged sampling, 28 calls and eight-minute task budget. Gold must pass and empty must fail behaviorally before inference. Three-hour session cap, at most six quota hours. |
| [CPU task controls](https://www.kaggle.com/code/mdmobashirrahman/gemma-4-task-controls) | Complete, version 1 | Twenty gold/empty runs across ten candidates, completed in 211 seconds. Five valid tasks; exclusions retained. No GPU. |
| [Source-layout controls](https://www.kaggle.com/code/mdmobashirrahman/gemma-4-src-layout-controls) | Complete | All four affected tasks recovered: gold passes, empty fails. Eight verifier runs in 151 seconds, with imports confirmed inside repository snapshots. No tests or assertions changed. |
| 12B comparison | Prepared, not launched | Same paired design, organizer-required architecture override, two-hour cap / four quota hours. Use a common valid panel and measure task outcomes and runtime. |
| Shortlist agent | Compiled, not launched | One setup call installs the read-only helper, then the solver uses one ranked shortlist. Includes bounded graph fallback and patch hygiene; this bundles several changes and needs ablations before causal claims. |

The first GPU launch failed in 11 seconds of notebook execution because the default Kaggle image used Python 3.13 and the official binary wheels require 3.12. Version 2 pins the official starter's Docker digest and checks Python before installation. It also replaces the `swegemma.models.discovery` import removed in 0.2.11. Subsequent notebook generators record wheel SHA256 values. Future generated inference notebooks separately time Phase 1, because hidden execution limits exclude verification and full evaluator duration includes it.

Two of the initial Requests candidates failed gold controls in another participant's environment. Our notebook deliberately screens them rather than assuming transfer; their control outputs can document whether the same limitation exists here. If excluded, the six-candidate screen becomes smaller. We must not report it as a six-task scored comparison.

No new leaderboard gain or own GPU resolution result is claimed yet. Current status and completed outputs are collected with `make experiments-status`; [status artifact](../research/analysis/experiment_status.json).

The completed CPU screen retained `rich_3777`, `rich_3180`, `rich_3105`, `fastapi_14986` and `fastapi_11194`. `fastapi_14583` lacks `inline_snapshot`; HTTPX imports a package without the snapshot's `Stream` API; two Requests gold patches fail and a third Requests task passes empty. Source inspection confirms that swegemma 0.2.11 skips both editable installation and test dependency installation for `SubprocessManager`, whose default `PYTHONPATH` includes the repository root but omits `src/`. This supports a specific import-path diagnosis, which the second CPU notebook tests. These results show why another participant's soundness mask cannot be applied blindly to our environment.

The second CPU notebook confirmed the diagnosis: `httpx_3672`, `requests_7315`, `requests_6644` and `requests_7427` all become sound with `src/` first on the Python import path. Their gold tests pass (24, 1, 1 and 216 passing tests respectively), and their empty controls fail. Import-origin probes point at each snapshot's source. This gives nine valid tasks among ten candidates after a documented environment repair. The official test patches and verifier assertions remain unchanged. It does not establish that the hidden scoring environment has the same defect. [Compact before/after evidence](../research/analysis/environment_controls.json).

**How to spend the remaining quota before 17 October.**

The account had 21.67 GPU quota hours available before active-job reservations appeared. At 22:06 UTC on 11 October, it reported 8.91 hours used and 23.63 reserved, leaving zero unreserved. The unconsumed allowance was still 21.09 hours: reservation is not completed consumption. L4×4 charges two quota hours per wall-clock hour. The account is shared with other active projects, so this is a planning budget, not an exclusive reservation. Recheck after the capped experiment finishes before launching another GPU job. Reset is **17 October, 02:00 Europe/Berlin**.

| Priority | Planning ceiling, quota hours | Decision it resolves |
|---|---:|---|
| First 31B paired screen | 6 | Does recovery prevent wasted turns and preserve correct patches? Stop early on infrastructure failures. |
| 12B and shortlist screen | 4 | Can faster inference buy useful extra exploration within a submission-safe budget? Use valid common tasks and isolate changes. |
| Adapter feasibility and short SFT | 6 | Only proceed with verified native trajectories, correct rendering and a reliable base. Stop if compatibility or memory fails. |
| Fresh-task confirmation | 4 | Recheck the strongest candidate, with an additional seed where affordable. Preserve the baseline if gains fail to transfer. |
| Debugging buffer | 1 | Startup, environment diagnosis, save/reload and inference-effect checks. |

These ceilings total 21 hours. Early finishes should fund more confirmation tasks. They are not instructions to consume the full quota regardless of evidence. Do not run unrelated competing inference servers when comparing speed.

**Fine-tuning and hardware choice.**

The local RTX 2060 SUPER has 8 GiB total and about 7.2 GiB free. [Unsloth's current guide](https://unsloth.ai/docs/models/gemma-4/train) documents an 8 GB minimum for E2B QLoRA, 10 GB for E4B, and 22 GB for 31B. These are configuration-dependent minimums, not measured long-context training peaks on our machine. E2B remains a borderline local feasibility test; our training environment imports and a small FP16 CUDA operation have passed, but no model training step has been demonstrated. E4B, 12B and 31B should use Kaggle or larger hardware for training.

One 24 GB L4 could plausibly host a short-context, low-rank 31B QLoRA pilot at the documented minimum; real agent contexts, optimizer state and activation memory still need measurement. Four L4s do not automatically behave as one 96 GB training device. The 12B model is now supported by Unsloth and is a sensible Kaggle student candidate, but its exact training peak and adapter compatibility with the competition QAT checkpoint remain untested. Model-only file sizes do not answer that question.

Prefer supervised fine-tuning before expensive online RL in this sprint. Native successful trajectories should contain actual tool calls and observations from the current harness, executable source changes, clean verifier passes and bounded budgets. Deduplicate repository/commit overlap, keep repositories separate for validation, and train on assistant outputs with the serving model's real chat template. Do not copy synthetic success labels or foreign tool names into the training mix.

Before promotion, require: finite gradients and a successful save/reload; adapter tensors targeting supported text projections; rank at most 128 and an archive below 3 GiB; measurable base-versus-adapter inference effect on the official vLLM route; and a paired improvement in solved tasks without an unacceptable runtime increase. Our CPU replay of a published historical adapter-effect probe passes, but this does not verify a new adapter or today's deployment stack. [Replay result](../research/analysis/public_lora_effect_replay.json), [source kit](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-serving-and-lora-verification-kit).

**Additional resource: 20 unused TPU hours.** The quota API reports a separate untouched TPU allowance. Google's MaxText documents native LoRA/QLoRA on single-host TPUs and specifically supports Gemma 4 E2B/E4B with `scan_layers=False`. This creates a possible way to preserve GPU hours for agent evaluation. Before spending a long TPU run, validate checkpoint conversion, one finite training step, and export of compatible PEFT tensors that change outputs on the official GPU scorer route. MaxText/Orbax checkpoints cannot be submitted directly as a substitute for the allowed base checkpoint. This route is researched, not installed or launched. [Google MaxText native LoRA guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/tutorials/posttraining/native_lora.md), [Gemma 4 conversion and model notes](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/gemma4/Run_Gemma4.md).

**Ranked hypotheses for climbing the leaderboard.**

1. **Eliminate repeated rejected edits.** Strong direct trace evidence; low implementation cost. The current paired GPU screen tests this first. Measure rejected-call streaks, time to first successful edit, nonempty patches and resolved tasks.
2. **List candidates before reading.** Our CPU recall result justifies a GPU trial. Measure source-file discovery before the first edit and subsequent task resolution; compare against the same agent without the helper.
3. **Spend saved time on one behavioral check and one repair.** Require an issue-specific assertion or a narrow existing test. More reviewers or whole-suite testing can consume the available budget without fixing the underlying behavior.
4. **Test 12B against 31B under a common time budget.** Faster generation could support more useful tool turns; the smaller model could also lose core reasoning quality. This is an empirical question.
5. **Use graph tools selectively on the current build.** Try exact/suffix symbols with small results after lexical ambiguity. The historical claim that all graph queries return nothing is stale; the benefit of graph output remains unproven.
6. **Fine-tune for observed failure modes using verified native data.** Shorter successful actions, correct call boundaries, recovery after a genuine failure, and exact API contracts are stronger targets than generic coding prose. Retain reasoning rather than indiscriminately training it away.
7. **Defer broad RL and large agent ensembles.** Full repository rewards are slow and environment-sensitive; sequential reviewer chains spend the same global inference budget. Reconsider once a reliable evaluator and a useful SFT baseline exist.

The deployment gate is improvement on fresh, sound tasks plus a credible full-run timing estimate. An eight-minute cap could consume 16 hours if all 120 tasks hit it. Around 5.5 active minutes per task gives 11 hours before setup; current community calibration supports it as an operating candidate, not a universal guarantee. Measure Phase 1 setup and active inference separately, and preserve a margin under the 12-hour global limit. [Runtime calibration and sampling ablations](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747857), [thinking and tool-budget ablations](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250).
