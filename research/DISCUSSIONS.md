# Archived competition discussions

Snapshot: 2026-11-14. All 342 threads and their archived comments/replies.
Raw JSON: `research/raw/discussions/` (dated copy: `research/raw/discussions_20261114/`).

## Digest: threads that change a decision

| Thread | Why it matters |
|---|---|
| [Testing configs offline on the 129 training tasks: my harness and results](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/759154) | Offline harness on all 129 tasks; 5.5 min/task gave no clear gain |
| [Three lessons from 22 submissions: a zip bug, LB noise, and E4B quitting early](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758969) | 22 submissions: zip carrying a second agent, LB noise, E4B gives up early |
| [LoRA habit adapters changed the agent's behaviour offline but not the live score: three mechanisms](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758968) | LoRA habit adapters changed behaviour but not live score |
| [Harness pitfalls: no async functions in the code graph; bad skill names score 0.00](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758854) | Harness pitfalls: async functions absent from graph; bad skill name = 0.00 |
| [Open code and data: agent configs, weight-editing library and held-out task sets (Gemma 4 E4B)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758821) | Open E4B configs, weight-editing library and held-out sets |
| [Open toolkit for measuring noise in your agent runs](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758817) | Open toolkit for measuring run-to-run noise |
| [Skill-only bundle scores 0.00 on the leaderboard but resolves tasks in the harness's Docker mode locally. Do skill scripts run on the scorer?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758547) | Skill-only bundle scores 0.00 live but works in Docker locally |
| [How many of the 129 tasks are solved by the agentless 0.22 scorer?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758218) | Agentless 31B run: 47/129 local; public vs hidden transfer |
| [To the organizers: 5 concrete scorer fixes, plus an audited task list](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757893) | Five scorer conventions block 24% of correct patches; audited task list |
| [Probing the public/private split to reallocate time](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757626) | Probing the public/private split; Yurnero: 17 / 14 / 13 solved-task bands |
| [I reran a public 0.24 bundle unchanged and got 0.17 (data and short paper)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757588) | A public 0.24 bundle rerun unchanged scored 0.17 |
| [Scoring zero when using LoRA adapters](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755677) | LoRA submissions scored 0.00; another team got 0.17 with rank-32 |
| [Where 76% of a 300-second agent budget actually goes (4 trace audits)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755291) | 76% of a 300 s budget is decode; read_file truncates at 150 lines |
| [Will private leaderboard evaluation use multiple runs to reduce variance?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754295) | Private LB is one run; Yurnero: stability is part of the challenge |
| [[BUG REPORT] tool parser can loop forever on an array tool argument, freezing the inference server for the rest of the run](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753973) | Tool parser can loop forever on an array argument |
| [Is LoRA really helpful?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753793) | LoRA experience: no adapter beat base over repeated runs |
| [How noisy is the public score? 58 tasks, 1 task = 0.017 (simulation + leaderboard stats)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753524) | Public score is k/58; noise simulation and 1-task = 0.017 |
| [Two Final Submissions: is the private score the better of the two?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752220) | Two final submissions: the better private score is used |
| [Current scorer contract: charged time limit, compaction settings, and repository split](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752017) | Current scorer contract: 12 h, compaction, repository split |
| [SFT / distillation LoRAs on Gemma 4 31B: loss falls a lot, solve rate doesn’t move. What would you try next?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751596) | SFT / distillation LoRAs: loss falls, solve rate does not move |
| [Local eval in a scorer-like sandbox: gold patches pass on 127/129 public tasks (was 52)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751487) | Scorer-like local sandbox: 127/129 gold patches pass |
| [🌟Bonus Prize: Small Model Development ($10,000)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751104) | Small Model Development bonus ($10,000); deadline 2 December |

## New since 2026-10-20

| Thread | Author | Posted | Votes | Comments |
|---|---|---|---:|---:|
| [Submission stuck in PENDING for 5 days — please help unblock (Ref: 58167516)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/759162) |  | 2026-11-14 | 6 | 3 |
| [Testing configs offline on the 129 training tasks: my harness and results](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/759154) |  | 2026-11-14 |  | 0 |
| [Eval in kernel is 3x slower than API, vLLM Config to optimise speed](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758972) |  | 2026-11-13 | 1 | 2 |
| [Three lessons from 22 submissions: a zip bug, LB noise, and E4B quitting early](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758969) |  | 2026-11-13 | 2 | 0 |
| [LoRA habit adapters changed the agent's behaviour offline but not the live score: three mechanisms](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758968) |  | 2026-11-13 |  | 2 |
| [Scorer minutes: a toolkit to convert time caps between GPUs and measure run to run noise](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758954) |  | 2026-11-13 | 1 | 0 |
| [Are only November 9 submissions stuck in the queue](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758953) |  | 2026-11-13 | 5 | 3 |
| [Harness pitfalls: no async functions in the code graph; bad skill names score 0.00](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758854) |  | 2026-11-12 | 1 | 0 |
| [Open code and data: agent configs, weight-editing library and held-out task sets (Gemma 4 E4B)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758821) |  | 2026-11-12 | 3 | 0 |
| [Open toolkit for measuring noise in your agent runs](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758817) |  | 2026-11-12 | 3 | 3 |
| [Public repo with our agent configs and run data](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758729) |  | 2026-11-12 | 1 | 0 |
| [Submission stuck in "Notebook Running" for 3 days, blocking all new submissions (ID 58169362)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758599) |  | 2026-11-12 | 3 | 1 |
| [Skill-only bundle scores 0.00 on the leaderboard but resolves tasks in the harness's Docker mode locally. Do skill scripts run on the scorer?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758547) |  | 2026-11-12 | 1 | 1 |
| [Does the scorer serve with the vLLM / swegemma / adk-submission versions from the wheelhouse dataset?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758289) |  | 2026-11-12 | 1 | 0 |
| [How many of the 129 tasks are solved by the agentless 0.22 scorer?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758218) |  | 2026-11-11 | 3 | 0 |
| [Kaggle notebook runtime issue](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757993) |  | 2026-11-11 | 9 | 4 |
| [To the organizers: 5 concrete scorer fixes, plus an audited task list](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757893) |  | 2026-11-11 |  | 0 |
| [Rules clarification — Using competition training examples on DeepInfra and RunPod (§4.b)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757783) |  | 2026-11-10 | -3 | 0 |
| [Exact wheelhouse and L4×4 runtime metadata for the Gemma 4 Developer Agent competition](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757782) |  | 2026-11-10 | -3 | 0 |
| [Question about the scoring environment for the reference patches](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757661) |  | 2026-11-10 |  | 1 |
| [Probing the public/private split to reallocate time](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757626) |  | 2026-11-10 | 4 | 4 |
| [I reran a public 0.24 bundle unchanged and got 0.17 (data and short paper)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757588) |  | 2026-11-10 | 6 | 3 |
| [Is in-sandbox testing (enable_sandbox_testing) on during scoring?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757564) |  | 2026-11-10 | 1 | 0 |
| [Kernel Stopped working while running Evaluation then failure to submit to competition then failed to authorize session](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757322) |  | 2026-11-09 | 2 | 0 |
| [Clarification: Small Model Prize deadline](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757244) |  | 2026-11-09 | 2 | 2 |
| [Are LLM chat tools allowed for annotating our own agent trajectories?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757223) |  | 2026-11-09 | 1 | 0 |
| [Will agents get the contents of issue links and screenshots during offline evaluation?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757149) |  | 2026-11-09 | 2 | 2 |
| [Question regarding timelimits](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756963) |  | 2026-11-08 | 1 | 0 |
| [Are hand-constructed LoRA adapters acceptable (weight edit from activation analysis, not gradient descent)?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756792) |  | 2026-11-07 | 4 | 3 |
| [Team merger: which score does the merged Team carry?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756693) |  | 2026-11-07 | -2 | 0 |
| [How to get started with the solution development of this hackathon problem](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756622) |  | 2026-11-06 | 1 | 1 |
| [Team up: root cause of the edit_file old_string loss (+1-line fix) and a 286-task eval set — our GPU died, looking to merge before 11/25](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756607) |  | 2026-11-06 | -1 | 2 |
| [Local evals: 27 public fastapi tasks can never pass in the sandbox](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756587) |  | 2026-11-06 | 1 | 0 |
| [Gold patches fail](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756461) |  | 2026-11-06 | 1 | 1 |
| [How you guys considering time allocations](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756438) |  | 2026-11-06 | 4 | 1 |
| [Public code: configs, trajectories and analysis scripts for a Gemma 4 E2B agent failure study](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756433) |  | 2026-11-06 | 3 | 0 |
| [Audit: 61 of 129 public tasks can't tell agents apart (+ open configs and data)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756400) |  | 2026-11-06 | 2 | 0 |
| [swegemma, which is built on Google’s ADK](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756336) |  | 2026-11-06 | -1 | 0 |
| [Community resource: pytest-verified context-selection harness + gemma4-locbench-v1 (probe set)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756315) |  | 2026-11-05 | 1 | 0 |
| [Tool-call serialization issue: edit_file repeatedly emitted without old_string](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756051) |  | 2026-11-05 | 1 | 0 |
| [Stuck pending / Notebook Timeout on g4da-submit-v2 — no Public Score, cannot resubmit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756044) |  | 2026-11-05 | 1 | 0 |
| [Scoring zero when using LoRA adapters](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755677) |  | 2026-11-04 | 6 | 9 |
| [Are the reported LoRA issues fixed? I don't see any updates.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755611) |  | 2026-11-04 | 3 | 0 |
| [[fastapi_14186] Task unresolvable: required test skipped due to @needs_pydanticv1 and Pydantic v2 setup](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755554) |  | 2026-11-03 | 1 | 0 |
| [Sending public tasks to a hosted model provider: how should the Competition Data rule be read?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755542) |  | 2026-11-03 | 2 | 1 |
| [The queue time should improve once the ARC-2 backlogs are cleared](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755527) |  | 2026-11-03 | 2 | 2 |
| [Important dataset inquiry for better model alignment](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755391) |  | 2026-11-03 | 1 | 0 |
| [Why has my notebook been submitting for more than a day.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755318) |  | 2026-11-03 | -1 | 2 |
| [Where 76% of a 300-second agent budget actually goes (4 trace audits)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755291) |  | 2026-11-03 | 2 | 1 |
| [Fine tuning with Lora is the only way??!](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755289) |  | 2026-11-03 | 3 | 0 |
| [Why not cap submissions to once in two days](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755183) |  | 2026-11-02 |  | 0 |
| [Public code of my entry: gemma4-swe-agent (Apache 2.0)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755172) |  | 2026-11-02 | 1 | 0 |
| [Stage 1 of wrapper engineering: settings, budgets and lessons](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755066) |  | 2026-11-02 | 1 | 0 |
| [Submission pending for 29+ hours](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754845) |  | 2026-11-02 | 1 | 1 |
| [anybody crossed 0.2 threshold](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754811) |  | 2026-11-01 | 2 | 1 |
| [in EventsCompactionConfig: LlmEventSummarizer drops all tool calls and tool responses](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754783) |  | 2026-11-01 | 5 | 1 |
| [Request to Hosts: Fix Harness Continuation Nudge, Context Duplication & Compaction Bugs Breaking complex agent orchestrations](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754636) |  | 2026-10-31 | -1 | 3 |
| [Clarification: Are model adaptation methods other than LoRA allowed?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754594) |  | 2026-10-31 | 1 | 0 |
| [Which public tasks cannot pass in the scorer's sandbox? Four questions about the grading image](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754586) |  | 2026-10-31 | -2 | 0 |
| [Will private leaderboard evaluation use multiple runs to reduce variance?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754295) |  | 2026-10-30 | 13 | 3 |
| [small model experiments](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754294) |  | 2026-10-30 | 4 | 0 |
| [stuck in 'Notebook Running'](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754023) |  | 2026-10-30 | 2 | 4 |
| [Stuck Submission](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754000) |  | 2026-10-30 | 3 | 0 |
| [[BUG REPORT] tool parser can loop forever on an array tool argument, freezing the inference server for the rest of the run](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753973) |  | 2026-10-29 | 9 | 5 |
| [Is LoRA really helpful?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753793) |  | 2026-10-29 | 6 | 7 |
| [Graph and embedding generation pipeline](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753624) |  | 2026-10-28 | 1 | 0 |
| [This Competition stinks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753613) |  | 2026-10-28 | -2 | 1 |
| [How noisy is the public score? 58 tasks, 1 task = 0.017 (simulation + leaderboard stats)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753524) |  | 2026-10-28 | 6 | 2 |
| [Scorer's vLLM 0.19.1 drops Gemma 4 tool calls emitted before the thought channel closes (MRE)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753521) |  | 2026-10-28 | -2 | 0 |
| [Test-set problem statements: issue text or PR description?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753499) |  | 2026-10-28 | 1 | 0 |
| [want to fine tune the gemma 4 31B model but need computing no worrires](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753488) |  | 2026-10-28 | -3 | 0 |
| [Looking for a big-box teammate — Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753389) |  | 2026-10-28 | -3 | 0 |
| [Anyone Have Success Loading LoRAs onto Gemma E4B?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753388) |  | 2026-10-28 | 1 | 0 |
| [Gemma's Copying Bug: A One-Tensor Repair](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753277) |  | 2026-10-27 | 4 | 0 |
| [Compaction summary call ignores the submission's temperature, top_p and top_k](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753225) |  | 2026-10-27 | 1 | 0 |
| [Submission still running after 24+ hours, is this normal?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753084) |  | 2026-10-27 | 6 | 5 |
| [RUNNING FOR 21 hr . NOW WHAT IS HAPPENING ?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752875) |  | 2026-10-26 | 2 | 2 |
| [Why does nobody have a score of over 0.24?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752848) |  | 2026-10-26 | 12 | 8 |
| [Lora finetuning](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752797) |  | 2026-10-26 | 1 | 2 |
| [Interested in teaming up? Please read our public Gemma smoke-test Code first](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752693) |  | 2026-10-25 | -3 | 1 |
| [Local notebook evaluation imports the installed package instead of the snapshot for some repos](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752672) |  | 2026-10-25 | 1 | 0 |
| [Check your agent config locally before you submit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752671) |  | 2026-10-25 | 4 | 0 |
| [Rerunning "Notebook threw exception" notebooks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752513) |  | 2026-10-25 | 2 | 0 |
| [Practical lessons: keeping a Gemma 4 agent inside time and tool-call budgets (what we changed after a timeout)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752511) |  | 2026-10-25 | 3 | 1 |
| [Scorer sandbox/runtime parity and traceback request for unchanged 31B baseline](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752490) |  | 2026-10-25 | 1 | 0 |
| [Upvote if you have no success with LoRA so far, downvote otherwise](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752312) |  | 2026-10-24 | -4 | 2 |
| [The submission with directory entries fails](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752282) |  | 2026-10-24 | 3 | 0 |
| [LoRA adapters on smaller variants (12B / E4B / E2B): confirmed on the scorer’s vLLM 0.19.1?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752239) |  | 2026-10-24 | 1 | 0 |
| [Two Final Submissions: is the private score the better of the two?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752220) |  | 2026-10-24 | 1 | 1 |
| [E4B submission returned "Submission Scoring Error: incorrect format"](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752128) |  | 2026-10-23 | 1 | 4 |
| [Current scorer contract: charged time limit, compaction settings, and repository split](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752017) |  | 2026-10-23 | 4 | 2 |
| [Ay update on the search_similar_code tool ?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751986) |  | 2026-10-23 | 4 | 0 |
| [Our whole entry is public: configs, local runs, hidden scores (Apache-2.0)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751973) |  | 2026-10-23 | 2 | 3 |
| [[Open Benchmark Suite - 10.0 Usability] Trap-25 Bug Traps, 300 SWE Loop Pairs & W4A16 <\|think\|> Budget Sweep for Gemma 4 Agents](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751959) |  | 2026-10-23 | 4 | 0 |
| [training datasets for SWE agents](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751944) |  | 2026-10-23 | 2 | 0 |
| [Two consecutive "unhandled error" submissions with a prompt-only bundle that is byte-identical to a public 0.17–0.24 recipe — could a host share the traceback?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751872) |  | 2026-10-23 | 1 | 0 |
| [Difficult part in this competition is dealing with wheels, agree or not?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751760) |  | 2026-10-22 | 6 | 2 |
| [-p no:anyio and four other scorer conventions make about a quarter of real fixes unpassable](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751707) |  | 2026-10-22 | 1 | 2 |
| [How can we test the same Docker isolation used by the scorer](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751674) |  | 2026-10-22 | 1 | 1 |
| [SFT / distillation LoRAs on Gemma 4 31B: loss falls a lot, solve rate doesn’t move. What would you try next?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751596) |  | 2026-10-22 | 5 | 2 |
| [Request: let skill scripts reach the code-graph data](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751560) |  | 2026-10-22 | 1 | 0 |
| [Local eval in a scorer-like sandbox: gold patches pass on 127/129 public tasks (was 52)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751487) |  | 2026-10-21 | 18 | 4 |
| ["Notebook Threw Exception" on a non-LoRA submission that validates and compiles locally](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751339) |  | 2026-10-21 | 20 | 41 |
| [Request to hosts: inference kernels](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751311) |  | 2026-10-21 | 1 | 1 |
| [ServerStartupError: Inference server did not become healthy within 1200s.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751264) |  | 2026-10-21 | 3 | 3 |
| [🌟Bonus Prize: Small Model Development ($10,000)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751104) |  | 2026-10-20 | 39 | 8 |
| [31B vs 12B vs E4B with the same agent files: a local comparison](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750974) |  | 2026-10-20 | 19 | 2 |
| [Has anyone achieved reliable gains from LoRA trajectory SFT on Gemma 4 coding agents?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750961) |  | 2026-10-20 | 8 | 11 |
| [Day 1 of doing this competition on 4090](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750933) |  | 2026-10-20 | -2 | 0 |
| [Looking for 1–2 teammates — TPU eval engine that matches the scorer + LoRA pipeline (0.17)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750907) |  | 2026-10-20 | -12 | 5 |
| [Submission stuck in judging](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750905) |  | 2026-10-20 |  | 1 |
| [Submission with a skill scored 0.00 with no error](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750887) |  | 2026-10-20 | 3 | 1 |

## All archived threads

| Thread | Author | Posted | Votes | Comments |
|---|---|---|---:|---:|
| [Submission stuck in PENDING for 5 days — please help unblock (Ref: 58167516)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/759162) |  | 2026-11-14 | 6 | 3 |
| [Testing configs offline on the 129 training tasks: my harness and results](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/759154) |  | 2026-11-14 |  | 0 |
| [Eval in kernel is 3x slower than API, vLLM Config to optimise speed](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758972) |  | 2026-11-13 | 1 | 2 |
| [Three lessons from 22 submissions: a zip bug, LB noise, and E4B quitting early](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758969) |  | 2026-11-13 | 2 | 0 |
| [LoRA habit adapters changed the agent's behaviour offline but not the live score: three mechanisms](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758968) |  | 2026-11-13 |  | 2 |
| [Scorer minutes: a toolkit to convert time caps between GPUs and measure run to run noise](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758954) |  | 2026-11-13 | 1 | 0 |
| [Are only November 9 submissions stuck in the queue](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758953) |  | 2026-11-13 | 5 | 3 |
| [Harness pitfalls: no async functions in the code graph; bad skill names score 0.00](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758854) |  | 2026-11-12 | 1 | 0 |
| [Open code and data: agent configs, weight-editing library and held-out task sets (Gemma 4 E4B)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758821) |  | 2026-11-12 | 3 | 0 |
| [Open toolkit for measuring noise in your agent runs](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758817) |  | 2026-11-12 | 3 | 3 |
| [Public repo with our agent configs and run data](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758729) |  | 2026-11-12 | 1 | 0 |
| [Submission stuck in "Notebook Running" for 3 days, blocking all new submissions (ID 58169362)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758599) |  | 2026-11-12 | 3 | 1 |
| [Skill-only bundle scores 0.00 on the leaderboard but resolves tasks in the harness's Docker mode locally. Do skill scripts run on the scorer?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758547) |  | 2026-11-12 | 1 | 1 |
| [Does the scorer serve with the vLLM / swegemma / adk-submission versions from the wheelhouse dataset?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758289) |  | 2026-11-12 | 1 | 0 |
| [How many of the 129 tasks are solved by the agentless 0.22 scorer?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/758218) |  | 2026-11-11 | 3 | 0 |
| [Kaggle notebook runtime issue](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757993) |  | 2026-11-11 | 9 | 4 |
| [To the organizers: 5 concrete scorer fixes, plus an audited task list](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757893) |  | 2026-11-11 |  | 0 |
| [Rules clarification — Using competition training examples on DeepInfra and RunPod (§4.b)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757783) |  | 2026-11-10 | -3 | 0 |
| [Exact wheelhouse and L4×4 runtime metadata for the Gemma 4 Developer Agent competition](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757782) |  | 2026-11-10 | -3 | 0 |
| [Question about the scoring environment for the reference patches](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757661) |  | 2026-11-10 |  | 1 |
| [Probing the public/private split to reallocate time](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757626) |  | 2026-11-10 | 4 | 4 |
| [I reran a public 0.24 bundle unchanged and got 0.17 (data and short paper)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757588) |  | 2026-11-10 | 6 | 3 |
| [Is in-sandbox testing (enable_sandbox_testing) on during scoring?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757564) |  | 2026-11-10 | 1 | 0 |
| [Kernel Stopped working while running Evaluation then failure to submit to competition then failed to authorize session](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757322) |  | 2026-11-09 | 2 | 0 |
| [Clarification: Small Model Prize deadline](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757244) |  | 2026-11-09 | 2 | 2 |
| [Are LLM chat tools allowed for annotating our own agent trajectories?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757223) |  | 2026-11-09 | 1 | 0 |
| [Will agents get the contents of issue links and screenshots during offline evaluation?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/757149) |  | 2026-11-09 | 2 | 2 |
| [Question regarding timelimits](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756963) |  | 2026-11-08 | 1 | 0 |
| [Are hand-constructed LoRA adapters acceptable (weight edit from activation analysis, not gradient descent)?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756792) |  | 2026-11-07 | 4 | 3 |
| [Team merger: which score does the merged Team carry?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756693) |  | 2026-11-07 | -2 | 0 |
| [How to get started with the solution development of this hackathon problem](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756622) |  | 2026-11-06 | 1 | 1 |
| [Team up: root cause of the edit_file old_string loss (+1-line fix) and a 286-task eval set — our GPU died, looking to merge before 11/25](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756607) |  | 2026-11-06 | -1 | 2 |
| [Local evals: 27 public fastapi tasks can never pass in the sandbox](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756587) |  | 2026-11-06 | 1 | 0 |
| [Gold patches fail](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756461) |  | 2026-11-06 | 1 | 1 |
| [How you guys considering time allocations](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756438) |  | 2026-11-06 | 4 | 1 |
| [Public code: configs, trajectories and analysis scripts for a Gemma 4 E2B agent failure study](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756433) |  | 2026-11-06 | 3 | 0 |
| [Audit: 61 of 129 public tasks can't tell agents apart (+ open configs and data)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756400) |  | 2026-11-06 | 2 | 0 |
| [swegemma, which is built on Google’s ADK](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756336) |  | 2026-11-06 | -1 | 0 |
| [Community resource: pytest-verified context-selection harness + gemma4-locbench-v1 (probe set)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756315) |  | 2026-11-05 | 1 | 0 |
| [Tool-call serialization issue: edit_file repeatedly emitted without old_string](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756051) |  | 2026-11-05 | 1 | 0 |
| [Stuck pending / Notebook Timeout on g4da-submit-v2 — no Public Score, cannot resubmit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/756044) |  | 2026-11-05 | 1 | 0 |
| [Scoring zero when using LoRA adapters](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755677) |  | 2026-11-04 | 6 | 9 |
| [Are the reported LoRA issues fixed? I don't see any updates.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755611) |  | 2026-11-04 | 3 | 0 |
| [[fastapi_14186] Task unresolvable: required test skipped due to @needs_pydanticv1 and Pydantic v2 setup](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755554) |  | 2026-11-03 | 1 | 0 |
| [Sending public tasks to a hosted model provider: how should the Competition Data rule be read?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755542) |  | 2026-11-03 | 2 | 1 |
| [The queue time should improve once the ARC-2 backlogs are cleared](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755527) |  | 2026-11-03 | 2 | 2 |
| [Important dataset inquiry for better model alignment](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755391) |  | 2026-11-03 | 1 | 0 |
| [Why has my notebook been submitting for more than a day.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755318) |  | 2026-11-03 | -1 | 2 |
| [Where 76% of a 300-second agent budget actually goes (4 trace audits)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755291) |  | 2026-11-03 | 2 | 1 |
| [Fine tuning with Lora is the only way??!](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755289) |  | 2026-11-03 | 3 | 0 |
| [Why not cap submissions to once in two days](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755183) |  | 2026-11-02 |  | 0 |
| [Public code of my entry: gemma4-swe-agent (Apache 2.0)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755172) |  | 2026-11-02 | 1 | 0 |
| [Stage 1 of wrapper engineering: settings, budgets and lessons](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/755066) |  | 2026-11-02 | 1 | 0 |
| [Submission pending for 29+ hours](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754845) |  | 2026-11-02 | 1 | 1 |
| [anybody crossed 0.2 threshold](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754811) |  | 2026-11-01 | 2 | 1 |
| [in EventsCompactionConfig: LlmEventSummarizer drops all tool calls and tool responses](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754783) |  | 2026-11-01 | 5 | 1 |
| [Request to Hosts: Fix Harness Continuation Nudge, Context Duplication & Compaction Bugs Breaking complex agent orchestrations](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754636) |  | 2026-10-31 | -1 | 3 |
| [Clarification: Are model adaptation methods other than LoRA allowed?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754594) |  | 2026-10-31 | 1 | 0 |
| [Which public tasks cannot pass in the scorer's sandbox? Four questions about the grading image](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754586) |  | 2026-10-31 | -2 | 0 |
| [Will private leaderboard evaluation use multiple runs to reduce variance?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754295) |  | 2026-10-30 | 13 | 3 |
| [small model experiments](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754294) |  | 2026-10-30 | 4 | 0 |
| [stuck in 'Notebook Running'](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754023) |  | 2026-10-30 | 2 | 4 |
| [Stuck Submission](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754000) |  | 2026-10-30 | 3 | 0 |
| [[BUG REPORT] tool parser can loop forever on an array tool argument, freezing the inference server for the rest of the run](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753973) |  | 2026-10-29 | 9 | 5 |
| [Is LoRA really helpful?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753793) |  | 2026-10-29 | 6 | 7 |
| [Graph and embedding generation pipeline](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753624) |  | 2026-10-28 | 1 | 0 |
| [This Competition stinks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753613) |  | 2026-10-28 | -2 | 1 |
| [How noisy is the public score? 58 tasks, 1 task = 0.017 (simulation + leaderboard stats)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753524) |  | 2026-10-28 | 6 | 2 |
| [Scorer's vLLM 0.19.1 drops Gemma 4 tool calls emitted before the thought channel closes (MRE)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753521) |  | 2026-10-28 | -2 | 0 |
| [Test-set problem statements: issue text or PR description?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753499) |  | 2026-10-28 | 1 | 0 |
| [want to fine tune the gemma 4 31B model but need computing no worrires](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753488) |  | 2026-10-28 | -3 | 0 |
| [Looking for a big-box teammate — Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753389) |  | 2026-10-28 | -3 | 0 |
| [Anyone Have Success Loading LoRAs onto Gemma E4B?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753388) |  | 2026-10-28 | 1 | 0 |
| [Gemma's Copying Bug: A One-Tensor Repair](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753277) |  | 2026-10-27 | 4 | 0 |
| [Compaction summary call ignores the submission's temperature, top_p and top_k](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753225) |  | 2026-10-27 | 1 | 0 |
| [Submission still running after 24+ hours, is this normal?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753084) |  | 2026-10-27 | 6 | 5 |
| [RUNNING FOR 21 hr . NOW WHAT IS HAPPENING ?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752875) |  | 2026-10-26 | 2 | 2 |
| [Why does nobody have a score of over 0.24?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752848) |  | 2026-10-26 | 12 | 8 |
| [Lora finetuning](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752797) |  | 2026-10-26 | 1 | 2 |
| [Interested in teaming up? Please read our public Gemma smoke-test Code first](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752693) |  | 2026-10-25 | -3 | 1 |
| [Local notebook evaluation imports the installed package instead of the snapshot for some repos](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752672) |  | 2026-10-25 | 1 | 0 |
| [Check your agent config locally before you submit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752671) |  | 2026-10-25 | 4 | 0 |
| [Rerunning "Notebook threw exception" notebooks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752513) |  | 2026-10-25 | 2 | 0 |
| [Practical lessons: keeping a Gemma 4 agent inside time and tool-call budgets (what we changed after a timeout)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752511) |  | 2026-10-25 | 3 | 1 |
| [Scorer sandbox/runtime parity and traceback request for unchanged 31B baseline](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752490) |  | 2026-10-25 | 1 | 0 |
| [Upvote if you have no success with LoRA so far, downvote otherwise](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752312) |  | 2026-10-24 | -4 | 2 |
| [The submission with directory entries fails](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752282) |  | 2026-10-24 | 3 | 0 |
| [LoRA adapters on smaller variants (12B / E4B / E2B): confirmed on the scorer’s vLLM 0.19.1?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752239) |  | 2026-10-24 | 1 | 0 |
| [Two Final Submissions: is the private score the better of the two?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752220) |  | 2026-10-24 | 1 | 1 |
| [E4B submission returned "Submission Scoring Error: incorrect format"](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752128) |  | 2026-10-23 | 1 | 4 |
| [Current scorer contract: charged time limit, compaction settings, and repository split](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752017) |  | 2026-10-23 | 4 | 2 |
| [Ay update on the search_similar_code tool ?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751986) |  | 2026-10-23 | 4 | 0 |
| [Our whole entry is public: configs, local runs, hidden scores (Apache-2.0)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751973) |  | 2026-10-23 | 2 | 3 |
| [[Open Benchmark Suite - 10.0 Usability] Trap-25 Bug Traps, 300 SWE Loop Pairs & W4A16 <\|think\|> Budget Sweep for Gemma 4 Agents](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751959) |  | 2026-10-23 | 4 | 0 |
| [training datasets for SWE agents](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751944) |  | 2026-10-23 | 2 | 0 |
| [Two consecutive "unhandled error" submissions with a prompt-only bundle that is byte-identical to a public 0.17–0.24 recipe — could a host share the traceback?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751872) |  | 2026-10-23 | 1 | 0 |
| [Difficult part in this competition is dealing with wheels, agree or not?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751760) |  | 2026-10-22 | 6 | 2 |
| [-p no:anyio and four other scorer conventions make about a quarter of real fixes unpassable](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751707) |  | 2026-10-22 | 1 | 2 |
| [How can we test the same Docker isolation used by the scorer](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751674) |  | 2026-10-22 | 1 | 1 |
| [SFT / distillation LoRAs on Gemma 4 31B: loss falls a lot, solve rate doesn’t move. What would you try next?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751596) |  | 2026-10-22 | 5 | 2 |
| [Request: let skill scripts reach the code-graph data](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751560) |  | 2026-10-22 | 1 | 0 |
| [Local eval in a scorer-like sandbox: gold patches pass on 127/129 public tasks (was 52)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751487) |  | 2026-10-21 | 18 | 4 |
| ["Notebook Threw Exception" on a non-LoRA submission that validates and compiles locally](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751339) |  | 2026-10-21 | 20 | 41 |
| [Request to hosts: inference kernels](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751311) |  | 2026-10-21 | 1 | 1 |
| [ServerStartupError: Inference server did not become healthy within 1200s.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751264) |  | 2026-10-21 | 3 | 3 |
| [🌟Bonus Prize: Small Model Development ($10,000)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751104) |  | 2026-10-20 | 39 | 8 |
| [31B vs 12B vs E4B with the same agent files: a local comparison](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750974) |  | 2026-10-20 | 19 | 2 |
| [Has anyone achieved reliable gains from LoRA trajectory SFT on Gemma 4 coding agents?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750961) |  | 2026-10-20 | 8 | 11 |
| [Day 1 of doing this competition on 4090](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750933) |  | 2026-10-20 | -2 | 0 |
| [Looking for 1–2 teammates — TPU eval engine that matches the scorer + LoRA pipeline (0.17)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750907) |  | 2026-10-20 | -12 | 5 |
| [Submission stuck in judging](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750905) |  | 2026-10-20 |  | 1 |
| [Submission with a skill scored 0.00 with no error](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750887) |  | 2026-10-20 | 3 | 1 |
| [Bug Report with 5 Issues](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750753) |  | 2026-10-19 | -1 | 2 |
| [Fine-tuning Gemma 4 31B on 1,500 agent trajectories: LoRA scaling, budgets, and why my adapter lost to the base model](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750713) |  | 2026-10-19 | 7 | 2 |
| [Submission 57367196: Notebook Threw Exception - request for failing stage](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750670) |  | 2026-10-19 |  | 0 |
| [Submission 57361964 got “Submission Scoring Error” — is it covered by the queue recovery?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750622) |  | 2026-10-19 |  | 0 |
| [If training Gemma4 31b, which checkpoint are people using: unquantized or the competition checkpoint?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750597) |  | 2026-10-19 | 3 | 2 |
| [OOD-45: 45 post-release tasks to check if your agent's local score carries over](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750573) |  | 2026-10-18 | 5 | 0 |
| [Different public scores from an identical submission ZIP - reproducibility question](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750521) |  | 2026-10-18 | 6 | 3 |
| [Scorer test environment: published image resolves 0/64 fastapi reference patches](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750509) |  | 2026-10-18 | 1 | 0 |
| [Architectural Questions for 0.22 - 0.24+ Single-Agent Configurations](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750496) |  | 2026-10-18 | 6 | 2 |
| [Notebook threw exception errors 😭😔](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750493) |  | 2026-10-18 | 1 | 0 |
| [budget warning from harness - can it be given for all tool responses?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750490) |  | 2026-10-18 | 1 | 1 |
| [Submission with a skill scored 0.00 with no error: do skills still work on the scorer?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750350) |  | 2026-10-17 | 2 | 4 |
| [Calibrating in a notebook? About a third of the fastapi tasks cannot pass there (missing test dependencies)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750345) |  | 2026-10-17 |  | 1 |
| [How to format the training data for SFT ?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750270) |  | 2026-10-17 | 1 | 3 |
| [[Observation] Pytest 8 Incompatibility with Legacy `httpbin` Fixture in `psf/requests` Tasks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750253) |  | 2026-10-17 | 1 | 0 |
| [Does patch verification include existing regression tests outside test_patch?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750175) |  | 2026-10-17 | 1 | 0 |
| [Notebook Timeout](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750169) |  | 2026-10-17 | 1 | 0 |
| [Distribution of best public score per team, teams that submitted in the last 7 days (n = 1,860)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749955) |  | 2026-10-16 | 1 | 1 |
| [Request: publish top-agent episode/replay datasets (as in Orbit Wars / Pokémon TCG)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749953) |  | 2026-10-16 | 1 | 1 |
| [Kaggle Gemma vs Openrouter Gemma](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749801) |  | 2026-10-16 | 3 | 1 |
| [Supported isolation backend for Kaggle notebook development](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749743) |  | 2026-10-15 | 1 | 1 |
| [Could the 12 h be one budget for the whole run, instead of a per-task cap?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749597) |  | 2026-10-15 | 3 | 4 |
| [Clarification on Using Claude/GPT-Generated Trajectories for Training](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749585) |  | 2026-10-15 | 1 | 1 |
| [LoRA adapter loads and is served, but has no effect on outputs (current wheelhouse, 4×L4) – repro inside](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749528) |  | 2026-10-15 | 2 | 1 |
| [It's been 3 days since i started i am still doing the pre prep.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749510) |  | 2026-10-15 | 1 | 1 |
| [Getting Started notebook fails: wheelhouse is cp312 but environment is Python 3.13 / torch 2.11](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749505) |  | 2026-10-15 | 2 | 1 |
| [Notebook threw exception error - LoRa](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749501) |  | 2026-10-15 | 1 | 0 |
| [Reference patches failing in the starter notebook — is this expected?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749439) |  | 2026-10-14 | 2 | 0 |
| [Notebook threw Exception with 12B model varient?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749259) |  | 2026-10-14 | 5 | 5 |
| [Does hosted ZIP scoring use our weekly GPU quota?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749224) |  | 2026-10-14 | 1 | 1 |
| [Hugginface LoRA Adapters or Datasets](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749205) |  | 2026-10-14 | 1 | 0 |
| [Constantly facing "Notebook threw Exception"](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749200) |  | 2026-10-14 | 2 | 4 |
| [Found, not fixed: 38% of default-prompt tasks never edit a source file; an edit deadline turns most into wrong edits](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749198) |  | 2026-10-14 | 3 | 0 |
| [Question about LoRA](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749191) |  | 2026-10-14 | 2 | 6 |
| [Again, my second submission is at 17hr.. no result..](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749139) |  | 2026-10-14 |  | 1 |
| [Question on the public Docker grading path: wheel selection for older base commits](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749114) |  | 2026-10-14 | 3 | 1 |
| [Can't submit for more than a day](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749090) |  | 2026-10-13 |  | 3 |
| [Looking for a team or team mates](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748999) |  | 2026-10-13 | 1 | 4 |
| [Problem statements with PR descriptions without issue detail](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748919) |  | 2026-10-13 | 1 | 1 |
| [[Fixed] Unable to download data.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748890) |  | 2026-10-13 | 1 | 3 |
| [How are the embeddings in embeddings/ generated?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748801) |  | 2026-10-13 | 4 | 2 |
| [How are you generating high-quality training data](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748756) |  | 2026-10-13 | 5 | 4 |
| [Follow-up on the 12 h limit: what counts, and are the four fields enforced as hard cuts?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748618) |  | 2026-10-12 | 1 | 2 |
| [Regarding the Compaction threshold](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748584) |  | 2026-10-12 | 3 | 1 |
| [Looking for a Team / Team Up? (Solo dev looking to join 2-3 member teams)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748572) |  | 2026-10-12 | -1 | 0 |
| [Contest standstill](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748500) |  | 2026-10-12 | 2 | 3 |
| [Some training tasks can't be solved from the task text alone](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748482) |  | 2026-10-12 | 4 | 2 |
| [Scoring runs now take 22–46 h with a 6-min agent cap. Does the 12 h limit include queue time?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748443) |  | 2026-10-12 | 3 | 6 |
| [A few scoring-setup questions, so we can test offline and lean less on the queue](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748428) |  | 2026-10-12 | 3 | 4 |
| [Local Environment Evaluation Issue](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748400) |  | 2026-10-11 | 1 | 0 |
| [Same 314 code-graph queries, four wheelhouse builds: results 82 → 11 → 270 → 270 (a CPU replay)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748323) |  | 2026-10-11 | 6 | 3 |
| [New Gemma 4 Models Available: 12B, E4B, and E2B](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287) |  | 2026-10-11 | 39 | 25 |
| [Submission "Scoring" for 2 days, haven't been able to submit anything else due to "pending submission"](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748266) |  | 2026-10-11 | -3 | 2 |
| [[10.0 Gold Resource] Gemma 4 TFD-Agentic Trajectories & SWE-bench Evaluation Suite](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748227) |  | 2026-10-11 | 3 | 0 |
| [Some settings and Scores](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748168) |  | 2026-10-10 | 5 | 0 |
| [Title: Submission pending for 37+ hours, is scoring backlogged?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748165) |  | 2026-10-10 |  | 1 |
| [The top of the leaderboard is dominated by those who trained LoRA's.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748051) |  | 2026-10-10 | 12 | 10 |
| [Submission stuck in Pending for 35+ hours, which blocks the next submission](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748044) |  | 2026-10-10 |  | 4 |
| [How often does the first grep hit find the file the fix touches? (all 129 public tasks)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747980) |  | 2026-10-10 | 2 | 0 |
| [Submission running for 2 days](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747961) |  | 2026-10-10 | 4 | 6 |
| [When the wheel will be stable and the reference patches of  the train data will be corrected ?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747928) |  | 2026-10-10 | 2 | 0 |
| [robust-edit: a drop-in skill that makes file edits reliable on Gemma 4 31B (and keeps edited tests out of your patch)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747923) |  | 2026-10-10 | 5 | 0 |
| [Suggestion: Temporarily Pause Gemma 4 for 24 Days to Address the L4x4 Shortage](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747915) |  | 2026-10-09 | 30 | 3 |
| [Wheelhouse v29/v30: include_thoughts: false no longer disables thinking (thinking_budget: 0 does)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747914) |  | 2026-10-09 | 1 | 4 |
| [Do we have to lose a day because of Kaggle problems?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747906) |  | 2026-10-09 | 1 | 0 |
| [Gemma 4 follow-up: Kaggle runtime calibration, command timeouts, and empty-prompt ablations](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747857) |  | 2026-10-09 | 10 | 0 |
| [Can the harness compact and retry on context-window overflow?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747791) |  | 2026-10-09 | 2 | 0 |
| [Titre : Request for evaluation logs and clarification of low submission score (0.05)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747763) |  | 2026-10-09 | -2 | 0 |
| [Submission Scoring Going on for 24+ hours](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747752) |  | 2026-10-09 | 3 | 0 |
| [Time questionTime problem😅](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747750) |  | 2026-10-09 | 1 | 0 |
| [Submission stuck in "Pending/Running" for 26+ hours, blocking new submissions (pending limit)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747740) |  | 2026-10-09 | 7 | 9 |
| [Submission stuck for over a day](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747732) |  | 2026-10-09 |  | 0 |
| [submission stuck since a day](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747718) |  | 2026-10-09 | 2 | 2 |
| [stuck submission](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747714) |  | 2026-10-09 | 1 | 1 |
| [Submission stuck in "Running" for 30+ hours, blocking new submissions (pending limit)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747708) |  | 2026-10-09 | 2 | 2 |
| [Questions on sandbox/competition setup](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747704) |  | 2026-10-09 | 1 | 0 |
| [Time, Budget, and Thinking: Gemma 4 Coding-Agent Experiments](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747696) |  | 2026-10-09 | 8 | 0 |
| [Submission 56947406 stuck in PENDING for 20+ hours and previous submissions throw kaggle error.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747641) |  | 2026-10-09 | 6 | 1 |
| [Submission PENDING for over 27 hours](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747635) |  | 2026-10-09 | 2 | 2 |
| [Update on "Kaggle Error" Submissions & Queue Delays](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747519) |  | 2026-10-08 | 44 | 69 |
| [HELP: Infra ERROR Kaggle](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747369) |  | 2026-10-08 | 2 | 4 |
| [fastapi tasks can't pass even with the gold patch](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747248) |  | 2026-10-08 | 15 | 9 |
| [Request: let submissions set the compaction summary prompt (ADK already supports it)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747186) |  | 2026-10-08 | 5 | 0 |
| [Stronger models barely beat Gemma 4 31B in this harness — teacher comparison on 124 public tasks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747168) |  | 2026-10-08 | 39 | 3 |
| [local agent](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747118) |  | 2026-10-08 |  | 0 |
| [Kaggle Error — submission ID 56913370](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747101) |  | 2026-10-08 |  | 5 |
| [Failed submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747066) |  | 2026-10-08 |  | 1 |
| [How are URL-pointer-only tasks (e.g. rich_3471) meant to be solved in the air-gapped sandbox?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746944) |  | 2026-10-07 | 6 | 1 |
| [ERROR OR STILL SCORING ?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746658) |  | 2026-10-07 | 3 | 4 |
| [Max 1 Submission/day is too low](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746541) |  | 2026-10-07 | 10 | 6 |
| [How are you guys dealing with infinite agentic loops?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746523) |  | 2026-10-07 |  | 3 |
| [lora adapter oom in vllm warmup with scorer settings?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746503) |  | 2026-10-07 | 1 | 0 |
| [How far did you get with prompts and config alone, before fine-tuning?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746502) |  | 2026-10-07 |  | 1 |
| [submission is running for 15h. is this due to evaluation ?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746480) |  | 2026-10-07 | 21 | 35 |
| [What timeout per task does not give the notebook timeout issue? 8 min, 6min or 5 min](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746469) |  | 2026-10-07 |  | 1 |
| [Possible server hang in vLLM 0.19.1’s Gemma 4 tool parser](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746336) |  | 2026-10-06 | 1 | 1 |
| [Solutions to the tasks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746252) |  | 2026-10-06 |  | 2 |
| [Can we send released task data to DeepSeek's API for training? (Rule 2.4(b))](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746251) |  | 2026-10-06 |  | 1 |
| [Gemma 4 agent experiments: sampling, thinking, time limits, and tool ablations](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250) |  | 2026-10-06 | 49 | 8 |
| [Can I Omit Unused Tools from `agent.yaml`?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746235) |  | 2026-10-06 |  | 1 |
| [notebook exception](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746220) |  | 2026-10-06 | -1 | 0 |
| [Max sampling/eval configs folks have been able to use](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746219) |  | 2026-10-06 |  | 1 |
| [Clarification on wheelhouse v28 dependency conflicts](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746212) |  | 2026-10-06 |  | 0 |
| [Waiting 12 hours just for notebook timeout -> maybe they should show a bit more logs? Also 60 or 120 Tasks?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746169) |  | 2026-10-06 | 3 | 6 |
| [Allowed training data for LoRA adapters: trajectories from other open models?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746046) |  | 2026-10-05 |  | 1 |
| [60 tasks or 120 tasks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746008) |  | 2026-10-05 | 2 | 4 |
| [Note on Code Graphs for Async Functions](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745998) |  | 2026-10-05 | 8 | 0 |
| [Can the agent sandbox run the repository's own tests?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745980) |  | 2026-10-05 | -3 | 0 |
| [Context overflow can discard an already-correct patch](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745977) |  | 2026-10-05 | -4 | 0 |
| [Is anything kept between tasks in the scorer's sandbox, and may a submission rely on it?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745975) |  | 2026-10-05 | -1 | 1 |
| [Clarification request: external LLMs as training-data teachers](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745961) |  | 2026-10-05 |  | 1 |
| [Submissions stuck in queue for a long time](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745942) |  | 2026-10-05 | 2 | 2 |
| [LoRA Adapters](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745904) |  | 2026-10-05 | -1 | 2 |
| [Local evaluation failure report: Gemma 4 baseline](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745882) |  | 2026-10-05 | 2 | 2 |
| [The first task in the list (fastapi_15661) seems unsolvable from the prompt alone: hidden tests import names that appear nowhere in the task](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745855) |  | 2026-10-04 | 9 | 2 |
| [inline_snapshot wheel missing for notebook environment but required by tasks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745850) |  | 2026-10-04 |  | 1 |
| [CuriosIT: Autonomous Bare-Metal Diagnostics with Gemma 4 on Android (100% Offline & Air-Gapped)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745818) |  | 2026-10-04 |  | 0 |
| [Aggregated questions from what has generally been asked on the forum : HOSTS ANSWER PLEASE](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745805) |  | 2026-10-04 | 2 | 2 |
| [Validating locally: how representative are the public tasks, and can we see per-task outcomes?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745800) |  | 2026-10-04 | 1 | 0 |
| [Expected domain shift between the provided repositories and hidden evaluation](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745796) |  | 2026-10-04 | 6 | 0 |
| [Expose ADK `exit_loop` as an allowed tool for LoopAgent submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745792) |  | 2026-10-04 | 2 | 0 |
| [Repeated “Kaggle Error” on agent submissions — where can I find evaluation diagnostics?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745780) |  | 2026-10-04 | 1 | 0 |
| [Missing FastAPI test dependencies in the evaluation sandbox](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745775) |  | 2026-10-04 | 8 | 6 |
| [The baseline agent repeats the same command up to 69 times (local eval, 10 tasks)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745774) |  | 2026-10-04 | 4 | 2 |
| [Six immediate "Kaggle Error" submissions in Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745766) |  | 2026-10-04 | 1 | 3 |
| [[Resource & Benchmark] 50 Multi-Turn Gemma 4 SWE-bench Trajectories + Closed-Loop TFD-Agent Framework](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745748) |  | 2026-10-04 | 1 | 0 |
| [Notes on the graph tools from auditing all 127 graphs](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745731) |  | 2026-10-04 |  | 0 |
| [vLLM Startup Fails with Python 3.13 Binary Incompatibility](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745699) |  | 2026-10-03 | 4 | 3 |
| [Hidden filename requirement in `fastapi_15661` (“Automate release preparation”)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745695) |  | 2026-10-03 |  | 0 |
| [[Multi-Agent SWE Architecture] Separating Bug Investigation from Surgical Patching with Gemma 4](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745691) |  | 2026-10-03 |  | 1 |
| [One of my test notebooks with GPU queued for 3+ hours.... is there really so much demand?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745625) |  | 2026-10-03 | 3 | 4 |
| [fastapi_15661 validation stops at ImportError during test collection](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745601) |  | 2026-10-03 |  | 0 |
| [Can TPU be used?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745575) |  | 2026-10-03 |  | 0 |
| [Googel Gemma and ARC AGI 2 have same problem of queue](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745543) |  | 2026-10-03 |  | 0 |
| [Has anyone confirmed a LoRA adapter actually taking effect in a scored run?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745364) |  | 2026-10-03 |  | 1 |
| [Why official starter notebook fails in second with no specific error msg](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745320) |  | 2026-10-03 | 1 | 2 |
| [Discussion : Are you guys seeing gains with distillation? What's your setup?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745274) |  | 2026-10-02 |  | 1 |
| [Question: training an adapter on Colab with the Kaggle-hosted checkpoint](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745269) |  | 2026-10-02 |  | 0 |
| [Supported authorization, skill-startup and patch-recovery hooks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745267) |  | 2026-10-02 |  | 0 |
| [Missing python-multipart dependency in the FastAPI task environment](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745249) |  | 2026-10-02 |  | 0 |
| [Task prompt: "Workspace Layout" omits the source package in 115/129 tasks, and "Code Intelligence Tools" tells the model to search by keyword (which always returns 0 results)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745220) |  | 2026-10-02 |  | 0 |
| [Adapters / LoRA](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745154) |  | 2026-10-02 |  | 0 |
| [Failed patches and retry behavior](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745151) |  | 2026-10-02 |  | 0 |
| [gemma4-swe-kit: open-source local evaluation tools that behave like the scorer's vLLM](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745143) |  | 2026-10-02 | 2 | 1 |
| [vLLM's Gemma 4 tool-argument parser can loop forever on some malformed array arguments](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745138) |  | 2026-10-02 |  | 2 |
| [include_thoughts currently disables reasoning instead of only hiding it [adk_submission 0.2.12]](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745059) |  | 2026-10-02 | 4 | 2 |
| [undeclared tool ends the task and discards the patch](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745028) |  | 2026-10-01 | 3 | 4 |
| [[Paper Track] Making a Legacy PHP Monolith Verifiable for a Gemma 4 Bug-Fixing Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745027) |  | 2026-10-01 | 1 | 0 |
| [old_string issue](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745003) |  | 2026-10-01 |  | 1 |
| [gpu outage causing submission failure](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744965) |  | 2026-10-01 | 2 | 0 |
| [Hidden test set](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744951) |  | 2026-10-01 | 1 | 2 |
| [Public code sharing via a Notebook or Dataset linked from a paper-track Writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744941) |  | 2026-10-01 |  | 0 |
| [Test on a Small Public Sample and Share Full Logs](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744924) |  | 2026-10-01 | 2 | 3 |
| [Does patch validation import the edited src/ package for Requests tasks?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744889) |  | 2026-10-01 |  | 0 |
| [Same submission failed twice with "Notebook Threw Exception" within minutes (Sep 30 and Oct 1), no adapters](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744861) |  | 2026-10-01 | 2 | 1 |
| [Updating the Gemma 4 template to have July 15th fixes](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744844) |  | 2026-10-01 | 5 | 5 |
| [Test-file reset before test_patch is a no-op (git checkout aborts on missing pathspecs)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744825) |  | 2026-10-01 | 2 | 1 |
| [Submission 56722466 (2026-10-01 00:00 UTC) also ended with "Notebook Threw Exception" and no score.](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744813) |  | 2026-10-01 | 3 | 1 |
| [Submission errors after the Sep 30 wheelhouse update](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744807) |  | 2026-10-01 | 21 | 22 |
| [Submission 56740049: Notebook Threw Exception, no score, prompt-text-only change](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744805) |  | 2026-10-01 | 9 | 0 |
| [Submission 56739788: Notebook Threw Exception after successful official-harness smoke](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744802) |  | 2026-10-01 | 4 | 0 |
| [Submission ended with "Notebook Threw Exception": could you check what raised?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744800) |  | 2026-10-01 | 5 | 6 |
| [Several harness issues make results hard to trust: request for fixes and a status update](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744794) |  | 2026-10-01 | 3 | 2 |
| [Compaction can't trigger at token_threshold 32,768, and overflow then discards the patch (follow-up to #743456)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744692) |  | 2026-09-30 | 3 | 5 |
| ["'>' not supported between instances of 'int' and 'str'". Is this same for everyone?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744678) |  | 2026-09-30 | 2 | 3 |
| [How are you running local evaluations?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744611) |  | 2026-09-30 | 3 | 1 |
| [is the harness compatible with TPU build ?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744589) |  | 2026-09-30 | 1 | 0 |
| [ONLY ONE search_similar_code call can blow your context up](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744577) |  | 2026-09-30 | 1 | 2 |
| [thinking_budget and seed are missing from HTTP requests in my wheelhouse test](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744566) |  | 2026-09-30 | 1 | 2 |
| [FastApi tasks fail even with the gold patch, typing_inspection seems to be missing](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744370) |  | 2026-09-29 | 5 | 2 |
| [Official images per task?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744355) |  | 2026-09-29 | 2 | 0 |
| [Thinking mode drops the model's thoughts between tool calls (vLLM ignores `reasoning_content`). Will the scoring environment be patched?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744354) |  | 2026-09-29 | 14 | 6 |
| [With LoRA enabled, the 4xL4 KV cache shrinks to ~7.6k tokens; requests longer than that hang](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744331) |  | 2026-09-29 | 5 | 4 |
| [How well do your CV and LB correlate?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744319) |  | 2026-09-29 | 12 | 4 |
| [Tool results reach the model double-JSON-encoded: a line of code with quotes turns into a wall of backslashes](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744272) |  | 2026-09-29 | 11 | 6 |
| [Reference patches fail for most FastAPI tasks in the public sandbox: are hidden tasks filtered?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744259) |  | 2026-09-29 | 2 | 2 |
| [Does one scoring run cover both hidden partitions (~240 tasks) in the 12-hour window?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744258) |  | 2026-09-29 |  | 1 |
| [Request to Organizers to provide GPU access to fine-tune model](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744256) |  | 2026-09-29 | 2 | 2 |
| [Get an error trying to submit a zip](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744153) |  | 2026-09-28 | 3 | 1 |
| [We can submit skills correct ?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744133) |  | 2026-09-28 |  | 3 |
| [Does the time between submitting and the scoring include queue time?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744099) |  | 2026-09-28 | 1 | 0 |
| [Possible mismatch between published task base commits and snapshots](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744078) |  | 2026-09-28 |  | 0 |
| [Can the scoring server load Gemma 4 LoRA adapters?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744070) |  | 2026-09-28 | 1 | 1 |
| [L4 ×4 session queued for 13 hours—still hasn’t started](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744054) |  | 2026-09-28 | 5 | 8 |
| [Embeddings for search_similar_code appear near-collapsed](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744040) |  | 2026-09-28 | 2 | 1 |
| [swegemma 0.2.7: unpacked-wheel cache ignores the wheel set, so added wheels have no effect locally](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744029) |  | 2026-09-28 |  | 0 |
| [Is this a python only competition for bug fixes and feature requests?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744020) |  | 2026-09-28 | 1 | 2 |
| [Gold patches fail offline for most FastAPI and requests tasks (missing test dependencies in the grading environment?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743973) |  | 2026-09-28 | 7 | 3 |
| [Clarifications on 12h overrun, ParallelAgent concurrency, LoRA loading, and self-generated training data](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743964) |  | 2026-09-28 | 1 | 3 |
| [Onboarding notebook: what the 129 public fixes look like (+ a Kaggle survival kit)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743957) |  | 2026-09-28 | 4 | 0 |
| [L4 x4 sessions stuck in "Queued" for 8+ hours](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743901) |  | 2026-09-27 | 6 | 1 |
| [Task Verification Question](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743817) |  | 2026-09-27 | 1 | 1 |
| [Which google-adk versions and YAML features does the official evaluator support?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743800) |  | 2026-09-27 | 1 | 2 |
| [Query regarding scorer config](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743752) |  | 2026-09-26 | 1 | 0 |
| [Needs clarifications on Agent Architecture + Graph/Embeddings](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743751) |  | 2026-09-26 | 1 | 0 |
| [You can run Gemma 4 31B QAT locally with llama.cpp](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743743) |  | 2026-09-26 |  | 0 |
| [computing resources](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743715) |  | 2026-09-26 |  | 4 |
| [Clima e vida cotidiana](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743687) |  | 2026-09-26 | -5 | 0 |
| [Rerunning Failed Submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743683) |  | 2026-09-26 | 22 | 93 |
| [How much of the submission runtime is excluded as patch validation?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743663) |  | 2026-09-26 | 2 | 2 |
| [Anyone else getting "Notebook Exceeded Allowed Compute" ~2 hours into evaluation?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743661) |  | 2026-09-26 | 3 | 2 |
| [Getting gpu l4*4 queued and system errror](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743600) |  | 2026-09-26 | 11 | 4 |
| [How to package and resolve custom Python tools in submission.zip given adk-submission's closed ToolRegistry?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743573) |  | 2026-09-26 | 1 | 3 |
| [Local eval with docker sandbox, Error Module not found](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743566) |  | 2026-09-26 | 1 | 0 |
| [Local Models (E4B/E2B) possible? Separate LB likely?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743531) |  | 2026-09-26 | 6 | 5 |
| [LoRA adapters are silently wiped in the patched vLLM 0.19.1 (Gemma4 decoder layers registered twice)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743508) |  | 2026-09-26 | 5 | 5 |
| [The public leaderboard has exactly 58 tasks](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743506) |  | 2026-09-26 | 22 | 0 |
| [First scored run on the board 🎉](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743457) |  | 2026-09-26 |  | 1 |
| [Does events compaction ever trigger before the context limit?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743456) |  | 2026-09-26 | 1 | 0 |
| [Rules: Only LORA allowed?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743383) |  | 2026-09-25 | 1 | 2 |
| [Budgeting the 12-hour run](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743365) |  | 2026-09-25 |  | 0 |
| [Not able to download data](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743353) |  | 2026-09-25 | 1 | 3 |
| [The $65k prize is cheaper than the GPUs you need to win it...](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743316) |  | 2026-09-25 |  | 5 |
| [VRAM to run Gemma locally](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743308) |  | 2026-09-25 | 1 | 2 |
| [Prize payout eligibility for participants residing in Russia](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743297) |  | 2026-09-25 | 1 | 1 |
| [Past Competition Reference ? (Anyone)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743275) |  | 2026-09-25 | 4 | 3 |
| [Title: 13-year-old participant eligibility with parental consent](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743263) |  | 2026-09-25 |  | 1 |
| [Accessibility request: direct email contact with competition organizers — Support #261909](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743241) |  | 2026-09-25 |  | 0 |
| [Official sample_submission scores FAILED — are submitted adapters meant to be registered as named LoRA modules?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743213) |  | 2026-09-25 | 4 | 12 |
| [Suggestions on infra for post training, SFT, and RL?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743186) |  | 2026-09-25 | 4 | 2 |
| [What happens when a submission reaches the 12-hour limit?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743162) |  | 2026-09-25 |  | 2 |
| [What Results Did You Get with Representative Submissions?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743140) |  | 2026-09-25 | 13 | 6 |
| [GPU Access](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743106) |  | 2026-09-24 |  | 2 |
| [Scoring-run questions: task concurrency, eval_config keys, and the 12 h limit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743063) |  | 2026-09-24 | 7 | 7 |
| [Gemma4 allowed variant](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743056) |  | 2026-09-24 |  | 2 |
| [Welcome to the Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743007) |  | 2026-09-24 | 12 | 9 |
| [Two data issues: half the graph/embedding files download empty, and the graphs contain no async functions](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742911) |  | 2026-09-24 | 11 | 4 |
| [Is the swegemma harness available for local evaluation?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742882) |  | 2026-09-23 | 16 | 6 |
| [How to get started + Competition's Official Discord](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742815) |  | 2026-09-23 | 8 | 2 |
| [Clarification on distillation from external LLMs](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742807) |  | 2026-09-23 | 50 | 12 |
