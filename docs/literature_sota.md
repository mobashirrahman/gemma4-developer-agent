# Literature review: SOTA techniques for our setting (as of 20 Oct 2026)

Scope: Gemma 4 31B QAT agent, ADK tools, FastAPI/Rich/Requests/HTTPX issues, ~5 min/task, zero money, 4xL4 ~15 h/week.
Method: arXiv abstracts read via the arXiv MCP tools on 20 Oct 2026. **Every number below comes from the abstract I read; "n/r" = not reported in the abstract.** Mechanisms marked (mem) are from memory and not re-verified here. Not reviewed: Moatless Tools and the Together "DeepSWE" RL agent (no paper read; the arXiv hit titled "DeepSWE" is an unrelated benchmark). Several 2026 papers are single-author or recent and not independently replicated: treat as hypotheses.

Gains are on SWE-bench variants with different models and budgets; they are **not** transferable as absolute numbers to our 60-task hidden set. Our own noise floor (one task = 0.017) dominates small effects.

## 1. Scaffolds

| Technique | Mechanism | Reported gain / model | arXiv | Fit for us |
|---|---|---|---|---|
| SWE-agent ACI | Purpose-built agent-computer interface for create/edit, navigate, run; interface design matters | 12.5% pass@1 SWE-bench (older GPT-4-class); abstract does not name edit guard (mem: lint-on-edit rejects bad edits) | 2405.15793 | Already our basis. Lesson: harden the edit tool, not the prompt. Cost 0, no adapter, low risk |
| Agentless | Fixed 3 phases: localize (file, then element, then line), repair, patch validation; no LLM-chosen actions | 32.00% SWE-bench Lite at $0.70 | 2407.01489 | Strong fit for localization/edit decoupling: do localization outside the agent loop (our shortlist arm B is this). Low risk |
| AutoCodeRover | AST-aware class/method code search plus spectrum-based fault localization when tests exist | 19% SWE-bench Lite, $0.43 avg | 2404.05427 | Search API over classes/methods ~ our `get_code_subgraph`. SBFL needs failing test; only usable if a repro test exists. Medium |
| OpenHands | Open agent platform (code, shell, browser), multi-agent coordination | n/r (platform paper) | 2407.16741 | Reference scaffold; its trajectories are SFT data (see s4). No direct change |
| SWE-Search (MCTS, Moatless-based) | MCTS with LLM value + discriminator agents | 23% relative gain across 5 models | 2410.20285 | Needs many rollouts per task; exceeds 5 min budget. Reject for inference |
| CodeMonkeys | Many parallel trajectories each writing a test + edit; vote with model tests then a selection trajectory; LLM reads every file for context | 57.4% SWE-bench Verified at ~$2300 | 2501.14723 | Idea transfers (generate test with edit); the scale does not. Selection-by-own-tests is the cheap part |
| SWE-Fixer | BM25 + small model coarse-to-fine file retrieval, then edit model; only 2 model calls | 22.0% Lite / 30.2% Verified (24.7 / 32.8 with P2P filter) | 2501.05040 | Validates BM25 + rerank design; the "P2P filtering" of candidate patches is cheap and worth trying |
| SWE-Protege | Small model learns when to ask a strong expert; anti-looping RL | Qwen2.5-Coder-7B 42.4% Verified | 2602.22124 | Expert access is unavailable to us. The "action looping" diagnosis matches our 7-reject streaks; implement a loop breaker in tool code |

## 2. Localization

| Technique | Mechanism | Reported gain / model | arXiv | Fit |
|---|---|---|---|---|
| LocAgent | Heterogeneous graph (files/classes/funcs; imports/calls/inherits); agent multi-hop search | Fine-tuned Qwen2.5-Coder-32B: up to 92.7% file-level accuracy; +12% Pass@10 resolution | 2503.09089 | Our own graph-enrichment experiments **hurt** (lexical list better). LocAgent's gain comes from agentic multi-hop use plus fine-tuning, not static expansion. Adapter needed for the tuned version. Medium-high effort, uncertain |
| CoSIL | Two-phase search (module call graph then function call graph), pruner, short-context reflection to repair formatting | Top-1 43.3% Lite / 44.6% Verified with Qwen2.5-Coder-32B; +2.98 to 30.5% resolve inside Agentless | 2503.22424 | Training-free, no index: fits. The short-context reflection to fix malformed output matches our malformed-call failure. Medium |
| OrcaLoca | Priority-scheduled actions, relevance scoring, distance-aware context pruning | 65.33% function match Lite; +6.33 pp resolve | 2502.00350 | Heavy multi-call loop; budget-limited. Take only context pruning ideas |
| Small localizer agents (ColGREP) | Sub-2B models + late-interaction semantic search tool; SFT on teacher trajectories then RL | Base-model improvements; -44.1% latency on CPU, -29.1% tokens; absolute numbers n/r | 2610.05099 | Directly relevant: semantic search over files could beat our lexical 72.7% top-5. Local 2060 can host an embedding model. Verify license/availability of late-interaction retriever before committing |
| Loc2Repair | Evaluation framework isolating file-level localization impact | n/r | 2606.30963 | Supports our finding that localization is the binding constraint; reuse as methodology only |

Gap vs us: SWE-bench probe showed 77.2% top-5 full-text; coverage of all gold files in top-10 only 71.1%. None of the above reports an easy training-free lift over BM25 for small repos, except semantic/late-interaction retrieval (unverified for our repos).

## 3. Edit formats, tool design, test-time scaling

| Technique | Mechanism | Reported gain / model | arXiv | Fit |
|---|---|---|---|---|
| Structure-aware diffs (BlockDiff/FuncDiff, AdaEdit) | Replace fragile offset/hunk diffs with block- or function-level rewrites; model picks diff vs full code | Matches full-code accuracy, -30% latency/cost on long files | 2604.27296 | Supports our `write_file`-for-small-files and function-level replace tool. Implement `replace_function(name, new_source)` via AST. Zero training. Low risk |
| Diff-XYZ | Benchmark of apply / anti-apply / diff generation | n/r | 2510.12487 | Use as hint that diff format choice is model-dependent; test formats on E2B locally |
| FRESH (failure-aware memory) | Retrieve structured past failures/repairs for frozen small models | Improves success on tau-Bench/AppWorld (numbers n/r) | 2609.28003 | Cheap analog: tool returns the exact corrected call template on a rejection. No adapter |
| Reproduction tests (e-Otter++) | Generate issue-reproducing tests using execution feedback | 63% fail-to-pass on TDD-Bench Verified | 2508.06365 | One-shot repro script gives agent a stop criterion. Moderate; Kaggle runtime cost per call |
| SWE-Doctor | Multi-faceted repro tests give runtime diagnosis to guide patch generation; finds single fail-to-pass test often misleads (partial patches) | 75.7% Verified / 59.4% Pro avg over 5 backends (strong models) | 2607.00990 | Warning: a single repro test can mislead. Use as verifier signal only, not target. Strong models; unproven for 31B |
| SWE-Gym verifier | Verifier trained on trajectories for best-of-n | 32.0% Verified / 26.0% Lite with fine-tuned agent + verifier | 2412.21139 | Best-of-n impossible in 5 min/task. Reject for inference |
| R2E-Gym hybrid verifiers | Execution-based + execution-free verifiers are complementary; each saturates ~42-43% | 51% Verified combined (best-of-n) | 2504.07164 | Same: needs n samples. Reject for inference; reuse for data filtering |
| SWE-RM | MoE (30B/3B active) execution-free reward model | Qwen3-Coder-Flash 51.6 to 62.0% via TTS | 2512.21919 | Needs n rollouts; reject for inference. Possible trajectory scorer offline |
| Trajectory summaries / RTV, PDR | Summarize rollouts, tournament vote, condition new rollouts on summaries | Claude-4.5-Opus 70.9 to 77.6% (mini-SWE-agent) | 2604.16529 | Frontier-model result; 5 min budget allows ~1 rollout. Reject |
| SWE-Replay | Branch from archived trajectories' key steps instead of resampling | -17.4% cost, up to +3.8% | 2601.22129 | Needs multi-sample; useful only for our offline rollout generation (cheaper data). Low priority |
| EET early termination | Experience-guided termination in patch generation/selection | -19% to -55% cost, <=0.2% resolve loss, 3 agents | 2601.05777 | Fits our wall-clock bound: stop on repeated no-progress. Rule-based version (loop detector) is free |

## 4. Small-model training

| Technique | Mechanism | Reported gain / model | arXiv | Fit |
|---|---|---|---|---|
| SWE-Gym | 2,438 executable Python tasks; SFT on sampled trajectories | Up to +19 abs pp on Verified/Lite | 2412.21139 | Data/repos mostly not ours; 12 repos. Source of extra trajectories |
| SWE-smith / SWE-agent-LM | Synthesize 100s-1000s of bug-injected tasks per repo; 50k tasks / 128 repos; train on trajectories | SWE-agent-LM-32B 40.2% Verified | 2504.21798 | Already our teacher source. Key idea we can reuse: run SWE-smith's pipeline on **FastAPI/Rich/Requests/HTTPX themselves** for in-repo tasks (CPU validation locally) |
| SWE-RL | RL with similarity-to-gold-patch reward on PR data | Llama3-SWE-RL-70B 41.0% Verified | 2502.18449 | 70B RL: out of budget. Skip |
| R2E-Gym (SYNGEN) | Back-translate commits into tasks with generated tests/issues | 34.4% Verified, 32B | 2504.07164 | Back-translation lets us mine more training tasks without human issues. Medium |
| Skywork-SWE | 10,169 tasks; 8,000+ validated trajectories; log-linear-looking scaling | 38.0% Verified (32B, no verifier), 47.0% with TTS | 2506.19290 | Evidence more validated trajectories keep helping; our ~100 own successes is tiny. Mix in external ones |
| SWE-Dev | Synthesized tests plus scaled trajectories | 23.4% (7B), 36.6% (32B) Verified | 2506.07636 | 7B result shows small models can be lifted by SFT; supports adapter plan |
| Kimi-Dev | Agentless-style training (localize/edit/self-reflect) as skill prior, then 5k trajectories SFT | 60.4% Verified (workflow); 48.6% as agent | 2509.23045 | Suggests training single-turn localization/edit skills is data-efficient; heavy (mid-scale) training. Borrow data recipe idea only |
| daVinci-Dev | Agent-native mid-training | 56.1% (32B) / 58.5% (72B) | 2601.18418 | 73.1B mid-training tokens: impossible. Skip |
| Rejection FT + step masking (SRFT) | Keep unresolved trajectories; mask loss on critic-flagged bad steps | RFT +2.4% vs SRFT +3.7%, to 32.2% Verified | 2605.10674 | Matches our plan to mask rejected turns; also lets us use failed runs. Needs critic: can be rule-based (rejected tool call = bad step). Low cost |
| Trajectory quality scoring (TQS) | Structural score (focus, intent-action alignment, policy dynamics), no LLM judge | Top-ranked subsets beat random/bottom on Verified (numbers n/r) | 2610.13152 | Rule-based, linear time; apply to SWE-smith/OpenHands mix. Single paper, unreplicated |
| LoRA trajectory curation study | 7B LoRA; error-retry rate is dominant quality sub-dimension; quality matters more at 2,000 than at 500-1,000 trajectories | CE loss only (no resolve rate; 7B near zero) | 2607.17205 | Filter by retry/rejection rate. Warns that at ~200 trajectories quality filtering is not detectably better than random |
| On-policy Expert Corrections | Start rollout with student, switch to expert midway (DAgger-style); rejection-sample by reward | +14% rel (7B), +13% rel (32B) over imitation | 2512.14895 | Supports on-policy data weighting (our 60% own). Expert switching needs a stronger model: not available |
| SFT vs RL for tool calling | LoRA SFT vs GRPO across 0.6B-32B | LoRA SFT best in 15/18 in-distribution settings; LoRA beats full FT; dataset mixing transfers well | 2609.17848 | Strong support: LoRA SFT with a data mix, no RL. Not SWE-specific |

## 5. LoRA for agentic tool use (Gemma 4 31B)

No paper found that evaluates LoRA on Gemma 4 SWE agents. Closest evidence: 2609.17848 (LoRA preserves pretrained agentic behaviour better than full FT), 2607.17205 (LoRA on 7B, proxy metric only), 2602.22124 and 2506.07636 (small-model SFT lifts). Risks specific to us: serving gate unproven; fine-tuning on thin data can break the model's native tool-call format; chat-template nesting (tool responses inside model turn) already identified in our SFT notes.

## 6. Cross-cutting takeaways

1. Everything with large reported gains uses best-of-n, verifiers, or 32B+ SFT on thousands of trajectories. Under 5 min/task, 1 rollout, the viable levers are: harden tools, route localization outside the loop, loop/early-stop rules, and small LoRA SFT.
2. Static graph expansion did not help us; published localization gains come from agentic use or learned retrievers.
3. Single repro tests can mislead (2607.00990); use only as cheap sanity signal, not as the objective.
4. Prompt rewrites: none of the reviewed papers claim prompt rewrites as a main gain; interface/tool design (2405.15793) and format (2604.27296) are the documented levers. Consistent with our 3 failed rewrites.

## 7. Ranked TODOs (mapped to plan phases)

| # | TODO | Phase | Effort | Expected impact | Needs adapter |
|---|---|---|---|---|---|
| 1 | Edit-tool hardening: server-side guard that auto-fills/repairs `edit_file` (missing `old_string` returns the exact template; unique-anchor check; after 2 rejects auto-switch to function-level replace or full-file write). Basis: 2405.15793, 2604.27296, 2609.28003 | P1 arm C/E | 1-2 d | +1-2 tasks; removes top failure mode | No |
| 2 | Loop/stall breaker: detect repeated rejected or identical calls and force a different action; edit-by-N deadline tied to wall-clock (2602.22124, 2601.05777) | P1 arm D | 1 d | +0.5-1 task, less timeout waste | No |
| 3 | Ship shortlist (Agentless-style localization outside the loop) as setup sub-agent; keep top-5 plus coverage fallback (2407.01489, 2501.05040) | P1 arm B | built; 0.5 d | +2-3 tasks (plan estimate) | No |
| 4 | Semantic/late-interaction retriever prototype vs lexical on the 128-task dev set and SWE-bench probe; local 2060/CPU (2610.05099) | P0/P1 | 2-3 d | Raise top-5 from 72.7%; unknown, maybe +3-5pp | No |
| 5 | Serving check of rank-8 adapter on the official route (gate for all below) | P0 | 0.5 d + 1 GPU-h | Go/no-go | n/a |
| 6 | Run SWE-smith / R2E-style task synthesis on the four target repos (bug injection, back-translation), CPU-validated locally, to get in-repo training tasks (2504.21798, 2504.07164) | P0/P2 data | 3-4 d | Enables items 7-8; in-distribution data | No |
| 7 | Trajectory filter and loss mask: drop rejected turns (SRFT-style, rule-based), score by retry rate and structure (TQS); keep failed runs' good steps (2605.10674, 2610.13152, 2607.17205) | P2 | 2 d | Makes small data usable; +reliability | Yes |
| 8 | LoRA SFT, rank 16, data mix ~60% own / 40% external, on-policy weighting (2609.17848, 2512.14895, 2506.19290) | P2 | 8 GPU-h per run | Tool-call rejection rate down; resolve gain uncertain | Yes |
| 9 | Cheap repro-script step: agent writes one failing script, uses as stop/sanity check only, not as sole target (2508.06365, 2607.00990) | P1 | 2 d + screen | +0-2 tasks; risk of misleading | No |
| 10 | CoSIL-style short-context reflection: re-ask in a fresh short context to repair malformed or empty tool calls (2503.22424) | P1 | 1 d | Reduces malformed calls | No |
| 11 | Rule-based trajectory scorer to select among the agent's own two rollouts when time allows (execution-free signal: patch size, files touched vs shortlist, tests run). Weak evidence; only if budget slack | P3 | 2 d | Small | No |
| 12 | Paper track: report negative results (graph expansion, PRF, prompt rewrites) as a controlled study, plus the rule-based SRFT variant | Paper (12 Nov) | 3 d | Writeup value | n/a |

Not recommended: MCTS (2410.20285), best-of-n with verifiers/reward models (2412.21139, 2504.07164, 2512.21919, 2604.16529), SWE-RL, mid-training (2601.18418): all exceed the 5 min and zero-money budget.
