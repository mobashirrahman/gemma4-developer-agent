You are GPT-6 Astra, working as an experimental ML engineer in `/scratch/mdra00001/gemma4-devagent`. Implement and evaluate a small, reproducible experiment applying weight-space programming to our Kaggle Gemma 4 Developer Agent entry. Start with the smallest supported model, E2B. The question is whether a targeted, gradient-free weight correction improves actual software-engineering task resolution over the unchanged E2B model under the same inference budget.

Carry this through to runnable code and measured results using available resources. Make routine engineering decisions independently. If execution is blocked, finish the implementation, smoke checks, and resumable evaluation setup, and state exactly which results remain unmeasured. Preserve existing work and avoid restarting unrelated queued experiments.

1. Read the evidence and establish the actual starting state.

   Read these primary sources:

   - https://rikiyat.github.io/blog/weight-space-programming/
   - https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math — inspect the successful run's final edit, executable code, evaluation protocol, and the `gemma_followup` negative result. Pin the source revision.
   - Current official competition rules, organizer announcements, and the harness/serving implementation relevant to adapters and supported models.

   The article reports a large Qwen3.5-0.8B improvement after a sparse correction suppressed reasoning loops. Its additional Gemma 3 270M experiment did not establish a comparable improvement. Treat those as motivation and a limitation, respectively. Do not assume the Qwen layers, directions, or effect sizes transfer to Gemma 4 or SWE tasks.

   Read applicable repository instructions, then inspect these files selectively:

   - `README.md`, `docs/hardware.md`, `docs/runbook.md`, `docs/competition_analysis.md`.
   - `agents/budget_fit/`, `configs/e2b_pilot.yaml`, `scripts/e2b_fit_test.py`, `scripts/train_qlora.py`.
   - `scripts/make_eval_notebook.py`, `scripts/make_experiment_notebook.py`, and the existing paired evaluation notebooks.
   - `research/analysis/trace_audit.json`, `research/analysis/environment_controls.json`, `research/analysis/repository_folds.json`.
   - `research/raw/own_submissions.json`, `research/analysis/operator_hold.json`, and current experiment/resource status.

   Existing records identify submission 57085975 as a 31B Budget-Fit baseline with public score 0.18. That is historical context, not an E2B baseline or a prediction of today's leaderboard. Resolve conflicting or stale documentation using dated artifacts and current official sources. Older 31B edit-call failures are hypotheses to investigate on E2B, not evidence about E2B itself.

2. Make the experiment feasible and deployable before searching for an edit.

   The initial target recorded in this repo is `gemma-4-e2b-it-qat-w4a16-ct`. Confirm that it remains supported and identify its exact checkpoint revision, architecture, tensor names/shapes, tokenizer, chat template, quantization, and serving path. E2B refers to effective parameters; measure actual loading and working memory.

   The repo documents a local RTX 2060 SUPER with 8 GiB VRAM and a working text-only, offloaded Unsloth pilot using float32 mixed precision. Recheck current hardware and package versions. Do not assume native BF16, that the complete competition checkpoint fits locally, or that an earlier BnB training load reproduces QAT serving. Keep existing environments intact and reuse their working loaders where appropriate.

   Establish whether the evaluator accepts only the fixed competition base plus PEFT adapters, or also modified base checkpoints. Prefer an analytically constructed LoRA adapter for a compatible low-rank correction. Training an adapter is not required to write its tensors. Check supported target modules and exact adapter loading behavior before investing in diagnosis. The repo records a rank limit of 128 and a 3 GiB unpacked archive limit; verify current limits rather than treating that snapshot as authoritative.

   If a useful correction cannot be represented by an accepted adapter, distinguish the local research result from a deployable competition improvement. Do not assume arbitrary checkpoint replacement or custom inference hooks will execute inside the scorer.

3. Measure an unchanged E2B baseline and find a specific failure mechanism.

   Reuse Budget-Fit's prompt, tools, sampling, reasoning settings, and caps, changing only what is necessary to serve E2B. Freeze and hash this configuration. Keep it identical in the edited arm. Verify that thinking settings have the intended effect in the current bridge.

   Separate an inspection/calibration split from development selection and final evaluation. Keep repository/commit duplicates together, reuse repository-separated folds when suitable, and document prior exposure. If the public set has already been heavily used, call that evaluation retrospective; use fresh compatible tasks for stronger confirmation where feasible. Reference patches and verification tests belong only in the evaluator, never in agent inputs or edit selection on the held-out split.

   Start with a small diagnostic panel. Measure task resolution, repeated text/tool calls, reasoning-token exhaustion, malformed tool arguments, failed edit recovery, empty patches, time to first successful source edit, and wall time. Include a few simple coding, instruction-following, and tool-format checks to detect collateral damage.

   Inspect weight summaries and selected tensor slices rather than dumping billions of numbers into context. Forward passes, activations, log probabilities, linear algebra, and temporary causal interventions are allowed for diagnosis. Record which observations required model execution. Identify whether failures arise from the model, its template/tool protocol, the serving stack, or task environments. Fix an infrastructure bug identically in both arms and re-establish the baseline.

   Propose at most three concrete, falsifiable mechanisms. For each, identify the tensors/circuit, supporting observations, a predicted behavioral effect, and a check that could refute it. A weight outlier or activation correlation alone is not causal evidence. Prefer a narrow reversible intervention tied to an observed failure. If E2B lacks a concentrated correctable pathology, report that finding rather than forcing a weight edit to appear successful.

4. Construct the weight correction directly, without training.

   For this experiment, do not use backpropagation, autograd-derived gradients, an optimizer, SFT/RL, finite-difference gradient estimates, or an opaque evolutionary search over weights. Reading an existing training script to reuse serialization is fine. Statistical summaries and a small, explicitly logged comparison of mechanism-motivated corrections are allowed. Every candidate must state what tensor operation you chose and why.

   Consider a low-rank correction to an evidenced MLP or attention output projection, selected columns/neurons, or a similarly focused intervention. Inspect Gemma's actual computation before deciding which operation is meaningful. Do not copy Qwen layer indices or suppress all repetition: repeated identifiers, indentation, and legitimate retry behavior are necessary for coding.

   For example, if a unit output direction `u` is causally implicated and a linear weight uses shape `[out_features, in_features]`, a masked projection correction can be written as:

   ```text
   v = (W.T @ u) * input_column_mask
   delta_W = -lambda * outer(u, v)
   W_edited = W + delta_W
   ```

   This is a hypothesis to test, not a prescribed diagnosis. The delta is rank one. Under standard LoRA scaling `s = lora_alpha / r`, it can be represented with `A = v[None, :]` and `B = -(lambda / s) * u[:, None]`, so `s * B @ A = delta_W`. Multiple directions may require a higher rank. Verify orientation, normalization, module naming, dtype, adapter scaling, and any architecture-specific changes in the actual loader. Use an exact factorization where possible; measure approximation error if compressing a larger delta.

   Prefer deriving and evaluating the delta against the actual competition base. If an unquantized checkpoint is needed for inspection, establish its correspondence and remeasure the correction on the QAT base. Do not silently include the full floating-point-versus-quantized checkpoint difference in the adapter. Keep packed quantization tensors intact.

   Save the original identifiers/hashes, edited tensor names, formulas, directions/masks, changed-coordinate count, ranks, delta norms, and reconstruction instructions. Never overwrite the original checkpoint. Set an explicit small candidate and inference budget before selection; default to no more than six nonzero candidate corrections, reserving resources for final before/after evaluation.

5. Prove the saved adapter actually implements the proposed edit.

   Add meaningful checks for delta reconstruction and transpose/scaling mistakes, serialization/reload, finite tensors and outputs, and reversal. Verify that the zero-delta adapter matches the unchanged base within numerical tolerance. Show that a nonzero adapter changes the intended module output/logits under deterministic probes; an accepted adapter file or changed generated answer alone is insufficient evidence.

   Use the official quantized serving path for final measurement. Check actual adapter tensors are consumed and compare their effective operation with the intended correction within documented tolerances. A temporary activation hook is a diagnostic intervention, not the delivered weight edit. Likewise, a Transformers-only gain is not yet an official-serving result. Test reload/switching behavior if multiple adapters are used.

6. Run a paired evaluation that can separate an edit effect from noise.

   Use unchanged E2B and edited E2B on the same tasks, fixed configuration, harness build, base revision, and comparable serving load. Validate task environments using gold-patch and empty-patch controls. Fix the task mask before comparing arms; never remove a task because the candidate loses on it. Preserve raw outcomes and report infrastructure failures separately.

   Screen candidates on development data only. Select one correction and freeze it before the final held-out comparison. Include unchanged and zero-delta controls; add a magnitude/rank-matched random-direction control or a sign/strength ablation only where it helps distinguish the claimed mechanism and fits the budget. Hold any prompt or decoding experiments in separate arms.

   Use repeat seeds where affordable. Record both improvements and regressions by task, absolute resolution-rate difference in percentage points, paired wins/losses, uncertainty, token use, tool validity, empty patches, and runtime. Account for repository clustering and small sample sizes. A two-task win or a lower repetition metric does not establish higher SWE resolution.

   Report the primary comparison as `unchanged E2B versus edited E2B`. A separately measured 31B comparison can inform the practical model choice, but cannot identify the weight-edit effect. Check whether any latency gain remains useful under the competition's total workload/time constraints. Claim a Kaggle public score only if an actual scored submission produced it; otherwise label results local or practice evaluation.

7. Deliver a compact, reproducible experiment.

   Reuse existing utilities rather than building a general framework. Add the minimal inspection/edit/export/evaluation code, a machine-readable configuration, pinned source/model/harness identifiers, task split manifests, raw per-task results, and exact rerun commands. Store large checkpoints and logs outside tracked source files. Provide a Kaggle notebook if the local machine cannot run the official serving path.

   Write `docs/weight_space_e2b_report.md` with the hypothesis, evidence, exact correction, deployment status, resource costs, comparisons, negative results, limitations, and recommendation. Prepare a compiled candidate archive under `submissions/weight_space_e2b/` if the adapter is supported and the evidence warrants it. Preserve the proven baseline. This experiment's deliverable is the measured comparison and candidate artifact; publishing a leaderboard submission is a separate action.

   Check live resource reservations before starting GPU work. This task concerns the new E2B experiment, not previously queued 12B or prompt screens. Use staged smoke tests and a small paired screen before expanding; avoid unbounded searches or new paid infrastructure. If resources are unavailable, save a runnable continuation with the exact missing dependency or resource requirement rather than inventing measurements.

Finish with the results first: unchanged E2B resolution, edited E2B resolution, paired wins/losses and uncertainty, whether the proposed mechanism changed, whether the saved adapter works on the official serving stack, and whether it is worth scaling. Clearly mark anything not executed. Recommend scaling only if a reproducible gain survives the appropriate checks; an honest negative result is useful.

Start by inspecting the repo and the linked sources, then implement the smallest experiment that can answer the question.
