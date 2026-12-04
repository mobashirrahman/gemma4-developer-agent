# E2B weight-space experiment

Started 4 November 2026; targets the Small Model Development prize. The final
comparison and adapter delivery status are recorded in
`research/weight_space_e2b/`. No leaderboard submission has been made.

## Results and decision

**Unchanged E2B: 0/24; edited E2B: 0/24; difference 0 percentage points;
paired wins/losses 0/0. Do not promote or scale the tested edit.** These are
retrospective practice results from the parallel Opus run added to the shared
workspace overnight, independently audited here from all 48 raw inference records.
They are not a Kaggle score or a newly executed final comparison under this
experiment's candidate budget. No pairs are missing and no explicit infrastructure
errors were recorded. Two repositories and one attempt/task give weak uncertainty:
the unclustered descriptive sign-test p is 1; a conservative repository-level 95%
bound spans -100 to +100 percentage points. Zero successes do not prove that the
models have identical capabilities.

The saved rank-one adapter loads on official vLLM: plain-quote top-1 predictions
on 16 targeted positions change from 0/16 to 16/16, with the zero-adapter probe
rows exactly matching base. **Collateral regression:** one of four sanity prompts
changes incorrectly. The prompt asks to print `He said "hi"`; edited E2B also
prints the instruction fragment `using double quotes inside single quotes`.
The parallel report's claim that all sanity outputs are unchanged is therefore
not supported by its raw artifact. The remaining three prompts match exactly.

Our separate calibration run successfully loaded unchanged E2B but initially hit
a results-logger bug. Its corrected two-task rerun is in progress. No corrective
candidate was selected by this branch; its planned development/heldout comparison
remains unexecuted. A strict comparison of official worker module outputs against
the intended matrix delta also remains unexecuted; changed logits alone do not
satisfy that stronger check.

A compile-validated, **unscored, unchanged E2B** archive is available at
[`submissions/budget_fit_e2b/submission.zip`](../submissions/budget_fit_e2b/submission.zip).
This is a starting entry, not an improved model. The proven 31B archive is intact.

## Why the edit did not help: failure taxonomy of the 48 attempts

Reclassifying the archived traces (`scripts/analyze_weight_space_failures.py`,
output `research/weight_space_e2b/failure_taxonomy.json`) shows the 0/24 is not
one failure but four, and that they do not call for the same response.

| Bucket | Unchanged | Edited |
|---|---:|---:|
| every edit call errored, empty patch | 10 | 5 |
| never attempted an edit | 1 | 3 |
| edited, but not a gold file | 5 | 4 |
| edited a gold file, wrong change | 8 | 12 |
| resolved | 0 | 0 |

Mean tool calls 11.8 / 10.0; mean tool errors 4.7 / 2.9, so roughly a third of
all tool calls fail in both arms.

**The adapter did what it was built to do, and that was the problem.** It cut
`edit_blocked` from 10 to 5 and raised gold-file contact from 8 to 12, i.e. more
edits landed in the right place. Resolution did not move. It also shifted damage
rather than removing it: 10 of 48 submitted patches delete at least 100 lines and
add at most 30, and 7 of those 10 are in the edited arm. The largest are file
truncations — `fastapi_14873` removes 4,616 lines and adds 5, `rich_3470` removes
2,665 and adds 5. A rejected edit leaves the repository intact; a truncated file
does not. This is the mechanism behind the sanity-prompt regression.

The correction is therefore not another direction. Two of the four buckets are
harness hazards that a bigger model inherits unchanged: exact-string edits that
fail silently all run, and a `write_file` path that permits catastrophic
truncation. Only the `edited a gold file, wrong change` bucket is a capability
gap, and it is the largest residual (12/24) — consistent with the blog's Gemma
control, where removing an obstacle revealed that the ability itself was absent.

**Decision:** fix the two hazards before measuring any other model, so that an
E4B comparison is not confounded by a known tool defect. Concretely: forbid
`write_file` on existing files in the system prompt, and require a `git diff
--stat` self-check that aborts on large deletions. Both are prompt-only changes,
cost no GPU, and apply to every model variant.

### Prompt v2 (prepared, compile-validated, not yet measured)

- `configs/e2b_system_prompt_v2.md` — the new system prompt.
- `configs/e2b_prompt_v1_to_v2.diff` — exact diff against v1.
- `configs/weight_space_e2b_v2.json` — v2 config; only `prompts/system.md` and its
  hash differ. The build script asserts the other three agent files are
  byte-identical to their v1 hashes, so the v1 0/24 result stays reproducible.
- `scripts/build_e2b_config_v2.py` — regenerates the config and compile-validates
  it with the official compiler (`swe_agent`, E2B, `adk-submission 0.2.13`).
- `scripts/make_weight_space_e2b_notebook.py --config configs/weight_space_e2b_v2.json`
  — builds notebooks against v2; v1 remains the default.

What changed, in five rules: `write_file` is for new files only; a failed
`edit_file` match is retried with a wider exact anchor and never escalated to
`write_file`; `git diff --stat`/`--numstat` is mandatory before `submit_patch`;
more than 40 net lines deleted from an existing file triggers abort-and-repair;
a truncated file is recovered with `git checkout -- <path>`.

Two honest caveats. The diff check costs one tool call inside a 28-call budget,
which may hurt on tasks that were already close to the limit — the trade is only
worth it if it prevents a 2,000-line deletion, and it should. And a stricter
prompt is not free of regression risk: forbidding `write_file` could block
legitimate whole-file creation, which is why the new-file case is stated
explicitly.

Nothing here is measured. The E2B archive under `submissions/budget_fit_e2b/`
still carries the v1 prompt and is now stale; it should be rebuilt only together
with a re-baselined comparison, not silently replaced.

### E4B on the same panel (already measured, v1 prompt)

`outputs/opus_ws/kaggle_e4b_base/` contains an E4B run on the same fixed panel,
with the v1 system prompt byte-identical to the one used for E2B. Comparing the 23
tasks present in both arms (`rich_3782` is missing from the E4B run):

| | E2B | E4B |
|---|---:|---:|
| resolved | 0/23 | **1/23** (`fastapi_9425`) |
| every edit call errored | 9 | 2 |
| right file, wrong change | 8 | 12 |
| wrong file | 5 | 7 |
| truncated rewrite | 3 | 2 |
| mean tool errors per task | 4.71 | 2.26 |

E4B removes most of the mechanical wall and produces the first non-zero result on
this panel. That confirms the model choice: E4B is the correct base for a
small-model entry, and the E2B zero was substantially a tool-handling problem.

But the residual moves rather than disappears. Of E4B's 12 right-file failures,
11 are small, plausible edits (1–42 added lines) that simply do not pass the
hidden tests, and 4 touch fewer files than the gold patch (2/9, 2/8, 1/2, 1/2).
Only one is a truncation. That is a capability and scope-calibration gap spread
across twelve unrelated tasks, not a concentrated direction that a rank-1 edit
could subtract.

This is the blog's Gemma control again, at a larger scale: fixing the tool removed
an obstacle and revealed the underlying ability was still missing. It also
shrinks the case for prompt v2 — the hazards it targets account for 4 of 23 E4B
attempts, not 10 of 24 as on E2B.

A v2-prompt E4B baseline run was launched on the same panel
(`mdmobashirrahman/gemma-4-opus-ws-e4b-base-v2`, baseline arm only, no adapter,
provenance in `outputs/opus_ws/e4b_base_v2_run.json`). Its control is the archived
v1 E4B run above, so the only variable is the prompt.

### Prompt v2 result (E4B, same panel, measured)

The run completed: 24/24 tasks, gold controls 24/24 pass, empty controls 24/24
fail, 3,040 s.

| | E4B v1 | E4B v2 |
|---|---:|---:|
| resolved | 1/23 | **1/24** (same task, `fastapi_9425`) |
| truncated rewrite | 2 | **0** |
| every edit call errored | 2 | 3 |
| edited, nothing submitted | 1 | 2 |
| right file, wrong change | 12 | 13 |
| wrong file | 7 | 5 |
| mean tool calls | 11.30 | 15.42 |
| mean tool errors | 2.26 | 3.67 |

v2 did the job it was written for — catastrophic truncation is gone — and it cost
roughly a third more tool calls, more failed edits, and no resolution. The
`right file, wrong change` bucket is stable at 12–13 across E2B v1, E4B v1 and
E4B v2; it is the only group that neither a bigger model nor a stricter prompt
moves. That is the strongest evidence in this report that the binding constraint
is task-level understanding, not a removable circuit and not a prompt defect.

Two anomalies in the v2 traces are worth recording, both on tasks that ended with
an empty patch despite successful edits. `rich_3935` reverted its own fix after an
unrelated test error and submitted the revert. `rich_4075` saw changes in
`git diff --stat`, then got `patch_size: 0` from `submit_patch`, tried `git add`,
and got 0 again with an empty `git diff` afterwards — consistent with the submit
path consuming or resetting the working diff. Neither is proven, and neither
changes the headline, but the second would silently discard correct fixes.

### Scaffolding v3 (launched) and the first E4B submission

v3 targets the two trace-evidenced behaviours above rather than the plateau: a
mandatory second-site check after the first edit, an explicit ban on reverting to
an empty patch, and a recovery step when `submit_patch` reports zero while the
working tree is dirty. Files: `configs/e4b_system_prompt_v3.md`,
`configs/weight_space_e2b_v3.json` (compile-validated), launch recorded in
`outputs/opus_ws/e4b_v3_run.json`. Same 24-task panel, baseline arm only, so it
compares directly against E4B v1 (1/23) and v2 (1/24).

**v3 result:** 1/23, the same task, with gold 23/23 and empty 24/24. Buckets are
`right_file_wrong_fix` 12, `wrong_file` 6, `edit_blocked` 3, `edit_unsubmitted` 1,
truncations 0, mean tool errors 1.87 (the lowest of any condition). The scaffolding
reduced tool errors but not the plateau: the right-file-wrong-change bucket is
8 (E2B), 12 (E4B v1), 12 (v2), 12 (v3) across four conditions. Three prompt
interventions have now produced the same one resolved task.

The E4B archive is built and compiler-validated:
`submissions/budget_fit_e4b/submission.zip`, SHA-256 `7c61f6eb…61dee`, 3,634 bytes,
`gemma-4-e4b-it-qat-w4a16-ct`, prompt v2, no adapter. It is **queued, not yet
submitted**: `numAllowedNow` is 0 because submission `58011540` (a parallel
`submit_guard` variant from this shared workspace) has been `PENDING` since
05:47 UTC. `scripts/queue_submission.py` is watching and will submit as soon as
the slot frees.

## Evidence and deployment

- [Current competition rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/model-selection--budget--and-harness-rules)
  and [organizer announcement](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287)
  permit E2B/E4B/12B/31B, with one base variant per submission. Our fresh native API
  snapshot supersedes the stale 31B-only overview cached by search.
- The supported delivery is a fixed competition base plus PEFT safetensors under
  `adapters/<name>/`, selected with `adapter: <name>`. No arbitrary base replacement
  or diagnostic hook is assumed to execute in the scorer. The current harness
  README documents an unpacked archive below 3 GiB and rank at most 128; server
  code infers rank dynamically and has larger internal buckets. We use rank one.
- [Small-model prize rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/prizes):
  $10,000, E2B or E4B, private-test ranking; an eligible entry must be one of the
  team's two final selections. Final submission deadline: 2 December 2026, 23:59
  UTC. Paper-track deadline: 12 November. No final selection was changed here.
- Live account evidence: original 31B submission 57085975 scored 0.18; the
  unchanged-baseline resubmission 57440472 scored 0.20. Neither is an E2B result.
  This variation is another reason to use paired comparisons.

### Research source

[Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
and the executable logs are pinned to
[`4d09ba6d6a7e891dd8063974dfe81b3d78e3494f`](https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math).
Reviewed: README, final p50c choice/report, exact edit manifest, reconstruction
code, evaluation code/profiles, and Gemma follow-up including its final answer.

The successful Qwen edit was `W - 6 outer(u, mask64 * (u @ W))` in MLP output
matrices 15 and 19, after matched-context and causal probes. Its 131,072 touched
coordinates become 130,188 actually changed BF16 entries in the released manifest.
Evaluation used thinking, temperature .6, top-p .95, top-k 20, presence penalty
1.5, and a 32,768-token cap, with benchmark-specific repeated samples. Reported
MATH-500 rose 7.9%→48.1%, GSM8K 13.8%→67.1%; these are upstream results.

The Gemma 3 270M follow-up rarely looped and did not establish a comparable gain
(MATH-500 6.8% baseline, 7.0% after the 50-pass edit, four samples/problem). It used
8,192 tokens and format-agnostic answer extraction. This limits the premise:
removing a concentrated failure need not supply missing coding ability. No Qwen
layer, direction, magnitude, or effect estimate was transferred to E2B.

## Exact base and resources

- Kaggle `google/gemma-4/other/gemma-4-e2b-it-qat-w4a16-ct/2`, version ID **897269**.
- `model.safetensors`: **8,316,306,646 bytes**, SHA-256
  `93177bfc1b53823f2e01c7cebc3b94f65d189e373a647d086112f614ba448ab9`.
- `Gemma4ForConditionalGeneration`; text width 1536, 35 layers, vocabulary
  262144, 8 attention heads, 1 KV head, 20 KV-sharing layers. Sliding head size
  256; global head size 512. MLP width 6144, doubled in the KV-sharing layers.
- Example tensors: layer-0 `mlp.down_proj` `[1536,6144]`, `self_attn.o_proj`
  `[1536,2048]`. All names/shapes, tokenizer/chat-template and config hashes are
  in `checkpoint.json`. GemmaTokenizer and thinking on/off template rendering
  were checked locally.
- Symmetric compressed-tensors W4A16, groups of 32, offset-binary packed int32.
  Our selected-matrix decoder exactly matches the official unpacker. Packed base
  tensors are never written. No floating-point-vs-QAT checkpoint difference is
  included in an adapter.
- Logical weight count including towers: approximately 5.49B; text weights:
  4.63B, including 2.35B per-layer embedding elements. E2B is effective size.
- Local RTX 2060 SUPER: 8 GiB, compute capability 7.5, no native BF16. Existing
  training packages were preserved. No full local QAT model load or SWE inference
  was claimed. Inspection and small CPU forward tests used existing environments.
- Official remote load succeeded: 295.37 seconds, 18,369 MiB reserved/used per
  L4 at memory utilization .8. This includes vLLM preallocation, not just weights.
  The server reports 2.66 GiB model-loading memory per worker, 1.34 GiB actual
  CUDA graph pool, and 12.48 GiB available KV cache memory.
  Runtime is TP4, BF16, 32,768 context; pinned vLLM 0.19.1, swegemma 0.2.11,
  adk-submission 0.2.13 and other wheel hashes are in the config.
- First preflight found a changed adk wheel archive hash. Every extracted member
  was identical: packaging metadata only. The new hash was inspected and pinned;
  original environments and wheelhouse remain intact.

## Protocol and diagnosis

[`configs/weight_space_e2b.json`](../configs/weight_space_e2b.json) freezes the
Budget-Fit files, changing only the model identifier. Temperature .2, top-p .95,
8,192 output tokens, thinking budget 4096 with thought retention, 28 tool calls,
80 turns, 8-minute task cap, 240-second command timeout. Server seed 3407 is set;
the inherited sampling YAML has no per-request seed. This is not a claim of common
random numbers between arms. Inference is sequential. The official bridge forwards
`enable_thinking=true` and `thinking_token_budget=4096`; remote metadata is retained.

Repository-separated assignments: Rich for calibration, Requests for development,
FastAPI/HTTPX for final evaluation. All tasks sharing a repository/commit remain
together. The selected panel is 2/2/5 tasks respectively; the manifest covers all
129 tasks. **Retrospective:** these public repositories and task controls were
previously inspected by the project; no fresh generalization claim is possible.
Gold patches and verification tests remain in the evaluator. The existing source
import repair (`workspace/src`, then workspace on PYTHONPATH) applies to all arms.
Both calibration tasks pass gold and fail empty with actual failed tests.

Weight summaries cover all 35 MLP output projections; the largest column
norm/median ratio is only 1.835. This is descriptive, not causal evidence. Gemma
normalizes MLP output before the residual addition and adds per-layer input
contributions afterward. A residual direction cannot simply be assumed to equal
a direction at `down_proj`.

One conditional mechanism is worth testing **only if traces support it**:
repeated failed actions are reinforced by a concentrated MLP output direction.
It predicts selective reduction of repeated failed-action log probabilities under
a narrow intervention, while correct edits and legitimate repeated identifiers
remain intact. Refutation: no concentrated activation difference, no causal
selectivity, or no development resolution gain. No layer/direction is selected
from weight norms alone. Template/serving or environment faults must first be
repaired equally in both arms.

The recovered first E2B trace has 8 tool calls, 3 failed calls, no observed
generation-limit notification, and an unsuccessful partial-function overwrite of
`rich/box.py`. It does **not** establish a reasoning-loop circuit. The first
task's result was not persisted because the reused logger lacked a `timings`
argument. This experiment bug was corrected and smoke-tested before remeasurement.

## Direct correction and checks

### Independently audited parallel candidate

The already measured adapter is
`outputs/opus_ws/adapters/edit_b_beta0.75/adapter_model.safetensors`, SHA-256
`c6a17f65016fe1c5a1b0c2fa23cb8c78a04cbf9311883755d72aca87ec525f4a`.
It edits `model.language_model.layers.34.mlp.down_proj`, shape `[1536,12288]`,
using `delta=-0.75 outer(u,v)`, rank/alpha 1. `u` comes from escaped-quote versus
plain-quote token embeddings, with final/post-FFN norm factors; `v` is the
mean activation difference before escaped-quote versus other targets in the
calibration trace `rich_2725` step 5. This addresses literal JSON escape copying
into tool strings, not a generic repetition circuit. Repeated rejected edits can
lead to destructive `write_file` fallbacks. The saved vectors and reconstruction
script are in `outputs/opus_ws/edit_bc/` and `scripts/opus_ws/export_edit_b.py`.

Independent factor reconstruction finds finite tensors, rank one, 18,874,368
nonzero changed coordinates, delta norm 0.746751, and 0.2667% relative BF16 factor
error against the intended delta. The parallel run's exact probe results show a
behavioral change on the actual QAT serving path; no arbitrary base replacement
or activation hook was used for its SWE evaluation.

All 24 fixed-mask tasks have passing gold controls and failing empty controls
with exit 1. Their test stdout was not retained, so this audit cannot independently
recheck the failing-test summary criterion. The mask was selected before arm
execution. The two arms use the same Budget-Fit settings and alternate order.
This panel draws across our repository split assignments and was previously
exposed; it cannot be relabeled as this branch's heldout set. Its cached-activation
strength sweeps also exceed this branch's six-candidate protocol. We reuse it as
explicitly separate negative evidence, not as a compliant new search.

See `research/weight_space_e2b/parallel_run_audit.json` for original source hashes,
per-task records, paired counts, controls and official probes, and
`parallel_adapter_audit.json` for independently reconstructed factors. No archive
for this non-improving adapter is promoted to `submissions/weight_space_e2b/`.

### This branch's reusable exporter and controls

The exporter implements `v=(W.T@unit(u))*mask`, `A=v[None,:]`,
`B=-(lambda/(alpha/r))*unit(u)[:,None]`, standard PEFT scaling, rank one. It checks
orientation, dimensions, finiteness, normalization, serialization, reconstruction
error, BF16 rounding error, and refuses overwrites. Export records original/base
hashes, module, direction, columns, nonzero coordinate count and delta norms.
No backward pass, optimizer, gradient estimate, training or weight search is used.

Synthetic transport controls, **not corrective candidates**, target layer-0 MLP
row 0: `u=e0`, all input columns, lambda 0 or 4. The nonzero control changes 5,409
nonzero coordinates, delta norm 4.10755 (10.247% of that matrix), exact FP32
reconstruction, and 0.143% relative error from BF16 factors. The full base remains
unchanged. Files live under ignored `outputs/weight_space_e2b/local_transport/`.

Four CPU tests pass: nonsquare/scaling/mask math; signed CT nibble decoding;
actual PEFT load, output/logit change, zero equality, reserialization and reversal
on a tiny random Gemma4; and paired missing/error/regression accounting. The tiny
fixture bypasses PEFT's optional torchao dispatcher because the existing local
torchao pin is older than PEFT requests. This is not an official E2B serving proof.
The generated results logger also passed a smoke test.

At most six nonzero candidates, one seed, and eight GPU quota hours are allocated
to this experiment, including final measurement. The current one-hour launch is
calibration/transport only. Development and heldout are separate gated notebooks;
heldout requires an immutable selection file and exact base/config/adapter hashes.
Zero controls and alternating arm order are included. Infrastructure errors and
missing pairs prevent a primary resolution estimate. Repository-level uncertainty
is deliberately conservative; two final repositories cannot support a precise claim.

## Rerun and continuation

```bash
# No training; CPU validation and exact checkpoint inspection
.venv-train/bin/python -m unittest discover -s scripts -p test_weight_space_e2b.py -v
.venv-train/bin/python scripts/weight_space_e2b.py inspect models/weight_space_e2b/qat_v2 outputs/weight_space_e2b/checkpoint.json

# Collect the current job; do not start another while it runs
.venv/bin/python scripts/collect_weight_space_e2b.py --version 3

# Rebuild/relaunch calibration only after checking live reservations
.venv/bin/python scripts/make_weight_space_e2b_notebook.py
.venv/bin/kaggle kernels push -p notebooks/weight_space_e2b --accelerator NvidiaL4 --timeout 3600

# Only after E2B causal evidence: spec contains module, direction, columns,
# strength, exact base_id and evidence. Never use the transport control as a candidate.
.venv-train/bin/python scripts/weight_space_e2b.py export models/weight_space_e2b/qat_v2 SPEC.json outputs/weight_space_e2b/candidate
.venv/bin/python scripts/make_weight_space_e2b_notebook.py --stage development --candidate outputs/weight_space_e2b/candidate
# Run the development notebook with a bounded timeout; collect its records/mask.
.venv/bin/python scripts/weight_space_e2b.py freeze outputs/weight_space_e2b/candidate DEV_RECORDS.json DEV_MASK.json SELECTION.json --mechanism-evidence CAUSAL_REPORT.json
.venv/bin/python scripts/make_weight_space_e2b_notebook.py --stage heldout --candidate outputs/weight_space_e2b/candidate --selection SELECTION.json
```

Large checkpoints, remote logs, traces and adapters remain outside tracked source.
Small raw outcome summaries, pins, splits and checks live in
`research/weight_space_e2b/`. A corrective archive under `submissions/weight_space_e2b/`
is intentionally absent until evidence warrants one. For the prize, first establish
E2B resolution and serving reliability; then compare E4B under a matched workload
budget. Scale weight editing only after a reproducible resolution gain survives
zero, deployment, collateral-damage and heldout checks.
