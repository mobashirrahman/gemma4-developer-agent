E4B weight investigation, 5 November 2026

The recorded public score of 0.10 is the 31B SuperAgent prompt submission
57220391. It is not an E4B score. The existing E4B practice results are 1/23
with the original prompt and 1/24 with prompt v2. The 23 common tasks resolve
the same single issue. This investigation targets E4B specifically.

The raw official checkpoint is
`models/opus_ws/e4b_qat_v2/model.safetensors`, 11,513,861,828 bytes, SHA-256
`19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d`.
The [raw tensor audit](../research/analysis/e4b_raw_weight_audit.json) checks
all text floating tensors for nonfinite values and every packed text linear
for compatible tensor dimensions and finite, positive quantization scales.
It found no violations. This rules out those forms of checkpoint corruption;
it does not establish that quantization is harmless or explain model semantics.
A full-precision E4B control has not been run, so this investigation cannot
attribute the failure rate to four-bit quantization or rule out its contribution.

The text decoder has 42 layers, hidden width 2,560, MLP width 10,240, 18 layers
with shared KV, and a 262,144-token vocabulary. Its per-layer embedding table
alone contains 2,818,572,288 parameters. There are approximately 7.46 billion
stored/dequantized text parameters despite the E4B name. These are direct
checkpoint measurements, not estimates of useful capacity for coding.

The [v2 failure analysis](../research/weight_space_e2b/failure_taxonomy_e4b_v2.json)
classifies the 24 practice attempts as follows:

| Outcome | Tasks |
|---|---:|
| Edited at least one reference source file, but tests failed | 13 |
| Edited other files | 5 |
| Every attempted edit failed; empty patch | 3 |
| An edit reported success, but the submitted patch was empty | 2 |
| Resolved | 1 |

Reference-file contact is a rough diagnostic: touching one reference file does
not prove that the location was sufficient. Several failed patches cover fewer
files than the reference implementation. For example, `fastapi_15800` changed
two files against eight reference files. The prompt's instruction to expect
one to three files can discourage completing a larger change. The explicit
instruction to make a best-guess edit by call 12 can also encourage premature
changes. Neither prompt effect has been isolated in a controlled experiment.

The prior `truncations` counter uses removed >=100 and added <=30. Its zero
count for prompt v2 is misleading: `rich_4070` still overwrites an existing file
after repeated failed exact edits, deleting 277 lines and adding 34. The new
collector additionally reports removed >40 and added <half the removed lines.
Prompt instructions do not enforce safe tool behavior.

The existing E4B single-direction weight sweep is also a negative result.
Increasing the last-layer rank-one correction to beta=64 flips only 43.1% of
the calibration escaped-token comparisons, with ordinary top-one agreement
down to 91.4%. Other contexts reach only 37.5% and 25.9%. These are
teacher-forced comparisons on an E2B failure context, not E4B task-resolution
measurements. They do not justify deploying that adapter on E4B. Layerwise
attribution identifies contributions to a logit margin; it is not by itself
evidence that editing the contributing weights will improve program correctness.

The new intervention trains rank-eight LoRA adapters on the exact dequantized
E4B competition text checkpoint. It updates attention and MLP projections,
freezes the base, uses assistant-only supervision, and exports PEFT safetensors.
It does not modify the packed base weights. The source training pool contains
28 windows from five practice-panel tasks; all 28 are excluded. Training and
validation also have disjoint task IDs. Repositories still overlap, and the
practice panel has already been examined: this is not a fresh heldout benchmark.

An additional data-deployment defect was detected before training: the mounted
`mdmobashirrahman/gemma4-sft-v1b` dataset contains only 253 windows, while the
local source contains 507. The 254 missing windows are the teacher/R2E additions.
The mounted rows are unchanged members of the local source. Version 2 of the
new notebook stopped at its content hash check, before loading a model. Version
3 embeds the selected 160 training and six validation windows directly, below
Kaggle's one-megabyte notebook source limit. Its manifest records the data hash.

The training loss recomputes the frozen vocabulary head in chunks to avoid
holding every supervised position's 262,144 logits in memory. Five local training tests
pass, including equality to full-vocabulary cross entropy and gradients and an
actual Gemma decoder LoRA update with shared KV and gradient checkpointing.
A separate comparison verifies checkpointed gradients against an ordinary
forward/backward pass; four collector tests reject missing, duplicate or
infrastructure-failed comparisons.
These checks validate training mechanics; they do not establish an improved
SWE score.

The private experiment is
[gemma-4-e4b-weight-repair](https://www.kaggle.com/code/mdmobashirrahman/gemma-4-e4b-weight-repair).
It limits training to 160 windows or approximately 40 minutes, checks validation
loss, then runs a paired official-harness comparison with the v2 prompt in both
arms. It verifies empty/reference patch controls, a zero adapter, and a measured
adapter effect on the official vLLM route. The maximum notebook duration is
three hours. No competition submission is made by this workflow.

Training completed after 156 windows and 39 optimizer steps, within the
40-minute loop allowance. There are 17,440,768 trainable parameters across
258 attention/MLP projections. All six task-disjoint validation windows improve;
mean negative log likelihood falls from 1.895303 to 1.458241 (23.1%). Peak
allocated GPU memory is 18.82 GiB. The model/gradient tests also pass in the
official Torch 2.10.0 / Transformers 5.13.1 environment (the four checks packaged
with the run; the fifth checkpoint-gradient comparison was added locally).

A separate audit of the selected 160-window training corpus finds 1,055
supervised tool calls, including 107 `submit_patch` calls. All have known tool
names, required arguments and compatible simple argument types, and every call
aligns with its rendered training text. These structural checks do not establish
semantic correctness or substitute for replay. Four selected windows were not
executed because the training loop reached its time cap.

The resolution result is pending. Training loss, escaping-token accuracy and
weight changes must not be reported as a score above 0.10. The collector reports
missing pairs explicitly and distinguishes a practice score from a public score.
In the new run, the reference patch for `rich_3782` fails its control test,
although it passed in the archived v2 run. All other 23 reference patches pass,
and all 24 empty patches fail. The harness fixes the valid mask before model
inference and excludes `rich_3782` from both arms. This environment discrepancy
is another reason to retain reference/empty controls in every comparison.

Reproduce or collect:

```bash
.venv-train/bin/python scripts/e4b_repair/audit.py --model models/opus_ws/e4b_qat_v2 --out research/analysis/e4b_raw_weight_audit.json
.venv-train/bin/python scripts/e4b_repair/test_train.py
.venv/bin/python scripts/e4b_repair/make_notebook.py
.venv/bin/python scripts/e4b_repair/collect.py --download --folder outputs/e4b_weight_repair_v3
```
