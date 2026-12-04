# 31B weight-edit target screen (5 November 2026)

**Result: no 31B weight edit is justified by the current traces.** The strongest
trace-level failure signals are recoverable syntax or planning events, not a
single direction that a rank-1 adapter could remove. No GPU was rented and no
31B adapter was produced. This document records the screen and the checkpoint
inspection.

## Question

The previous E2B experiment showed that a rank-1 weight edit can remove a
specific token-level failure (escaped-quote copying) without improving SWE task
resolution. Before spending an 80 GB GPU on the 31B model, we asked whether its
existing traces contain a failure that is:

1. frequent;
2. associated with lower resolution after controlling for task/repository; and
3. concentrated enough to have a plausible single-token or single-direction
   cause.

## Method

- Input: `outputs/opus_ws/trace_mining.json`, the index of real-model traces.
- Deduplicated 362 indexed 31B rows by trace-content SHA-256: **183 unique
  traces**, **179 with a resolution record**, **77 resolved (43.0%)**.
- Classified tool calls and observations, including:
  - escaped quotes in `edit_file` arguments;
  - `old_string not found`;
  - a `read_file` path closed with a backtick (`Source path ...`,start_line`);
  - 28-call budget exhaustion;
  - missing `submit_patch`;
  - empty recorded patch;
  - exact repeated calls and repeated failing edits.
- Compared signature vs complement overall, per repository, and within the same
  task when both kinds of attempt exist.
- No weights, logits, gradients, or forward passes were used.

## Results

| Signature | With | Without | Delta | Fisher p | Within-task better/worse/tie |
|---|---:|---:|---:|---:|---:|
| escaped edit | 7/35 (20.0%) | 70/144 (48.6%) | -28.6 pp | 0.0022 | 2 / 4 / 14 |
| escaped edit failure | 2/4 (50.0%) | 75/175 (42.9%) | +7.1 pp | 1.00 | 1 / 0 / 1 |
| backtick closer | 5/10 (50.0%) | 72/169 (42.6%) | +7.4 pp | 0.75 | 2 / 0 / 3 |
| old_string failure | 4/16 (25.0%) | 73/163 (44.8%) | -19.8 pp | 0.19 | 2 / 2 / 5 |
| budget exhausted | 1/23 (4.3%) | 76/156 (48.7%) | -44.4 pp | <0.001 | 0 / 2 / 8 |
| no submit_patch | 4/39 (10.3%) | 73/140 (52.1%) | -41.9 pp | <0.001 | 1 / 2 / 9 |
| empty patch | 0/20 (0.0%) | 77/159 (48.4%) | -48.4 pp | <0.001 | 0 / 3 / 8 |
| repeated call | 72/146 (49.3%) | 5/33 (15.2%) | +34.2 pp | 0.0003 | 4 / 1 / 16 |
| repeated failed edit | 0/3 (0.0%) | 77/176 (43.8%) | -43.8 pp | 0.26 | 0 / 0 / 0 |

Edit-level check: escaped edits fail with `old_string not found` **4/79 (5.1%)**
versus **27/410 (6.6%)** for plain edits — relative risk 0.77. Escape is a marker
of string-heavy, harder tasks, not a direct cause of edit failure.

Recovery check: after the first `old_string not found`, the next call succeeds in
**30/31** cases; after the first backtick-closer error, it succeeds in **35/35**
cases. These are not fatal failure modes.

## Interpretation

- **The E2B target does not transfer.** 31B escapes are *less* likely to fail
  than plain edits, and the few escaped failures recover. Fixing the escaped
  token would not change resolution.
- **The backtick closer is real but harmless.** It is a clean syntactic bug
  (`read_file` path includes `` `,start_line:...``), appears in 10/183 (5.5%)
  unique traces, and does not reduce resolution (50% vs 42.6%). A weight edit
  could suppress it, but there is no expected task gain.
- **The resolution killers are planning failures.** Budget exhaustion (4.3%
  resolved), no submission (10.3%), and empty patch (0%) account for most of the
  gap. These unfold over many turns and are not localized to one token or one
  direction. They are better addressed by the prompt/budget/scaffold, not by a
  weight edit.
- **Repetition is not a generic pathology.** Traces with exact repeated calls
  resolve *more* often (49.3% vs 15.2%). Suppressing repetition broadly would
  likely hurt legitimate retries and identifiers.

## Checkpoint inspection

The safetensors header was read from the first 2 MB of the archive; the full
23.27 GB checkpoint was then downloaded and memory-mapped for selected tensor
summaries. No forward pass was run. The 31B checkpoint has:

- **2,009 tensors**, **60 language layers**;
- **410 packed W4A16 linears**, each with a `weight_scale` and `weight_shape`
  companion;
- hidden size **5,376**, MLP width **21,504**, vocabulary **262,144**;
- tied input/output embeddings: `lm_head.weight` and
  `embed_tokens.weight` are both stored (262,144 × 5,376) and identical on
  sampled rows; there is no per-layer embedding table;
- a `layer_scalar` in every layer;
- layer 59 `mlp.down_proj` logical shape **5,376 × 21,504**; global-attention
  layer 59 `q_proj` logical shape **16,384 × 5,376** with `q_norm` width 512;
- group size 32, symmetric 4-bit, packed as int32.

The full tensor index is in `research/analysis/31b_header.json`. This is enough
to plan an edit, but not enough to choose one: the header contains no activations
and no causal evidence.

Token-row geometry is a small sanity check on the output head. On the real 31B
`lm_head`, the cosine between the rows for the backtick and the `<|"|>` delimiter
is **0.124**; the escaped-quote and plain-quote rows are **0.310**. E2B and E4B
are similar but less separated (0.238/0.361 and 0.225/0.366). Row norms are about
0.98; the norm of the difference between the backtick and delimiter rows is
**1.30**, larger than either row norm. The head can separate these tokens
easily, so the failure is contextual, not a weak output direction. See
`research/analysis/token_head_geometry.json`.

The MLP output projections were also summarised one tensor at a time (no
full-model load). Across all 60 layers, the largest column-norm/median ratio in
`mlp.down_proj` is **2.23** (layer 2); the largest row-norm/median ratio is
**5.60** (layer 15). There is no extreme column outlier that would justify
selecting a direction from weight norms alone. See
`research/analysis/31b_mlp_norm_summary.json`.

## What remains unmeasured

- No 31B forward pass was run. The local machine has 31 GB RAM and an 8 GB
  RTX 2060; the 31B BF16 model needs about 62 GB plus activations. A
  teacher-forced logit probe needs a 4×L4 Kaggle session or an 80 GB GPU.
- The trace format stores parsed tool calls, not raw token continuations, so we
  cannot reconstruct the exact token-level margin from the backtick failures.
- No adapter was exported. There is no candidate to export.

## Decision

- Do not promote a 31B rank-1 candidate.
- Do not rent an 80 GB GPU for a 31B weight edit on current evidence.
- Keep the 31B work on scaffold, budget policy, and tool-protocol fixes.
- Revisit weight editing only if a teacher-forced probe on a real failing
  position shows a stable logit margin and a concentrated module/direction.
- The only cheap follow-up worth considering is a **diagnostic-only** 4×L4
  notebook that teacher-forces the backtick positions and measures the
  `backtick` vs `<|"|>` margin. Given the 35/35 recovery and 50% resolution,
  even a successful edit is unlikely to add tasks.

## Reproduce

```bash
.venv-train/bin/python scripts/opus_ws/mine_31b_targets.py
# writes research/analysis/31b_edit_targets.json
```

The trace script is trace-only and does not load the checkpoint. Checkpoint
inspection is separate:

```bash
# 19 GB download; unpacks to 23.27 GB
kaggle models instances versions download \
  google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2 -p /path/to/31b

.venv-train/bin/python scripts/opus_ws/inspect_31b_header.py \
  --ckpt /path/to/31b --stats
# writes research/analysis/31b_header.json
```

Selected tensor summaries and token-row geometry are stored in
`research/analysis/31b_header.json`, `research/analysis/31b_mlp_norm_summary.json`
and `research/analysis/token_head_geometry.json`.
