# Gradient-free weight edit for Gemma 4 small models (Opus run, 2026-11-04/05)

## Results first
| | unchanged E2B | edited E2B (rank-1 LoRA) |
|---|---|---|
| Resolved, 24-task practice panel (official harness, Kaggle 4×L4) | **0/24** | **0/24** |
| Empty patches | 11 | 8 |
| Mean tool calls / wall time | 10.3 / 152 s | 8.8 / 119 s |
| Escape positions where top-1 is the plain quote (official vLLM + LoRA) | 0% | **100%** |

- Zero-adapter control is identical to base on the official stack. Sanity prompts (READY / add() / quoted print / JSON) are unchanged.
- The edit removes the targeted failure, but **E2B resolves nothing either way**: the obstacle is gone, and the missing ability isn't added. That matches the blog's own Gemma follow-up.
- The panel is retrospective (public tasks previously used in this repo); these are practice results, not a Kaggle score.

## Mechanism (E2B, verified; E4B shares it)
1. ADK `lite_llm` `json.dumps()`es each tool result, so in the Gemma 4 template file contents appear with `\"` and literal `\n`.
2. Inside `<|"|>…<|"|>` tool-call strings (taken verbatim by vLLM's gemma4 parser), E2B copies the escaped form.
   Teacher-forced on the real rich_2725 failing call: mean P(`\"`) = 0.965 over 65 positions, a margin of +11.4 logits vs the plain twin.
   E4B on the same context: 0.961.
3. Then `old_string` never matches, the model retries the same string, and falls back to a destructive `write_file`.
4. Direct logit attribution (exact, reconstructs every margin): late attention (L34/L29/L32) and MLP (L31–L33) write it. In E4B: L38–L41.

## The edit (no gradients, no optimizer)
`dW = -β · u vᵀ` on `model.language_model.layers.{last}.mlp.down_proj`, exported as an r=1 PEFT LoRA.
- `u = unit((g_final ⊙ mean_pairs(E[esc] − E[twin])) / g_postFFN)`: the residual direction that separates every escaped-quote token from its plain twin.
- `v = unit(mean act[esc targets] − mean act[elsewhere])`: a gate that fires only before an escape (E2B: 10.0 vs −0.17 ± 2.1).
- β = 0.75 for E2B, chosen from a logged sweep on cached activations (exact recomputation).
  Calibration step 5: 98.5% of escapes flipped, 99.1% of other top-1 predictions unchanged.
  Held-out steps 6/8: 100% / 96% flipped, 99.4% / 99.0% unchanged.
- Bonus: it also suppresses literal-`\n` artefacts in `write_file` content.
- Negative results: an unconditional bias version (A) needed β where 10% of other predictions changed; an `o_proj` version (C) saturated at 6%, because the post-attention RMSNorm cancels it.

## 31B
- 31B does not have this failure: across 362 traces, its edits containing `\"` fail 3.5% vs 8.2% otherwise.
- Its distinct failure (closing a string with a backtick instead of `<|"|>`, leading to "missing old_string" loops) hits 10.5% of runs but leaves resolution unchanged: 45% vs 47%, n=163.
- No GPU rental is justified for 31B on current evidence.

## Files
- `scripts/opus_ws/`: loader (`load_e2b.py`; any Gemma 4 QAT checkpoint via `OPUS_WS_CKPT`), `rebuild_prompt.py`, `probe_escape.py`, `build_edit_bc.py`, `check_edit_b.py`, `export_edit_b.py`, `free_generate.py`, `mine_traces.py`, `make_paired_notebook.py` + `remote_paired.py`.
- Adapter: `outputs/opus_ws/adapters/edit_b_beta0.75/` (sha256 c6a17f65…).
- Kaggle: `mdmobashirrahman/gemma-4-opus-ws-e2b` v3 (outputs in `outputs/opus_ws/kaggle_v3/`).
- Rental runbook: `docs/opus_ws_runbook.md`.

## E4B
- Baseline on the same panel (Kaggle `gemma-4-opus-ws-e4b-base`): **1/23 resolved** (fastapi_9425), 0 infra errors, 3 empty patches, 10.2 calls, 90 s per task.
- Same pathology: teacher-forced P(`\"`) = 0.961; attribution concentrated in L38 MLP and L40 attention/MLP.
- The single-layer edit on L41 `down_proj` saturates: at most 43% flipped even at β=64, with top-1 agreement falling to 0.90–0.94. The post-FFN RMSNorm bounds one layer's push.
- Next step, if pursued: rank-1 edits on L38–L41 together, evaluated with full forward passes. That needs a GPU (~seconds per pass vs ~40 min on this CPU): a 24 GB card for a few hours, or a Kaggle 1×L4 transformers notebook.
- Expected value is low: with a baseline of 1/23, even a perfect fix is likely to add 0–2 tasks.
