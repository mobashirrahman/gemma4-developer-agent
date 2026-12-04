# E4B LoRA plan (28 Nov 22:50 UTC → 2 Dec)

The Fable planning subagent drafted this on 28 Nov and the Opus session executes it; the user approved the LoRA track at 22:45 UTC.
Progress is recorded in `docs/e4b_small_model_log.md`.

## Settled facts (from the repo)
- **Serving has worked before.** A rank-8 PEFT adapter was served on the E4B QAT checkpoint through the official vLLM route on Kaggle 4×L4 on 5 Nov (`outputs/e4b_weight_repair_quarter/opus_ws/{vllm_command,export_serving_parity,routing_check}.json`). Probe adapters already exist: `outputs/e4b_weight_repair_quarter/opus_ws/serve/adapters/{zero,full,edited}`.
- **Trainer:** `scripts/e4b_repair/train.py`.
  - It trains on the dequantized QAT checkpoint (the exact serving weights), text decoder only, bf16, on one L4.
  - Measured: rank 8, 8,192-token windows, about 15 s per window, peak 18.8 GiB, 258 modules.
- **`module_shapes.json` in `teacher_pool` is the 31B file.** Do not pass `--shapes` for E4B (42 layers, width 2,560).
- **Trace-to-SFT pipeline:** `scripts/build_sft_v1.py` (`parse_trace`, `window_trajectory`, `train_spans`, `roundtrip_check`). It is hard-wired to 31B rollouts, nine tools and the E2B tokenizer.
- **Usable own data:** 205 resolved runs with a trace file, over 37 tasks (fastapi 82, requests 69, rich 54). Shell-family arms contribute 80 of them, over 29 tasks.
- **`run_arms.py --adapter DIR` exists:** `enable_lora`, `max_lora_rank=128`, and arms opt in with `adapter: <dirname>` in `agent.yaml`. It has never been used on Colab.
- **`build_arm_zip.py` rejects `adapters/`.** It must be extended for a LoRA archive.
- **Prior adapter timing (5 Nov):** median 104 s vs 82 s for the control; max 484 s vs 291 s.
- **Kaggle GPU quota (28 Nov 23:00):** 30 h of 30 h free; resets 5 Dec 00:00 UTC.

## 1. Approach
- **Self-distillation** on E4B's own resolved traces, rendered exactly as served, each with its own system prompt and tools. Loss is on assistant turns only.
- **Paired arm:** the round-3 leader (tls_lines, or testloop_shell).
- **Repair examples:** keep fail-then-recover traces, but mask the failing call and any call identical to the previous one.
- **Contamination guard, cross-fit by repository:**

| Adapter | Trained on | Evaluated on |
|---|---|---|
| fA | requests + rich | 60 fastapi tasks + httpx_1 |
| fB | requests + fastapi | 39 rich tasks |
| all | everything | not scorable locally; this is the one that ships |
| fA_mix | fA + 120 teacher windows | optional variant |

## 2. Step 0: serving check
- **K0 (Kaggle L4 notebook, now):** serve the QAT checkpoint with `--enable-lora --max-loras 8 --max-lora-rank 128` and the `zero` and `full` adapters.
  - Go if all hold:
    - `/v1/models` lists both adapters;
    - `zero` matches base within 0.05 top-20 logprob;
    - `full` differs by more than 0.1;
    - `vllm.log` shows no LoRA errors.
- **S0b (Colab, after round 3):** `conc12.json` at K=4, the paired arm vs the same arm with `adapter: zero`.
  - Go if the zero arm's median duration is at most 1.25× the control's and its cap hits are at most the control's plus 1.
  - Between 1.25× and 1.5×: continue only with a 4-minute soft budget. Above 1.5×: stop.

## 3. Data (`scripts/e4b/build_lora_sft.py`)
- **Filter:** resolved, `end == submit`, `patch_chars > 0`, `duration <= 300`, a trace with `steps`. Drop `review_pass`.
- **Cap:** at most 6 per task. Prefer the shell family, then zero edit failures, then fewest calls, then distinct patches.
- **Tokenizer:** `models/opus_ws/e4b_qat_v2`, with `enable_thinking=True` and the arm's own tools in the order the harness declares them.
- **Tool-result encoding is measured, not assumed.** Compare rendered token deltas with the trace's `prompt_tokens`; the deltas must agree within ±3 on at least 95% of steps.
- **Windows:** 8,192 tokens. Masks come from `train_spans`. Rejected and duplicate calls are masked.
- **Outputs:** `data/sft/e4b_self/{fA,fB,all,fA_mix}.jsonl` plus a manifest. Assert there is no held-out-repo leakage. Upload as a new private Kaggle dataset.

## 4. Training (Kaggle 4×L4, one kernel, four parallel jobs)
- **Script:** `scripts/e4b/train_lora.py`, copied from `e4b_repair/train.py`, adding `--epochs`, `--alpha`, `--max-windows 0`, and skip-on-truncation.
- **Hyperparameters:** rank 16, alpha 16, all seven projections, learning rate 1e-4, grad-accum 4, 2 epochs, clip 1.0, about 3.5 h wall, about 7 quota-hours.
- **Sanity gate:**
  - all values finite;
  - validation NLL drops by 5–60%;
  - 258 modules;
  - the adapter loads and changes logprobs.

## 5. Evaluation (Colab, K=4)
- **E1, draw 0 (fA on fastapi, fB on rich).** Kill if any of:
  - lora is 2 or more solves behind ctl;
  - its zero-patch rate is more than 5 points higher;
  - its median duration is more than 1.3× ctl's;
  - more than 10% of runs hit the cap.
- **E1b:** fA_mix on fastapi d0. Keep it only if it beats fA by 3 or more.
- **E2:** draws 1 and 2.
- **Submit gate,** pooled over 100 tasks × 3 draws:
  - at least +6;
  - McNemar p ≤ 0.10;
  - not behind in either fold;
  - p95 duration under 300 s;
  - zero-patch rate no higher than ctl's.
- **E3:** the `all` adapter on `conc12` (load and timing check), then the zip with `adapters/all/`.

## 6. Timeline (UTC)

| When | LoRA track | Box and prompt track |
|---|---|---|
| 28 Nov 23:00–01:30 | K0, builder, dataset, trainer, push T1 | round 3 running |
| ~03:15 29 Nov | S0b | round 3 ends; the chain hands over instead of stopping |
| 03:50–04:30 | wait for T1 | filler: 4th draw of the top prompt arms |
| 04:30–09:30 | E1, E1b, E2, E3 | |
| by 10:00 | gate decision | stop the box unless work is queued |
| ~29 Nov 18:00 (slot 1) | LoRA zip if it passed | else the prompt leader |
| ~30 Nov 21:00 (slot 2) | LoRA if it passed late | else the best prompt arm |

Budget: about 15 Colab units, about 8 Kaggle quota-hours, no Vast.

## 7. Risks
- **Round-trip mismatch:** stop or restrict arms if it is not fixed by 02:00.
- **Slowdown:** S0b and E1 kill rules.
- **Overfitting to 37 tasks:** guarded by cross-fitting.
- **Scorer-side adapter failure:** slot 1 leaves slot 2 for recovery.
- **Prior adapters all null:** 31B D50, the E4B repair adapter, the public adapter.
- **Estimate:** about 15% that it passes the local gate, about 10% that it truly beats prompt-only on the hidden set.
