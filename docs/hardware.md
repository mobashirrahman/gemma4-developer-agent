# Hardware and training choices

Measured on this machine: **RTX 2060 SUPER, 8 GiB VRAM, compute capability 7.5, driver 550.163.01/CUDA 12.4**, Ryzen 7 3700X (8 cores/16 threads), approximately 31 GiB system RAM and 1.5 TiB free workspace storage. Around 7.2 GiB VRAM was free at inspection. An existing process from another project and the desktop use some VRAM; they were left running.

| Allowed model | Local adaptation assessment | Recommended location |
|---|---|---|
| E2B | Best local QLoRA candidate; published 8 GB minimum leaves very little headroom — see the empirical result below | Local pilot, then Kaggle evaluation |
| E4B | Published QLoRA minimum around 10 GB, above this GPU | Kaggle |
| 12B | Not a practical 8 GB training target; inference and training have different memory costs | Kaggle/larger GPU |
| 31B | Published Unsloth QLoRA requirement around 22 GB | Kaggle L4 or larger GPU |

These training minimums depend on implementation and context length. They are not measured fits on our card. E2B RL is documented around 9 GB, beyond this card's comfortable capacity. Use supervised QLoRA first. [Unsloth training requirements](https://unsloth.ai/docs/models/gemma-4/train)

The E in E2B/E4B refers to effective parameters; large per-layer embedding tables increase static memory. The model name alone is a poor memory estimator. [Google architecture/memory explanation](https://ai.google.dev/gemma/docs/core)

Our Kaggle API file listings show these actual inference checkpoint sizes:

| Checkpoint | `model.safetensors` bytes | GiB |
|---|---:|---:|
| E2B QAT CT | 8,316,306,646 | 7.75 |
| E4B QAT CT | 11,513,861,828 | 10.72 |
| 12B QAT CT | 10,264,229,896 | 9.56 |
| 31B QAT CT | 23,265,352,448 | 21.67 |

Disk weight size is not peak GPU memory, but loading the complete E2B Kaggle checkpoint onto our already partly occupied card would leave insufficient working space. A memory-efficient training loader and its supported quantization/offloading path are essential. The 8 GB training claim does not mean the competition's CT checkpoint can be loaded unchanged and trained on this GPU.

**15 October fit test (RTX 2060, ~7.8 GiB free).** `unsloth/gemma-4-E2B-it` loads in 4-bit only with `text_only=True` (vision/audio towers skipped) and `float32_mixed_precision=True`: Unsloth 2026.10.3 rejects float16 for Gemma 4 on this Turing card and falls back to float32, and without the mixed-precision flag the 4-bit dispatch fails even with 8 GiB free (`research/raw/e2b_fit_test_attempt1.json`, `..._attempt2.json`). Embeddings offload to RAM (4.38 GB saved). The rank-8 language-only LoRA has 12.1M trainable parameters; a 20-step pilot ran without instability (loss 7.52 → 3.92, all finite) at ~1.15 s per 2×512-token step in steady state after a 17 s first step, with ~3.4 GB peak reserved (`research/raw/e2b_fit_test.json`; one-step probe in `..._attempt3.json`). The path is viable for pilot-scale iteration; long-context or larger runs still belong on Kaggle. Unsloth also warns that the pinned torchao 0.13.0 is unusable for its quantization path and proceeds without it.

Train against the corresponding unquantized model or a supported BnB derivative and export a PEFT adapter for the matching competition variant. Do not rename an E2B adapter to load it on 31B. The organizer directs participants to the unquantized variants for adapter training. [Organizer reply](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287)

Our proposed pilot in `configs/e2b_pilot.yaml` uses 4-bit loading, FP16, rank 8, batch 1, 512-token sequences, gradient accumulation and checkpointing, and 20 steps. This establishes fit and throughput before larger experiments. Do not assume that a 512-token pilot can teach full repository-scale trajectories; its purpose is to validate the training path.

The RTX 2060 is a Turing GPU. Use FP16 and a supported attention implementation. It has no native BF16 acceleration, and the competition's modern vLLM/CUDA wheelhouse should run in its Kaggle environment. `.venv-train/` is separate from the CPU research/compiler environment. CUDA driver support and package imports are checked independently from an actual model training step.

The installed training stack passed Unsloth and Gemma 4 architecture imports, a CUDA FP16 matrix operation, and dependency consistency checks. It uses Torch 2.6.0+cu124 and a compatible TorchAO 0.13.0 pin. [Environment check](../research/raw/training_environment.json) explicitly records that no model was loaded and no training step was tested.

## Kaggle budget

The authenticated API initially reported 22.07 GPU quota hours left of 30, 7.93 hours used and zero reserved. At the documented 2× L4 rate, that is about 11.03 L4×4 wall-clock hours, rather than four times that amount. The next reset is **October 17, 2026 at 02:00 Europe/Berlin**. TPU quota is 20 hours; using it needs a TPU-compatible training implementation. Refresh with `python scripts/check_status.py`; usage can change while other work runs. [Quota snapshot](../research/raw/quota_interpreted.json), [competition accelerator policy](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview)

Budget an initial 15–30 minute environment/model check, around 1–2 hours for a diagnostic evaluation panel, and a short timed training pilot before deciding how much quota to spend. Keep quota for held-out before/after comparisons. These are allocations, not predicted training durations: token throughput must be measured.

CPU packaging can create a scored agent submission without loading a model. Our completed private packaging notebook used CPU. The official scoring job is distinct from our notebook development runs. More powerful GPUs still provide a substantial development advantage through larger-model training, parallel evaluation and more attempts per day.
