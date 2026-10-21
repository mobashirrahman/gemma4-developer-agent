# Adapter serving check (Phase 0 gate)

Kernel: `mdmobashirrahman/gemma-4-adapter-serving-check` (private, L4x4, offline, pushed 2026-10-20, timeout 6000 s). Generator: `scripts/make_adapter_check_notebook.py`. Outputs land in `/kaggle/working/adapter_serving_check/` (report.json, phaseA/B.json, vllm_*_lora_lines.txt, compile.json).

## Verified from source (swegemma 0.2.11, adk-submission 0.2.13)
- Declaration: `adapter: <name>` on any LlmAgent in agent.yaml or sub_agents/*.yaml. Unknown name -> AdapterNotFoundError (the starter's code_analyzer.yaml references `tool_lora` too).
- Layout: `adapters/<dir>/adapter_config.json` + `adapter_model.safetensors`; name = directory path relative to adapters/ with `/` -> `_`. A bare `adapters/foo.safetensors` is named `foo`. Only `.safetensors`, no symlinks. Names must match `^[a-zA-Z0-9_.-]+$`. Total unpacked submission < 3 GiB.
- vLLM flags (VllmServer.build_cmd): `--enable-lora --max-loras <number of adapters> --max-lora-rank <max detected r rounded up to {1,8,16,32,64,128,256,...}> --lora-modules name=dir ...`. The config values max_loras=8, max_lora_rank=128 are only fallbacks (rank used when r is not inferable); rank is read from adapter_config `r`. Rank above 128 is rejected by the docs; vLLM rank buckets go higher.
- Routing: harness registers each adapter as LiteLlm `openai/<name>` against the same endpoint; vLLM serves the adapter under its name.
- No target_modules whitelist in the harness; vLLM must support the module names. Official sample adapters use q_proj/o_proj on layer 0 only with B=0 (no effect). Gluzdov's kit showed all 7 projections (410 modules, rank 4) loading and changing outputs on A100 TP1 only.
- TransformersServer merges a single adapter; irrelevant to scoring route (vLLM).

## Results
Kernel v1 COMPLETE (about 25 min wall). Raw outputs in `results/`.
- PASS. Rank-8 adapters on all 7 projections (about 410 modules, about 120 MB each) load on the official VllmServer route at TP4 on 4xL4: flags `--enable-lora --max-loras 3 --max-lora-rank 8`; /v1/models lists probe_zero, probe_small, probe_strong.
- Zero adapter (B=0): outputs and logprobs bit-identical to base. Base on the LoRA-enabled server is bit-identical to base on the no-LoRA server; base is deterministic across repeats.
- probe_small (B std 0.02): first-token top-20 logprob shift up to 6.7-10.2 nats; text identical on 2 of 3 prompts, changed on the third. probe_strong (B std 1.0): output is garbage on all prompts (expected for a huge random delta).
- LiteLLM route `openai/probe_strong` also served the adapter.
- VRAM per GPU (MiB used): 20609 without adapters, 21131 with 3 adapters (+522); idle and post-probe equal. Startup 360 s without, 269 s with adapters (cache effect, not LoRA cost).
- Compile: official compile_submission with `adapter: probe_small` succeeds; resolver maps to `openai/probe_small`; submission 122.6 MB.
- Caveats: synthetic adapters only; no throughput or long-context LoRA overhead measured; hosted scorer parity is unverified.

## Result (20 Oct 2026, 14:07 UTC): PASS

`report.json` verdict: adapter_loaded_and_routed=true, base_deterministic=true, zero adapter = base (identical tokens), small adapter changes logprobs (1 of 3 texts changed), strong adapter changes all texts. vLLM 0.19.1, TP4 on 4×L4, flags `enable_lora max_loras=3 max_lora_rank=8`. VRAM 21.1 GiB of 23.0 GiB per GPU with adapters vs 20.6 without (this reflects vLLM's preallocation, not true headroom). Startup 269–360 s. Artifacts: `outputs/experiments/gemma-4-adapter-serving-check/`.
