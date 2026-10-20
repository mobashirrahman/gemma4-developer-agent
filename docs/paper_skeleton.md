# Paper-track skeleton (deadline: 12 November 2026, 23:59 UTC)

Target: the Kaggle **Gemma 4 Developer Agent Paper Track** (separate competition; 3,000-word Writeup;
title/subtitle, abstract, introduction, research description with methods and experiments, related
work with citations). Judging: Novelty, Quality (generalization beyond the competition),
Relevance, Verifiability, Clarity — average of five, top three papers win.
Rules fetched under `research/competition_pages_paper/`.

## Working title

**What actually moves an offline SWE agent: a controlled measurement pipeline, and the things it rules out**

Subtitle option: *Paired screens, validated task panels, and negative results on a fixed Gemma-based coding harness*

## Abstract (draft, ~150 words)

Off-the-shelf prompt engineering rarely survives contact with a fixed evaluation harness. We describe
a measurement pipeline for an offline SWE agent under a strict contract (28 tool calls, 8 minutes per
task, hidden tests, no feedback): gold/empty control screens that validate every task used, paired
screens with alternating arm order on a common task panel, trace-level instrumentation, and external
probes that test generalization beyond the competition repositories. We report what survived:
a lexical candidate-ranking helper with a path-class penalty (top-5 file recall 68.8% to 72.7% on the
development set), validated against SWE-bench-Lite (77.2% top-5 over 57 instances; 68.4% with
title-only queries). And what did not: graph-neighbor expansion (rejected twice), a prompt-only edit
protocol (tie), and — with a cautionary sample-size lesson — an initially spectacular 93.8% retrieval
result that a larger sample reduced to 77.2%. We argue that pre-registered panels and published
negative results are the fastest route to real progress on such harnesses.

## Section plan (~2,800 words budget)

1. **Introduction (350 w)** — offline coding agents, fixed harnesses, why controlled measurement
   beats prompt folklore; contributions list (pipeline; localization result; negative results;
   generalization probes; engineering feasibility of local QLoRA for the smallest allowed model).
2. **Related work (300 w + citations)** — SWE-agent (interface ablations), Agentless (staged
   pipelines), OpenHands (prompt engineering, context condensation), Aider (edit formats),
   Anthropic tool-design guidance, IFEval/IFScale (instruction following at scale),
   SWE-Bench Mobile (per-test vs task success), tool-calling representation studies,
   SWE-bench itself. Sources with transfer caveats: `research/raw/codex_prompt_optimization.md`.
3. **Method (700 w)** — the measurement pipeline:
   - task soundness: gold/empty controls under the current wheelhouse; exclusions retained
     (`research/analysis/environment_controls.json`, panel/confirmation screens);
   - paired screens: same panel, alternating arm order, fixed seeds/sampling, sign test
     (`scripts/make_experiment_notebook.py`, `scripts/screen_report.py`);
   - trace instrumentation: rejected-edit streaks, first-edit call index, tokens
     (`scripts/audit_traces.py`);
   - retrieval benchmark and ablations (128 eligible dev tasks, `scripts/localization_ablation*.py`);
   - external probes: SWE-bench-Lite with full vs title-only queries
     (`scripts/swebench_localization_probe.py`);
   - archive/compile verification and hash identity (`scripts/build_*.py`).
4. **Experiments and results (800 w + tables)** — fill from artifacts as screens land:
   - Table 1: localization ablations (baseline vs penalized fusion; graph negatives twice).
   - Table 2: paired screens (edit-recovery tie; shortlist, verification, 12B, prompt, mechanics,
     budget — from `research/analysis/screen_report_*.{md,json}`).
   - Table 3: SWE-bench-Lite generalization, n=16 vs n=57 and title-only (the sample-size lesson).
   - Table 4: engineering feasibility — E2B 4-bit QLoRA on 8 GB (fit, ~1.15 s/step), trajectory
     conversion + rendering checks, runtime model for the 12-hour budget.
5. **Discussion (400 w)** — right-file-wrong-fix as the dominant bucket; harness-contract
   verification (e.g., `submit_patch` is terminal; grading uses the submitted patch with a tree
   fallback); when prompts do and do not matter; negative results as first-class outputs; the
   small-sample trap.
6. **Limitations (250 w)** — public-repo bias, panel sizes, single model family and harness build;
   no RL; adapter track still unmeasured.
7. **Reproducibility (150 w)** — artifact table (scripts + JSON artifacts), environment pins
   (wheelhouse build, docker image, compiler versions), hardware notes.
8. **Conclusion (100 w)**.

## Artifact map (Verifiability criterion)

| Claim | Artifact |
|---|---|
| Localization baseline + ablations | `scripts/localization_ablation.py`, `research/analysis/localization_ablation_summary.json` |
| Graph negatives | `localization_ablation_summary.json` (`fusion60_pen` comparisons), `localization_v2_summary.json` |
| Coverage metrics | `localization_v2_summary.json` |
| SWE-bench probes (n=16, n=57, title-only) | `research/analysis/swebench_localization_probe*.json`, `swebench_query_length_ablation.json` |
| Paired screens + reports | `research/analysis/screen_report_*.md`, `outputs/experiments/*` |
| Trace metrics | `research/analysis/trace_audit.json`, per-screen reports |
| Trajectory pipeline | `scripts/convert_swe_smith.py`, `scripts/build_sft_dataset.py`, `research/raw/swe_smith_*` |
| Local QLoRA feasibility | `research/raw/e2b_fit_test*.json`, `docs/hardware.md` |
| Runtime model | `research/analysis/runtime_model_20261015.json` |
| Harness-contract checks | `docs/status_update_20261015.md`, wheelhouse source excerpts |

## Judging-criteria alignment notes

- **Novelty** (moderate): the *pipeline* and the pre-registered negative results are the novelty;
  avoid claiming algorithmic novelty.
- **Quality/generalization**: SWE-bench-Lite probes; but state plainly that transfer is modest.
- **Verifiability** (strong): every number maps to a script + JSON + hash.
- **Clarity**: keep to the five required sections; tables over prose; 3,000-word cap.

## TODO checklist

- [ ] Finalize results tables after the queued screens land (auto-reports available).
- [ ] Decide author/team line and whether to attach the public notebook and/or arXiv PDF.
- [ ] Join the paper competition and claim the Writeup well before 12 November.
- [ ] Word budget pass (3,000 max) and citation formatting pass.
- [ ] Optional: attach key notebooks (packaging, paired screens) as public project links after the deadline.
