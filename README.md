# Gemma 4 Developer Agent — Kaggle 2026 archive

This is the complete workspace from our entry in Kaggle's
[Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent)
competition (October–December 2026).

**The task:** build an offline coding agent, using Google ADK and a quantized
Gemma 4 model, that fixes real GitHub issues in FastAPI, httpx, rich and requests.
Hidden tests check each fix. The score is the fraction of tasks fully resolved.

## Final result

| | Score | Rank |
|---|---:|---:|
| Public leaderboard | **0.20** | 318 / 7,238 |
| Private leaderboard (final) | **0.15** | 1,638 / 7,238 |
| Winner (private) | 0.34 | 1 |

The score that counted came from an exact reproduction of the public
**Budget-Fit** agent (Gemma 4 31B, prompt and tool configuration only, no
training). None of our modifications beat it on the leaderboard by more than
the noise.

## Key findings

1. **The leaderboard is noisy.** We submitted the same archive three times and
   got public scores of 0.18, 0.20 and 0.15, and private scores of 0.13, 0.15
   and 0.15. Any difference below about 0.05 is not meaningful.
2. **Prompt changes did not help.** We tried more than ten prompt and tool
   variants (submit guards, repro discipline, time caps, community prompts).
   They scored 0.10–0.17 public and 0.12–0.18 private, all within noise of the
   baseline.
3. **Training did not help at the scale we could afford.**
   - 31B distillation pilot (DeepSeek teacher, 4.3M tokens): 1/4 tasks
     resolved, the same as the base model.
   - E2B weight edit: a gradient-free rank-1 LoRA that fixes a JSON
     escaped-quote copying bug. It removed the bug (0% → 100% correct quotes),
     but E2B still resolved 0/24 tasks either way.
   - E4B LoRA (r16, trained on teacher trajectories): 30/300 vs 25/300 locally
     (p = 0.33). It scored *lower* on the leaderboard (0.03 vs 0.06).
4. **Local wins did not carry over to the leaderboard.** Our local E4B
   panel solved 8–17% of tasks; the live leaderboard gave 3–6%.
5. **The small model is far weaker.** The best E4B entry scored 0.06 public,
   tied with about 490 teams on the small-model board, where the top score was
   0.12.

## All submissions

| Date | Submission | Model | Public | Private |
|---|---|---|---:|---:|
| 10-11 | Budget-Fit baseline, exact public archive | 31B | 0.18 | 0.13 |
| 10-15 | SuperAgent community prompt | 31B | 0.10 | 0.15 |
| 10-16 | Optimized prompt v2 | 31B | 0.15 | 0.17 |
| 10-20 | Baseline resubmit (noise check) | 31B | **0.20** | **0.15** ← final |
| 10-21 | Shortlist sub-agent + skill script | 31B | — | — |
| 11-05 | Submit guard | 31B | 0.15 | 0.12 |
| 11-06 | v5: repro discipline, 12-min cap | 31B | — | — |
| 11-07 | Budget-aware prompt + 3 guards | 31B | 0.15 | 0.12 |
| 11-08 | Budget-aware prompt only (control) | 31B | 0.12 | 0.12 |
| 11-11 | Robustness: no time deadlines | 31B | 0.15 | 0.13 |
| 11-12 | Robustness: 300 s command timeout | 31B | 0.17 | 0.17 |
| 11-13 | Baseline resubmit (noise check) | 31B | 0.15 | 0.15 |
| 11-14 | Patchsmith 0.22 archive, exact copy | 31B | 0.17 | 0.13 |
| 11-15 | Patchsmith, same archive re-run | 31B | 0.15 | 0.18 |
| 11-23 | Patchsmith, 7-min cap | 31B | 0.13 | 0.12 |
| 11-27 | Budget-Fit on E4B | E4B | 0.06 | 0.05 |
| 11-28 | E4B + test loop + shell edits | E4B | 0.05 | 0.03 |
| 11-29 | E4B + test loop + LoRA | E4B | 0.03 | 0.01 |
| 12-02 | E4B + test loop | E4B | 0.06 | 0.05 |

"—" means the submission failed to score. Full descriptions and IDs:
[`research/raw/final_submissions_20261204.csv`](research/raw/final_submissions_20261204.csv).

## Repository layout

| Path | Contents |
|---|---|
| `agents/` | ADK agent source for every variant (prompts, tools, `agent.yaml`) |
| `submissions/` | Built `submission.zip` archives, with SHA-256 checks and credits |
| `scripts/` | Build, evaluation, submission-queue, teacher and SFT pipelines |
| `notebooks/` | Kaggle and Colab notebooks for paired evals, LoRA training and weight edits |
| `teacher/`, `benchmarks/`, `experiments/` | Teacher-trajectory generation, retrieval benchmarks, experiment configs |
| `docs/` | Plans, run logs and reports (start with the list below) |
| `research/` | Leaderboard snapshots, forum and public-notebook archive, analyses |

Not included because of size or licensing: competition data, model weights,
training outputs and virtual environments (`data/`, `models/`, `outputs/`,
`.venv*`).

### Reports worth reading

- [Competition analysis](docs/competition_analysis.md): the rules, the task mix and the harness
- [Rich-panel prompt results](docs/rich_panel_results.md)
- [Distillation results](docs/distillation_results_20261105.md)
- [E2B weight-edit report](docs/opus_weight_space_report.md) and [audit](docs/weight_space_e2b_report.md)
- [E4B small-model log](docs/e4b_small_model_log.md)
- [Deep analysis of top public notebooks](docs/top_notebooks_deep_analysis_20261114.md)
- [Full workspace notes](docs/workspace_notes.md): the original running README

## Credits

Several of our submissions reproduce or build on public work. Budget-Fit is by
verracodeguacas, Patchsmith by hanifnoerrofiq (0.22 variant from denpugovkin's
Repair Lab), and the SuperAgent prompt by matterhorn3838. Each submission's `CREDITS.md` gives the
exact source.
