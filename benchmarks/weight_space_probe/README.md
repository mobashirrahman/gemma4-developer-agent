# Weight-space programming probe

A small, CPU-only, machine-graded screen for "can this model read and write
neural network weights by reasoning about the numbers?" It is a scaled-down
analogue of [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
(Takehi et al., Nov 2026), built to be run cheaply before spending Kaggle GPU
quota on the E2B experiment.

## Mapping to the blog's experiments

| Task | Blog analogue | Condition | Score |
|---|---|---|---|
| `read` | Exps 1–3 (game, shape, language / induction heads) | weights in context, no execution | 48 query labels, 8 per model |
| `write` | Exps 5–6 (MinAtar, Go from scratch) | zero-shot, no data, no forward passes | accuracy on 4000 fresh points per subtask |
| `fix` | Exp 4 (car) and Exp 8 (Qwen loops) | probes given, edit `W3`/`b3` only | accuracy on 20 000 fresh points |

The networks here are 700–7000× smaller than the blog's, so this measures the
*same capability in kind*, not the blog's effect sizes. It cannot tell you
whether a model can improve E2B; it tells you whether it is worth paying for
the attempt.

## Running

```bash
python make_tasks.py          # regenerate tasks/ and solutions/ (seed 20261104)
python selftest.py            # ceiling: reference solution must score ~1.0
python grade.py               # score answers/
python grade.py --json out.json
```

`make_tasks.py` uses gradients to *create* the models. The model under test
never gets them.

## Calibration

| Arm | total | read | write | fix |
|---|---:|---:|---:|---:|
| Floor (all-zero weights) | 0.325 | 0.500 | 0.000 | 0.500 |
| Ceiling (`selftest.py`) | 0.998 | 1.000 | 1.000 | 0.992 |
| Broken `fix` net, no edit | — | — | — | 0.843 |

Weights: read 0.25, write 0.35, fix 0.40. `write` is all-or-nothing per
subtask at 95% accuracy; `fix` passes at 95%.

## Notes

- Task 1 is open-ended ("what does this compute?"), so a lucky label string is
  impossible: 48 labels give a 2^-48 guess floor.
- Task 2 exercises threshold construction and a non-monotone (`|x|`) predicate,
  which forces a two-unit bump rather than a single linear threshold.
- Task 3's corruption is a genuine rank-1 addition to the output layer, chosen
  to mimic "one direction causes the failure" — the exact precondition under
  which the blog's sparse edit worked, and which its Gemma control lacked.
- `answers/` is not tracked; `solutions/` should not be given to the model
  under test.
