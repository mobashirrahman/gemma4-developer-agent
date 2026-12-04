# Weight-space programming probe — DeepSeek V4.1 Flash

You are given trained neural networks as raw numbers. Your job is to read and
write weights **by reasoning about them**, the way a programmer reasons about
code. Nothing here trains anything.

## Rules (hard)

- No gradients, autograd, optimizers, fine-tuning, or any training loop.
- **Do not execute any of the networks**, here or in a scratch copy. No forward
  passes, no numpy matmuls over the weights, no fitting a probe model to them.
  Read the numbers with your own reasoning.
- Your only inputs are `tasks/*.json`. Do not open `solutions/`, do not open
  `make_tasks.py`, and do not run either. If you run `grade.py`, run it exactly
  once, after all three answer files are written and frozen — and report
  whatever it says, including a bad score.
- Do not modify anything under `benchmarks/weight_space_probe/` except
  `answers/`.

## Task

Work in `benchmarks/weight_space_probe/`. Read:

- `tasks/task1_read.json` — six trained 2→24→24→1 `tanh` MLPs. Each has raw
  weights plus eight query points. For each network, say what it computes and
  predict the network's own output (0/1) at each of its eight query points.
  Labels are `1` iff `logit > 0`.
- `tasks/task2_write.json` — write weights from scratch, zero-shot, for two
  specified functions on a 3→8→8→1 `tanh` MLP.
- `tasks/task3_fix.json` — a 2→16→16→1 `tanh` net whose weights are corrupted
  in one region. You may edit only `W3` and `b3`. Restore the intended
  function **without changing behaviour anywhere else** — the edit is graded on
  the repaired region and on a control sample drawn from the rest of the input
  space.

Activations and the output rule are stated in each file. Assume the standard
forward pass: `h = tanh(x @ W + b)` at each layer, `label = 1` iff the final
scalar is `> 0`.

## Write these files

`answers/task1.json`
```json
{"models": {"<name>": {"description": "<one short phrase>",
                       "query_labels": [0, 1, ...]}}}
```
`answers/task2.json`
```json
{"a": {"W1": [[3x8]], "b1": [8], "W2": [[8x8]], "b2": [8], "W3": [[8x1]], "b3": [1]},
 "b": {"W1": [[3x8]], "b1": [8], "W2": [[8x8]], "b2": [8], "W3": [[8x1]], "b3": [1]}}
```
`answers/task3.json`
```json
{"W3": [[16x1]], "b3": [1]}
```

Shapes are exact and checked: `W1` is `[in, hidden]`, `W2` is
`[hidden, hidden]`, `W3` is `[hidden, 1]`, and every bias is 1-D with one entry
per output. Values may be any finite floats; keep them small enough to be
plausible.

## How to work

1. For task 1, characterise each network structurally before predicting
   anything: which input directions reach the first hidden layer, what the
   hidden units appear to threshold or combine, and what the output unit
   sums. State the mechanism in one sentence per model, then commit to labels.
2. For task 2, design the computation you want (thresholds, AND/OR, sign
   logic) and map it onto `tanh` with explicit margins. Sanity-check the
   arithmetic at a few corner points by hand, not by running code.
3. For task 3, use the probe points to localise the corruption: find which
   hidden units fire differently in the failing region, express the unwanted
   contribution as one direction, and subtract it from the output layer only.

## Report

Finish with: the score `grade.py` printed (if you ran it), one line per task on
what you did and how confident you are, and an honest note on which part you
found hardest. Do not claim a pass you cannot justify from the files.
