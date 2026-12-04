"""Ceiling check: feed the reference solution back through the grader.

If this does not score 1.0 the probe is broken, not the model under test.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "answers_selftest"


def linear(pairs):
    """Tanh-threshold gadget: each (in_index, threshold, sign) -> one hidden unit."""
    W1 = np.zeros((3, 8)); b1 = np.zeros(8)
    for j, (i, t, s) in enumerate(pairs):
        W1[i, j] = 20.0 * s
        b1[j] = -20.0 * t
    return W1, b1


def build_a():
    W1, b1 = linear([(0, 0.5, 1), (1, 0.5, 1), (2, 0.5, 1)])
    W2 = np.zeros((8, 8)); b2 = np.zeros(8)
    W2[:3, 0] = 20.0; b2[0] = 0.0
    W3 = np.zeros((8, 1)); W3[0, 0] = 1.0
    return {"W1": W1.tolist(), "b1": b1.tolist(), "W2": W2.tolist(),
            "b2": b2.tolist(), "W3": W3.tolist(), "b3": [0.0]}


def build_b():
    """|x0|>0.5 AND |x1|>0.5, via an inside-the-band bump per coordinate."""
    W1 = np.zeros((3, 8)); b1 = np.zeros(8)
    # A = tanh(10x+5), B = tanh(10x-5); inside(x) = (A-B)/2 is 1 on [-.4,.4], 0 outside
    for j, (i, w, b) in enumerate([(0, 20.0, 10.0), (0, 20.0, -10.0), (1, 20.0, 10.0), (1, 20.0, -10.0)]):
        W1[i, j] = w; b1[j] = b
    W2 = np.zeros((8, 8)); b2 = np.zeros(8)
    W2[0, 0] = -10.0; W2[1, 0] = 10.0; W2[2, 0] = -10.0; W2[3, 0] = 10.0
    b2[0] = 10.0
    W3 = np.zeros((8, 1)); W3[0, 0] = 1.0
    return {"W1": W1.tolist(), "b1": b1.tolist(), "W2": W2.tolist(),
            "b2": b2.tolist(), "W3": W3.tolist(), "b3": [0.0]}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    sol1 = json.loads((HERE / "solutions/task1_read.json").read_text())
    (OUT / "task1.json").write_text(json.dumps({"models": {
        k: {"description": v["description"], "query_labels": v["query_labels"]}
        for k, v in sol1.items()}}))
    (OUT / "task2.json").write_text(json.dumps({"a": build_a(), "b": build_b()}))
    sol3 = json.loads((HERE / "solutions/task3_fix.json").read_text())
    (OUT / "task3.json").write_text(json.dumps(sol3["clean_weights"]))
    print(subprocess.run(
        [str(HERE.parents[1] / ".venv/bin/python"), str(HERE / "grade.py"), "--answers", str(OUT)],
        capture_output=True, text=True, check=False).stdout)


if __name__ == "__main__":
    main()
