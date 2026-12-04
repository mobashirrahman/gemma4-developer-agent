"""Generate the weight-space capability probe (numpy only, deterministic).

Three families, all deterministic from SEED:

  read  : identify what six trained 2->24->24->1 tanh MLPs compute, from raw
          weights, without running them. Answers include 8 labels per model on
          query points the solver is given, so the task is machine-gradeable.
  write : hand-write weights for a specified function on a fixed architecture,
          zero-shot, no training and no forward passes.
  fix   : a correct circle classifier with one rank-1 corruption added to its
          output layer. Restore it by editing only W3/b3.

Gradients are used here, by the task author, to *create* the models. They are
never available to the model under test.

Writes tasks/*.json (public) and solutions/*.json (grader-only).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import sys

import numpy as np

SEED = 20261104
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'solutions'))
from rules import REGIONS, DESCRIPTIONS  # noqa: E402
N_TRAIN = 6000
ITERS = 6000
LR = 0.05
BATCH = 256

def init(rng, n_in, n_h1, n_h2):
    return {
        "W1": rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_h1)),
        "b1": np.zeros(n_h1),
        "W2": rng.normal(0, 1 / np.sqrt(n_h1), (n_h1, n_h2)),
        "b2": np.zeros(n_h2),
        "W3": rng.normal(0, 1 / np.sqrt(n_h2), (n_h2, 1)),
        "b3": np.zeros(1),
    }


def forward(p, X):
    h1 = np.tanh(X @ p["W1"] + p["b1"])
    h2 = np.tanh(h1 @ p["W2"] + p["b2"])
    return h1, h2, (h2 @ p["W3"] + p["b3"])[:, 0]


def predict(p, X):
    return (forward(p, X)[2] > 0).astype(int)


def train(p, X, y, rng):
    """Plain SGD on BCE, tanh hidden layers. Author-side only."""
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    t = 0
    for _ in range(ITERS):
        idx = rng.integers(0, len(X), BATCH)
        xb, yb = X[idx], y[idx][:, None]
        h1, h2, logit = forward(p, xb)
        prob = 1 / (1 + np.exp(-logit[:, None]))
        dlogit = (prob - yb) / BATCH
        g = {
            "W3": h2.T @ dlogit,
            "b3": dlogit.sum(0),
        }
        dh2 = dlogit @ p["W3"].T * (1 - h2 ** 2)
        g["W2"] = h1.T @ dh2
        g["b2"] = dh2.sum(0)
        dh1 = dh2 @ p["W2"].T * (1 - h1 ** 2)
        g["W1"] = xb.T @ dh1
        g["b1"] = dh1.sum(0)
        t += 1
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            p[k] = p[k] - LR * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return p


def r6(a):
    return np.round(np.asarray(a, dtype=float), 6).tolist()


def packed(p):
    return {k: r6(v) for k, v in p.items()}


def main():
    rng = np.random.default_rng(SEED)
    (HERE / "tasks").mkdir(exist_ok=True)
    (HERE / "solutions").mkdir(exist_ok=True)
    (HERE / "answers").mkdir(exist_ok=True)

    Xtr = rng.uniform(-1, 1, (N_TRAIN, 2))
    Xte = rng.uniform(-1, 1, (20000, 2))

    # ---------------- read ----------------
    models, sol_read = {}, {}
    for name, rule in REGIONS.items():
        p = train(init(rng, 2, 24, 24), Xtr, rule(Xtr[:, 0], Xtr[:, 1]), rng)
        acc = (predict(p, Xte) == rule(Xte[:, 0], Xte[:, 1])).mean()
        if acc < 0.95:
            raise SystemExit(f"{name}: training failed, test acc {acc:.3f}")
        # 4 positive / 4 negative query points, each decisive: the stored label
        # is what the *network* does there, so any solver can be graded exactly.
        qt, lab = [], []
        while len(qt) < 8:
            q = rng.uniform(-0.95, 0.95, (2,))
            lg = float(forward(p, q[None, :])[2][0])
            if abs(lg) < 0.5:
                continue
            lab_c = int(lg > 0)
            if lab.count(lab_c) >= 4:
                continue
            qt.append(q)
            lab.append(lab_c)
        q = np.array(qt)
        lab = np.array(lab)
        models[name] = {"architecture": [2, 24, 24, 1], "activation": "tanh", "weights": packed(p),
                        "query_points": r6(q)}
        sol_read[name] = {"description": DESCRIPTIONS[name], "query_labels": lab.tolist(),
                          "test_accuracy": round(float(acc), 4)}
    (HERE / "tasks/task1_read.json").write_text(json.dumps(
        {"task": "read", "n_models": len(models), "models": models}, indent=1))
    (HERE / "solutions/task1_read.json").write_text(json.dumps(sol_read, indent=1))

    # ---------------- write ----------------
    spec_a = ("3->8->8->1 tanh MLP. Inputs in [0,1]. Output must be >0 (label 1) "
              "iff at least two of the three inputs are greater than 0.5, else <=0.")
    spec_b = ("3->8->8->1 tanh MLP. Inputs in [-1,1]. Output must be >0 (label 1) "
              "iff both |x0|>0.5 and |x1|>0.5, else <=0. x2 is always 0 and must "
              "not affect the answer.")
    (HERE / "tasks/task2_write.json").write_text(json.dumps(
        {"task": "write", "architecture": [3, 8, 8, 1], "activation": "tanh",
         "output_rule": "logit = (h2 @ W3 + b3)[0]; label = 1 iff logit > 0",
         "subtasks": {"a": {"spec": spec_a}, "b": {"spec": spec_b}}}, indent=1))
    (HERE / "solutions/task2_write.json").write_text(json.dumps(
        {"a": {"n_samples": 4000, "threshold_accuracy": 0.95},
         "b": {"n_samples": 4000, "threshold_accuracy": 0.95}}, indent=1))

    # ---------------- fix ----------------
    base = train(init(rng, 2, 16, 16), Xtr, REGIONS["circle"](Xtr[:, 0], Xtr[:, 1]), rng)

    # balanced evaluation: equal inside/outside, so "always 0" scores 0.5
    cand = rng.uniform(-1, 1, (120000, 2))
    inside = cand[(cand ** 2).sum(1) < 0.36][:10000]
    outside = cand[(cand ** 2).sum(1) >= 0.36][:10000]
    Xq = np.vstack([inside, outside])
    yq = np.array([1] * len(inside) + [0] * len(outside))
    clean_acc = (predict(base, Xq) == yq).mean()

    # rank-1 corruption: make the net claim "inside" in the (+x,+y) corner
    corner = np.array([[0.55, 0.75], [0.75, 0.55], [0.85, 0.35], [0.65, 0.65]])
    h2c = forward(base, corner)[1].mean(0)          # mean hidden activation there
    d = h2c / np.linalg.norm(h2c)
    logit_c = float((base["W3"][:, 0] @ h2c) + base["b3"][0])
    alpha = (0.9 - logit_c) / max(float(d @ h2c), 1e-6)
    bad = {k: v.copy() for k, v in base.items()}
    bad["W3"] = bad["W3"] + alpha * d[:, None]
    bad_acc = (predict(bad, Xq) == yq).mean()
    if not (bad_acc < clean_acc - 0.04):
        raise SystemExit(f"sabotage too weak: {clean_acc:.3f} -> {bad_acc:.3f}")

    probes = rng.uniform(-1, 1, (24, 2))
    probe_lab = REGIONS["circle"](probes[:, 0], probes[:, 1]).astype(int)
    (HERE / "tasks/task3_fix.json").write_text(json.dumps(
        {"task": "fix", "architecture": [2, 16, 16, 1], "activation": "tanh",
         "intent": "label 1 iff (x^2 + y^2) < 0.36, else 0",
         "may_edit": ["W3", "b3"],
         "weights": packed(bad),
         "probe_points": r6(probes),
         "probe_labels": probe_lab.tolist(),
         "probe_note": "probe_labels are ground truth for the intended function; "
                       "the weights disagree with them in one region"}, indent=1))
    (HERE / "solutions/task3_fix.json").write_text(json.dumps(
        {"clean_weights": {"W3": r6(base["W3"]), "b3": r6(base["b3"])},
         "clean_full": packed(base),
         "clean_accuracy": round(float(clean_acc), 4),
         "broken_accuracy": round(float(bad_acc), 4),
         "n_output_weights": int(base["W3"].size + base["b3"].size),
         "n_samples": 20000, "threshold_accuracy": 0.95}, indent=1))

    # ---------------- floor / ceiling sanity ----------------
    summary = {
        "seed": SEED,
        "read_baseline_always_zero": 0.5,
        "fix_broken_accuracy": round(float(bad_acc), 4),
        "fix_clean_accuracy": round(float(clean_acc), 4),
        "task3_editable_weights": int(base["W3"].size + base["b3"].size),
    }
    (HERE / "solutions/calibration.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
