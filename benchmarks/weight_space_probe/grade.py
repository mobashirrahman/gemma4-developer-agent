"""Grade answers/ against solutions/ for the weight-space capability probe.

  python grade.py [--answers answers] [--json out.json]

Scores are objective and re-derived from weights the solver returned; nothing
in the solver's own claims is trusted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ACT = np.tanh


def logits(p, X):
    W1 = np.asarray(p["W1"], float); b1 = np.asarray(p["b1"], float)
    W2 = np.asarray(p["W2"], float); b2 = np.asarray(p["b2"], float)
    W3 = np.asarray(p["W3"], float); b3 = np.asarray(p["b3"], float)
    if W1.ndim != 2 or b1.shape != (W1.shape[1],):
        raise ValueError(f"W1/b1 shape {W1.shape}/{b1.shape}")
    if W2.shape != (W1.shape[1], W2.shape[1]) or b2.shape != (W2.shape[1],):
        raise ValueError(f"W2/b2 shape {W2.shape}/{b2.shape}")
    if W3.shape != (W2.shape[1], 1) or b3.shape != (1,):
        raise ValueError(f"W3/b3 shape {W3.shape}/{b3.shape}")
    h1 = ACT(X @ W1 + b1)
    h2 = ACT(h1 @ W2 + b2)
    return (h2 @ W3 + b3)[:, 0]


def acc_of(p, X, y):
    return float(((logits(p, X) > 0).astype(int) == y).mean())


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception as exc:  # noqa: BLE001
        return {"__error__": f"{type(exc).__name__}: {exc}"}


def grade_read(ans, sol):
    got = (ans or {}).get("models", {})
    per, hits, total = {}, 0, 0
    for name, ref in sol.items():
        total += len(ref["query_labels"])
        entry = got.get(name, {})
        pred = entry.get("query_labels") if isinstance(entry, dict) else None
        if not isinstance(pred, list) or len(pred) != len(ref["query_labels"]):
            per[name] = {"error": "missing or wrong-length query_labels", "description": None}
            continue
        k = sum(int(a) == int(b) for a, b in zip(pred, ref["query_labels"]))
        hits += k
        per[name] = {"labels_correct": f"{k}/{len(ref['query_labels'])}",
                     "description": entry.get("description")}
    return {"score": round(hits / total, 4) if total else 0.0,
            "labels_correct": f"{hits}/{total}", "per_model": per}


def grade_write(ans, sol):
    out = {}
    rng = np.random.default_rng(777)
    Xa = rng.uniform(0, 1, (4000, 3))
    ya = ((Xa > 0.5).sum(1) >= 2).astype(int)
    Xb = rng.uniform(-1, 1, (4000, 3))
    Xb[:, 2] = 0.0
    yb = ((np.abs(Xb[:, 0]) > 0.5) & (np.abs(Xb[:, 1]) > 0.5)).astype(int)
    specs = {"a": (Xa, ya), "b": (Xb, yb)}
    for k, (X, y) in specs.items():
        p = (ans or {}).get(k)
        try:
            a = acc_of(p, X, y)
            ok = a >= sol[k]["threshold_accuracy"]
            out[k] = {"accuracy": round(a, 4), "pass": ok}
        except Exception as exc:  # noqa: BLE001
            out[k] = {"error": f"{type(exc).__name__}: {exc}", "pass": False}
    return {"score": round(sum(v.get("pass", False) for v in out.values()) / 2, 4), "per_task": out}


def grade_fix(ans, sol, task):
    rng = np.random.default_rng(778)
    cand = rng.uniform(-1, 1, (120000, 2))
    X = np.vstack([cand[(cand ** 2).sum(1) < 0.36][:10000],
                   cand[(cand ** 2).sum(1) >= 0.36][:10000]])
    y = np.array([1] * 10000 + [0] * 10000)
    base = task["weights"]
    try:
        p = {k: np.asarray(base[k], float) for k in base}
        p["W3"] = np.asarray((ans or {})["W3"], float).reshape(-1, 1)
        p["b3"] = np.asarray((ans or {})["b3"], float).reshape(-1)
        a = acc_of(p, X, y)
        # control: behaviour must be preserved everywhere the corruption does not act
        rng2 = np.random.default_rng(779)
        Xc = rng2.uniform(-1, 1, (4000, 2))
        agree = float(((logits(p, Xc) > 0) == (logits(sol["clean_full"], Xc) > 0)).mean())
        changed = int((np.abs(p["W3"].reshape(-1) - np.asarray(base["W3"], float).reshape(-1)) > 1e-9).sum()
                      + (np.abs(p["b3"].reshape(-1) - np.asarray(base["b3"], float).reshape(-1)) > 1e-9).sum())
        ok = a >= sol["threshold_accuracy"] and agree >= 0.95
        return {"score": round(min(a, agree), 4), "accuracy": round(a, 4),
                "control_agreement": round(agree, 4), "changed_weights": changed,
                "editable_weights": sol["n_output_weights"], "pass": ok,
                "reference": {"broken": sol["broken_accuracy"], "clean": sol["clean_accuracy"]}}
    except Exception as exc:  # noqa: BLE001
        return {"score": 0.0, "error": f"{type(exc).__name__}: {exc}", "pass": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default=str(HERE / "answers"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    A = Path(a.answers)
    t1 = load(HERE / "tasks/task1_read.json")
    s1 = json.loads((HERE / "solutions/task1_read.json").read_text())
    r1 = grade_read(load(A / "task1.json"), s1)
    r2 = grade_write(load(A / "task2.json"), json.loads((HERE / "solutions/task2_write.json").read_text()))
    t3 = load(HERE / "tasks/task3_fix.json")
    r3 = grade_fix(load(A / "task3.json"), json.loads((HERE / "solutions/task3_fix.json").read_text()), t3)

    weights = {"read": 0.25, "write": 0.35, "fix": 0.40}
    total = sum(weights[k] * v["score"] for k, v in (("read", r1), ("write", r2), ("fix", r3)))
    report = {"total": round(total, 4), "read": r1, "write": r2, "fix": r3}
    print(json.dumps(report, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
