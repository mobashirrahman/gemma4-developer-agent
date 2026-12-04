"""Collect one private E4B experiment and summarize only measured results."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_weight_space_failures import analyze, summarize


def comparison(base):
    records = json.loads((base / "records.json").read_text())
    mask = json.loads((base / "fixed_task_mask.json").read_text())
    arms = {}
    for arm in ("unchanged", "edited"):
        rows = [r for r in records if r["kind"] == "inference" and r["arm"] == arm]
        errors = [r["task_id"] for r in rows if r.get("infrastructure_error") or r.get("error")]
        ids = [r["task_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate task results")
        n = len(rows); solved = sum(r.get("resolved") is True for r in rows)
        complete = set(ids) == set(mask) and not errors
        arms[arm] = {"attempts": n, "resolved": solved,
            "complete_resolution_rate": solved / n if n and complete else None,
            "observed_resolution_rate": solved / n if n else None,
            "missing": sorted(set(mask) - set(ids)), "infrastructure_errors": errors}
    index = {(r["arm"], r["task_id"]): r for r in records if r["kind"] == "inference"}
    shared = [t for t in mask if all((a, t) in index for a in arms)]
    wins = sum(index['edited', t].get('resolved') is True and not index['unchanged', t].get('resolved') for t in shared)
    losses = sum(index['unchanged', t].get('resolved') is True and not index['edited', t].get('resolved') for t in shared)
    good = all(v["complete_resolution_rate"] is not None for v in arms.values())
    return {"arms": arms, "fixed_panel_size": len(mask), "paired_tasks": len(shared),
        "wins": wins, "losses": losses,
        "difference": arms["edited"]["complete_resolution_rate"] - arms["unchanged"]["complete_resolution_rate"] if good else None,
        "practice_target_exceeded": arms["edited"]["complete_resolution_rate"] > 0.10 if good else None,
        "public_target_exceeded": None,
        "scope": "Retrospective practice tasks excluded from training. This is not a Kaggle public score."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--folder", type=Path, default=ROOT / "outputs/e4b_weight_repair")
    ap.add_argument("--kernel", default="mdmobashirrahman/gemma-4-e4b-weight-repair")
    ap.add_argument("--out", type=Path, default=ROOT / "research/analysis/e4b_weight_repair_results.json")
    ap.add_argument("--metadata-only", action="store_true", help="Skip large weights and rendered training data")
    args = ap.parse_args()
    if args.download:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
        slug = args.kernel
        status = api.kernels_status(slug).to_dict()
        print(status)
        if status["status"] not in ("COMPLETE", "ERROR", "CANCELLED"):
            log = api.kernels_logs(slug)
            try: log = ''.join(r['data'] for r in json.loads(log))
            except (ValueError, TypeError): pass
            print(log[-5000:])
            return
        api.kernels_output(slug, path=str(args.folder), quiet=True,
            file_pattern=r'^(?!.*(?:\.safetensors$|training\.jsonl$)).*' if args.metadata_only else None)
    base = args.folder / "opus_ws"
    result = {"source": str(args.folder)}
    training = args.folder / "training/report.json"
    if training.exists():
        result["training"] = {k: v for k, v in json.loads(training.read_text()).items() if k != "log"}
    if (base / "records.json").exists():
        result["comparison"] = comparison(base)
        rows = analyze(base, base / "records.json")
        result["failure_taxonomy"] = summarize(rows)
        # The earlier <=30-added-lines counter misses damaging partial rewrites.
        result["large_unbalanced_deletions"] = [
            {k: r[k] for k in ("arm", "task_id", "removed_lines", "added_lines")}
            for r in rows if r["removed_lines"] > 40 and r["added_lines"] * 2 < r["removed_lines"]]
    for filename in ("failure.json", "summary.json"):
        if (base / filename).exists():
            result[filename] = json.loads((base / filename).read_text())
    out = args.out
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
