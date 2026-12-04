"""Summarize unique completed records from the live stream (not a final score)."""
from collections import Counter
import json
from pathlib import Path
import re
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--log', type=Path, default=Path(__file__).resolve().parents[2] / 'outputs/e4b_weight_repair_stream.jsonl')
path = ap.parse_args().log
records = {}; last = ""
for line in path.open():
    text = json.loads(line).get("data", "")
    last = text
    if not text.startswith('{"kind":'):
        continue
    try:
        row = json.loads(text)
    except ValueError:
        # Remote log lines are capped at 400 characters. Only progress fields
        # are extracted here; authoritative full records are downloaded at end.
        row = {k: m.group(1) for k in ("kind", "arm", "task_id")
               if (m := re.search('"' + k + '": "([^"]+)"', text))}
        match = re.search('"resolved": (true|false)', text)
        if not match or len(row) != 3:
            continue
        row["resolved"] = match.group(1) == "true"
    records[row["kind"], row["arm"], row["task_id"]] = row
counts = Counter((r["kind"], r["arm"], bool(r.get("resolved"))) for r in records.values())
print(json.dumps({"counts": {str(k): v for k, v in counts.items()},
    "invalid_gold_controls": [r["task_id"] for r in records.values()
        if r["kind"] == "controls" and r["arm"] == "gold" and not r.get("resolved")],
    "last_log": last[:500], "scope": "Live progress only; incomplete runs are not final scores."}, indent=2))
