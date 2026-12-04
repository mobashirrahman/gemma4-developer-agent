"""Reconnect the read-only Kaggle log stream and avoid duplicate events."""
import json
from pathlib import Path
import time
import argparse
from kaggle.api.kaggle_api_extended import KaggleApi

ap = argparse.ArgumentParser()
ap.add_argument('--kernel', default='mdmobashirrahman/gemma-4-e4b-weight-repair')
ap.add_argument('--log', type=Path, default=Path(__file__).resolve().parents[2] / 'outputs/e4b_weight_repair_stream.jsonl')
args = ap.parse_args()
api = KaggleApi(); api.authenticate()
slug = args.kernel
seen = set()
path = args.log
if path.exists():
    for line in path.read_text().splitlines():
        try:
            event = json.loads(line)
            seen.add((event.get("time"), event.get("stream_name"), event.get("data")))
        except ValueError:
            pass
with path.open("a") as log:
    while True:
        try:
            for event in api.kernels_logs_stream(slug):
                key = (event.get("time"), event.get("stream_name"), event.get("data"))
                if key in seen:
                    continue
                seen.add(key)
                log.write(json.dumps(event) + "\n"); log.flush()
                print(event.get("data", ""), end="", flush=True)
        except Exception as error:
            print("Log connection ended:", type(error).__name__, flush=True)
        status = api.kernels_status(slug).to_dict()["status"]
        print("KERNEL_STATUS", status, flush=True)
        if status in ("COMPLETE", "ERROR", "CANCELLED"):
            break
        time.sleep(10)
