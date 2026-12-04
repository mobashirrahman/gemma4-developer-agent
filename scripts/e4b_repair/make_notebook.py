"""Build a private E4B weight-training and paired-resolution experiment."""
import ast
import base64
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys

import nbformat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from make_adapter_check_notebook import CELLS, code


def split_rows(rows, panel):
    # Exclude panel IDs in metadata and rendered text, not just the ID column.
    kept = []; excluded = []
    for row in rows:
        if row["task_id"] in panel or any(t in row["text"] for t in panel):
            excluded.append(row["id"])
            continue
        split = "validation" if int(hashlib.sha256(row["task_id"].encode()).hexdigest()[:8], 16) % 10 == 0 else "train"
        kept.append({k: row[k] for k in ("id", "task_id", "source", "text", "train_spans")} | {"split": split})
    train_ids = {r["task_id"] for r in kept if r["split"] == "train"}
    val_ids = {r["task_id"] for r in kept if r["split"] == "validation"}
    assert not train_ids & val_ids and not (train_ids | val_ids) & set(panel)
    # Check identical rendered examples do not cross the split.
    train_text = {hashlib.sha256(r["text"].encode()).hexdigest() for r in kept if r["split"] == "train"}
    assert not any(hashlib.sha256(r["text"].encode()).hexdigest() in train_text for r in kept if r["split"] == "validation")
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept).encode()
    manifest = {"source": "data/sft/v1_B/train.jsonl", "excluded_rows": excluded,
        "excluded_panel": panel, "splits": dict(Counter(r["split"] for r in kept)),
        "sources": dict(Counter(r["source"] for r in kept)), "data_sha256": hashlib.sha256(raw).hexdigest(),
        "train_validation_task_overlap": 0, "training_practice_panel_task_overlap": 0,
        "scope": "Task-disjoint split; repositories overlap. Panel is retrospective practice, not a fresh heldout test."}
    return raw, manifest


def prepare_data(panel):
    raw, manifest = split_rows([json.loads(line) for line in (ROOT / "data/sft/v1_B/train.jsonl").open()], panel)
    rows = [json.loads(line) for line in raw.splitlines()]
    train = [r for r in rows if r["split"] == "train"]
    random.Random(20261105).shuffle(train)
    val = sorted((r for r in rows if r["split"] == "validation"), key=lambda r: r["id"])
    selected = train[:160] + val[:6]
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected).encode()
    manifest["pool_splits"] = manifest["splits"]
    manifest["splits"] = dict(Counter(r["split"] for r in selected))
    manifest["sources"] = dict(Counter(r["source"] for r in selected))
    manifest["data_sha256"] = hashlib.sha256(raw).hexdigest()
    return raw, manifest


def main():
    out = ROOT / "notebooks/e4b_weight_repair"; out.mkdir(exist_ok=True)
    panel = json.loads((ROOT / "outputs/opus_ws/e4b_base_v2_run.json").read_text())["panel"]
    data, manifest = prepare_data(panel)
    cfg = json.loads((ROOT / "configs/weight_space_e2b_v2.json").read_text())
    model = "gemma-4-e4b-it-qat-w4a16-ct"
    files = {k: v.replace(cfg["model"], model) for k, v in cfg["agent_files"].items()}
    sources = {"scripts/train_qlora.py": (ROOT / "scripts/train_qlora.py").read_text(),
        "scripts/opus_ws/load_e2b.py": (ROOT / "scripts/opus_ws/load_e2b.py").read_text(),
        "scripts/e4b_repair/train.py": (ROOT / "scripts/e4b_repair/train.py").read_text(),
        "scripts/e4b_repair/test_train.py": (ROOT / "scripts/e4b_repair/test_train.py").read_text()}
    setup = f'''import base64, gzip, hashlib, json, os, subprocess, sys
from collections import Counter
from pathlib import Path
for name, source in {sources!r}.items():
    p = Path('/kaggle/working') / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(source)
raw = gzip.decompress(base64.b64decode({base64.b64encode(gzip.compress(data, mtime=0)).decode()!r}))
assert hashlib.sha256(raw).hexdigest() == {manifest['data_sha256']!r}
Path('/kaggle/working/training.jsonl').write_bytes(raw)
Path('/kaggle/working/data_manifest.json').write_text(json.dumps({manifest!r}, indent=2))
MODEL_NAME = {model!r}
MODEL_PATH = next(Path('/kaggle/input').glob('**/' + MODEL_NAME + '/**/config.json')).parent
assert MODEL_PATH.exists(), MODEL_PATH
AGENT_MODEL = MODEL_NAME
AGENT_FILES = {files!r}
PANEL = {panel!r}
PROBE = None
'''
    train = '''
subprocess.run([sys.executable, '/kaggle/working/scripts/e4b_repair/test_train.py'], check=True)
import threading
with open('/kaggle/working/training.log', 'w') as log:
    cmd = [sys.executable, '-u', '/kaggle/working/scripts/e4b_repair/train.py',
           '--model', str(MODEL_PATH), '--data', '/kaggle/working/training.jsonl',
           '--out', '/kaggle/working/training', '--max-windows', '160', '--minutes', '40']
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    def forward_log():
        for line in process.stdout:
            log.write(line); log.flush(); print(line, end='', flush=True)
    reader = threading.Thread(target=forward_log); reader.start()
    try:
        result = process.wait(timeout=3300)
    finally:
        if process.poll() is None:
            process.kill(); process.wait()
        reader.join()
assert result == 0, result
report = json.loads(Path('/kaggle/working/training/report.json').read_text())
print({k:v for k,v in report.items() if k != 'log'}, flush=True)
assert report['validation_mean_after'] <= report['validation_mean_before'] * 1.1, 'NLL regression; stop before resolution evaluation'
adapter = Path('/kaggle/working/training/candidate')
ENCODED = {p.name: base64.b64encode(p.read_bytes()).decode() for p in adapter.iterdir()
           if p.name in ('adapter_config.json', 'adapter_model.safetensors')}
'''
    payload = (ROOT / "scripts/opus_ws/remote_paired.py").read_text().replace("TIME_CAP_SECONDS", str(10500))
    payload = payload.replace("DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')",
        "DATA_DIR = next(Path('/kaggle/input').glob('**/gemma-4-developer-agent/tasks.jsonl')).parent")
    payload = payload.replace("MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other') / MODEL_NAME / '2'",
        "MODEL_PATH = next(Path('/kaggle/input').glob('**/' + MODEL_NAME + '/**/config.json')).parent")
    before, rest = payload.split("    stage = 'probes'", 1)
    _, after = rest.split("    stage = 'paired'", 1)
    # SFT is a broader intervention than the old single-quote direction; measure
    # transport without requiring that specific unrelated mechanism to change.
    probes = '''    stage = 'probes'
    sanity = {m: [chat(m, p) for p in SANITY] for m in (str(MODEL_PATH), 'zero', 'edited')}
    wj(OUT / 'official_sanity.json', sanity)
    assert sanity[str(MODEL_PATH)] == sanity['zero'], 'zero-adapter transport changed baseline'
    transport = []
    for p in SANITY:
        rows = {}
        for m in (str(MODEL_PATH), 'zero', 'edited'):
            rows[m] = post('/v1/completions', {'model': m, 'prompt': p, 'max_tokens': 1,
                'temperature': 0, 'logprobs': 20, 'seed': 3407})['choices'][0]['logprobs']
        transport.append(rows)
    wj(OUT / 'official_transport.json', transport)
    assert all(r[str(MODEL_PATH)] == r['zero'] for r in transport), 'zero logits drift'
    assert any(r[str(MODEL_PATH)] != r['edited'] for r in transport), 'adapter has no measured effect'
    stage = 'paired' '''
    payload = before + probes.rstrip() + after
    # Reserve enough wall time for BOTH arms; never intentionally leave a half pair.
    payload = payload.replace("time.monotonic() - SESSION_STARTED > TIME_CAP:",
                              "time.monotonic() - SESSION_STARTED > TIME_CAP - 1200:")
    install = CELLS["install"].replace("WHEELHOUSE_DIR = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')",
        "WHEELHOUSE_DIR = next(p for p in Path('/kaggle/input').glob('**/gemma-4-developer-agent-wheelhouse') if list(p.glob('*.whl')))")
    cells = [nbformat.v4.new_markdown_cell("# E4B weight repair: task-disjoint SFT and paired practice evaluation\n\n"
        "Rank-8 LoRA on the exact dequantized official E4B QAT language model. "
        "Same v2 prompt and task panel in both evaluation arms. No competition submission."),
        code(CELLS["env"]), code(install), code(setup), code(train), code(payload)]
    for cell in cells:
        if cell.cell_type == "code": ast.parse(cell.source)
    nbformat.write(nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"}}), out / "experiment.ipynb")
    meta = json.loads((ROOT / "notebooks/opus_ws_e4b-base-v2/kernel-metadata.json").read_text())
    meta.update(id="mdmobashirrahman/gemma-4-e4b-weight-repair", title="Gemma 4 E4B Weight Repair")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest["source_sha256"] = {n: hashlib.sha256(s.encode()).hexdigest() for n, s in sources.items()}
    manifest["prompt_sha256"] = hashlib.sha256(files["prompts/system.md"].encode()).hexdigest()
    manifest["notebook_sha256"] = hashlib.sha256((out / "experiment.ipynb").read_bytes()).hexdigest()
    assert (out / "experiment.ipynb").stat().st_size < 1_000_000, 'Kaggle notebook source limit'
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(out, "splits", manifest["splits"], "excluded", len(manifest["excluded_rows"]))


if __name__ == "__main__":
    main()
