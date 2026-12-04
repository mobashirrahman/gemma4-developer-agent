"""T1: train four E4B LoRA adapters in parallel on Kaggle 4xL4 (one job per GPU), docs/e4b_lora_plan_20261128.md s4.

  GPU0 fA (eval fastapi) | GPU1 fB (eval rich) | GPU2 all (ship candidate) | GPU3 fA_mix (teacher-mix variant)
Data: private dataset mdmobashirrahman/gemma4-e4b-self-sft-v1 (hash-checked against data/sft/e4b_self/manifest.json).

  .venv/bin/python scripts/e4b/make_lora_train_notebook.py
  .venv/bin/kaggle kernels push -p notebooks/e4b_lora_train --accelerator NvidiaL4 --timeout 14400
"""
from __future__ import annotations

import ast, json, sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from make_adapter_check_notebook import CELLS, code  # noqa: E402

OUT = ROOT / 'notebooks/e4b_lora_train'
DATASET = 'mdmobashirrahman/gemma4-e4b-self-sft-v1'
JOBS = ['fA', 'fB', 'all', 'fA_mix']
TRAIN_ARGS = ['--rank', '16', '--alpha', '16', '--lr', '1e-4', '--epochs', '2', '--minutes', '165']


def main():
    man = json.loads((ROOT / 'data/sft/e4b_self/manifest.json').read_text())
    hashes = {k: man['files'][k]['sha256'] for k in JOBS}
    sources = {'scripts/train_qlora.py': (ROOT / 'scripts/train_qlora.py').read_text(),
               'scripts/opus_ws/load_e2b.py': (ROOT / 'scripts/opus_ws/load_e2b.py').read_text(),
               'scripts/e4b/train_lora.py': (ROOT / 'scripts/e4b/train_lora.py').read_text(),
               'scripts/e4b/protocol.py': (ROOT / 'scripts/e4b/protocol.py').read_text()}
    install = CELLS['install'].replace(
        "WHEELHOUSE_DIR = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')",
        "WHEELHOUSE_DIR = next(p for p in Path('/kaggle/input').glob('**/gemma-4-developer-agent-wheelhouse') if list(p.glob('*.whl')))")
    setup = f'''
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
for name, source in {sources!r}.items():
    p = Path('/kaggle/working') / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(source)
HASHES = {hashes!r}
DATA = {{}}
for _ in range(40):
    found = {{p.stem: p for p in Path('/kaggle/input').glob('**/*.jsonl') if p.stem in HASHES}}
    if len(found) == len(HASHES):
        break
    time.sleep(3)
for k, h in HASHES.items():
    assert k in found, (k, sorted(str(p) for p in Path('/kaggle/input').glob('**/*.jsonl')))
    assert hashlib.sha256(found[k].read_bytes()).hexdigest() == h, ('stale dataset mount', k)
    DATA[k] = found[k]
MODEL_NAME = 'gemma-4-e4b-it-qat-w4a16-ct'
MODEL_PATH = next(Path('/kaggle/input').glob('**/' + MODEL_NAME + '/**/config.json')).parent
import torch
assert torch.cuda.device_count() == 4, torch.cuda.device_count()
print('data ok', {{k: str(v) for k, v in DATA.items()}}, 'model', MODEL_PATH, flush=True)
'''
    train = f'''
JOBS = {JOBS!r}
ARGS = {TRAIN_ARGS!r}
procs = {{}}
for gpu, name in enumerate(JOBS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    log = open(f'/kaggle/working/train_{{name}}.log', 'w')
    cmd = [sys.executable, '-u', '/kaggle/working/scripts/e4b/train_lora.py', '--model', str(MODEL_PATH),
           '--data', str(DATA[name]), '--out', f'/kaggle/working/lora/{{name}}', *ARGS]
    procs[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log)
    print('started', name, 'on GPU', gpu, flush=True)
    time.sleep(180)  # stagger checkpoint dequantisation
t0 = time.monotonic()
while any(p.poll() is None for p, _ in procs.values()) and time.monotonic() - t0 < 11.5 * 3600:
    time.sleep(300)
    for name, (p, _) in procs.items():
        tail = Path(f'/kaggle/working/train_{{name}}.log').read_text().strip().splitlines()[-1:] or ['']
        print(f'{{(time.monotonic()-t0)/60:6.1f}} min', name, p.poll(), tail[0][:160], flush=True)
SUMMARY = {{}}
for name, (p, log) in procs.items():
    if p.poll() is None:
        p.kill(); p.wait()
    log.close()
    rep = Path(f'/kaggle/working/lora/{{name}}/report.json')
    if not rep.exists():
        SUMMARY[name] = {{'returncode': p.returncode, 'error': Path(f'/kaggle/working/train_{{name}}.log').read_text()[-3000:]}}
        continue
    r = json.loads(rep.read_text())
    b, a = r['validation_mean_before'], r['validation_mean_after']
    SUMMARY[name] = {{'returncode': p.returncode, 'windows': r['completed_windows'], 'steps': r['steps'],
                     'modules': r['modules'], 'val_before': b, 'val_after': a, 'val_drop': 1 - a / b,
                     'peak_gpu_gib': r['peak_gpu_gib'], 'minutes': r['seconds'] / 60,
                     'sane': r['modules'] == 258 and 0.05 <= 1 - a / b <= 0.60}}
Path('/kaggle/working/summary.json').write_text(json.dumps(SUMMARY, indent=1))
print(json.dumps(SUMMARY, indent=1), flush=True)
'''
    cells = [nbformat.v4.new_markdown_cell(
        '# E4B self-distillation LoRA (T1)\n\nFour rank-16 adapters trained in parallel on the dequantized official '
        'E4B QAT language model, one per L4: fA, fB (repo cross-fit folds), all (ship candidate), fA_mix '
        '(teacher-mix variant). No competition submission.'),
        code(CELLS['env']), code(install), code(setup), code(train)]
    for c in cells:
        if c.cell_type == 'code':
            ast.parse(c.source)
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(nbformat.v4.new_notebook(cells=cells, metadata={'kernelspec': {
        'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}), OUT / 'train.ipynb')
    assert (OUT / 'train.ipynb').stat().st_size < 1_000_000
    meta = json.loads((ROOT / 'notebooks/opus_ws_e4b-base-v2/kernel-metadata.json').read_text())
    meta.update(id='mdmobashirrahman/gemma-4-e4b-lora-train', title='Gemma 4 E4B LoRA Train', code_file='train.ipynb')
    meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {DATASET})
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('wrote', OUT, meta['dataset_sources'], meta['model_sources'])


if __name__ == '__main__':
    main()
