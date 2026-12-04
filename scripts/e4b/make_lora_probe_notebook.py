"""K0: E4B LoRA serving check on the current official wheelhouse (Kaggle 4xL4, official vLLM route).

Reuses the 31B adapter check cells (scripts/make_adapter_check_notebook.py) with the E4B QAT checkpoint, rank-16
synthetic adapters (the planned training rank) and the scorer's flags (--max-loras 8 --max-lora-rank 128).

  .venv/bin/python scripts/e4b/make_lora_probe_notebook.py
  .venv/bin/kaggle kernels push -p notebooks/e4b_lora_probe --accelerator NvidiaL4 --timeout 5400
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import make_adapter_check_notebook as base  # noqa: E402

OUT = ROOT / 'notebooks/e4b_lora_probe'
E4B = 'gemma-4-e4b-it-qat-w4a16-ct'

INTRO = """# E4B LoRA serving check (K0)

Private, offline, gemma-4-e4b-it-qat-w4a16-ct on L4x4 through the official route (`adk_submission.VllmServer` +
`discover_adapters`, TP4, `--max-loras 8 --max-lora-rank 128`). Synthetic untrained rank-16 adapters on all
language-model projections: `probe_zero` (B=0, must match base), `probe_small`, `probe_strong` (must change output).
Phase A serves base without adapters, phase B with the three adapters, then the official compiler compiles a
submission that declares `adapter: probe_small`. Go/no-go for the E4B LoRA track."""


def swap(src: str) -> str:
    out = src.replace('gemma-4-31b-it-qat-w4a16-ct', E4B)
    out = out.replace('RANK, ALPHA = 8, 16', 'RANK, ALPHA = 16, 16')
    out = out.replace("OUT = Path('/kaggle/working/adapter_serving_check')", "OUT = Path('/kaggle/working/e4b_lora_probe')")
    out = out.replace("Path('/tmp/adapter_check')", "Path('/tmp/e4b_lora_probe')")
    return out


def sample_files() -> dict[str, str]:
    files = base.sample_files()
    files = {k: v.replace('gemma-4-31b-it-qat-w4a16-ct', E4B) for k, v in files.items()}
    assert files['agent.yaml'].count(f'model: {E4B}') == 1
    assert not any('31b' in v for v in files.values()), [k for k, v in files.items() if '31b' in v]
    return files


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [nbformat.v4.new_markdown_cell(INTRO)]
    for key in ['env', 'install', 'adapters', 'helpers', 'compile', 'phaseA', 'phaseB', 'compare']:
        src = swap(base.CELLS[key]).replace('__FILES__', repr(sample_files()))
        assert '31b' not in src.lower() or key == 'install', key
        cells.append(base.code(src))
    nb = nbformat.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nbformat.write(nb, OUT / 'probe.ipynb')
    meta = json.loads((ROOT / 'notebooks/opus_ws_e4b-base-v2/kernel-metadata.json').read_text())
    meta.update({'id': 'mdmobashirrahman/gemma-4-e4b-lora-probe', 'title': 'Gemma 4 E4B LoRA Probe',
                 'code_file': 'probe.ipynb'})
    assert meta['model_sources'] == [f'google/gemma-4/Other/{E4B}/2'], meta['model_sources']
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
