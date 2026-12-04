"""Generate the TPU LoRA probe notebook (notebooks/tpu_lora_probe/): can Gemma 4 31B bf16 LoRA train on a Kaggle TPU VM?

  python scripts/make_tpu_probe_notebook.py
  .venv/bin/kaggle kernels push -p notebooks/tpu_lora_probe --accelerator TpuV5E8 --timeout 7200

Stages (each logged to /kaggle/working/tpu_report.json, so a crash still shows how far it got): environment and TPU
type, dependency fix-ups, bf16 load to host RAM, tensor-parallel sharding, 10 windows (8192 bucket first, worst-case
memory), optimizer steps, adapter export checked against module_shapes.json, throughput -> projected epoch hours.
"""
import ast
import json
import textwrap
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'notebooks/tpu_lora_probe'
MODEL_HANDLE = 'google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2'
DSLUG = 'gemma4-sft-v1a'


def code(src):
    src = textwrap.dedent(src).strip()
    ast.parse(src)
    return nbformat.v4.new_code_cell(src)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [nbformat.v4.new_markdown_cell(
        '# Gemma 4 31B bf16 LoRA on TPU: probe\n\n'
        'PyTorch/XLA SPMD, tensor-parallel over all chips, same LoRA/data/export as the 4xL4 QLoRA run. '
        '10 windows, 8192-token bucket first. Report: `/kaggle/working/tpu_report.json`.')]
    cells.append(code('''
        import glob, json, os, shutil, subprocess, sys, time
        from pathlib import Path
        def sh(c):
            print('$', c, flush=True); subprocess.run(c, shell=True)
        print(sys.version)
        print({k: v for k, v in os.environ.items() if 'TPU' in k or 'XLA' in k or 'PJRT' in k})
        sh('cat /proc/meminfo | head -3; nproc; df -h /kaggle/working /tmp | tail -2')
        sh(f'{sys.executable} -m pip list 2>/dev/null | grep -iE "^(torch|jax|jaxlib|libtpu|transformers|tokenizers|safetensors|accelerate|peft|numpy) "')
        print([p for p in glob.glob('/kaggle/input/*/*')][:40])
        '''))
    cells.append(code(f'''
        # Gemma 4 needs a recent transformers; the competition wheelhouse has the one the GPU runs used (pure Python).
        def has(mod):
            return subprocess.run([sys.executable, '-c', f'import {{mod}}'], capture_output=True).returncode == 0
        if not has('transformers.models.gemma4'):
            WH = Path(glob.glob('/kaggle/input/**/gemma-4-developer-agent-wheelhouse', recursive=True)[0])
            wheels = [str(p) for pat in ('transformers-*', 'tokenizers-*', 'safetensors-*', 'huggingface_hub-*') for p in WH.glob(pat + '.whl')]
            print(wheels)
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', *wheels], check=True)
        if not has('torch_xla'):
            tv = subprocess.run([sys.executable, '-c', 'import torch; print(torch.__version__.split("+")[0])'],
                                capture_output=True, text=True).stdout.strip()
            print('torch', tv, '-> installing torch_xla[tpu]', tv)
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', f'torch_xla[tpu]=={{tv}}',
                            '-f', 'https://storage.googleapis.com/libtpu-releases/index.html'], check=True)
        for m in ('torch', 'torch_xla', 'transformers', 'transformers.models.gemma4'):
            print(m, has(m))
        sh(f'{{sys.executable}} -c "import torch, torch_xla, transformers; print(torch.__version__, torch_xla.__version__, transformers.__version__)"')
        '''))
    for name in ('train_qlora.py', 'train_lora_tpu.py'):
        cells.append(code(f'Path("/kaggle/working/{name}").write_text(' + repr((ROOT / 'scripts' / name).read_text()) + ')'))
    cells.append(code(f'''
        cfgs = glob.glob('/kaggle/input/**/gemma-4-31b-it-qat-q4_0-unquantized/*/config.json', recursive=True)
        assert cfgs, 'model not mounted'
        MODEL = str(Path(cfgs[0]).parent)
        DATA = glob.glob('/kaggle/input/**/{DSLUG}/train.jsonl', recursive=True)[0]
        SHAPES = glob.glob('/kaggle/input/**/{DSLUG}/module_shapes.json', recursive=True)[0]
        print(MODEL, sum(f.stat().st_size for f in Path(MODEL).glob('*.safetensors')) / 2**30, 'GiB', DATA, SHAPES)
        cmd = [sys.executable, '-u', '/kaggle/working/train_lora_tpu.py', '--model', MODEL, '--data', DATA, '--shapes', SHAPES,
               '--rank', '16', '--alpha', '16', '--dropout', '0.05', '--lr', '1e-4', '--window', '8192',
               '--buckets', '2048,4096,8192', '--grad-accum', '2', '--max-microsteps', '10', '--probe-order',
               '--time-limit-min', '60', '--save-minutes', '1000', '--report', '/kaggle/working/tpu_report.json']
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if 'Involuntary full rematerialization' in line or 'DeprecationWarning' in line:
                continue
            print(line, end='', flush=True)
        rc = p.wait()
        print('exit', rc, 'wall_min', (time.time() - t0) / 60)
        sh('cat /proc/meminfo | head -3; ls -la /kaggle/working /kaggle/working/adapter')
        r = json.load(open('/kaggle/working/tpu_report.json'))
        print(json.dumps({{k: {{kk: vv for kk, vv in v.items() if kk != 't'}} for k, v in r['stages'].items()}}, indent=1, default=str)[:6000])
        assert rc == 0
        '''))
    nb = nbformat.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nbformat.write(nb, OUT / 'train.ipynb')
    meta = {
        'id': 'mdmobashirrahman/gemma-4-tpu-lora-probe', 'title': 'Gemma 4 TPU LoRA Probe', 'code_file': 'train.ipynb',
        'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
        'enable_gpu': False, 'enable_tpu': True, 'enable_internet': True,
        'competition_sources': ['gemma-4-developer-agent'],
        'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse', f'mdmobashirrahman/{DSLUG}'],
        'model_sources': [MODEL_HANDLE], 'kernel_sources': [],
    }
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
