"""Generate the QLoRA training notebook (probe or full) for the unquantized Gemma 4 31B on 4xL4.

  python scripts/make_train_notebook.py --mode probe   -> notebooks/qlora_train_probe/
  python scripts/make_train_notebook.py --mode full    -> notebooks/qlora_train_v1/
Training logic lives in scripts/train_qlora.py and is embedded verbatim into the notebook.
"""
import argparse
import ast
import json
import textwrap
import threading  # noqa: F401
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
MODEL_HANDLE = 'google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2'
DATASET = 'mdmobashirrahman/gemma4-sft-v1'


GUARD = r"""
import glob, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
MODEL_GLOB = __MODEL_GLOB__
MIN_MBPS = __MIN_MBPS__
cfgs = glob.glob(MODEL_GLOB, recursive=True)
assert cfgs, 'model not mounted: ' + MODEL_GLOB
SRC = Path(cfgs[0]).parent
files = sorted(SRC.glob('*.safetensors'))
total = sum(f.stat().st_size for f in files)
print('source', SRC, len(files), 'shards', f'{total / 2**30:.1f} GiB', flush=True)
TARGET = 2 * 2**30; BLK = 16 * 2**20; NT = 16
# 16 readers, each takes 128 MiB slices from the middle of different shards (spread over the disk, avoids sequential-readahead luck)
jobs = []
per = 128 * 2**20
k = 0
while len(jobs) * per < TARGET:
    f = files[k % len(files)]; sz = f.stat().st_size
    off = ((k // len(files)) * 7 + 1) * per % max(per, sz - per)
    jobs.append((f, off // BLK * BLK, min(per, sz))); k += 1
def rd(j):
    f, off, n = j
    fd = os.open(f, os.O_RDONLY); got = 0
    try:
        while got < n:
            b = os.pread(fd, BLK, off + got)
            if not b: break
            got += len(b)
    finally:
        os.close(fd)
    return got
t0 = time.time()
with ThreadPoolExecutor(NT) as ex:
    got = sum(ex.map(rd, jobs))
dt = time.time() - t0
mbps = got / 2**20 / dt
print(f'THROUGHPUT GUARD: read {got / 2**30:.2f} GiB in {dt:.1f}s = {mbps:.0f} MB/s (min {MIN_MBPS:.0f})', flush=True)
if mbps < MIN_MBPS:
    print('INPUT DISK TOO SLOW - aborting early to save quota. Projected full read of the model:', f'{total / 2**20 / mbps / 60:.0f} min')
    os._exit(3)
"""


def code(src):
    src = textwrap.dedent(src).strip()
    ast.parse(src)
    return nbformat.v4.new_code_cell(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['probe', 'full'], required=True)
    ap.add_argument('--variant', choices=['A', 'B'], default='B', help='dataset variant (data/sft/v1_<A|B>)')
    ap.add_argument('--model-source', choices=['bf16', 'nf4'], default='bf16',
                    help='bf16: google/gemma-4 unquantized model input; nf4: pre-quantized bitsandbytes NF4 dataset')
    ap.add_argument('--min-mbps', type=float, default=120.0, help='throughput guard threshold (MB/s)')
    args = ap.parse_args()
    nf4 = args.model_source == 'nf4'
    dslug = f'gemma4-sft-v1{args.variant.lower()}'
    dataset = f'mdmobashirrahman/{dslug}'
    probe = args.mode == 'probe'
    suffix = '_nf4' if nf4 else ''
    out = ROOT / (f'notebooks/qlora_train_probe_{args.variant}{suffix}' if probe else f'notebooks/qlora_train_v1_{args.variant}{suffix}')
    out.mkdir(parents=True, exist_ok=True)
    script = (ROOT / 'scripts/train_qlora.py').read_text()
    run_args = ("['--max-microsteps', '20', '--time-limit-min', '20', '--grad-accum', '2', '--save-minutes', '1000',"
                " '--report', '/kaggle/working/probe_report.json', '--extra-data', *EXTRA]" if probe else
                "['--epochs', '1', '--grad-accum', '4', '--save-minutes', '30', '--time-limit-min', '660',"
                " '--report', '/kaggle/working/train_report.json']")
    intro = (f"# Gemma 4 31B QLoRA SFT v1 ({'20-window PROBE' if probe else 'full 1 epoch'})\n\n"
             "NF4 QLoRA on the unquantized `gemma-4-31b-it-qat-q4_0-unquantized` (matching QAT base of the served "
             "`-qat-w4a16-ct`), rank 16, alpha 16, dropout 0.05, lr 1e-4 cosine, 8K windows, assistant-only loss. "
             "Layers split over 4 L4s. Exports PEFT adapter with serving-check key names to /kaggle/working/adapter.")
    cells = [nbformat.v4.new_markdown_cell(intro)]
    model_glob = '/kaggle/input/**/gemma4-31b-it-nf4/config.json' if nf4 else '/kaggle/input/**/gemma-4-31b-it-qat-q4_0-unquantized/*/config.json'
    cells.append(code(GUARD.replace('__MODEL_GLOB__', repr(model_glob)).replace('__MIN_MBPS__', repr(args.min_mbps))))
    cells.append(code('''
        import glob, os, subprocess, sys, time, json
        from pathlib import Path
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        print(sys.version)
        subprocess.run(['nvidia-smi', '-L'])
        WH = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
        if not WH.exists():
            WH = Path(glob.glob('/kaggle/input/**/gemma-4-developer-agent-wheelhouse', recursive=True)[0])
        wheels = [str(p) for pat in ('transformers-*', 'tokenizers-*', 'safetensors-*', 'bitsandbytes-*') for p in WH.glob(pat + '.whl')]
        print(wheels)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels], check=True)
        import importlib; importlib.invalidate_caches()
        import torch, transformers, bitsandbytes
        print('torch', torch.__version__, 'transformers', transformers.__version__, 'bnb', bitsandbytes.__version__, 'gpus', torch.cuda.device_count())
        try:
            import accelerate; print('accelerate', accelerate.__version__)
        except Exception as e:
            raise SystemExit(f'accelerate missing: {e}')
        import transformers.models.gemma4  # architecture must exist
        '''))
    cells.append(code('Path("/kaggle/working/train_qlora.py").write_text(' + repr(script) + ')'))
    COPY = '''
        # Parallel copy of the model to local disk (large blocks, many concurrent readers), then load from the local copy.
        import shutil
        from concurrent.futures import ThreadPoolExecutor
        SRC = Path(MODEL_SRC)
        need = sum(f.stat().st_size for f in SRC.iterdir() if f.is_file())
        cands = ['/kaggle/tmp', '/tmp', '/kaggle/working']
        dest_root = None
        for c in cands:
            try:
                os.makedirs(c, exist_ok=True)
                fr = shutil.disk_usage(c).free
                print('free', c, f'{fr / 2**30:.1f} GiB')
                if dest_root is None and fr > need + 4 * 2**30:
                    dest_root = c
            except Exception as e:
                print('skip', c, e)
        if dest_root is None:
            print('NO local disk fits', f'{need / 2**30:.1f} GiB', '- loading straight from /kaggle/input')
            MODEL = str(SRC)
        else:
            DST = Path(dest_root) / 'model_local'
            DST.mkdir(parents=True, exist_ok=True)
            BLK = 64 * 2**20
            done = [0]; lock = threading.Lock(); t0 = time.time()
            def copy_range(a):
                f, off, n = a
                fd = os.open(SRC / f, os.O_RDONLY); od = os.open(DST / f, os.O_WRONLY)
                try:
                    pos = off
                    while pos < off + n:
                        b = os.pread(fd, min(BLK, off + n - pos), pos)
                        if not b: break
                        os.pwrite(od, b, pos); pos += len(b)
                        with lock: done[0] += len(b)
                finally:
                    os.close(fd); os.close(od)
            jobs = []
            for f in sorted(SRC.iterdir()):
                if not f.is_file(): continue
                sz = f.stat().st_size
                with open(DST / f.name, 'wb') as o: o.truncate(sz)
                for off in range(0, sz, 256 * 2**20):
                    jobs.append((f.name, off, min(256 * 2**20, sz - off)))
            stop = threading.Event()
            def mon():
                while not stop.wait(30):
                    el = time.time() - t0; r = done[0] / 2**20 / el
                    print(f'copy {done[0] / 2**30:.1f}/{need / 2**30:.1f} GiB  {r:.0f} MB/s avg  eta {(need - done[0]) / 2**20 / max(r, 1) / 60:.0f} min', flush=True)
                    if el > 240 and (need - done[0]) / 2**20 / max(r, 1) > 40 * 60:
                        print('COPY TOO SLOW (eta > 40 min) - aborting'); os._exit(4)
            threading.Thread(target=mon, daemon=True).start()
            with ThreadPoolExecutor(24) as ex:
                list(ex.map(copy_range, jobs))
            stop.set()
            el = time.time() - t0
            print(f'COPY DONE {need / 2**30:.1f} GiB in {el:.0f}s = {need / 2**20 / el:.0f} MB/s', flush=True)
            MODEL = str(DST)
        '''
    cells.append(code('MODEL_SRC = str(SRC)\n' + textwrap.dedent(COPY)))
    cells.append(code(f'''
        DATA = glob.glob('/kaggle/input/**/{dslug}/train.jsonl', recursive=True)[0]
        SHAPES = glob.glob('/kaggle/input/**/{dslug}/module_shapes.json', recursive=True)[0]
        EXTRA = [g for v in 'ab' for g in glob.glob(f'/kaggle/input/**/gemma4-sft-v1{{v}}/train.jsonl', recursive=True)]
        print(MODEL, DATA, SHAPES, EXTRA)
        cmd = [sys.executable, '-u', '/kaggle/working/train_qlora.py', '--model', MODEL, '--data', DATA, '--shapes', SHAPES,
               '--rank', '16', '--alpha', '16', '--dropout', '0.05', '--lr', '1e-4', '--window', '8192',
               '--gpu-weight-cap', '8GiB'] + {run_args}
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end='', flush=True)
        rc = p.wait()
        print('exit', rc, 'wall_min', (time.time() - t0) / 60)
        subprocess.run(['nvidia-smi'])
        subprocess.run('ls -la /kaggle/working /kaggle/working/adapter', shell=True)
        assert rc == 0
        '''))
    nb = nbformat.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nbformat.write(nb, out / 'train.ipynb')
    meta = json.loads((ROOT / 'notebooks/adapter_serving_check/kernel-metadata.json').read_text())
    slug = f'gemma-4-qlora-v1{args.variant.lower()}-' + ('probe' if probe else 'train')
    meta.update({'id': f'mdmobashirrahman/{slug}', 'title': f'Gemma 4 QLoRA v1{args.variant} ' + ('Probe' if probe else 'Train'),
                 'code_file': 'train.ipynb', 'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse', dataset] + (
                     ['mdmobashirrahman/gemma4-31b-it-nf4'] if nf4 else []) + (
                     [f'mdmobashirrahman/gemma4-sft-v1{"b" if args.variant == "A" else "a"}'] if probe else []),
                 'model_sources': [] if nf4 else [MODEL_HANDLE]})
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main()
