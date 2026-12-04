#!/usr/bin/env bash
# Box-side setup (Colab VM or any CUDA Linux box). Idempotent: rerun after a disconnect.
# Expects ~/.kaggle/access_token (or kaggle.json) present for the download step; deletes it afterwards.
# Layout: /content/e4b/{venv,data,model,wheelhouse,code,out}
set -euo pipefail
B=${E4B_ROOT:-/content/e4b}; mkdir -p "$B"/{data,model,wheelhouse,out}
cd "$B"
log() { echo "[bootstrap $(date -u +%T)] $*"; }

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }
export PATH=$HOME/.local/bin:$PATH
# the subprocess sandbox builds task venvs with system python3.12, which needs ensurepip
python3.12 -m venv --help >/dev/null 2>&1 && python3.12 -c "import ensurepip" 2>/dev/null || \
  { apt-get install -y -q python3.12-venv >/dev/null 2>&1 || { apt-get update -q >/dev/null 2>&1; apt-get install -y -q python3.12-venv >/dev/null; }; }

if [ ! -x venv/bin/python ]; then
  log "python 3.12 venv"; uv venv -p 3.12 venv
fi
PY=$B/venv/bin/python
uv pip install -p "$PY" -q kaggle pyyaml six

if [ -f ~/.kaggle/access_token ] || [ -f ~/.kaggle/kaggle.json ]; then
  if [ ! -f data/tasks.jsonl ]; then
    log "competition data"; venv/bin/kaggle competitions download -c gemma-4-developer-agent -p data -q
    (cd data && unzip -q -o ./*.zip && rm -f ./*.zip)
  fi
  if [ -z "$(ls wheelhouse/*.whl 2>/dev/null)" ]; then
    log "wheelhouse"; venv/bin/kaggle datasets download -d metric/gemma-4-developer-agent-wheelhouse -p wheelhouse --unzip -q
  fi
  if [ ! -f model/config.json ]; then
    log "E4B checkpoint"; venv/bin/kaggle models instances versions download \
      google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2 -p model --untar -q || true
    ls model/*.tar.gz >/dev/null 2>&1 && (cd model && tar xzf ./*.tar.gz && rm -f ./*.tar.gz)
  fi
  if [ "${KEEP_KAGGLE_TOKEN:-0}" != 1 ]; then rm -f ~/.kaggle/kaggle.json ~/.kaggle/access_token; log "kaggle token removed"; fi
fi

if ! "$PY" -c "import vllm, swegemma, adk_submission" 2>/dev/null; then
  VLLM_WHL=$(ls wheelhouse/vllm-*.whl | head -1); VV=$(basename "$VLLM_WHL" | cut -d- -f2)
  log "vllm==$VV deps from PyPI"; uv pip install -p "$PY" -q "vllm==$VV"
  mkdir -p /tmp/whl; rm -f /tmp/whl/*.whl
  for w in wheelhouse/*.whl; do
    n=$(basename "$w"); case "$n" in *cutlass*) continue;; esac
    [[ $n == *cu128* && $n != *+* ]] && n=${n//cu128/+cu128}
    ln -sf "$B/$w" "/tmp/whl/$n"
  done
  log "wheelhouse --no-deps"; uv pip install -p "$PY" -q --no-deps --reinstall /tmp/whl/*.whl
  # harness deps not in the wheelhouse: let the resolver fill what is missing without touching pinned ones
  uv pip install -p "$PY" -q /tmp/whl/swegemma-*.whl /tmp/whl/adk_submission-*.whl /tmp/whl/google_adk-*.whl
fi
# Emulate the scorer's sandbox image (docker/Dockerfile.sandbox: python:3.13-slim + tools, then base wheel
# injection) in a clean uv-managed CPython 3.13. run_arms.py builds every sandbox venv from it.
SBX=$(uv python find 3.13 --managed-python 2>/dev/null || true)
if [ -z "$SBX" ]; then uv python install 3.13 >/dev/null; SBX=$(uv python find 3.13 --managed-python); fi
echo "$SBX" > "$B/sandbox_python"
SBX_SITE=$("$SBX" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
if [ ! -f "$SBX_SITE/.e4b_sandbox_deps" ]; then
  log "sandbox deps into $SBX"
  rm -f "$(dirname "$SBX_SITE")/EXTERNALLY-MANAGED"
  uv pip install --python "$SBX" --system --break-system-packages -q \
    pytest pytest-timeout==2.1.0 typer pdm-backend setuptools wheel poetry-core hatchling flit-core editables
  # Test packages the public wheel set lacks but the scorer's (1.7 GB) set must have: gold fails without them.
  uv pip install --python "$SBX" --system --break-system-packages -q python-multipart pytest-httpbin inline-snapshot dirty-equals email-validator orjson ujson pyyaml pyjwt "passlib[bcrypt]" pwdlib trio sqlmodel a2wsgi
  SEL=$("$PY" -c "
import importlib.util, os
spec = importlib.util.spec_from_file_location('s', '$B/data/sandbox/setup.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = '$B/data/wheels'
ok = lambda f: (lambda q: q and (q['pyver'] in ('py3', 'py2.py3') or 'cp313' in q['pyver'] or (q['abi'] == 'abi3' and q['pyver'] <= 'cp313')))(m.parse_wheel_filename(f))
print(' '.join(os.path.join(d, f) for f in m.deduplicate_wheels([f for f in os.listdir(d) if ok(f)]).values()))")
  uv pip install --python "$SBX" --system --break-system-packages -q --no-deps --no-index $SEL
  cp "$B/data/docker/imp.py" "$B/data/docker/telnetlib.py" "$SBX_SITE/" 2>/dev/null || cp "$B/data/docker/imp.py" "$SBX_SITE/"
  touch "$SBX_SITE/.e4b_sandbox_deps"
fi
"$PY" - <<'E'
import torch, vllm, swegemma, adk_submission, google.adk
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')
print('vllm', vllm.__version__)
E
log "data: $(ls data/snapshots 2>/dev/null | wc -l) snapshots; model: $(ls model | tr '\n' ' ')"
log done
