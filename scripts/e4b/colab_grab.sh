#!/usr/bin/env bash
# Poll Colab for an L4 or A100 runtime; keep the first one obtained, never T4.
# Usage: colab_grab.sh [interval_s=600] [max_hours=12]
set -u
COLAB=${COLAB:-/scratch/mdra00001/tmp/claude-7059086/-scratch-mdra00001-gemma4-devagent/18673256-2217-4958-a546-59396b70bc4f/scratchpad/colabcli/venv/bin/colab}
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
INTERVAL=${1:-600}; MAX_H=${2:-12}
OUT=/scratch/mdra00001/gemma4-devagent/outputs/e4b; mkdir -p "$OUT"
LOG=$OUT/colab_grab.log
end=$(( $(date +%s) + MAX_H*3600 ))
while [ "$(date +%s)" -lt "$end" ]; do
  for g in L4 A100; do
    echo "$(date -u +%FT%TZ) try $g" >> "$LOG"
    timeout 400 "$COLAB" new -s e4b --gpu "$g" >> "$LOG" 2>&1
    if "$COLAB" sessions 2>/dev/null | grep -q e4b; then
      echo "$(date -u +%FT%TZ) GOT $g" | tee -a "$LOG"
      timeout 300 "$COLAB" ssh -s e4b -- 'python3 --version; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -1' 2>&1 | grep -vi keyring | tee -a "$LOG"
      echo "$g" > "$OUT/colab_session_gpu.txt"
      exit 0
    fi
  done
  sleep "$INTERVAL"
done
echo "$(date -u +%FT%TZ) gave up" | tee -a "$LOG"; exit 1
