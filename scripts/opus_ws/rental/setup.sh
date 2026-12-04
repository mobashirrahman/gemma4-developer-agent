#!/usr/bin/env bash
# One-shot setup for a rented GPU box (Ubuntu + CUDA 12 driver). Usage:
#   MODEL=gemma-4-e4b-it-qat-w4a16-ct  (or gemma-4-31b-it-qat-w4a16-ct)  bash setup.sh
# Needs ~/.kaggle/kaggle.json (or KAGGLE_USERNAME/KAGGLE_KEY) for the model download.
set -euo pipefail
MODEL=${MODEL:-gemma-4-e4b-it-qat-w4a16-ct}
WORK=${WORK:-$HOME/opus_ws}
mkdir -p "$WORK" && cd "$WORK"
python3 -m venv venv && . venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -q transformers==5.17.0 safetensors==0.8.0 accelerate kaggle google-adk==1.36.1 jinja2
mkdir -p "models/$MODEL"
kaggle models instances versions download "google/gemma-4/other/$MODEL/2" -p "models/$MODEL" --untar
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "export OPUS_WS_CKPT=$WORK/models/$MODEL OPUS_WS_DEVICE=cuda OPUS_WS_BASE_ID=google/gemma-4/other/$MODEL/2" > env.sh
echo "Setup done. Copy the repo bundle here (see runbook), then: . venv/bin/activate && . env.sh"
