#!/usr/bin/env bash
# Local helpers for the Colab session 'e4b'.
#   colab_box.sh push            upload agents/ + scripts/e4b + task lists to /content/e4b/code
#   colab_box.sh token           upload Kaggle token (bootstrap deletes it after download)
#   colab_box.sh bootstrap       run bootstrap.sh on the box (log: /content/e4b/bootstrap.log)
#   colab_box.sh sh CMD...       run a shell command on the box
#   colab_box.sh sync RUN [secs] loop: pull /content/e4b/out/RUN (records + patches) into outputs/e4b/runs/RUN
#   colab_box.sh stop            terminate the session
set -euo pipefail
ROOT=/scratch/mdra00001/gemma4-devagent
COLAB=${COLAB:-/scratch/mdra00001/tmp/claude-7059086/-scratch-mdra00001-gemma4-devagent/18673256-2217-4958-a546-59396b70bc4f/scratchpad/colabcli/venv/bin/colab}
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
S=${COLAB_SESSION:-e4b}
c() { "$COLAB" "$@" 2> >(grep -vi keyring >&2); }
rsh() { c ssh -s "$S" -- "$*"; }
cmd=$1; shift
case "$cmd" in
  push)
    T=$(mktemp -d)/code.tgz
    tar -C "$ROOT" -czf "$T" agents scripts/e4b research/analysis/validated_panel_v2.json \
        research/analysis/repository_folds.json notebooks/opus_ws_e4b-v3/panel.json
    c upload -s "$S" "$T" /content/code.tgz
    rsh 'mkdir -p /content/e4b/code && tar -C /content/e4b/code -xzf /content/code.tgz && rm /content/code.tgz && ls /content/e4b/code'
    rm -f "$T" ;;
  token)
    rsh 'mkdir -p ~/.kaggle && chmod 700 ~/.kaggle'
    c upload -s "$S" "$HOME/.kaggle/access_token" /root/.kaggle/access_token
    rsh 'chmod 600 ~/.kaggle/access_token && echo token-ok' ;;
  bootstrap)
    rsh 'nohup bash /content/e4b/code/scripts/e4b/bootstrap.sh > /content/e4b/bootstrap.log 2>&1 & echo started' ;;
  sh) rsh "$@" ;;
  sync)
    RUN=$1; EVERY=${2:-120}; D=$ROOT/outputs/e4b/runs/$RUN; mkdir -p "$D"
    while true; do
      rsh "cd /content/e4b/out/$RUN 2>/dev/null && tar czf /content/sync_$RUN.tgz --exclude=serve records.jsonl controls inference *.json *.log 2>/dev/null; ls -la /content/sync_$RUN.tgz" >/dev/null 2>&1 || true
      c download -s "$S" "/content/sync_$RUN.tgz" "$D/.sync.tgz" >/dev/null 2>&1 && tar -C "$D" -xzf "$D/.sync.tgz" && \
        echo "$(date -u +%T) synced $(wc -l < "$D/records.jsonl" 2>/dev/null || echo 0) records"
      [ "$EVERY" = 0 ] && break; sleep "$EVERY"
    done ;;
  stop) c stop -s "$S" ;;
  *) echo "unknown command $cmd"; exit 2 ;;
esac
