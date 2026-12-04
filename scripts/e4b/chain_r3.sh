#!/bin/bash
# Local: get a new L4, bootstrap, restore the saved wp3r1 records, run round 3 (wp3r3_run.sh), sync every 10 min,
# stop the session when done (or at 22 h, before Colab's 24 h lifetime), so the GPU never idles and data is never lost.
cd /scratch/mdra00001/gemma4-devagent
B=scripts/e4b/colab_box.sh
REC=outputs/e4b/runs/wp3r1/records.jsonl
COLAB=/scratch/mdra00001/tmp/claude-7059086/-scratch-mdra00001-gemma4-devagent/18673256-2217-4958-a546-59396b70bc4f/scratchpad/colabcli/venv/bin/colab
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
log() { echo "$(date -u +%H:%M) $*"; }
retry() { for i in 1 2 3 4 5 6; do out=$("$@" </dev/null 2>&1) && { echo "$out"; return 0; }; sleep 30; done; echo "$out"; return 1; }
sync_once() { $B sync wp3r1 0 </dev/null 2>/dev/null | grep synced; }
stop_box() {
  for i in 1 2 3 4 5; do
    $B stop </dev/null 2>&1 | tail -1; sleep 20
    "$COLAB" sessions </dev/null 2>/dev/null | grep -qw e4b || { log "colab session stopped"; break; }
    sleep 40
  done
  "$COLAB" usage </dev/null 2>/dev/null | head -2
}

bash scripts/e4b/colab_grab.sh 600 12 || { log "no GPU obtained"; exit 1; }
T0=$(date +%s); sleep 20
retry $B push | tail -1
retry $B token | tail -1
retry $B bootstrap | tail -1
log "bootstrap started"; sleep 900
for i in $(seq 45); do  # at most 90 more minutes; a failed bootstrap must not hold the GPU
  $B sh 'tail -1 /content/e4b/bootstrap.log' </dev/null 2>/dev/null | grep -q "done$" && break; sleep 120
done
$B sh 'tail -1 /content/e4b/bootstrap.log' </dev/null 2>/dev/null | grep -q "done$" || { log "bootstrap failed"; stop_box; exit 1; }
$B sh 'tail -4 /content/e4b/bootstrap.log; ls ~/.kaggle 2>/dev/null' </dev/null 2>&1 | grep -v Task
log "bootstrap over"
# restore records so run_arms skips everything already done
retry $B sh 'mkdir -p /content/e4b/out/wp3r1' >/dev/null
retry "$COLAB" upload -s e4b "$REC" /content/e4b/out/wp3r1/records.jsonl | tail -1
$B sh 'wc -l /content/e4b/out/wp3r1/records.jsonl' </dev/null 2>&1 | grep records
timeout 25 $B sh 'setsid nohup bash /content/e4b/code/scripts/e4b/wp3r3_run.sh < /dev/null > /dev/null 2>&1 & disown; echo launched' </dev/null
log "round 3 launched"; sleep 600
while true; do
  sync_once && log "$(wc -l < $REC) local records"
  st=$($B sh 'test -f /content/e4b/out/wp3r3_done && echo DONE; pgrep -f "[w]p3r3_run" >/dev/null || echo NOPROC' </dev/null 2>/dev/null)
  echo "$st" | grep -qE "DONE|NOPROC" && { log "round 3 over: $st"; break; }
  [ $(( $(date +%s) - T0 )) -gt $((22*3600)) ] && { log "22 h reached, stopping"; break; }
  sleep 600
done
for i in 1 2 3 4 5 6; do sync_once && break; sleep 30; done
log "final: $(wc -l < $REC) local records"
stop_box
