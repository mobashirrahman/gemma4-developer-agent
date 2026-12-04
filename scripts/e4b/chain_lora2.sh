#!/bin/bash
# Local: relaunch of the LoRA eval after lora1 died at start-up on 29 Nov (adapter symlinks rejected by
# discover_adapters; run_arms.py now copies them). Gets a new L4, bootstraps, then runs steps 2-4 of chain_lora.sh:
# LoRA eval (lora_eval_run.sh <ARM>), queued jobs, stop on STOP / nothing queued / 22 h.
cd /scratch/mdra00001/gemma4-devagent
B=scripts/e4b/colab_box.sh
COLAB=/scratch/mdra00001/tmp/claude-7059086/-scratch-mdra00001-gemma4-devagent/18673256-2217-4958-a546-59396b70bc4f/scratchpad/colabcli/venv/bin/colab
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
T0=$(date +%s)
L=outputs/e4b/lora; Q=outputs/e4b/queue; mkdir -p $L $Q
log() { echo "$(date -u +%H:%M) $*"; }
retry() { for i in 1 2 3 4 5 6; do out=$("$@" </dev/null 2>&1) && { echo "$out"; return 0; }; sleep 30; done; echo "$out"; return 1; }
sync_run() { $B sync "$1" 0 </dev/null 2>/dev/null | grep synced; }
box() { $B sh "$1" </dev/null 2>/dev/null; }
over22() { [ $(( $(date +%s) - T0 )) -gt $((22*3600)) ]; }
stop_box() {
  for i in 1 2 3 4 5; do
    $B stop </dev/null 2>&1 | tail -1; sleep 20
    "$COLAB" sessions </dev/null 2>/dev/null | grep -qw e4b || { log "colab session stopped"; break; }
    sleep 40
  done
  "$COLAB" usage </dev/null 2>/dev/null | head -2
}
kill_job() {  # run_arms + its vLLM server + the wrapper script
  box "pkill -f '[f]iller_run'; pkill -f '[l]ora_eval_run'; pkill -f '[q]ueue/next'; pkill -f 'scripts/e4b/[r]un_arms.py'; sleep 5; pkill -9 -f '[v]llm'; pkill -9 -f 'scripts/e4b/[r]un_arms.py'; sleep 20; nvidia-smi --query-gpu=memory.used --format=csv,noheader"
}
launch() { timeout 25 $B sh "setsid nohup bash $1 < /dev/null > /dev/null 2>&1 & disown; echo launched" </dev/null; }
finish() { log "$1"; for i in 1 2 3; do sync_run "$RUN" && break; sleep 30; done; stop_box; exit 0; }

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
RUN=lora1
pick_arm() {
  [ -f $L/ARM ] && { cat $L/ARM; return; }
  .venv/bin/python - <<'PY'
import json
R = {}
for l in open('outputs/e4b/runs/wp3r1/records.jsonl'):
    r = json.loads(l)
    if r.get('kind') == 'inference' and r['arm'] in ('tls_lines', 'testloop_shell') and r['draw'] < 3:
        R[(r['arm'], r['draw'], r['task_id'])] = bool(r.get('resolved'))
keys = {(d, t) for (a, d, t) in R if a == 'tls_lines'} & {(d, t) for (a, d, t) in R if a == 'testloop_shell'}
s = {a: sum(R[(a,) + k] for k in keys) for a in ('tls_lines', 'testloop_shell')}
print('tls_lines' if s['tls_lines'] > s['testloop_shell'] else 'testloop_shell')
PY
}

# ---- 2. LoRA eval (filler until the adapters are ready)
if [ ! -f $L/t1/READY ]; then
  launch /content/e4b/code/scripts/e4b/filler_run.sh; log "filler launched (adapters not ready)"
  while [ ! -f $L/t1/READY ]; do
    sleep 300
    sync_run wp3r1 >/dev/null
    [ -f $L/STOP ] && finish "STOP file"
    over22 && finish "22 h reached"
    box 'pgrep -f "[f]iller_run" >/dev/null || echo NOPROC' | grep -q NOPROC && { log "filler ended before READY"; break; }
  done
  log "killing filler: $(kill_job | tail -1)"; sync_run wp3r1
fi
if [ -f $L/t1/READY ]; then
  ARM=$(pick_arm); log "LoRA eval arm: $ARM"
  box 'mkdir -p /content/e4b/adapters/fA /content/e4b/adapters/fB' >/dev/null
  for ad in fA fB; do for f in adapter_config.json adapter_model.safetensors; do
    retry "$COLAB" upload -s e4b "$L/t1/$ad/$f" "/content/e4b/adapters/$ad/$f" | tail -1
  done; done
  box 'ls -la /content/e4b/adapters/*/'
  RUN=lora1
  launch "/content/e4b/code/scripts/e4b/lora_eval_run.sh $ARM"; log "LoRA eval launched"; sleep 600
  while true; do
    sync_run lora1 && log "lora1 $(wc -l < outputs/e4b/runs/lora1/records.jsonl) records"
    st=$(box 'test -f /content/e4b/out/lora1_done && echo DONE; pgrep -f "[l]ora_eval_run" >/dev/null || echo NOPROC')
    echo "$st" | grep -qE "DONE|NOPROC" && { log "LoRA eval over: $(echo $st)"; break; }
    [ -f $L/STOP ] && { log "killing eval: $(kill_job | tail -1)"; finish "STOP file"; }
    [ -f $L/SKIP ] && { log "SKIP: killing eval: $(kill_job | tail -1)"; rm -f $L/SKIP; break; }
    over22 && finish "22 h reached"
    sleep 600
  done
  for i in 1 2 3; do sync_run lora1 && break; sleep 30; done
fi

# ---- 3. queued follow-up jobs
while [ -f $Q/next.sh ]; do
  RUN=$(sed -n 's/^# RUN=//p' $Q/next.sh | head -1); NAME=next_$(date -u +%H%M)
  mv $Q/next.sh $Q/$NAME.sh
  retry $B push | tail -1
  [ -f $Q/$NAME.adapters ] && while read -r ad; do
    box "mkdir -p /content/e4b/adapters/$ad" >/dev/null
    for f in adapter_config.json adapter_model.safetensors; do
      retry "$COLAB" upload -s e4b "$L/t1/$ad/$f" "/content/e4b/adapters/$ad/$f" | tail -1; done
  done < $Q/$NAME.adapters
  box 'mkdir -p /content/e4b/code/scripts/e4b/queue' >/dev/null
  retry "$COLAB" upload -s e4b "$Q/$NAME.sh" "/content/e4b/code/scripts/e4b/queue/next_job.sh" | tail -1
  launch /content/e4b/code/scripts/e4b/queue/next_job.sh; log "queued job $NAME launched (RUN=$RUN)"; sleep 300
  while true; do
    sync_run "$RUN" && log "$RUN $(wc -l < outputs/e4b/runs/$RUN/records.jsonl) records"
    box 'pgrep -f "[q]ueue/next_job" >/dev/null || echo NOPROC' | grep -q NOPROC && { log "job $NAME over"; break; }
    [ -f $L/STOP ] && { log "killing job: $(kill_job | tail -1)"; finish "STOP file"; }
    over22 && finish "22 h reached"
    sleep 600
  done
  for i in 1 2 3; do sync_run "$RUN" && break; sleep 30; done
done
finish "nothing queued"
