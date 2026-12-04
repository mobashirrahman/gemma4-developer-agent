#!/bin/bash
# Local: take over the running round-3 box (replaces chain_r3.sh) so it is not stopped and re-bootstrapped.
#  1. finish round 3 (sync wp3r1 every 5 min);
#  2. if outputs/e4b/lora/t1/READY exists, upload the fold adapters and run lora_eval_run.sh <ARM>; otherwise run
#     filler_run.sh (4th prompt-arm draw) and switch to the LoRA eval as soon as READY appears;
#  3. after that, run outputs/e4b/queue/next.sh if present (header line "# RUN=<out dir name>"), repeat;
#  4. stop the session when nothing is queued, on outputs/e4b/lora/STOP, or at 22 h (Colab kills sessions at ~24 h).
# ARM = outputs/e4b/lora/ARM if present, else the round-3 leader between tls_lines and testloop_shell (tie: testloop_shell).
cd /scratch/mdra00001/gemma4-devagent
B=scripts/e4b/colab_box.sh
COLAB=/scratch/mdra00001/tmp/claude-7059086/-scratch-mdra00001-gemma4-devagent/18673256-2217-4958-a546-59396b70bc4f/scratchpad/colabcli/venv/bin/colab
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
T0=$(date -d '2026-11-28 19:33:25 UTC' +%s)   # box obtained (chain_r3 output)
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

# ---- 1. finish round 3
RUN=wp3r1
while true; do
  sync_run wp3r1 && log "wp3r1 $(wc -l < outputs/e4b/runs/wp3r1/records.jsonl) records"
  st=$(box 'test -f /content/e4b/out/wp3r3_done && echo DONE; pgrep -f "[w]p3r3_run" >/dev/null || echo NOPROC')
  echo "$st" | grep -qE "DONE|NOPROC" && { log "round 3 over: $(echo $st)"; break; }
  [ -f $L/STOP ] && finish "STOP file"
  over22 && finish "22 h reached"
  sleep 300
done
for i in 1 2 3 4 5 6; do sync_run wp3r1 && break; sleep 30; done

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

retry $B push | tail -1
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
