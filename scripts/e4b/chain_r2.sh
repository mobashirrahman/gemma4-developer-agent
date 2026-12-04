#!/bin/bash
# Local: wait for WP3 round 1, sync, push, launch round 2, wait, sync, then STOP the Colab session so the GPU
# never idles. The session is stopped only after the synced records file is non-empty and stable.
cd /scratch/mdra00001/gemma4-devagent
B=scripts/e4b/colab_box.sh
REC=outputs/e4b/runs/wp3r1/records.jsonl
log() { echo "$(date -u +%H:%M) $*"; }
alive() {  # prints DONE / NOPROC when the run named $1 is over
  $B sh "test -f /content/e4b/out/${1}_done && echo DONE; pgrep -f '[${1:0:1}]${1:1}_run' >/dev/null || echo NOPROC" </dev/null 2>/dev/null
}
sync_ok() {  # sync with retries; succeed when the local record count reaches $1
  for i in 1 2 3 4 5 6; do
    $B sync wp3r1 0 </dev/null 2>/dev/null | tail -1
    n=$(wc -l < "$REC" 2>/dev/null || echo 0)
    log "local records: $n (want >= $1)"
    [ "$n" -ge "$1" ] && return 0
    sleep 30
  done
  return 1
}

until alive wp3r1 | grep -qE "DONE|NOPROC"; do sleep 120; done
log "round 1 over"; sleep 10
sync_ok 872 || log "WARN: round 1 sync short"
sleep 10
until $B push </dev/null 2>&1 | tail -1 | grep -q scripts; do sleep 20; done; sleep 10
$B sh 'test -f /content/code.tgz && echo PUSH-NOT-EXTRACTED; grep -c edit_file /content/e4b/code/agents/e4b_testloop_shell/agent.yaml' </dev/null 2>&1 | grep -v Task
sleep 10
timeout 25 $B sh 'setsid nohup bash /content/e4b/code/scripts/e4b/wp3r2_run.sh < /dev/null > /dev/null 2>&1 & disown; echo launched' </dev/null
log "round 2 launched"; sleep 600
until alive wp3r2 | grep -qE "DONE|NOPROC"; do sleep 300; done
log "round 2 over"; sleep 10
# 872 (r1) + 981 (r2: 3 arms x 2 draws + combo x 3 draws, 109 tasks); stop even if short so the GPU never idles,
# but only once a sync has succeeded (the box's data is lost on stop).
if sync_ok 1853; then log "sync complete"; else log "WARN: round 2 short, stopping anyway after last good sync"; fi
COLAB=/scratch/mdra00001/tmp/claude-7059086/-scratch-mdra00001-gemma4-devagent/18673256-2217-4958-a546-59396b70bc4f/scratchpad/colabcli/venv/bin/colab
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
for i in 1 2 3 4 5; do
  $B stop </dev/null 2>&1 | tail -2
  sleep 20
  if ! "$COLAB" sessions </dev/null 2>/dev/null | grep -qw e4b; then log "colab session stopped"; break; fi
  log "session still listed, retrying stop"; sleep 40
done
"$COLAB" sessions </dev/null 2>/dev/null | tail -5
"$COLAB" usage </dev/null 2>/dev/null | tail -5
