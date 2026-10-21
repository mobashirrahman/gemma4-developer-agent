#!/bin/bash
# Run the paced OpenCode teacher across lab nodes. Usage: scripts/teacher_cluster.sh {sync|smoke|launch|status|collect|stop} [nodes...]
# /scratch is node-local, $HOME (config) is NFS -> same repo path on every node, per-node OpenCode data/state/cache dirs.
# Pairs (task,sample) are dealt round-robin over the remaining list, so each pair belongs to exactly one node.
R=/scratch/mdra00001/gemma4-devagent
ALL_NODES=(bio09 bio01 bio02 bio04 bio05 bio06 bio08 bio10 bio17 bio19)
OC=/scratch/mdra00001/oc_data
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
cmd=${1:-}; shift
NODES=("${@:-${ALL_NODES[@]}}")
cd "$R" || exit 1
HERE=$(hostname -s)
run() { local n=$1; shift; if [ "$n" = "$HERE" ]; then bash -c "$*"; else $SSH "$n" "$*"; fi; }
pf() { echo "$R/data/teacher_runs/cluster_pairs/$1.txt"; }
PREP="mkdir -p $OC/share $OC/state $OC/cache $OC/config; [ -d $OC/config/opencode ] || cp -r \$HOME/.config/opencode $OC/config/opencode"
ENVV="XDG_CONFIG_HOME=$OC/config XDG_DATA_HOME=$OC/share XDG_STATE_HOME=$OC/state XDG_CACHE_HOME=$OC/cache"

mkpairs() {   # deal remaining pairs over ALL_NODES in fixed order (stable shard index per node)
  mkdir -p data/teacher_runs/cluster_pairs
  local N=${#ALL_NODES[@]} i
  for i in "${!ALL_NODES[@]}"; do
    python3 scripts/teacher_pairs.py list --shard "$i/$N" > "$(pf "${ALL_NODES[$i]}")"
  done
}

case $cmd in
sync)
  grep -q bug_patch teacher/run_task.py || echo "WARN: synth support missing in run_task.py"
  one() { local n=$1; [ "$n" = "$HERE" ] && return
    $SSH "$n" "mkdir -p $R/data/teacher_runs $R/data/wheelhouse $R/data/competition $R/research/analysis $R/agents/budget_fit $OC" || { echo "$n: ssh FAILED"; return; }
    rsync -a --exclude __pycache__ -e "ssh -o BatchMode=yes" teacher scripts "$n:$R/" &&
    rsync -a -e "ssh -o BatchMode=yes" agents/budget_fit/prompts "$n:$R/agents/budget_fit/" &&
    rsync -a -e "ssh -o BatchMode=yes" data/teacher_envs data/mined data/synth "$n:$R/data/" &&
    rsync -a -e "ssh -o BatchMode=yes" data/competition/{tasks.jsonl,sandbox,wheels,graphs,embeddings} "$n:$R/data/competition/" &&
    rsync -a -e "ssh -o BatchMode=yes" research/analysis/validated_panel.json "$n:$R/research/analysis/" &&
    rsync -a -e "ssh -o BatchMode=yes" data/teacher_runs/r1_paced.sh "$n:$R/data/teacher_runs/" &&
    echo "$n: synced" || echo "$n: sync FAILED"; }
  for n in "${NODES[@]}"; do one "$n" & done; wait ;;
smoke)   # one job (first pair of the node's shard), foreground
  n=${NODES[0]}; mkpairs; head -1 "$(pf "$n")" > /tmp/smoke_pair_$$.txt
  [ "$n" = "$HERE" ] || { $SSH "$n" "mkdir -p $R/data/teacher_runs/cluster_pairs"; rsync -a /tmp/smoke_pair_$$.txt "$n:$R/data/teacher_runs/smoke_pair.txt"; }
  [ "$n" = "$HERE" ] && cp /tmp/smoke_pair_$$.txt data/teacher_runs/smoke_pair.txt
  cat data/teacher_runs/smoke_pair.txt
  run "$n" "cd $R && $PREP && env $ENVV bash data/teacher_runs/r1_paced.sh --pairs data/teacher_runs/smoke_pair.txt --log data/teacher_runs/smoke.log; tail -20 data/teacher_runs/smoke.log" ;;
launch)
  mkpairs
  if [ "$HERE" = bio09 ]; then   # stop the old single-node driver cleanly; completed results stay
    pkill -f 'teacher_runs/[r]1_paced.sh'; pkill -f '[p]ython3 teacher/run_task'; sleep 2; fi
  one() { local n=$1
    [ "$n" = "$HERE" ] || rsync -a -e "ssh -o BatchMode=yes" "$(pf "$n")" "$n:$R/data/teacher_runs/cluster_pairs.txt"
    [ "$n" = "$HERE" ] && cp "$(pf "$n")" data/teacher_runs/cluster_pairs.txt
    run "$n" "cd $R && $PREP && pgrep -f '^bash data/teacher_runs/r1_paced.sh' >/dev/null && echo '$n: already running' || { env $ENVV setsid nohup bash data/teacher_runs/r1_paced.sh --pairs data/teacher_runs/cluster_pairs.txt --log data/teacher_runs/cluster_paced.log >/dev/null 2>&1 < /dev/null & sleep 1; echo '$n: launched, pairs='\$(wc -l < data/teacher_runs/cluster_pairs.txt); }"; }
  for n in "${NODES[@]}"; do one "$n" & done; wait ;;
status)
  one() { local n=$1
    run "$n" "cd $R && a=\$(pgrep -f '^bash data/teacher_runs/r1_paced.sh' | head -1); echo \"$n: \$([ -n \"\$a\" ] && echo ALIVE || echo stopped) \$(python3 scripts/teacher_pairs.py status data/teacher_runs/cluster_pairs.txt 2>&1) | last: \$(grep -E ' (run|done|throttled|skip) ' data/teacher_runs/cluster_paced.log 2>/dev/null | tail -1 | cut -c1-90)\"" 2>&1 | tail -1; }
  for n in "${NODES[@]}"; do one "$n" & done; wait ;;
collect)
  mkdir -p data/teacher_runs/cluster
  for n in "${NODES[@]}"; do [ "$n" = "$HERE" ] && continue
    ( mkdir -p data/teacher_runs/cluster/$n
      for d in r1_s0 r1_s1 synth_s0; do
        rsync -a -e "ssh -o BatchMode=yes" "$n:$R/data/teacher_runs/$d" data/teacher_runs/cluster/$n/ 2>/dev/null; done
      rsync -a -e "ssh -o BatchMode=yes" "$n:$R/data/teacher_runs/cluster_paced.log" data/teacher_runs/cluster/$n/ 2>/dev/null
      echo "$n: collected $(ls data/teacher_runs/cluster/$n/*/*/*/result.json 2>/dev/null | wc -l) results" ) &
  done; wait
  echo "bio09 runs in place under data/teacher_runs/{r1_s0,r1_s1,synth_s0}; remote ones under data/teacher_runs/cluster/<node>/" ;;
stop)
  for n in "${NODES[@]}"; do
    run "$n" "pkill -f 'teacher_runs/[r]1_paced.sh'; pkill -f '[p]ython3 teacher/run_task'; pkill -f '[o]pencode run --standalone'; echo $n: stopped" & done; wait ;;
*) echo "usage: $0 {sync|smoke|launch|status|collect|stop} [nodes...]"; exit 2 ;;
esac
