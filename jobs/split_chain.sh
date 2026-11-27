#!/bin/bash
# Login-node helper of the given-split run (jobs/split_finish.sbatch): keeps short, gated jobs queued until the run is done.
#   p jobs: up to NP queued or running, 45 min, submitted on preemptable with --requeue (the script has --exclusive), then widened
#           to preemptable,normal, so each starts on whichever partition has room first (never the other way round: a job
#           submitted on normal and widened to preemptable is not exclusive)
#   n jobs: up to NN, 45 min, normal only
#   d jobs: one queued at a time, 2 nodes x 45 min (debug QoS: 1 running, 2 submitted per user, <= 90 node-minutes per job: 2 x 45
#           does the work of 1 x 90 in half the time), submitted on debug, then widened to debug,normal; no dependency: the debug
#           QoS runs one at a time anyway, and a queued d job can start on normal in the meantime
# Short jobs are backfilled much sooner than long ones on the busy machine.
# Every job checks the gate (GATE = the passed check job) and shares the claims; a job that finds no work left ends within minutes.
# Stops when step 3 has started or more than 10 task failures are logged (then cancels its queued jobs), or after MAX submissions
# (queued jobs kept).
# Usage: nohup setsid bash jobs/split_chain.sh GATE [NP NN MAX] >> logs/split_chain.log 2>&1 < /dev/null &
E=/users/onitsure/EEDI
GATE=$1
NP=${2:-5}
NN=${3:-2}
MAX=${4:-40}
F=$E/logs/claims_split_refit/_finish
cd "$E" || exit 1
n=0
i=$((10#$(date +%H%M)))                                   # base 10 (a leading zero would make bash read it as octal)
echo "== $(date) split_chain on $(hostname): GATE=$GATE NP=$NP NN=$NN MAX=$MAX"
sub() {  # name partition nodes time stop_after widen_to(or -) [extra sbatch args...]; prints the job id
  local name=$1 part=$2 nodes=$3 t=$4 stop=$5 widen=$6 j; shift 6
  j=$(env -u OUT -u TASKS -u CLAIM -u EXTRA -u PER_GPU -u CHECK_EPOCHS -u STOP_CLAIMING_AFTER -u MIN_ANSWERS -u PREPARE_ARGS \
        -u BASELINE_SETTINGS -u SPLIT_SMOKE -u SPLIT_OUT -u SPLIT_TASKS_POINTS -u SPLIT_TASKS_REFIT -u SPLIT_CLAIM_POINTS \
        -u SPLIT_CLAIM_REFIT -u SPLIT_EPOCHS \
    sbatch --parsable --job-name="$name" --partition="$part" --nodes="$nodes" --time="$t" --export=ALL,GATE=$GATE,STOP_AFTER=$stop "$@" \
    "$E/jobs/split_finish.sbatch") || return 1
  if [ "$widen" != "-" ]; then
    scontrol update jobid="$j" partition="$widen" || echo "$(date +%T) could not widen $j to $widen" >&2
  fi
  echo "$j"
}
cancel_queued() {  # the run's pending jobs (names eedi_split_<p|n|d><number>)
  local ids
  ids=$(squeue -h -u "$USER" -t PENDING -o "%i %j" | awk '$2 ~ /^eedi_split_[pnd][0-9]+$/ {print $1}')
  if [ -n "$ids" ]; then scancel $ids && echo "$(date +%T) cancelled queued jobs:" $ids; fi
}
while true; do
  [ -e "$F" ] && { echo "$(date +%T) step 3 started ($F): chain stops"; cancel_queued; break; }
  nfail=$(cat "$E"/logs/claims_split_points/_failures/* "$E"/logs/claims_split_refit/_failures/* 2>/dev/null | wc -l)
  [ "$nfail" -gt 10 ] && { echo "$(date +%T) $nfail task failures: chain stops"; cancel_queued; break; }
  [ "$n" -ge "$MAX" ] && { echo "$(date +%T) $n jobs submitted (cap): chain stops"; break; }
  q=$(squeue -h -u "$USER" -o "%j %T %i %P")
  np=$(echo "$q" | grep -c '^eedi_split_p')
  nn=$(echo "$q" | grep -c '^eedi_split_n')
  dpend=$(echo "$q" | awk '$1 ~ /^eedi_split_d/ && $2 != "RUNNING"' | wc -l)
  ndebug=$(echo "$q" | awk '$1 ~ /^eedi_split_d/ && $4 ~ /debug/' | wc -l)
  if [ "$np" -lt "$NP" ]; then
    j=$(sub "eedi_split_p$i" preemptable 1 00:45:00 1500 preemptable,normal --requeue) && echo "$(date +%T) submitted eedi_split_p$i = $j (preemptable,normal)" && n=$((n + 1)) && i=$((i + 1))
  fi
  if [ "$nn" -lt "$NN" ]; then
    j=$(sub "eedi_split_n$i" normal 1 00:45:00 1500 -) && echo "$(date +%T) submitted eedi_split_n$i = $j (normal)" && n=$((n + 1)) && i=$((i + 1))
  fi
  if [ "$dpend" -eq 0 ] && [ "$ndebug" -lt 2 ]; then
    j=$(sub "eedi_split_d$i" debug 2 00:45:00 1500 debug,normal) && echo "$(date +%T) submitted eedi_split_d$i = $j (2 nodes, debug,normal)" && n=$((n + 1)) && i=$((i + 1))
  fi
  sleep 60
done
