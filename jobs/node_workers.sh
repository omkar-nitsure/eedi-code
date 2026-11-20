#!/bin/bash
# The workers of one node of the full run, started by jobs/run_all.sbatch through srun (one task per node). PER_GPU workers per GPU,
# each bound to its GPU's socket (GPU k = cores 72k..72k+71), claim variants of $TASKS (jobs/claims.sh) and run them. A worker makes
# passes over the list; when a pass finds nothing it can claim while tasks are still open, it waits 60 s and tries again (twice) before
# it stops. With STOP_CLAIMING_AFTER > 0 (seconds since the job started) it stops claiming after that time.
# Exit of a variant: 0 -> `done`; killed by a signal (time limit, preemption) -> the worker stops and leaves the claim (it goes stale with
# this job and is taken over); any other failure -> logged, counted in $CLAIM/_failures/<n>, the claim released if still this worker's,
# and the worker stops (a broken node cannot fail the whole list); a task that failed 3 times is skipped by everyone.
set -uo pipefail
source "$E/jobs/claims.sh"
H=$(hostname)
NCPU=$(env -u OMP_NUM_THREADS nproc)
[ "$NCPU" -ge 288 ] || { echo "$H: this step sees $NCPU cpus, not a whole node: no workers started"; exit 1; }
cd "$E"

worker() {  # GPU k, slot w
  local k=$1 w=$2 n line claimed open idle=0 rc first=$((72 * $1 + 16 * $2)) ts=""
  local cores="$first-$((first + THREADS - 1))"
  taskset -c "$cores" true 2>/dev/null && ts="taskset -c $cores" || echo "$H gpu$k w$w: taskset unavailable, unbound" >> "$L/notes.log"
  while true; do
    n=0
    claimed=0
    open=0
    while IFS= read -r line; do
      n=$((n + 1))
      [ -e "$CLAIM/$n/done" ] && continue
      open=1
      [ -f "$CLAIM/_failures/$n" ] && [ "$(wc -l < "$CLAIM/_failures/$n")" -ge 3 ] && continue      # failed 3 times: left for a human
      if [ "$STOP_CLAIMING_AFTER" -gt 0 ] && [ $(( $(date +%s) - JOB_START )) -ge "$STOP_CLAIMING_AFTER" ]; then
        return
      fi
      try_claim "$n" "$H gpu$k w$w $line" || continue
      claimed=1
      CUDA_VISIBLE_DEVICES=$k $ts "$PY" run_eedi.py variant $line $EXTRA --device cuda --threads "$THREADS" --out-root "$OUT" \
        < /dev/null >> "$L/${H}_gpu${k}_w${w}.log" 2>&1
      rc=$?
      if [ "$rc" -eq 0 ]; then
        touch "$CLAIM/$n/done"
      elif [ "$rc" -gt 128 ]; then
        echo "$(date +%FT%T) $H gpu$k w$w task $n killed by signal $((rc - 128)): stopping" >> "$L/notes.log"
        return
      else
        echo "TASK_FAIL $n rc $rc $H gpu$k w$w $line" >> "$L/failures.log"
        mkdir -p "$CLAIM/_failures" "$CLAIM/_failed"
        echo "$ME $(date +%FT%T) rc $rc $H gpu$k w$w log $L/${H}_gpu${k}_w${w}.log" >> "$CLAIM/_failures/$n"
        if [ "$(head -n 1 "$CLAIM/$n/owner" 2>/dev/null)" = "$CLAIM_LINE" ]; then
          mv -T "$CLAIM/$n" "$CLAIM/_failed/$n.$(date +%s%N).$$" 2>/dev/null                       # release it for others
        fi
        return
      fi
    done < "$TASKS"
    [ "$open" -eq 1 ] || return                         # everything done
    if [ "$claimed" -eq 0 ]; then
      idle=$((idle + 1))
      [ "$idle" -ge 3 ] && return
      sleep 60
    else
      idle=0
    fi
  done
}

for k in 0 1 2 3; do
  for w in $(seq 0 $((PER_GPU - 1))); do
    worker "$k" "$w" &
  done
done
wait
echo "$H: workers done $(date)"
