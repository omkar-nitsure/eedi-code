#!/bin/bash
# Login-node helper: keeps up to 2 debug jobs of the full run queued (4 nodes x 22 min = the debug QoS cap of 90 node-minutes per job;
# one runs at a time) while some unfinished task is not held by a running preemptable / normal job of the run. A debug job ends at its
# time limit; the next one takes over its claims and resumes each variant at the first unfinished grid point.
# Stops when all tasks are done, after MAX submissions, or if more than 10 task failures are logged.
E=/users/onitsure/EEDI
i=${1:-3}
MAX=${2:-16}
n=0
while true; do
  ndone=$(ls -d $E/logs/claims/[0-9]*/done 2>/dev/null | wc -l)
  [ "$ndone" -ge "$(wc -l < $E/jobs/tasks_all.txt)" ] && { echo "$(date +%T) all tasks done: chain stops"; break; }
  nfail=$(cat $E/logs/claims/_failures/* 2>/dev/null | wc -l)       # failures of the real run only (smoke tests use other claim dirs)
  [ "$nfail" -gt 10 ] && { echo "$(date +%T) $nfail task failures: chain stops"; break; }
  [ "$n" -ge "$MAX" ] && { echo "$(date +%T) $n debug jobs submitted (cap): chain stops"; break; }
  # tasks a debug job could work on = not done and not held by a running preemptable / normal job of the run
  live=$(squeue -h -u $USER -t RUNNING -o "%i %j" | awk '$2 ~ /^eedi_(pre|nrm)_/ {print $1}')
  NT=$(wc -l < $E/jobs/tasks_all.txt); held=0
  for t in $(seq $NT); do
    [ -e $E/logs/claims/$t/done ] && continue
    o=$(cut -d' ' -f1 $E/logs/claims/$t/owner 2>/dev/null)
    [ -n "$o" ] && echo "$live" | grep -qx "${o%%.*}" && held=$((held + 1))
  done
  other=$((NT - ndone - held))
  ndbg=$(squeue -h -u $USER -p debug -o "%j" | grep -c "^eedi_dbg")
  if [ "$other" -gt 0 ] && [ "$ndbg" -lt 2 ]; then
    j=$(env -u OUT -u TASKS -u CLAIM -u EXTRA -u CHECK_EPOCHS -u STOP_CLAIMING_AFTER \
        sbatch --parsable --job-name=eedi_dbg$i --partition=debug --nodes=4 --time=00:22:00 $E/jobs/run_all.sbatch)
    echo "$(date +%T) submitted eedi_dbg$i = $j (tasks done $ndone, held by preemptable/normal $held, left for debug $other)"
    i=$((i + 1)); n=$((n + 1))
  fi
  sleep 60
done
