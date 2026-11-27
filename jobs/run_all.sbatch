#!/bin/bash
#SBATCH --account=a0294
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --open-mode=append
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# The full experiment: prepare + baselines (if not done yet), then the 120 variants of jobs/tasks_all.txt (12 grid points + refit each)
# on every node of the job (jobs/node_workers.sh through srun; PER_GPU workers per GPU). Any number of these jobs, on any partitions
# and node counts, share the task list through claims (jobs/claims.sh): a job killed by preemption or its time limit leaves its
# unfinished variants to the others (or to itself after a requeue), which resume them at the first unfinished grid point.
# The job that finds everything done runs check_records and tables.py.
# Submit (unique job name each):
#   debug:       sbatch --job-name=<n> --partition=debug --nodes=4 --time=01:30:00 --export=ALL,STOP_CLAIMING_AFTER=1800 jobs/run_all.sbatch
#   preemptable: sbatch --job-name=<n> --partition=preemptable --requeue --nodes=1 --time=03:00:00 jobs/run_all.sbatch
#   normal:      sbatch --job-name=<n> --partition=normal --nodes=1 --time=03:00:00 jobs/run_all.sbatch
set -uo pipefail
[ "$(env -u OMP_NUM_THREADS nproc)" -ge 288 ] || { echo "not a whole node: $(env -u OMP_NUM_THREADS nproc) cpus"; exit 1; }
export E=/users/onitsure/EEDI
export PY=/users/onitsure/venvs/cqa/bin/python
export PER_GPU=${PER_GPU:-4}
export THREADS=${THREADS:-8}
export OUT=${OUT:-outputs}                        # OUT, TASKS, CLAIM, EXTRA, CHECK_EPOCHS: overridden only for the smoke test
export TASKS=${TASKS:-$E/jobs/tasks_all.txt}
export CLAIM=${CLAIM:-$E/logs/claims}
export EXTRA=${EXTRA:-}
export CHECK_EPOCHS=${CHECK_EPOCHS:-3000}
export MIN_ANSWERS=${MIN_ANSWERS:-200}            # student threshold of prepare / baselines (the task lines carry their own --min-answers;
                                                  # run_eedi.py refuses a variant whose threshold differs from the root's data.json)
export PREPARE_ARGS=${PREPARE_ARGS:---min-answers $MIN_ANSWERS}  # prepare's options (--given-split: the datasets with their own split)
export BASELINE_SETTINGS=${BASELINE_SETTINGS:-S1 S2}   # the settings whose baselines run (and must be done for the final check)
export STOP_CLAIMING_AFTER=${STOP_CLAIMING_AFTER:-0}
export JOB_START=$(date +%s)
export L=$E/logs/run_${SLURM_JOB_ID}_r${SLURM_RESTART_COUNT:-0}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$THREADS
mkdir -p "$L" "$CLAIM"
cd "$E"
source "$E/jobs/claims.sh"
echo "== $(date) job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} partition $SLURM_JOB_PARTITION nodes $SLURM_JOB_NODELIST ($SLURM_NNODES)" \
     "PER_GPU=$PER_GPU THREADS=$THREADS OUT=$OUT TASKS=$TASKS ($(wc -l < "$TASKS")) CLAIM=$CLAIM EXTRA='$EXTRA'" \
     "CHECK_EPOCHS=$CHECK_EPOCHS STOP_CLAIMING_AFTER=$STOP_CLAIMING_AFTER MIN_ANSWERS=$MIN_ANSWERS PREPARE_ARGS='$PREPARE_ARGS'" \
     "BASELINE_SETTINGS='$BASELINE_SETTINGS' logs $L"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 60 > "$L/nvsmi_batchnode.log" 2>&1 &
MON=$!

# prepare once (taken over if its owner died)
until [ -e "$CLAIM/_prepare/done" ]; do
  [ -e "$CLAIM/_prepare/failed" ] && { echo "PREPARE FAILED (see the owner's prepare.log)"; kill $MON; exit 1; }
  if try_claim _prepare prepare; then
    $PY run_eedi.py prepare $PREPARE_ARGS --out-root "$OUT" > "$L/prepare.log" 2>&1 && touch "$CLAIM/_prepare/done" \
      || { touch "$CLAIM/_prepare/failed"; echo "PREPARE FAILED"; cat "$L/prepare.log"; kill $MON; exit 1; }
  else
    sleep 15
  fi
done
BPIDS=""
for S in $BASELINE_SETTINGS; do
  if try_claim "_baselines_$S" "baselines $S"; then
    ( taskset -c 280-287 $PY run_eedi.py baselines --setting $S --min-answers "$MIN_ANSWERS" --out-root "$OUT" > "$L/baselines_$S.log" 2>&1 \
        && touch "$CLAIM/_baselines_$S/done" || echo "BASELINES_FAIL $S" >> "$L/failures.log" ) &
    BPIDS="$BPIDS $!"
  fi
done

srun --nodes="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task=288 --gpus-per-node=4 --cpu-bind=none --overlap \
     --kill-on-bad-exit=0 bash "$E/jobs/node_workers.sh"
echo "srun exit $? $(date)"
[ -n "$BPIDS" ] && wait $BPIDS

NDONE=$(ls -d "$CLAIM"/[0-9]*/done 2>/dev/null | wc -l)
NTASK=$(wc -l < "$TASKS")
echo "$(date): $NDONE of $NTASK tasks done; failures in this job: $(cat "$L/failures.log" 2>/dev/null | wc -l)"
BDONE=1
for S in $BASELINE_SETTINGS; do [ -e "$CLAIM/_baselines_$S/done" ] || BDONE=0; done
if [ "$NDONE" -eq "$NTASK" ] && [ "$BDONE" -eq 1 ] && mkdir "$CLAIM/_final" 2>/dev/null; then
  echo "$ME" > "$CLAIM/_final/owner"
  $PY -I check_records.py "$OUT" --expect-full --expect-epochs "$CHECK_EPOCHS" > "$L/check_records.log" 2>&1
  tail -5 "$L/check_records.log"
  $PY tables.py "$OUT" > "$L/tables.log" 2>&1
  echo "tables: exit $?"
else
  echo "final check not run by this job (unfinished tasks or baselines, or already done by another job)"
fi
kill $MON
echo "== end $(date)"
