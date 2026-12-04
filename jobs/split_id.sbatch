#!/bin/bash
#SBATCH --account=a0294
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --open-mode=append
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# The "> 200 answers" main row (LightGCN, signed, ID question table = random init, no question graph, loss-month recency) on the
# given-split datasets All and filtered, in outputs_split_id/ (kept apart from outputs_split/, whose record count is checked):
#   1. prepare --given-split and the baselines of both datasets, then the 24 grid points of jobs/tasks_split_id_points.txt (--no-refit)
#   2. the 2 refits (jobs/tasks_split_id_refit.txt; a refit task first computes any grid point still missing)
#   3. check_records --expect-full on outputs_split_id: must read "2 variants, 26 records checked" and pass (CHECK_OK)
# Steps 1-2 go through jobs/run_all.sbatch and its claims, as in jobs/split_finish.sbatch: a requeued job, or a second job, resumes the
# unfinished work. Same grid, epochs, selection and refit as every other variant (run_eedi.py defaults).
# Submit: sbatch --job-name=eedi_split_id_<x> --partition=preemptable --requeue --nodes=1 --time=01:00:00 jobs/split_id.sbatch
#         then scontrol update jobid=<J> partition=preemptable,normal
set -uo pipefail
E=/users/onitsure/EEDI
PY=/users/onitsure/venvs/cqa/bin/python
OUTR=outputs_split_id
TP=$E/jobs/tasks_split_id_points.txt
TR=$E/jobs/tasks_split_id_refit.txt
CP=$E/logs/claims_split_id_points
CR=$E/logs/claims_split_id_refit
PG=${PER_GPU:-3}
cd "$E"
echo "== $(date) split_id job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} partition $SLURM_JOB_PARTITION nodes $SLURM_JOB_NODELIST" \
     "OUT=$OUTR points $(wc -l < "$TP") refits $(wc -l < "$TR") PER_GPU=$PG"
mkdir -p "$CP" "$CR"
for c in _prepare _baselines_All _baselines_filtered; do        # the refit step shares prepare and the baselines with step 1
  [ -L "$CR/$c" ] || ln -s "$CP/$c" "$CR/$c" 2>/dev/null
  [ -L "$CR/$c" ] && [ "$(readlink "$CR/$c")" = "$CP/$c" ] || { echo "$CR/$c is not a link to $CP/$c: nothing run"; exit 1; }
done
echo "-- step 1: prepare, baselines, grid points  $(date +%T)"
PREPARE_ARGS=--given-split BASELINE_SETTINGS="All filtered" OUT=$OUTR TASKS=$TP CLAIM=$CP CHECK_EPOCHS=3000 PER_GPU=$PG \
  bash "$E/jobs/run_all.sbatch"
echo "-- step 2: refits  $(date +%T)"
PREPARE_ARGS=--given-split BASELINE_SETTINGS="All filtered" OUT=$OUTR TASKS=$TR CLAIM=$CR CHECK_EPOCHS=3000 PER_GPU=$PG \
  bash "$E/jobs/run_all.sbatch"
echo "-- step 3: check_records  $(date +%T)"
LOGC=$E/logs/split_id_check_records_${SLURM_JOB_ID}_r${SLURM_RESTART_COUNT:-0}.log
$PY -I check_records.py "$OUTR" --expect-full --expect-epochs 3000 --all-problems > "$LOGC" 2>&1
R=$?
cat "$LOGC"
if [ "$R" -eq 0 ] && [ "$(head -1 "$LOGC")" = "2 variants, 26 records checked" ] && [ "$(tail -1 "$LOGC")" = "CHECK_OK" ]; then
  echo "== SPLIT_ID_OK $(date)"
  exit 0
fi
echo "== SPLIT_ID_FAILED $(date)"
exit 1
