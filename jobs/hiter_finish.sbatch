#!/bin/bash
#SBATCH --account=a0294
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --open-mode=append
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# HiTER on Eedi, unattended end to end (no session needed):
#   1. any unfinished grid points of jobs/tasks_hiter_points.txt (108 = 9 variants x 12 points, --no-refit)
#   2. the 9 refits (jobs/tasks_hiter_refit.txt; a refit task first computes any grid point still missing), then check_records and
#      tables.py on outputs_hiter (run_all.sbatch's final step)
#   3. once all 9 refits are done: diag/hiter_results.py (-> diag/hiter_results.json, log) and the test-score zip
#      (diag/export_test_scores.py --model hiter -> outputs_hiter/test_scores/test_scores_S1_hiter_signed.zip)
# Steps 1-2 go through jobs/run_all.sbatch and its claims, so a killed job leaves its work to the next one. Step 3 runs only if not
# done before (logs/claims_hiter_refit/_finish/done); jobs of this script are chained (afternotok) so they never overlap.
# Exit code 0 only if everything is done (so a fallback job with --dependency=afternotok runs only if needed).
set -uo pipefail
E=/users/onitsure/EEDI
PY=/users/onitsure/venvs/cqa/bin/python
CR=$E/logs/claims_hiter_refit
F=$CR/_finish
cd "$E"
echo "== $(date) hiter_finish job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION nodes $SLURM_JOB_NODELIST"
if [ -e "$F/done" ]; then echo "already finished ($F/done)"; exit 0; fi

echo "-- step 1: grid points  $(date +%T)"
OUT=outputs_hiter TASKS=$E/jobs/tasks_hiter_points.txt CLAIM=$E/logs/claims_hiter_points PER_GPU=3 STOP_CLAIMING_AFTER=0 \
  bash "$E/jobs/run_all.sbatch"
echo "-- step 2: refits  $(date +%T)"
OUT=outputs_hiter TASKS=$E/jobs/tasks_hiter_refit.txt CLAIM=$CR PER_GPU=1 STOP_CLAIMING_AFTER=0 \
  bash "$E/jobs/run_all.sbatch"

NDONE=$(ls -d "$CR"/[0-9]*/done 2>/dev/null | wc -l)
echo "-- step 3: $NDONE of 9 refits done  $(date +%T)"
[ "$NDONE" -eq 9 ] || { echo "refits unfinished: results and zip not made by this job"; exit 1; }
mkdir -p "$F"
echo "$SLURM_JOB_ID $(date +%FT%T)" >> "$F/owner"
PYTHONUNBUFFERED=1 $PY diag/hiter_results.py > "$F/hiter_results.log" 2>&1
R1=$?
echo "hiter_results.py exit $R1 (log $F/hiter_results.log)"
PYTHONUNBUFFERED=1 $PY diag/export_test_scores.py --model hiter > "$F/export_test_scores.log" 2>&1
R2=$?
echo "export_test_scores.py exit $R2 (log $F/export_test_scores.log)"
if [ "$R1" -eq 0 ] && [ "$R2" -eq 0 ]; then
  touch "$F/done"
  cat "$F/hiter_results.log"
  tail -12 "$F/export_test_scores.log"
  echo "== ALL DONE $(date)"
  exit 0
fi
echo "== step 3 FAILED $(date)"
exit 1
