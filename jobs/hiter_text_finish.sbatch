#!/bin/bash
#SBATCH --account=a0294
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --open-mode=append
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# HiTER question-text run (hiter with the text question graphs; hiter-tproj / hiter-tpca), unattended end to end:
#   1. the grid points of jobs/tasks_hiter_text_points.txt (288 = 24 variants x 12 points, --no-refit; longest first: lr 1e-3 K3, K2,
#      K1, then the lr 1e-2 points, which diverge early as in the earlier HiTER run)
#   2. the 24 refits (jobs/tasks_hiter_text_refit.txt; a refit task first computes any grid point still missing), then check_records and
#      tables.py on outputs_hiter_text (run_all.sbatch's final step; check_records lists the diverged lr 1e-2 points as problems, which
#      diag/hiter_text_results.py verifies are the only ones)
#   3. once all 24 refits are done: diag/hiter_text_results.py (-> diag/hiter_text_results.json, log in
#      logs/claims_hiter_text_refit/_finish/)
# Steps 1-2 go through jobs/run_all.sbatch and its claims: any number of these jobs, on any partitions and node counts, share the work,
# and a killed job leaves its work to the others (a run killed mid-way is redone from its start). Step 3 runs in the first job that gets
# there (mkdir lock). 3 workers per GPU (HiTER's float64 runs use ~29 GB of GPU memory each; 3 fill a 96 GB GH200 at 100% utilisation).
# Exit code 0 only if everything is done.
# STOP_AFTER=<s>: no new run is started later than <s> seconds after this job started (short debug jobs); 0 = no limit.
set -uo pipefail
E=/users/onitsure/EEDI
PY=/users/onitsure/venvs/cqa/bin/python
CR=$E/logs/claims_hiter_text_refit
F=$CR/_finish
cd "$E"
T0=$(date +%s)
echo "== $(date) hiter_text_finish job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} partition $SLURM_JOB_PARTITION nodes $SLURM_JOB_NODELIST"
if [ -e "$F/done" ]; then echo "already finished ($F/done)"; exit 0; fi
# GATE=<check job id>: run only if jobs/hiter_text_check.sbatch of that job passed everything
if [ -n "${GATE:-}" ]; then
  G=$E/logs/htcheck_$GATE
  ok=1
  grep -qx "REGRESSION_OK" "$G/compare.log" 2>/dev/null || { ok=0; echo "gate: no REGRESSION_OK"; }
  grep -qx "GPU_TWIN_OK" "$G/compare.log" 2>/dev/null || { ok=0; echo "gate: no GPU_TWIN_OK"; }
  [ "$(tail -1 "$G/check_records_smoke.log" 2>/dev/null)" = "CHECK_OK" ] || { ok=0; echo "gate: check_records smoke not ok"; }
  [ "$(tail -1 "$G/check_records_smoke2.log" 2>/dev/null)" = "CHECK_OK" ] || { ok=0; echo "gate: check_records smoke2 not ok"; }
  grep -qx "PACK_CHECK_OK" "$E/logs/eedi_htcheck_$GATE.out" 2>/dev/null || { ok=0; echo "gate: no PACK_CHECK_OK"; }
  [ "$(grep -c ' exit 0$' "$G/tests_exit.log" 2>/dev/null)" -eq 8 ] && [ "$(wc -l < "$G/tests_exit.log")" -eq 8 ] \
    || { ok=0; echo "gate: not all 8 test suites passed"; }
  [ "$ok" -eq 1 ] || { echo "GATE FAILED: check job $GATE did not pass everything ($G): nothing run"; exit 1; }
  echo "gate: check job $GATE passed everything"
fi
STOP_AFTER=${STOP_AFTER:-0}
remaining() { if [ "$STOP_AFTER" -eq 0 ]; then echo 0; else local r=$((STOP_AFTER - ($(date +%s) - T0))); [ "$r" -ge 1 ] && echo "$r" || echo 1; fi; }
echo "-- step 1: grid points  $(date +%T) (stop claiming after $(remaining) s; 0 = no limit)"
OUT=outputs_hiter_text TASKS=$E/jobs/tasks_hiter_text_points.txt CLAIM=$E/logs/claims_hiter_text_points PER_GPU=3 STOP_CLAIMING_AFTER=$(remaining) \
  bash "$E/jobs/run_all.sbatch"
echo "-- step 2: refits  $(date +%T) (stop claiming after $(remaining) s; 0 = no limit)"
OUT=outputs_hiter_text TASKS=$E/jobs/tasks_hiter_text_refit.txt CLAIM=$CR PER_GPU=3 STOP_CLAIMING_AFTER=$(remaining) \
  bash "$E/jobs/run_all.sbatch"

NDONE=$(ls -d "$CR"/[0-9]*/done 2>/dev/null | wc -l)
echo "-- step 3: $NDONE of 24 refits done  $(date +%T)"
[ "$NDONE" -eq 24 ] || { echo "refits unfinished: results not made by this job"; exit 1; }
mkdir "$F" 2>/dev/null || { echo "step 3 already started by another job ($(cat "$F/owner" 2>/dev/null))"; exit 0; }
echo "$SLURM_JOB_ID $(date +%FT%T)" >> "$F/owner"
PYTHONUNBUFFERED=1 $PY diag/hiter_text_results.py > "$F/hiter_text_results.log" 2>&1
R1=$?
echo "hiter_text_results.py exit $R1 (log $F/hiter_text_results.log)"
if [ "$R1" -eq 0 ]; then
  touch "$F/done"
  cat "$F/hiter_text_results.log"
  echo "== ALL DONE $(date)"
  exit 0
fi
echo "== step 3 FAILED $(date)"
exit 1
