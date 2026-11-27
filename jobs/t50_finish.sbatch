#!/bin/bash
#SBATCH --account=a0294
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --open-mode=append
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Threshold-50 run (all 66 S1 signed variants of report/eedi_results_tables.tex with the students of > 50 answers, in outputs_t50/),
# unattended end to end:
#   1. prepare (outputs_t50/S1, S2 with --min-answers 50) and the baselines of both settings, then the grid points of
#      jobs/tasks_t50_points.txt (792 = 66 variants x 12 points, --no-refit; longest first: HiTER-family lr 1e-3 K3, K2, K1, then the
#      LightGCN family, then the HiTER-family lr 1e-2 points, which diverged early in the threshold-200 runs)
#   2. the 66 refits (jobs/tasks_t50_refit.txt; a refit task first computes any grid point still missing), then check_records and
#      tables.py on outputs_t50 (run_all.sbatch's final step; check_records lists diverged points as problems, which
#      diag/threshold_results.py verifies are the only ones)
#   3. once all 66 refits and the S1 baselines are done: diag/threshold_results.py (-> diag/t50_results.json, log in
#      logs/claims_t50_refit/_finish/)
# Steps 1-2 go through jobs/run_all.sbatch and its claims: any number of these jobs, on any partitions and node counts, share the work,
# and a killed job leaves its work to the others (a run killed mid-way is redone from its start). Prepare and the baselines run once:
# the refit step's claims _prepare / _baselines_S1 / _baselines_S2 are links to the grid-point step's. Step 3 runs in the first job
# that gets there (mkdir lock). Exit code 0 only if everything is done.
# Workers per GPU: PER_GPU if set, else from the check job (GATE): 3 if its three packed HiTER K3 runs (with refits) peaked at <= 90%
# of the GPU memory, else 2.
# STOP_AFTER=<s>: no new run is started later than <s> seconds after this job started (short debug jobs); 0 = no limit.
# T50_SMOKE=1 (jobs/t50_check.sbatch's pipeline test, run inside that job with bash): this script on the smoke folders and task lists
# of the T50_* variables below (short runs of 20 epochs); step 3 is then check_records (CHECK_OK expected) instead of the results script.
set -uo pipefail
E=/users/onitsure/EEDI
PY=/users/onitsure/venvs/cqa/bin/python
OUTR=${T50_OUT:-outputs_t50}
TASKS_P=${T50_TASKS_POINTS:-$E/jobs/tasks_t50_points.txt}
TASKS_R=${T50_TASKS_REFIT:-$E/jobs/tasks_t50_refit.txt}
CP=${T50_CLAIM_POINTS:-$E/logs/claims_t50_points}
CR=${T50_CLAIM_REFIT:-$E/logs/claims_t50_refit}
EPOCHS=${T50_EPOCHS:-3000}
NREFIT=$(wc -l < "$TASKS_R")
F=$CR/_finish
cd "$E"
T0=$(date +%s)
echo "== $(date) t50_finish job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} partition $SLURM_JOB_PARTITION nodes $SLURM_JOB_NODELIST" \
     "OUT=$OUTR points $(wc -l < "$TASKS_P") refits $NREFIT claims $CP $CR epochs $EPOCHS smoke ${T50_SMOKE:-0}"
if [ -e "$F/done" ]; then echo "already finished ($F/done)"; exit 0; fi
# GATE=<check job id>: run only if jobs/t50_check.sbatch of that job passed everything
PG=${PER_GPU:-}
if [ -n "${GATE:-}" ]; then
  G=$E/logs/t50check_$GATE
  O=$E/logs/eedi_t50check_$GATE.out
  ok=1
  grep -qx "REGRESSION_OK" "$G/compare.log" 2>/dev/null || { ok=0; echo "gate: no REGRESSION_OK"; }
  grep -qx "GPU_TWIN_OK" "$G/compare.log" 2>/dev/null || { ok=0; echo "gate: no GPU_TWIN_OK"; }
  for R in outputs_smoke_t50 outputs_smoke_t50b outputs_smoke_t50_pack; do
    [ "$(tail -1 "$G/check_records_$R.log" 2>/dev/null)" = "CHECK_OK" ] || { ok=0; echo "gate: check_records $R not ok"; }
  done
  grep -qx "LR2_CHECK_OK" "$O" 2>/dev/null || { ok=0; echo "gate: no LR2_CHECK_OK"; }
  grep -q "^COMPARE_200_OK" "$G/threshold_results_200.log" 2>/dev/null || { ok=0; echo "gate: no COMPARE_200_OK"; }
  grep -qx "threshold_results exit 0" "$G/threshold_results_200.log" 2>/dev/null || { ok=0; echo "gate: threshold_results failed"; }
  grep -qx "LATEX_DEFAULT_OK" "$G/latex.log" 2>/dev/null || { ok=0; echo "gate: no LATEX_DEFAULT_OK"; }
  grep -qx "LATEX_ONE_ROOT_OK" "$G/latex.log" 2>/dev/null || { ok=0; echo "gate: no LATEX_ONE_ROOT_OK"; }
  [ "$(grep -c ' exit 0$' "$G/tests_exit.log" 2>/dev/null)" -eq 12 ] && [ "$(wc -l < "$G/tests_exit.log")" -eq 12 ] \
    || { ok=0; echo "gate: not all 12 test processes passed"; }
  grep -qx "PIPELINE_OK" "$G/pipeline_check.log" 2>/dev/null || { ok=0; echo "gate: no PIPELINE_OK"; }
  grep -q "^pipeline exit 0 " "$G/pipeline.log" 2>/dev/null || { ok=0; echo "gate: pipeline test failed"; }
  grep -qx "baselines exit 0" "$G/baselines_smoke.log" 2>/dev/null || { ok=0; echo "gate: smoke baselines failed"; }
  read -r _ PEAK _ TOTAL < "$G/pack_peak.txt" 2>/dev/null || { PEAK=0; TOTAL=0; }
  [ "${PEAK:-0}" -gt 0 ] && [ "${TOTAL:-0}" -gt 0 ] || { ok=0; echo "gate: no packing memory measurement"; }
  [ "$ok" -eq 1 ] || { echo "GATE FAILED: check job $GATE did not pass everything ($G): nothing run"; exit 1; }
  if [ -z "$PG" ]; then
    [ $((PEAK * 10)) -le $((TOTAL * 9)) ] && PG=3 || PG=2
  fi
  echo "gate: check job $GATE passed everything; packed HiTER K3 x3 peak $PEAK of $TOTAL MiB -> $PG workers per GPU"
fi
[ -n "$PG" ] || { echo "PER_GPU not set and no GATE: nothing run"; exit 1; }
STOP_AFTER=${STOP_AFTER:-0}
remaining() { if [ "$STOP_AFTER" -eq 0 ]; then echo 0; else local r=$((STOP_AFTER - ($(date +%s) - T0))); [ "$r" -ge 1 ] && echo "$r" || echo 1; fi; }
# the refit step shares prepare and the baselines with the grid-point step (links; a link may point to a claim not made yet)
mkdir -p "$CP" "$CR"
for c in _prepare _baselines_S1 _baselines_S2; do
  [ -L "$CR/$c" ] || ln -s "$CP/$c" "$CR/$c" 2>/dev/null
  [ -L "$CR/$c" ] && [ "$(readlink "$CR/$c")" = "$CP/$c" ] || { echo "$CR/$c is not a link to $CP/$c: nothing run"; exit 1; }
done
echo "-- step 1: prepare, baselines, grid points  $(date +%T) (stop claiming after $(remaining) s; 0 = no limit)"
MIN_ANSWERS=50 OUT=$OUTR TASKS=$TASKS_P CLAIM=$CP CHECK_EPOCHS=$EPOCHS PER_GPU=$PG STOP_CLAIMING_AFTER=$(remaining) \
  bash "$E/jobs/run_all.sbatch"
echo "-- step 2: refits  $(date +%T) (stop claiming after $(remaining) s; 0 = no limit)"
MIN_ANSWERS=50 OUT=$OUTR TASKS=$TASKS_R CLAIM=$CR CHECK_EPOCHS=$EPOCHS PER_GPU=$PG STOP_CLAIMING_AFTER=$(remaining) \
  bash "$E/jobs/run_all.sbatch"

NDONE=$(ls -d "$CR"/[0-9]*/done 2>/dev/null | wc -l)
echo "-- step 3: $NDONE of $NREFIT refits done  $(date +%T)"
[ "$NDONE" -eq "$NREFIT" ] || { echo "refits unfinished: results not made by this job"; exit 1; }
[ -e "$CP/_baselines_S1/done" ] || { echo "S1 baselines unfinished: results not made by this job"; exit 1; }
mkdir "$F" 2>/dev/null || { echo "step 3 already started by another job ($(cat "$F/owner" 2>/dev/null))"; exit 0; }
echo "$SLURM_JOB_ID $(date +%FT%T)" >> "$F/owner"
if [ -n "${T50_SMOKE:-}" ]; then
  $PY -I check_records.py "$OUTR" --expect-full --expect-epochs "$EPOCHS" > "$F/t50_results.log" 2>&1
  [ "$(tail -1 "$F/t50_results.log")" = "CHECK_OK" ]
else
  PYTHONUNBUFFERED=1 $PY diag/threshold_results.py --root outputs_t50 --min-answers 50 --out diag/t50_results.json > "$F/t50_results.log" 2>&1
fi
R1=$?
echo "threshold_results.py exit $R1 (log $F/t50_results.log)"
if [ "$R1" -eq 0 ]; then
  touch "$F/done"
  cat "$F/t50_results.log"
  echo "== ALL DONE $(date)"
  exit 0
fi
echo "== step 3 FAILED $(date)"
exit 1
