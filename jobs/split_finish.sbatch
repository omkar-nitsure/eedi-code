#!/bin/bash
#SBATCH --account=a0294
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --open-mode=append
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Given-split run (data/Eedi_T34_All.ft and Eedi_T34_filtered.ft with their own train / val / test split, in outputs_split/): lightgcn-tproj
# and hiter-tproj, signed, question graph text-jaccard, temporal none / loss-month / edge-month (12 variants), unattended end to end:
#   1. prepare (run_eedi.py prepare --given-split: outputs_split/All, filtered) and the baselines of both datasets, then the grid points
#      of jobs/tasks_split_points.txt (144 = 12 variants x 12 points, --no-refit; longest first)
#   2. the 12 refits (jobs/tasks_split_refit.txt; a refit task first computes any grid point still missing), then check_records and
#      tables.py (run_all.sbatch's final step)
#   3. once all 12 refits and both baselines are done: check_records --expect-full on outputs_split; the only problems allowed are
#      diverged grid points (two lines each: "diverged at <epoch>", "not 3000 epochs"); log and marker in
#      logs/claims_split_refit/_finish/ (done = passed)
# Steps 1-2 go through jobs/run_all.sbatch and its claims (PREPARE_ARGS=--given-split, BASELINE_SETTINGS="All filtered"): any number of
# these jobs, on any partitions and node counts, share the work, and a killed job leaves its work to the others (a run killed mid-way is
# redone from its start). Prepare and the baselines run once: the refit step's claims are links to the grid-point step's. Step 3 runs in
# the first job that gets there (mkdir lock). Exit code 0 only if everything is done.
# Workers per GPU: PER_GPU if set, else from the check job (GATE): 2 if its two packed HiTER K3 runs on All peaked at <= 90% of the GPU
# memory, else 1.
# STOP_AFTER=<s>: no new run is started later than <s> seconds after this job started (short jobs); 0 = no limit.
# SPLIT_SMOKE=1 (jobs/split_check.sbatch's pipeline test, run inside that job with bash): this script on the smoke folders and task lists
# of the SPLIT_* variables below (short runs of 20 epochs); step 3 then requires CHECK_OK.
set -uo pipefail
E=/users/onitsure/EEDI
PY=/users/onitsure/venvs/cqa/bin/python
OUTR=${SPLIT_OUT:-outputs_split}
TASKS_P=${SPLIT_TASKS_POINTS:-$E/jobs/tasks_split_points.txt}
TASKS_R=${SPLIT_TASKS_REFIT:-$E/jobs/tasks_split_refit.txt}
CP=${SPLIT_CLAIM_POINTS:-$E/logs/claims_split_points}
CR=${SPLIT_CLAIM_REFIT:-$E/logs/claims_split_refit}
EPOCHS=${SPLIT_EPOCHS:-3000}
NREFIT=$(wc -l < "$TASKS_R")
F=$CR/_finish
cd "$E"
T0=$(date +%s)
echo "== $(date) split_finish job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} partition $SLURM_JOB_PARTITION nodes $SLURM_JOB_NODELIST" \
     "OUT=$OUTR points $(wc -l < "$TASKS_P") refits $NREFIT claims $CP $CR epochs $EPOCHS smoke ${SPLIT_SMOKE:-0}"
if [ -e "$F/done" ]; then echo "already finished ($F/done)"; exit 0; fi
# GATE=<check job id>: run only if jobs/split_check.sbatch of that job passed everything
PG=${PER_GPU:-}
if [ -n "${GATE:-}" ]; then
  G=$E/logs/splitcheck_$GATE
  ok=1
  grep -qx "REGRESSION_OK" "$G/compare.log" 2>/dev/null || { ok=0; echo "gate: no REGRESSION_OK"; }
  grep -qx "GPU_TWIN_OK" "$G/compare.log" 2>/dev/null || { ok=0; echo "gate: no GPU_TWIN_OK"; }
  for R in outputs_smoke_split outputs_smoke_splitb outputs_smoke_split_pack; do
    [ "$(tail -1 "$G/check_records_$R.log" 2>/dev/null)" = "CHECK_OK" ] || { ok=0; echo "gate: check_records $R not ok"; }
  done
  NT=$(wc -l < "$G/tests_exit.log" 2>/dev/null || echo 0)
  [ "$NT" -eq 16 ] && [ "$(grep -c ' exit 0$' "$G/tests_exit.log")" -eq 16 ] || { ok=0; echo "gate: not all 16 test processes passed"; }
  grep -qx "PIPELINE_OK" "$G/pipeline_check.log" 2>/dev/null || { ok=0; echo "gate: no PIPELINE_OK"; }
  grep -q "^pipeline exit 0 " "$G/pipeline.log" 2>/dev/null || { ok=0; echo "gate: pipeline test failed"; }
  grep -qx "baselines exit 0" "$G/baselines_smoke.log" 2>/dev/null || { ok=0; echo "gate: smoke baselines failed"; }
  read -r _ PEAK _ TOTAL < "$G/pack_peak.txt" 2>/dev/null || { PEAK=0; TOTAL=0; }
  [ "${PEAK:-0}" -gt 0 ] && [ "${TOTAL:-0}" -gt 0 ] || { ok=0; echo "gate: no packing memory measurement"; }
  [ "$ok" -eq 1 ] || { echo "GATE FAILED: check job $GATE did not pass everything ($G): nothing run"; exit 1; }
  if [ -z "$PG" ]; then
    [ $((PEAK * 10)) -le $((TOTAL * 9)) ] && PG=2 || PG=1
  fi
  echo "gate: check job $GATE passed everything; packed HiTER K3 x2 peak $PEAK of $TOTAL MiB -> $PG workers per GPU"
fi
[ -n "$PG" ] || { echo "PER_GPU not set and no GATE: nothing run"; exit 1; }
STOP_AFTER=${STOP_AFTER:-0}
remaining() { if [ "$STOP_AFTER" -eq 0 ]; then echo 0; else local r=$((STOP_AFTER - ($(date +%s) - T0))); [ "$r" -ge 1 ] && echo "$r" || echo 1; fi; }
# the refit step shares prepare and the baselines with the grid-point step (links; a link may point to a claim not made yet)
mkdir -p "$CP" "$CR"
for c in _prepare _baselines_All _baselines_filtered; do
  [ -L "$CR/$c" ] || ln -s "$CP/$c" "$CR/$c" 2>/dev/null
  [ -L "$CR/$c" ] && [ "$(readlink "$CR/$c")" = "$CP/$c" ] || { echo "$CR/$c is not a link to $CP/$c: nothing run"; exit 1; }
done
RUN="PREPARE_ARGS=--given-split BASELINE_SETTINGS='All filtered' OUT=$OUTR CHECK_EPOCHS=$EPOCHS PER_GPU=$PG"
echo "-- step 1: prepare, baselines, grid points  $(date +%T) (stop claiming after $(remaining) s; 0 = no limit; $RUN)"
PREPARE_ARGS=--given-split BASELINE_SETTINGS="All filtered" OUT=$OUTR TASKS=$TASKS_P CLAIM=$CP CHECK_EPOCHS=$EPOCHS PER_GPU=$PG \
  STOP_CLAIMING_AFTER=$(remaining) bash "$E/jobs/run_all.sbatch"
echo "-- step 2: refits  $(date +%T) (stop claiming after $(remaining) s; 0 = no limit)"
PREPARE_ARGS=--given-split BASELINE_SETTINGS="All filtered" OUT=$OUTR TASKS=$TASKS_R CLAIM=$CR CHECK_EPOCHS=$EPOCHS PER_GPU=$PG \
  STOP_CLAIMING_AFTER=$(remaining) bash "$E/jobs/run_all.sbatch"

NDONE=$(ls -d "$CR"/[0-9]*/done 2>/dev/null | wc -l)
echo "-- step 3: $NDONE of $NREFIT refits done  $(date +%T)"
[ "$NDONE" -eq "$NREFIT" ] || { echo "refits unfinished: step 3 not run by this job"; exit 1; }
for S in All filtered; do
  [ -e "$CP/_baselines_$S/done" ] || { echo "$S baselines unfinished: step 3 not run by this job"; exit 1; }
done
mkdir "$F" 2>/dev/null || { echo "step 3 already started by another job ($(cat "$F/owner" 2>/dev/null))"; exit 0; }
echo "$SLURM_JOB_ID $(date +%FT%T)" >> "$F/owner"
$PY -I check_records.py "$OUTR" --expect-full --expect-epochs "$EPOCHS" --all-problems > "$F/check_records.log" 2>&1
R1=$?
NDIV=$(sed -n '/^PROBLEMS:/,$p' "$F/check_records.log" | tail -n +2 | grep -c ': diverged at [0-9]*$')
NNOT=$(sed -n '/^PROBLEMS:/,$p' "$F/check_records.log" | tail -n +2 | grep -c ": not $EPOCHS epochs$")
NOTHER=$(sed -n '/^PROBLEMS:/,$p' "$F/check_records.log" | tail -n +2 | grep -Evc ": (diverged at [0-9]+|not $EPOCHS epochs)$")
NREC=$(head -1 "$F/check_records.log")
echo "check_records exit $R1: $NREC; diverged grid points $NDIV ('not $EPOCHS epochs' lines $NNOT); other problems $NOTHER (log $F/check_records.log)"
if [ -n "${SPLIT_SMOKE:-}" ]; then
  [ "$(tail -1 "$F/check_records.log")" = "CHECK_OK" ] && OK=1 || OK=0
else
  # every record read (12 variants x 13 records), and the only problems are diverged grid points: check_records lists each with two
  # lines, "diverged at <epoch>" and "not <EPOCHS> epochs" (diag/split_results.py then checks the pairs line by line)
  [ "$NREC" = "12 variants, 156 records checked" ] && [ "$NOTHER" -eq 0 ] && [ "$NNOT" -eq "$NDIV" ] && { [ "$R1" -eq 0 ] || [ "$NDIV" -gt 0 ]; } \
    && OK=1 || OK=0
fi
if [ "$OK" -eq 1 ]; then
  touch "$F/done"
  echo "== ALL DONE $(date)"
  exit 0
fi
echo "== step 3 FAILED $(date)"
exit 1
