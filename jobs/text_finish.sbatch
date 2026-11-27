#!/bin/bash
#SBATCH --account=a0294
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --open-mode=append
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Question-text run (LightGCN with the text question graphs; lightgcn-tproj / lightgcn-tpca), unattended end to end:
#   1. the grid points of jobs/tasks_text_points.txt (288 = 24 variants x 12 points, --no-refit; K3 first)
#   2. the 24 refits (jobs/tasks_text_refit.txt; a refit task first computes any grid point still missing), then check_records and
#      tables.py on outputs_text (run_all.sbatch's final step)
#   3. once all 24 refits are done: diag/text_results.py (-> diag/text_results.json, log in logs/claims_text_refit/_finish/)
# Steps 1-2 go through jobs/run_all.sbatch and its claims: any number of these jobs, on any partitions and node counts, share the work,
# and a killed job leaves its work to the others. Step 3 runs in the first job that gets there (mkdir lock).
# Exit code 0 only if everything is done.
set -uo pipefail
E=/users/onitsure/EEDI
PY=/users/onitsure/venvs/cqa/bin/python
CR=$E/logs/claims_text_refit
F=$CR/_finish
cd "$E"
T0=$(date +%s)
echo "== $(date) text_finish job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0} partition $SLURM_JOB_PARTITION nodes $SLURM_JOB_NODELIST"
if [ -e "$F/done" ]; then echo "already finished ($F/done)"; exit 0; fi
# GATE=<check job id>: run only if jobs/text_check.sbatch of that job passed everything
if [ -n "${GATE:-}" ]; then
  G=$E/logs/tcheck_$GATE
  ok=1
  grep -q "^REGRESSION_OK$" "$G/compare.log" 2>/dev/null || ok=0
  grep -q "^GPU_TWIN_OK$" "$G/compare.log" 2>/dev/null || ok=0
  grep -q "^CHECK_OK$" "$G/check_records_smoke.log" 2>/dev/null || ok=0
  [ "$(cat "$G/tests_exit.log" 2>/dev/null | grep -c ' exit 0$')" -eq 7 ] || ok=0
  [ "$ok" -eq 1 ] || { echo "GATE FAILED: check job $GATE did not pass everything ($G): nothing run"; exit 1; }
  echo "gate: check job $GATE passed"
fi
# REGRESS_HITER=1: also rerun the HiTER regression point of jobs/text_check.sbatch (killed there at the job's end) on GPU 3 / cores
# 280-287 of this node (free: the workers use cores 72k+16w..+7), and compare it bit for bit with outputs_hiter at the end
HP=""
if [ "${REGRESS_HITER:-0}" = 1 ]; then
  RL=$E/logs/tcheck_4046732
  CUDA_VISIBLE_DEVICES=3 taskset -c 280-287 $PY run_eedi.py variant --setting S1 --device cuda --threads 8 --no-refit \
    --out-root outputs_regress_text --model hiter --design signed --qq leaf --temporal none --layers 1 --lrs 0.001 --l2s 1e-05 \
    > $RL/regress_hiter.log 2>&1 &
  HP=$!
fi

# STOP_AFTER=<s>: no new run is started later than <s> seconds after this job started (short debug jobs: a run killed by the time
# limit is lost and redone by another job); 0 = no limit
STOP_AFTER=${STOP_AFTER:-0}
remaining() { if [ "$STOP_AFTER" -eq 0 ]; then echo 0; else local r=$((STOP_AFTER - ($(date +%s) - T0))); [ "$r" -ge 1 ] && echo "$r" || echo 1; fi; }
echo "-- step 1: grid points  $(date +%T) (stop claiming after $(remaining) s; 0 = no limit)"
OUT=outputs_text TASKS=$E/jobs/tasks_text_points.txt CLAIM=$E/logs/claims_text_points PER_GPU=4 STOP_CLAIMING_AFTER=$(remaining) \
  bash "$E/jobs/run_all.sbatch"
echo "-- step 2: refits  $(date +%T) (stop claiming after $(remaining) s; 0 = no limit)"
OUT=outputs_text TASKS=$E/jobs/tasks_text_refit.txt CLAIM=$CR PER_GPU=4 STOP_CLAIMING_AFTER=$(remaining) \
  bash "$E/jobs/run_all.sbatch"
if [ -n "$HP" ]; then
  wait $HP
  echo "hiter regression run exit $?"
  $PY - <<'PY' > $RL/regress_hiter_compare.log 2>&1
import json, numpy as np
rel = "S1/hiter/signed/qq-leaf__t-none/trainonly/K1_lr0.001_l21e-05"
a, b = json.load(open(f"outputs_hiter/{rel}.json")), json.load(open(f"outputs_regress_text/{rel}.json"))
same = all(a[k] == b[k] for k in ("best_epoch", "val", "test", "curve", "epochs_run", "diverged_at_epoch", "curvature_c", "qq_info"))
same = same and np.array_equal(np.load(f"outputs_hiter/{rel}.npz")["test_logits"], np.load(f"outputs_regress_text/{rel}.npz")["test_logits"])
print(rel, "BIT-IDENTICAL" if same else "DIFFERENT", a["best_epoch"], b["best_epoch"], a["test"]["acc_student"], b["test"]["acc_student"])
print("HITER_REGRESSION_OK" if same else "HITER_REGRESSION_FAIL")
PY
  cat $RL/regress_hiter_compare.log
fi

NDONE=$(ls -d "$CR"/[0-9]*/done 2>/dev/null | wc -l)
echo "-- step 3: $NDONE of 24 refits done  $(date +%T)"
[ "$NDONE" -eq 24 ] || { echo "refits unfinished: results not made by this job"; exit 1; }
mkdir "$F" 2>/dev/null || { echo "step 3 already started by another job ($(cat "$F/owner" 2>/dev/null))"; exit 0; }
echo "$SLURM_JOB_ID $(date +%FT%T)" >> "$F/owner"
PYTHONUNBUFFERED=1 $PY diag/text_results.py > "$F/text_results.log" 2>&1
R1=$?
echo "text_results.py exit $R1 (log $F/text_results.log)"
if [ "$R1" -eq 0 ]; then
  touch "$F/done"
  cat "$F/text_results.log"
  echo "== ALL DONE $(date)"
  exit 0
fi
echo "== step 3 FAILED $(date)"
exit 1
