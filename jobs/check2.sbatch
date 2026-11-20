#!/bin/bash
#SBATCH --job-name=eedi_check2
#SBATCH --account=a0294
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --output=/users/onitsure/EEDI/logs/%x_%j.out
# Second check (after the npz-writer fix and deterministic mode): training tests on CPU; smoke of all 120 variants on the GPUs (3 epochs,
# 2 grid points, refit) + check_records; GPU reproducibility of one full 400-epoch point through run_eedi.py; throughput with 4 variant
# processes per GPU (16 full variants, 12 points + refit each). Writes only under ~/EEDI/{logs,outputs_smoke,outputs_tp,outputs_rep*}.
set -uo pipefail
[ "$(env -u OMP_NUM_THREADS nproc)" -ge 288 ] || { echo "not a whole node"; exit 1; }
E=/users/onitsure/EEDI
PY=/users/onitsure/venvs/cqa/bin/python
L=$E/logs/check2_$SLURM_JOB_ID
mkdir -p $L
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
cd $E
echo "node $(hostname) start $(date)"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 15 > $L/nvsmi.log 2>&1 &
MON=$!
taskset -c 232-263 env EEDI_THREADS=32 $PY tests/test_train.py > $L/test_train.log 2>&1 &  T1=$!
for R in outputs_smoke outputs_tp outputs_rep1 outputs_rep2; do $PY run_eedi.py prepare --out-root $R > $L/prepare_$R.log 2>&1 || echo "PREPARE_FAIL $R"; done

# smoke: 120 variants over the 4 GPUs, 4 processes per GPU
( $PY run_eedi.py baselines --setting S1 --out-root outputs_smoke && $PY run_eedi.py baselines --setting S2 --out-root outputs_smoke ) > $L/smoke_baselines.log 2>&1 &
SB=$!
$PY run_eedi.py list-variants | awk '{print NR-1 " " $0}' | xargs -P 16 -L 1 sh -c \
  'k=$(( $0 % 4 )); CUDA_VISIBLE_DEVICES=$k '"$PY"' run_eedi.py variant "$@" --device cuda --threads 4 --out-root outputs_smoke --epochs 3 --layers 1 2 --lrs 1e-2 --l2s 1e-4 || echo "SMOKE_FAIL $*"' \
  > $L/smoke_variants.log 2>&1
wait $SB      # not a bare `wait`: that would also wait for the nvidia-smi monitor, which never exits (job 3974168 hung there)
echo "smoke: $(grep -c REFIT $L/smoke_variants.log) refits, $(grep -c SMOKE_FAIL $L/smoke_variants.log) failures"
grep -m5 -A3 SMOKE_FAIL $L/smoke_variants.log
$PY -I check_records.py outputs_smoke > $L/check_smoke.log 2>&1; tail -3 $L/check_smoke.log

# GPU reproducibility through the runner (full 400 epochs, one point, twice on different GPUs)
V="--setting S2 --model jgcf --design signed --qq leaf --temporal edge-week --layers 3 --lrs 1e-2 --l2s 1e-4 --no-refit --device cuda"
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -f "elapsed %e s" $PY run_eedi.py variant $V --out-root outputs_rep1 > $L/rep1.log 2>&1 &
R1=$!
CUDA_VISIBLE_DEVICES=1 /usr/bin/time -f "elapsed %e s" $PY run_eedi.py variant $V --out-root outputs_rep2 > $L/rep2.log 2>&1 &
R2=$!
wait $R1 $R2
$PY - <<'PYEOF'
import numpy as np, json, glob
a, b = sorted(glob.glob("outputs_rep1/S2/jgcf/signed/qq-leaf__t-edge-week/trainonly/*")), sorted(glob.glob("outputs_rep2/S2/jgcf/signed/qq-leaf__t-edge-week/trainonly/*"))
x, y = np.load([p for p in a if p.endswith(".npz")][0])["test_logits"], np.load([p for p in b if p.endswith(".npz")][0])["test_logits"]
ra, rb = json.load(open([p for p in a if p.endswith(".json")][0])), json.load(open([p for p in b if p.endswith(".json")][0]))
print("GPU reproducibility (GPU0 vs GPU1, 400 epochs):", "IDENTICAL" if np.array_equal(x, y) and ra["curve"] == rb["curve"] else f"DIFFERENT max|d| {np.abs(x-y).max():.3g}",
      "| elapsed", round(ra["elapsed_s"], 1), "s | best_epoch", ra["best_epoch"], "val", round(ra["val"]["acc_student"], 4), "test", round(ra["test"]["acc_student"], 4))
PYEOF

# throughput: 16 full variants (the 8 S2 'edge-week' and 'none' ones of both models/designs), 4 per GPU
$PY run_eedi.py list-variants | grep "S2" | grep -E "temporal (none|edge-week)$" | grep -E "qq (none|leaf)" | head -16 > $L/tp_tasks.txt
wc -l < $L/tp_tasks.txt
START=$(date +%s)
awk '{print NR-1 " " $0}' $L/tp_tasks.txt | xargs -P 16 -L 1 sh -c \
  'k=$(( $0 % 4 )); CUDA_VISIBLE_DEVICES=$k '"$PY"' run_eedi.py variant "$@" --device cuda --threads 8 --out-root outputs_tp || echo "TP_FAIL $*"' \
  > $L/tp.log 2>&1
echo "throughput: 16 variants (12 points + refit each) in $(( $(date +%s) - START )) s with 4 processes per GPU; failures: $(grep -c TP_FAIL $L/tp.log)"
grep -c REFIT $L/tp.log
wait $T1; tail -12 $L/test_train.log
kill $MON
echo "end $(date)"
